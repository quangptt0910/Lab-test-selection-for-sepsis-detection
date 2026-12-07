"""BAND_SKIP (M9-1, ADR-0014): keep a draw row iff the risk is near the frozen threshold.

At a draw row t, BAND_SKIP keeps every drawn panel if |score_t - threshold| <= delta, else it skips
them all. delta per fit is the (1 - q)-quantile of |score - threshold| over the training side's
draw rows, from the source run's out-of-fold scores (mix: that outer fold's rows only). Hand-built
steps, tables and toy records only; every expected value is worked by hand.
"""

import math

import numpy as np
import pandas as pd
import pytest
from feature_toy import toy_record
from test_replay_engine import PANELS, THRESHOLD, _replay
from test_replay_reduce import _draws, _step

from sepsis.action.policy import Step
from sepsis.data.columns import LABS
from sepsis.data.view import KEYS
from sepsis.replay.baselines import AsRecordedPolicy
from sepsis.replay.reduce import BandSkipPolicy, KeepAllPolicy
from sepsis.replay.voi_fit import (
    band_train_skip_share,
    band_training_distances,
    delta_for_skip_share,
)

IDS = ["p000000", "p000001", "p000002", "p000003", "p000004"]


def _scored(step: Step, scores: list[float]) -> Step:
    index = step.scores.index
    return Step(step.t, step.view, step.features, pd.Series(scores, index=index), step.alarms)


def _all_drawn(t: int) -> pd.DataFrame:
    return _draws({(pid, t): ["Lactate", "WBC"] for pid in IDS})


# --- The policy -----------------------------------------------------------------------------------


def test_band_keeps_every_drawn_panel_inside_the_band_and_skips_all_outside() -> None:
    policy = BandSkipPolicy(threshold=0.5, delta=0.25, panels_config=PANELS)
    policy.bind(_all_drawn(4))
    # distances to 0.5: 0.25 (edge, kept), 0.25 (edge, kept), 0.5, 0 (at the threshold), 1.0
    step = _scored(_step(4, IDS), [0.75, 0.25, 1.0, 0.5, -0.5])
    both = frozenset({"LACTATE", "CBC"})
    assert policy.decide(step) == {"p000000": both, "p000001": both, "p000003": both}


def test_a_score_exactly_at_the_threshold_is_kept_with_a_zero_band() -> None:
    policy = BandSkipPolicy(threshold=0.5, delta=0.0, panels_config=PANELS)
    policy.bind(_all_drawn(2))
    step = _scored(_step(2, IDS), [0.5, 0.5000001, 0.4999999, 0.5, 3.0])
    assert set(policy.decide(step)) == {"p000000", "p000003"}


def test_band_decides_only_at_draw_rows() -> None:
    policy = BandSkipPolicy(threshold=0.5, delta=10.0, panels_config=PANELS)
    policy.bind(_draws({("p000000", 3): ["Creatinine"]}))
    assert policy.decide(_scored(_step(2, ["p000000"]), [0.5])) == {}
    assert policy.decide(_scored(_step(3, ["p000000"]), [0.5])) == {"p000000": frozenset({"CHEM"})}


def test_an_infinite_band_decides_exactly_like_keep_all() -> None:
    draws = _draws(
        {(pid, t): ["Lactate"] for pid in IDS[:3] for t in (1, 4, 9)}
        | {("p000001", 6): ["WBC", "Bilirubin_total"]}
    )
    band, keep = BandSkipPolicy(0.5, math.inf, PANELS), KeepAllPolicy(PANELS)
    band.bind(draws)
    keep.bind(draws)
    rng = np.random.default_rng(0)
    for t in range(12):
        step = _scored(_step(t, IDS[:3]), list(rng.normal(0.0, 100.0, 3)))
        assert band.decide(step) == keep.decide(step)


def test_band_decisions_do_not_change_when_the_bound_values_are_permuted() -> None:
    # Only the panel sets of the draws may matter, never their values (ADR-0012, ADR-0014).
    rows = {(pid, t): ["Lactate", "WBC", "Creatinine"] for pid in IDS for t in (2, 5)}
    draws = _draws(rows)
    rng = np.random.default_rng(1)
    permuted = draws.copy()
    for lab in LABS:
        present = permuted[lab].notna().to_numpy()
        permuted.loc[present, lab] = rng.permutation(rng.normal(0.0, 50.0, present.sum()))
    assert (permuted[LABS].notna() == draws[LABS].notna()).all().all()
    a, b = BandSkipPolicy(0.5, 0.3, PANELS), BandSkipPolicy(0.5, 0.3, PANELS)
    a.bind(draws)
    b.bind(permuted)
    for t in range(8):
        step = _scored(_step(t, IDS), [0.1, 0.4, 0.5, 0.9, 2.0])
        assert a.decide(step) == b.decide(step)


def test_band_reads_only_the_score_of_the_step() -> None:
    a, b = BandSkipPolicy(0.5, 0.3, PANELS), BandSkipPolicy(0.5, 0.3, PANELS)
    for policy in (a, b):
        policy.bind(_all_drawn(1))
    quiet = _scored(_step(1, IDS), [0.1, 0.4, 0.5, 0.9, 2.0])
    loud = _scored(_step(1, IDS, {"HR": [180.0] * 5}), [0.1, 0.4, 0.5, 0.9, 2.0])
    loud = Step(1, loud.view, loud.features, loud.scores, loud.alarms + 1)
    assert a.decide(quiet) == b.decide(loud)


def test_a_nan_score_at_a_draw_is_refused() -> None:
    policy = BandSkipPolicy(0.5, 0.3, PANELS)
    policy.bind(_all_drawn(1))
    with pytest.raises(ValueError, match="score"):
        policy.decide(_scored(_step(1, IDS), [0.1, np.nan, 0.5, 0.9, 2.0]))


@pytest.mark.parametrize(
    ("threshold", "delta"), [(0.5, -0.1), (0.5, float("nan")), (float("nan"), 0.1), (0.5, True)]
)
def test_band_refuses_a_bad_threshold_or_band(threshold, delta) -> None:
    with pytest.raises(ValueError, match="threshold|band"):
        BandSkipPolicy(threshold, delta, PANELS)


def test_band_reads_draws_and_reveals_one_row() -> None:
    policy = BandSkipPolicy(0.5, 0.3, PANELS)
    assert policy.needs_record is True and policy.lookback_rows == 1 and policy.name == "BAND_SKIP"
    with pytest.raises(RuntimeError, match="bind"):
        policy.decide(_step(0, ["p000000"]))


def test_in_the_engine_a_wide_band_predicts_like_as_recorded_and_a_narrow_one_skips() -> None:
    hours = toy_record()
    recorded = _replay(hours, AsRecordedPolicy(PANELS))
    wide = _replay(hours, BandSkipPolicy(THRESHOLD, math.inf, PANELS))
    pd.testing.assert_frame_equal(wide.predictions, recorded.predictions)
    pd.testing.assert_frame_equal(wide.requests, recorded.requests)
    narrow = _replay(hours, BandSkipPolicy(THRESHOLD, 0.05, PANELS))
    asked = narrow.requests.set_index([*KEYS, "panel"]).index
    assert asked.isin(recorded.requests.set_index([*KEYS, "panel"]).index).all()
    assert len(asked) < len(recorded.requests)
    # all or nothing per draw row: a kept row requests every panel drawn there
    per_row = recorded.requests.groupby(KEYS)["panel"].apply(frozenset)
    kept = narrow.requests.groupby(KEYS)["panel"].apply(frozenset)
    assert (kept == per_row.loc[kept.index]).all()


# --- delta per fit: the (1 - q)-quantile of the training distances --------------------------------


def test_delta_is_the_one_minus_q_quantile_of_the_distances() -> None:
    d = np.array([4.0, 0.0, 2.0, 1.0, 3.0])
    # sorted 0..4: the 0.75-quantile (linear) is 3.0, the 0.5-quantile 2.0
    assert delta_for_skip_share(d, 0.25) == 3.0
    assert delta_for_skip_share(d, 0.5) == 2.0
    assert band_train_skip_share(d, 3.0) == pytest.approx(0.2)  # only 4 is outside
    assert band_train_skip_share(d, 2.0) == pytest.approx(0.4)  # 3 and 4


def test_ties_at_delta_are_kept_so_fewer_than_q_are_skipped() -> None:
    d = np.array([1.0, 1.0, 1.0, 1.0, 5.0])
    delta = delta_for_skip_share(d, 0.5)
    assert delta == 1.0
    assert band_train_skip_share(d, delta) == pytest.approx(0.2)


def test_q_zero_gives_an_infinite_band_and_nan_distances_are_ignored() -> None:
    assert delta_for_skip_share(np.array([0.5, 2.0]), 0.0) == math.inf
    assert delta_for_skip_share(np.array([0.0, np.nan, 2.0]), 0.5) == 1.0
    assert band_train_skip_share(np.array([0.0, np.nan, 2.0]), 1.0) == pytest.approx(0.5)


@pytest.mark.parametrize("q", [-0.1, 1.0, 1.5, True, "0.5", float("nan")])
def test_delta_refuses_a_share_outside_zero_to_one(q) -> None:
    with pytest.raises(ValueError, match="share"):
        delta_for_skip_share(np.array([1.0, 2.0]), q)


def test_delta_refuses_no_finite_distance() -> None:
    with pytest.raises(ValueError, match="draw row"):
        delta_for_skip_share(np.array([np.nan]), 0.5)


# --- The training rows of delta: out-of-fold scores at the training side's draw rows -------------


def _predictions() -> pd.DataFrame:
    """A stored predictions table of a mix setup with two outer folds.

    Outer fold 0 trains on A_1 and B_2 (their oof rows) and scores A_3; outer fold 1 trains on
    A_1 and A_3 and scores B_2."""
    rows = [
        # patient, hour, kind, outer_fold, score
        ("A_1", 0, "oof", 0, 0.9),
        ("A_1", 1, "oof", 0, 0.2),
        ("A_1", 2, "oof", 0, 0.6),
        ("B_2", 0, "oof", 0, 1.5),
        ("B_2", 1, "oof", 0, 0.4),
        ("A_3", 0, "scored", 0, 7.0),
        ("A_3", 1, "scored", 0, 8.0),
        ("A_1", 0, "oof", 1, 3.0),
        ("A_1", 1, "oof", 1, 3.0),
        ("A_1", 2, "oof", 1, 3.0),
        ("A_3", 0, "oof", 1, 3.0),
        ("A_3", 1, "oof", 1, 3.0),
        ("B_2", 0, "scored", 1, 9.0),
        ("B_2", 1, "scored", 1, 9.0),
    ]
    table = pd.DataFrame(rows, columns=["patient_id", "hour", "kind", "outer_fold", "score"])
    return table.assign(inner_fold=0, alarm=0)


DRAW_ROWS = {("A_1", 0), ("A_1", 2), ("B_2", 1), ("A_3", 0), ("A_3", 1)}


def test_the_training_distances_are_the_fold_oof_scores_at_draw_rows() -> None:
    d = band_training_distances(
        _predictions(), DRAW_ROWS, threshold=0.5, outer_fold=0, trained_ids={"A_1", "B_2"}
    )
    # A_1 rows 0 and 2 (0.9, 0.6) and B_2 row 1 (0.4); A_3 is fold 0's eval side, never used
    assert sorted(np.round(d, 12)) == [0.1, 0.1, 0.4]


def test_mix_fold_one_uses_only_its_own_training_side() -> None:
    d = band_training_distances(
        _predictions(), DRAW_ROWS, threshold=1.0, outer_fold=1, trained_ids={"A_1", "A_3"}
    )
    assert sorted(d) == [2.0, 2.0, 2.0, 2.0]  # A_1 rows 0, 2 and A_3 rows 0, 1, never B_2


def test_a_cross_hospital_setup_reads_the_oof_rows_without_an_outer_fold() -> None:
    table = _predictions()
    table = table[table["outer_fold"] == 0].assign(outer_fold=np.nan)
    d = band_training_distances(
        table, {("A_1", 0), ("A_3", 0)}, threshold=0.0, outer_fold=None, trained_ids={"A_1", "B_2"}
    )
    assert list(d) == [0.9]


def test_an_oof_row_outside_the_fit_training_side_is_refused() -> None:
    with pytest.raises(ValueError, match="training side"):
        band_training_distances(
            _predictions(), DRAW_ROWS, threshold=0.5, outer_fold=0, trained_ids={"A_1"}
        )


def test_a_training_draw_row_without_an_oof_score_is_refused() -> None:
    with pytest.raises(ValueError, match="no out-of-fold score"):
        band_training_distances(
            _predictions(), DRAW_ROWS | {("B_2", 5)}, 0.5, outer_fold=0, trained_ids={"A_1", "B_2"}
        )


# --- The one-sided band (side: low): skip only draws clearly below the threshold ------------------


def test_the_low_band_skips_only_far_below_and_keeps_everything_above() -> None:
    policy = BandSkipPolicy(threshold=0.5, delta=0.25, panels_config=PANELS, side="low")
    policy.bind(_all_drawn(4))
    # threshold - score: -0.25 (above, kept), 0.25 (edge, kept), -0.5 (above, kept), 0, 1.0 (skip)
    step = _scored(_step(4, IDS), [0.75, 0.25, 1.0, 0.5, -0.5])
    assert set(policy.decide(step)) == {"p000000", "p000001", "p000002", "p000003"}


def test_a_far_above_score_is_skipped_by_the_two_sided_band_and_kept_by_the_low_band() -> None:
    both = BandSkipPolicy(0.5, 0.1, PANELS)
    low = BandSkipPolicy(0.5, 0.1, PANELS, side="low")
    for p in (both, low):
        p.bind(_all_drawn(1))
    step = _scored(_step(1, IDS[:1]), [9.0])
    assert both.decide(step) == {}
    assert set(low.decide(step)) == {"p000000"}


def test_an_unknown_band_side_is_refused() -> None:
    with pytest.raises(ValueError, match="side"):
        BandSkipPolicy(0.5, 0.1, PANELS, side="high")


def test_the_low_training_distances_are_signed_threshold_minus_score() -> None:
    d = band_training_distances(
        _predictions(), DRAW_ROWS, 0.5, outer_fold=0, trained_ids={"A_1", "B_2"}, side="low"
    )
    # A_1 rows 0, 2 (0.9, 0.6) and B_2 row 1 (0.4): 0.5 - score
    assert sorted(np.round(d, 12)) == [-0.4, -0.1, 0.1]


def test_delta_is_never_below_zero_so_no_draw_at_or_above_the_threshold_is_skipped() -> None:
    # most training draw rows are above the threshold: the 0.25-quantile of the signed distances is
    # below 0, so δ is clipped to 0 and fewer than q are skipped
    d = np.array([-3.0, -2.0, -1.0, 0.5])
    delta = delta_for_skip_share(d, 0.75)
    assert delta == 0.0
    assert band_train_skip_share(d, delta) == 0.25
