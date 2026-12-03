"""Reduction policies (M6-3, ADR-0012): keep or drop each draw the clinicians made.

KEEP_ALL keeps every draw, RANDOM_DROP drops each with a seeded chance, REDUCE keeps a draw iff its
VoI pays for its cost. All see the draws through `bind`, like AS_RECORDED, and reveal with a
look-back of 1, so a dropped draw is gone for good. Hand-built steps and toy records only.
"""

import numpy as np
import pandas as pd
import pytest
from feature_toy import toy_record
from test_replay_engine import PANELS, _replay

from sepsis.action.policy import Step
from sepsis.data.columns import LABS
from sepsis.data.panels import PANEL_NAMES
from sepsis.data.view import KEYS, ViewTable
from sepsis.replay.baselines import AsRecordedPolicy
from sepsis.replay.reduce import KeepAllPolicy, RandomDropPolicy, ReducePolicy, kept_panels

COSTS = dict.fromkeys(PANEL_NAMES, 1.0) | {"LACTATE": 2.0}


# --- kept_panels: keep iff VoI > lambda x cost ----------------------------------------------------


def test_a_drawn_panel_is_kept_iff_its_voi_pays_for_its_cost() -> None:
    voi = {"CBC": 0.3, "LACTATE": 0.1, "ABG": 0.9}
    # CBC 0.3 > 0.1 x 1: kept. LACTATE 0.1 > 0.1 x 2 fails: dropped. ABG was not drawn.
    assert kept_panels(frozenset({"CBC", "LACTATE"}), voi, 0.1, COSTS) == frozenset({"CBC"})


def test_a_voi_equal_to_the_price_or_nan_is_dropped() -> None:
    assert kept_panels(frozenset({"CBC"}), {"CBC": 0.1}, 0.1, COSTS) == frozenset()
    assert kept_panels(frozenset({"CBC"}), {"CBC": float("nan")}, -1.0, COSTS) == frozenset()


def test_a_negative_lambda_keeps_a_negative_voi_above_it() -> None:
    # lambda is a quantile of the training VoI per cost and is never clipped (ADR-0012).
    assert kept_panels(frozenset({"CBC"}), {"CBC": -0.01}, -0.02, COSTS) == frozenset({"CBC"})


def test_a_drawn_panel_without_a_voi_is_refused() -> None:
    with pytest.raises(ValueError, match="CBC"):
        kept_panels(frozenset({"CBC"}), {"ABG": 0.3}, 0.0, COSTS)


# --- Hand-built steps -----------------------------------------------------------------------------


def _draws(rows: dict[tuple[str, int], list[str]], n: int = 30) -> pd.DataFrame:
    """`patient_id, hour` and every lab column; a value at each (patient, hour) for the labs."""
    pids = sorted({pid for pid, _ in rows})
    table = pd.DataFrame(
        {"patient_id": np.repeat(pids, n), "hour": np.tile(np.arange(n), len(pids))}
    )
    for lab in LABS:
        table[lab] = np.nan
    for (pid, hour), labs in rows.items():
        table.loc[(table["patient_id"] == pid) & (table["hour"] == hour), labs] = 1.0
    return table


def _step(t: int, ids: list[str], features: dict[str, list[float]] | None = None) -> Step:
    keys = pd.DataFrame({"patient_id": ids, "hour": t})
    index = pd.Index(ids, name="patient_id")
    return Step(
        t=t,
        view=ViewTable(values=keys.copy(), lab_rows=keys.copy()),
        features=keys.assign(**(features or {})),
        scores=pd.Series(0.0, index=index, name="score"),
        alarms=pd.Series(0, index=index, name="alarm"),
    )


class FixedVoi:
    """Stub panel model: VoI is a fixed feature column; remembers what it was asked."""

    def __init__(self, column: str) -> None:
        self.column = column
        self.seen: list[pd.DataFrame] = []

    def voi(self, X: pd.DataFrame) -> np.ndarray:
        self.seen.append(X.copy())
        return X[self.column].to_numpy(dtype=float)


COLUMNS = ["v_" + p for p in PANEL_NAMES]


def _reduce(lam: float = 0.1) -> ReducePolicy:
    models = {p: FixedVoi("v_" + p) for p in PANEL_NAMES}
    return ReducePolicy(models, lam=lam, costs=COSTS, feature_columns=COLUMNS, panels_config=PANELS)


def _features(**per_panel: list[float]) -> dict[str, list[float]]:
    n = len(next(iter(per_panel.values())))
    return {c: per_panel.get(c[2:], [0.0] * n) for c in COLUMNS}


# --- The three policies ---------------------------------------------------------------------------


@pytest.mark.parametrize("make", [KeepAllPolicy, lambda p: RandomDropPolicy(0.5, 0, p), _reduce])
def test_every_reduction_policy_reads_draws_and_reveals_one_row(make) -> None:
    policy = make(PANELS) if make is not _reduce else _reduce()
    assert policy.needs_record is True and policy.lookback_rows == 1
    with pytest.raises(RuntimeError, match="bind"):
        policy.decide(_step(0, ["p000000"], _features(CBC=[0.0])))


def test_reduce_decides_only_drawn_panels_and_keeps_iff_voi_pays() -> None:
    policy = _reduce(lam=0.1)
    policy.bind(_draws({("p000000", 5): ["WBC", "Lactate"], ("p000001", 4): ["WBC"]}))
    # p000000 drew CBC and LACTATE at 5; p000001 drew nothing at 5. ABG pays but is not drawn.
    step = _step(
        5, ["p000000", "p000001"], _features(CBC=[0.3, 0.9], LACTATE=[0.1, 0.9], ABG=[0.9, 0.9])
    )
    assert policy.decide(step) == {"p000000": frozenset({"CBC"})}


def test_reduce_feeds_its_models_only_the_step_feature_rows_of_the_drawn_patients() -> None:
    policy = _reduce(lam=0.0)
    policy.bind(_draws({("p000001", 5): ["WBC"]}))
    step = _step(5, ["p000000", "p000001"], _features(CBC=[0.2, 0.4]) | {"SepsisLabel": [1, 1]})
    assert policy.decide(step) == {"p000001": frozenset({"CBC"})}
    seen = policy.models["CBC"].seen
    assert len(seen) == 1 and list(seen[0].columns) == COLUMNS
    expected = step.features.loc[step.features["patient_id"] == "p000001", COLUMNS]
    pd.testing.assert_frame_equal(seen[0], expected.reset_index(drop=True))
    assert all(not policy.models[p].seen for p in PANEL_NAMES if p != "CBC")


def test_reduce_does_not_depend_on_the_drawn_values() -> None:
    # The draws say where to decide; their values are never an input (ADR-0012).
    a, b = _reduce(), _reduce()
    draws = _draws({("p000000", 5): ["WBC"]})
    a.bind(draws)
    b.bind(draws.assign(WBC=draws["WBC"] * 50.0))
    step = _step(5, ["p000000"], _features(CBC=[0.3]))
    assert a.decide(step) == b.decide(step) == {"p000000": frozenset({"CBC"})}


def _random_run(q: float, seed: int, n: int = 2000) -> list[frozenset[str]]:
    policy = RandomDropPolicy(q, seed, PANELS)
    policy.bind(_draws({("p000000", h): ["WBC"] for h in range(n)}, n=n))
    return [policy.decide(_step(t, ["p000000"])).get("p000000", frozenset()) for t in range(n)]


def test_random_drop_keeps_about_one_minus_q_of_the_draws() -> None:
    kept = _random_run(0.25, seed=0)
    assert set(kept) <= {frozenset(), frozenset({"CBC"})}  # drawn panels only
    share = sum(bool(k) for k in kept) / len(kept)
    assert abs(share - 0.75) < 0.04


def test_random_drop_is_fixed_by_its_seed() -> None:
    assert _random_run(0.5, seed=3, n=300) == _random_run(0.5, seed=3, n=300)
    assert _random_run(0.5, seed=3, n=300) != _random_run(0.5, seed=4, n=300)


def test_random_drop_ignores_the_scores_and_features() -> None:
    a, b = RandomDropPolicy(0.5, 1, PANELS), RandomDropPolicy(0.5, 1, PANELS)
    draws = _draws({("p000000", t): ["WBC", "pH"] for t in range(20)})
    a.bind(draws)
    b.bind(draws)
    for t in range(20):
        quiet = _step(t, ["p000000"])
        loud = _step(t, ["p000000"], {"HR": [180.0]})
        loud = Step(t, loud.view, loud.features, loud.scores + 9.0, loud.alarms + 1)
        assert a.decide(quiet) == b.decide(loud)


@pytest.mark.parametrize("q", [-0.1, 1.5, True, "0.5"])
def test_random_drop_refuses_a_share_outside_the_unit_interval(q) -> None:
    with pytest.raises(ValueError, match="share"):
        RandomDropPolicy(q, 0, PANELS)


# --- In the replay engine, on toy records ---------------------------------------------------------


def test_keep_all_predicts_and_reveals_exactly_like_as_recorded() -> None:
    hours = toy_record()
    recorded, kept = _replay(hours, AsRecordedPolicy(PANELS)), _replay(hours, KeepAllPolicy(PANELS))
    pd.testing.assert_frame_equal(kept.predictions, recorded.predictions)
    pd.testing.assert_frame_equal(kept.reveal_rows, recorded.reveal_rows)
    pd.testing.assert_frame_equal(kept.requests, recorded.requests)
    assert set(kept.requests["status"]) == {"revealed"}


def test_a_dropped_draw_never_joins_the_view() -> None:
    hours = toy_record()
    recorded = _replay(hours, AsRecordedPolicy(PANELS))
    every = _replay(hours, RandomDropPolicy(0.5, 0, PANELS))
    asked = every.requests.set_index([*KEYS, "panel"]).index
    drawn = recorded.requests.set_index([*KEYS, "panel"]).index
    assert asked.isin(drawn).all() and len(asked) < len(drawn)  # draws only, some dropped
    assert set(every.requests["status"]) == {"revealed"}
    reveal = every.reveal_rows.set_index(KEYS)
    for pid, hour, panel in drawn.difference(asked):
        labs = [lab for lab in PANELS["panels"][panel]["labs"] if lab in reveal.columns]
        assert reveal.loc[(pid, hour), labs].isna().all()


def test_the_reduction_policies_import_no_labels_loaders_or_fitting() -> None:
    # They get the draws through bind and fitted models from run_policies; nothing else.
    from test_import_guard import SRC, _imports

    path = SRC / "sepsis" / "replay" / "reduce.py"
    ours = {n for n in _imports(path, "sepsis.replay.reduce") if n.startswith("sepsis")}
    allowed = ("sepsis.action.policy.", "sepsis.data.panels.", "sepsis.replay.baselines.")
    assert ours and all(name.startswith(allowed) for name in ours), ours
