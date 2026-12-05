"""Risk-model calibration of M8-2 (`sepsis.eval.calibration`, ADR-0013): utility calibration of
the raw score, the display probability (Platt map per fit, training-side out-of-fold rows only),
and that the display probability never changes an alarm. Hand-worked examples; no patient data."""

import math

import numpy as np
import pandas as pd
import pytest

from sepsis.config import load_yaml
from sepsis.eval.calibration import (
    IDENTITY,
    check_alarms_unchanged,
    display_logit_predictions,
    fit_maps,
    fit_thresholds,
    threshold_position,
    utility_calibration_curve,
    with_display_probability,
    zero_crossing,
)
from sepsis.eval.threshold import ThresholdLeakError
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants

C = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))

# --- Utility calibration --------------------------------------------------------------------------


def test_the_curve_bins_scored_rows_by_score_into_equal_counts() -> None:
    # The weight-0 row (score 0.4) is left out, as the scorer ignores it; 5 rows -> bins of 3 and 2.
    curve = utility_calibration_curve(
        np.array([0.6, 0.1, 0.4, 0.3, 0.2, 0.5]),
        np.array([3.0, -1.0, 2.0, 0.0, -1.0, 1.0]),
        np.array([1, 1, 0, 1, 1, 1]),
        bins=2,
    )
    assert curve["rows"].tolist() == [3, 2]
    assert curve["mean_score"].tolist() == pytest.approx([0.2, 0.55])
    assert curve["mean_utility_diff"].tolist() == pytest.approx([-2 / 3, 2.0])
    assert curve["score_min"].tolist() == pytest.approx([0.1, 0.5])
    assert curve["score_max"].tolist() == pytest.approx([0.3, 0.6])


def test_the_zero_crossing_interpolates_the_first_upward_sign_change() -> None:
    curve = pd.DataFrame({"mean_score": [0.2, 0.55], "mean_utility_diff": [-2 / 3, 2.0]})
    # 0.2 + (2/3) * 0.35 / (8/3) = 0.2875
    assert zero_crossing(curve) == pytest.approx(0.2875)


def test_no_zero_crossing_when_the_curve_never_rises_through_zero() -> None:
    assert zero_crossing(pd.DataFrame({"mean_score": [0, 1], "mean_utility_diff": [1, 2]})) is None
    assert zero_crossing(pd.DataFrame({"mean_score": [0, 1], "mean_utility_diff": [-1, 0]})) is None


def test_the_threshold_position_is_its_offset_from_the_crossing() -> None:
    curve = pd.DataFrame({"mean_score": [0.2, 0.55], "mean_utility_diff": [-2 / 3, 2.0]})
    out = threshold_position(curve, 0.3)
    assert out["zero_crossing"] == pytest.approx(0.2875)
    assert out["threshold"] == 0.3
    assert out["threshold_minus_crossing"] == pytest.approx(0.0125)
    none = threshold_position(pd.DataFrame({"mean_score": [0], "mean_utility_diff": [1]}), 0.3)
    assert none["zero_crossing"] is None and none["threshold_minus_crossing"] is None


# --- Platt maps per fit ---------------------------------------------------------------------------


def _one_row_patients(rows: list[tuple[str, int, float, int, int]]):
    """(patient, fold, oof score, label, outer fold of the oof row): one-hour patients, all dev,
    hospital A. A one-hour septic patient (label 1 at row 0, t_sepsis 6) is a scored hour."""
    split = pd.DataFrame(
        {
            "patient_id": [r[0] for r in rows],
            "hospital": "A",
            "septic": [r[3] for r in rows],
            "split": "dev",
            "fold": [r[1] for r in rows],
        }
    )
    labels = pd.DataFrame(
        {"patient_id": [r[0] for r in rows], "hour": 0, "SepsisLabel": [r[3] for r in rows]}
    )
    predictions = pd.DataFrame(
        {
            "patient_id": [r[0] for r in rows],
            "hour": 0,
            "kind": "oof",
            "outer_fold": [r[4] for r in rows],
            "inner_fold": [r[1] for r in rows],
            "score": [r[2] for r in rows],
        }
    )
    return split, labels, predictions


def _rows(prefix: str, fold: int, outer: int, at_one: tuple[int, int]):
    """At score 0: one positive, one negative (P = 1/2, so a = 0); at score 1: `at_one` = (pos,
    neg), so b = log(pos / neg)."""
    out = [(f"{prefix}0p", fold, 0.0, 1, outer), (f"{prefix}0n", fold, 0.0, 0, outer)]
    pos, neg = at_one
    out += [(f"{prefix}1p{i}", fold, 1.0, 1, outer) for i in range(pos)]
    out += [(f"{prefix}1n{i}", fold, 1.0, 0, outer) for i in range(neg)]
    return out


def test_mix_gets_one_platt_map_per_outer_fold_from_that_folds_oof_rows() -> None:
    # Outer fold 0's out-of-fold rows are patients of fold 1 (3:1 at score 1 -> b = log 3);
    # outer fold 1's are patients of fold 0 (4:1 -> b = log 4).
    split, labels, predictions = _one_row_patients(
        _rows("f1_", fold=1, outer=0, at_one=(3, 1)) + _rows("f0_", fold=0, outer=1, at_one=(4, 1))
    )
    maps = fit_maps(labels, predictions, split, "mix", C)
    assert set(maps) == {0, 1}
    assert maps[0] == pytest.approx((0.0, math.log(3)), abs=1e-9)
    assert maps[1] == pytest.approx((0.0, math.log(4)), abs=1e-9)


def test_a_cross_hospital_setup_gets_one_map() -> None:
    split, labels, predictions = _one_row_patients(_rows("a", fold=0, outer=None, at_one=(3, 1)))
    predictions["outer_fold"] = None
    maps = fit_maps(labels, predictions, split, "A_to_B", C)
    assert list(maps) == [None]
    assert maps[None] == pytest.approx((0.0, math.log(3)), abs=1e-9)


def test_a_mix_map_refuses_an_oof_row_of_the_folds_own_patients() -> None:
    # A patient of fold 0 among outer fold 0's out-of-fold rows: it is scored by that fold.
    split, labels, predictions = _one_row_patients(
        _rows("f1_", fold=1, outer=0, at_one=(3, 1)) + [("own", 0, 0.5, 1, 0)]
    )
    with pytest.raises(ThresholdLeakError):
        fit_maps(labels, predictions, split, "mix", C)


def test_the_maps_ignore_scored_rows() -> None:
    split, labels, predictions = _one_row_patients(_rows("a", fold=0, outer=None, at_one=(3, 1)))
    predictions["outer_fold"] = None
    # A scored row of a patient outside the training side would raise if it were used.
    extra = pd.DataFrame(
        {"patient_id": ["b"], "hour": [0], "kind": ["scored"], "outer_fold": [None],
         "inner_fold": [-1], "score": [9.0]}
    )  # fmt: skip
    maps = fit_maps(labels, pd.concat([predictions, extra], ignore_index=True), split, "A_to_B", C)
    assert maps[None] == pytest.approx((0.0, math.log(3)), abs=1e-9)


def test_thresholds_are_read_per_fit() -> None:
    entries = [{"outer_fold": "0", "threshold": 0.1}, {"outer_fold": "1", "threshold": 0.2}]
    assert fit_thresholds(entries) == {0: 0.1, 1: 0.2}
    assert fit_thresholds([{"outer_fold": None, "threshold": 0.3}]) == {None: 0.3}


# --- Display probability --------------------------------------------------------------------------


def _scored() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": ["p", "p", "q", "q"],
            "hour": [0, 1, 0, 1],
            "outer_fold": [0, 0, 1, 1],
            "score": [0.0, 0.5, 0.0, 0.5],
            "alarm": [0, 1, 0, 1],
        }
    )


def test_the_display_probability_uses_each_rows_own_fit() -> None:
    out = with_display_probability(_scored(), {0: (-1.0, 2.0), 1: (0.0, 4.0)})
    expected = [1 / (1 + math.exp(1.0)), 0.5, 0.5, 1 / (1 + math.exp(-2.0))]
    assert out["display_probability"].tolist() == pytest.approx(expected)
    assert display_logit_predictions(_scored(), {0: (-1.0, 2.0), 1: (0.0, 4.0)})[
        "score"
    ].tolist() == pytest.approx([-1.0, 0.0, 0.0, 2.0])


MAPS = {0: (-1.0, 2.0), 1: (0.0, 4.0)}
THRESHOLDS = {0: 0.25, 1: 0.25}


def test_the_display_probability_never_changes_an_alarm() -> None:
    before = _scored()
    after = with_display_probability(before, MAPS)
    assert after["alarm"].tolist() == before["alarm"].tolist()
    assert before.columns.tolist() == ["patient_id", "hour", "outer_fold", "score", "alarm"]
    # The alarm is also "display probability > the threshold's display probability", per fit.
    check_alarms_unchanged(before, after, THRESHOLDS, MAPS)
    cut = after["outer_fold"].map(
        {k: 1 / (1 + math.exp(-(a + b * THRESHOLDS[k]))) for k, (a, b) in MAPS.items()}
    )
    assert (after["display_probability"] > cut).astype(int).tolist() == before["alarm"].tolist()


def test_a_changed_alarm_is_caught() -> None:
    before = _scored()
    after = with_display_probability(before, MAPS)
    with pytest.raises(ValueError, match="alarm"):
        check_alarms_unchanged(before, after.assign(alarm=[1, 1, 0, 1]), THRESHOLDS, MAPS)


def test_a_display_probability_from_another_map_is_caught() -> None:
    # Made with MAPS; checked against fold 1's map (-3, 4): p(threshold) = sigmoid(-2) = 0.12, so
    # q's row 0 (p 0.5 under MAPS, no alarm) would read as above the threshold.
    before = _scored()
    after = with_display_probability(before, MAPS)
    with pytest.raises(ValueError, match="display probability"):
        check_alarms_unchanged(before, after, THRESHOLDS, {0: (-1.0, 2.0), 1: (-3.0, 4.0)})


def test_a_non_increasing_map_is_refused() -> None:
    with pytest.raises(ValueError, match="increasing"):
        with_display_probability(_scored(), {0: (0.0, -1.0), 1: (0.0, 1.0)})


def test_a_row_without_a_map_is_refused() -> None:
    with pytest.raises(ValueError, match="no Platt map"):
        with_display_probability(_scored(), {0: (0.0, 1.0)})


def test_a_cross_hospital_row_takes_the_single_map() -> None:
    scored = _scored().assign(outer_fold=None)
    out = display_logit_predictions(scored, {None: (1.0, 2.0)})
    assert out["score"].tolist() == pytest.approx([1.0, 2.0, 1.0, 2.0])
    assert display_logit_predictions(scored, {None: IDENTITY})["score"].tolist() == [0, 0.5, 0, 0.5]
