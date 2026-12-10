"""Final-evaluation measures (M8-1): sensitivity/specificity at the threshold, prediction time per
patient-hour, per-patient utility parts and the stratified draws of the patient bootstrap.
Hand-worked examples. No real patient data."""

import numpy as np
import pandas as pd
import pytest

from sepsis.config import load_yaml
from sepsis.eval.measures import (
    patient_parts,
    percentile_ci,
    seconds_per_patient_hour,
    sensitivity_specificity,
    stratified_counts,
)
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants


def _table(rows: dict[str, tuple[list[int], list[int]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labels and predictions from {patient: (SepsisLabel per hour, alarm per hour)}."""
    labels, preds = [], []
    for pid, (label, alarm) in rows.items():
        keys = {"patient_id": pid, "hour": range(len(label))}
        labels.append(pd.DataFrame({**keys, "SepsisLabel": label}))
        preds.append(pd.DataFrame({**keys, "score": np.array(alarm, float), "alarm": alarm}))
    return pd.concat(labels, ignore_index=True), pd.concat(preds, ignore_index=True)


# --- Sensitivity and specificity at the threshold ------------------------------------------------


def _alarms(n: int, at: list[int]) -> list[int]:
    return [int(h in at) for h in range(n)]


def _label(n: int, first: int | None) -> list[int]:
    return [0] * n if first is None else [0] * first + [1] * (n - first)


# The official windows (configs/labels.yaml): dt_early = -12, dt_late = 3; t_sepsis = first
# label-1 row + 6, dt = row - t_sepsis.
LABELS = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))


def test_sensitivity_and_specificity_per_hour_and_per_patient() -> None:
    labels, preds = _table(
        {
            # t_sepsis 10: rows 14, 15 have dt 4, 5 > dt_late (weight 0, not scored). Its only
            # alarm is row 15 (dt 5): too late, so not detected, but alarmed during the stay.
            "S1": (_label(16, 4), _alarms(16, [15])),
            # t_sepsis 6: alarm at row 3 (dt -3): detected.
            "S2": (_label(8, 0), _alarms(8, [3])),
            # t_sepsis 22: alarm at row 5 (dt -17 < dt_early) only: not detected, alarmed.
            "S3": (_label(24, 16), _alarms(24, [5])),
            "N": (_label(4, None), _alarms(4, [0])),  # non-septic, alarmed
        }
    )
    m = sensitivity_specificity(labels, preds, LABELS)
    # Label-1 hours with weight 1: S1 rows 4..13 (10), S2 rows 0..7 (8), S3 rows 16..23 (8) = 26;
    # alarmed: S2 row 3 only (S1 row 15 is weight 0).
    assert m["hour_sensitivity"] == pytest.approx(1 / 26)
    assert m["positive_hours"] == 26
    # Label-0 hours: S1 rows 0..3 (4), S3 rows 0..15 (16), N (4) = 24; alarmed: S3 row 5, N row 0.
    assert m["hour_specificity"] == pytest.approx(22 / 24)
    assert m["negative_hours"] == 24
    assert m["patient_sensitivity"] == pytest.approx(1 / 3)  # detected: S2 only
    assert m["patient_any_alarm_share"] == pytest.approx(3 / 3)  # every septic stay alarmed
    assert m["patient_specificity"] == pytest.approx(0.0)  # N alarmed
    assert (m["septic_patients"], m["non_septic_patients"]) == (3, 1)


def test_an_alarm_at_dt_late_still_detects() -> None:
    # t_sepsis 6; row 9 has dt 3 = dt_late: the last hour that detects.
    labels, preds = _table({"S": (_label(12, 0), _alarms(12, [9]))})
    assert sensitivity_specificity(labels, preds, LABELS)["patient_sensitivity"] == 1.0
    labels, preds = _table({"S": (_label(12, 0), _alarms(12, [10]))})
    assert sensitivity_specificity(labels, preds, LABELS)["patient_sensitivity"] == 0.0


def test_sensitivity_is_none_without_a_septic_patient() -> None:
    labels, preds = _table({"P2": ([0, 0, 0], [0, 0, 1])})
    m = sensitivity_specificity(labels, preds, LABELS)
    assert m["hour_sensitivity"] is None and m["patient_sensitivity"] is None
    assert m["patient_any_alarm_share"] is None
    assert m["hour_specificity"] == pytest.approx(2 / 3)


# --- Prediction time per patient-hour ------------------------------------------------------------


def test_seconds_per_patient_hour_uses_the_scored_models_only() -> None:
    folds = pd.DataFrame(
        {
            "kind": ["oof", "oof", "scored"],
            "predict_rows": [100, 100, 400],
            "predict_seconds": [9.0, 9.0, 2.0],
        }
    )
    assert seconds_per_patient_hour(folds) == pytest.approx(2.0 / 400)


def test_seconds_per_patient_hour_pools_every_scored_model() -> None:
    folds = pd.DataFrame(
        {"kind": ["scored", "scored"], "predict_rows": [100, 300], "predict_seconds": [1.0, 1.0]}
    )
    assert seconds_per_patient_hour(folds) == pytest.approx(2.0 / 400)


# --- Per-patient utility parts ------------------------------------------------------------------


def test_a_non_septic_patient_loses_005_per_alarm_and_adds_no_span() -> None:
    labels, preds = _table({"N": ([0, 0, 0, 0, 0], [1, 0, 1, 1, 0])})
    parts = patient_parts(labels, preds)
    assert parts.gain.tolist() == pytest.approx([-0.15])
    assert parts.span.tolist() == pytest.approx([0.0])
    assert parts.septic.tolist() == [False]


# --- Stratified resampling and CIs ----------------------------------------------------------------


def test_stratified_counts_keep_each_stratum_size() -> None:
    septic = np.array([True, False, False, True, False])
    counts = stratified_counts(septic, reps=200, seed=0)
    assert counts.shape == (200, 5)
    assert (counts[:, septic].sum(axis=1) == 2).all()
    assert (counts[:, ~septic].sum(axis=1) == 3).all()
    assert (counts >= 0).all() and counts.max() > 1  # with replacement
    np.testing.assert_array_equal(counts, stratified_counts(septic, reps=200, seed=0))
    assert not np.array_equal(counts, stratified_counts(septic, reps=200, seed=1))


def test_percentile_ci() -> None:
    # 0..100: the 5th and 95th percentiles are 5 and 95.
    assert percentile_ci(np.arange(101.0), level=0.9) == pytest.approx((5.0, 95.0))
    with pytest.raises(ValueError, match="level"):
        percentile_ci(np.arange(3.0), level=1.0)
