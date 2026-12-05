"""Alarm burden (M8-2, issue #98 C). Pure functions over the parts of `sepsis.eval.bootstrap`.

Per patient set and alarm (the primary alarm, or the 3-of-5 persistence alert of
`sepsis.eval.operating_points`):
- **alarm episode**: a run of consecutive alarm rows of one patient (rows, never across
  patients);
- `alarmed_share`: patients with any alarm / patients;
- `episodes_per_alarmed_patient`: alarm episodes / alarmed patients;
- `re_alarm_rate`: (alarm episodes - alarmed patients) / alarmed patients, the episodes after
  each alarmed patient's first, per alarmed patient;
- `patient_ppv` (`sepsis.eval.bootstrap.patient_ppv`: detected septic / alarmed patients) and
  `nne_first_crossing` = 1 / PPV (its CI: the inverted PPV bounds, `bootstrap_measures`' `nne`);
- `episodes_per_detected_septic_patient` (NNE at every crossing): alarm episodes that start on a
  scored hour (`scored_episodes`: every hour of a non-septic patient, dt <= dt_late for a septic
  one; the scorer ignores later hours) / detected septic patients;
- `false_alarm_hours_per_patient_day`, `detected_share` (patient sensitivity) and the lead time
  (median, p25, p75 over detected) as `sepsis.eval.bootstrap` defines them.
A ratio with a zero denominator is None. Labs per patient-day of AS_RECORDED come from
`sepsis.eval.bootstrap.as_recorded_labs_per_patient_day`. Their CIs (PPV and NNE, false-alarm
hours, detected share) are `bootstrap_measures`'s; the episode measures are point estimates.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sepsis.eval.bootstrap import (
    MeasureParts,
    _with_dt,
    false_alarm_hours_per_patient_day,
    lead_time_points,
    patient_ppv,
    patient_sensitivity,
)
from sepsis.eval.scorer import align
from sepsis.labels.utility import UtilityConstants

KEYS = ["patient_id", "hour"]


def alarm_episodes(predictions: pd.DataFrame) -> pd.Series:
    """Alarm episodes per patient (index `patient_id`, sorted): the number of rows with `alarm`
    1 whose previous row of the same patient is not an alarm (or that start the stay)."""
    ordered = predictions.sort_values(KEYS, kind="stable")
    alarm = ordered["alarm"].to_numpy(dtype=int)
    previous = ordered.groupby("patient_id", sort=False)["alarm"].shift(1, fill_value=0)
    starts = (alarm == 1) & (previous.to_numpy(dtype=int) == 0)
    return (
        pd.Series(starts.astype(int), index=ordered["patient_id"].to_numpy())
        .groupby(level=0)
        .sum()
        .rename("episodes")
    )


def scored_episodes(
    labels: pd.DataFrame, predictions: pd.DataFrame, constants: UtilityConstants
) -> pd.Series:
    """Alarm episodes per patient (index `patient_id`, sorted) that start on a scored hour: not
    a septic hour with dt > dt_late. `labels`: `patient_id, hour, SepsisLabel`."""
    merged = _with_dt(align(labels, predictions, ["score", "alarm"]), constants)
    alarm = merged["alarm"].to_numpy(dtype=int)
    previous = merged.groupby("patient_id", sort=False)["alarm"].shift(1, fill_value=0)
    starts = (alarm == 1) & (previous.to_numpy(dtype=int) == 0) & merged["scored"].to_numpy()
    return (
        pd.Series(starts.astype(int), index=merged["patient_id"].to_numpy())
        .groupby(level=0)
        .sum()
        .rename("scored_episodes")
    )


def episodes_of(episodes: pd.Series, parts: MeasureParts) -> np.ndarray:
    """`episodes` in the order of `parts.patients.patient_id`; raises unless the patients match."""
    ids = parts.patients.patient_id
    if set(episodes.index) != set(ids):
        raise ValueError("the episodes and the parts must hold the same patients")
    return episodes.reindex(ids).to_numpy(dtype=float)


def _value(x: np.ndarray) -> float | None:
    v = float(np.asarray(x).ravel()[0])
    return v if np.isfinite(v) else None


def _ratio(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


def burden_points(parts: MeasureParts, episodes: np.ndarray, scored: np.ndarray) -> dict[str, Any]:
    """The burden measures of one patient set and alarm (see the module docstring). `episodes`
    and `scored`: `alarm_episodes` and `scored_episodes` in the parts' patient order
    (`episodes_of`)."""
    ones = np.ones((1, len(parts.patients.patient_id)))
    alarmed = int(parts.alarmed.sum())
    detected = int(parts.detected.sum())
    total = int(np.asarray(episodes).sum())
    total_scored = int(np.asarray(scored).sum())
    ppv = _value(patient_ppv(parts, ones))
    return {
        "patients": int(len(parts.patients.patient_id)),
        "septic_patients": int(parts.patients.septic.sum()),
        "alarmed_patients": alarmed,
        "alarmed_share": _ratio(alarmed, len(parts.patients.patient_id)),
        "alarm_episodes": total,
        "episodes_per_alarmed_patient": _ratio(total, alarmed),
        "re_alarm_rate": _ratio(total - alarmed, alarmed),
        "patient_ppv": ppv,
        "nne_first_crossing": None if not ppv else 1 / ppv,
        "scored_alarm_episodes": total_scored,
        "episodes_per_detected_septic_patient": _ratio(total_scored, detected),
        "false_alarm_hours_per_patient_day": _value(false_alarm_hours_per_patient_day(parts, ones)),
        "detected_share": _value(patient_sensitivity(parts, ones)),
        **lead_time_points(parts),
    }
