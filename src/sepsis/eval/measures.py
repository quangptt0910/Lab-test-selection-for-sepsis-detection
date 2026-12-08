"""Measures of the final evaluation (M8-1) beside the official scorer's five values.

- Sensitivity and specificity at the frozen threshold, per hour (truth: `SepsisLabel`, weight-0
  hours left out) and per patient (detected: first alarm from dt_early on is at dt <= dt_late).
- Prediction time per patient-hour, from the runner's recorded predict seconds of the scored models.
- The building blocks of the patient bootstrap (`sepsis.eval.bootstrap`): per-patient utility parts
  from the scorer's own `compute_prediction_utility` (`sepsis.eval.threshold.patient_utilities`),
  `gain` = observed - inaction and `span` = best - inaction, so a resample's normalized utility is
  sum(count * gain) / sum(count * span); draws stratified by septic; percentile intervals.

Pure functions: the only file read is the official scorer (hash-checked, `official_scorer`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sepsis.eval.scorer import align, official_scorer
from sepsis.eval.threshold import patient_utilities
from sepsis.labels.onset import t_sepsis
from sepsis.labels.utility import UtilityConstants


def _share(hits: int, total: int) -> float | None:
    return None if total == 0 else hits / total


def sensitivity_specificity(
    labels: pd.DataFrame, predictions: pd.DataFrame, constants: UtilityConstants
) -> dict[str, Any]:
    """Sensitivity and specificity of the alarms, per hour and per patient, with their counts.

    `labels`: `patient_id, hour, SepsisLabel`; `predictions`: `patient_id, hour, score, alarm`,
    complete records (`sepsis.eval.scorer.align`); `constants` from `configs/labels.yaml`.
    - Per hour: truth is `SepsisLabel`. Septic hours with dt > dt_late (target weight 0, which the
      scorer ignores) are left out of the sensitivity; every label-0 hour counts for specificity.
    - Per patient: a septic patient is detected when its first alarm with dt >= dt_early has
      dt <= dt_late (lead time's `lead_detected_share`, `sepsis.replay.clinical`); specificity is
      the share of non-septic patients never alarmed. `patient_any_alarm_share` (any alarm during
      the stay of a septic patient) is reported beside it under its own name.
    A share with no case is None. dt counts rows from t_sepsis (first label-1 row + 6).
    """
    merged = align(labels, predictions, ["score", "alarm"])
    y = merged["SepsisLabel"].to_numpy(dtype=int)
    alarm = merged["alarm"].to_numpy(dtype=int)
    onset = merged.groupby("patient_id", sort=False)["SepsisLabel"].transform(
        lambda s: t_sepsis(s.to_numpy())
    )
    dt = (merged["hour"] - onset).to_numpy(dtype=float)  # NaN for non-septic patients
    scored_positive = (y == 1) & ~(dt > constants.dt_late)
    in_reach = (alarm == 1) & (dt >= constants.dt_early)
    per_patient = (
        pd.DataFrame(
            {
                "patient_id": merged["patient_id"],
                "y": y,
                "alarm": alarm,
                "first_dt": np.where(in_reach, dt, np.nan),
            }
        )
        .groupby("patient_id")
        .agg(y=("y", "max"), alarm=("alarm", "max"), first_dt=("first_dt", "min"))
    )
    septic = per_patient["y"] == 1
    alarmed = per_patient["alarm"] == 1
    detected = septic & (per_patient["first_dt"] <= constants.dt_late)
    return {
        "hour_sensitivity": _share(
            int((alarm[scored_positive] == 1).sum()), int(scored_positive.sum())
        ),
        "hour_specificity": _share(int((alarm[y == 0] == 0).sum()), int((y == 0).sum())),
        "patient_sensitivity": _share(int(detected.sum()), int(septic.sum())),
        "patient_any_alarm_share": _share(int((septic & alarmed).sum()), int(septic.sum())),
        "patient_specificity": _share(int((~septic & ~alarmed).sum()), int((~septic).sum())),
        "positive_hours": int(scored_positive.sum()),
        "negative_hours": int((y == 0).sum()),
        "septic_patients": int(septic.sum()),
        "non_septic_patients": int((~septic).sum()),
    }


def seconds_per_patient_hour(folds: pd.DataFrame) -> float:
    """Predict seconds per scored patient-hour, pooled over the scored models of a setup
    (`SetupResult.folds`, `kind == "scored"`)."""
    scored = folds[folds["kind"] == "scored"]
    rows = float(scored["predict_rows"].sum())
    if rows == 0:
        raise ValueError("no scored patient-hours")
    return float(scored["predict_seconds"].sum()) / rows


# --- Patient bootstrap ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatientParts:
    """Per patient, sorted by id: septic stay, observed - inaction and best - inaction utility."""

    patient_id: np.ndarray
    septic: np.ndarray
    gain: np.ndarray
    span: np.ndarray


def patient_parts(labels: pd.DataFrame, predictions: pd.DataFrame) -> PatientParts:
    """Each patient's utility parts under its alarms, from the official scorer."""
    merged = align(labels, predictions, ["score", "alarm"])
    scorer = official_scorer()
    ids, septic, gain, span = [], [], [], []
    for pid, rows in merged.groupby("patient_id", sort=True):
        y = rows["SepsisLabel"].to_numpy(dtype=np.int8)
        inaction, best, gains = patient_utilities(scorer, y.tobytes())
        ids.append(pid)
        septic.append(bool(y.any()))
        gain.append(float(gains[rows["alarm"].to_numpy(dtype=int) == 1].sum()))
        span.append(best - inaction)
    return PatientParts(
        np.asarray(ids), np.asarray(septic, dtype=bool), np.asarray(gain), np.asarray(span)
    )


def stratified_counts(septic: np.ndarray, *, reps: int, seed: int) -> np.ndarray:
    """`reps` x patients draw counts: each resample draws, with replacement, as many septic
    patients from the septic ones and as many non-septic from the non-septic ones as there are."""
    septic = np.asarray(septic, dtype=bool)
    gen = np.random.default_rng(seed)
    counts = np.zeros((reps, len(septic)), dtype=np.int64)
    for stratum in (septic, ~septic):
        idx = np.flatnonzero(stratum)
        k = len(idx)
        if not k:
            continue
        draws = gen.integers(0, k, size=(reps, k)) + (np.arange(reps)[:, None] * k)
        counts[:, idx] = np.bincount(draws.ravel(), minlength=reps * k).reshape(reps, k)
    return counts


def bootstrap_utility(parts: PatientParts, counts: np.ndarray) -> np.ndarray:
    """Normalized utility of each resample (one row of `counts` per resample). Draws from
    `stratified_counts` always hold as many septic patients as the sample, so span > 0 whenever
    the sample has a septic patient; the check below guards other counts."""
    counts = np.asarray(counts, dtype=float)
    span = counts @ parts.span
    if (span == 0).any():
        raise ValueError("a resample drew no septic patient: normalized utility is undefined")
    return (counts @ parts.gain) / span


def percentile_ci(values: np.ndarray, *, level: float) -> tuple[float, float]:
    """The two-sided percentile interval of the resampled values."""
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    low, high = np.quantile(np.asarray(values, dtype=float), [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)
