"""Calibration of the risk model (M8-2, issue #98 A; ADR-0013). Pure functions; the driver is
`sepsis.eval.m82`.

- **Utility calibration** of the raw score: the risk model regresses U1 - U0 (ADR-0001), so its
  own scale is checked first. Scored rows (target weight > 0) are sorted by score and cut into
  equal-count bins; per bin the mean score and the weighted mean realised U1 - U0. Where the
  binned mean first rises through 0 (linear interpolation between the two bins' mean scores) is
  the score at which an alarm starts to pay on average; the tuned threshold's offset from it is
  a symptom of calibration-in-the-large error on the utility scale.
- **Display probability**: the Platt map logit p = a + b * score (`sepsis.eval.bootstrap.
  fit_platt`) fitted to `SepsisLabel` on the training side's out-of-fold scores only, scored hours
  only, one map per fit: one per cross-hospital setup, one per mix outer fold (that fold's inner
  out-of-fold rows, i.e. the fold's training side). The map must be increasing (b > 0). It is a
  display value only: the alarm stays `score > threshold` (ADR-0007) and `check_alarms_unchanged`
  guards that.
- Calibration metrics (intercept, slope, Brier, scaled Brier with CIs; ICI / E50 / E90 and the
  reliability curve as points) are `sepsis.eval.bootstrap`'s, computed on the display logit of each
  row (`display_logit_predictions`, then `measure_parts(..., IDENTITY)`), so a mix row is judged by
  its own fold's map.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from sepsis.eval.bootstrap import platt_from_oof
from sepsis.eval.threshold import ThresholdLeakError, training_side_patients
from sepsis.labels.utility import UtilityConstants

IDENTITY = (0.0, 1.0)  # a + b * score = score: `measure_parts` on a display logit
KEYS = ["patient_id", "hour"]
Fit = int | None  # the mix outer fold, or None for a cross-hospital setup
PlattMap = tuple[float, float]


# --- Utility calibration --------------------------------------------------------------------------


def utility_calibration_curve(
    score: np.ndarray, utility_diff: np.ndarray, weight: np.ndarray, *, bins: int
) -> pd.DataFrame:
    """Equal-count bins of the scored rows (weight > 0) by score: `bin, rows, score_min,
    score_max, mean_score` (weighted) and `mean_utility_diff` (weighted mean realised U1 - U0)."""
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError(f"bins must be an integer >= 1, got {bins!r}")
    w = np.asarray(weight, dtype=float)
    keep = w > 0
    s, u, w = np.asarray(score, float)[keep], np.asarray(utility_diff, float)[keep], w[keep]
    order = np.argsort(s, kind="stable")
    s, u, w = s[order], u[order], w[order]
    rows = []
    for k, i in enumerate(np.array_split(np.arange(len(s)), bins)):
        if not len(i):
            continue
        rows.append(
            {
                "bin": k,
                "rows": int(len(i)),
                "score_min": float(s[i].min()),
                "score_max": float(s[i].max()),
                "mean_score": float(np.average(s[i], weights=w[i])),
                "mean_utility_diff": float(np.average(u[i], weights=w[i])),
            }
        )
    columns = ["bin", "rows", "score_min", "score_max", "mean_score", "mean_utility_diff"]
    return pd.DataFrame(rows, columns=columns)


def zero_crossing(curve: pd.DataFrame) -> float | None:
    """The score where the binned mean U1 - U0 first rises from <= 0 to > 0, linearly
    interpolated between the two bins' mean scores; None if it never does."""
    x = curve["mean_score"].to_numpy(dtype=float)
    m = curve["mean_utility_diff"].to_numpy(dtype=float)
    for i in range(len(m) - 1):
        if m[i] <= 0 < m[i + 1]:
            return float(x[i] + (0 - m[i]) * (x[i + 1] - x[i]) / (m[i + 1] - m[i]))
    return None


def threshold_position(curve: pd.DataFrame, threshold: float) -> dict[str, float | None]:
    """The tuned threshold, the zero crossing and threshold - crossing (None without one)."""
    crossing = zero_crossing(curve)
    return {
        "threshold": float(threshold),
        "zero_crossing": crossing,
        "threshold_minus_crossing": None if crossing is None else float(threshold) - crossing,
    }


# --- Platt maps per fit ---------------------------------------------------------------------------


def _fit_of(value: Any) -> Fit:
    return None if value is None or pd.isna(value) else int(value)


def fit_thresholds(entries: Sequence[Mapping[str, Any]]) -> dict[Fit, float]:
    """`thresholds.json` of a setup folder as {fit: threshold}."""
    return {_fit_of(e["outer_fold"]): float(e["threshold"]) for e in entries}


def fit_maps(
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    split: pd.DataFrame,
    setup: str,
    constants: UtilityConstants,
) -> dict[Fit, PlattMap]:
    """The Platt map of every fit of a dev run's setup, from its out-of-fold rows only.

    Cross-hospital: one map, `platt_from_oof` (training hospital's dev part). Mix: one map per
    outer fold k, on the out-of-fold rows with `outer_fold == k`; raises `ThresholdLeakError` if
    any of them belongs to a patient outside fold k's training side (the patients fold k scores).
    `predictions`: the setup folder's `predictions.parquet` (`kind`, `outer_fold`, `score`)."""
    oof = predictions[predictions["kind"] == "oof"]
    if setup != "mix":
        return {None: platt_from_oof(labels, oof, split, setup, constants)}
    maps: dict[Fit, PlattMap] = {}
    for fold in sorted(int(f) for f in oof["outer_fold"].unique()):
        rows = oof[oof["outer_fold"].astype(int) == fold]
        leaked = sorted(set(rows["patient_id"]) - training_side_patients(split, "mix", fold))
        if leaked:
            raise ThresholdLeakError(
                f"mix outer fold {fold}: {len(leaked)} out-of-fold patients are outside the "
                f"fold's training side, e.g. {leaked[:3]}"
            )
        maps[fold] = platt_from_oof(labels, rows, split, "mix", constants)
    return maps


# --- Display probability --------------------------------------------------------------------------


def _row_maps(predictions: pd.DataFrame, maps: Mapping[Fit, PlattMap]) -> np.ndarray:
    """(a, b) per row from its fit (`outer_fold`, None or absent for cross-hospital)."""
    for fit, (_, b) in maps.items():
        if not b > 0:
            raise ValueError(f"the Platt map of fit {fit} is not increasing (b = {b})")
    return _per_row(predictions, maps, "Platt map")


def _per_row(predictions: pd.DataFrame, by_fit: Mapping[Fit, Any], what: str) -> np.ndarray:
    """`by_fit[fit]` of each row's fit (`outer_fold`; None or absent: the cross-hospital fit)."""
    folds = predictions.get("outer_fold", pd.Series(None, index=predictions.index, dtype=object))
    missing = folds.isna().to_numpy()
    width = np.size(next(iter(by_fit.values()))) if by_fit else 1
    out = np.full((len(predictions), width), np.nan)
    for fit, rows in [(_fit_of(v), (folds == v).to_numpy() & ~missing)
                      for v in pd.unique(folds[~missing])] + [(None, missing)]:  # fmt: skip
        if not rows.any():
            continue
        if fit not in by_fit:
            raise ValueError(f"no {what} for fit {fit}")
        out[rows] = by_fit[fit]
    return out


def display_logit_predictions(
    predictions: pd.DataFrame, maps: Mapping[Fit, PlattMap]
) -> pd.DataFrame:
    """A copy with `score` replaced by each row's display logit a + b * score (its own fit's map),
    `alarm` untouched: give it to `measure_parts` with `IDENTITY` for the calibration measures."""
    ab = _row_maps(predictions, maps)
    return predictions.assign(score=ab[:, 0] + ab[:, 1] * predictions["score"].to_numpy(float))


def with_display_probability(
    predictions: pd.DataFrame, maps: Mapping[Fit, PlattMap]
) -> pd.DataFrame:
    """A copy with `display_probability` = sigmoid(a + b * score) of each row's fit; nothing else
    changes (the alarm stays `score > threshold`)."""
    logit = display_logit_predictions(predictions, maps)["score"].to_numpy(dtype=float)
    return predictions.assign(display_probability=expit(logit))


def check_alarms_unchanged(
    before: pd.DataFrame,
    after: pd.DataFrame,
    thresholds: Mapping[Fit, float],
    maps: Mapping[Fit, PlattMap],
) -> None:
    """Raise `ValueError` unless `after` holds the rows and `alarm` of `before`, and each alarm
    is exactly "display probability > the display probability of the fit's threshold"
    (sigmoid(a + b * threshold) of the row's own fit): the display never changes an alarm
    (ADR-0013 §3). `after` needs `display_probability`."""
    a = before.sort_values(KEYS)[[*KEYS, "alarm"]].reset_index(drop=True)
    b = after.sort_values(KEYS)[[*KEYS, "alarm"]].reset_index(drop=True)
    if not a.equals(b):
        raise ValueError("the display probability changed an alarm or the scored rows")
    ab = _row_maps(after, maps)
    threshold = _per_row(after, thresholds, "threshold")[:, 0]
    p_threshold = expit(ab[:, 0] + ab[:, 1] * threshold)
    shown = after["display_probability"].to_numpy(dtype=float) > p_threshold
    if not np.array_equal(shown.astype(int), after["alarm"].to_numpy(dtype=int)):
        raise ValueError(
            "an alarm differs from display probability > the display probability of the threshold"
        )


def calibration_record(
    setup: str,
    training_side: str,
    thresholds: Mapping[Fit, float],
    maps: Mapping[Fit, PlattMap],
) -> dict[str, Any]:
    """`calibration.json` of one dev setup: per fit, its frozen threshold and Platt map."""
    fits = []
    for fit in sorted(thresholds, key=lambda f: -1 if f is None else f):
        a, b = maps[fit]
        fits.append({"outer_fold": fit, "threshold": thresholds[fit], "platt": {"a": a, "b": b}})
    return {
        "setup": setup,
        "training_side": training_side,
        "alarm": "score > threshold",
        "display_probability": "sigmoid(a + b * score)",
        "platt_fitted_on": "training-side out-of-fold scores of the fit, scored hours only",
        "fits": fits,
    }
