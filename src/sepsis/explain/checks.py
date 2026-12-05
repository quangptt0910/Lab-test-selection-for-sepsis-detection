"""Offline checks of the explanations (M8-2, issue #98 D3). Reported whether they pass or fail.

- **Additivity**: TreeSHAP contributions plus the bias equal the raw score, within `atol`.
- **Deletion test** on alarm hours: set the k features with the largest contributions (the ones
  pushing the score up, `ICULOS` excluded as on the card) to NaN, as LightGBM sees a missing
  value, and report the mean score drop and the share of alarms cleared (score <= threshold);
  the same for k features drawn at random (ICULOS excluded), `random_repeats` times from
  `numpy.random.default_rng(seed)`. Drivers that matter should drop the score more than random.
- **Hour-to-hour consistency**: over pairs of rows t - 1, t of one patient, the summed change of
  the contributions minus the score change (0 by additivity, reported as the largest residual);
  and over the alarm onsets among them, the share whose top changed driver (largest |change|,
  ICULOS excluded) is of each kind (`sepsis.explain.cards.feature_kind`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sepsis.explain.cards import BIAS, TIME_FEATURE, contributions, feature_kind


def additivity(model: Any, X: pd.DataFrame, *, atol: float) -> dict[str, Any]:
    """Largest |sum of contributions + bias - raw score| over the rows of `X`."""
    if not len(X):
        return {"rows": 0, "max_abs_error": None, "atol": atol, "passed": None}
    total = contributions(model, X).sum(axis=1).to_numpy()
    error = float(np.max(np.abs(total - np.asarray(model.predict(X), dtype=float))))
    return {"rows": len(X), "max_abs_error": error, "atol": atol, "passed": error <= atol}


def _deleted(X: pd.DataFrame, columns: np.ndarray) -> pd.DataFrame:
    """`X` with, in each row i, the columns `columns[i]` (indices) set to NaN."""
    values = X.to_numpy(dtype=float, copy=True)
    values[np.arange(len(X))[:, None], columns] = np.nan
    return pd.DataFrame(values, columns=X.columns, index=X.index)


def deletion_test(
    model: Any,
    X: pd.DataFrame,
    *,
    k: int,
    threshold: float,
    random_repeats: int,
    seed: int,
) -> dict[str, Any]:
    """Top-k vs random-k deletion on the rows of `X` (alarm hours)."""
    candidates = np.array([i for i, c in enumerate(X.columns) if c != TIME_FEATURE])
    if not 1 <= k <= len(candidates):
        raise ValueError(f"k must be in 1..{len(candidates)}, got {k}")
    out: dict[str, Any] = {"rows": len(X), "k": k, "random_repeats": random_repeats}
    if not len(X):
        return {**out, **dict.fromkeys(
            ["top_k_mean_score_drop", "random_k_mean_score_drop", "top_k_cleared_share",
             "random_k_cleared_share"])}  # fmt: skip
    base = np.asarray(model.predict(X), dtype=float)
    contrib = contributions(model, X).drop(columns=BIAS).to_numpy()[:, candidates]
    top = candidates[np.argsort(-contrib, axis=1, kind="stable")[:, :k]]
    after = np.asarray(model.predict(_deleted(X, top)), dtype=float)
    gen = np.random.default_rng(seed)
    drops, cleared = [], []
    for _ in range(random_repeats):
        pick = candidates[np.argsort(gen.random((len(X), len(candidates))), axis=1)[:, :k]]
        scores = np.asarray(model.predict(_deleted(X, pick)), dtype=float)
        drops.append(base - scores)
        cleared.append(scores <= threshold)
    return {
        **out,
        "top_k_mean_score_drop": float(np.mean(base - after)),
        "random_k_mean_score_drop": float(np.mean(drops)) if drops else None,
        "top_k_cleared_share": float(np.mean(after <= threshold)),
        "random_k_cleared_share": float(np.mean(cleared)) if cleared else None,
    }


def hour_to_hour(
    model: Any, previous: pd.DataFrame, now: pd.DataFrame, *, onset: np.ndarray, atol: float
) -> dict[str, Any]:
    """Consistency over row pairs (`previous` row i is the row before `now` row i, same
    patient); `onset[i]`: row i of `now` is an alarm onset (alarm at t, none at t - 1)."""
    onset = np.asarray(onset, dtype=bool)
    if not (len(previous) == len(now) == len(onset)):
        raise ValueError("previous, now and onset need one entry per pair")
    if not len(now):
        return {"pairs": 0, "onsets": 0, "max_abs_residual": None, "atol": atol, "passed": None,
                "onset_top_changed_driver_share": {}}  # fmt: skip
    delta = contributions(model, now).to_numpy() - contributions(model, previous).to_numpy()
    change = np.asarray(model.predict(now), float) - np.asarray(model.predict(previous), float)
    residual = float(np.max(np.abs(delta.sum(axis=1) - change)))
    names = [c for c in now.columns if c != TIME_FEATURE]
    index = [list(now.columns).index(c) for c in names]
    top = np.argmax(np.abs(delta[onset][:, index]), axis=1)
    kinds = pd.Series([feature_kind(names[i]) for i in top], dtype=object)
    shares = kinds.value_counts(normalize=True).sort_index()
    return {
        "pairs": len(now),
        "onsets": int(onset.sum()),
        "max_abs_residual": residual,
        "atol": atol,
        "passed": residual <= atol,
        "onset_top_changed_driver_share": {str(k): float(v) for k, v in shares.items()},
    }
