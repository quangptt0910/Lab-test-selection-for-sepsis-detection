"""Rank-weighted checks of a predicted value, with a patient bootstrap (VoI screen, ADR-0011 §5).

From the RATE framework (Yadlowsky et al., JASA 2025): rows are ranked by a predicted value and
judged on their true value.
- TOC(q): the mean true value of the top q share of rows minus the mean of all rows. The VoI
  learnability check is TOC(0.1) > 0.
- AUTOC: the TOC averaged over every depth k = 1..n, which weights the top of the ranking most and
  has more power when few rows carry the value.

Rows of one patient are correlated, so uncertainty comes from resampling whole patients. Pure
functions; no project imports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd


def _ranked(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """True values in order of decreasing prediction. Rows with equal predictions share their
    mean true value, so the order of tied rows (often patient order) cannot bias the curve."""
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if true.shape != pred.shape or true.ndim != 1 or not len(true):
        raise ValueError("true and pred must be non-empty 1-D arrays of one length")
    order = np.argsort(-pred, kind="stable")
    ranked, keys = true[order], pred[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    sizes = np.diff(np.r_[starts, len(keys)])
    return np.repeat(np.add.reduceat(ranked, starts) / sizes, sizes)


def tied_share(pred: np.ndarray) -> float:
    """The share of rows whose prediction equals another row's."""
    _, counts = np.unique(np.asarray(pred, dtype=float), return_counts=True)
    return float(counts[counts > 1].sum() / counts.sum())


def toc(true: np.ndarray, pred: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    """TOC(q) for each q: the top max(1, round(q * n)) rows, as the learnability check counts."""
    ranked = _ranked(true, pred)
    n = len(ranked)
    top_means = np.cumsum(ranked) / np.arange(1, n + 1)
    depth = [min(n, max(1, int(round(q * n)))) for q in qs]
    return np.array([top_means[k - 1] for k in depth]) - ranked.mean()


def autoc(true: np.ndarray, pred: np.ndarray) -> float:
    """(1/n) * sum over k = 1..n of (mean of the top k - mean of all)."""
    ranked = _ranked(true, pred)
    top_means = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(top_means.mean() - ranked.mean())


def patient_bootstrap(
    groups: np.ndarray,
    stat: Callable[[np.ndarray], float | np.ndarray],
    *,
    reps: int,
    rng: int | np.random.Generator,
) -> np.ndarray:
    """`stat` on `reps` resamples: patients drawn with replacement, each drawn patient's rows
    taken once per draw. `stat` gets the row positions of one resample and returns a number or a
    1-D array; the result has one row per resample."""
    codes, uniques = pd.factorize(np.asarray(groups))
    if not len(uniques):
        raise ValueError("no patients to resample")
    gen = np.random.default_rng(rng)
    rows = np.arange(len(codes))
    out = []
    for _ in range(reps):
        counts = np.bincount(gen.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
        out.append(stat(np.repeat(rows, counts[codes])))
    return np.asarray(out, dtype=float)


def normal_ci(estimate: float, se: float, level: float) -> tuple[float, float]:
    """estimate -/+ z * se, z the two-sided normal quantile of `level`."""
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    z = NormalDist().inv_cdf(0.5 + level / 2)
    return estimate - z * se, estimate + z * se
