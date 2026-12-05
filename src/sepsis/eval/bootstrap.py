"""Patient-bootstrap CIs of the final evaluation (M8-1; settings in `configs/final_eval.yaml`,
`bootstrap`). Computed afterwards from the saved run folders, never inside a run.

Each run's labels and predictions are reduced once to `MeasureParts`: per-patient numbers (utility
parts, detection, alarm hours, Brier sums) and the rows the ranking and calibration measures need,
each tagged with its patient. Every CI measure is a pure function of the parts and a `reps x
patients` matrix of draw counts (`sepsis.eval.measures.stratified_counts`): a patient drawn k times
counts k times. The driver draws the counts once per patient set, so every measure, and the paired
B2 - B0 differences, use the same resamples.

Definitions:
- utility, AUROC: as `sepsis.eval.measures` (the official scorer's, on the full sample).
- AUPRC: the scorer's step average precision over the logistic display value `to_probability`,
  ties forming one step; rows weighted by their patient's count. Equal to the scorer's AUPRC on
  the full sample while no value reaches exactly 1.0 (raw scores above ~36, ADR-0007).
- patient sensitivity: detected septic patients / septic patients, detected = the first alarm with
  dt >= dt_early has dt <= dt_late (lead time's definition). Patient specificity: non-septic
  patients never alarmed / non-septic patients.
- patient PPV: detected septic patients / every alarmed patient (non-septic patients alarmed, and
  septic patients alarmed but not detected: alarms only before dt_early or only after dt_late).
  NNE = 1 / PPV, its interval the inverted PPV bounds (no CI of its own).
- false alarm hours per patient-day: alarm hours of non-septic patients / (their hours / 24).
  Alarm hours, not alarm episodes.
- calibration on scored hours only (weight-0 hours, septic dt > dt_late, left out), of the display
  probability p = sigmoid(a + b * score) from the frozen Platt map (`fit_platt`, fitted once on
  training-side out-of-fold scores, `platt_from_oof`; never refitted per resample): the slope is b'
  of the weighted logistic recalibration logit P(y) = a' + b' * logit(p); the intercept
  (calibration-in-the-large) is a' with b' fixed to 1; Brier = weighted mean (p - y)^2; scaled
  Brier = 1 - Brier / (ybar * (1 - ybar)) with ybar the resample's prevalence.
Point estimates only: lead time median and quartiles, per-hour sensitivity/specificity, the
any-alarm share, the reliability curve (equal-count bins of p), labs per patient-day of
AS_RECORDED (the record's draws), and ICI / E50 / E90 (Austin & Steyerberg 2019): on the scored
hours, the LOWESS curve of the label on p (`statsmodels.nonparametric.lowess`, `frac`, `delta`
and `it` from `bootstrap.ici_lowess`), then the mean, median and 90th percentile of
|smoothed - p| over those hours. They are None where the smoother is undefined: a neighbourhood
of `frac` x hours with fewer than two weighted rows (`lowess_well_posed`), which only a display
probability with few distinct values (a rule score) can produce.

A resample can make a measure undefined (one class, or one display value, among its calibration
rows); the measure is then NaN for that draw, and the interval is taken over the finite draws,
with the number dropped reported beside it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from statsmodels.nonparametric.smoothers_lowess import lowess

from sepsis.eval.measures import (
    PatientParts,
    bootstrap_utility,
    patient_parts,
    percentile_ci,
    sensitivity_specificity,
    stratified_counts,
)
from sepsis.eval.scorer import align, to_probability
from sepsis.eval.threshold import ThresholdLeakError, pooled_training_side, training_side_patients
from sepsis.labels.onset import t_sepsis
from sepsis.labels.utility import UtilityConstants
from sepsis.replay.baselines import drawn_panels

KEYS = ["patient_id", "hour"]
NEWTON_STEPS = 100  # logistic fits converge in a handful of steps; this only caps a bad case
NEWTON_TOL = 1e-12


class PlattFitError(ValueError):
    """The Platt map has no finite maximum-likelihood fit on the given rows."""


# --- Parts ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasureParts:
    """One run's patients (sorted by id) and their rows, reduced for resampling."""

    patients: PatientParts
    detected: np.ndarray  # septic and detected
    alarmed: np.ndarray  # any alarm during the stay
    first_dt: np.ndarray  # dt of the first alarm at dt >= dt_early; NaN if none or not septic
    hours: np.ndarray
    alarm_hours: np.ndarray
    brier_sum: np.ndarray  # sum over scored hours of (p - y)^2
    scored_hours: np.ndarray
    positive_hours: np.ndarray  # scored hours with SepsisLabel 1
    rank_code: np.ndarray  # every row, ascending display value: its patient
    rank_y: np.ndarray
    rank_starts: np.ndarray  # first row of each group of equal display values
    cal_code: np.ndarray  # scored hours: patient, display logit, label
    cal_logit: np.ndarray
    cal_y: np.ndarray
    point: dict[str, Any]  # per-hour sensitivity/specificity and the any-alarm share


def _with_dt(merged: pd.DataFrame, constants: UtilityConstants) -> pd.DataFrame:
    onset = merged.groupby("patient_id", sort=False)["SepsisLabel"].transform(
        lambda s: t_sepsis(s.to_numpy())
    )
    dt = merged["hour"] - onset
    return merged.assign(dt=dt, scored=~(dt > constants.dt_late))


def measure_parts(
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    constants: UtilityConstants,
    platt: tuple[float, float],
) -> MeasureParts:
    """The parts of one scored patient set. `predictions`: `patient_id, hour, score, alarm`;
    `platt`: the frozen `(a, b)` of `fit_platt`."""
    merged = _with_dt(align(labels, predictions, ["score", "alarm"]), constants)
    patients = patient_parts(labels, predictions)
    code = pd.Index(patients.patient_id).get_indexer(merged["patient_id"])
    y = merged["SepsisLabel"].to_numpy(dtype=float)
    alarm = merged["alarm"].to_numpy(dtype=int)
    dt = merged["dt"].to_numpy(dtype=float)
    scored = merged["scored"].to_numpy(dtype=bool)
    logit = platt[0] + platt[1] * merged["score"].to_numpy(dtype=float)
    p = expit(logit)

    n = len(patients.patient_id)
    in_reach = (alarm == 1) & (dt >= constants.dt_early)
    first_dt = np.full(n, np.inf)
    np.minimum.at(first_dt, code[in_reach], dt[in_reach])
    first_dt[np.isinf(first_dt)] = np.nan

    def per_patient(values: np.ndarray) -> np.ndarray:
        return np.bincount(code, weights=values, minlength=n)

    prob = to_probability(merged["score"])
    order = np.argsort(prob, kind="stable")
    sorted_prob = prob[order]
    return MeasureParts(
        patients=patients,
        detected=patients.septic & (first_dt <= constants.dt_late),
        alarmed=per_patient(alarm.astype(float)) > 0,
        first_dt=np.where(patients.septic, first_dt, np.nan),
        hours=np.bincount(code, minlength=n),
        alarm_hours=per_patient(alarm.astype(float)),
        brier_sum=per_patient(np.where(scored, (p - y) ** 2, 0.0)),
        scored_hours=per_patient(scored.astype(float)),
        positive_hours=per_patient((scored & (y == 1)).astype(float)),
        rank_code=code[order],
        rank_y=y[order],
        rank_starts=np.flatnonzero(np.r_[True, sorted_prob[1:] != sorted_prob[:-1]]),
        cal_code=code[scored],
        cal_logit=logit[scored],
        cal_y=y[scored],
        point=sensitivity_specificity(labels, predictions, constants),
    )


# --- CI measures: f(parts, counts) -> one value per resample -------------------------------------


def _counts(counts: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.asarray(counts, dtype=float))


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def utility(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    return bootstrap_utility(parts.patients, _counts(counts))


def _grouped(parts: MeasureParts, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = c[parts.rank_code]
    pos = np.add.reduceat(w * parts.rank_y, parts.rank_starts)
    neg = np.add.reduceat(w * (1 - parts.rank_y), parts.rank_starts)
    return pos, neg  # per group of equal display values, ascending


def auroc(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    out = []
    for c in _counts(counts):
        pos, neg = _grouped(parts, c)
        below = np.cumsum(neg) - neg
        out.append((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))
    return np.asarray(out)


def weighted_auprc(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    out = []
    for c in _counts(counts):
        pos, neg = (g[::-1] for g in _grouped(parts, c))  # descending display value
        tp, fp = np.cumsum(pos), np.cumsum(neg)
        if pos.sum() == 0:  # no positive row drawn: average precision is undefined
            out.append(np.nan)
            continue
        precision = _ratio(tp, tp + fp)
        out.append(float(np.nansum(pos / pos.sum() * precision)))
    return np.asarray(out)


def patient_sensitivity(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    c = _counts(counts)
    return _ratio(c @ parts.detected, c @ parts.patients.septic)


def patient_specificity(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    c = _counts(counts)
    healthy = ~parts.patients.septic
    return _ratio(c @ (healthy & ~parts.alarmed), c @ healthy)


def patient_ppv(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    c = _counts(counts)
    return _ratio(c @ parts.detected, c @ parts.alarmed)


def false_alarm_hours_per_patient_day(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    c = _counts(counts)
    healthy = ~parts.patients.septic
    return _ratio(c @ (parts.alarm_hours * healthy), c @ (parts.hours * healthy) / 24)


def _newton(
    x: np.ndarray, y: np.ndarray, w: np.ndarray, offset: np.ndarray, slope: bool
) -> np.ndarray:
    """Weighted logistic MLE of logit P(y) = offset + a (+ b * x); returns (a, b) or (a,).

    All NaN when the MLE does not exist or is not reached: a singular Hessian (one value of x
    among the weighted rows), a non-finite step, or no convergence within `NEWTON_STEPS` (one
    class only, or separable rows)."""
    design = np.column_stack([np.ones_like(x), x]) if slope else np.ones((len(x), 1))
    beta = np.zeros(design.shape[1])
    failed = np.full(design.shape[1], np.nan)
    for _ in range(NEWTON_STEPS):
        mu = expit(offset + design @ beta)
        grad = design.T @ (w * (y - mu))
        hess = (design * (w * mu * (1 - mu))[:, None]).T @ design
        if np.linalg.cond(hess) > 1 / np.finfo(float).eps:
            return failed
        step = np.linalg.solve(hess, grad)
        if not np.isfinite(step).all():
            return failed
        beta += step
        if np.max(np.abs(step)) < NEWTON_TOL:
            return beta
    return failed


def fit_platt(scores: np.ndarray, y: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    """The Platt map: logistic regression of the label on the raw score, `weight`-0 rows left
    out. Returns `(a, b)` with display logit = a + b * score."""
    keep = np.asarray(weight, dtype=float) > 0
    s = np.asarray(scores, dtype=float)[keep]
    a, b = _newton(s, np.asarray(y, dtype=float)[keep], np.ones(keep.sum()), np.zeros(keep.sum()),
                   slope=True)  # fmt: skip
    return float(a), float(b)


def platt_from_oof(
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    split: pd.DataFrame,
    setup: str,
    constants: UtilityConstants,
) -> tuple[float, float]:
    """`fit_platt` on a final run's training-side out-of-fold scores, scored hours only
    (weight-0 hours, septic dt > dt_late, left out).

    `predictions`: a run folder's `predictions.parquet` of `setup` (only `kind == "oof"` rows are
    used); `split`: the split file. Raises `ThresholdLeakError` for any out-of-fold patient outside
    the setup's training side: the training hospital's dev part, or every dev patient for the
    pooled mix model (one map for both hospitals, as its one threshold)."""
    oof = predictions[predictions["kind"] == "oof"]
    allowed = (
        pooled_training_side(split) if setup == "mix" else training_side_patients(split, setup)
    )
    leaked = sorted(set(oof["patient_id"]) - allowed)
    if leaked:
        raise ThresholdLeakError(
            f"{len(leaked)} out-of-fold patients are outside the training side of {setup}, "
            f"e.g. {leaked[:3]}; the Platt map is fitted on the training side only"
        )
    own = labels[labels["patient_id"].isin(set(oof["patient_id"]))]
    merged = _with_dt(align(own, oof[[*KEYS, "score"]], ["score"]), constants)
    a, b = fit_platt(
        merged["score"].to_numpy(dtype=float),
        merged["SepsisLabel"].to_numpy(dtype=float),
        merged["scored"].to_numpy(dtype=float),
    )
    if not (np.isfinite(a) and np.isfinite(b)):
        raise PlattFitError(
            f"{setup}: the Platt map has no finite fit on these out-of-fold rows (a {a}, b {b}); "
            "calibration is never computed from a NaN map"
        )
    return a, b


def calibration_slope(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    zero = np.zeros(len(parts.cal_logit))
    return np.asarray(
        [
            _newton(parts.cal_logit, parts.cal_y, c[parts.cal_code], zero, slope=True)[1]
            for c in _counts(counts)
        ]
    )


def calibration_intercept(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            _newton(parts.cal_logit, parts.cal_y, c[parts.cal_code], parts.cal_logit, slope=False)[
                0
            ]
            for c in _counts(counts)
        ]
    )


def brier(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    c = _counts(counts)
    return _ratio(c @ parts.brier_sum, c @ parts.scored_hours)


def scaled_brier(parts: MeasureParts, counts: np.ndarray) -> np.ndarray:
    c = _counts(counts)
    prevalence = _ratio(c @ parts.positive_hours, c @ parts.scored_hours)
    return 1 - _ratio(brier(parts, c), prevalence * (1 - prevalence))


Measure = Callable[[MeasureParts, np.ndarray], np.ndarray]
CI_MEASURES: dict[str, Measure] = {
    "utility": utility,
    "auroc": auroc,
    "auprc": weighted_auprc,
    "patient_sensitivity": patient_sensitivity,
    "patient_specificity": patient_specificity,
    "patient_ppv": patient_ppv,
    "false_alarm_hours_per_patient_day": false_alarm_hours_per_patient_day,
    "calibration_intercept": calibration_intercept,
    "calibration_slope": calibration_slope,
    "brier": brier,
    "scaled_brier": scaled_brier,
}
PAIRED_MEASURES = ("utility", "auroc", "auprc", "patient_sensitivity")
# The CI measures that depend on the alarm; a secondary operating point (persistence alerts, a
# fixed trigger) changes only these. Ranking and calibration measures use the score alone.
ALARM_MEASURES = (
    "utility",
    "patient_sensitivity",
    "patient_specificity",
    "patient_ppv",
    "false_alarm_hours_per_patient_day",
)


# --- Point estimates ------------------------------------------------------------------------------


def lead_time_points(parts: MeasureParts) -> dict[str, float | None]:
    """Median and quartiles of the lead (-dt of the detecting alarm) over detected patients."""
    leads = -parts.first_dt[parts.detected]
    if not leads.size:
        return {"lead_h_median": None, "lead_h_p25": None, "lead_h_p75": None}
    return {
        "lead_h_median": float(np.quantile(leads, 0.5)),
        "lead_h_p25": float(np.quantile(leads, 0.25)),
        "lead_h_p75": float(np.quantile(leads, 0.75)),
    }


def reliability_curve(parts: MeasureParts, *, bins: int) -> pd.DataFrame:
    """Mean display probability and observed rate in `bins` equal-count bins of the scored
    hours, ordered by display probability."""
    order = np.argsort(parts.cal_logit, kind="stable")
    p, y = expit(parts.cal_logit[order]), parts.cal_y[order]
    rows = [
        {"bin": k, "mean_predicted": float(p[i].mean()), "observed": float(y[i].mean()),
         "rows": int(len(i))}
        for k, i in enumerate(np.array_split(np.arange(len(p)), bins))
        if len(i)
    ]  # fmt: skip
    return pd.DataFrame(rows)


def calibration_errors(predicted: np.ndarray, smoothed: np.ndarray) -> dict[str, float]:
    """ICI, E50 and E90 from the smoothed calibration curve at each hour: the mean, median and
    90th percentile (numpy's default linear interpolation, R's type 7) of |smoothed - predicted|."""
    error = np.abs(np.asarray(smoothed, dtype=float) - np.asarray(predicted, dtype=float))
    return {
        "ici": float(error.mean()),
        "e50": float(np.quantile(error, 0.5)),
        "e90": float(np.quantile(error, 0.9)),
    }


def _neighbours(n: int, frac: float) -> int:
    """statsmodels' neighbourhood size: int(frac * n), at least 2 and at most n."""
    return min(n, max(2, int(frac * n + 1e-10)))


def lowess_well_posed(x: np.ndarray, frac: float) -> bool:
    """True if every LOWESS neighbourhood (the k = frac * n nearest x) has at least two rows of
    positive tricube weight, i.e. rows strictly inside its radius.

    It fails exactly when (a) k or more rows share one x (radius 0), or (b) an x held by one row
    has k - 1 or more rows at its nearest distance (all on the radius, weight 0). statsmodels then
    returns NaN or the row's own label instead of a fit, so the curve would be meaningless."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return False
    k = _neighbours(len(x), frac)
    values, counts = np.unique(x, return_counts=True)
    if counts.max() >= k:
        return False
    for i in np.flatnonzero(counts == 1):
        left = values[i] - values[i - 1] if i > 0 else np.inf
        right = values[i + 1] - values[i] if i + 1 < len(values) else np.inf
        nearest = min(left, right)
        at_nearest = (counts[i - 1] if left == nearest else 0) + (
            counts[i + 1] if right == nearest else 0
        )
        if at_nearest >= k - 1:
            return False
    return True


def ici_points(parts: MeasureParts, settings: Mapping[str, Any]) -> dict[str, float | None]:
    """ICI / E50 / E90 of the display probability on the scored hours (`calibration_errors` of
    the LOWESS curve of the label on p). `settings`: `bootstrap.ici_lowess` (`frac`, `delta` in
    probability units, `it`). None where `lowess_well_posed` fails."""
    p, y = expit(parts.cal_logit), parts.cal_y
    if not lowess_well_posed(p, float(settings["frac"])):
        return {"ici": None, "e50": None, "e90": None}
    smoothed = lowess(
        y,
        p,
        frac=float(settings["frac"]),
        it=int(settings["it"]),
        delta=float(settings["delta"]),
        return_sorted=False,
    )
    return calibration_errors(p, smoothed)


def as_recorded_labs_per_patient_day(
    record: pd.DataFrame, panels_config: Mapping[str, Any]
) -> float:
    """Labs per patient-day of AS_RECORDED (ADR-0009): the record's draws (a panel P at row t
    where the cleaned record has a value of one of P's labs, `drawn_panels`) over its
    patient-hours / 24. `record`: the cleaned rows of the scored patients (every row is scored)."""
    if not len(record):
        raise ValueError("no scored patient-hours")
    draws = sum(len(panels) for panels in drawn_panels(record, panels_config).values())
    return draws / (len(record) / 24)


# --- Driver ---------------------------------------------------------------------------------------

SETTING_KEYS = {
    "resamples",
    "level",
    "seed",
    "measures",
    "paired",
    "reliability_bins",
    "ici_lowess",
}
LOWESS_KEYS = {"frac", "delta", "it"}


def validate_bootstrap_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `bootstrap` settings if valid; raise `ValueError` otherwise."""
    if not isinstance(settings, Mapping):
        raise ValueError("bootstrap must be a mapping")
    missing, unknown = sorted(SETTING_KEYS - set(settings)), sorted(set(settings) - SETTING_KEYS)
    if missing or unknown:
        raise ValueError(f"bootstrap: missing keys {missing}, unknown keys {unknown}")
    for key in ("resamples", "seed", "reliability_bins"):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int):
            raise ValueError(f"bootstrap.{key} must be an integer")
    if settings["resamples"] < 1 or settings["reliability_bins"] < 1:
        raise ValueError("bootstrap.resamples and bootstrap.reliability_bins must be >= 1")
    if not 0 < settings["level"] < 1:
        raise ValueError("bootstrap.level must be in (0, 1)")
    bad = sorted(set(settings["measures"]) - set(CI_MEASURES))
    if bad or not settings["measures"]:
        raise ValueError(f"bootstrap.measures: unknown measures {bad}; known {list(CI_MEASURES)}")
    bad = sorted(set(settings["paired"]) - set(PAIRED_MEASURES))
    if bad:
        raise ValueError(f"bootstrap.paired: {bad} not in {list(PAIRED_MEASURES)}")
    validate_lowess_settings(settings["ici_lowess"])
    return dict(settings)


def validate_lowess_settings(lowess_settings: Mapping[str, Any]) -> None:
    """Raise `ValueError` unless `bootstrap.ici_lowess` holds `frac` in (0, 1], `delta` >= 0 and
    an integer `it` >= 0."""
    if not isinstance(lowess_settings, Mapping) or set(lowess_settings) != LOWESS_KEYS:
        raise ValueError(f"bootstrap.ici_lowess must hold exactly the keys {sorted(LOWESS_KEYS)}")
    frac, delta, it = (lowess_settings[k] for k in ("frac", "delta", "it"))
    if isinstance(frac, bool) or not isinstance(frac, int | float) or not 0 < frac <= 1:
        raise ValueError("bootstrap.ici_lowess.frac must be in (0, 1]")
    if isinstance(delta, bool) or not isinstance(delta, int | float) or delta < 0:
        raise ValueError("bootstrap.ici_lowess.delta must be >= 0")
    if isinstance(it, bool) or not isinstance(it, int) or it < 0:
        raise ValueError("bootstrap.ici_lowess.it must be an integer >= 0")


def finite_interval(values: np.ndarray, *, level: float) -> dict[str, Any]:
    """The percentile interval over the finite draws, and how many draws were dropped (NaN: the
    measure is undefined on that resample)."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    ci = list(percentile_ci(values[finite], level=level)) if finite.any() else [None, None]
    return {"ci": ci, "dropped": int((~finite).sum())}


def _intervals(
    parts: MeasureParts, names: list[str], counts: np.ndarray, level: float
) -> dict[str, dict[str, Any]]:
    ones = np.ones((1, len(parts.patients.patient_id)))
    return {
        name: {
            "estimate": float(CI_MEASURES[name](parts, ones)[0]),
            **finite_interval(CI_MEASURES[name](parts, counts), level=level),
        }
        for name in names
    }


def _nne(ci: Mapping[str, Any]) -> dict[str, Any]:
    """NNE = 1 / PPV, its interval the inverted PPV bounds."""
    ppv = ci["patient_ppv"]
    inverse = [
        1 / v if v is not None and v > 0 else None
        for v in (ppv["estimate"], ppv["ci"][1], ppv["ci"][0])
    ]
    return {"estimate": inverse[0], "ci": inverse[1:]}


def _same_patients(parts: MeasureParts, other: MeasureParts, what: str) -> None:
    if not np.array_equal(parts.patients.patient_id, other.patients.patient_id):
        raise ValueError(f"{what} needs the same patients in both runs")


def bootstrap_measures(
    parts: MeasureParts,
    settings: Mapping[str, Any],
    *,
    reference: MeasureParts | None = None,
    secondary: Mapping[str, MeasureParts] | None = None,
    calibration_points: bool = True,
) -> dict[str, Any]:
    """Full-sample estimates and percentile CIs of `settings["measures"]`, NNE from the PPV
    bounds, the point-only measures, and (with `reference`, e.g. B0 on the same patients) the
    paired differences parts - reference of `settings["paired"]` on the same draws.

    `secondary`: other operating points of the same run on the same patients, by name (e.g. the
    persistence alerts, `sepsis.eval.operating_points`), each `measure_parts` of the run's
    predictions with its own `alarm`. Each gets the CIs of the listed alarm measures
    (`ALARM_MEASURES`), NNE and its alarm point estimates, on the same draws as `parts`.

    `calibration_points=False` leaves out ICI / E50 / E90 and the reliability curve (for parts
    whose score is not a display logit, e.g. a rule reference in M8-2)."""
    settings = validate_bootstrap_settings(settings)
    level = float(settings["level"])
    counts = stratified_counts(
        parts.patients.septic, reps=int(settings["resamples"]), seed=int(settings["seed"])
    )
    ci = _intervals(parts, list(settings["measures"]), counts, level)
    out: dict[str, Any] = {
        "resamples": int(settings["resamples"]),
        "level": level,
        "seed": int(settings["seed"]),
        "ci": ci,
    }
    if "patient_ppv" in ci:
        out["nne"] = _nne(ci)
    out["point"] = {**parts.point, **lead_time_points(parts)}
    if calibration_points:
        out["point"].update(ici_points(parts, settings["ici_lowess"]))
        out["point"]["reliability_curve"] = reliability_curve(
            parts, bins=int(settings["reliability_bins"])
        ).to_dict("records")
    if reference is not None:
        _same_patients(parts, reference, "a paired difference")
        paired = {}
        ones = np.ones((1, len(parts.patients.patient_id)))
        for name in settings["paired"]:
            f = CI_MEASURES[name]
            paired[name] = {
                "estimate": float(f(parts, ones)[0] - f(reference, ones)[0]),
                **finite_interval(f(parts, counts) - f(reference, counts), level=level),
            }
        out["paired"] = paired
    if secondary:
        names = [name for name in settings["measures"] if name in ALARM_MEASURES]
        out["secondary"] = {}
        for point_name, other in secondary.items():
            _same_patients(parts, other, f"the operating point {point_name!r}")
            other_ci = _intervals(other, names, counts, level)
            entry: dict[str, Any] = {"ci": other_ci}
            if "patient_ppv" in other_ci:
                entry["nne"] = _nne(other_ci)
            entry["point"] = {**other.point, **lead_time_points(other)}
            out["secondary"][point_name] = entry
    return out
