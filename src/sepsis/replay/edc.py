"""Expected decision change (EDC) of a clinician draw (M9-1 Tier 3, ADR-0014 §5). Pure functions.

At a draw of panel P at row t, EDC_P(t) is the share of K plausible values of P at t that would
give a different alarm at row t + 1 than skipping the draw. The plausible values come from a lab
forecaster (one LightGBM regressor per lab on the draw feature row, the *drop* view at t) plus a
residual bootstrap: sample k = mean forecast + one out-of-fold residual row of the same panel, the
same row for every lab of the panel (it keeps the labs' correlation), clipped to the plausible
range of `configs/cleaning.yaml`. Only labs recorded at t are replaced.

Each draw becomes K + 2 copies of its record up to t + 1 (`injected_variants`): 0 *drop* (P's
values at t hidden, `counterfactual_reveal_rows(scope="draw", with_request=False)`), 1 *keep* (as
recorded), 2 .. K + 1 the samples written into row t and revealed at t + 1 as recorded. The feature
row at t + 1 of each copy is built from its view only (`variant_rows_t1`); a sample is never shown
at t. EDC and the true next-row flip (keep vs drop) come out of the same pass.

Analysis only: the screen (`sepsis.replay.edc_screen`) runs on the training side, never on the
eval side or a test part. EDC is a screen signal, not a feature.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from sepsis.data.view import validate_reveal_rows, view_table
from sepsis.eval.rate import autoc, patient_bootstrap, toc
from sepsis.eval.tables import KEYS
from sepsis.features.builder import build_features
from sepsis.labels.voi import DECISION_KEYS, counterfactual_reveal_rows, make_copies
from sepsis.replay.voi_screen import _interval, _verdict
from sepsis.risk.gbm import REFUSED_PARAMS

CONFIG_KEYS = {
    "id",
    "source_run",
    "targets_config",
    "stability_config",
    "samples",
    "n_per_panel",
    "chunk_draws",
    "seed",
    "forecaster",
    "coverage_interval",
    "toc_q",
    "bootstrap",
    "true_value",
    "min_setups",
    "note",
    "provenance",
}
# The setups of ADR-0004 the decision counts: A_to_B, B_to_A, mix_to_A, mix_to_B.
N_SETUPS = 4
# The gate is on what the scorer pays, a hard gain (ADR-0014 §5), never a soft target.
HARD_GAIN = re.compile(r"^gain_h[0-9]+$")
VARIANT_DROP, VARIANT_KEEP, FIRST_SAMPLE = 0, 1, 2


@dataclass(frozen=True)
class EdcConfig:
    """`configs/edc_screen.yaml`, checked."""

    id: str
    source_run: str
    targets_config: Path
    stability_config: Path
    samples: int
    n_per_panel: int
    chunk_draws: int
    seed: int
    forecaster: dict[str, Any]
    coverage_interval: tuple[float, float]
    toc_q: tuple[float, ...]
    reps: int
    bootstrap_seed: int
    ci: float
    true_value: str
    min_setups: int


def _count(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _share(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 < value < 1


def load_edc_config(raw: Mapping[str, Any]) -> EdcConfig:
    if not isinstance(raw, Mapping) or set(raw) != CONFIG_KEYS:
        raise ValueError(f"the EDC screen config needs exactly the keys {sorted(CONFIG_KEYS)}")
    forecaster = raw["forecaster"]
    if not isinstance(forecaster, Mapping):
        raise ValueError("forecaster must be a mapping of LightGBM parameters")
    refused = sorted(REFUSED_PARAMS & set(forecaster))
    if refused:
        raise ValueError(f"forecaster: {refused} are set by the code (seed from `seed`), not here")
    interval = raw["coverage_interval"]
    if (
        not isinstance(interval, list)
        or len(interval) != 2
        or not all(_share(q) for q in interval)
        or not interval[0] < interval[1]
    ):
        raise ValueError(f"coverage_interval must be [lo, hi] with 0 < lo < hi < 1: {interval!r}")
    qs = raw["toc_q"]
    if not isinstance(qs, list) or not qs or not all(_share(q) or q == 1 for q in qs):
        raise ValueError("toc_q must be a non-empty list of shares in (0, 1]")
    boot = raw["bootstrap"]
    if not isinstance(boot, Mapping) or set(boot) != {"reps", "seed", "ci"}:
        raise ValueError("bootstrap needs exactly the keys reps, seed, ci")
    if not _share(boot["ci"]):
        raise ValueError(f"bootstrap.ci must be in (0, 1), got {boot['ci']!r}")
    if not HARD_GAIN.match(str(raw["true_value"])):
        raise ValueError(f"true_value must be a hard gain_h<h>, got {raw['true_value']!r}")
    min_setups = _count(raw["min_setups"], "min_setups", 1)
    if min_setups > N_SETUPS:
        raise ValueError(f"min_setups must be at most {N_SETUPS}, got {min_setups}")
    return EdcConfig(
        id=str(raw["id"]),
        source_run=str(raw["source_run"]),
        targets_config=Path(raw["targets_config"]),
        stability_config=Path(raw["stability_config"]),
        samples=_count(raw["samples"], "samples", 1),
        n_per_panel=_count(raw["n_per_panel"], "n_per_panel", 1),
        chunk_draws=_count(raw["chunk_draws"], "chunk_draws", 1),
        seed=_count(raw["seed"], "seed", 0),
        forecaster=dict(forecaster),
        coverage_interval=(float(interval[0]), float(interval[1])),
        toc_q=tuple(float(q) for q in qs),
        reps=_count(boot["reps"], "bootstrap.reps", 2),
        bootstrap_seed=_count(boot["seed"], "bootstrap.seed", 0),
        ci=float(boot["ci"]),
        true_value=str(raw["true_value"]),
        min_setups=min_setups,
    )


# --- Subsample ------------------------------------------------------------------------------------


def sample_draws(draws: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """At most `n` draws per panel (`patient_id, t, panel`), patients taken in turn: every patient's
    first (random) draw, then every patient's second, ..., patients in a random order within a
    turn. So no patient has more than one draw more than another of the same panel."""
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n!r}")
    shuffled = draws.iloc[rng.permutation(len(draws))].reset_index(drop=True)
    patients = shuffled["patient_id"].unique()
    order = pd.Series(rng.permutation(len(patients)), index=patients)
    shuffled = shuffled.assign(
        _turn=shuffled.groupby(["panel", "patient_id"], sort=False).cumcount(),
        _order=shuffled["patient_id"].map(order).to_numpy(),
    )
    ranked = shuffled.sort_values(["panel", "_turn", "_order"], kind="stable")
    taken = ranked.groupby("panel", sort=False).head(n)
    return taken.drop(columns=["_turn", "_order"]).reset_index(drop=True)


# --- Forecaster and samples -----------------------------------------------------------------------


def _lightgbm_settings(seed: int) -> dict[str, Any]:
    return {"random_state": int(seed), "deterministic": True, "force_row_wise": True, "verbose": -1}


def oof_lab_means(
    X: pd.DataFrame,
    values: np.ndarray,
    folds: np.ndarray,
    params: Mapping[str, Any],
    seed: int,
) -> np.ndarray:
    """The mean forecast of every lab (columns of `values`) at every row, out of fold: rows of
    fold k are predicted by a LightGBM regressor fitted on the other folds' rows where that lab
    was recorded. NaN where no other fold recorded the lab."""
    values = np.asarray(values, dtype=float)
    folds = np.asarray(folds)
    if values.ndim != 2 or len(values) != len(X) or len(folds) != len(X):
        raise ValueError("X, values and folds need one entry per row")
    out = np.full(values.shape, np.nan)
    for lab in range(values.shape[1]):
        recorded = np.isfinite(values[:, lab])
        for k in np.unique(folds):
            held = folds == k
            train = recorded & ~held
            if not train.any():
                continue
            model = lgb.LGBMRegressor(**dict(params), **_lightgbm_settings(seed))
            model.fit(X[train], values[train, lab])
            out[held, lab] = model.predict(X[held])
    return out


def sample_values(
    mean: np.ndarray,
    recorded: np.ndarray,
    pool: np.ndarray,
    picks: np.ndarray,
    fallback: np.ndarray,
    *,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    """The K samples of every draw's labs, shape (draws, K, labs).

    `mean` (draws, labs): the mean forecasts; `recorded` (draws, labs): the labs recorded at t;
    `pool` (rows, labs): residual rows of the panel (NaN where a lab was not recorded); `picks`
    (draws, K): the pool row of each sample, shared by the panel's labs; `fallback` (draws, K,
    labs): uniforms in [0, 1) that pick one of the lab's own finite residuals (in pool order) where
    the shared row has none for it. Sample = clip(mean + residual, low, high) where recorded, NaN
    elsewhere (unrecorded labs are never replaced)."""
    mean, pool = np.asarray(mean, dtype=float), np.asarray(pool, dtype=float)
    recorded, picks = np.asarray(recorded, dtype=bool), np.asarray(picks, dtype=int)
    fallback = np.asarray(fallback, dtype=float)
    n, labs = mean.shape
    if (
        recorded.shape != mean.shape
        or pool.ndim != 2
        or pool.shape[1] != labs
        or picks.ndim != 2
        or picks.shape[0] != n
        or fallback.shape != (n, picks.shape[1], labs)
        or np.shape(low) != (labs,)
        or np.shape(high) != (labs,)
    ):
        raise ValueError("sample_values: mean, recorded, pool, picks and fallback do not match")
    if picks.size and (picks.min() < 0 or picks.max() >= len(pool)):
        raise ValueError("picks must index rows of the pool")
    if np.isnan(mean[recorded]).any():
        raise ValueError("a recorded lab has no mean forecast")
    residual = pool[picks]  # (draws, K, labs)
    for lab in range(labs):
        own = pool[np.isfinite(pool[:, lab]), lab]
        missing = np.isnan(residual[:, :, lab]) & recorded[:, None, lab]
        if not missing.any():
            continue
        if not len(own):
            raise ValueError(f"lab {lab} is recorded but has no residual in the pool")
        index = np.floor(fallback[:, :, lab][missing] * len(own)).astype(int)
        residual[:, :, lab][missing] = own[np.clip(index, 0, len(own) - 1)]
    out = np.clip(mean[:, None, :] + residual, np.asarray(low), np.asarray(high))
    out[~np.broadcast_to(recorded[:, None, :], out.shape)] = np.nan
    return out


def fold_samples(
    *,
    mean: np.ndarray,
    recorded: np.ndarray,
    draw_folds: np.ndarray,
    residual: np.ndarray,
    pool_folds: np.ndarray,
    samples: int,
    rng: np.random.Generator,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    """`sample_values` for draws of several stored folds: a draw of fold k gets its residual rows
    only from the out-of-fold `residual` rows (rows, labs) of the other folds (`pool_folds`), so
    its own value never comes back through the pool. Rows without any finite residual are left
    out of the pool. Shape (draws, `samples`, labs)."""
    mean, residual = np.asarray(mean, dtype=float), np.asarray(residual, dtype=float)
    draw_folds, pool_folds = np.asarray(draw_folds), np.asarray(pool_folds)
    if len(draw_folds) != len(mean) or len(pool_folds) != len(residual):
        raise ValueError("one fold per draw and per residual row")
    out = np.full((len(mean), samples, mean.shape[1]), np.nan)
    usable = np.isfinite(residual).any(axis=1)
    for k in np.unique(draw_folds):
        mine = draw_folds == k
        pool = residual[usable & (pool_folds != k)]
        if not len(pool):
            raise ValueError(f"no residual of other folds than {k!r} to sample from")
        n = int(mine.sum())
        out[mine] = sample_values(
            mean[mine],
            np.asarray(recorded)[mine],
            pool,
            rng.integers(0, len(pool), size=(n, samples)),
            rng.random((n, samples, mean.shape[1])),
            low=low,
            high=high,
        )
    return out


def report_parts(setup: str, patient_ids: pd.Series, hospital: pd.Series) -> np.ndarray:
    """The reported setup of each draw (ADR-0004): A_to_B and B_to_A as themselves, mix split by
    the patient's hospital into mix_to_A and mix_to_B (never merged)."""
    if setup != "mix":
        return np.full(len(patient_ids), setup, dtype=object)
    where = patient_ids.map(hospital)
    if where.isna().any():
        raise ValueError("every mix patient needs a hospital")
    return ("mix_to_" + where.astype(str)).to_numpy(dtype=object)


def plausible_bounds(
    labs: Sequence[str], cleaning_config: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """The plausible range of each lab (`ranges` of the cleaning config; unbounded if absent)."""
    ranges = cleaning_config.get("ranges", {})
    low = [float(ranges.get(lab, {}).get("low", -np.inf)) for lab in labs]
    high = [float(ranges.get(lab, {}).get("high", np.inf)) for lab in labs]
    return np.array(low), np.array(high)


def interval_coverage(
    samples: np.ndarray, recorded: np.ndarray, interval: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Per lab: the share of draws whose recorded value lies in the [lo, hi] quantile interval of
    its K samples, and the number of draws it was recorded at."""
    samples, recorded = np.asarray(samples, dtype=float), np.asarray(recorded, dtype=float)
    shares, counts = [], []
    for lab in range(recorded.shape[1]):
        has = np.isfinite(recorded[:, lab])
        if not has.any():
            shares.append(np.nan)
            counts.append(0)
            continue
        lo, hi = np.quantile(samples[has, :, lab], interval, axis=1)
        inside = (recorded[has, lab] >= lo) & (recorded[has, lab] <= hi)
        shares.append(float(inside.mean()))
        counts.append(int(has.sum()))
    return np.array(shares), np.array(counts)


# --- The injected views ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Variants:
    """The K + 2 copies of every draw, rows 0 .. t + 1, sorted by copy id and hour.

    Per row: `variant` (0 drop, 1 keep, 2.. the samples), `draw` (position in the draws given),
    `t` and `source` (the real patient)."""

    record: pd.DataFrame
    reveal: pd.DataFrame
    variant: np.ndarray
    draw: np.ndarray
    t: np.ndarray
    source: np.ndarray


def injected_variants(
    record: pd.DataFrame,
    draws: pd.DataFrame,
    panel: str,
    samples: np.ndarray,
    panels_config: Mapping[str, Any],
) -> Variants:
    """The drop, keep and sample copies of each draw (`patient_id, t`) of `panel` from the cleaned
    `record`. `samples` (draws, K, labs of the panel present in the record, in config order) are
    written into row t of the sample copies, which are revealed as recorded (at t + delay)."""
    if draws.duplicated(DECISION_KEYS).any():
        raise ValueError("each draw (patient_id, t) once")
    labs = [lab for lab in panels_config["panels"][panel]["labs"] if lab in record.columns]
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 3 or samples.shape[0] != len(draws) or samples.shape[2] != len(labs):
        raise ValueError(f"samples must be (draws, K, {len(labs)} labs of {panel})")
    copies = make_copies(record, draws, horizon=1)
    position = pd.Series(
        np.arange(len(draws)), index=pd.MultiIndex.from_frame(draws[DECISION_KEYS])
    )
    draw = position.reindex(pd.MultiIndex.from_arrays([copies.source, copies.t])).to_numpy()
    at_t = copies.record["hour"].to_numpy() == copies.t
    shown = copies.record.loc[at_t, labs].to_numpy(dtype=float)
    want = samples[draw[at_t]]  # (draws in copy order, K, labs)
    if (np.isfinite(want) != np.isfinite(shown)[:, None, :]).any():
        raise ValueError(f"samples must be given exactly for the {panel} labs recorded at t")
    reveals = {
        VARIANT_DROP: counterfactual_reveal_rows(
            copies, panels_config, panel, with_request=False, scope="draw"
        ),
        VARIANT_KEEP: counterfactual_reveal_rows(
            copies, panels_config, panel, with_request=True, scope="draw"
        ),
    }
    records, reveal_parts = [], []
    for j in range(samples.shape[1] + FIRST_SAMPLE):
        rec = copies.record.copy()
        ids = rec["patient_id"].astype(str) + f"|v{j:03d}"
        rec["patient_id"] = ids
        if j >= FIRST_SAMPLE:
            values = rec[labs].to_numpy(dtype=float, copy=True)
            values[at_t] = want[:, j - FIRST_SAMPLE, :]
            rec[labs] = values
        reveal = reveals[min(j, VARIANT_KEEP)].copy()
        reveal["patient_id"] = ids
        records.append(rec.assign(_variant=j, _draw=draw, _t=copies.t, _source=copies.source))
        reveal_parts.append(reveal)
    joined = pd.concat(records, ignore_index=True)
    order = np.lexsort((joined["hour"].to_numpy(), joined["patient_id"].to_numpy()))
    joined = joined.iloc[order].reset_index(drop=True)
    reveal = pd.concat(reveal_parts, ignore_index=True).iloc[order].reset_index(drop=True)
    extra = ["_variant", "_draw", "_t", "_source"]
    return Variants(
        record=joined.drop(columns=extra),
        reveal=reveal,
        variant=joined["_variant"].to_numpy(dtype=int),
        draw=joined["_draw"].to_numpy(dtype=int),
        t=joined["_t"].to_numpy(dtype=int),
        source=joined["_source"].to_numpy(),
    )


def variant_rows_t1(
    variants: Variants, features_config: Mapping[str, Any], panels_config: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The feature row at t + 1 of every copy, built from its view only: `keys` (`patient_id` the
    real patient, `t`, `hour`, `variant`, `draw`) and the feature rows, by draw and variant."""
    validate_reveal_rows(variants.record, variants.reveal, panels_config)  # ADR-0006, every copy
    view = view_table(variants.record, variants.reveal)
    if not view.values[KEYS].equals(variants.record[KEYS]):
        raise ValueError("the view rows must be the copies' rows")
    rows = build_features(view, features_config, panels_config=panels_config)
    after = variants.record["hour"].to_numpy() == variants.t + 1
    keys = pd.DataFrame(
        {
            "patient_id": variants.source[after],
            "t": variants.t[after],
            "hour": variants.record["hour"].to_numpy()[after],
            "variant": variants.variant[after],
            "draw": variants.draw[after],
        }
    )
    if keys.duplicated(["draw", "variant"]).any() or len(keys) != len(
        set(zip(variants.draw, variants.variant, strict=True))
    ):
        raise ValueError("every copy needs exactly one row at t + 1")
    order = np.lexsort((keys["variant"].to_numpy(), keys["draw"].to_numpy()))
    X = rows[after].drop(columns="patient_id").iloc[order].reset_index(drop=True)
    return keys.iloc[order].reset_index(drop=True), X


# --- EDC, the guard and the measures --------------------------------------------------------------


def edc_share(scores: np.ndarray, drop_alarm: np.ndarray, threshold: float) -> np.ndarray:
    """Per draw, the share of its sample scores (draws, K) whose alarm (`score > threshold`)
    differs from the drop alarm."""
    scores = np.asarray(scores, dtype=float)
    drop_alarm = np.asarray(drop_alarm).astype(bool)
    if scores.ndim != 2 or len(scores) != len(drop_alarm) or not scores.shape[1]:
        raise ValueError("scores must be (draws, K >= 1) with one drop alarm per draw")
    return ((scores > threshold) != drop_alarm[:, None]).mean(axis=1)


def check_drop_scores(drop_scores: np.ndarray, cached: np.ndarray, atol: float) -> None:
    """Raise unless the drop view's t + 1 scores reproduce the cached `score_without_t1`."""
    drop_scores, cached = np.asarray(drop_scores, dtype=float), np.asarray(cached, dtype=float)
    if drop_scores.shape != cached.shape:
        raise ValueError("score_without_t1: one cached score per drop score")
    if not np.isfinite(cached).all():
        raise ValueError("score_without_t1 is missing for some draws; rebuild the draw targets")
    off = np.abs(drop_scores - cached)
    if (off > atol).any():
        raise ValueError(
            f"the drop view does not reproduce score_without_t1 at {int((off > atol).sum())} "
            f"draws (max |diff| {off.max():.3g} > atol {atol})"
        )


def check_keep_scores(
    keep_scores: np.ndarray, drop_scores: np.ndarray, cached_dscore: np.ndarray, atol: float
) -> None:
    """Raise unless |keep - drop| at t + 1 reproduces the cached `dscore_t1`, so the keep view
    (the truth of the next-row flip) is the draw target's keep view."""
    keep = np.asarray(keep_scores, dtype=float)
    drop = np.asarray(drop_scores, dtype=float)
    cached = np.asarray(cached_dscore, dtype=float)
    if not keep.shape == drop.shape == cached.shape:
        raise ValueError("dscore_t1: one cached change per keep score")
    if not np.isfinite(cached).all():
        raise ValueError("dscore_t1 is missing for some draws; rebuild the draw targets")
    off = np.abs(np.abs(keep - drop) - cached)
    if (off > atol).any():
        raise ValueError(
            f"the keep view does not reproduce dscore_t1 at {int((off > atol).sum())} "
            f"draws (max |diff| {off.max():.3g} > atol {atol})"
        )


def signal_measures(
    truths: Mapping[str, np.ndarray],
    signals: Mapping[str, np.ndarray],
    patients: np.ndarray,
    *,
    qs: Sequence[float],
    reps: int,
    rng: int | np.random.Generator,
    level: float,
    candidate: str,
    reference: str,
) -> list[dict[str, Any]]:
    """AUTOC and TOC(q) of every signal against every true value, and the paired AUTOC difference
    `candidate - reference`, with CIs from one patient bootstrap per true value (all signals on
    the same resamples, so the difference is paired). Rows: true_value, signal, measure, est, se,
    lo, hi, verdict."""
    names = list(signals)
    if candidate not in names or reference not in names:
        raise ValueError(f"{candidate} and {reference} must be signals")
    diff = f"{candidate}-{reference}"
    labels = [(s, "autoc") for s in names] + [(s, f"toc_{q:g}") for s in names for q in qs]
    labels.append((diff, "autoc"))
    gen = np.random.default_rng(rng)
    out = []
    for name, true in truths.items():
        true = np.asarray(true, dtype=float)

        def stat(idx: np.ndarray, true: np.ndarray = true) -> np.ndarray:
            areas = {s: autoc(true[idx], np.asarray(signals[s], dtype=float)[idx]) for s in names}
            tocs = [toc(true[idx], np.asarray(signals[s], dtype=float)[idx], qs) for s in names]
            return np.array(
                [*areas.values(), *np.concatenate(tocs), areas[candidate] - areas[reference]]
            )

        estimate = stat(np.arange(len(true)))
        draws = patient_bootstrap(patients, stat, reps=reps, rng=gen)
        for i, (signal, measure) in enumerate(labels):
            interval = _interval(float(estimate[i]), draws[:, i], level)
            verdict = _verdict(interval["lo"], interval["hi"])
            out.append(
                {"true_value": name, "signal": signal, "measure": measure, **interval}
                | {"verdict": verdict}
            )
    return out


def edc_decision(
    rows: Sequence[Mapping[str, Any]],
    *,
    true_value: str,
    candidate: str,
    reference: str,
    min_setups: int,
) -> dict[str, Any]:
    """The go/no-go rule fixed before running: a setup (`part`) passes when the lower CI bounds
    of the candidate's AUTOC against `true_value` and of the paired difference candidate -
    reference are both above 0; with outer folds (mix) in a majority of its folds. Go iff at
    least `min_setups` setups pass."""
    diff = f"{candidate}-{reference}"
    gate = [r for r in rows if r["true_value"] == true_value and r["measure"] == "autoc"]
    fits: dict[str, dict[Any, list[bool]]] = {}
    for r in gate:
        if r["signal"] not in (candidate, diff):
            continue
        fit = fits.setdefault(r["part"], {}).setdefault(r["outer_fold"], [])
        fit.append(r["lo"] > 0)
    passed = {}
    for part, by_fold in fits.items():
        ok = [len(checks) == 2 and all(checks) for checks in by_fold.values()]
        passed[part] = sum(ok) > len(ok) / 2
    return {
        "passed": passed,
        "setups_passed": int(sum(passed.values())),
        "min_setups": min_setups,
        "go": sum(passed.values()) >= min_setups,
    }
