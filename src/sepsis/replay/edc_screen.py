"""The EDC screen (M9-1 Tier 3, ADR-0014 §5; plan `docs/plans/m9-1-edc-minimal.md`), offline.

    uv run python -m sepsis.replay.edc_screen configs/edc_screen.yaml [--pilot N] [--allow-dirty]

For every fit a reduction replay makes (A_to_B, B_to_A, mix outer fold k), on that fit's training
side only (the draw-target rows of `configs/voi_draws.yaml`, `training_rows`), one fit at a time:

1. per lab a LightGBM forecaster of the value at t on the draw feature row (the *drop* view at t),
   out of fold over the stored folds (`edc.oof_lab_means`), and its out-of-fold residuals;
2. a seeded subsample of `n_per_panel` draws per panel, patients in turn (`edc.sample_draws`);
3. per draw K samples (mean + one shared residual row of another fold, clipped to the plausible
   range; `edc.fold_samples`) and the drop, keep and sample views rescored at t + 1 by the
   out-of-fold refit scorer of the source run with its frozen threshold, chunk by chunk
   (`edc.injected_variants`, `edc.variant_rows_t1`). The drop scores must reproduce the cached
   `score_without_t1` within `refit_check.atol` (`edc.check_drop_scores`), else the run stops;
4. EDC (`edc.edc_share`), BAND's -|score_t - threshold| (out-of-fold scores of the source run,
   `band_training_distances`, side both) and STABLE's 1 - P(stable) (out of fold,
   `stability_fit.oof_p_stable` on every training draw of the fit).

Measures per fit and reported setup (mix split into mix_to_A / mix_to_B by hospital): AUTOC and
TOC(q) of each signal against `gain_h12` and the true next-row flip, with patient-bootstrap CIs,
and the paired AUTOC difference EDC - BAND (`edc.signal_measures`); forecaster MAE and interval
coverage per lab. The go/no-go rule (`edc.edc_decision`) is fixed in the config before running.

The eval side and the test parts are never read. Writes `experiments/runs/<id>/` (the VoI screen's
convention; `draws.parquet`, `measures.parquet`, `forecaster.parquet`, `summary.json`,
`config.yaml`, `meta.json`; via `.partial`). Analysis, not a scored experiment: no LOG row.
`--pilot N` runs about N draws (split over the panels) on the first fit, prints the wall time and
a projection for the full screen, and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis.config import load_yaml
from sepsis.data.clean import clean
from sepsis.data.panels import PANEL_NAMES
from sepsis.eval import run_experiment
from sepsis.eval.refit import RefitTolerance, load_run
from sepsis.eval.run_experiment import (
    LOG_PATH,
    RUNS_DIR,
    GitCheck,
    RunRefusedError,
    git_state,
    logged_ids,
)
from sepsis.eval.tables import KEYS
from sepsis.features.builder import with_blocks
from sepsis.labels.build_voi import Scorer, voi_scorers
from sepsis.labels.build_voi_features import load_voi_inputs
from sepsis.labels.stability import load_stability_tolerances, stable_draws
from sepsis.labels.voi import DECISION_KEYS, load_voi_config
from sepsis.replay.edc import (
    EdcConfig,
    check_drop_scores,
    check_keep_scores,
    edc_decision,
    edc_share,
    fold_samples,
    injected_variants,
    interval_coverage,
    load_edc_config,
    oof_lab_means,
    plausible_bounds,
    report_parts,
    sample_draws,
    signal_measures,
    variant_rows_t1,
)
from sepsis.replay.stability_fit import (
    StabilityModelConfig,
    load_stability_model_config,
    oof_p_stable,
    stability_rows,
)
from sepsis.replay.voi_fit import band_training_distances, training_rows
from sepsis.replay.voi_screen import _units

# Signal names in the outputs; the candidate is judged against the reference (plan, decision rule).
EDC, BAND, STABLE = "EDC", "BAND", "STABLE"
FLIP = "flip_t1"  # the true next-row flip: alarm at t + 1 kept vs dropped


@dataclass(frozen=True)
class FitData:
    """What one fit needs, all from the training side of the source run."""

    setup: str
    outer_fold: int | None
    rows: pd.DataFrame  # the fit's draw-target rows with features and `stable`
    scorers: list[Scorer]  # the fit's out-of-fold refit scorers
    predictions: pd.DataFrame  # the source run's stored predictions of the setup
    record: pd.DataFrame  # the cleaned dev record (only the fit's patients are read)
    folds: pd.Series  # patient_id -> stored fold
    hospital: pd.Series  # patient_id -> hospital, for mix_to_A / mix_to_B
    feature_columns: list[str]
    features_config: Mapping[str, Any]
    panels_config: Mapping[str, Any]
    cleaning_config: Mapping[str, Any]
    stability: StabilityModelConfig  # STABLE's comparator models
    atol: float


def _threshold(scorers: Sequence[Scorer]) -> float:
    found = {s.threshold for s in scorers}
    if len(found) != 1:
        raise ValueError(f"one frozen threshold per fit, got {sorted(found)}")
    return float(found.pop())


def _score(scorers: Sequence[Scorer], patient_ids: pd.Series, X: pd.DataFrame) -> np.ndarray:
    """Each row scored by the scorer that held its patient out (each patient by exactly one)."""
    out = np.full(len(X), np.nan)
    for scorer in scorers:
        mine = patient_ids.isin(scorer.ids).to_numpy()
        if mine.any():
            if np.isfinite(out[mine]).any():
                raise ValueError("a patient is held out by more than one scorer")
            out[mine] = scorer.model.predict(X[mine])
    if not np.isfinite(out).all():
        raise ValueError("a draw's patient is held out by no scorer of this fit")
    return out


def _lab_values(record: pd.DataFrame, keys: pd.DataFrame, labs: Sequence[str]) -> np.ndarray:
    """The recorded values of `labs` at each (patient_id, t); NaN where not recorded."""
    index = pd.MultiIndex.from_arrays([keys["patient_id"], keys["t"]], names=KEYS)
    return record.set_index(KEYS)[list(labs)].reindex(index).to_numpy(dtype=float)


def screen_fit(
    fit: FitData,
    cfg: EdcConfig,
    n_per_panel: int,
    *,
    panels: Sequence[str] = PANEL_NAMES,
    log: Callable[[str], None] = print,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """One fit: the sampled draws with their signals and true values, the forecaster quality per
    lab, and the wall seconds of each stage."""
    timing: dict[str, float] = {}
    t0 = time.perf_counter()
    threshold = _threshold(fit.scorers)
    trained = set(fit.rows["patient_id"])
    side = set().union(*(s.ids for s in fit.scorers))  # the fit's whole training side
    strangers = sorted(trained - side)
    if strangers:
        raise ValueError(
            f"training draws of patients no scorer of the fit held out: {strangers[:3]}"
        )
    rows = fit.rows.assign(
        p_stable=oof_p_stable(fit.rows, fit.folds, fit.feature_columns, fit.stability)
    )
    timing["stability_oof_s"] = time.perf_counter() - t0
    rng = np.random.default_rng(cfg.seed)
    record = fit.record[fit.record["patient_id"].isin(trained)]
    unit = f"{fit.setup} outer {fit.outer_fold}"
    frames, quality = [], []
    timing["forecaster_s"] = timing["rescoring_s"] = 0.0
    for panel in panels:
        part = rows[rows["panel"] == panel].reset_index(drop=True)
        if part.empty:
            continue
        labs = [lab for lab in fit.panels_config["panels"][panel]["labs"] if lab in record.columns]
        t1 = time.perf_counter()
        values = _lab_values(record, part, labs)
        folds = part["patient_id"].map(fit.folds).to_numpy()
        mean = oof_lab_means(
            part[fit.feature_columns], values, folds, cfg.forecaster, seed=cfg.seed
        )
        residual = values - mean
        timing["forecaster_s"] += time.perf_counter() - t1
        t2 = time.perf_counter()
        picked = sample_draws(part[["patient_id", "t", "panel"]], n_per_panel, rng)
        indexed = part.reset_index().rename(columns={"index": "_row"})
        sub = picked.merge(indexed, on=["patient_id", "t", "panel"], how="left", validate="1:1")
        position = sub["_row"].to_numpy()
        low, high = plausible_bounds(labs, fit.cleaning_config)
        samples = fold_samples(
            mean=mean[position],
            recorded=np.isfinite(values[position]),
            draw_folds=folds[position],
            residual=residual,
            pool_folds=folds,
            samples=cfg.samples,
            rng=rng,
            low=low,
            high=high,
        )
        shares, counts = interval_coverage(samples, values[position], cfg.coverage_interval)
        for j, lab in enumerate(labs):
            has = np.isfinite(residual[:, j])
            quality.append(
                {
                    "setup": fit.setup,
                    "outer_fold": fit.outer_fold,
                    "panel": panel,
                    "lab": lab,
                    "oof_rows": int(has.sum()),
                    "oof_mae": float(np.abs(residual[has, j]).mean()) if has.any() else np.nan,
                    "coverage": float(shares[j]),
                    "coverage_draws": int(counts[j]),
                }
            )
        scores = []
        for start in range(0, len(sub), cfg.chunk_draws):
            chunk = sub.iloc[start : start + cfg.chunk_draws].reset_index(drop=True)
            mine = record[record["patient_id"].isin(set(chunk["patient_id"]))]
            variants = injected_variants(
                mine,
                chunk[DECISION_KEYS],
                panel,
                samples[start : start + cfg.chunk_draws],
                fit.panels_config,
            )
            keys, X = variant_rows_t1(variants, fit.features_config, fit.panels_config)
            scored = _score(fit.scorers, keys["patient_id"], X[fit.feature_columns])
            scores.append(scored.reshape(len(chunk), cfg.samples + 2))
            del variants, keys, X
        grid = np.concatenate(scores) if scores else np.empty((0, cfg.samples + 2))
        check_drop_scores(grid[:, 0], sub["score_without_t1"].to_numpy(dtype=float), fit.atol)
        check_keep_scores(grid[:, 1], grid[:, 0], sub["dscore_t1"].to_numpy(dtype=float), fit.atol)
        drop_alarm = grid[:, 0] > threshold
        frames.append(
            sub[["patient_id", "t", "panel", cfg.true_value, "p_stable"]].assign(
                setup=fit.setup,
                outer_fold=fit.outer_fold,
                part=report_parts(fit.setup, sub["patient_id"], fit.hospital),
                score_drop_t1=grid[:, 0],
                score_keep_t1=grid[:, 1],
                **{FLIP: ((grid[:, 1] > threshold) != drop_alarm).astype(int)},
                edc=edc_share(grid[:, 2:], drop_alarm, threshold),
                # tie-breaker, reported, never gated (plan step 6)
                mean_abs_dscore=np.abs(grid[:, 2:] - grid[:, [0]]).mean(axis=1),
            )
        )
        timing["rescoring_s"] += time.perf_counter() - t2
        log(f"[edc] {unit}: {panel} {len(sub)} draws, {time.perf_counter() - t1:.0f} s")
    draws = pd.concat(frames, ignore_index=True)
    distance = band_training_distances(
        fit.predictions,
        set(zip(draws["patient_id"], draws["t"].astype(int), strict=True)),
        threshold,
        outer_fold=fit.outer_fold,
        trained_ids=side,
        side="both",
    )
    keys = sorted(set(zip(draws["patient_id"], draws["t"].astype(int), strict=True)))
    by_key = dict(zip(keys, np.asarray(distance, dtype=float), strict=True))
    band = [-by_key[(p, int(t))] for p, t in zip(draws["patient_id"], draws["t"], strict=True)]
    draws = draws.assign(band=band, stable_signal=1.0 - draws["p_stable"])
    timing["fit_s"] = time.perf_counter() - t0
    return draws, pd.DataFrame(quality), timing


def fit_measures(draws: pd.DataFrame, cfg: EdcConfig) -> list[dict[str, Any]]:
    """Per fit and reported setup: the measures of the three signals against both true values."""
    out = []
    for (setup, outer, part), group in draws.groupby(
        ["setup", "outer_fold", "part"], dropna=False, sort=True
    ):
        rows = signal_measures(
            {
                cfg.true_value: group[cfg.true_value].to_numpy(dtype=float),
                FLIP: group[FLIP].to_numpy(dtype=float),
            },
            {
                EDC: group["edc"].to_numpy(dtype=float),
                BAND: group["band"].to_numpy(dtype=float),
                STABLE: group["stable_signal"].to_numpy(dtype=float),
            },
            group["patient_id"].to_numpy(),
            qs=cfg.toc_q,
            reps=cfg.reps,
            rng=cfg.bootstrap_seed,
            level=cfg.ci,
            candidate=EDC,
            reference=BAND,
        )
        outer_fold = None if pd.isna(outer) else int(outer)
        meta = {
            "setup": setup,
            "outer_fold": outer_fold,
            "part": part,
            "draws": len(group),
            "patients": int(group["patient_id"].nunique()),
        }
        out += [meta | r for r in rows]
    return out


def main(
    argv: list[str] | None = None, *, root: Path = Path("."), git_check: GitCheck = git_state
) -> int:
    parser = argparse.ArgumentParser(prog="python -m sepsis.replay.edc_screen")
    parser.add_argument("config", type=Path)
    parser.add_argument("--pilot", type=int, default=None, help="time ~N draws on one fit")
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (-dirty)")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    root = Path(root)
    if args.pilot is not None and args.pilot < 1:
        raise RunRefusedError("--pilot needs a positive number of draws")

    # 1. Refuse before any computation.
    cfg = load_edc_config(load_yaml(args.config))
    targets_cfg = load_voi_config(load_yaml(cfg.targets_config))
    if targets_cfg.source_run != cfg.source_run:
        raise RunRefusedError(
            f"{cfg.targets_config} is built on {targets_cfg.source_run!r}, not {cfg.source_run!r}"
        )
    if targets_cfg.decisions != "draws":
        raise RunRefusedError(f"{cfg.targets_config} must hold draw targets (decisions: draws)")
    stability_raw = load_yaml(cfg.stability_config)
    tolerances = load_stability_tolerances(stability_raw["stable"])
    stability_cfg = load_stability_model_config(stability_raw["model"])
    out_dir = root / RUNS_DIR / cfg.id
    if args.pilot is None and out_dir.exists():
        raise RunRefusedError(f"{out_dir} exists; never overwritten")
    log_path = root / LOG_PATH
    source_dir = root / RUNS_DIR / cfg.source_run
    if not source_dir.is_dir():
        raise RunRefusedError(f"source run {source_dir} not found")
    if cfg.source_run not in logged_ids(log_path):
        raise RunRefusedError(f"source run {cfg.source_run!r} is not in {log_path}")
    sha, dirty = git_check()
    if dirty and not args.allow_dirty:
        raise RunRefusedError("the git tree is dirty; commit first or pass --allow-dirty")

    # 2. The cached draw targets and feature rows (refused if missing or stale), the record.
    source_cfg, preprocessing = load_run(source_dir)
    dev = run_experiment.load_dev_tables(source_cfg)
    inputs = load_voi_inputs(cfg.targets_config, source_dir, dev)
    settings = dev.settings
    record = clean(dev.hours, settings.cleaning)
    # A label for the STABLE comparator. Built on every dev patient: with mix among the setups each
    # one is on some fit's training side, and `stability_rows` joins only that fit's training rows.
    stable = stable_draws(record, settings.panels, tolerances)
    split = dev.split.set_index("patient_id")
    tolerance = RefitTolerance(**targets_cfg.refit_check)
    units = _units(inputs.targets, list(source_cfg["split"]["setups"]))
    n_per_panel = cfg.n_per_panel
    if args.pilot is not None:
        units = units[:1]
        n_per_panel = max(1, math.ceil(args.pilot / len(PANEL_NAMES)))

    # 3. One fit at a time (scorers refit once per setup, then dropped).
    all_draws, quality, timings = [], [], []
    current: tuple[str, list[Scorer], pd.DataFrame] | None = None
    for setup, outer in units:
        if current is None or current[0] != setup:
            current = None  # free the previous setup's scorers first
            t0 = time.perf_counter()
            one = {**source_cfg, "split": {**source_cfg["split"], "setups": [setup]}}
            scorers, _ = voi_scorers(source_dir, one, preprocessing, dev, tolerance)
            predictions = pd.read_parquet(source_dir / setup / "predictions.parquet")
            current = (setup, scorers, predictions)
            print(f"[edc] {setup}: {len(scorers)} scorers refit, {time.perf_counter() - t0:.0f} s")
        _, scorers, predictions = current
        rows = training_rows(inputs.targets[setup], inputs.features, outer_fold=outer)
        fit = FitData(
            setup=setup,
            outer_fold=outer,
            rows=stability_rows(rows, stable),
            scorers=[s for s in scorers if s.outer_fold == outer],
            predictions=predictions,
            record=record,
            folds=split["fold"],
            hospital=split["hospital"],
            feature_columns=list(inputs.feature_columns),
            features_config=with_blocks(settings.features, list(settings.blocks)),
            panels_config=settings.panels,
            cleaning_config=settings.cleaning,
            stability=stability_cfg,
            atol=tolerance.atol,
        )
        draws, lab_quality, timing = screen_fit(fit, cfg, n_per_panel)
        all_draws.append(draws)
        quality.append(lab_quality)
        timings.append({"setup": setup, "outer_fold": outer, "draws": len(draws)} | timing)
        del fit, rows

    if args.pilot is not None:
        t = timings[0]
        per_draw = t["rescoring_s"] / max(t["draws"], 1)
        fixed = t["fit_s"] - t["rescoring_s"]
        full_draws = cfg.n_per_panel * len(PANEL_NAMES)
        n_units = len(_units(inputs.targets, list(source_cfg["split"]["setups"])))
        projected = n_units * (fixed + per_draw * full_draws)
        print(
            f"[edc pilot] {t['setup']} outer {t['outer_fold']}: {t['draws']} draws; "
            f"stability {t['stability_oof_s']:.0f} s, forecaster {t['forecaster_s']:.0f} s, "
            f"rescoring {t['rescoring_s']:.0f} s ({per_draw:.2f} s/draw); "
            f"wall {time.perf_counter() - started:.0f} s"
        )
        print(
            f"[edc pilot] projected full screen ({n_units} fits x {full_draws} draws, "
            f"n_per_panel {cfg.n_per_panel}): {projected / 3600:.1f} h plus the scorer refits; "
            "nothing written"
        )
        return 0

    # 4. Measures and the decision.
    draws = pd.concat(all_draws, ignore_index=True)
    draws["outer_fold"] = draws["outer_fold"].astype("Int64")
    measures = fit_measures(draws, cfg)
    decision = edc_decision(
        measures,
        true_value=cfg.true_value,
        candidate=EDC,
        reference=BAND,
        min_setups=cfg.min_setups,
    )

    # 5. Write via .partial, then rename.
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    (partial / "config.yaml").write_text(args.config.read_text(encoding="utf-8"), encoding="utf-8")
    draws.to_parquet(partial / "draws.parquet", index=False)
    table = pd.DataFrame(measures)
    table["outer_fold"] = table["outer_fold"].astype("Int64")
    table.to_parquet(partial / "measures.parquet", index=False)
    lab_table = pd.concat(quality, ignore_index=True)
    lab_table["outer_fold"] = lab_table["outer_fold"].astype("Int64")
    lab_table.to_parquet(partial / "forecaster.parquet", index=False)
    summary = {"decision": decision, "timings": timings}
    (partial / "summary.json").write_text(
        json.dumps(summary, indent=1, default=str), encoding="utf-8"
    )
    meta = {
        "id": cfg.id,
        "source_run": cfg.source_run,
        "target_key": inputs.target_dir.name,
        "feature_key": inputs.feature_dir.name,
        "samples": cfg.samples,
        "n_per_panel": cfg.n_per_panel,
        "true_value": cfg.true_value,
        "sha": f"{sha}-dirty" if dirty else sha,
        "dirty": dirty,
        "date": date.today().isoformat(),
        "command": " ".join([Path(sys.argv[0]).name, *(argv or sys.argv[1:])]),
        "versions": run_experiment.versions(),
        "wall_seconds": round(time.perf_counter() - started, 1),
    }
    (partial / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    partial.rename(out_dir)

    # 6. Report.
    gate = table[(table["true_value"] == cfg.true_value) & (table["measure"] == "autoc")]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(
            gate[["setup", "outer_fold", "part", "signal", "est", "lo", "hi", "verdict"]].to_string(
                index=False, float_format=lambda x: f"{x:.5f}"
            )
        )
    print(f"[edc] decision: {decision}")
    print(f"[edc] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
