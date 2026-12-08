"""The test-side analysis of the final evaluation (M8-1 slice 5; plan
`docs/plans/m8-1-final-evaluation.md`; settings in `configs/final_eval.yaml`, `report`).

    uv run python -m sepsis.eval.final_report configs/final_eval.yaml

Reads the finished final run folders and writes `experiments/runs/<report.id>/` via
`<id>.partial`; analysis, so no LOG row. Nothing is refit or tuned and no model is loaded.

Guards, all before any patient is loaded (as `sepsis.eval.final_eval`): a clean tree, HEAD
carrying the config's tag, no untracked file under src/ or configs/; the output folder and its
`.partial` must not exist; every input run folder (the config's runs and `report.replay_none`)
must exist with `meta.json` saying `eval: test` and the same tag, the replay being NONE on the
primary run; every dev comparison run (each run's `reference`) must be a finished dev run.

This module is the third unlocker of the test labels (`final_eval=True`, with
`sepsis.eval.final_eval` and the replay's final flag; `tests/test_final_eval.py` checks it). It
loads the labels (`SepsisLabel`, hospital) of the dev patients (the training side's out-of-fold
rows: the Platt check and the out-of-fold utility calibration) and of the test patients, and the
cleaned records of the test patients (AS_RECORDED's labs per patient-day); never features.

Per run, setup and LOG key (`A_to_B`, `B_to_A`, `mix_A`, `mix_B`, never merged), through
`sepsis.eval.m82.analyse_setup` (scored rows must be test patients, out-of-fold rows dev):
- the primary run: every `bootstrap.measures` but the rank measures on the display probability of
  the Platt map stored in `<setup>/calibration.json`, checked equal to its refit
  (`stored_platt_maps`; a `platt: null` setup gets no calibration measures), `report.
  rank_measures` on the raw scores, the persistence alert as a secondary point, the burden of
  alarm and alert, ICI / E50 / E90, reliability and utility calibration;
- the references (B0, NEWS): the alarm measures and the rank measures on the same draws; the
  fixed trigger's run also its trigger (`score >= score_at_least`) as a secondary point; the
  paired primary - `report.paired_reference` of `bootstrap.paired` (`paired_differences`);
- the seed repeats: utility and AUROC from `scores.json`, and their spread (`seed_spread`);
- the NONE replay: utility and labs per patient-day from its `scores.json`, next to AS_RECORDED
  (the primary run's utility, labs counted from the test records);
- dev numbers beside them, descriptive: each run's `reference` run's `scores.json`, and
  `report.dev_measures`'s `measures.json` when it exists.
"""

from __future__ import annotations

import argparse
import json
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

from sepsis.config import CLEANING_CONFIG, load_yaml
from sepsis.data.clean import clean
from sepsis.data.panels import PANELS_CONFIG
from sepsis.data.splits import load_patient_hours, load_project_split
from sepsis.eval.bootstrap import (
    ALARM_MEASURES,
    PlattFitError,
    bootstrap_measures,
    measure_parts,
    platt_from_oof,
)
from sepsis.eval.calibration import IDENTITY
from sepsis.eval.final_eval import (
    EVAL_PART,
    RANK_MEASURES,
    TRAINING_SIDE,
    TagCheck,
    UntrackedCheck,
    head_tags,
    refuse_partial,
    untracked_files,
    validate_final_config,
)
from sepsis.eval.m82 import (
    PlattMaps,
    analyse_setup,
    calibration_figures,
    calibration_tables,
    log_keys,
)
from sepsis.eval.model_files import sha256_file
from sepsis.eval.run_experiment import (
    RUNS_DIR,
    GitCheck,
    RunRefusedError,
    git_state,
    write_json,
)
from sepsis.eval.threshold import SETUPS
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants, utility_targets

KEYS = ["patient_id", "hour"]
LABEL_COLUMNS = [*KEYS, "hospital", "SepsisLabel"]
LOG_KEYS = ("A_to_B", "B_to_A", "mix_A", "mix_B")
SPREAD_MEASURES = ("utility", "auroc")  # the seed repeats' points (plan, slice 5)
DEV_SCORES = ("utility", "auroc", "auprc")
NONE_POLICY = "NONE"

# The stored map and its refit are the same fit on the same rows; only the summation order of
# the logistic fit may differ (as `sepsis.eval.refit.SCORE_ATOL` for scores).
PLATT_ATOL = 1e-9


def stored_platt_maps(record: Mapping[str, Any]) -> PlattMaps:
    """The Platt map of a final setup as `analyse_setup(platt_maps=...)` takes it: the map stored
    in `<setup>/calibration.json` (`record`), after checking it equals `platt_from_oof` on the
    run's out-of-fold rows within `PLATT_ATOL` (one map per setup, the pooled one for mix).

    A stored `platt: null` must be a refit without a finite fit too; it raises `PlattFitError`,
    which `analyse_setup` records as `platt: null` (no calibration measures). Any other mismatch,
    or a record of another setup, raises `ValueError`."""

    def maps(
        labels: pd.DataFrame,
        predictions: pd.DataFrame,
        split: pd.DataFrame,
        setup: str,
        constants: UtilityConstants,
    ) -> dict[Any, tuple[float, float]]:
        if record.get("setup") != setup:
            raise ValueError(f"calibration.json of setup {record.get('setup')!r} read for {setup}")
        stored = record.get("platt")
        try:
            refit = platt_from_oof(labels, predictions, split, setup, constants)
        except PlattFitError as error:
            if stored is None:
                raise PlattFitError(
                    f"{setup}: stored platt null ({record.get('platt_error')}); refit: {error}"
                ) from error
            raise ValueError(
                f"{setup}: a Platt map is stored but has no finite refit ({error})"
            ) from error
        if stored is None:
            raise ValueError(f"{setup}: the stored Platt map is null but its refit is {refit}")
        a, b = float(stored["a"]), float(stored["b"])
        if not np.allclose([a, b], refit, rtol=0, atol=PLATT_ATOL):
            raise ValueError(
                f"{setup}: the stored Platt map {(a, b)} differs from its refit {refit} on the "
                "run's out-of-fold rows"
            )
        return {None: (a, b)}

    return maps


def check_stored_threshold(
    record: Mapping[str, Any], entries: Sequence[Mapping[str, Any]], setup: str
) -> None:
    """Raise `ValueError` unless the threshold in `<setup>/calibration.json` (`record`) equals,
    exactly, the setup's one frozen threshold in `thresholds.json` (`entries`)."""
    if len(entries) != 1:
        raise ValueError(f"{setup}: a final setup has one threshold, got {len(entries)}")
    (stored,) = [float(e["threshold"]) for e in entries]
    if float(record["threshold"]) != stored:
        raise ValueError(
            f"{setup}: calibration.json's threshold {record['threshold']!r} differs from "
            f"thresholds.json's {stored!r}"
        )


def paired_differences(
    run: pd.DataFrame,
    reference: pd.DataFrame,
    labels: pd.DataFrame,
    split: pd.DataFrame,
    setup: str,
    constants: UtilityConstants,
    settings: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Per LOG key, the paired differences run - reference (B2 - B0) of `settings["paired"]` on
    the raw scores and alarms, on the same patient draws (`bootstrap_measures(reference=...)`:
    one septic stratification, one seed, as every other CI of the key).

    `run`, `reference`: the scored rows (`kind == "scored"`) of one setup of each run; they must
    hold the same patients."""
    out = {}
    run = run[run["kind"] == "scored"].reset_index(drop=True)
    reference = reference[reference["kind"] == "scored"].reset_index(drop=True)
    columns = ["patient_id", "hour", "score", "alarm"]
    ref_keys = log_keys(reference, setup, split)
    for key, rows in log_keys(run, setup, split).items():
        if key not in ref_keys:
            raise ValueError(f"a paired difference needs the same patients: {key} is missing")
        ids = set(run.loc[rows, "patient_id"])
        own = labels[labels["patient_id"].isin(ids)]
        ref_rows = reference[ref_keys[key]]
        if set(ref_rows["patient_id"]) != ids:
            raise ValueError(f"{key}: a paired difference needs the same patients in both runs")
        mine = measure_parts(own, run.loc[rows, columns], constants, IDENTITY)
        theirs = measure_parts(own, ref_rows[columns], constants, IDENTITY)
        paired = list(settings["paired"])
        result = bootstrap_measures(
            mine, {**settings, "measures": paired}, reference=theirs, calibration_points=False
        )
        out[key] = result["paired"]
    return out


def seed_spread(
    scores: Mapping[str, Mapping[str, Mapping[str, float]]], measures: Sequence[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per LOG key and measure, the seed repeats' values and their spread (max - min), from each
    run's `scores.json` ({run: {LOG key: {measure: value}}}). Reported beside the CIs, never
    mixed into them."""
    keys = {run: set(by_key) for run, by_key in scores.items()}
    if len({frozenset(k) for k in keys.values()}) != 1:
        raise ValueError(f"the seed repeats have different LOG keys: {keys}")
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key in sorted(next(iter(keys.values()))):
        out[key] = {}
        for measure in measures:
            values = {run: float(by_key[key][measure]) for run, by_key in scores.items()}
            out[key][measure] = {
                "runs": values,
                "spread": max(values.values()) - min(values.values()),
            }
    return out


# --- Inputs and guards ----------------------------------------------------------------------------


def _meta(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / "meta.json"
    if not path.exists():
        raise RunRefusedError(f"{path} not found: {Path(run_dir).name} is not a finished run")
    return json.loads(path.read_text(encoding="utf-8"))


def check_final_input(run_dir: Path, tag: str) -> dict[str, Any]:
    """The `meta.json` of an input run folder; raises `RunRefusedError` unless it is a finished
    final run (`eval: test`) of the tag `tag`."""
    meta = _meta(run_dir)
    name = Path(run_dir).name
    if meta.get("eval") != EVAL_PART:
        raise RunRefusedError(f"{name} is not a final run (eval {meta.get('eval')!r}, not test)")
    if meta.get("tag") != tag:
        raise RunRefusedError(f"{name} carries the tag {meta.get('tag')!r}, not {tag!r}")
    return meta


def scored_patients(folder: Path) -> set[str]:
    """The scored patients of one setup folder: its `kind == "scored"` rows, or every row of a
    replay's predictions (which hold scored rows only)."""
    predictions = pd.read_parquet(Path(folder) / "predictions.parquet")
    if "kind" in predictions:
        predictions = predictions[predictions["kind"] == "scored"]
    return set(predictions["patient_id"])


def check_same_scored_patients(runs_dir: Path, runs: Sequence[str], primary: str) -> None:
    """Raise `ValueError` unless each of `runs` scores, in every setup, exactly the primary run's
    patients (so its numbers sit beside the primary run's patient counts)."""
    for setup in SETUPS:
        expected = scored_patients(Path(runs_dir) / primary / setup)
        for run in runs:
            if scored_patients(Path(runs_dir) / run / setup) != expected:
                raise ValueError(f"{run} {setup}: other scored patients than {primary}")


def check_dev_input(run_dir: Path) -> dict[str, Any]:
    """The `meta.json` of a dev comparison run; raises `RunRefusedError` unless it is a finished
    dev run (never a final run)."""
    meta = _meta(run_dir)
    if meta.get("eval") == EVAL_PART:
        raise RunRefusedError(f"{Path(run_dir).name} is a final run, not a dev comparison run")
    return meta


# --- Data -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportData:
    """What the report reads of the patients: the split (dev and test rows), the labels of the
    dev and test patients and the cleaned records of the test patients."""

    split: pd.DataFrame
    labels: pd.DataFrame  # LABEL_COLUMNS, dev and test patients, sorted by KEYS
    cleaned: pd.DataFrame  # the cleaned records of the test patients


def load_report_data() -> ReportData:
    """The split and labels, test part unlocked (`final_eval=True`), and the cleaned test records.
    Dev patients are read through the dev path (no unlock)."""
    split = load_project_split(part="all", final_eval=True)
    dev_ids = split.loc[split["split"] == "dev", "patient_id"]
    test_ids = split.loc[split["split"] == EVAL_PART, "patient_id"]
    dev = load_patient_hours(["A", "B"], dev_ids)[LABEL_COLUMNS]
    test = load_patient_hours(["A", "B"], test_ids, final_eval=True)
    labels = pd.concat([dev, test[LABEL_COLUMNS]], ignore_index=True)
    labels = labels.sort_values(KEYS, kind="stable").reset_index(drop=True)
    cleaned = clean(test.sort_values(KEYS, kind="stable"), load_yaml(CLEANING_CONFIG))
    return ReportData(split, labels, cleaned.reset_index(drop=True))


# --- Analysis -------------------------------------------------------------------------------------


def _read_setup(folder: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    if not (folder / "predictions.parquet").exists():
        raise FileNotFoundError(f"{folder / 'predictions.parquet'} not found")
    entries = json.loads((folder / "thresholds.json").read_text(encoding="utf-8"))
    return pd.read_parquet(folder / "predictions.parquet"), entries


def _scores(run_dir: Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "scores.json").read_text(encoding="utf-8"))


def dev_numbers(
    runs: Sequence[Mapping[str, str]], runs_dir: Path, dev_measures: Mapping[str, Any] | None
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per final run and LOG key, its reference run's dev numbers: `DEV_SCORES` of its
    `scores.json` and, when the M8-2 dev analysis has the run, the estimates of its
    `measures.json` (`m82`). Descriptive: the dev numbers chose the frozen system."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for run in runs:
        scores = _scores(Path(runs_dir) / run["reference"])
        m82 = (dev_measures or {}).get(run["reference"], {})
        by_key = {key: ci for by_setup in m82.values() for key, ci in by_setup.items()}
        out[run["id"]] = {}
        for key in LOG_KEYS:
            entry: dict[str, Any] = {"run": run["reference"]}
            entry.update({m: scores.get(key, {}).get(m) for m in DEV_SCORES})
            if key in by_key:
                entry["m82"] = {m: v["estimate"] for m, v in by_key[key]["ci"].items()}
            out[run["id"]][key] = entry
    return out


def summary_table(
    report: Mapping[str, Any],
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    scores: Mapping[str, Mapping[str, Any]],
    run_measures: Mapping[str, Mapping[str, Any]],
    spread: Mapping[str, Any],
    dev: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """One row per run x LOG key: role, patients and septic patients, the official scores, every
    CI (estimate, low, high), the dev numbers, seed spread (primary), labs per patient-day
    (AS_RECORDED for the primary run, the replay's own for NONE) and the run's per-hour
    sensitivity, specificity and prediction seconds per patient-hour."""
    roles = {report["primary"]: "primary"}
    roles.update({r: "reference" for r in report["references"]})
    roles.update({r: "seed_repeat" for r in report["seed_repeats"] if r not in roles})
    roles[report["replay_none"]] = "replay_none"

    def of_key(run: str, part: str, key: str) -> Any:
        found = (r[part][key] for r in results.get(run, {}).values() if key in r[part])
        return next(found, None)

    rows = []
    for run, role in roles.items():
        for key in LOG_KEYS:
            row: dict[str, Any] = {"run": run, "role": role, "log_key": key}
            analysed, burden = of_key(run, "measures", key), of_key(run, "burden", key)
            # A run's own counts; runs not analysed here (seed repeats, the replay) score the
            # primary run's patients (`check_same_scored_patients`) and take its counts.
            counts = burden if burden is not None else of_key(report["primary"], "burden", key)
            if counts is not None:
                row["patients"] = counts["alarm"]["patients"]
                row["septic_patients"] = counts["alarm"]["septic_patients"]
            official = scores.get(run, {}).get(key, {})
            for m in ("utility", "auroc", "auprc"):
                if m in official:
                    row[f"{m}_official"] = official[m]
            if "labs_per_patient_day" in official:  # the replay's own requests
                row["labs_per_patient_day"] = official["labs_per_patient_day"]
            if analysed is not None:
                for m, ci in analysed["ci"].items():
                    row[m], (row[f"{m}_ci_low"], row[f"{m}_ci_high"]) = ci["estimate"], ci["ci"]
            if role == "primary" and burden is not None:
                row["labs_per_patient_day_as_recorded"] = burden["labs_per_patient_day_as_recorded"]
                for m, entry in spread.get(key, {}).items():
                    row[f"seed_spread_{m}"] = entry["spread"]
            for m, value in run_measures.get(run, {}).get(key, {}).items():
                if m in ("hour_sensitivity", "hour_specificity", "seconds_per_patient_hour"):
                    row[m] = value
            for m, value in dev.get(run, {}).get(key, {}).items():
                if m == "m82":
                    row.update({f"dev_m82_{k}": v for k, v in value.items()})
                elif m != "run":
                    row[f"dev_{m}"] = value
            rows.append(row)
    return pd.DataFrame(rows)


# --- Outputs --------------------------------------------------------------------------------------


def forest_figure(
    path: Path,
    report: Mapping[str, Any],
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    dev: Mapping[str, Mapping[str, Any]],
) -> None:
    """Utility and AUROC with their CIs for the primary run and the references, one panel per
    LOG key and measure; the dev number of each run beside it (hollow marker)."""
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    runs = [report["primary"], *report["references"]]
    fig, axes = plt.subplots(2, len(LOG_KEYS), figsize=(4 * len(LOG_KEYS), 6), squeeze=False)
    for row, measure in enumerate(SPREAD_MEASURES):
        for col, key in enumerate(LOG_KEYS):
            ax = axes[row][col]
            for y, run in enumerate(runs):
                ci = next(
                    (
                        r["measures"][key]["ci"].get(measure)
                        for r in results[run].values()
                        if key in r["measures"]
                    ),
                    None,
                )
                if ci is not None and None not in ci["ci"]:
                    low, high = ci["ci"]
                    ax.errorbar(
                        ci["estimate"], y, xerr=[[ci["estimate"] - low], [high - ci["estimate"]]],
                        fmt="o", color="C0", capsize=3, label="test" if y == 0 else None,
                    )  # fmt: skip
                value = dev.get(run, {}).get(key, {}).get(measure)
                if value is not None:
                    ax.plot(value, y + 0.2, "o", mfc="none", color="C1",
                            label="dev" if y == 0 else None)  # fmt: skip
            ax.set_yticks(range(len(runs)), runs)
            ax.set_title(f"{key}: {measure}")
            ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _write_calibration(partial: Path, primary: Mapping[str, Mapping[str, Any]]) -> None:
    """Per setup of the primary run: its calibration record, utility calibration, and the
    reliability and utility-calibration curves as CSVs."""
    for setup, result in primary.items():
        folder = partial / "calibration" / setup
        folder.mkdir(parents=True)
        write_json(folder / "calibration.json", result.get("calibration"))
        write_json(folder / "utility_calibration.json", result.get("utility_calibration"))
        reliability, utility = calibration_tables({setup: result})
        reliability.to_csv(folder / "reliability.csv", index=False)
        utility.to_csv(folder / "utility_calibration.csv", index=False)


# --- CLI ------------------------------------------------------------------------------------------


def main(
    argv: list[str] | None = None,
    *,
    root: Path = Path("."),
    load: Callable[[], ReportData] = load_report_data,
    git_check: GitCheck = git_state,
    tag_check: TagCheck = head_tags,
    untracked_check: UntrackedCheck = untracked_files,
) -> int:
    """Write the final report. The keyword arguments exist for tests only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    root = Path(root)

    # 1. Config and guards: nothing is loaded before every check passed.
    final = validate_final_config(load_yaml(args.config))
    if "report" not in final:
        raise ValueError(f"{args.config} has no report section")
    report = final["report"]
    runs_dir = root / RUNS_DIR
    out_dir = runs_dir / report["id"]
    if out_dir.exists():
        raise RunRefusedError(f"{out_dir} exists; never overwritten")
    refuse_partial(out_dir)
    sha, dirty = git_check()
    if dirty:
        raise RunRefusedError("the git tree is dirty; the final report runs on a clean tree")
    if final["tag"] not in tag_check():
        raise RunRefusedError(f"HEAD does not carry the tag {final['tag']!r}")
    untracked = untracked_check([Path(args.config)])
    if untracked:
        raise RunRefusedError(
            f"untracked files {untracked}: every config and source file must be in the tagged "
            "commit"
        )
    inputs = [run["id"] for run in final["runs"]] + [report["replay_none"]]
    metas = {run: check_final_input(runs_dir / run, final["tag"]) for run in inputs}
    replay = metas[report["replay_none"]]
    if replay.get("policy") != NONE_POLICY or replay.get("source_run") != report["primary"]:
        raise RunRefusedError(
            f"{report['replay_none']} must be the {NONE_POLICY} replay of {report['primary']}"
        )
    for run in final["runs"]:
        check_dev_input(runs_dir / run["reference"])
    m82_dir = runs_dir / report["dev_measures"]
    dev_measures = None
    if (m82_dir / "measures.json").exists():
        check_dev_input(m82_dir)
        dev_measures = json.loads((m82_dir / "measures.json").read_text(encoding="utf-8"))

    # 2. The patients: labels of dev and test, cleaned test records.
    print("[final-report] labels and test records ...", flush=True)
    data = load()
    constants = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))
    panels = load_yaml(PANELS_CONFIG)
    targets = utility_targets(data.labels[[*KEYS, "SepsisLabel"]], constants)
    settings = final["bootstrap"]
    rank = list(report["rank_measures"])
    trigger = final["operating_points"]["news_trigger"]
    common = dict(
        targets=targets,
        cleaned=data.cleaned,
        panels_config=panels,
        settings=settings,
        rank_measures=rank,
        persistence=final["operating_points"]["persistence"],
        utility_bins=int(report["utility_bins"]),
        scored_part=EVAL_PART,
    )

    # 3. Per run and setup.
    results: dict[str, dict[str, Any]] = {}
    paired: dict[str, dict[str, Any]] = {}
    for run in [report["primary"], *report["references"]]:
        primary = run == report["primary"]
        results[run] = {}
        for setup in SETUPS:
            folder = runs_dir / run / setup
            print(f"[final-report] {run} {setup} ...", flush=True)
            predictions, entries = _read_setup(folder)
            if primary:
                record = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
                check_stored_threshold(record, entries, setup)
                extra: dict[str, Any] = {
                    "measures": [m for m in settings["measures"] if m not in RANK_MEASURES],
                    "calibrate": True,
                    "platt_maps": stored_platt_maps(record),
                    "training_side": TRAINING_SIDE[setup],
                }
            else:
                extra = {
                    "measures": [m for m in settings["measures"] if m in ALARM_MEASURES],
                    "calibrate": False,
                    "fixed_trigger": (trigger["score_at_least"] if run == trigger["run"] else None),
                }
            results[run][setup] = analyse_setup(
                predictions, entries, data.labels, data.split, setup, constants, **common, **extra
            )
    for setup in SETUPS:
        mine, _ = _read_setup(runs_dir / report["primary"] / setup)
        theirs, _ = _read_setup(runs_dir / report["paired_reference"] / setup)
        paired.update(
            paired_differences(mine, theirs, data.labels, data.split, setup, constants, settings)
        )

    analysed = {report["primary"], *report["references"]}
    check_same_scored_patients(
        runs_dir, [run for run in inputs if run not in analysed], report["primary"]
    )
    scores = {run: _scores(runs_dir / run) for run in inputs}
    run_measures = {
        run["id"]: json.loads((runs_dir / run["id"] / "measures.json").read_text("utf-8"))
        for run in final["runs"]
    }
    spread = seed_spread({r: scores[r] for r in report["seed_repeats"]}, SPREAD_MEASURES)
    dev = dev_numbers(final["runs"], runs_dir, dev_measures)
    replay_none = {
        key: {
            "none_utility": value["utility"],
            "none_labs_per_patient_day": value["labs_per_patient_day"],
            "as_recorded_utility": scores[report["primary"]][key]["utility"],
            "as_recorded_labs_per_patient_day": next(
                r["burden"][key]["labs_per_patient_day_as_recorded"]
                for r in results[report["primary"]].values()
                if key in r["burden"]
            ),
        }
        for key, value in scores[report["replay_none"]].items()
    }

    # 4. Outputs.
    partial = out_dir.with_name(out_dir.name + ".partial")
    partial.mkdir(parents=True)
    shutil.copyfile(args.config, partial / "final_eval.yaml")
    write_json(
        partial / "measures.json",
        {
            "runs": {r: {s: v["measures"] for s, v in by.items()} for r, by in results.items()},
            "paired": {f"{report['primary']} - {report['paired_reference']}": paired},
            "seed_spread": spread,
            "replay_none": replay_none,
            "dev": dev,
        },
    )
    write_json(
        partial / "burden.json",
        {r: {s: v["burden"] for s, v in by.items()} for r, by in results.items()},
    )
    _write_calibration(partial, results[report["primary"]])
    summary_table(report, results, scores, run_measures, spread, dev).to_csv(
        partial / "summary.csv", index=False
    )
    calibration_figures(partial, results[report["primary"]])
    forest_figure(partial / "figures" / "forest.png", report, results, dev)
    write_json(
        partial / "meta.json",
        {
            "id": report["id"],
            "eval": EVAL_PART,
            "tag": final["tag"],
            "sha": sha,
            "date": date.today().isoformat(),
            "inputs": {run: sha256_file(runs_dir / run / "meta.json") for run in inputs},
            "dev_runs": {
                run["reference"]: sha256_file(runs_dir / run["reference"] / "meta.json")
                for run in final["runs"]
            },
            "dev_measures": None if dev_measures is None else report["dev_measures"],
            "command": " ".join(
                [Path(sys.argv[0]).name, *(sys.argv[1:] if argv is None else argv)]
            ),
            "wall_seconds": round(time.perf_counter() - started, 1),
        },
    )
    partial.rename(out_dir)
    print(f"[final-report] wrote {out_dir} in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
