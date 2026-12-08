"""Score the frozen system once on A-test and B-test (M8-1; ADR-0004 §4).

    uv run python -m sepsis.eval.final_eval configs/final_eval.yaml [--runs <id> ...]

This module and the replay's final flag are the only callers that pass `final_eval=True`
(`tests/test_final_eval.py` checks it). Each run in the final config is an experiment config
refit on dev and scored on test, through the runner's own code:
- **A_to_B / B_to_A**: the out-of-fold threshold over the stored folds of the training hospital's
  dev part, then one model on that whole dev part scores the other hospital's test part.
- **mix (pooled)**: the runner's `plan` on all of A-dev + B-dev: the out-of-fold threshold over
  the 5 stored folds (`tune_pooled_threshold`), then one model on all dev patients scores A-test
  and B-test with that one threshold, reported per hospital (mix -> A, mix -> B).

Guards, all before any patient is loaded: the final config and every experiment config are
checked; ids already in the LOG and finished run folders are refused; the tree must be clean,
HEAD must carry the config's tag, and the configs and every file under src/ and configs/ must be
tracked. Each run's config must equal its reference run's stored config (except id, note and
hypothesis), the threshold grid that run's stored grid, and its model type must have a saved-model
format (`sepsis.eval.model_files`). Then, still before any test patient
is loaded, the reference run is reproduced on dev: A_to_B through the runner's single-plan path
(the path the pooled mix model takes), scores and tuned threshold, and the A_to_B and B_to_A
refits (`sepsis.eval.refit.check_against_run`). After each setup, every model must have been
fitted on dev patients only and every scored row must be a planned test patient.

Each setup folder also gets the model that scored test (`model.txt` and `model.joblib` for
LightGBM, `model.json` for rule models) and `calibration.json` (threshold, and the Platt map fitted
on the training side's out-of-fold scores, `platt_from_oof`); their sha256 and the LightGBM,
joblib, statsmodels and Python versions go into `meta.json`. The fixed trigger's run
(`operating_points.news_trigger.run`) must be a `news_score` run. Secondary operating points
(`operating_points`: persistence alerts, NEWS's fixed trigger) are computed afterwards from the
saved outputs
(`sepsis.eval.operating_points`), never here.

Each run folder is written as `<id>.partial`, renamed, then its LOG row (eval `test`) is appended,
as in `sepsis.eval.run_experiment`. A crashed run may be rerun unchanged (`--runs`).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sepsis.config import EVAL_CONFIG, FEATURES_CONFIG, PROTOCOL_CONFIG, load_yaml
from sepsis.data.panels import PREPROCESSING_CONFIG
from sepsis.data.splits import cross_hospital, load_patient_hours, load_project_split, mix_folds
from sepsis.eval.bootstrap import PlattFitError, platt_from_oof, validate_bootstrap_settings
from sepsis.eval.experiment_config import (
    ID_PATTERN,
    check_model_type,
    model_factory,
    validate_experiment_config,
)
from sepsis.eval.measures import seconds_per_patient_hour, sensitivity_specificity
from sepsis.eval.model_files import check_savable, save_model_files, sha256_file
from sepsis.eval.operating_points import check_news_trigger_model, validate_operating_points
from sepsis.eval.refit import (
    CROSS_HOSPITAL,
    SCORE_ATOL,
    check_against_run,
    load_run,
    refit_cross_hospital,
)
from sepsis.eval.run_experiment import (
    LOG_PATH,
    RUNS_DIR,
    DevData,
    GitCheck,
    RunRefusedError,
    git_state,
    load_dev_tables,
    logged_ids,
    open_partial,
    publish_run,
    resolved_configs,
    versions,
    write_json,
    write_resolved,
    write_setup_results,
)
from sepsis.eval.runner import (
    FoldPlan,
    SetupResult,
    log_row,
    plan,
    plan_setup,
    red_flags,
    run_setup,
)
from sepsis.eval.scorer import scorer_sha256
from sepsis.eval.tables import KEYS, Tables, build_tables, check_tables
from sepsis.eval.threshold import SETUPS, tune_pooled_threshold, tune_threshold
from sepsis.labels.utility import UtilityConstants
from sepsis.risk.base import RiskModel

TOP_KEYS = {"tag", "reference_run", "runs", "bootstrap", "operating_points"}
OPTIONAL_KEYS = {"report"}  # the test-side analysis (`sepsis.eval.final_report`)
RUN_KEYS = {"id", "config", "note", "reference"}
REPORT_KEYS = {
    "id",
    "primary",
    "seed_repeats",
    "references",
    "paired_reference",
    "replay_none",
    "rank_measures",
    "utility_bins",
    "dev_measures",
}
RANK_MEASURES = ("auroc", "auprc")
# Keys a run's experiment config may differ in from its reference run's stored config.
FREE_KEYS = {"id", "note", "hypothesis"}
# Untracked files here would run without being part of the tagged commit.
PROVENANCE_DIRS = ("src", "configs")
ID_PREFIX = "final-"  # final ids never collide with development ids
EVAL_PART = "test"

TagCheck = Callable[[], set[str]]
UntrackedCheck = Callable[[Sequence[Path]], list[str]]


def head_tags() -> set[str]:
    """The git tags on HEAD."""
    out = subprocess.run(
        ["git", "tag", "--points-at", "HEAD"], capture_output=True, text=True, check=True
    ).stdout
    return set(out.split())


def refuse_partial(run_dir: Path) -> None:
    """Refuse a final id whose `.partial` folder exists: a crashed or refused final run must be
    inspected and removed deliberately, and a rerun disclosed (the plan's crash rule)."""
    partial = Path(run_dir).with_name(Path(run_dir).name + ".partial")
    if partial.exists():
        raise RunRefusedError(
            f"{partial} exists: a final run of this id was started before. Inspect it and remove "
            "it deliberately; a rerun must be disclosed in the report (crash rule)"
        )


def untracked_paths(paths: Sequence[Path], *, cwd: Path | None = None) -> list[str]:
    """The given paths git does not track (`git ls-files --error-unmatch`)."""
    out = []
    for path in paths:
        found = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", str(path)], cwd=cwd, capture_output=True
        )
        if found.returncode:
            out.append(Path(path).as_posix())
    return out


def untracked_under(*, cwd: Path | None = None) -> list[str]:
    """Untracked, not ignored files under `src/` and `configs/` (the clean-tree check skips
    untracked files)."""
    out = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", *PROVENANCE_DIRS],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(out.split())


def untracked_files(paths: Sequence[Path]) -> list[str]:
    """`untracked_paths(paths)` plus `untracked_under()`, in the working directory."""
    return untracked_paths(paths) + untracked_under()


# --- Config ---------------------------------------------------------------------------------------


def _keys(section: Any, expected: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(section, Mapping):
        raise ValueError(f"{where} must be a mapping")
    missing, unknown = sorted(expected - set(section)), sorted(set(section) - expected)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    return section


def validate_final_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return the final config if it follows the schema; raise `ValueError` otherwise. The
    `report` section is optional here (the final runs do not read it) and checked if present."""
    _keys(cfg, TOP_KEYS | (OPTIONAL_KEYS & set(cfg)), "the final config")
    for key in ("tag", "reference_run"):
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f"{key} must be a non-empty string")
    runs = cfg["runs"]
    if not isinstance(runs, list) or not runs:
        raise ValueError("runs must be a non-empty list")
    for run in runs:
        _keys(run, RUN_KEYS, "a run")
        if not isinstance(run["id"], str) or not ID_PATTERN.match(run["id"]):
            raise ValueError("a run id must be lowercase letters, digits and dashes")
        if not run["id"].startswith(ID_PREFIX):
            raise ValueError(f"run id {run['id']!r} must start with {ID_PREFIX!r}")
        if not all(isinstance(run[key], str) for key in ("note", "config", "reference")):
            raise ValueError("a run's config, note and reference must be strings")
    ids = [run["id"] for run in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("run ids must be distinct")
    validate_bootstrap_settings(cfg["bootstrap"])
    validate_operating_points(cfg["operating_points"], run_ids=set(ids))
    if "report" in cfg:
        validate_report(cfg["report"], cfg)
    return dict(cfg)


def validate_report(report: Any, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `report` section if valid against the final config `cfg`; raise `ValueError`
    otherwise. Its runs are the config's runs (the replay a `final-` id); the primary run is not
    a reference, the paired reference is one, and the fixed trigger's run is analysed."""
    _keys(report, REPORT_KEYS, "report")
    ids = {run["id"] for run in cfg["runs"]}
    if not isinstance(report["id"], str) or not ID_PATTERN.match(report["id"]):
        raise ValueError("report.id must be lowercase letters, digits and dashes")
    if report["id"] in ids or report["id"] == report["replay_none"]:
        raise ValueError("report.id must differ from every input run id")
    references, seeds = report["references"], report["seed_repeats"]
    for name, value in (("references", references), ("seed_repeats", seeds)):
        if not isinstance(value, list) or not value or len(set(value)) != len(value):
            raise ValueError(f"report.{name} must be a non-empty list of distinct run ids")
    if report["primary"] not in ids or not set(references) <= ids or not set(seeds) <= ids:
        raise ValueError(f"report: primary, references and seed_repeats must be runs of {ids}")
    if report["primary"] in references or report["primary"] not in seeds:
        raise ValueError("report: the primary run is a seed repeat and never a reference")
    if report["paired_reference"] not in references:
        raise ValueError("report.paired_reference must be one of report.references")
    if cfg["operating_points"]["news_trigger"]["run"] not in references:
        raise ValueError("report.references must hold operating_points.news_trigger.run")
    replay = report["replay_none"]
    if not isinstance(replay, str) or not replay.startswith(ID_PREFIX) or replay in ids:
        raise ValueError(f"report.replay_none must be a {ID_PREFIX!r} replay id, not a run")
    rank = report["rank_measures"]
    if not isinstance(rank, list) or not set(rank) <= set(RANK_MEASURES):
        raise ValueError(f"report.rank_measures must be a list of {list(RANK_MEASURES)}")
    if not set(rank) <= set(cfg["bootstrap"]["measures"]):
        raise ValueError("report.rank_measures must be measures of bootstrap.measures")
    bins = report["utility_bins"]
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("report.utility_bins must be an integer >= 1")
    dev = report["dev_measures"]
    if not isinstance(dev, str) or not ID_PATTERN.match(dev) or dev.startswith(ID_PREFIX):
        raise ValueError("report.dev_measures must be a dev analysis id (never a final run)")
    return dict(report)


# --- Plans and setups -----------------------------------------------------------------------------


def _ids(table: pd.DataFrame) -> tuple[str, ...]:
    return tuple(sorted(table["patient_id"]))


def final_plans(split: pd.DataFrame, setup: str) -> list[FoldPlan]:
    """The one plan of a setup in the final evaluation: the runner's `plan` on the setup's dev
    training side (all 5 stored folds), scoring the test part of the evaluated hospital(s).

    `split` must hold the test rows (`load_project_split(part="all", final_eval=True)`).
    """
    if setup not in SETUPS:
        raise ValueError(f"setup must be one of {SETUPS}")
    test = split[split["split"] == "test"]
    if setup == "mix":
        training, scored = mix_folds(split), test
    else:
        training, _ = cross_hospital(split, train=setup[0])
        scored = test[test["hospital"] == setup[-1]]
    if scored.empty:
        raise ValueError(f"{setup}: the split has no test patients to score")
    final = plan(setup, training, scored=_ids(scored), k=None)
    if set(final.refit) & set(final.scored):
        raise ValueError(f"{setup}: a scored patient is on the training side")
    return [final]


def run_final_setup(
    tables: Tables,
    labels: pd.DataFrame,
    split: pd.DataFrame,
    setup: str,
    *,
    new_model: Callable[[], RiskModel],
    target: str,
    grid: Mapping[str, float],
    score_jobs: int = 1,
) -> SetupResult:
    """`run_setup` with the final plan; mix tunes one pooled threshold for both hospitals.

    Raises unless every model was fitted on dev patients only and every scored row is a test
    patient scored by the plan's refit (`check_fitted_on_dev`)."""
    plans = final_plans(split, setup)
    result = run_setup(
        tables,
        labels,
        split,
        setup,
        new_model=new_model,
        target=target,
        grid=grid,
        score_jobs=score_jobs,
        plans=plans,
        tune=tune_pooled_threshold if setup == "mix" else tune_threshold,
        keep_models=True,
    )
    check_fitted_on_dev(plans, split, result)
    if len(result.models) != 1:  # the model that scored test is saved with the run
        raise ValueError(f"{setup}: expected one scoring model, got {len(result.models)}")
    return result


def check_fitted_on_dev(
    plans: Sequence[FoldPlan], split: pd.DataFrame, result: SetupResult
) -> None:
    """Raise unless every model of `plans` fits dev patients only and the scored rows of
    `result` are exactly the plans' scored test patients."""
    dev = set(split.loc[split["split"] == "dev", "patient_id"])
    test = set(split.loc[split["split"] == "test", "patient_id"])
    for p in plans:
        fits = [set(p.refit), *(set(fit) for _, fit, _ in p.inner)]
        if any(not fit <= dev for fit in fits):
            raise ValueError(f"{p.setup}: a model was fitted on a patient outside the dev part")
    scored = result.predictions.loc[result.predictions["kind"] == "scored", "patient_id"]
    planned = set().union(*(set(p.scored) for p in plans))
    if set(scored) != planned or not planned <= test:
        raise ValueError(f"{result.setup}: scored rows other than the plans' test patients")


# --- Reference check and tables -------------------------------------------------------------------


def check_reference(
    run_dir: Path, grid: Mapping[str, float], score_jobs: int = 1
) -> dict[str, Any]:
    """Raise unless the code reproduces the reference run on dev (dev patients only).

    - A_to_B through the runner's single-plan path (`run_setup` with `plans` and `tune`, the path
      the pooled mix model takes): its out-of-fold and scored predictions must equal the stored
      ones within `SCORE_ATOL`, and its tuned threshold the stored `A_to_B/thresholds.json`.
    - A_to_B and B_to_A refit with `refit_cross_hospital`, checked by `check_against_run`.
    """
    cfg, preprocessing = load_run(run_dir)
    dev = load_dev_tables(cfg)
    result = run_setup(
        dev.tables,
        dev.labels,
        dev.split,
        "A_to_B",
        new_model=model_factory(cfg, preprocessing),
        target=cfg["target"],
        grid=grid,
        score_jobs=score_jobs,
        plans=plan_setup(dev.split, "A_to_B"),
        tune=tune_threshold,
    )
    stored = pd.read_parquet(Path(run_dir) / "A_to_B" / "predictions.parquet")
    keys = [*KEYS, "kind"]
    mine = result.predictions.sort_values(keys).reset_index(drop=True)
    stored = stored.sort_values(keys).reset_index(drop=True)
    if not mine[keys].equals(stored[keys]) or not np.allclose(
        mine["score"], stored["score"], rtol=0, atol=SCORE_ATOL
    ):
        raise ValueError("A_to_B: the runner's plan path does not reproduce the run's scores")
    (stored_threshold,) = [
        t["threshold"]
        for t in json.loads((Path(run_dir) / "A_to_B" / "thresholds.json").read_text("utf-8"))
    ]
    (threshold,) = [t["threshold"] for t in result.thresholds]
    if abs(threshold - stored_threshold) > SCORE_ATOL:
        raise ValueError(
            f"A_to_B: the tuned threshold {threshold!r} does not reproduce the run's "
            f"{stored_threshold!r}"
        )
    rows = {}
    for setup in CROSS_HOSPITAL:
        refit = refit_cross_hospital(cfg, preprocessing, dev.tables, dev.split, setup)
        check_against_run(refit, run_dir)
        rows[setup] = len(refit.scores)
    return {
        "run": Path(run_dir).name,
        "setups": list(CROSS_HOSPITAL),
        "scored_rows": rows,
        "threshold_A_to_B": threshold,
    }


def check_frozen(cfg: Mapping[str, Any], reference_dir: Path, grid: Mapping[str, float]) -> None:
    """Raise `RunRefusedError` unless `cfg` equals the reference run's stored config (except
    id, note and hypothesis) and `grid` equals its stored threshold grid."""
    if not Path(reference_dir).is_dir():
        raise RunRefusedError(f"the reference run {reference_dir} is missing")
    stored = load_yaml(Path(reference_dir) / "config.yaml")
    mine = {k: v for k, v in cfg.items() if k not in FREE_KEYS}
    if mine != {k: v for k, v in stored.items() if k not in FREE_KEYS}:
        raise RunRefusedError(
            f"{cfg['id']}: its config differs from the reference run {Path(reference_dir).name}"
        )
    stored_grid = load_yaml(Path(reference_dir) / "resolved" / "eval_grid.yaml")
    if dict(grid) != stored_grid:
        raise RunRefusedError(
            f"the threshold grid {dict(grid)} differs from {Path(reference_dir).name}'s "
            f"{stored_grid}"
        )


def with_test(dev: DevData, test_hours: pd.DataFrame) -> tuple[Tables, pd.DataFrame]:
    """The dev tables plus the test patients' tables (same settings), aligned, and their labels
    (`patient_id, hour, hospital, SepsisLabel`). Models fit on dev rows only (the plans)."""
    test = build_tables(test_hours, dev.settings)
    if test.feature_columns != dev.tables.feature_columns:
        raise ValueError("the test tables have other feature columns than the dev tables")
    if set(test.targets["patient_id"]) & set(dev.tables.targets["patient_id"]):
        raise ValueError("a test patient is among the dev patients")
    tables = Tables(
        train_X=pd.concat([dev.tables.train_X, test.train_X], ignore_index=True),
        eval_X=pd.concat([dev.tables.eval_X, test.eval_X], ignore_index=True),
        targets=pd.concat([dev.tables.targets, test.targets], ignore_index=True),
        feature_columns=dev.tables.feature_columns,
    )
    check_tables(tables)
    columns = [*KEYS, "hospital", "SepsisLabel"]
    labels = pd.concat([dev.labels, test_hours[columns]], ignore_index=True)
    return tables, labels


def setup_measures(
    results: Mapping[str, SetupResult], labels: pd.DataFrame, constants: UtilityConstants
) -> dict[str, dict[str, Any]]:
    """Per LOG key: sensitivity/specificity at the threshold (per hour and patient) and the
    prediction seconds per patient-hour of the setup's scored model."""
    out = {}
    for setup, result in results.items():
        scored = result.predictions[result.predictions["kind"] == "scored"]
        seconds = seconds_per_patient_hour(result.folds)
        for name in result.scores:
            key = setup if name == "all" else f"{setup}_{name}"
            own = labels[labels["patient_id"].isin(set(scored["patient_id"]))]
            if name != "all":
                own = own[own["hospital"] == name]
            preds = scored[scored["patient_id"].isin(set(own["patient_id"]))]
            out[key] = {
                **sensitivity_specificity(own, preds[[*KEYS, "score", "alarm"]], constants),
                "seconds_per_patient_hour": seconds,
            }
    return out


TRAINING_SIDE = {"A_to_B": "A-dev", "B_to_A": "B-dev", "mix": "A-dev + B-dev"}


def calibration_record(
    result: SetupResult,
    labels: pd.DataFrame,
    split: pd.DataFrame,
    constants: UtilityConstants,
) -> dict[str, Any]:
    """`calibration.json` of one setup: its frozen threshold and the Platt map fitted on its
    training side's out-of-fold scores (`platt_from_oof`, scored hours only).

    A Platt map with no finite fit (`PlattFitError`) is recorded as `platt: null` with the
    reason, so a one-time final run is not lost to it; calibration is then never computed from
    it. Any other error, a patient outside the training side (`ThresholdLeakError`) included,
    stops the run."""
    (threshold,) = [t["threshold"] for t in result.thresholds]
    oof = result.predictions[result.predictions["kind"] == "oof"]
    record: dict[str, Any] = {
        "setup": result.setup,
        "training_side": TRAINING_SIDE[result.setup],
        "training_patients": int(oof["patient_id"].nunique()),
        "threshold": float(threshold),
        "alarm": "score > threshold",
        "platt_fitted_on": "training-side out-of-fold scores, scored hours only",
    }
    try:
        a, b = platt_from_oof(labels, result.predictions, split, result.setup, constants)
    except PlattFitError as error:
        return {**record, "platt": None, "platt_error": str(error)}
    return {**record, "platt": {"a": a, "b": b}}


def write_model_files(
    folder: Path,
    result: SetupResult,
    labels: pd.DataFrame,
    split: pd.DataFrame,
    constants: UtilityConstants,
) -> dict[str, str]:
    """The setup's scoring model (`save_model_files`; `run_final_setup` checked there is one)
    and `calibration.json` in `folder`; returns {file name: sha256}."""
    calibration = calibration_record(result, labels, split, constants)
    files = save_model_files(result.models[0], folder, threshold=calibration["threshold"])
    write_json(folder / "calibration.json", calibration)
    return {**files, "calibration.json": sha256_file(folder / "calibration.json")}


# --- CLI ------------------------------------------------------------------------------------------


def main(
    argv: list[str] | None = None,
    *,
    root: Path = Path("."),
    git_check: GitCheck = git_state,
    tag_check: TagCheck = head_tags,
    untracked_check: UntrackedCheck = untracked_files,
    grid: Mapping[str, float] | None = None,
) -> int:
    """Run the final evaluation. The keyword arguments exist for tests only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--runs", nargs="+", help="run only these ids (after a crash)")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    root = Path(root)

    # 1. Configs, then refusals: nothing is loaded before every check passed.
    final = validate_final_config(load_yaml(args.config))
    runs = final["runs"]
    if args.runs:
        unknown = sorted(set(args.runs) - {run["id"] for run in runs})
        if unknown:
            raise ValueError(f"--runs: {unknown} are not runs of {args.config}")
        runs = [run for run in runs if run["id"] in set(args.runs)]
    features_config = load_yaml(FEATURES_CONFIG)
    configs = {}
    for run in runs:
        cfg = validate_experiment_config(load_yaml(Path(run["config"])), features_config)
        check_model_type(cfg)
        check_savable(cfg["model"]["type"])
        if set(cfg["split"]["setups"]) != set(SETUPS):
            raise ValueError(f"{run['config']}: the final evaluation runs every setup {SETUPS}")
        configs[run["id"]] = {**cfg, "id": run["id"], "note": run["note"]}
    trigger = final["operating_points"]["news_trigger"]["run"]
    (trigger_run,) = [run for run in final["runs"] if run["id"] == trigger]
    trigger_cfg = validate_experiment_config(
        load_yaml(Path(trigger_run["config"])), features_config
    )
    check_news_trigger_model(trigger_cfg["model"]["type"], trigger)
    log_path = root / LOG_PATH
    logged = sorted(set(configs) & logged_ids(log_path))
    if logged:
        raise RunRefusedError(f"ids {logged} are already in {log_path}; never reuse an id")
    for run_id in configs:
        if (root / RUNS_DIR / run_id).exists():
            raise RunRefusedError(f"{root / RUNS_DIR / run_id} exists; never overwritten")
        refuse_partial(root / RUNS_DIR / run_id)
    sha, dirty = git_check()
    if dirty:
        raise RunRefusedError("the git tree is dirty; the final evaluation runs on a clean tree")
    if final["tag"] not in tag_check():
        raise RunRefusedError(f"HEAD does not carry the tag {final['tag']!r}")
    untracked = untracked_check([Path(args.config), *(Path(run["config"]) for run in runs)])
    if untracked:
        raise RunRefusedError(
            f"untracked files {untracked}: every config and source file must be in the tagged "
            "commit"
        )
    eval_config = load_yaml(EVAL_CONFIG)
    grid = dict(eval_config["threshold"]["grid"] if grid is None else grid)
    reference_dir = root / RUNS_DIR / final["reference_run"]
    if not reference_dir.is_dir():
        raise RunRefusedError(f"the reference run {reference_dir} is missing")
    for run in runs:
        check_frozen(configs[run["id"]], root / RUNS_DIR / run["reference"], grid)

    # 2. Dev only: the reference run must be reproduced (scores and threshold).
    score_jobs = int(eval_config["parallel"]["score_jobs"])
    print(f"[final] reference check on {final['reference_run']} ...", flush=True)
    reference = check_reference(reference_dir, grid, score_jobs)

    # 3. The test part, unlocked here and nowhere else in the risk pipeline.
    split = load_project_split(part="all", final_eval=True)
    test_split = split[split["split"] == "test"]
    test_hours = load_patient_hours(["A", "B"], test_split["patient_id"], final_eval=True)
    test_hours = test_hours.sort_values(KEYS, kind="stable").reset_index(drop=True)
    counts = test_split.groupby("hospital")["septic"].agg(["size", "sum"])
    test_patients = {str(h): int(n) for h, n in counts["size"].items()}
    test_septic = {str(h): int(n) for h, n in counts["sum"].items()}

    limits = load_yaml(PROTOCOL_CONFIG)["red_flags"]
    preprocessing = load_yaml(PREPROCESSING_CONFIG)["b1"]

    # 4. Each run: dev tables (cached as in development) plus the test tables, every setup.
    for run in runs:
        cfg = configs[run["id"]]
        run_started = time.perf_counter()
        dev = load_dev_tables(cfg)
        tables, labels = with_test(dev, test_hours)
        results = {}
        for setup in SETUPS:
            print(f"[{cfg['id']}] {setup} ...", flush=True)
            results[setup] = run_final_setup(
                tables,
                labels,
                split,
                setup,
                new_model=model_factory(cfg, preprocessing),
                target=cfg["target"],
                grid=grid,
                score_jobs=score_jobs,
            )
        _write_run(
            root=root,
            final=final,
            final_path=Path(args.config),
            run=run,
            cfg=cfg,
            dev=dev,
            results=results,
            labels=labels,
            split=split,
            features_config=features_config,
            grid=grid,
            limits=limits,
            preprocessing=preprocessing,
            meta={
                "sha": sha,
                "reference_check": reference,
                "bootstrap": dict(final["bootstrap"]),
                "test_patients": test_patients,
                "test_septic": test_septic,
                "scorer_sha256": scorer_sha256(Path(eval_config["scorer"]["path"])),
                "command": " ".join(
                    [Path(sys.argv[0]).name, *(sys.argv[1:] if argv is None else argv)]
                ),
                "run_seconds": round(time.perf_counter() - run_started, 1),
                "wall_seconds": round(time.perf_counter() - started, 1),
            },
        )
    return 0


def _write_run(
    *,
    root: Path,
    final: Mapping[str, Any],
    final_path: Path,
    run: Mapping[str, str],
    cfg: Mapping[str, Any],
    dev: DevData,
    results: Mapping[str, SetupResult],
    labels: pd.DataFrame,
    split: pd.DataFrame,
    features_config: Mapping[str, Any],
    grid: Mapping[str, float],
    limits: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    meta: Mapping[str, Any],
) -> None:
    run_dir = root / RUNS_DIR / cfg["id"]
    partial = open_partial(run_dir)
    (partial / "config.yaml").write_text(yaml.safe_dump(dict(cfg), sort_keys=False), "utf-8")
    (partial / "source_config.yaml").write_text(
        Path(run["config"]).read_text(encoding="utf-8"), encoding="utf-8"
    )
    (partial / "final_eval.yaml").write_text(final_path.read_text(encoding="utf-8"), "utf-8")
    write_resolved(
        partial,
        resolved_configs(features_config, dev.settings, grid, limits, preprocessing),
        dev.tables.feature_columns,
    )
    scores = write_setup_results(partial, results)
    write_json(partial / "measures.json", setup_measures(results, labels, dev.settings.labels))
    model_files = {
        setup: write_model_files(partial / setup, result, labels, split, dev.settings.labels)
        for setup, result in results.items()
    }
    today = date.today().isoformat()
    write_json(
        partial / "meta.json",
        {
            "id": cfg["id"],
            "eval": EVAL_PART,
            "tag": final["tag"],
            "date": today,
            "config": run["config"],
            "final_config": final_path.as_posix(),
            "seed": cfg["seed"],
            "cache": dev.cache,
            "versions": versions(),
            "setup_seconds": {s: r.seconds for s, r in results.items()},
            "model_files": model_files,
            "model_versions": {
                "python": platform.python_version(),
                **{p: version(p) for p in ("lightgbm", "joblib", "statsmodels")},
            },
            **meta,
        },
    )
    septic = meta["test_septic"]
    note = (
        f"{run['note']}; final evaluation on the test parts (tag {final['tag']}); "
        f"septic A-test {septic.get('A', 0)}, B-test {septic.get('B', 0)}"
    )
    row = log_row(
        {"id": cfg["id"], "note": note},
        Path(run["config"]).as_posix(),
        results,
        sha=meta["sha"],
        date=today,
        flags=red_flags(results, limits),
        eval_part=EVAL_PART,
    )
    publish_run(partial, run_dir, root / LOG_PATH, row)
    print(json.dumps(scores, indent=1))
    print(row)


if __name__ == "__main__":
    sys.exit(main())
