"""Export precomputed replays of a few dev patients for the bedside demo.

    uv run python -m sepsis.demo.export configs/demo.yaml

Reuses the replay machinery unchanged: the source run's model of one setup is refitted and checked
against the run (`replay_models`), with its frozen threshold. A seeded, stratified pick of that
model's scored patients is replayed twice through the engine, each policy wrapped in a
`RecordingPolicy`:
- MODEL: the VoI policy (`voi_policy_factory`), fitted on the setup's training side only;
- DOCTORS: AS_RECORDED, the clinicians' own orders.
Each policy reveals other labs, so the scores differ by policy: the app's toggle switches the
whole patient story.

Writes `<output_dir>/<name>/` (under data/, gitignored):
- `hours.parquet`: (policy, bed, hour) -> score, alarm, band, the view at t (vitals, latest
  revealed labs, `row_<lab>`), the feature row, requested panels and `status_<panel>`,
  `voi_<panel>` (MODEL only) and the top reasons (LightGBM contributions);
- `answers.parquet`: bed, septic, onset_hour, from the patient table. Read by the app only, for
  its answer-key toggle; never a model or policy input;
- `meta.json`: source run, setup, threshold, lambda, display settings, configs, git sha.
Beds (`Bed 01`, ...) replace the real patient ids, which name the hospital.

A presentation aid, not an experiment: no LOG row.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import Booster

from sepsis.config import load_yaml
from sepsis.data.panels import PANEL_NAMES
from sepsis.data.patients import patient_table
from sepsis.demo.record import RecordingPolicy, replay_codes
from sepsis.demo.view_model import risk_band, risk_index
from sepsis.eval import run_experiment
from sepsis.eval.refit import load_run
from sepsis.eval.run_experiment import RUNS_DIR, git_state
from sepsis.features.builder import with_blocks
from sepsis.labels.build_voi_features import load_voi_inputs
from sepsis.labels.utility import LABEL_COLUMNS
from sepsis.labels.voi import load_voi_config
from sepsis.replay.engine import replay
from sepsis.replay.models import replay_models
from sepsis.replay.run_policies import POLICIES, voi_policy_factory
from sepsis.replay.voi_fit import load_voi_policy_config
from sepsis.risk.gbm import LightGBMRegressor

DEMO_CONFIG = Path("configs/demo.yaml")
KEYS = ["patient_id", "hour"]
MODEL, DOCTORS = "MODEL", "DOCTORS"  # the app's toggle: VoI policy / AS_RECORDED
# Never in the demo's hours table: labels, the hospital and the patient table's columns.
FORBIDDEN = frozenset({*LABEL_COLUMNS, "SepsisLabel", "hospital", "septic", "t_sepsis"})
SCORE_ATOL = 1e-6  # contributions must add up to the recorded score


# --- Patient pick (reads the patient table only to choose, never as an input) ---------------------


def pick_patients(
    patients: pd.DataFrame,
    *,
    septic: int,
    non_septic: int,
    min_hours: int,
    min_onset_hour: int,
    seed: int,
) -> list[str]:
    """A seeded pick of `septic` septic and `non_septic` non-septic patients, in bed order.

    `patients`: `patient_id, n_hours, septic, t_sepsis` (the patient table). Every pick has at
    least `min_hours` rows; septic ones also t_sepsis >= `min_onset_hour`. Pure; independent of
    the table's row order."""
    table = patients.sort_values("patient_id", kind="stable")
    long = table["n_hours"] >= min_hours
    pools = {
        "septic": table.loc[long & (table["septic"] == 1) & (table["t_sepsis"] >= min_onset_hour)],
        "non-septic": table.loc[long & (table["septic"] == 0)],
    }
    rng = np.random.default_rng(seed)
    picked: list[str] = []
    for what, count in (("septic", septic), ("non-septic", non_septic)):
        ids = pools[what]["patient_id"].to_numpy()
        if len(ids) < count:
            raise ValueError(f"only {len(ids)} {what} patients qualify, {count} wanted")
        picked += [str(i) for i in rng.choice(ids, size=count, replace=False)]
    order = rng.permutation(len(picked))  # mix septic and non-septic over the beds
    return [picked[i] for i in order]


def bed_names(patient_ids: Sequence[str]) -> dict[str, str]:
    """Real id -> `Bed 01`, `Bed 02`, ... in the given order."""
    return {pid: f"Bed {i + 1:02d}" for i, pid in enumerate(patient_ids)}


def answers_table(patients: pd.DataFrame, beds: Mapping[str, str]) -> pd.DataFrame:
    """`bed, septic, onset_hour` of the picked patients (the answer key), sorted by bed."""
    table = patients[patients["patient_id"].isin(list(beds))]
    out = pd.DataFrame(
        {
            "bed": table["patient_id"].map(beds).to_numpy(),
            "septic": table["septic"].astype(int).to_numpy(),
            "onset_hour": table["t_sepsis"].astype(float).to_numpy(),
        }
    )
    return out.sort_values("bed", kind="stable").reset_index(drop=True)


# --- Why: LightGBM contributions ------------------------------------------------------------------


def contributions(booster: Booster, X: pd.DataFrame) -> pd.DataFrame:
    """Per row, each feature's contribution to the raw prediction, plus `bias` (they add up to
    the prediction). LightGBM's own TreeSHAP (`pred_contrib`), as `sepsis.eval.importance`."""
    values = booster.predict(X, pred_contrib=True)
    return pd.DataFrame(values, columns=[*X.columns, "bias"], index=X.index)


def top_contributions(contrib: pd.DataFrame, X: pd.DataFrame, *, k: int) -> pd.DataFrame:
    """The k largest positive contributions per row (what pushes the risk up), with the feature
    value: `reason_<i>`, `reason_<i>_contrib`, `reason_<i>_value`; None / NaN when fewer than k
    push up. Ties go to the column order. Pure."""
    features = [c for c in contrib.columns if c != "bias"]
    values = contrib[features].to_numpy(dtype=float)
    shown = X[features].to_numpy(dtype=float)
    order = np.argsort(-values, axis=1, kind="stable")
    rows = np.arange(len(values))
    names = np.array(features, dtype=object)
    out = {}
    for i in range(k):
        idx = order[:, i]
        pushed = values[rows, idx]
        up = pushed > 0
        out[f"reason_{i + 1}"] = pd.Series(np.where(up, names[idx], None), dtype=object)
        out[f"reason_{i + 1}_contrib"] = np.where(up, pushed, np.nan)
        out[f"reason_{i + 1}_value"] = np.where(up, shown[rows, idx], np.nan)
    return pd.DataFrame(out, index=range(len(values)))


# --- The hours table ------------------------------------------------------------------------------


def _status(requests: pd.DataFrame) -> pd.DataFrame:
    """`patient_id, hour, status_<panel>` (NaN: not requested)."""
    columns = [f"status_{p}" for p in PANEL_NAMES]
    if requests.empty:
        return pd.DataFrame(columns=[*KEYS, *columns])
    wide = requests.pivot(index=KEYS, columns="panel", values="status")
    wide = wide.reindex(columns=list(PANEL_NAMES)).add_prefix("status_")
    wide.columns.name = None
    return wide.reset_index()


def hours_table(
    recorded: pd.DataFrame,
    requests: pd.DataFrame,
    *,
    policy: str,
    beds: Mapping[str, str],
    threshold: float,
    medium_margin: float,
    half_range: float,
    reasons: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One policy's demo rows: the recording (`RecordingPolicy.table`), the request status per
    panel, the risk band and bar, and the reasons (aligned with `recorded` row by row), keyed by
    `policy, bed, hour`. Refuses label columns; the real ids are dropped."""
    out = recorded.reset_index(drop=True)
    leaked = sorted(FORBIDDEN & set(out.columns))
    if leaked:
        raise ValueError(f"label or hospital columns in the recording: {leaked}")
    if reasons is not None:
        if len(reasons) != len(out):
            raise ValueError("reasons need one row per recorded row")
        out = pd.concat([out, reasons.reset_index(drop=True)], axis=1)
    out = out.merge(_status(requests), on=KEYS, how="left", validate="1:1")
    scores = out["score"].to_numpy(dtype=float)
    bed = out["patient_id"].map(beds)
    if bed.isna().any():
        raise ValueError("a recorded patient has no bed")
    head = pd.DataFrame({"policy": policy, "bed": bed.to_numpy()}, index=out.index)
    tail = pd.DataFrame(
        {
            "band": pd.Series(
                [risk_band(s, threshold=threshold, medium_margin=medium_margin) for s in scores],
                dtype=object,
                index=out.index,
            ),
            "risk_index": [
                risk_index(s, threshold=threshold, half_range=half_range) for s in scores
            ],
        },
        index=out.index,
    )
    out = pd.concat([head, out.drop(columns=["patient_id"]), tail], axis=1)
    return out.sort_values(["bed", "hour"], kind="stable").reset_index(drop=True)


# --- The export (I/O) -----------------------------------------------------------------------------


def _policies(
    cfg: Mapping[str, Any], source_dir: Path, dev: run_experiment.DevData, item: Any
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    voi = cfg["voi"]
    inputs = load_voi_inputs(Path(voi["targets_config"]), source_dir, dev)
    checks: list[dict[str, Any]] = []
    build = voi_policy_factory(
        inputs,
        load_voi_policy_config(load_yaml(Path(voi["policy_config"]))),
        costs=load_voi_config(load_yaml(Path(voi["targets_config"]))).costs,
        lam=float(voi["lambda"]),
        panels=dev.settings.panels,
        folds=dev.split.set_index("patient_id")["fold"],
        checks=checks,
    )
    return {MODEL: build(item), DOCTORS: POLICIES["AS_RECORDED"](dev.settings.panels)}, checks


def export(cfg: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    """Build and write the demo folder; returns its `meta.json` content."""
    started = time.perf_counter()
    source_dir = RUNS_DIR / str(cfg["source_run"])
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source run {source_dir} not found")
    source_cfg, _ = load_run(source_dir)
    dev = run_experiment.load_dev_tables(source_cfg)
    models = replay_models(source_dir, str(cfg["setup"]), dev=dev)
    if len(models) != 1:
        raise ValueError("the demo needs a setup with one model (A_to_B or B_to_A)")
    item = models[0]
    scored = dev.hours[dev.hours["patient_id"].isin(item.scored_ids)]
    patients = patient_table(scored)
    picked = pick_patients(patients, **cfg["patients"], seed=int(cfg["seed"]))
    beds = bed_names(picked)
    hours = dev.hours[dev.hours["patient_id"].isin(picked)].reset_index(drop=True)
    print(f"[demo] {cfg['setup']}: threshold {item.threshold:.6g}, {len(picked)} patients")

    policies, checks = _policies(cfg, source_dir, dev, item)
    settings = dev.settings
    columns = list(dev.tables.feature_columns)
    bands = cfg["risk_bands"]
    tables, seconds = [], {}
    for label, policy in policies.items():
        t0 = time.perf_counter()
        recorder = RecordingPolicy(policy)
        result = replay(
            hours,
            model=item.model,
            threshold=item.threshold,
            policy=recorder,
            features_config=with_blocks(settings.features, list(settings.blocks)),
            feature_columns=columns,
            panels_config=settings.panels,
            cleaning_config=settings.cleaning,
        )
        recorded = recorder.table(replay_codes(hours["patient_id"]))
        mine = recorded[[*KEYS, "score"]].sort_values(KEYS).reset_index(drop=True)
        if not np.allclose(mine["score"], result.predictions["score"], rtol=0, atol=0):
            raise RuntimeError(f"{label}: the recording differs from the replay's predictions")
        reasons = None
        if isinstance(item.model, LightGBMRegressor):
            X = recorded[columns]
            contrib = contributions(item.model.booster, X)
            if not np.allclose(contrib.sum(axis=1), recorded["score"], rtol=0, atol=SCORE_ATOL):
                raise RuntimeError(f"{label}: contributions do not add up to the scores")
            reasons = top_contributions(contrib, X, k=int(cfg["reasons"]["top_k"]))
        tables.append(
            hours_table(
                recorded,
                result.requests,
                policy=label,
                beds=beds,
                threshold=item.threshold,
                medium_margin=float(bands["medium_margin"]),
                half_range=float(bands["bar_half_range"]),
                reasons=reasons,
            )
        )
        seconds[label] = round(time.perf_counter() - t0, 1)
        print(f"[demo] {label}: {len(result.requests)} requests, {seconds[label]} s")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_parquet(out_dir / "hours.parquet", index=False)
    answers_table(patients, beds).to_parquet(out_dir / "answers.parquet", index=False)
    sha, dirty = git_state()
    utility = settings.labels
    meta = {
        "source_run": str(cfg["source_run"]),
        "setup": str(cfg["setup"]),
        "threshold": item.threshold,
        "lambda": float(cfg["voi"]["lambda"]),
        "policies": {label: policy.name for label, policy in policies.items()},
        "patients": len(picked),
        "beds": sorted(beds.values()),
        "risk_bands": dict(bands),
        "trend": dict(cfg["trend"]),
        "app": dict(cfg.get("app", {})),
        "panels": {p: list(settings.panels["panels"][p]["labs"]) for p in PANEL_NAMES},
        "costs": dict(load_voi_config(load_yaml(Path(cfg["voi"]["targets_config"]))).costs),
        "early_warning": {"dt_early": utility.dt_early, "dt_late": utility.dt_late},
        "voi_learnability": checks,
        "config": dict(cfg),
        "sha": f"{sha}-dirty" if dirty else sha,
        "seconds": {**seconds, "total": round(time.perf_counter() - started, 1)},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, nargs="?", default=DEMO_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    out_dir = Path(cfg["output_dir"]) / str(cfg["name"])
    meta = export(cfg, out_dir)
    print(
        f"[demo] wrote {out_dir}: threshold {meta['threshold']:.6g}, lambda {meta['lambda']}, "
        f"{meta['patients']} patients ({', '.join(meta['beds'])}), seconds {meta['seconds']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
