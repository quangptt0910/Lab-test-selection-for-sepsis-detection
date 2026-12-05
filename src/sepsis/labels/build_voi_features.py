"""Build the VoI model inputs of finished VoI targets (M6-2, ADR-0011).

    uv run python -m sepsis.labels.build_voi_features configs/voi.yaml [--allow-dirty]

For every decision row of the targets built by `sepsis.labels.build_voi` (same config), and every
panel, the feature row at t of that panel's without view (`sepsis.labels.voi_features`), under the
targets' base mask. Draw targets (`decisions: draws`, ADR-0012) get a row per (patient, t, panel)
of the targets only, in the draw scope (the as-recorded row at t). The rows do not depend on the
setup or outer fold (one record, one mask per patient), so each (patient, t, panel) is built once
and every setup joins on it.

Writes `<cache_dir>/voi/<voi key>/features/<feature key>/rows.parquet` and `meta.json` (via
`.partial`). The feature key hashes the target key and this code. An existing key is reused.
A dataset, not a scored experiment: no LOG row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

import sepsis
from sepsis.config import load_yaml
from sepsis.data.clean import clean
from sepsis.eval import run_experiment
from sepsis.eval.refit import load_run
from sepsis.eval.run_experiment import (
    LOG_PATH,
    RUNS_DIR,
    GitCheck,
    RunRefusedError,
    git_state,
    logged_ids,
)
from sepsis.features.builder import with_blocks
from sepsis.labels.build_voi import voi_key
from sepsis.labels.voi import DECISION_KEYS, load_voi_config
from sepsis.labels.voi_features import ROW_KEYS, decision_feature_rows

# The code that shapes these rows beyond the target key (which covers the feature tables' key).
KEY_SOURCES = (
    "labels/voi.py",
    "labels/voi_features.py",
    "labels/build_voi_features.py",
    "data/view.py",  # the base mask (mask_panel_draws, panel_draws)
)
PACKAGE = Path(sepsis.__file__).resolve().parent


@dataclass(frozen=True)
class VoiInputs:
    """The VoI targets of every setup and their feature rows, from the caches."""

    targets: dict[str, pd.DataFrame]
    features: pd.DataFrame
    feature_columns: list[str]
    target_dir: Path
    feature_dir: Path


def feature_key(target_key: str) -> str:
    code = hashlib.sha256(target_key.encode())
    for entry in KEY_SOURCES:
        code.update(entry.encode())
        code.update((PACKAGE / entry).read_bytes().replace(b"\r\n", b"\n"))
    return "feat-" + code.hexdigest()[:24]


def _dirs(raw: dict, source_dir: Path, dev: run_experiment.DevData) -> tuple[Path, Path]:
    source_cfg, _ = load_run(source_dir)
    if dev.cache_dir is None:
        raise RunRefusedError("the VoI caches are written next to the feature cache")
    key = voi_key(raw, source_cfg, dev.cache["eval_key"], source_dir)
    target_dir = Path(dev.cache_dir).parent / "voi" / key
    return target_dir, target_dir / "features" / feature_key(key)


def _targets(target_dir: Path, setups: list[str]) -> dict[str, pd.DataFrame]:
    if not (target_dir / "meta.json").exists():
        raise RunRefusedError(
            f"no VoI targets at {target_dir}; run `python -m sepsis.labels.build_voi` first"
        )
    return {s: pd.read_parquet(target_dir / f"{s}.parquet") for s in setups}


def load_voi_inputs(voi_config: Path, source_dir: Path, dev: run_experiment.DevData) -> VoiInputs:
    """The cached targets and feature rows for `source_dir`'s run; refuses missing or stale ones
    (a changed config, source run, feature tables or code gives another key)."""
    raw = load_yaml(voi_config)
    load_voi_config(raw)
    source_cfg, _ = load_run(source_dir)
    target_dir, feature_dir = _dirs(raw, source_dir, dev)
    targets = _targets(target_dir, list(source_cfg["split"]["setups"]))
    if not (feature_dir / "meta.json").exists():
        raise RunRefusedError(
            f"no VoI feature rows at {feature_dir}; run "
            "`python -m sepsis.labels.build_voi_features` first"
        )
    features = pd.read_parquet(feature_dir / "rows.parquet")
    columns = [c for c in features.columns if c not in ROW_KEYS]
    if columns != list(dev.tables.feature_columns):
        raise RunRefusedError("the cached VoI feature rows have other columns than the run's")
    return VoiInputs(targets, features, columns, target_dir, feature_dir)


def main(
    argv: list[str] | None = None, *, root: Path = Path("."), git_check: GitCheck = git_state
) -> int:
    """Build, write and report. The keyword arguments exist for tests only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (-dirty)")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    root = Path(root)

    # 1. Refuse before any computation.
    raw = load_yaml(args.config)
    cfg = load_voi_config(raw)
    log_path = root / LOG_PATH
    source_dir = root / RUNS_DIR / cfg.source_run
    if not source_dir.is_dir():
        raise RunRefusedError(f"source run {source_dir} not found")
    if cfg.source_run not in logged_ids(log_path):
        raise RunRefusedError(f"source run {cfg.source_run!r} is not in {log_path}")
    sha, dirty = git_check()
    if dirty and not args.allow_dirty:
        raise RunRefusedError("the git tree is dirty; commit first or pass --allow-dirty")

    # 2. The targets' decision rows; reuse finished feature rows.
    source_cfg, _ = load_run(source_dir)
    dev = run_experiment.load_dev_tables(source_cfg)
    target_dir, out_dir = _dirs(raw, source_dir, dev)
    targets = _targets(target_dir, list(source_cfg["split"]["setups"]))
    if (out_dir / "meta.json").exists():
        print(f"[voi-features] cached: {out_dir}", flush=True)
        return 0
    # every_rows: every panel at every decision row; draws: each panel at its own draws only.
    keys = ROW_KEYS if cfg.decisions == "draws" else DECISION_KEYS
    decisions = (
        pd.concat([t[keys] for t in targets.values()], ignore_index=True)
        .drop_duplicates()
        .sort_values(keys, kind="stable")
        .reset_index(drop=True)
    )

    # 3. Feature rows, chunk by chunk of patients.
    settings = dev.settings
    record = clean(dev.hours, settings.cleaning)
    features_config = with_blocks(settings.features, list(settings.blocks))
    columns = list(dev.tables.feature_columns)
    ids = sorted(decisions["patient_id"].unique())
    chunks = [ids[i : i + cfg.chunk_patients] for i in range(0, len(ids), cfg.chunk_patients)]
    parts = []
    for n, chunk in enumerate(chunks, start=1):
        t0 = time.perf_counter()
        keep = set(chunk)
        rows = decision_feature_rows(
            record[record["patient_id"].isin(keep)],
            decisions[decisions["patient_id"].isin(keep)],
            panels_config=settings.panels,
            features_config=features_config,
            base_masking_p=cfg.base_masking_p,  # the targets' mask (same config)
            masking_seed=cfg.masking_seed,
            scope=cfg.scope,
        )
        parts.append(rows[[*ROW_KEYS, *columns]])
        print(
            f"[voi-features] chunk {n}/{len(chunks)}: {len(chunk)} patients, "
            f"{time.perf_counter() - t0:.0f} s",
            flush=True,
        )
    table = pd.concat(parts, ignore_index=True).sort_values(ROW_KEYS, kind="stable")
    table = table.reset_index(drop=True)

    # 4. Write via .partial, then rename.
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    table.to_parquet(partial / "rows.parquet", index=False)
    meta = {
        "key": out_dir.name,
        "target_key": target_dir.name,
        "source_run": cfg.source_run,
        "sha": f"{sha}-dirty" if dirty else sha,
        "dirty": dirty,
        "date": date.today().isoformat(),
        "command": " ".join([Path(sys.argv[0]).name, *(argv or sys.argv[1:])]),
        "versions": run_experiment._versions(),
        "rows": len(table),
        "decision_rows": len(decisions),
        "wall_seconds": round(time.perf_counter() - started, 1),
    }
    (partial / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    partial.rename(out_dir)
    print(f"[voi-features] wrote {out_dir}: {len(table)} rows", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
