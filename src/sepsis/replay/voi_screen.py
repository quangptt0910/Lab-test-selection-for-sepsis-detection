"""Screen the VoI models out of fold, without replay (ADR-0011 §5 amendment).

    uv run python -m sepsis.replay.voi_screen configs/voi_screen.yaml [--allow-dirty]

One screen is one arm: the VoI models of `policy_config`, with `policy_override` (e.g. another
`model` or `target`) merged on top. For every fit a VoI replay makes (A_to_B, B_to_A, mix outer
fold k), the same training rows (`training_rows`) and the same out-of-fold VoI as the
learnability check (`oof_voi`), judged on a fixed true value (`true_value`, the hard gain where
available and 0 where not), whatever target the models were trained on:
- per panel: the TOC curve at `toc_q` and the AUTOC (`sepsis.eval.rate`), with CIs from
  resampling patients; verdict `learnable` (AUTOC CI above 0), `harmful` (below 0),
  `underpowered` (covers 0) or `no_value` (the true value is the same on every row, so no
  ranking can matter). Tied predictions share their mean true value. The CIs are per fit and
  uncorrected: the summary states how many verdicts chance alone would put outside 0;
- per fit, across panels: the true value of the panel with the largest VoI (the policy's argmax)
  against a random panel and the best one. Skipped for draw targets (`decisions: draws` in the
  targets config, ADR-0012): there each draw is a decision of its own panel, with no choice
  between panels.

The summary counts the learnable panels per setup (a `learnable` verdict; mix: in a majority of
its folds) and the mean AUTOC over every fit and panel: the inputs of the reduction screen's
pre-registered pick (ADR-0012).

Training side only (the stored folds of each fit's own rows); no eval side, no test part. Writes
`experiments/runs/<id>/` (`toc.parquet`, `summary.json`, `config.yaml`, `meta.json`; via
`.partial`). Analysis, not a scored experiment: no LOG row.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis.config import load_yaml
from sepsis.data.panels import PANEL_NAMES
from sepsis.eval import run_experiment
from sepsis.eval.rate import autoc, normal_ci, patient_bootstrap, tied_share, toc
from sepsis.eval.refit import load_run
from sepsis.eval.run_experiment import (
    LOG_PATH,
    RUNS_DIR,
    GitCheck,
    RunRefusedError,
    git_state,
    logged_ids,
)
from sepsis.labels.build_voi_features import load_voi_inputs
from sepsis.labels.voi import load_voi_config
from sepsis.replay.voi_fit import (
    check_target,
    load_voi_policy_config,
    oof_voi,
    training_rows,
)

CONFIG_KEYS = {
    "id",
    "source_run",
    "targets_config",
    "policy_config",
    "true_value",
    "toc_q",
    "bootstrap",
    "note",
    "provenance",
    "policy_override",
}
OPTIONAL_KEYS = {"policy_override"}
# An arm differs from its policy config in model or target only, so arms stay like for like.
OVERRIDE_KEYS = {"model", "target"}
# Arms are judged on what the scorer pays: a hard gain (or dscore_t1), never a soft target.
HARD_TRUE_VALUE = re.compile(r"^gain_h[0-9]+$|^dscore_t1$")


@dataclass(frozen=True)
class ScreenConfig:
    """`configs/voi_screen.yaml`, checked."""

    id: str
    source_run: str
    targets_config: Path
    policy_config: Path
    true_value: str
    toc_q: tuple[float, ...]
    reps: int
    seed: int
    ci: float
    policy_override: dict[str, Any]


def load_screen_config(raw: Mapping[str, Any]) -> ScreenConfig:
    if not isinstance(raw, Mapping) or not CONFIG_KEYS - OPTIONAL_KEYS <= set(raw) <= CONFIG_KEYS:
        raise ValueError(f"the VoI screen config needs the keys {sorted(CONFIG_KEYS)}")
    if not HARD_TRUE_VALUE.match(str(check_target(raw["true_value"]))):
        raise ValueError(f"true_value must be a hard gain_h<h> or dscore_t1: {raw['true_value']!r}")
    override = raw.get("policy_override", {})
    if not isinstance(override, Mapping) or not set(override) <= OVERRIDE_KEYS:
        raise ValueError(f"policy_override may set only {sorted(OVERRIDE_KEYS)}")
    qs = raw["toc_q"]
    if (
        not isinstance(qs, list)
        or not qs
        or not all(
            isinstance(q, int | float) and not isinstance(q, bool) and 0 < q <= 1 for q in qs
        )
    ):
        raise ValueError("toc_q must be a non-empty list of shares in (0, 1]")
    boot = raw["bootstrap"]
    if not isinstance(boot, Mapping) or set(boot) != {"reps", "seed", "ci"}:
        raise ValueError("bootstrap needs exactly the keys reps, seed, ci")
    for name in ("reps", "seed"):
        value = boot[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"bootstrap.{name} must be a non-negative integer, got {value!r}")
    if boot["reps"] < 2:
        raise ValueError("bootstrap.reps must be at least 2")
    if not 0 < boot["ci"] < 1:
        raise ValueError(f"bootstrap.ci must be in (0, 1), got {boot['ci']!r}")
    return ScreenConfig(
        id=str(raw["id"]),
        source_run=str(raw["source_run"]),
        targets_config=Path(raw["targets_config"]),
        policy_config=Path(raw["policy_config"]),
        true_value=str(raw["true_value"]),
        toc_q=tuple(float(q) for q in qs),
        reps=int(boot["reps"]),
        seed=int(boot["seed"]),
        ci=float(boot["ci"]),
        policy_override=dict(override),
    )


def _interval(estimate: float, draws: np.ndarray, level: float) -> dict[str, float]:
    se = float(np.std(draws, ddof=1))
    lo, hi = normal_ci(estimate, se, level)
    return {"est": float(estimate), "se": se, "lo": lo, "hi": hi}


def _verdict(lo: float, hi: float) -> str:
    return "learnable" if lo > 0 else "harmful" if hi < 0 else "underpowered"


def panel_screen(
    true: np.ndarray,
    pred: np.ndarray,
    groups: np.ndarray,
    *,
    qs: Sequence[float],
    reps: int,
    rng: int | np.random.Generator,
    level: float,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """One panel of one fit: the TOC curve at `qs` and the AUTOC, each with a patient-bootstrap
    CI (predictions held fixed). Returns the curve rows and the AUTOC summary with its verdict
    (`no_value` when the true value never varies)."""

    def stat(index: np.ndarray) -> np.ndarray:
        return np.append(toc(true[index], pred[index], qs), autoc(true[index], pred[index]))

    draws = patient_bootstrap(groups, stat, reps=reps, rng=rng)
    estimate = stat(np.arange(len(true)))
    curve = [{"q": q, **_interval(estimate[i], draws[:, i], level)} for i, q in enumerate(qs)]
    area = _interval(estimate[-1], draws[:, -1], level)
    summary = {
        "rows": len(true),
        "patients": int(pd.Series(groups).nunique()),
        "mean": float(np.mean(true)),
        "tied_share": tied_share(pred),
        **{f"autoc_{k}": v for k, v in area.items()},
        "verdict": "no_value" if np.ptp(true) == 0 else _verdict(area["lo"], area["hi"]),
    }
    return curve, summary


def cross_panel(
    rows: pd.DataFrame,
    predicted: np.ndarray,
    true: np.ndarray,
    *,
    reps: int,
    rng: int | np.random.Generator,
    level: float,
) -> dict[str, Any]:
    """Per decision row (patient_id, t): the true value of the panel with the largest predicted
    VoI (ties in panel order, as `select_actions`), of a random panel (the mean over panels) and
    of the best panel; the lift picked - random with a patient-bootstrap CI; and the share of rows
    where the largest VoI is above 0 (where the lambda = 0 policy orders), with their mean.

    The argmax is over all panels; the policy picks only among eligible ones (look-back window,
    cooldown), so `picked_mean` is a proxy for its choice, not its exact behaviour."""
    frame = rows[["patient_id", "t", "panel"]].assign(pred=predicted, true=true)
    wide = frame.pivot(index=["patient_id", "t"], columns="panel", values=["pred", "true"])
    if set(frame["panel"]) != set(PANEL_NAMES) or wide.isna().any().any():
        raise ValueError("every decision row needs a VoI and a true value for every panel")
    p = wide["pred"][list(PANEL_NAMES)].to_numpy()
    v = wide["true"][list(PANEL_NAMES)].to_numpy()
    picked = v[np.arange(len(v)), p.argmax(axis=1)]
    random = v.mean(axis=1)
    positive = p.max(axis=1) > 0
    groups = wide.index.get_level_values("patient_id").to_numpy()
    draws = patient_bootstrap(
        groups, lambda i: float((picked[i] - random[i]).mean()), reps=reps, rng=rng
    )
    lift = _interval(float((picked - random).mean()), draws, level)
    return {
        "decision_rows": len(v),
        "picked_mean": float(picked.mean()),
        "random_mean": float(random.mean()),
        "oracle_mean": float(v.max(axis=1).mean()),
        "lift": lift["est"],
        "lift_se": lift["se"],
        "lift_lo": lift["lo"],
        "lift_hi": lift["hi"],
        "share_positive": float(positive.mean()),
        "positive_mean": float(picked[positive].mean()) if positive.any() else None,
    }


DRAWS_SKIP = "draw targets: each draw is a decision of its own panel, no cross-panel choice"


def _learnable_panels(fits: Sequence[Mapping[str, Any]], setup: str) -> int:
    """Panels of `setup` with a `learnable` verdict. With outer folds (mix) a panel counts only if
    it is learnable in a majority of the folds, so one fold's chance CI cannot count alone."""
    mine = [f for f in fits if f["setup"] == setup]
    folds = {f["outer_fold"] for f in mine}
    wins: dict[str, int] = {}
    for f in mine:
        wins[f["panel"]] = wins.get(f["panel"], 0) + (f["verdict"] == "learnable")
    return sum(2 * n > len(folds) for n in wins.values())


def screen_summary(
    fits: Sequence[Mapping[str, Any]],
    crosses: Sequence[Mapping[str, Any]],
    *,
    ci: float,
    draws: bool,
) -> dict[str, Any]:
    """`summary.json`: verdict counts, the chance count outside 0, the learnable panels per setup
    (mix: learnable in a majority of its folds), the mean AUTOC, the fits and the cross-panel
    check (None with `draws`, and why)."""
    counts = pd.Series([f["verdict"] for f in fits]).value_counts().to_dict()
    # One CI per fit and panel, uncorrected: about (1 - ci) of the tested fits fall outside 0 by
    # chance alone, so a target switch rests on agreement across fits, not on single panels.
    tested = sum(f["verdict"] != "no_value" for f in fits)
    setups = sorted({f["setup"] for f in fits})
    summary: dict[str, Any] = {
        "verdicts": counts,
        "ci": ci,
        "expected_outside_zero_by_chance": round(tested * (1 - ci), 1),
        "learnable_by_setup": {s: _learnable_panels(fits, s) for s in setups},
        "mean_autoc": float(np.mean([f["autoc_est"] for f in fits])) if fits else None,
        "fits": list(fits),
        "cross_panel": None if draws else list(crosses),
    }
    if draws:
        summary["cross_panel_skipped"] = DRAWS_SKIP
    return summary


def _units(targets: Mapping[str, pd.DataFrame], setups: Sequence[str]) -> list[tuple[str, Any]]:
    units: list[tuple[str, Any]] = []
    for setup in setups:
        if setup == "mix":
            folds = sorted(int(k) for k in targets[setup]["outer_fold"].dropna().unique())
            units += [(setup, k) for k in folds]
        else:
            units.append((setup, None))
    return units


def main(
    argv: list[str] | None = None, *, root: Path = Path("."), git_check: GitCheck = git_state
) -> int:
    """Screen, write and report. The keyword arguments exist for tests only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (-dirty)")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    root = Path(root)

    # 1. Refuse before any computation.
    cfg = load_screen_config(load_yaml(args.config))
    policy = load_voi_policy_config({**load_yaml(cfg.policy_config), **cfg.policy_override})
    targets_cfg = load_voi_config(load_yaml(cfg.targets_config))
    if targets_cfg.source_run != cfg.source_run:
        raise RunRefusedError(
            f"{cfg.targets_config} is built on {targets_cfg.source_run!r}, not {cfg.source_run!r}"
        )
    out_dir = root / RUNS_DIR / cfg.id
    if out_dir.exists():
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

    # 2. The cached targets and feature rows (refused if missing or stale).
    source_cfg, _ = load_run(source_dir)
    dev = run_experiment.load_dev_tables(source_cfg)
    inputs = load_voi_inputs(cfg.targets_config, source_dir, dev)
    folds = dev.split.set_index("patient_id")["fold"]
    draws = targets_cfg.decisions == "draws"  # per-panel decisions: no cross-panel check

    # 3. Every fit: out-of-fold VoI, per-panel TOC/AUTOC, the cross-panel check.
    curves, fits, crosses = [], [], []
    units = _units(inputs.targets, list(source_cfg["split"]["setups"]))
    for u, (setup, outer) in enumerate(units):
        t0 = time.perf_counter()
        rows = training_rows(inputs.targets[setup], inputs.features, outer_fold=outer)
        predicted = oof_voi(rows, folds, inputs.feature_columns, policy)
        true = rows[cfg.true_value].fillna(0.0).to_numpy(dtype=float)
        unit = {"setup": setup, "outer_fold": outer}
        for p, panel in enumerate(PANEL_NAMES):
            mask = (rows["panel"] == panel).to_numpy()
            curve, summary = panel_screen(
                true[mask],
                predicted[mask],
                rows.loc[mask, "patient_id"].to_numpy(),
                qs=cfg.toc_q,
                reps=cfg.reps,
                rng=np.random.default_rng([cfg.seed, u, p]),
                level=cfg.ci,
            )
            curves += [{**unit, "panel": panel, **row} for row in curve]
            fits.append({**unit, "panel": panel, **summary})
        if draws:
            print(f"[voi-screen] {setup} outer {outer}: cross-panel check skipped", flush=True)
        else:
            crosses.append(
                {
                    **unit,
                    **cross_panel(
                        rows,
                        predicted,
                        true,
                        reps=cfg.reps,
                        rng=np.random.default_rng([cfg.seed, u, len(PANEL_NAMES)]),
                        level=cfg.ci,
                    ),
                }
            )
        print(
            f"[voi-screen] {setup} outer {outer}: {rows['patient_id'].nunique()} patients, "
            f"{time.perf_counter() - t0:.0f} s",
            flush=True,
        )

    # 4. Write via .partial, then rename.
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    (partial / "config.yaml").write_text(args.config.read_text(encoding="utf-8"), encoding="utf-8")
    curve_table = pd.DataFrame(curves)
    curve_table["outer_fold"] = curve_table["outer_fold"].astype("Int64")
    curve_table.to_parquet(partial / "toc.parquet", index=False)
    summary = screen_summary(fits, crosses, ci=cfg.ci, draws=draws)
    counts, by_chance = summary["verdicts"], summary["expected_outside_zero_by_chance"]
    tested = sum(f["verdict"] != "no_value" for f in fits)
    (partial / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    meta = {
        "id": cfg.id,
        "source_run": cfg.source_run,
        "target_key": inputs.target_dir.name,
        "feature_key": inputs.feature_dir.name,
        "policy": {"model": policy.model, "target": policy.target},
        "true_value": cfg.true_value,
        "sha": f"{sha}-dirty" if dirty else sha,
        "dirty": dirty,
        "date": date.today().isoformat(),
        "command": " ".join([Path(sys.argv[0]).name, *(argv or sys.argv[1:])]),
        "versions": run_experiment._versions(),
        "wall_seconds": round(time.perf_counter() - started, 1),
    }
    (partial / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    partial.rename(out_dir)

    # 5. Report.
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        table = pd.DataFrame(fits)[
            ["setup", "outer_fold", "panel", "mean", "autoc_est", "autoc_lo", "autoc_hi", "verdict"]
        ]
        print(table.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        if draws:
            print(f"[voi-screen] cross-panel check skipped ({DRAWS_SKIP})")
        else:
            print(pd.DataFrame(crosses).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(
        f"[voi-screen] learnable panels per setup (mix: majority of folds): "
        f"{summary['learnable_by_setup']}; "
        f"mean AUTOC {summary['mean_autoc']}"
    )
    print(
        f"[voi-screen] verdicts over {len(fits)} fits: {counts}; about {by_chance} of the "
        f"{tested} tested would fall outside 0 by chance at ci {cfg.ci} (uncorrected)"
    )
    print(f"[voi-screen] wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
