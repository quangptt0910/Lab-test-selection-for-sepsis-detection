"""The equal-labs comparison: does a skip arm beat RANDOM_DROP at the same labs per patient-day?

    uv run python -m sepsis.eval.equal_labs configs/equal_labs_m91.yaml   # dev (M9-1)
    uv run python -m sepsis.eval.equal_labs configs/equal_labs_m92.yaml   # test (M9-2 addendum)

The success rule of `docs/plans/m9-1-lab-skip.md`, reused unchanged by
`docs/plans/m9-2-band-test-addendum.md` and computed as in `docs/experiments/m9-1-lab-skip.md` §3:

- RANDOM's curve per setup, linear in labs per patient-day and clamped outside its range: one point
  per drop share (the seed mean of labs and of the measure where a share has several seeds), plus
  KEEP_ALL for utility only. The safety measures (detected share, critical results missed,
  guideline-protected skips) use the RANDOM points only ("For the two safety measures, KEEP_ALL
  is left out of the curve", §3).
- Margins: RANDOM's seed spread (max - min) of each measure at `margin_drop_share`.
- The arm passes a setup iff its utility beats the curve at its labs by more than the utility
  margin, and its detected share and critical results missed are no worse than the curve's, where
  "no worse means not worse by more than RANDOM's seed spread of that measure" (§3). These two
  comparisons allow a float tolerance `TIE_ATOL`, so an exact tie on an interpolated value is not
  failed by rounding; the utility gate is strict ("more than") and has none. Guideline-protected
  skip share is reported, never gated. The arm is confirmed iff it passes at least `min_setups`
  setups.

Inputs: each run's `scores.json`; with `backfill: true` also `sepsis.replay.clinical`'s backfill
(lead time and skip safety, rebuilt from the run folder on the part it scored), which fills values
`scores.json` lacks and must agree with it where both have one. Prints; writes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sepsis.config import load_yaml
from sepsis.replay.clinical import backfill_runs

RUNS_DIR = Path("experiments/runs")
SCORE_SETUPS = ("A_to_B", "B_to_A", "mix_A", "mix_B")
CONFIG_KEYS = {"arm", "keep_all", "random", "margin_drop_share", "setups", "min_setups", "backfill"}
LABS = "labs_per_patient_day"
UTILITY = "utility"
# measure -> scores.json key, whether higher is better, gated, and on the KEEP_ALL end of the curve
MEASURES = {
    "utility": (UTILITY, True, True, True),
    "detected": ("lead_detected_share", True, True, False),
    "critical": ("critical_missed_share", False, True, False),
    "protected": ("guideline_protected_skip_share", False, False, False),
}
AGREE_ATOL = 1e-9  # scores.json and the backfill compute the same numbers from the same files
TIE_ATOL = 1e-12  # float rounding of interpolated values only; never a margin

Metrics = dict[str, dict[str, dict[str, Any]]]  # run id -> setup -> scores.json key -> value


def check_config(cfg: Any, path: Path) -> dict[str, Any]:
    """The comparison config, checked; raise `ValueError` otherwise."""
    if not isinstance(cfg, dict) or set(cfg) != CONFIG_KEYS:
        raise ValueError(f"{path}: the config needs exactly the keys {sorted(CONFIG_KEYS)}")
    groups = cfg["random"]
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{path}: random is a non-empty list of {{drop_share, runs}}")
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"drop_share", "runs"}:
            raise ValueError(f"{path}: every random group has exactly drop_share and runs")
        if not isinstance(group["runs"], list) or not group["runs"]:
            raise ValueError(f"{path}: every random group names at least one run")
    shares = [g["drop_share"] for g in groups]
    if len(set(shares)) != len(shares):
        raise ValueError(f"{path}: random drop shares must be distinct")
    margin = [g for g in groups if g["drop_share"] == cfg["margin_drop_share"]]
    if not margin or len(margin[0]["runs"]) < 2:
        raise ValueError(f"{path}: margin_drop_share needs a random group of at least 2 seeds")
    runs = [cfg["arm"], cfg["keep_all"], *(r for g in groups for r in g["runs"])]
    if len(set(runs)) != len(runs):
        raise ValueError(f"{path}: the arm, KEEP_ALL and the random runs must be distinct")
    setups = cfg["setups"]
    if not isinstance(setups, list) or not setups or not set(setups) <= set(SCORE_SETUPS):
        raise ValueError(f"{path}: setups must be a non-empty list from {list(SCORE_SETUPS)}")
    k = cfg["min_setups"]
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(setups):
        raise ValueError(f"{path}: min_setups must be an integer in [1, {len(setups)}]")
    if not isinstance(cfg["backfill"], bool):
        raise ValueError(f"{path}: backfill must be true or false")
    return cfg


def load_config(path: Path) -> dict[str, Any]:
    return check_config(load_yaml(path), path)


def run_ids(cfg: Mapping[str, Any]) -> list[str]:
    """Every run the comparison reads: the arm, KEEP_ALL, then the random runs."""
    return [cfg["arm"], cfg["keep_all"], *(r for g in cfg["random"] for r in g["runs"])]


def interpolate(points: Sequence[tuple[float, float]], labs: float) -> float:
    """The value at `labs` on the piecewise-linear curve through `(labs, value)` points, clamped
    to the end values outside the curve's labs range."""
    ordered = sorted(points)
    xs = np.array([p[0] for p in ordered], dtype=float)
    ys = np.array([p[1] for p in ordered], dtype=float)
    return float(np.interp(labs, xs, ys))


def _value(metrics: Metrics, run: str, setup: str, key: str) -> float:
    value = metrics.get(run, {}).get(setup, {}).get(key)
    if value is None or not np.isfinite(value):
        raise ValueError(f"{run}: no {key} for {setup}")
    return float(value)


def compare_setup(metrics: Metrics, cfg: Mapping[str, Any], setup: str) -> dict[str, Any]:
    """The arm against RANDOM's curve in one setup: per measure the curve value at the arm's labs,
    the difference (arm - curve) and the margin, and whether the arm passes."""
    labs = _value(metrics, cfg["arm"], setup, LABS)
    row: dict[str, Any] = {"setup": setup, "labs": labs}
    passes = True
    for name, (key, higher_better, gated, with_keep) in MEASURES.items():
        points = []
        for group in cfg["random"]:
            runs = group["runs"]
            points.append(
                (
                    float(np.mean([_value(metrics, r, setup, LABS) for r in runs])),
                    float(np.mean([_value(metrics, r, setup, key) for r in runs])),
                )
            )
        if with_keep:
            keep = cfg["keep_all"]
            points.append((_value(metrics, keep, setup, LABS), _value(metrics, keep, setup, key)))
        (margin_runs,) = [
            g["runs"] for g in cfg["random"] if g["drop_share"] == cfg["margin_drop_share"]
        ]
        seeds = [_value(metrics, r, setup, key) for r in margin_runs]
        curve = interpolate(points, labs)
        diff = _value(metrics, cfg["arm"], setup, key) - curve
        margin = max(seeds) - min(seeds)
        row.update({f"random_{name}": curve, f"d_{name}": diff, f"margin_{name}": margin})
        if not gated:
            continue
        if name == "utility":
            passes &= diff > margin  # strictly more than the spread: no tolerance for a tie
        elif higher_better:
            passes &= diff >= -margin - TIE_ATOL  # not worse by more than the seed spread
        else:
            passes &= diff <= margin + TIE_ATOL
    row["passes"] = bool(passes)
    return row


def evaluate(metrics: Metrics, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Every setup's comparison, the setups the arm passes and the verdict."""
    rows = [compare_setup(metrics, cfg, setup) for setup in cfg["setups"]]
    passed = [r["setup"] for r in rows if r["passes"]]
    return {
        "arm": cfg["arm"],
        "rows": rows,
        "passed": passed,
        "confirmed": len(passed) >= cfg["min_setups"],
    }


def merge_metrics(scores: Metrics, filled: Metrics, *, atol: float) -> Metrics:
    """`scores` with every value it lacks (missing or None) taken from `filled`; a value both have
    must agree within `atol`, else `ValueError`."""
    out: Metrics = {
        run: {s: dict(v) for s, v in by_setup.items()} for run, by_setup in scores.items()
    }
    for run, by_setup in filled.items():
        for setup, values in by_setup.items():
            mine = out.setdefault(run, {}).setdefault(setup, {})
            for key, value in values.items():
                old = mine.get(key)
                if old is None:
                    mine[key] = value
                elif value is not None and not abs(float(old) - float(value)) <= atol:
                    raise ValueError(
                        f"{run} {setup}: {key} is {old!r} in scores.json but {value!r} backfilled"
                    )
    return out


def load_scores(ids: Sequence[str], root: Path) -> Metrics:
    out = {}
    for run in ids:
        path = Path(root) / RUNS_DIR / run / "scores.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found ({run})")
        out[run] = json.loads(path.read_text(encoding="utf-8"))
    return out


def format_result(result: Mapping[str, Any], parts: Mapping[str, str]) -> str:
    lines = [f"arm {result['arm']}" + (f" (records: {dict(parts)})" if parts else "")]
    header = f"{'setup':7} {'labs':>5} " + " ".join(
        f"{'d_' + m:>12} {'margin':>7}" for m in MEASURES
    )
    lines.append(header + "  pass")
    for row in result["rows"]:
        cells = " ".join(f"{row[f'd_{m}']:>+12.4f} {row[f'margin_{m}']:>7.4f}" for m in MEASURES)
        lines.append(f"{row['setup']:7} {row['labs']:>5.1f} {cells}  {row['passes']}")
    n, total = len(result["passed"]), len(result["rows"])
    verdict = "confirmed" if result["confirmed"] else "not confirmed"
    lines.append(f"passes in {n} of {total} ({', '.join(result['passed']) or 'none'}): {verdict}")
    return "\n".join(lines)


def main(argv: list[str] | None = None, *, root: Path = Path(".")) -> int:
    """Print the equal-labs comparison of a config. `root` exists for tests only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ids = run_ids(cfg)
    metrics = load_scores(ids, root)
    parts: dict[str, str] = {}
    if cfg["backfill"]:
        filled, parts = backfill_runs(ids, root=root)
        metrics = merge_metrics(metrics, filled, atol=AGREE_ATOL)
    result = evaluate(metrics, cfg)
    print(format_result(result, parts))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
