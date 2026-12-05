"""Secondary operating points of the final evaluation (M8-1 slice 4), from saved alarms or scores;
nothing is refit or tuned. Settings in `configs/final_eval.yaml` (`operating_points`).

- **Alert persistence** ("x of w"): an *alert* at row t when at least x of the patient's rows
  t - w + 1 ... t are alarms (the window counts rows and ends at t, ADR-0005; at the stay start
  only the rows that exist count, so no alert before row x - 1). x = 3, w = 5 from SepsisAI
  (Gupta et al. 2024, PLOS Digit Health), project_assumption, never tuned. Reported next to the
  primary alarm, never replacing it.
- **Fixed trigger**: alarm when the score is at least a fixed value, e.g. NEWS2's clinical
  trigger `score >= 5`. Note the tuned alarm is `score > threshold` strictly (ADR-0007); on the
  integer NEWS score, `>= 5` equals `> 4`.

Both are scored like the primary alarm: by the official scorer and, in the final evaluation, by
`sepsis.eval.bootstrap.bootstrap_measures(..., secondary=...)` on the same patient draws.

    uv run python -m sepsis.eval.operating_points <run ids> [--config configs/final_eval.yaml]

prints the persistence alerts of finished dev runs (e.g. b2-001) next to their alarms: official
scores plus sensitivity/specificity per hour and patient, per LOG key. It writes nothing and
reads dev patients only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from sepsis.config import load_yaml
from sepsis.eval.measures import sensitivity_specificity
from sepsis.eval.run_experiment import RUNS_DIR
from sepsis.eval.scorer import score
from sepsis.eval.threshold import SETUPS
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants
from sepsis.replay.clinical import load_dev_record, scored_alarms

KEYS = ["patient_id", "hour"]
FINAL_CONFIG = Path("configs/final_eval.yaml")
OPERATING_POINT_KEYS = {"persistence", "news_trigger"}
PERSISTENCE_KEYS = {"alarms", "window_rows"}
TRIGGER_KEYS = {"run", "score_at_least"}


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_persistence(alarms: Any, window_rows: Any) -> None:
    """Raise `ValueError` unless 1 <= alarms <= window_rows, both integers."""
    if not (_integer(alarms) and _integer(window_rows)) or not 1 <= alarms <= window_rows:
        raise ValueError(
            f"persistence needs integers 1 <= alarms <= window_rows, got {alarms!r} of "
            f"{window_rows!r}"
        )


def persistent_alerts(predictions: pd.DataFrame, *, alarms: int, window_rows: int) -> pd.Series:
    """1 at row t when at least `alarms` of the patient's rows t - window_rows + 1 ... t have
    `alarm` 1, else 0. Indexed like `predictions` (any row order); windows never cross
    patients."""
    validate_persistence(alarms, window_rows)
    ordered = predictions.sort_values(KEYS, kind="stable")
    count = (
        ordered.groupby("patient_id", sort=False)["alarm"]
        .rolling(window_rows, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    return (count >= alarms).astype(int).reindex(predictions.index).rename("alarm")


def fixed_trigger_alarms(predictions: pd.DataFrame, *, at_least: float) -> pd.Series:
    """1 where `score >= at_least` (a fixed clinical trigger, inclusive), else 0."""
    return (predictions["score"] >= float(at_least)).astype(int).rename("alarm")


NEWS_MODEL_TYPE = "news_score"


def check_news_trigger_model(model_type: str, run_id: str) -> None:
    """Raise `ValueError` unless the fixed trigger's run is a NEWS score run."""
    if model_type != NEWS_MODEL_TYPE:
        raise ValueError(
            f"operating_points.news_trigger.run {run_id!r} has model type {model_type!r}; the "
            f"fixed NEWS trigger applies to a {NEWS_MODEL_TYPE} run only"
        )


def validate_operating_points(settings: Mapping[str, Any], *, run_ids: set[str]) -> dict[str, Any]:
    """Return the `operating_points` section if valid; raise `ValueError` otherwise.
    `run_ids`: the final config's run ids (the fixed trigger names one of them)."""
    if not isinstance(settings, Mapping):
        raise ValueError("operating_points must be a mapping")
    missing = sorted(OPERATING_POINT_KEYS - set(settings))
    unknown = sorted(set(settings) - OPERATING_POINT_KEYS)
    if missing or unknown:
        raise ValueError(f"operating_points: missing keys {missing}, unknown keys {unknown}")
    persistence = settings["persistence"]
    if not isinstance(persistence, Mapping) or set(persistence) != PERSISTENCE_KEYS:
        raise ValueError(f"operating_points.persistence needs exactly {sorted(PERSISTENCE_KEYS)}")
    try:
        validate_persistence(**persistence)
    except ValueError as error:
        raise ValueError(f"operating_points.persistence: {error}") from error
    trigger = settings["news_trigger"]
    if not isinstance(trigger, Mapping) or set(trigger) != TRIGGER_KEYS:
        raise ValueError(f"operating_points.news_trigger needs exactly {sorted(TRIGGER_KEYS)}")
    if trigger["run"] not in run_ids:
        raise ValueError(f"operating_points.news_trigger.run {trigger['run']!r} is not a run")
    at_least = trigger["score_at_least"]
    if isinstance(at_least, bool) or not isinstance(at_least, int | float):
        raise ValueError("operating_points.news_trigger.score_at_least must be a number")
    return dict(settings)


# --- Dev report -----------------------------------------------------------------------------------


def _metrics(
    labels: pd.DataFrame, predictions: pd.DataFrame, constants: UtilityConstants
) -> dict[str, Any]:
    return {
        **asdict(score(labels, predictions)),
        **sensitivity_specificity(labels, predictions, constants),
    }


def persistence_report(
    run_dir: Path,
    hours: pd.DataFrame,
    split: pd.DataFrame,
    constants: UtilityConstants,
    persistence: Mapping[str, int],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per LOG key (`A_to_B`, `B_to_A`, `mix_A`, `mix_B`; mix never merged, ADR-0004): the
    official scores and sensitivity/specificity of the run's scored alarms (`alarm`) and of their
    persistence alerts (`persistence`). `hours`: the patient-hours (`patient_id, hour,
    SepsisLabel`) of the scored patients; `split`: the split file.

    Refuses a folder without `meta.json` (not a finished run), a final run (`eval: test`), and
    any scored patient that is not a dev patient of `split`."""
    meta = Path(run_dir) / "meta.json"
    if not meta.exists():
        raise FileNotFoundError(f"{meta} not found: not a finished run folder")
    if json.loads(meta.read_text(encoding="utf-8")).get("eval") == "test":
        raise ValueError(f"{Path(run_dir).name} is a final run; this report reads dev runs only")
    dev = set(split.loc[split["split"] == "dev", "patient_id"])
    hospital = split.set_index("patient_id")["hospital"]
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for setup in SETUPS:
        folder = Path(run_dir) / setup
        if not (folder / "predictions.parquet").exists():
            continue
        alarms = scored_alarms(folder)[[*KEYS, "score", "alarm"]]
        outside = sorted(set(alarms["patient_id"]) - dev)
        if outside:
            raise ValueError(
                f"{setup}: {len(outside)} scored patients are not dev patients of the split, "
                f"e.g. {outside[:3]}; this report reads dev runs only"
            )
        alerts = alarms.assign(alarm=persistent_alerts(alarms, **persistence).to_numpy())
        parts = {setup: alarms["patient_id"].notna().to_numpy()}
        if setup == "mix":
            where = alarms["patient_id"].map(hospital)
            parts = {f"mix_{h}": (where == h).to_numpy() for h in sorted(where.dropna().unique())}
        for key, rows in parts.items():
            own = hours[hours["patient_id"].isin(set(alarms.loc[rows, "patient_id"]))]
            out[key] = {
                "alarm": _metrics(own, alarms[rows], constants),
                "persistence": _metrics(own, alerts[rows], constants),
            }
    return out


def main(
    argv: list[str] | None = None,
    *,
    root: Path = Path("."),
    load: Callable[[], tuple[pd.DataFrame, pd.DataFrame]] = load_dev_record,
) -> int:
    """Print the persistence report of finished dev runs. `root` and `load` exist for tests."""
    parser = argparse.ArgumentParser(description="persistence alerts of finished dev runs")
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--config", type=Path, default=FINAL_CONFIG)
    args = parser.parse_args(argv)
    persistence = load_yaml(args.config)["operating_points"]["persistence"]
    validate_persistence(**persistence)
    folders = {run_id: Path(root) / RUNS_DIR / run_id for run_id in args.run_ids}
    for run_id, folder in folders.items():
        if not folder.is_dir():
            raise FileNotFoundError(f"run folder {folder} not found ({run_id})")
    hours, split = load()
    constants = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))
    for run_id, folder in folders.items():
        report = persistence_report(folder, hours, split, constants, persistence)
        print(f"\n== {run_id}: alarm vs persistence {persistence} ==")
        print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
