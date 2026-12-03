"""Clinical replay metrics next to the utility: lead time and agreement near onset.

    uv run python -m sepsis.replay.clinical b2-001 r-voi-001 r-voi-002

- **Lead time**: per septic patient, the first alarm at dt >= dt_early; detected if its dt <=
  dt_late, lead = -dt hours. Also the share of septic patients alarmed before dt_early and the
  alarms per non-septic patient-day.
- **Onset agreement**: per septic patient, did the clinicians order panel P in the onset window
  dt_early ... dt_late (the record has a value of P there, AS_RECORDED's definition) and did the
  policy request P there (any status)? Per panel and `ANY`, as shares of septic patients.
- **Draws kept** (M6-3, ADR-0012): per panel, the share of the clinicians' draws (the record has a
  value of P at row t) where the policy requested P at that same row (any status), over all draws
  and over each patient's first draw of P.

The windows are the official utility's (`configs/labels.yaml`); dt counts rows from t_sepsis.
These read the record and the labels, like the scorer: evaluation only, never in `sepsis.action`
or `sepsis.features`. The CLI reads finished run folders and prints; it writes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis.config import CLEANING_CONFIG, load_yaml
from sepsis.data.clean import clean
from sepsis.data.panels import PANELS_CONFIG
from sepsis.data.splits import load_patient_hours, load_project_split
from sepsis.labels.onset import t_sepsis
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants
from sepsis.replay.baselines import drawn_panels

KEYS = ["patient_id", "hour"]
ANY = "ANY"
SETUPS = ("A_to_B", "B_to_A", "mix")
RUNS_DIR = Path("experiments/runs")


def onset_rows(hours: pd.DataFrame) -> pd.Series:
    """t_sepsis per patient of `hours` (whole records), NaN if never septic. Counts rows."""
    ordered = hours.sort_values(KEYS, kind="stable")
    return ordered.groupby("patient_id", sort=True)["SepsisLabel"].apply(t_sepsis)


def _share(part: int, whole: int) -> float | None:
    return float(part / whole) if whole else None


def _quantile(values: np.ndarray, q: float) -> float | None:
    return float(np.quantile(values, q)) if values.size else None


# `lead_time` result -> flat `scores.json` key (explicit, so a rename cannot slip through).
LEAD_KEYS = {
    "detected_share": "lead_detected_share",
    "lead_h_median": "lead_h_median",
    "lead_h_p25": "lead_h_p25",
    "lead_h_p75": "lead_h_p75",
    "early_alarm_share": "lead_early_alarm_share",
    "false_alarms_per_patient_day": "lead_false_alarms_per_patient_day",
}


def lead_time(
    predictions: pd.DataFrame, hours: pd.DataFrame, c: UtilityConstants
) -> dict[str, float | None]:
    """Lead time of the alarms in `predictions` (`patient_id, hour, alarm`), over its patients.

    `hours` holds their whole records (`patient_id, hour, SepsisLabel`); only patients in
    `predictions` count. Shares are None without septic patients, lead quantiles without a
    detection, false alarms without non-septic patient-hours."""
    onset = onset_rows(hours[hours["patient_id"].isin(predictions["patient_id"])])
    table = predictions[[*KEYS, "alarm"]].assign(t_sepsis=predictions["patient_id"].map(onset))
    septic = table[table["t_sepsis"].notna()]
    healthy = table[table["t_sepsis"].isna()]
    dt = septic["hour"] - septic["t_sepsis"]
    alarmed = septic["alarm"].to_numpy() == 1
    in_reach = septic[alarmed & (dt >= c.dt_early).to_numpy()]
    first_dt = (in_reach["hour"] - in_reach["t_sepsis"]).groupby(in_reach["patient_id"]).min()
    leads = -first_dt[first_dt <= c.dt_late].to_numpy(dtype=float)
    early = septic.loc[alarmed & (dt < c.dt_early).to_numpy(), "patient_id"].nunique()
    n_septic = septic["patient_id"].nunique()
    days = len(healthy) / 24
    return {
        "detected_share": _share(len(leads), n_septic),
        "lead_h_median": _quantile(leads, 0.5),
        "lead_h_p25": _quantile(leads, 0.25),
        "lead_h_p75": _quantile(leads, 0.75),
        "early_alarm_share": _share(early, n_septic),
        "false_alarms_per_patient_day": (float(healthy["alarm"].sum() / days) if days else None),
    }


def onset_agreement(
    requests: pd.DataFrame | None,
    hours: pd.DataFrame,
    panels_config: Mapping[str, Any],
    c: UtilityConstants,
) -> dict[str, float | None]:
    """Agreement near onset between the clinicians' orders and the policy's requests.

    `hours`: the cleaned whole records of the replayed patients (`patient_id, hour, SepsisLabel`
    and the lab columns); the septic ones with a row in [dt_early, dt_late] count. `requests`:
    the replay's request log (`patient_id, hour, panel`, any status), or None for a run without
    one: then only `clinician_share` is reported. Flat keys `onset_<PANEL>_<stat>`, `ANY` last.
    """
    onset = onset_rows(hours)
    hour_onset = hours["patient_id"].map(onset)
    dt = hours["hour"] - hour_onset
    in_window = (hour_onset.notna() & (dt >= c.dt_early) & (dt <= c.dt_late)).to_numpy()
    window = hours[in_window]
    patients = pd.Index(sorted(window["patient_id"].unique()), name="patient_id")
    n = len(patients)
    panels = {name: list(spec["labs"]) for name, spec in panels_config["panels"].items()}

    def ordered_by_clinician(labs: list[str]) -> set[str]:
        present = [lab for lab in labs if lab in window.columns]
        if not present:
            return set()
        return set(window.loc[window[present].notna().any(axis=1).to_numpy(), "patient_id"])

    requested: dict[str, set[str]] | None = None
    if requests is not None:
        mine = requests[requests["patient_id"].isin(patients)]
        dt_request = mine["hour"] - mine["patient_id"].map(onset).astype(float)
        mine = mine[((dt_request >= c.dt_early) & (dt_request <= c.dt_late)).to_numpy()]
        requested = {p: set(mine.loc[mine["panel"] == p, "patient_id"]) for p in panels}
        requested[ANY] = set(mine["patient_id"])
    clinician = {p: ordered_by_clinician(labs) for p, labs in panels.items()}
    clinician[ANY] = set().union(*clinician.values())
    out: dict[str, float | None] = {}
    for panel in [*panels, ANY]:
        doctors = clinician[panel]
        out[f"onset_{panel}_clinician_share"] = _share(len(doctors), n)
        policy = None if requested is None else requested[panel]
        both = None if policy is None else policy & doctors
        out[f"onset_{panel}_policy_share"] = None if policy is None else _share(len(policy), n)
        out[f"onset_{panel}_both_share"] = None if both is None else _share(len(both), n)
        recall = None if both is None or not n else _share(len(both), len(doctors))
        out[f"onset_{panel}_recall"] = recall
    return out


def draw_kept_shares(
    requests: pd.DataFrame | None, record: pd.DataFrame, panels_config: Mapping[str, Any]
) -> dict[str, float | None]:
    """Per panel P: `draw_kept_share_<P>`, the share of the clinicians' draws of P in `record`
    (rows with a value of one of P's labs) that the policy requested at the same row (any
    status), and `first_draw_kept_share_<P>`, the same over each patient's first draw of P.

    `record`: the cleaned whole records of the replayed patients. None without draws of P, or
    for a run without a request log (`requests` None)."""
    asked = set()
    if requests is not None:
        asked = set(zip(requests["patient_id"], requests["hour"], requests["panel"], strict=True))
    drawn = drawn_panels(record, panels_config)  # AS_RECORDED's draws, one definition
    table = pd.DataFrame(
        [(pid, hour, panel) for (pid, hour), panels in drawn.items() for panel in panels],
        columns=[*KEYS, "panel"],
    ).sort_values(KEYS, kind="stable")
    out: dict[str, float | None] = {}
    for panel in panels_config["panels"]:
        rows = table[table["panel"] == panel]
        firsts = rows.groupby("patient_id", sort=False).head(1)
        for name, part in (("draw_kept_share", rows), ("first_draw_kept_share", firsts)):
            if requests is None or part.empty:
                out[f"{name}_{panel}"] = None
                continue
            kept = sum(
                (pid, int(hour), panel) in asked
                for pid, hour in zip(part["patient_id"], part["hour"], strict=True)
            )
            out[f"{name}_{panel}"] = _share(kept, len(part))
    return out


def clinical_metrics(
    predictions: pd.DataFrame,
    requests: pd.DataFrame | None,
    record: pd.DataFrame,
    panels_config: Mapping[str, Any],
    c: UtilityConstants,
) -> dict[str, float | None]:
    """The metrics of one scored part (one setup, or one hospital of mix) under the flat
    `scores.json` keys: `lead_*`, `onset_<PANEL>_<stat>` and the draw kept shares. `record`: the
    cleaned whole records (at least of the patients in `predictions`)."""
    mine = record[record["patient_id"].isin(predictions["patient_id"])]
    lead = lead_time(predictions, mine, c)
    return {
        **{LEAD_KEYS[k]: v for k, v in lead.items()},
        **onset_agreement(requests, mine, panels_config, c),
        **draw_kept_shares(requests, mine, panels_config),
    }


# --- Backfill CLI ---------------------------------------------------------------------------------


def _scored_alarms(setup_dir: Path) -> pd.DataFrame:
    """The scored predictions of one setup folder, with `alarm`. An experiment run's table also
    holds out-of-fold rows (`kind`) and may lack `alarm`: then the frozen threshold of each outer
    fold applies (`thresholds.json`, `score > threshold` strictly, as the runner does)."""
    predictions = pd.read_parquet(setup_dir / "predictions.parquet")
    if "kind" in predictions.columns:
        predictions = predictions[predictions["kind"] == "scored"]
    predictions = predictions.reset_index(drop=True)
    if "alarm" in predictions.columns:
        return predictions
    entries = json.loads((setup_dir / "thresholds.json").read_text(encoding="utf-8"))
    frozen = {
        None if e["outer_fold"] is None else int(e["outer_fold"]): float(e["threshold"])
        for e in entries
    }
    folds = predictions.get("outer_fold", pd.Series(None, index=predictions.index, dtype=object))
    threshold = [frozen[None if pd.isna(f) else int(f)] for f in folds]
    return predictions.assign(alarm=(predictions["score"].to_numpy() > threshold).astype(int))


def backfill(
    run_dir: Path,
    record: pd.DataFrame,
    split: pd.DataFrame,
    panels_config: Mapping[str, Any],
    c: UtilityConstants,
) -> dict[str, dict[str, float | None]]:
    """The clinical metrics of a finished run folder, under the `scores.json` keys: `A_to_B`,
    `B_to_A`, and mix scored per hospital (`mix_A`, `mix_B`; never merged, ADR-0004).

    `record`: the cleaned dev records. A setup without `requests.parquet` (an experiment run)
    gets the clinician side of the agreement only."""
    hospital = split.set_index("patient_id")["hospital"]
    out: dict[str, dict[str, float | None]] = {}
    for setup in SETUPS:
        folder = Path(run_dir) / setup
        if not (folder / "predictions.parquet").exists():
            continue
        predictions = _scored_alarms(folder)
        path = folder / "requests.parquet"
        requests = pd.read_parquet(path) if path.exists() else None
        if setup != "mix":
            out[setup] = clinical_metrics(predictions, requests, record, panels_config, c)
            continue
        where = predictions["patient_id"].map(hospital)
        for name in sorted(where.dropna().unique()):
            mine = predictions[(where == name).to_numpy()]
            theirs = None
            if requests is not None:
                theirs = requests[requests["patient_id"].map(hospital).eq(name).to_numpy()]
            out[f"mix_{name}"] = clinical_metrics(mine, theirs, record, panels_config, c)
    return out


def load_dev_record() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The dev patient-hours (whole records) and the split file, as `load_dev_tables` reads them,
    without the feature tables."""
    split = load_project_split()
    hours = load_patient_hours(["A", "B"], split["patient_id"])
    return hours.sort_values(KEYS, kind="stable").reset_index(drop=True), split


def main(
    argv: list[str] | None = None,
    *,
    root: Path = Path("."),
    load: Callable[[], tuple[pd.DataFrame, pd.DataFrame]] = load_dev_record,
) -> int:
    """Print the clinical metrics of finished runs. `root` and `load` exist for tests only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_ids", nargs="+")
    args = parser.parse_args(argv)
    folders = {run_id: Path(root) / RUNS_DIR / run_id for run_id in args.run_ids}
    for run_id, folder in folders.items():
        if not folder.is_dir():
            raise FileNotFoundError(f"run folder {folder} not found ({run_id})")
    hours, split = load()
    panels = load_yaml(PANELS_CONFIG)
    c = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))
    record = clean(hours, load_yaml(CLEANING_CONFIG))
    for run_id, folder in folders.items():
        table = pd.DataFrame(backfill(folder, record, split, panels, c))
        print(f"\n== {run_id} ==")
        print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
