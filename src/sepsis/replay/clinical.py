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
- **Skip safety** (M9-1, ADR-0014 §4), reduction runs only: over the skipped draws (a drawn panel
  not requested at its row), the share whose recorded value was critical (`configs/stability.yaml`
  `critical`: Lactate at or above its limit, or a SOFA component scoring more than the value the
  replay's view showed) and the share a never-skip rule protects
  (`src/sepsis/guideline/rules/never_skip.yaml`). The view is rebuilt from the requests with the
  reduction policies' look-back of 1 row, so these measures exist only for those policies.

The windows are the official utility's (`configs/labels.yaml`); dt counts rows from t_sepsis.
These read the record and the labels, like the scorer: evaluation only, never in `sepsis.action`
or `sepsis.features`. The CLI reads finished run folders and prints; it writes nothing.

A run is backfilled on the record it scored: the dev part, or the test parts for a final run
(its own `meta.json`, or that of the source run it replays, says eval `test`). The test record
is loaded (`final_eval=True`) only for a replay of a pre-registered addendum (its own `meta.json`
carries `addendum` in `TEST_RECORD_ADDENDA`: M9-2, `docs/plans/m9-2-band-test-addendum.md`), on a
clean tree with every config and source file tracked; any other final run is refused
(`FinalRecordRefusedError`) before any record is loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis.config import CLEANING_CONFIG, FEATURES_CONFIG, load_yaml
from sepsis.data.clean import clean
from sepsis.data.panels import PANEL_NAMES, PANELS_CONFIG, lab_to_panel
from sepsis.data.splits import load_patient_hours, load_project_split
from sepsis.features.clinical import sofa_score
from sepsis.guideline.never_skip import load_never_skip_rules, protected_panels, rule_labs
from sepsis.labels.onset import t_sepsis
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants
from sepsis.replay.baselines import drawn_panels
from sepsis.replay.reduce import REDUCTION_POLICIES

KEYS = ["patient_id", "hour"]
ANY = "ANY"
SETUPS = ("A_to_B", "B_to_A", "mix")
RUNS_DIR = Path("experiments/runs")
# `meta.json` eval of a final run (`sepsis.eval.final_eval.EVAL_PART`; not imported: that module
# imports this one through `sepsis.eval.operating_points`).
FINAL_PART, DEV_PART = "test", "dev"
# Addenda whose replays may be backfilled on the test record (`sepsis.replay.run_policies.ADDENDA`;
# not imported: that module imports this one).
TEST_RECORD_ADDENDA = ("m9-2",)
ADDENDUM_KEY = "addendum"
GitCheck = Callable[[], tuple[str, bool]]  # (short SHA, dirty)
UntrackedCheck = Callable[[Sequence[Path]], list[str]]


class FinalRecordRefusedError(RuntimeError):
    """A backfill that must not read the test record."""


STABILITY_CONFIG = Path("configs/stability.yaml")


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


@dataclass(frozen=True)
class SkipSafety:
    """What the skip-safety measures read: the SOFA cut points (`configs/features.yaml`
    `thresholds.sofa`), the `critical` block of `configs/stability.yaml` and the never-skip
    rules."""

    sofa: Mapping[str, Any]
    critical: Mapping[str, Any]
    rules: Sequence[Mapping[str, Any]]


def load_skip_safety() -> SkipSafety:
    """The skip-safety settings from their config files (the I/O edge)."""
    return SkipSafety(
        sofa=load_yaml(FEATURES_CONFIG)["thresholds"]["sofa"],
        critical=load_yaml(STABILITY_CONFIG)["critical"],
        rules=load_never_skip_rules(),
    )


def skipped_draws(
    requests: pd.DataFrame, record: pd.DataFrame, panels_config: Mapping[str, Any]
) -> pd.DataFrame:
    """`patient_id, hour, panel` of every draw in `record` (AS_RECORDED's definition) that has no
    request of its panel at its own row (any status counts as a request)."""
    drawn = drawn_panels(record, panels_config)
    asked = set(
        zip(requests["patient_id"], requests["hour"].astype(int), requests["panel"], strict=True)
    )
    rows = sorted(
        (
            (pid, t, panel)
            for (pid, t), panels in drawn.items()
            for panel in panels
            if (pid, t, panel) not in asked
        ),
        key=lambda r: (r[0], r[1], PANEL_NAMES.index(r[2])),
    )
    return pd.DataFrame(rows, columns=[*KEYS, "panel"]).astype({"hour": int})


def shown_at_draws(
    draws: pd.DataFrame,
    requests: pd.DataFrame,
    record: pd.DataFrame,
    panels_config: Mapping[str, Any],
    labs: Sequence[str],
) -> pd.DataFrame:
    """`draws` plus, per lab, `<lab>` and `<lab>_row`: the latest value the replay's view showed
    at each draw's row t and the row it was recorded (NaN if none).

    Rebuilt from the requests of a reduction policy (look-back of 1 row, ADR-0012): a request of
    P at row r shows P's values recorded at row r from r + reveal delay on. So a skipped draw is
    never shown, and a value requested at t is not shown at t."""
    delay = int(panels_config["reveal_delay_rows"])
    panel_of = lab_to_panel(dict(panels_config))
    asked = requests[[*KEYS, "panel"]].drop_duplicates().astype({"hour": int})
    out = draws.reset_index(drop=True).assign(_order=lambda d: np.arange(len(d)))
    out = out.astype({"hour": int}).sort_values("hour", kind="stable")
    for lab in labs:
        values = record.loc[record[lab].notna(), [*KEYS, lab]].astype({"hour": int})
        shown = values.assign(panel=panel_of[lab]).merge(asked, on=[*KEYS, "panel"])
        shown = shown.assign(_visible=shown["hour"] + delay, **{f"{lab}_row": shown["hour"]})
        shown = shown[["patient_id", "_visible", lab, f"{lab}_row"]].sort_values("_visible")
        out = pd.merge_asof(
            out,
            shown.astype({"_visible": int, f"{lab}_row": float}),
            left_on="hour",
            right_on="_visible",
            by="patient_id",
            direction="backward",
        ).drop(columns="_visible")
    return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def _first_alarm(predictions: pd.DataFrame) -> pd.Series:
    alarmed = predictions[predictions["alarm"].astype(int) == 1]
    return alarmed.groupby("patient_id")["hour"].min().astype(float)


def skip_safety(
    predictions: pd.DataFrame,
    requests: pd.DataFrame,
    record: pd.DataFrame,
    panels_config: Mapping[str, Any],
    safety: SkipSafety,
) -> dict[str, float | int | None]:
    """The skip safety of one scored part of a reduction run (M9-1, ADR-0014 §4).

    `skipped_draws` and `skipped_draw_share` (of all draws), `skipped_draw_row_share` (draw rows
    where no drawn panel was requested, of all draw rows: BAND_SKIP's unit); over the skipped draws,
    `critical_missed_share` (the recorded value at the draw was critical) and
    `guideline_protected_skip_share` (a never-skip rule, reading only the view and alarms at or
    before the draw's row, names its panel). `None` when nothing was skipped. Evaluation only."""
    mine = record[record["patient_id"].isin(predictions["patient_id"])]
    drawn = drawn_panels(mine, panels_config)
    n_draws = sum(len(p) for p in drawn.values())
    skipped = skipped_draws(requests, mine, panels_config)
    per_row = skipped.groupby(KEYS, sort=False)["panel"].size()
    rows_skipped = sum(int(n == len(drawn[key])) for key, n in per_row.items())
    out: dict[str, float | int | None] = {
        "skipped_draws": len(skipped),
        "skipped_draw_share": _share(len(skipped), n_draws),
        "skipped_draw_row_share": _share(rows_skipped, len(drawn)),
        "critical_missed_share": None,
        "guideline_protected_skip_share": None,
    }
    if skipped.empty:
        return out
    critical, sofa = safety.critical, safety.sofa
    rise = critical["sofa_rise"]
    sofa_labs = [sofa[c]["column"] for c in rise["components"]]
    labs = sorted({*rule_labs(safety.rules, sofa), *sofa_labs})
    table = shown_at_draws(skipped, requests, mine, panels_config, labs)
    lactate = critical["lactate"]["column"]
    recorded = skipped.merge(
        mine[[*KEYS, *sorted({lactate, *sofa_labs})]].astype({"hour": int}), on=KEYS, how="left"
    )
    panel_of = lab_to_panel(dict(panels_config))
    panel = skipped["panel"].to_numpy()
    is_critical = (panel == panel_of[lactate]) & (
        recorded[lactate].to_numpy(dtype=float) >= float(critical["lactate"]["at_or_above"])
    )
    for component in rise["components"]:
        spec = sofa[component]
        now = sofa_score(recorded[spec["column"]], spec).to_numpy(dtype=float)
        before = sofa_score(table[spec["column"]], spec).fillna(0.0).to_numpy(dtype=float)
        is_critical |= (panel == panel_of[spec["column"]]) & (
            now - before >= int(rise["min_points"])
        )
    first = table["patient_id"].map(_first_alarm(predictions))
    table["first_alarm"] = first.where(first <= table["hour"])
    fired = protected_panels(safety.rules, table, sofa)
    protected = np.array(
        [bool(fired.at[i, p]) if p in fired.columns else False for i, p in enumerate(panel)]
    )
    out["critical_missed_share"] = float(is_critical.mean())
    out["guideline_protected_skip_share"] = float(protected.mean())
    return out


def clinical_metrics(
    predictions: pd.DataFrame,
    requests: pd.DataFrame | None,
    record: pd.DataFrame,
    panels_config: Mapping[str, Any],
    c: UtilityConstants,
    safety: SkipSafety | None = None,
) -> dict[str, float | None]:
    """The metrics of one scored part (one setup, or one hospital of mix) under the flat
    `scores.json` keys: `lead_*`, `onset_<PANEL>_<stat>` and the draw kept shares. `record`: the
    cleaned whole records (at least of the patients in `predictions`). With `safety` (reduction
    runs only, whose view the requests rebuild) also the skip safety (`skip_safety`)."""
    mine = record[record["patient_id"].isin(predictions["patient_id"])]
    lead = lead_time(predictions, mine, c)
    out = {
        **{LEAD_KEYS[k]: v for k, v in lead.items()},
        **onset_agreement(requests, mine, panels_config, c),
        **draw_kept_shares(requests, mine, panels_config),
    }
    if safety is not None and requests is not None:
        out.update(skip_safety(predictions, requests, mine, panels_config, safety))  # type: ignore[arg-type]
    return out


# --- Backfill CLI ---------------------------------------------------------------------------------


def scored_alarms(setup_dir: Path) -> pd.DataFrame:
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
    safety: SkipSafety | None = None,
) -> dict[str, dict[str, float | None]]:
    """The clinical metrics of a finished run folder, under the `scores.json` keys: `A_to_B`,
    `B_to_A`, and mix scored per hospital (`mix_A`, `mix_B`; never merged, ADR-0004).

    `record`: the cleaned dev records. A setup without `requests.parquet` (an experiment run)
    gets the clinician side of the agreement only. With `safety`, a reduction run (its
    `meta.json` policy is one of `REDUCTION_POLICIES`) also gets the skip safety."""
    meta = Path(run_dir) / "meta.json"
    policy = json.loads(meta.read_text(encoding="utf-8")).get("policy") if meta.exists() else None
    if policy not in REDUCTION_POLICIES:
        safety = None
    hospital = split.set_index("patient_id")["hospital"]
    out: dict[str, dict[str, float | None]] = {}
    for setup in SETUPS:
        folder = Path(run_dir) / setup
        if not (folder / "predictions.parquet").exists():
            continue
        predictions = scored_alarms(folder)
        path = folder / "requests.parquet"
        requests = pd.read_parquet(path) if path.exists() else None
        if setup != "mix":
            out[setup] = clinical_metrics(predictions, requests, record, panels_config, c, safety)
            continue
        where = predictions["patient_id"].map(hospital)
        for name in sorted(where.dropna().unique()):
            mine = predictions[(where == name).to_numpy()]
            theirs = None
            if requests is not None:
                theirs = requests[requests["patient_id"].map(hospital).eq(name).to_numpy()]
            out[f"mix_{name}"] = clinical_metrics(mine, theirs, record, panels_config, c, safety)
    return out


def load_dev_record() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The dev patient-hours (whole records) and the split file, as `load_dev_tables` reads them,
    without the feature tables."""
    split = load_project_split()
    hours = load_patient_hours(["A", "B"], split["patient_id"])
    return hours.sort_values(KEYS, kind="stable").reset_index(drop=True), split


def load_test_record() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The test patient-hours (whole records) and the split file's test rows: only for a final
    run's backfill (M9-2 addendum, a pre-registered use of the test parts, ADR-0004)."""
    split = load_project_split(part=FINAL_PART, final_eval=True)
    hours = load_patient_hours(["A", "B"], split["patient_id"], final_eval=True)
    return hours.sort_values(KEYS, kind="stable").reset_index(drop=True), split


def _meta(folder: Path) -> dict[str, Any]:
    path = Path(folder) / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def record_part(run_dir: Path, runs_dir: Path) -> str:
    """`FINAL_PART` if the run or the source run it replays (`meta.json` `source_run`, under
    `runs_dir`) is a final run (`meta.json` eval `test`), else `DEV_PART`. A named source run
    that is missing is refused."""
    meta = _meta(run_dir)
    evals = [meta.get("eval")]
    source = meta.get("source_run")
    if source is not None:
        folder = Path(runs_dir) / str(source)
        if not folder.is_dir():
            raise FileNotFoundError(f"source run folder {folder} not found ({source})")
        evals.append(_meta(folder).get("eval"))
    return FINAL_PART if FINAL_PART in evals else DEV_PART


RecordLoader = Callable[[], tuple[pd.DataFrame, pd.DataFrame]]


def _git_state() -> tuple[str, bool]:
    from sepsis.eval.run_experiment import git_state  # resolved at call time: import cycle

    return git_state()


def _untracked_files(paths: Sequence[Path]) -> list[str]:
    from sepsis.eval.final_eval import untracked_files  # resolved at call time: import cycle

    return untracked_files(paths)


def check_test_record(
    folders: Mapping[str, Path], git_check: GitCheck, untracked_check: UntrackedCheck
) -> None:
    """Refuse (`FinalRecordRefusedError`) to backfill `folders` (run id -> run folder, all on the
    test part) unless each is a replay of an addendum in `TEST_RECORD_ADDENDA` (its own
    `meta.json`), the tree is clean and every config and source file is tracked."""
    for run_id, folder in folders.items():
        addendum = _meta(folder).get(ADDENDUM_KEY)
        if addendum not in TEST_RECORD_ADDENDA:
            raise FinalRecordRefusedError(
                f"{run_id} is a final run but not a replay of a pre-registered addendum "
                f"{list(TEST_RECORD_ADDENDA)} (its meta.json addendum: {addendum!r}); its clinical "
                "metrics are never backfilled on the test record"
            )
    if git_check()[1]:
        raise FinalRecordRefusedError("the git tree is dirty; the test record needs a clean tree")
    untracked = untracked_check([])
    if untracked:
        raise FinalRecordRefusedError(
            f"untracked files {untracked}: every config and source file must be committed"
        )


def backfill_runs(
    run_ids: Sequence[str],
    *,
    root: Path = Path("."),
    load: RecordLoader = load_dev_record,
    load_test: RecordLoader = load_test_record,
    git_check: GitCheck = _git_state,
    untracked_check: UntrackedCheck = _untracked_files,
) -> tuple[dict[str, dict[str, dict[str, float | None]]], dict[str, str]]:
    """The `backfill` of each finished run, on the part it scored (`record_part`), and that part
    per run: each part is loaded once, the test part only for addendum replays that pass
    `check_test_record` (checked before any record is loaded). The keyword arguments exist for
    tests only."""
    runs_dir = Path(root) / RUNS_DIR
    folders = {run_id: runs_dir / run_id for run_id in run_ids}
    for run_id, folder in folders.items():
        if not folder.is_dir():
            raise FileNotFoundError(f"run folder {folder} not found ({run_id})")
    parts = {run_id: record_part(folder, runs_dir) for run_id, folder in folders.items()}
    on_test = {r: folders[r] for r, part in parts.items() if part == FINAL_PART}
    if on_test:
        check_test_record(on_test, git_check, untracked_check)
    loaders = {DEV_PART: load, FINAL_PART: load_test}
    panels = load_yaml(PANELS_CONFIG)
    c = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))
    cleaning = load_yaml(CLEANING_CONFIG)
    records = {}
    for part in sorted(set(parts.values())):
        hours, split = loaders[part]()
        records[part] = (clean(hours, cleaning), split)
    safety = load_skip_safety()
    out = {}
    for run_id, folder in folders.items():
        record, split = records[parts[run_id]]
        out[run_id] = backfill(folder, record, split, panels, c, safety)
    return out, parts


def main(
    argv: list[str] | None = None,
    *,
    root: Path = Path("."),
    load: RecordLoader = load_dev_record,
    load_test: RecordLoader = load_test_record,
    git_check: GitCheck = _git_state,
    untracked_check: UntrackedCheck = _untracked_files,
) -> int:
    """Print the clinical metrics of finished runs, each on the part it scored (`record_part`).
    The keyword arguments exist for tests only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_ids", nargs="+")
    args = parser.parse_args(argv)
    metrics, parts = backfill_runs(
        args.run_ids,
        root=root,
        load=load,
        load_test=load_test,
        git_check=git_check,
        untracked_check=untracked_check,
    )
    for run_id, table in metrics.items():
        print(f"\n== {run_id} ({parts[run_id]} record) ==")
        print(pd.DataFrame(table).to_string(float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
