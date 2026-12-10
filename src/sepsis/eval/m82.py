"""M8-2 on dev: calibration (A), burden (C) and explanations (D) of finished dev runs.

    uv run python -m sepsis.eval.m82 configs/m82_dev.yaml

Plan `docs/plans/m8-2-calibration-usability.md`, ADR-0013. Dev patients only: the split and
records come from `load_dev_tables` (never `final_eval=True`), every scored patient must be a dev
patient, and a final run (`eval: test`) is refused as a source. Writes `experiments/runs/<id>/`
via `<id>.partial`; analysis, so no LOG row.

1. **Per run and setup** (`analyse_setup`), from the stored `predictions.parquet` and
   `thresholds.json`; the stored alarms must equal `score > threshold` of each fit.
   - Source run only: the Platt map of every fit from its training-side out-of-fold rows
     (`sepsis.eval.calibration.fit_maps`), `<run>/<setup>/calibration.json`; the display
     probability is checked not to change an alarm (`check_alarms_unchanged`); a map with no
     finite fit or b <= 0 is recorded (`platt: null`) and not used. Utility calibration of the
     raw score on each fit's out-of-fold rows and on each eval side (LOG key), with the
     threshold's offset from the zero crossing.
   - Every run, per LOG key (`A_to_B`, `B_to_A`, `mix_A`, `mix_B`, never merged): the bootstrap
     CIs (`bootstrap_measures`, the 3-of-5 persistence alert as a secondary point) of
     `bootstrap.measures` (source) or `reference_measures` (references) and `rank_measures` on
     the raw scores, and the burden points of the alarm and the alert (`sepsis.eval.burden`, NNE's
     interval from the PPV bounds) with AS_RECORDED's labs per patient-day. Written before step 2.
2. **Explanations** (source run, a LightGBM run): each fit refit (`sepsis.eval.refit`, checked
   against the stored scores, never saved), then on its eval side: additivity on the alarm hours and
   the rows before them, the deletion test on the alarm hours, hour-to-hour consistency on
   (t - 1, t) pairs ending at an alarm hour (`sepsis.explain.checks`), per fit and hospital
   (`A_to_B_B`, `B_to_A_A`, `mix_fold<k>_<hospital>`).
   Example alarm and lab cards for the demo patients of `demo.setup`, picked by the rules of
   `sepsis.explain.demo` on the stored alarms; the lab card's score must equal the refit's at
   that row.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis.config import load_yaml
from sepsis.data.clean import clean
from sepsis.eval.bootstrap import (
    PlattFitError,
    as_recorded_labs_per_patient_day,
    bootstrap_measures,
    measure_parts,
    validate_bootstrap_settings,
)
from sepsis.eval.burden import alarm_episodes, burden_points, episodes_of, scored_episodes
from sepsis.eval.calibration import (
    IDENTITY,
    calibration_record,
    check_alarms_unchanged,
    display_logit_predictions,
    fit_maps,
    fit_thresholds,
    threshold_position,
    utility_calibration_curve,
    with_display_probability,
)
from sepsis.eval.experiment_config import ID_PATTERN
from sepsis.eval.operating_points import (
    fixed_trigger_alarms,
    persistent_alerts,
    validate_persistence,
)
from sepsis.eval.refit import CROSS_HOSPITAL, SCORE_ATOL, check_against_run, load_run, refit_plan
from sepsis.eval.run_experiment import (
    RUNS_DIR,
    DevData,
    GitCheck,
    RunRefusedError,
    git_state,
    load_dev_tables,
)
from sepsis.eval.runner import plan_setup
from sepsis.eval.threshold import SETUPS
from sepsis.explain.cards import alarm_card, lab_card
from sepsis.explain.checks import additivity, deletion_test, hour_to_hour
from sepsis.explain.demo import check_rules, flip_candidates, select_demo_patients
from sepsis.features.builder import with_blocks
from sepsis.labels.utility import UtilityConstants, utility_targets

KEYS = ["patient_id", "hour"]
CONFIG_KEYS = {
    "id",
    "source_run",
    "reference_runs",
    "bootstrap",
    "reference_measures",
    "rank_measures",
    "persistence",
    "utility_bins",
    "explain",
    "demo",
    "note",
}
EXPLAIN_KEYS = {"k", "deletion_k", "random_repeats", "seed", "additivity_atol"}
DEMO_KEYS = {"setup", "max_cards_per_patient", "flip_search_max_patients", "selection"}
# Ranking measures of a display logit mapped per mix fold are not the run's ranking: refused in
# `bootstrap.measures`, computed on the raw scores instead (`rank_measures`).
RANK_MEASURES = {"auroc", "auprc"}
CALIBRATION_MEASURES = {"calibration_intercept", "calibration_slope", "brier", "scaled_brier"}
TRAINING_SIDE = {
    "A_to_B": "A-dev",
    "B_to_A": "B-dev",
    "mix": "dev of both hospitals outside the fold",
}


# --- Config ---------------------------------------------------------------------------------------


def _section(value: Any, keys: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping")
    missing, unknown = sorted(keys - set(value)), sorted(set(value) - keys)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    return value


def _positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where} must be an integer >= 1")
    return value


def validate_m82_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return the M8-2 config if valid; raise `ValueError` otherwise."""
    _section(cfg, CONFIG_KEYS, "the M8-2 config")
    if not isinstance(cfg["id"], str) or not ID_PATTERN.match(cfg["id"]):
        raise ValueError("id must be lowercase letters, digits and dashes")
    runs = [cfg["source_run"], *cfg["reference_runs"]]
    if not all(isinstance(r, str) and r for r in runs) or len(set(runs)) != len(runs):
        raise ValueError("source_run and reference_runs must be distinct run ids")
    if any(r.startswith("final-") for r in runs):
        raise ValueError("M8-2 on dev reads dev runs only, never a final run")
    settings = validate_bootstrap_settings(cfg["bootstrap"])
    if RANK_MEASURES & set(settings["measures"]) or settings["paired"]:
        raise ValueError(f"bootstrap: no rank measures {sorted(RANK_MEASURES)} and no paired here")
    rank = cfg["rank_measures"]
    if not isinstance(rank, list) or not set(rank) <= RANK_MEASURES:
        raise ValueError(f"rank_measures must be a list of {sorted(RANK_MEASURES)}")
    reference = set(cfg["reference_measures"])
    if not reference or reference - (set(settings["measures"]) - CALIBRATION_MEASURES):
        raise ValueError("reference_measures must be non-calibration measures of bootstrap")
    validate_persistence(**_section(cfg["persistence"], {"alarms", "window_rows"}, "persistence"))
    _positive_int(cfg["utility_bins"], "utility_bins")
    explain = _section(cfg["explain"], EXPLAIN_KEYS, "explain")
    for key in ("k", "deletion_k", "random_repeats"):
        _positive_int(explain[key], f"explain.{key}")
    if isinstance(explain["seed"], bool) or not isinstance(explain["seed"], int):
        raise ValueError("explain.seed must be an integer")
    atol = explain["additivity_atol"]
    if isinstance(atol, bool) or not isinstance(atol, int | float) or not atol > 0:
        raise ValueError("explain.additivity_atol must be > 0")
    demo = _section(cfg["demo"], DEMO_KEYS, "demo")
    if demo["setup"] not in CROSS_HOSPITAL:
        raise ValueError(f"demo.setup must be one of {CROSS_HOSPITAL} (one model per setup)")
    _positive_int(demo["max_cards_per_patient"], "demo.max_cards_per_patient")
    _positive_int(demo["flip_search_max_patients"], "demo.flip_search_max_patients")
    check_rules(demo["selection"])
    return dict(cfg)


# --- Calibration and burden per setup -------------------------------------------------------------


def _fit_column(predictions: pd.DataFrame) -> pd.Series:
    folds = predictions.get("outer_fold", pd.Series(None, index=predictions.index, dtype=object))
    return folds.map(lambda f: None if f is None or pd.isna(f) else int(f))


def check_stored_alarms(scored: pd.DataFrame, thresholds: Mapping[Any, float]) -> None:
    """Raise unless each stored alarm is `score > threshold` of its fit (ADR-0007)."""
    threshold = _fit_column(scored).map(thresholds).to_numpy(dtype=float)
    if np.isnan(threshold).any():
        raise ValueError("a scored row has no frozen threshold")
    expected = (scored["score"].to_numpy(dtype=float) > threshold).astype(int)
    if not np.array_equal(expected, scored["alarm"].to_numpy(dtype=int)):
        raise ValueError("the stored alarms differ from score > threshold")


def log_keys(scored: pd.DataFrame, setup: str, split: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row masks per LOG key: the setup, or `mix_A` / `mix_B` (never merged, ADR-0004)."""
    if setup != "mix":
        return {setup: np.ones(len(scored), dtype=bool)}
    hospital = scored["patient_id"].map(split.set_index("patient_id")["hospital"])
    return {f"mix_{h}": (hospital == h).to_numpy() for h in sorted(hospital.dropna().unique())}


def check_patients(
    predictions: pd.DataFrame, split: pd.DataFrame, setup: str, scored_part: str
) -> None:
    """Raise unless every scored row is a patient of `scored_part` of the split (`dev`, or `test`
    in the final report) and every out-of-fold row a dev patient (the training side). A row of
    any other `kind` (or none) is refused, so every row is checked."""
    kinds = set(predictions["kind"].tolist())
    if not kinds <= {"scored", "oof"}:
        raise ValueError(f"{setup}: prediction rows of kind {sorted(map(str, kinds))}")
    part = split.set_index("patient_id")["split"]
    for kind, expected in (("scored", scored_part), ("oof", "dev")):
        ids = set(predictions.loc[predictions["kind"] == kind, "patient_id"])
        outside = sorted(p for p in ids if part.get(p) != expected)
        if outside:
            what = "scored" if kind == "scored" else "out-of-fold"
            raise ValueError(
                f"{setup}: {len(outside)} {what} patients are not {expected} patients, "
                f"e.g. {outside[:3]}"
            )


PlattMaps = Callable[
    [pd.DataFrame, pd.DataFrame, pd.DataFrame, str, UtilityConstants],
    dict[Any, tuple[float, float]],
]


def analyse_setup(
    predictions: pd.DataFrame,
    threshold_entries: list[Mapping[str, Any]],
    labels: pd.DataFrame,
    split: pd.DataFrame,
    setup: str,
    constants: UtilityConstants,
    *,
    targets: pd.DataFrame,
    cleaned: pd.DataFrame,
    panels_config: Mapping[str, Any],
    settings: Mapping[str, Any],
    measures: list[str],
    rank_measures: list[str],
    persistence: Mapping[str, int],
    utility_bins: int,
    calibrate: bool,
    scored_part: str = "dev",
    platt_maps: PlattMaps = fit_maps,
    training_side: str | None = None,
    fixed_trigger: float | None = None,
) -> dict[str, Any]:
    """Calibration (if `calibrate`), CIs and burden of one setup folder's predictions.

    `labels`: `patient_id, hour, hospital, SepsisLabel` of the patients of `predictions`;
    `targets`: their `utility_targets`; `cleaned`: the cleaned records of the scored patients;
    `settings`: the bootstrap settings, of which `measures` are computed on the display logits
    (the raw scores without a map) and `rank_measures` (AUROC, AUPRC) on the raw scores, every
    setup and mix hospital alike; both on the same draws (one patient set, one seed). Without a
    Platt map (a reference run, or no finite fit) neither the calibration measures nor ICI /
    reliability are computed.

    `check_patients` refuses scored rows outside `scored_part` of the split (dev for M8-2, test
    for the final report) and out-of-fold rows outside dev. `platt_maps` gives the Platt map of
    each fit (`fit_maps` refits a dev run's; the final report checks the stored map against its
    refit), `training_side` names its fit rows in `calibration.json` (default M8-2's).
    `fixed_trigger`: alarms at `score >= fixed_trigger` on the raw score as a further secondary
    point (`fixed_trigger`, NEWS2's clinical trigger), next to the persistence alert."""
    scored = predictions[predictions["kind"] == "scored"].reset_index(drop=True)
    check_patients(predictions, split, setup, scored_part)
    thresholds = fit_thresholds(threshold_entries)
    check_stored_alarms(scored, thresholds)
    out: dict[str, Any] = {"setup": setup, "thresholds": {str(k): v for k, v in thresholds.items()}}

    maps = None
    if calibrate:
        try:
            maps = platt_maps(labels, predictions, split, setup, constants)
        except PlattFitError as error:
            out["calibration"] = {"setup": setup, "platt": None, "platt_error": str(error)}
        else:
            falling = sorted((f for f, (_, b) in maps.items() if not b > 0), key=str)
            if falling:  # refused as a display map (ADR-0013 §2), recorded with its values
                out["calibration"] = {
                    "setup": setup,
                    "platt": None,
                    "platt_error": f"the Platt map is not increasing (b <= 0) for fits {falling}",
                    "fitted": {str(f): {"a": a, "b": b} for f, (a, b) in maps.items()},
                }
                maps = None
        if maps is not None:
            side = TRAINING_SIDE[setup] if training_side is None else training_side
            out["calibration"] = calibration_record(setup, side, thresholds, maps)
            check_alarms_unchanged(scored, with_display_probability(scored, maps), thresholds, maps)
        out["utility_calibration"] = _utility_calibration(
            predictions, scored, thresholds, targets, split, setup, utility_bins
        )
    use = (
        list(measures)
        if maps is not None
        else [m for m in measures if m not in CALIBRATION_MEASURES]
    )
    run_settings = {**settings, "measures": use}
    shown = display_logit_predictions(scored, maps) if maps is not None else scored
    alerts = shown.assign(alarm=persistent_alerts(shown, **persistence).to_numpy())
    points = {"persistence": alerts}
    if fixed_trigger is not None:  # on the raw score, as the clinical rule reads it
        points["fixed_trigger"] = scored.assign(
            alarm=fixed_trigger_alarms(scored, at_least=fixed_trigger).to_numpy()
        )
    out["measures"], out["burden"] = {}, {}
    for key, rows in log_keys(scored, setup, split).items():
        ids = set(scored.loc[rows, "patient_id"])
        own = labels[labels["patient_id"].isin(ids)]
        primary = measure_parts(own, shown[rows], constants, IDENTITY)
        secondary = {
            name: measure_parts(own, table[rows], constants, IDENTITY)
            for name, table in points.items()
        }
        ci = bootstrap_measures(
            primary,
            run_settings,
            secondary=secondary,
            calibration_points=maps is not None,
        )
        if rank_measures:
            raw = measure_parts(own, scored[rows], constants, IDENTITY)
            ranked = bootstrap_measures(
                raw, {**settings, "measures": list(rank_measures)}, calibration_points=False
            )
            ci["ci"].update(ranked["ci"])
        out["measures"][key] = ci

        out["burden"][key] = {
            "alarm": _burden(primary, shown[rows], own, constants, ci.get("nne")),
            **{
                name: _burden(
                    secondary[name],
                    table[rows],
                    own,
                    constants,
                    ci["secondary"][name].get("nne"),
                )
                for name, table in points.items()
            },
            "labs_per_patient_day_as_recorded": as_recorded_labs_per_patient_day(
                cleaned[cleaned["patient_id"].isin(ids)], panels_config
            ),
        }
    return out


def _burden(
    parts: Any,
    table: pd.DataFrame,
    labels: pd.DataFrame,
    constants: UtilityConstants,
    nne: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """`burden_points` of one alarm table, and NNE's interval (the inverted PPV bounds)."""
    return {
        **burden_points(
            parts,
            episodes_of(alarm_episodes(table), parts),
            episodes_of(scored_episodes(labels, table, constants), parts),
        ),
        "nne_first_crossing_ci": None if nne is None else nne["ci"],
    }


def _with_targets(rows: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    merged = rows[[*KEYS, "score"]].merge(
        targets[[*KEYS, "utility_diff", "weight"]], on=KEYS, how="left", validate="many_to_one"
    )
    if merged["weight"].isna().any():
        raise ValueError("a prediction row has no utility target")
    return merged


def _curve(rows: pd.DataFrame, bins: int) -> pd.DataFrame:
    return utility_calibration_curve(
        rows["score"].to_numpy(float),
        rows["utility_diff"].to_numpy(float),
        rows["weight"].to_numpy(float),
        bins=bins,
    )


def _utility_calibration(
    predictions: pd.DataFrame,
    scored: pd.DataFrame,
    thresholds: Mapping[Any, float],
    targets: pd.DataFrame,
    split: pd.DataFrame,
    setup: str,
    bins: int,
) -> dict[str, Any]:
    """Out-of-fold curve per fit (its own threshold) and eval-side curve per LOG key."""
    oof = predictions[predictions["kind"] == "oof"]
    fits = _fit_column(oof)
    out: dict[str, Any] = {"oof": {}, "eval": {}}
    for fit, threshold in thresholds.items():
        mine = fits.isna() if fit is None else fits == fit
        rows = _with_targets(oof[mine.to_numpy()], targets)
        curve = _curve(rows, bins)
        name = setup if fit is None else f"mix_fold{fit}"
        out["oof"][name] = {
            **threshold_position(curve, threshold),
            "curve": curve.to_dict("records"),
        }
    for key, mask in log_keys(scored, setup, split).items():
        rows = _with_targets(scored[mask], targets)
        curve = _curve(rows, bins)
        entry: dict[str, Any] = {"curve": curve.to_dict("records")}
        own_fits = sorted(
            {f for f in _fit_column(scored[mask])}, key=lambda f: -1 if f is None else f
        )
        entry["positions"] = [
            {"outer_fold": f, **threshold_position(curve, thresholds[f])} for f in own_fits
        ]
        out["eval"][key] = entry
    return out


# --- Explanations ---------------------------------------------------------------------------------


def _previous_rows(keys: pd.DataFrame) -> np.ndarray:
    """For each row, the index of the patient's row t - 1 (-1 if none); `keys` sorted by KEYS."""
    pid, hour = keys["patient_id"].to_numpy(), keys["hour"].to_numpy()
    prev = np.arange(len(keys)) - 1
    ok = (prev >= 0) & (np.r_[False, pid[1:] == pid[:-1]]) & (np.r_[-2, hour[:-1]] == hour - 1)
    return np.where(ok, prev, -1)


def explain_checks(
    model: Any,
    X: pd.DataFrame,
    keys: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    explain: Mapping[str, Any],
) -> dict[str, Any]:
    """The offline checks of one fit on its eval rows (`X`, `keys` aligned, sorted by KEYS)."""
    alarm = np.asarray(scores) > threshold
    prev = _previous_rows(keys)
    at = np.flatnonzero(alarm)
    pairs = at[prev[at] >= 0]
    onset = ~alarm[prev[pairs]]
    used = np.union1d(at, prev[pairs])
    atol = float(explain["additivity_atol"])
    return {
        "alarm_hours": int(len(at)),
        "additivity": additivity(model, X.iloc[used], atol=atol),
        "deletion": deletion_test(
            model,
            X.iloc[at],
            k=int(explain["deletion_k"]),
            threshold=threshold,
            random_repeats=int(explain["random_repeats"]),
            seed=int(explain["seed"]),
        ),
        "hour_to_hour": hour_to_hour(
            model, X.iloc[prev[pairs]], X.iloc[pairs], onset=onset, atol=atol
        ),
    }


def _demo_cards(
    refit: Any,
    stored: pd.DataFrame,
    threshold: float,
    platt: tuple[float, float] | None,
    dev: Any,
    cfg: Mapping[str, Any],
    features_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Alarm and lab cards of the demo patients of one cross-hospital refit. `stored`: the
    setup's stored scored predictions; their `alarm` column picks the patients and hours (the
    refit's scores were checked equal to theirs by `check_against_run`)."""
    explain, demo = cfg["explain"], cfg["demo"]
    keys = refit.keys.assign(score=refit.scores).merge(
        stored[[*KEYS, "alarm"]], on=KEYS, how="left", validate="one_to_one"
    )
    if keys["alarm"].isna().any():
        raise ValueError("a refit row has no stored alarm")
    keys["alarm"] = keys["alarm"].astype(int)
    rows = pd.concat([refit.keys, refit.X_eval], axis=1)
    columns = list(refit.X_eval.columns)
    panels = dev.settings.panels
    labels = dev.labels[dev.labels["patient_id"].isin(set(keys["patient_id"]))]
    picked = select_demo_patients(labels, keys, dev.settings.labels, demo["selection"])
    records: dict[str, pd.DataFrame] = {}

    def record(pid: str) -> pd.DataFrame:
        if pid not in records:
            raw = dev.hours[dev.hours["patient_id"] == pid]
            records[pid] = clean(raw, dev.settings.cleaning)
        return records[pid]

    def lab(pid: str, hour: int) -> dict[str, Any]:
        card = lab_card(
            refit.model.booster, record(pid), hour, feature_columns=columns,
            features_config=features_config, panels_config=panels, threshold=threshold,
            platt=platt,
        )  # fmt: skip
        stored = keys.loc[(keys["patient_id"] == pid) & (keys["hour"] == hour), "score"]
        if abs(card["score"] - float(stored.iloc[0])) > SCORE_ATOL:
            raise ValueError(f"the lab card of {pid} row {hour} does not reproduce the refit score")
        return card

    flip, searched = None, 0
    for candidate in flip_candidates(keys, limit=int(demo["flip_search_max_patients"])):
        searched += 1
        card = lab(candidate["patient_id"], candidate["hour"])
        if any(w["flips"] for w in card["drop_what_if"]):
            flip = candidate
            break
    picked["drop_flip"] = flip
    out: dict[str, Any] = {"selection": dict(demo["selection"]), "flip_searched": searched}
    for category, where in picked.items():
        if where is None:
            out[category] = None
            continue
        pid, hour = where["patient_id"], where["hour"]
        mine = keys[keys["patient_id"] == pid]
        # The card hour, then the patient's later alarm hours, at most max_cards_per_patient.
        later = mine.loc[(mine["alarm"] == 1) & (mine["hour"] > hour), "hour"].tolist()
        hours = [hour, *sorted(later)][: int(demo["max_cards_per_patient"])]
        patient_rows = rows[rows["patient_id"] == pid]
        out[category] = {
            "patient_id": pid,
            "card_hour": hour,
            "alarm_cards": [
                alarm_card(
                    refit.model.booster,
                    patient_rows[patient_rows["hour"].isin([h - 1, h])],
                    feature_columns=columns,
                    threshold=threshold,
                    platt=platt,
                    panels_config=panels,
                    k=int(explain["k"]),
                )  # fmt: skip
                for h in hours
            ],
            "lab_card": lab(pid, hour),
            "score_timeline": mine[["hour", "score", "alarm"]].to_dict("records"),
        }
    return out


# --- Figures --------------------------------------------------------------------------------------


def calibration_figures(out_dir: Path, source: Mapping[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    figures = out_dir / "figures"
    figures.mkdir()
    keys = [(s, k) for s in SETUPS for k in source[s]["measures"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4), squeeze=False)
    for ax, (setup, key) in zip(axes[0], keys, strict=True):
        curve = pd.DataFrame(source[setup]["measures"][key]["point"].get("reliability_curve", []))
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
        if len(curve):
            ax.plot(curve["mean_predicted"], curve["observed"], marker="o")
            top = float(max(curve["mean_predicted"].max(), curve["observed"].max()))
            ax.set_xlim(0, top * 1.1)
            ax.set_ylim(0, top * 1.1)
        ax.set_title(key)
        ax.set_xlabel("display probability (bin mean)")
        ax.set_ylabel("observed SepsisLabel rate")
    fig.tight_layout()
    fig.savefig(figures / "reliability.png", dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4), squeeze=False)
    for ax, (setup, key) in zip(axes[0], keys, strict=True):
        entry = source[setup]["utility_calibration"]["eval"][key]
        curve = pd.DataFrame(entry["curve"])
        ax.axhline(0, color="grey", lw=0.8)
        ax.plot(curve["mean_score"], curve["mean_utility_diff"], marker="o", label="eval side")
        for name, oof in source[setup]["utility_calibration"]["oof"].items():
            c = pd.DataFrame(oof["curve"])
            ax.plot(c["mean_score"], c["mean_utility_diff"], lw=0.8, alpha=0.6, label=f"OOF {name}")
        for p in entry["positions"]:
            ax.axvline(p["threshold"], color="red", lw=0.6, ls="--")
        ax.set_title(key)
        ax.set_xlabel("raw score (bin mean)")
        ax.set_ylabel("mean realised U1 - U0")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(figures / "utility_calibration.png", dpi=120)
    plt.close(fig)


# --- CLI ------------------------------------------------------------------------------------------


def calibration_tables(
    run_results: Mapping[str, Mapping[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reliability and utility-calibration curves as long tables (source run)."""
    reliability, utility = [], []
    for result in run_results.values():
        for key, ci in result["measures"].items():
            for row in ci["point"].get("reliability_curve", []):
                reliability.append({"setup": key, **row})
        for side in ("oof", "eval"):
            for name, entry in result.get("utility_calibration", {}).get(side, {}).items():
                for row in entry["curve"]:
                    utility.append({"side": side, "fit_or_key": name, **row})
    return pd.DataFrame(reliability), pd.DataFrame(utility)


def _json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")


def _write_step1(partial: Path, results: Mapping[str, Mapping[str, Any]], source_run: str) -> None:
    """Calibration, measures, burden, utility calibration, their tables and figures."""
    for run, by_setup in results.items():
        for setup, result in by_setup.items():
            if "calibration" in result:
                (partial / run / setup).mkdir(parents=True, exist_ok=True)
                _json(partial / run / setup / "calibration.json", result["calibration"])
    _json(
        partial / "measures.json",
        {r: {s: v["measures"] for s, v in b.items()} for r, b in results.items()},
    )
    _json(
        partial / "burden.json",
        {r: {s: v["burden"] for s, v in b.items()} for r, b in results.items()},
    )
    source_results = results[source_run]
    _json(
        partial / "utility_calibration.json",
        {s: v["utility_calibration"] for s, v in source_results.items()},
    )
    reliability, utility = calibration_tables(source_results)
    reliability.to_csv(partial / "reliability.csv", index=False)
    utility.to_csv(partial / "utility_calibration.csv", index=False)
    calibration_figures(partial, source_results)


def _write_cards(partial: Path, cards: Mapping[str, Any], setup: str) -> None:
    (partial / "cards").mkdir()
    for category, entry in cards.items():
        if isinstance(entry, dict) and "patient_id" in entry:
            _json(partial / "cards" / f"{category}.json", entry)
    patients = {
        c: (e or {}).get("patient_id")
        for c, e in cards.items()
        if c not in ("selection", "flip_searched")
    }
    _json(
        partial / "cards" / "selection.json",
        {
            "setup": setup,
            "selection": cards.get("selection"),
            "flip_searched": cards.get("flip_searched"),
            "patients": patients,
        },
    )


def main(
    argv: list[str] | None = None,
    *,
    root: Path = Path("."),
    load: Callable[[Mapping[str, Any]], DevData] = load_dev_tables,
    git_check: GitCheck = git_state,
) -> int:
    """Run M8-2 on dev. `root`, `load` (the dev tables of the source run's config) and
    `git_check` exist for tests."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    cfg = validate_m82_config(load_yaml(args.config))
    out_dir = Path(root) / RUNS_DIR / cfg["id"]
    if out_dir.exists():
        raise RunRefusedError(f"{out_dir} exists; never overwritten")
    runs = [cfg["source_run"], *cfg["reference_runs"]]
    for run in runs:
        meta = Path(root) / RUNS_DIR / run / "meta.json"
        if not meta.exists():
            raise FileNotFoundError(f"{meta} not found: not a finished run folder")
        if json.loads(meta.read_text(encoding="utf-8")).get("eval") == "test":
            raise RunRefusedError(f"{run} is a final run; M8-2 on dev reads dev runs only")
    source_dir = Path(root) / RUNS_DIR / cfg["source_run"]
    run_cfg, preprocessing = load_run(source_dir)
    if run_cfg["model"]["type"] != "lightgbm_regressor":
        raise ValueError("the source run must be a LightGBM run (TreeSHAP cards)")

    print(f"[m82] dev tables of {cfg['source_run']} ...", flush=True)
    dev = load(run_cfg)  # dev patients only
    constants = dev.settings.labels
    targets = utility_targets(dev.hours[[*KEYS, "SepsisLabel"]], constants)
    cleaned = clean(dev.hours, dev.settings.cleaning)
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    (partial / "config.yaml").write_text(args.config.read_text(encoding="utf-8"), encoding="utf-8")

    # 1. Calibration and burden per run and setup, written before any refit.
    results: dict[str, dict[str, Any]] = {}
    for run in runs:
        is_source = run == cfg["source_run"]
        results[run] = {}
        for setup in SETUPS:
            folder = Path(root) / RUNS_DIR / run / setup
            if not (folder / "predictions.parquet").exists():
                continue
            print(f"[m82] {run} {setup}: calibration and burden ...", flush=True)
            results[run][setup] = analyse_setup(
                pd.read_parquet(folder / "predictions.parquet"),
                json.loads((folder / "thresholds.json").read_text(encoding="utf-8")),
                dev.labels,
                dev.split,
                setup,
                constants,
                targets=targets,
                cleaned=cleaned,
                panels_config=dev.settings.panels,
                settings=cfg["bootstrap"],
                measures=list(
                    cfg["bootstrap"]["measures"] if is_source else cfg["reference_measures"]
                ),
                rank_measures=list(cfg["rank_measures"]),
                persistence=cfg["persistence"],
                utility_bins=int(cfg["utility_bins"]),
                calibrate=is_source,
            )
    _write_step1(partial, results, cfg["source_run"])

    # 2. Explanations of the source run's refits.
    features_config = with_blocks(dev.settings.features, list(dev.settings.blocks))
    hospital = dev.split.set_index("patient_id")["hospital"]
    checks: dict[str, Any] = {}
    cards: dict[str, Any] = {}
    for setup in SETUPS:
        source = results[cfg["source_run"]].get(setup)
        if source is None:
            continue
        thresholds = fit_thresholds(
            json.loads((source_dir / setup / "thresholds.json").read_text(encoding="utf-8"))
        )
        fits = source.get("calibration", {}).get("fits", [])
        maps = {f["outer_fold"]: (f["platt"]["a"], f["platt"]["b"]) for f in fits}
        for plan in plan_setup(dev.split, setup):
            print(f"[m82] refit {setup} fold {plan.outer_fold} ...", flush=True)
            refit = refit_plan(run_cfg, preprocessing, dev.tables, plan)
            check_against_run(refit, source_dir)
            fit = plan.outer_fold
            where = refit.keys["patient_id"].map(hospital).to_numpy()
            for h in sorted(set(where)):
                rows = np.flatnonzero(where == h)
                name = f"{setup}_{h}" if fit is None else f"mix_fold{fit}_{h}"
                checks[name] = explain_checks(
                    refit.model.booster,
                    refit.X_eval.iloc[rows].reset_index(drop=True),
                    refit.keys.iloc[rows].reset_index(drop=True),
                    refit.scores[rows],
                    thresholds[fit],
                    cfg["explain"],
                )
            if setup == cfg["demo"]["setup"]:
                print(f"[m82] demo cards ({setup}) ...", flush=True)
                stored = pd.read_parquet(source_dir / setup / "predictions.parquet")
                cards = _demo_cards(
                    refit,
                    stored[stored["kind"] == "scored"],
                    thresholds[fit],
                    maps.get(fit),
                    dev,
                    cfg,
                    features_config,
                )
    _json(partial / "explain_checks.json", checks)
    _write_cards(partial, cards, cfg["demo"]["setup"])
    sha, dirty = git_check()
    _json(
        partial / "meta.json",
        {
            "id": cfg["id"],
            "eval": "dev",
            "date": date.today().isoformat(),
            "sha": sha,
            "dirty": dirty,
            "source_run": cfg["source_run"],
            "reference_runs": cfg["reference_runs"],
            "dev_cache": dev.cache,
            "wall_seconds": round(time.perf_counter() - started, 1),
        },
    )
    partial.rename(out_dir)
    print(f"[m82] wrote {out_dir} in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
