"""The alarm card and the light lab card (M8-2, issue #98 D). Pure functions to JSON-ready dicts.

- **Contributions** are LightGBM's own TreeSHAP (`Booster.predict(X, pred_contrib=True)`,
  `tree_path_dependent`): one column per feature plus the bias, summing to the raw score. A
  missing value is explained as LightGBM sees it (its default branch).
- **Alarm card** at row t of one patient (any row; the driver uses alarm hours): raw score,
  frozen threshold, alarm (`score > threshold`), display probability (the fit's Platt map,
  ADR-0013), the top-k drivers by |contribution| with their values (a lab also shows its panel's
  `hours_since_<panel>` from the same row), and the change since row t - 1: score change and the
  top-k changed contributions. `ICULOS` is shown apart (its value, contribution and change), never
  among the physiological drivers.
- **Light lab card** at row t: per panel, the labs the view shows (value, recorded row, age in
  rows), and the **drop what-if**: for each panel with a revealed draw, the score at t had its
  latest revealed draw (one row, ADR-0012's *drop*: only that row's values of the panel hidden)
  never been drawn, and whether the alarm flips. It reads the cleaned record of rows <= t only
  (as the VoI inputs do, `sepsis.labels.voi_features`), through the same view and feature builder
  as training. No VoI model and no lambda.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from sepsis.data.columns import DEMOGRAPHICS, LABS, VITALS
from sepsis.data.view import evaluation_reveal_rows, validate_reveal_rows, view_table
from sepsis.features.builder import build_features

KEYS = ["patient_id", "hour"]
TIME_FEATURE = "ICULOS"  # shown apart from the physiology
BIAS = "bias"


def feature_kind(name: str) -> str:
    """`time` (ICULOS), `lab` (a raw lab), `lab_age` (`hours_since_<panel>`), `demographic`,
    `vital` (a vital, a feature built from one such as `HR_max_6`, or the shock index) or
    `clinical` (scores and ratios: PartialSOFA, SIRS, BUN/creatinine, ...)."""
    if name == TIME_FEATURE:
        return "time"
    if name in LABS:
        return "lab"
    if name.startswith("hours_since_"):
        return "lab_age"
    if name in DEMOGRAPHICS:
        return "demographic"
    if name in VITALS or name == "shock_index" or any(name.startswith(f"{v}_") for v in VITALS):
        return "vital"
    return "clinical"


def lab_panels(panels_config: Mapping[str, Any]) -> dict[str, str]:
    """{lab: its panel}."""
    return {lab: p for p, spec in panels_config["panels"].items() for lab in spec["labs"]}


def contributions(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    """TreeSHAP contributions of `model` (a LightGBM `Booster`) on `X`: one column per feature
    and `bias`; each row sums to the raw score."""
    values = np.asarray(model.predict(X, pred_contrib=True), dtype=float)
    return pd.DataFrame(values, columns=[*X.columns, BIAS], index=X.index)


def _number(x: Any) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def display_probability(score: float, platt: Sequence[float] | None) -> float | None:
    """sigmoid(a + b * score), or None without a map."""
    if platt is None:
        return None
    a, b = platt
    return float(expit(a + b * float(score)))


def _top(values: pd.Series, k: int) -> list[str]:
    """The k names of largest |value|, ties in column order; ICULOS left out."""
    values = values.drop(TIME_FEATURE, errors="ignore")
    order = np.argsort(-np.abs(values.to_numpy(dtype=float)), kind="stable")
    return [values.index[i] for i in order[:k]]


def _check_k(k: Any) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    return k


def alarm_card(
    model: Any,
    rows: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    threshold: float,
    platt: Sequence[float] | None,
    panels_config: Mapping[str, Any],
    k: int,
) -> dict[str, Any]:
    """The alarm card at the last row of `rows` (one patient's feature rows, `patient_id, hour`
    and `feature_columns`; the row before it, if given, must be row t - 1)."""
    k = _check_k(k)
    if rows["patient_id"].nunique() != 1:
        raise ValueError("an alarm card needs the rows of one patient")
    rows = rows.sort_values("hour").tail(2)
    hours = rows["hour"].to_numpy(dtype=int)
    if len(hours) == 2 and hours[1] != hours[0] + 1:
        raise ValueError("an alarm card needs row t and, optionally, row t - 1: consecutive rows")
    X = rows[list(feature_columns)]
    contrib = contributions(model, X)
    scores = np.asarray(model.predict(X), dtype=float)
    now, c_now, score = X.iloc[-1], contrib.iloc[-1], float(scores[-1])
    panel_of = lab_panels(panels_config)

    def driver(name: str) -> dict[str, Any]:
        out = {
            "feature": name,
            "kind": feature_kind(name),
            "value": _number(now[name]),
            "contribution": float(c_now[name]),
        }
        if name in panel_of:
            age = f"hours_since_{panel_of[name]}"
            out["panel"] = panel_of[name]
            out["hours_since_panel"] = _number(now[age]) if age in now.index else None
        return out

    physiology = c_now.drop(BIAS)
    card: dict[str, Any] = {
        "patient_id": str(rows["patient_id"].iloc[-1]),
        "hour": int(hours[-1]),
        "score": score,
        "threshold": float(threshold),
        "alarm": bool(score > threshold),
        "display_probability": display_probability(score, platt),
        "bias": float(c_now[BIAS]),
        "drivers": [driver(name) for name in _top(physiology, k)],
        "iculos": None,
        "change": None,
    }
    if TIME_FEATURE in physiology.index:
        card["iculos"] = {
            "value": _number(now[TIME_FEATURE]),
            "contribution": float(c_now[TIME_FEATURE]),
        }
    if len(hours) == 2:
        delta = (contrib.iloc[-1] - contrib.iloc[0]).drop(BIAS)
        card["change"] = {
            "previous_hour": int(hours[0]),
            "previous_score": float(scores[0]),
            "score_change": score - float(scores[0]),
            "drivers": [
                {
                    "feature": name,
                    "kind": feature_kind(name),
                    "previous_value": _number(X.iloc[0][name]),
                    "value": _number(now[name]),
                    "contribution_change": float(delta[name]),
                }
                for name in _top(delta, k)
            ],
            "iculos_contribution_change": (
                float(delta[TIME_FEATURE]) if TIME_FEATURE in delta.index else None
            ),
        }
    return card


# --- Light lab card -------------------------------------------------------------------------------


def _feature_row(
    record: pd.DataFrame,
    reveal: pd.DataFrame,
    t: int,
    features_config: Mapping[str, Any],
    panels_config: Mapping[str, Any],
) -> tuple[pd.DataFrame, Any]:
    validate_reveal_rows(record, reveal, panels_config)
    view = view_table(record, reveal)
    rows = build_features(view, features_config, panels_config=panels_config)
    return rows[rows["hour"] == t], view


def feature_row_at(
    record: pd.DataFrame,
    t: int,
    features_config: Mapping[str, Any],
    panels_config: Mapping[str, Any],
) -> pd.DataFrame:
    """One patient's feature row at row t, from its cleaned record's rows <= t revealed as
    recorded (the lab card's base row; equal to row t of the batch evaluation table)."""
    upto = record[record["hour"] <= int(t)].sort_values("hour").reset_index(drop=True)
    reveal = evaluation_reveal_rows(upto, panels_config)
    return _feature_row(upto, reveal, int(t), features_config, panels_config)[0]


def lab_card(
    model: Any,
    record: pd.DataFrame,
    t: int,
    *,
    feature_columns: Sequence[str],
    features_config: Mapping[str, Any],
    panels_config: Mapping[str, Any],
    threshold: float,
    platt: Sequence[float] | None,
) -> dict[str, Any]:
    """The light lab card at row t of one patient. `record`: the patient's cleaned record (rows
    after t are cut off first); `features_config` with the run's blocks enabled."""
    if record["patient_id"].nunique() != 1:
        raise ValueError("a lab card needs the record of one patient")
    t = int(t)
    upto = record[record["hour"] <= t].sort_values("hour").reset_index(drop=True)
    if upto.empty or int(upto["hour"].iloc[-1]) != t:
        raise ValueError(f"row {t} is not in the record")
    delay = int(panels_config["reveal_delay_rows"])
    reveal = evaluation_reveal_rows(upto, panels_config)
    row, view = _feature_row(upto, reveal, t, features_config, panels_config)

    def score_of(features: pd.DataFrame) -> float:
        return float(np.asarray(model.predict(features[list(feature_columns)]), dtype=float)[0])

    score = score_of(row)
    at_t = view.values["hour"] == t
    values, lab_rows = view.values[at_t].iloc[0], view.lab_rows[at_t].iloc[0]
    panels: dict[str, dict[str, dict[str, Any]]] = {}
    whatif = []
    for panel, spec in panels_config["panels"].items():
        labs = [lab for lab in spec["labs"] if lab in upto.columns]
        shown = {
            lab: {
                "value": float(values[lab]),
                "recorded_row": int(lab_rows[lab]),
                "age_rows": t - int(lab_rows[lab]),
            }
            for lab in labs
            if lab in values.index and pd.notna(values[lab])
        }
        if shown:
            panels[panel] = shown
        drawn = upto.loc[upto[labs].notna().any(axis=1) & (upto["hour"] + delay <= t), "hour"]
        if drawn.empty:
            continue
        r = int(drawn.max())
        dropped = reveal.copy()
        dropped.loc[dropped["hour"] == r, labs] = np.nan
        drop_score = score_of(_feature_row(upto, dropped, t, features_config, panels_config)[0])
        whatif.append(
            {
                "panel": panel,
                "draw_row": r,
                "score": drop_score,
                "score_change": drop_score - score,
                "display_probability": display_probability(drop_score, platt),
                "alarm": bool(drop_score > threshold),
                "flips": bool((drop_score > threshold) != (score > threshold)),
            }
        )
    return {
        "patient_id": str(upto["patient_id"].iloc[0]),
        "hour": t,
        "score": score,
        "threshold": float(threshold),
        "alarm": bool(score > threshold),
        "display_probability": display_probability(score, platt),
        "panels": panels,
        "drop_what_if": whatif,
    }
