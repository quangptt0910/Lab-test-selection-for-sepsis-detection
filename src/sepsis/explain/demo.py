"""Demo patients for the example cards (M8-2): picked by fixed rules from a dev setup's scored
alarms, never by hand. Evaluation only (it reads the labels). The rules are named in the config
(`configs/m82_dev.yaml`, `demo.selection`) and must equal `RULES`:

- `early_catch` / `largest_lead`: the detected septic patient (first alarm with dt >= dt_early has
  dt <= dt_late) with the largest lead (-dt of that alarm); card at that alarm.
- `miss` / `highest_max_score`: the septic patient not detected with the highest score over its
  scored hours (dt <= dt_late; the closest miss); card at that row (its first, if tied).
- `false_alarm` / `most_alarm_hours`: the non-septic patient with the most alarm hours; card at
  its first alarm.
- `drop_flip` / `first_by_id`: the first alarmed patient by id, at its first alarm, whose lab card
  has a drop what-if that flips the alarm (searched by the driver over `flip_candidates`).
Ties go to the lowest patient id. A category with no patient is None.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from sepsis.eval.scorer import align
from sepsis.labels.onset import t_sepsis
from sepsis.labels.utility import UtilityConstants

RULES = {
    "early_catch": "largest_lead",
    "miss": "highest_max_score",
    "false_alarm": "most_alarm_hours",
    "drop_flip": "first_by_id",
}
KEYS = ["patient_id", "hour"]


def check_rules(rules: Mapping[str, str]) -> None:
    """Raise `ValueError` unless `rules` names exactly the supported rule of each category."""
    if dict(rules) != RULES:
        raise ValueError(f"demo selection rules must be {RULES}, got {dict(rules)}")


def _pick(table: pd.DataFrame, by: str) -> dict[str, Any] | None:
    """The row with the largest `by`, ties to the lowest patient id."""
    if table.empty:
        return None
    row = table.sort_values([by, "patient_id"], ascending=[False, True], kind="stable").iloc[0]
    return {"patient_id": str(row["patient_id"]), "hour": int(row["hour"])}


def select_demo_patients(
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    constants: UtilityConstants,
    rules: Mapping[str, str],
) -> dict[str, dict[str, Any] | None]:
    """{category: {patient_id, hour of the card}} for early_catch, miss and false_alarm.
    `predictions`: `patient_id, hour, score, alarm` of one setup's scored patients."""
    check_rules(rules)
    merged = align(labels, predictions, ["score", "alarm"])
    onset = merged.groupby("patient_id", sort=False)["SepsisLabel"].transform(
        lambda s: t_sepsis(s.to_numpy())
    )
    merged = merged.assign(dt=merged["hour"] - onset)
    septic = merged.groupby("patient_id")["SepsisLabel"].transform("max") == 1
    reach = merged[septic & (merged["alarm"] == 1) & (merged["dt"] >= constants.dt_early)]
    first = reach.sort_values(KEYS).groupby("patient_id").head(1)
    detected = first[first["dt"] <= constants.dt_late].assign(lead=lambda d: -d["dt"])
    missed = merged[
        septic
        & ~merged["patient_id"].isin(set(detected["patient_id"]))
        & (merged["dt"] <= constants.dt_late)
    ]
    highest = missed.sort_values(["score", "hour"], ascending=[False, True], kind="stable")
    highest = highest.groupby("patient_id").head(1)
    healthy = merged[~septic & (merged["alarm"] == 1)].sort_values(KEYS)
    counts = healthy.groupby("patient_id").agg(hour=("hour", "first"), hours=("alarm", "size"))
    return {
        "early_catch": _pick(detected, "lead"),
        "miss": _pick(highest, "score"),
        "false_alarm": _pick(counts.reset_index(), "hours"),
    }


def flip_candidates(predictions: pd.DataFrame, *, limit: int) -> list[dict[str, Any]]:
    """The first `limit` alarmed patients by id, each at its first alarm row."""
    alarms = predictions[predictions["alarm"] == 1].sort_values(KEYS)
    first = alarms.groupby("patient_id", sort=True).head(1).head(limit)
    return [
        {"patient_id": str(p), "hour": int(h)}
        for p, h in zip(first["patient_id"], first["hour"], strict=True)
    ]
