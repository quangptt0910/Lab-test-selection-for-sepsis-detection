"""Never-skip rules (M9-1, ADR-0014 §4): when should a drawn panel not have been skipped?

The rules live in `rules/never_skip.yaml` (ADR-0003's format and location). They are measured,
not enforced: `sepsis.replay.clinical` counts the skipped draws a rule protects. Each rule reads
only what the replay showed at or before the draw's row t, given as one row per draw:

- `hour`: the draw's row t;
- `first_alarm`: the patient's first alarm row if it is at or before t, else NaN;
- `<lab>` and `<lab>_row`: the latest value of the lab the view shows at t and the row it was
  recorded (NaN if nothing is shown).

A table with a recorded row or a first alarm after t is refused (it would read the future).
Pure: no I/O besides `load_never_skip_rules`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sepsis.data.panels import PANEL_NAMES
from sepsis.features.clinical import sofa_score

NEVER_SKIP_RULES = Path(__file__).parent / "rules" / "never_skip.yaml"
PROVENANCE = ("guideline_statement", "guideline_remark", "external_spec", "project_assumption")
CONDITIONS = ("alarm_onset", "shown_value", "shown_sofa_point")
OPS = {
    ">": np.greater,
    ">=": np.greater_equal,
    "<": np.less,
    "<=": np.less_equal,
}


def load_never_skip_rules(path: Path = NEVER_SKIP_RULES) -> list[dict[str, Any]]:
    """The rules of `path`, unchecked against a SOFA config (`check_rules` does that)."""
    rules = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rules, list):
        raise ValueError(f"{path}: the never-skip rules must be a list")
    return rules


def _window(condition: Mapping[str, Any], rule_id: str) -> tuple[int, int]:
    w = condition.get("window_rows")
    ok = (
        isinstance(w, list)
        and len(w) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in w)
        and 0 <= w[0] <= w[1]
    )
    if not ok:
        raise ValueError(f"{rule_id}: window_rows must be [lo, hi] rows with 0 <= lo <= hi")
    return int(w[0]), int(w[1])


def check_rules(rules: Sequence[Mapping[str, Any]], sofa: Mapping[str, Any]) -> None:
    """Refuse a rule without an id, source, known provenance, known condition or a panel."""
    seen: set[str] = set()
    for rule in rules:
        rule_id = rule.get("rule_id")
        if not isinstance(rule_id, str) or not rule_id or rule_id in seen:
            raise ValueError(f"every rule needs its own rule_id, got {rule_id!r}")
        seen.add(rule_id)
        if rule.get("provenance") not in PROVENANCE:
            raise ValueError(f"{rule_id}: provenance must be one of {PROVENANCE}")
        source = rule.get("source")
        if not isinstance(source, Mapping) or "title" not in source or "quote" not in source:
            raise ValueError(f"{rule_id}: source needs a title and a quote (null if none)")
        if rule["provenance"] == "guideline_statement" and not source["quote"]:
            raise ValueError(f"{rule_id}: a guideline_statement rule needs its quote")
        action = rule.get("action")
        if not isinstance(action, Mapping) or action.get("panel") not in PANEL_NAMES:
            raise ValueError(f"{rule_id}: action.panel must be one of {list(PANEL_NAMES)}")
        condition = rule.get("condition")
        if not isinstance(condition, Mapping) or condition.get("type") not in CONDITIONS:
            raise ValueError(f"{rule_id}: condition.type must be one of {CONDITIONS}")
        kind = condition["type"]
        if kind in ("alarm_onset", "shown_value"):
            _window(condition, rule_id)
        if kind == "shown_value" and (
            condition.get("op") not in OPS
            or not isinstance(condition.get("value"), int | float)
            or not isinstance(condition.get("lab"), str)
        ):
            raise ValueError(f"{rule_id}: shown_value needs lab, op ({list(OPS)}) and value")
        if kind == "shown_sofa_point" and (
            condition.get("component") not in sofa
            or not isinstance(condition.get("min_points"), int)
        ):
            raise ValueError(f"{rule_id}: shown_sofa_point needs a SOFA component and min_points")


def _no_future(table: pd.DataFrame, column: str) -> None:
    later = table[column].to_numpy(dtype=float) > table["hour"].to_numpy(dtype=float)
    if later.any():
        raise ValueError(f"{column} after the draw's row t: a rule may read only rows <= t")


def rule_fires(rule: Mapping[str, Any], table: pd.DataFrame, sofa: Mapping[str, Any]) -> np.ndarray:
    """Does `rule` fire at each row of `table` (one draw per row, the module's columns)?"""
    condition = rule["condition"]
    kind = condition["type"]
    t = table["hour"].to_numpy(dtype=float)
    if kind == "alarm_onset":
        _no_future(table, "first_alarm")
        lo, hi = _window(condition, rule["rule_id"])
        since = t - table["first_alarm"].to_numpy(dtype=float)
        return np.asarray((since >= lo) & (since <= hi))  # NaN (no alarm yet) never fires
    if kind == "shown_value":
        lab = condition["lab"]
        _no_future(table, f"{lab}_row")
        lo, hi = _window(condition, rule["rule_id"])
        value = table[lab].to_numpy(dtype=float)
        since = t - table[f"{lab}_row"].to_numpy(dtype=float)
        meets = OPS[condition["op"]](value, float(condition["value"]))
        return np.asarray(meets & (since >= lo) & (since <= hi))
    if kind == "shown_sofa_point":
        spec = sofa[condition["component"]]
        _no_future(table, f"{spec['column']}_row")
        points = sofa_score(table[spec["column"]], spec).to_numpy(dtype=float)
        return np.asarray(points >= int(condition["min_points"]))  # NaN: nothing shown
    raise ValueError(f"{rule['rule_id']}: unknown condition type {kind!r}")


def protected_panels(
    rules: Sequence[Mapping[str, Any]], table: pd.DataFrame, sofa: Mapping[str, Any]
) -> pd.DataFrame:
    """Per row of `table` and panel named by a rule: does at least one rule protect it?"""
    check_rules(rules, sofa)
    out: dict[str, np.ndarray] = {}
    for rule in rules:
        panel = rule["action"]["panel"]
        fired = rule_fires(rule, table, sofa)
        out[panel] = out.get(panel, np.zeros(len(table), dtype=bool)) | fired
    return pd.DataFrame(out, index=table.index)


def rule_labs(rules: Sequence[Mapping[str, Any]], sofa: Mapping[str, Any]) -> list[str]:
    """The labs whose shown value the rules read (for building their table)."""
    labs = []
    for rule in rules:
        condition = rule["condition"]
        if condition["type"] == "shown_value":
            labs.append(condition["lab"])
        elif condition["type"] == "shown_sofa_point":
            labs.append(sofa[condition["component"]]["column"])
    return sorted(set(labs))
