"""The stability target of STABLE (M9-1 Tier 2, ADR-0014). A label, never a feature.

A draw (patient, row t, panel P; AS_RECORDED's definition: the cleaned record has a value of one of
P's labs at t) is *stable* iff every lab of P recorded at t has an earlier recorded value of that
lab and |x_t - x_prev| <= max(abs_tol_lab, relative_tol x |x_prev|). A first draw is never stable.
It reads the whole record of rows <= t, so it is a target, built for training and evaluation only.

The tolerances are in `configs/stability.yaml` (`stable`, project_assumption), fixed from clinical
sense, never fitted on data. Pure functions; the config is read at the edges.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sepsis.data.columns import LABS
from sepsis.data.panels import PANEL_NAMES

TOLERANCE_KEYS = {"relative_tol", "abs_tol", "provenance"}
PROVENANCES = ("project_assumption", "external_spec", "guideline_statement", "guideline_remark")
STABLE_COLUMNS = ["patient_id", "t", "panel", "stable"]


@dataclass(frozen=True)
class StabilityTolerances:
    """The stability rule's tolerances: `relative` (a share of |x_prev|) and one `absolute`
    tolerance per lab, in the record's units."""

    relative: float
    absolute: Mapping[str, float]


def _number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and np.isfinite(value)


def load_stability_tolerances(raw: Any) -> StabilityTolerances:
    """The `stable` block of `configs/stability.yaml`, checked: a relative tolerance >= 0, an
    absolute tolerance >= 0 for exactly the 26 labs, and a provenance."""
    if not isinstance(raw, Mapping) or set(raw) != TOLERANCE_KEYS:
        raise ValueError(f"the stability tolerances need exactly the keys {sorted(TOLERANCE_KEYS)}")
    rel = raw["relative_tol"]
    if not _number(rel) or rel < 0:
        raise ValueError(f"relative_tol must be a number >= 0, got {rel!r}")
    if raw["provenance"] not in PROVENANCES:
        raise ValueError(f"provenance must be one of {PROVENANCES}, got {raw['provenance']!r}")
    absolute = raw["abs_tol"]
    if not isinstance(absolute, Mapping) or set(absolute) != set(LABS):
        missing = sorted(set(LABS) - set(absolute or {}))
        extra = sorted(set(absolute or {}) - set(LABS))
        raise ValueError(f"abs_tol must name every lab once: missing {missing}, unknown {extra}")
    for lab, value in absolute.items():
        if not _number(value) or value < 0:
            raise ValueError(f"abs_tol {lab} must be a number >= 0, got {value!r}")
    return StabilityTolerances(float(rel), {lab: float(v) for lab, v in absolute.items()})


def within_tolerance(
    now: pd.DataFrame, prev: pd.DataFrame, labs: Sequence[str], tol: StabilityTolerances
) -> np.ndarray:
    """Per row: True iff at least one of `labs` has a value in `now` and every such value has a
    value in `prev` within max(abs_tol, relative x |prev|). `now` and `prev` are row-aligned.
    The previous values may be the last recorded (the target) or the last shown (replay)."""
    n = len(now)
    any_recorded = np.zeros(n, dtype=bool)
    ok = np.ones(n, dtype=bool)
    for lab in labs:
        x = now[lab].to_numpy(dtype=float)
        p = prev[lab].to_numpy(dtype=float)
        recorded = ~np.isnan(x)
        limit = np.maximum(tol.absolute[lab], tol.relative * np.abs(p))
        with np.errstate(invalid="ignore"):
            close = ~np.isnan(p) & (np.abs(x - p) <= limit)
        ok &= ~recorded | close
        any_recorded |= recorded
    return any_recorded & ok


def previous_recorded(record: pd.DataFrame, labs: Sequence[str]) -> pd.DataFrame:
    """Per row and lab, the patient's latest value recorded at an earlier row (NaN if none).
    `record` must be sorted by patient and hour."""
    filled = record.groupby("patient_id", sort=False)[list(labs)].ffill()
    return filled.groupby(record["patient_id"], sort=False).shift(1)


def stable_draws(
    record: pd.DataFrame, panels_config: Mapping[str, Any], tol: StabilityTolerances
) -> pd.DataFrame:
    """`patient_id, t, panel, stable` for every draw of the cleaned `record` (`patient_id, hour`
    and lab columns), sorted by patient, row and panel order. Pure."""
    record = record.sort_values(["patient_id", "hour"], kind="stable").reset_index(drop=True)
    parts = []
    for panel in PANEL_NAMES:
        labs = [lab for lab in panels_config["panels"][panel]["labs"] if lab in record.columns]
        if not labs:
            continue
        drawn = record[labs].notna().any(axis=1).to_numpy()
        if not drawn.any():
            continue
        prev = previous_recorded(record, labs)
        stable = within_tolerance(record.loc[drawn, labs], prev.loc[drawn, labs], labs, tol)
        parts.append(
            pd.DataFrame(
                {
                    "patient_id": record.loc[drawn, "patient_id"].to_numpy(),
                    "t": record.loc[drawn, "hour"].to_numpy(dtype=int),
                    "panel": panel,
                    "stable": stable,
                }
            )
        )
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in STABLE_COLUMNS})
    table = pd.concat(parts, ignore_index=True)
    order = table["panel"].map({p: i for i, p in enumerate(PANEL_NAMES)})
    table = table.assign(_order=order).sort_values(["patient_id", "t", "_order"], kind="stable")
    return table.drop(columns="_order").reset_index(drop=True)[STABLE_COLUMNS]
