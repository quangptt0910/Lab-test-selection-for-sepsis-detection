"""Pure display helpers of the bedside demo: risk bands, trend arrows, the ward list, names.

No NiceGUI here, so the export and the tests can use it. The thresholds and margins come from
`configs/demo.yaml` (through the demo folder's `meta.json`); the names below are display text.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

HIGH, MEDIUM, LOW = "HIGH", "MEDIUM", "LOW"
IN_ICU, DISCHARGED = "in_icu", "discharged"
UP, DOWN, FLAT = "up", "down", "flat"


def risk_band(score: float, *, threshold: float, medium_margin: float) -> str:
    """HIGH exactly when the alarm fires (score > threshold, strictly); MEDIUM when the score is
    above threshold - medium_margin; else LOW."""
    if score > threshold:
        return HIGH
    if score > threshold - medium_margin:
        return MEDIUM
    return LOW


def risk_index(score: float, *, threshold: float, half_range: float) -> float:
    """A 0-100 display bar: 50 at the threshold, 0 / 100 at threshold -/+ half_range (clipped)."""
    value = 50.0 + 50.0 * (float(score) - threshold) / half_range
    return float(np.clip(value, 0.0, 100.0))


def trend(history: Sequence[float], *, rows: int, min_change: float) -> str:
    """`up` / `down` when the last score differs from the one `rows` rows earlier by more than
    `min_change`, else `flat` (also without enough history)."""
    if len(history) <= rows:
        return FLAT
    change = float(history[-1]) - float(history[-1 - rows])
    if change > min_change:
        return UP
    if change < -min_change:
        return DOWN
    return FLAT


def bed_state(*, last_hour: int, t: int) -> str:
    """`discharged` once the ICU hour t is past the patient's last recorded row."""
    return DISCHARGED if t > last_hour else IN_ICU


# --- Readable feature names (display text) --------------------------------------------------------

VITAL_NAMES = {
    "HR": "heart rate",
    "O2Sat": "oxygen saturation",
    "Temp": "temperature",
    "SBP": "systolic BP",
    "MAP": "MAP",
    "DBP": "diastolic BP",
    "Resp": "respiratory rate",
}
NAMES = {
    "ICULOS": "Hours in ICU",
    "HospAdmTime": "Hospital-to-ICU time (h, negative = before ICU)",
    "Age": "Age",
    "Gender": "Sex",
    "Unit1": "Medical ICU",
    "Unit2": "Surgical ICU",
    "HR": "Heart rate",
    "O2Sat": "Oxygen saturation",
    "Temp": "Temperature",
    "SBP": "Systolic BP",
    "MAP": "Mean arterial pressure",
    "Resp": "Respiratory rate",
    "shock_index": "Shock index (HR / SBP)",
    "bun_cr": "BUN / creatinine ratio",
    "partial_sofa": "Organ failure score (partial SOFA)",
    "partial_sofa_delta_24": "Change in organ failure score, 24 h",
    "sirs_count": "SIRS criteria met",
    "Bilirubin_total": "Bilirubin (total)",
    "Bilirubin_direct": "Bilirubin (direct)",
    "Alkalinephos": "Alkaline phosphatase",
    "TroponinI": "Troponin I",
    "BaseExcess": "Base excess",
}
_WINDOW = re.compile(r"^(?P<vital>[A-Za-z0-9]+)_(?P<kind>max|min)_(?P<rows>\d+)$")


def friendly_name(column: str) -> str:
    """A feature column in words (`MAP_min_6` -> `Lowest MAP, last 6 h`); unknown ones as is."""
    if column in NAMES:
        return NAMES[column]
    match = _WINDOW.match(column)
    if match and match["vital"] in VITAL_NAMES:
        word = "Highest" if match["kind"] == "max" else "Lowest"
        return f"{word} {VITAL_NAMES[match['vital']]}, last {match['rows']} h"
    if column.startswith("hours_since_"):
        return f"Hours since last {column.removeprefix('hours_since_').lower()}"
    return column


# --- The ward list --------------------------------------------------------------------------------


def ward_rows(
    hours: pd.DataFrame,
    *,
    t: int,
    threshold: float,
    medium_margin: float,
    trend_rows: int,
    min_change: float,
) -> pd.DataFrame:
    """One row per bed at ICU hour t (`hours`: one policy's `bed, hour, score, alarm, requested`):
    `bed, state, hours_in_icu, score, alarm, band, trend, suggestion`, sorted with alarms first,
    then by score (highest first), discharged beds last, ties by bed name.

    A discharged bed shows how long it stayed, and no score, alarm or suggestion."""
    out = []
    for bed, part in hours.groupby("bed", sort=True):
        part = part.sort_values("hour")
        last = int(part["hour"].max())
        state = bed_state(last_hour=last, t=t)
        if state == DISCHARGED:
            out.append((bed, state, last + 1, np.nan, 0, None, FLAT, None))
            continue
        seen = part[part["hour"] <= t]
        now = seen.iloc[-1]
        score = float(now["score"])
        requested = now["requested"]
        out.append(
            (
                bed,
                state,
                int(now["hour"]) + 1,
                score,
                int(now["alarm"]),
                risk_band(score, threshold=threshold, medium_margin=medium_margin),
                trend(seen["score"].tolist(), rows=trend_rows, min_change=min_change),
                requested if isinstance(requested, str) and requested else None,
            )
        )
    names = ["bed", "state", "hours_in_icu", "score", "alarm", "band", "trend", "suggestion"]
    table = pd.DataFrame(out, columns=names)
    for text in ("band", "suggestion"):  # None stays None (not NaN) for the display
        table[text] = pd.Series([row[names.index(text)] for row in out], dtype=object)
    table["_gone"] = table["state"].eq(DISCHARGED)
    table["_key"] = table["score"].fillna(-np.inf)
    table = table.sort_values(
        ["_gone", "alarm", "_key", "bed"], ascending=[True, False, False, True], kind="stable"
    )
    return table.drop(columns=["_gone", "_key"]).reset_index(drop=True)


# --- The patient screen ---------------------------------------------------------------------------


def _shown(value: Any) -> bool:
    return value is not None and not (isinstance(value, float) and np.isnan(value))


def panel_rows(
    history: pd.DataFrame, *, t: int, panels: Mapping[str, Sequence[str]]
) -> list[dict[str, Any]]:
    """Per panel at ICU hour t, from one bed's rows (`hour`, labs, `row_<lab>`, `status_<panel>`):
    `labs`, the revealed values as `(lab, value, hours since it was recorded)`, and
    `last_request`, `(row, status)` of the latest request at or before t (None if never).
    Rows after t are never read."""
    seen = history[history["hour"] <= t].sort_values("hour")
    now = seen.iloc[-1] if len(seen) else None
    out = []
    for panel, labs in panels.items():
        shown = []
        for lab in labs:
            if now is None or lab not in seen.columns:
                continue
            value, row = now[lab], now.get(f"row_{lab}", np.nan)
            if _shown(value) and _shown(row):
                # Age at the bed's latest row: frozen at discharge, t while in the ICU.
                shown.append((lab, float(value), int(int(now["hour"]) - row)))
        status = f"status_{panel}"
        asked = seen[seen[status].map(_shown)] if status in seen.columns else seen.iloc[:0]
        last = None
        if len(asked):
            final = asked.iloc[-1]
            last = (int(final["hour"]), str(final[status]))
        out.append({"panel": panel, "labs": shown, "last_request": last})
    return out


def onset_window(onset_hour: float, *, dt_early: float, dt_late: float) -> tuple[float, float]:
    """The rows the official utility rewards an alarm in: onset + dt_early ... onset + dt_late."""
    return (onset_hour + dt_early, onset_hour + dt_late)


def voi_bars(
    row: pd.Series, *, lam: float, costs: Mapping[str, float]
) -> list[tuple[str, float, float, bool]]:
    """Per panel (cost order): `(panel, VoI, price = lam * cost, VoI > price)`."""
    out = []
    for panel, cost in costs.items():
        value = float(row.get(f"voi_{panel}", np.nan))
        price = lam * float(cost)
        out.append((panel, value, price, bool(value > price)))
    return out


def vital_axis(
    values: Sequence[float], *, low: float | None, high: float | None, pad_share: float
) -> tuple[float, float] | None:
    """The y-axis (min, max) of a vital chart: spans the finite values and the normal range's
    bounds, padded by `pad_share` of that span on each side. None when there is nothing to show."""
    points = [float(v) for v in values if v is not None and np.isfinite(v)]
    points += [float(b) for b in (low, high) if b is not None]
    if not points:
        return None
    lo, hi = min(points), max(points)
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    pad = pad_share * span
    return (round(lo - pad, 6), round(hi + pad, 6))
