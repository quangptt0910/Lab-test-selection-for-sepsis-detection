"""Record what a policy saw and did during a replay, for the bedside demo.

`RecordingPolicy(inner)` passes every `decide` call through to `inner` unchanged and keeps, per
patient-hour, only what the `Step` holds: the risk score and alarm, the panels requested, the
feature row at t, and the view at t (vitals, the latest revealed lab values and the rows they were
recorded at, `row_<lab>`). If `inner` has VoI models (`models[panel].voi(X)` and
`feature_columns`, the VoI policy), the per-panel VoI at t is kept too (`voi_<panel>`), so the app
can show why a panel was suggested. It never sees the record, the labels or the real ids.

The engine replaces patient ids by per-replay codes; `replay_codes` maps them back with the
engine's convention (sorted ids -> `p000000`, `p000001`, ...).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from sepsis.action.policy import Policy, Step
from sepsis.data.panels import PANEL_NAMES

KEYS = ["patient_id", "hour"]


def replay_codes(patient_ids: Iterable[str]) -> dict[str, str]:
    """Per-replay code -> real patient id, as `sepsis.replay.engine.replay` assigns them."""
    return {f"p{i:06d}": pid for i, pid in enumerate(sorted(set(patient_ids)))}


def requested_text(panels: Iterable[str]) -> str | None:
    """The requested panels in panel order, comma-joined; None for WAIT."""
    chosen = set(panels)
    text = ",".join(p for p in PANEL_NAMES if p in chosen)
    return text or None


class RecordingPolicy:
    """Wraps a policy: same answers, plus a record of every Step (module docstring)."""

    def __init__(self, inner: Policy) -> None:
        self.inner = inner
        self._parts: list[pd.DataFrame] = []

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def needs_record(self) -> bool:
        return bool(getattr(self.inner, "needs_record", False))

    @property
    def lookback_rows(self) -> Any:
        return getattr(self.inner, "lookback_rows", None)

    def bind(self, draws: pd.DataFrame) -> None:
        """Forwarded to AS_RECORDED and the reduction policies (the engine calls it once)."""
        self.inner.bind(draws)  # type: ignore[attr-defined]

    def _voi(self, features: pd.DataFrame) -> dict[str, Any]:
        models = getattr(self.inner, "models", None)
        columns = getattr(self.inner, "feature_columns", None)
        if not isinstance(models, Mapping) or columns is None:
            return {}
        X = features[list(columns)].reset_index(drop=True)
        return {f"voi_{p}": models[p].voi(X) for p in PANEL_NAMES if p in models}

    def decide(self, step: Step) -> Mapping[str, frozenset[str]]:
        answer = self.inner.decide(step)
        features = step.features.reset_index(drop=True)
        if features.empty:
            return answer
        values = step.view.values
        values = values[values["hour"] == step.t]
        lab_rows = step.view.lab_rows
        lab_rows = lab_rows[lab_rows["hour"] == step.t]
        extra = [c for c in values.columns if c not in features.columns]
        rows = lab_rows.drop(columns=["hour"]).set_index("patient_id").add_prefix("row_")
        part = (
            features.merge(values[[*KEYS, *extra]], on=KEYS, how="left", validate="1:1")
            .merge(rows, left_on="patient_id", right_index=True, how="left", validate="1:1")
            .assign(**self._voi(features))
        )
        ids = part["patient_id"]
        part["score"] = step.scores.reindex(ids).to_numpy(dtype=float)
        part["alarm"] = step.alarms.reindex(ids).to_numpy(dtype=int)
        part["requested"] = pd.Series(
            [requested_text(answer.get(pid, ())) for pid in ids], dtype=object
        )
        self._parts.append(part)
        return answer

    def table(self, real_of: Mapping[str, str]) -> pd.DataFrame:
        """Every recorded patient-hour, with the real ids (`real_of`: from `replay_codes`)."""
        if not self._parts:
            return pd.DataFrame(columns=[*KEYS, "score", "alarm", "requested"])
        out = pd.concat(self._parts, ignore_index=True)
        out["patient_id"] = out["patient_id"].map(real_of)
        if out["patient_id"].isna().any():
            raise ValueError("a recorded patient code has no real id")
        return out.sort_values(KEYS, kind="stable").reset_index(drop=True)
