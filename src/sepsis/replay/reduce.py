"""Reduction policies (M6-3, ADR-0012): keep or drop each draw the clinicians made.

Each policy sees where the clinicians drew a panel (panel P at row t iff the record has a value of
one of P's labs there, AS_RECORDED's definition) and decides, per drawn panel, keep (request it) or
drop (never request it). It reads the record through `bind`, like AS_RECORDED, so it lives here and
not in `sepsis.action` (whose import guard allows only the view). The draws only say *where* to
decide: their values are never an input of any model.

Every policy sets `lookback_rows = 1`: a request at t reveals only row t (from t + 1), so a kept
draw shows exactly as recorded and a dropped draw never joins the view, not even through a later
request of the same panel. That is the definition of keep and drop (ADR-0012), not a tunable.

- KEEP_ALL keeps every draw: it reveals exactly what AS_RECORDED reveals (a hard check).
- RANDOM_DROP drops each draw with probability q, from `rng([seed, crc32(code), t, panel index])`:
  the baseline at the same drop share, independent of everything else in the record.
- REDUCE keeps a drawn panel P iff VoI_P(x_t) > lambda x cost_P, with the VoI models fitted on the
  draw targets of the training side (`sepsis.replay.voi_fit`) and x_t the Step's feature row.
- BAND_SKIP (M9-1, ADR-0014) keeps every panel drawn at row t iff |score_t - threshold| <= delta,
  else none: the fit's frozen threshold and a delta from the training side's out-of-fold scores.
  With `side="low"` it keeps them iff threshold - score_t <= delta: only draws clearly below the
  threshold are skipped, never those of an alarmed or near-alarm patient.
- STABLE (M9-1 Tier 2, ADR-0014) skips each drawn panel P on its own iff P_P(stable | x_t) > cut
  (strict, so ties and a NaN keep), with per-panel stability classifiers and one cut per fit from
  the training side (`sepsis.replay.stability_fit`). STABLE_BAND skips a drawn panel only if it is
  that stable AND its row is outside BAND_SKIP's band (same `side` and delta rule).
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd

from sepsis.action.policy import Step
from sepsis.data.panels import PANEL_NAMES
from sepsis.replay.baselines import drawn_panels


class VoiModel(Protocol):
    def voi(self, X: pd.DataFrame) -> np.ndarray: ...


class StabilityModel(Protocol):
    def p_stable(self, X: pd.DataFrame) -> np.ndarray: ...


def kept_panels(
    drawn: frozenset[str], voi: Mapping[str, float], lam: float, costs: Mapping[str, float]
) -> frozenset[str]:
    """The drawn panels whose VoI is strictly above lam x cost; a NaN VoI is dropped. Pure."""
    missing = sorted(drawn - set(voi))
    if missing:
        raise ValueError(f"no VoI for the drawn panels {missing}")
    return frozenset(p for p in drawn if float(voi[p]) > lam * float(costs[p]))


def drop_draw_u(seed: int, code: str, t: int, panel: str) -> float:
    """The uniform number of one draw (patient code, row, panel) under `seed`: dropped iff < q."""
    key = [int(seed), zlib.crc32(str(code).encode()), int(t), PANEL_NAMES.index(panel)]
    return float(np.random.default_rng(key).random())


class _DrawPolicy:
    """Decides only at the clinicians' draws, which it gets once through `bind`."""

    name = "DRAWS"
    needs_record = True
    # A kept draw reveals only its own row: a definition, not a config value (ADR-0012 §2).
    lookback_rows = 1

    def __init__(self, panels_config: Mapping[str, Any]) -> None:
        self.panels_config = panels_config
        self._drawn: dict[tuple[str, int], frozenset[str]] | None = None

    def bind(self, draws: pd.DataFrame) -> None:
        """`draws`: `patient_id, hour` and the lab columns of the cleaned record."""
        self._drawn = drawn_panels(draws, self.panels_config)

    def decide(self, step: Step) -> dict[str, frozenset[str]]:
        if self._drawn is None:
            raise RuntimeError(f"{self.name} needs bind(draws) before the first hour")
        drawn = {}
        for pid in step.scores.index:
            panels = self._drawn.get((pid, step.t))
            if panels:
                drawn[pid] = panels
        kept = self.keep(step, drawn) if drawn else {}
        return {pid: panels for pid, panels in kept.items() if panels}

    def keep(self, step: Step, drawn: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
        raise NotImplementedError


class KeepAllPolicy(_DrawPolicy):
    """Keeps every draw: the clinicians' ordering through the look-back of 1."""

    name = "KEEP_ALL"

    def keep(self, step: Step, drawn: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
        return drawn


class RandomDropPolicy(_DrawPolicy):
    """Drops each draw with probability `q` (the drop share), seeded per draw."""

    name = "RANDOM_DROP"

    def __init__(self, q: float, seed: int, panels_config: Mapping[str, Any]) -> None:
        if isinstance(q, bool) or not isinstance(q, int | float) or not 0 <= q <= 1:
            raise ValueError(f"the drop share must be a number in [0, 1], got {q!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        super().__init__(panels_config)
        self.q, self.seed = float(q), seed

    def keep(self, step: Step, drawn: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
        return {
            pid: frozenset(p for p in panels if drop_draw_u(self.seed, pid, step.t, p) >= self.q)
            for pid, panels in drawn.items()
        }


BAND_SIDES = ("both", "low")


def band_distance(scores: Any, threshold: float, side: str) -> Any:
    """BAND_SKIP's distance of a score from the threshold: |score - threshold| (`both`) or the
    signed threshold - score (`low`, below 0 above the threshold). Skipped iff above δ."""
    if side == "both":
        return abs(scores - threshold)
    if side == "low":
        return threshold - scores
    raise ValueError(f"the band side must be one of {BAND_SIDES}, got {side!r}")


class BandSkipPolicy(_DrawPolicy):
    """Keeps every panel drawn at row t iff the risk is near the frozen threshold, else none.

    Keep iff |score_t - threshold| <= delta (ties kept, so a score exactly at the threshold is
    always kept). The decision is per patient-hour: all drawn panels together (ADR-0014). `delta`
    is fitted per fit on the training side (`sepsis.replay.voi_fit.delta_for_skip_share`); an
    infinite band keeps every draw, like KEEP_ALL.

    `side="low"` (one-sided): keep iff threshold - score_t <= delta, so every draw at or above
    threshold - delta is kept and only clearly low-risk draws are skipped (`BAND_SIDES`)."""

    name = "BAND_SKIP"

    def __init__(
        self,
        threshold: float,
        delta: float,
        panels_config: Mapping[str, Any],
        side: str = "both",
    ) -> None:
        if side not in BAND_SIDES:
            raise ValueError(f"the band side must be one of {BAND_SIDES}, got {side!r}")
        if isinstance(threshold, bool) or not np.isfinite(threshold):
            raise ValueError(f"the threshold must be a finite number, got {threshold!r}")
        if isinstance(delta, bool) or np.isnan(delta) or delta < 0:
            raise ValueError(f"the band delta must be a number >= 0, got {delta!r}")
        super().__init__(panels_config)
        self.threshold, self.delta, self.side = float(threshold), float(delta), side

    def keep(self, step: Step, drawn: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
        scores = step.scores.loc[list(drawn)].astype(float)
        if scores.isna().any():
            raise ValueError(f"no risk score at a draw row: {list(scores[scores.isna()].index)}")
        inside = band_distance(scores, self.threshold, self.side) <= self.delta
        return {pid: panels for pid, panels in drawn.items() if inside[pid]}


class ReducePolicy(_DrawPolicy):
    """Keeps a drawn panel iff its VoI at the Step's feature row pays for its cost."""

    name = "REDUCE"

    def __init__(
        self,
        models: Mapping[str, VoiModel],
        *,
        lam: float,
        costs: Mapping[str, float],
        feature_columns: Sequence[str],
        panels_config: Mapping[str, Any],
    ) -> None:
        if set(models) != set(PANEL_NAMES) or set(costs) != set(PANEL_NAMES):
            raise ValueError(f"models and costs must name exactly the panels {list(PANEL_NAMES)}")
        super().__init__(panels_config)
        self.models = dict(models)
        self.lam = float(lam)  # may be below 0: the quantile is never clipped (ADR-0012)
        self.costs = {p: float(costs[p]) for p in PANEL_NAMES}
        self.feature_columns = list(feature_columns)

    def keep(self, step: Step, drawn: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
        rows = step.features.set_index("patient_id")
        voi: dict[str, dict[str, float]] = {pid: {} for pid in drawn}
        for panel in PANEL_NAMES:
            pids = [pid for pid, panels in drawn.items() if panel in panels]
            if not pids:
                continue
            X = rows.loc[pids, self.feature_columns].reset_index(drop=True)
            for pid, value in zip(pids, self.models[panel].voi(X), strict=True):
                voi[pid][panel] = float(value)
        return {
            pid: kept_panels(panels, voi[pid], self.lam, self.costs)
            for pid, panels in drawn.items()
        }


class StablePolicy(_DrawPolicy):
    """Skips a drawn panel P iff its P_P(stable) at the Step's feature row is above the cut.

    Each drawn panel on its own; strict, so a probability at the cut (or NaN) keeps the draw. The
    cut is one per fit, across panels (`sepsis.replay.stability_fit.cut_for_skip_share`)."""

    name = "STABLE"

    def __init__(
        self,
        models: Mapping[str, StabilityModel],
        *,
        cut: float,
        feature_columns: Sequence[str],
        panels_config: Mapping[str, Any],
    ) -> None:
        if set(models) != set(PANEL_NAMES):
            raise ValueError(f"models must name exactly the panels {list(PANEL_NAMES)}")
        if isinstance(cut, bool) or not isinstance(cut, int | float) or np.isnan(cut):
            raise ValueError(f"the cut must be a number, got {cut!r}")
        super().__init__(panels_config)
        self.models = dict(models)
        self.cut = float(cut)
        self.feature_columns = list(feature_columns)
        self.decided: list[tuple[str, int, str, float]] = []

    def stable_panels(
        self, step: Step, drawn: dict[str, frozenset[str]]
    ) -> dict[str, frozenset[str]]:
        """Per patient, the drawn panels whose P(stable) is above the cut."""
        rows = step.features.set_index("patient_id")
        stable: dict[str, set[str]] = {pid: set() for pid in drawn}
        for panel in PANEL_NAMES:
            pids = [pid for pid, panels in drawn.items() if panel in panels]
            if not pids:
                continue
            X = rows.loc[pids, self.feature_columns].reset_index(drop=True)
            p = np.asarray(self.models[panel].p_stable(X), dtype=float)
            for pid, value in zip(pids, p, strict=True):
                self.decided.append((pid, int(step.t), panel, float(value)))
                if value > self.cut:
                    stable[pid].add(panel)
        return {pid: frozenset(panels) for pid, panels in stable.items()}

    def keep(self, step: Step, drawn: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
        stable = self.stable_panels(step, drawn)
        return {pid: panels - stable[pid] for pid, panels in drawn.items()}


class StableBandPolicy(StablePolicy):
    """Skips a drawn panel only if STABLE would skip it AND BAND_SKIP would skip its row."""

    name = "STABLE_BAND"

    def __init__(
        self,
        models: Mapping[str, StabilityModel],
        *,
        cut: float,
        feature_columns: Sequence[str],
        threshold: float,
        delta: float,
        panels_config: Mapping[str, Any],
        side: str = "both",
    ) -> None:
        super().__init__(
            models, cut=cut, feature_columns=feature_columns, panels_config=panels_config
        )
        self.band = BandSkipPolicy(threshold, delta, panels_config, side=side)

    def keep(self, step: Step, drawn: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
        inside = self.band.keep(step, drawn)  # the rows inside the band keep every drawn panel
        stable = self.stable_panels(step, drawn)
        return {
            pid: panels if pid in inside else panels - stable[pid] for pid, panels in drawn.items()
        }


# Every policy of this module (one-row look-back at the draws): their requests rebuild their view,
# which the skip-safety measures read (`sepsis.replay.clinical`).
REDUCTION_POLICIES = tuple(
    p.name
    for p in (
        KeepAllPolicy,
        RandomDropPolicy,
        BandSkipPolicy,
        ReducePolicy,
        StablePolicy,
        StableBandPolicy,
    )
)
