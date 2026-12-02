"""The VoI policy (M6-2, ADR-0011): order the panel whose value of information pays, or WAIT.

Per panel P, VoI_P(x) = P(available | x) * E[gain_h12 | available, x], two LightGBM models fitted
on the VoI targets (ADR-0010) of the training side by `sepsis.replay.voi_fit`. Each hour the
policy orders, per patient, the eligible panel with the largest VoI_P - lambda * cost_P if that is
above 0, else it waits. One panel at most: the targets value one request on its own.

A panel is eligible when the view shows no value of it recorded in its look-back window (the
state the targets were built in) and the policy has not requested it in the last `cooldown_rows`
rows. The policy remembers only its own requests. It reads the Step's feature rows and view, never
the record or the labels (import guard: this package imports only the view modules).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from sepsis.action.policy import Step
from sepsis.data.panels import PANEL_NAMES

# --- The two-part model of one panel --------------------------------------------------------------


def _lightgbm_settings(seed: int) -> dict[str, Any]:
    # Deterministic, as B2 (sepsis.risk.gbm); the configs may not set these (voi_fit checks).
    return {"random_state": int(seed), "deterministic": True, "force_row_wise": True, "verbose": -1}


@dataclass(frozen=True)
class PanelVoi:
    """The fitted availability classifier and gain regressor of one panel.

    A part fitted on a constant target is stored as that constant (`None` model)."""

    classifier: LGBMClassifier | None
    p_constant: float
    regressor: LGBMRegressor | None
    gain_constant: float

    def p_available(self, X: pd.DataFrame) -> np.ndarray:
        if self.classifier is None:
            return np.full(len(X), self.p_constant)
        return self.classifier.predict_proba(X)[:, 1]

    def gain(self, X: pd.DataFrame) -> np.ndarray:
        if self.regressor is None:
            return np.full(len(X), self.gain_constant)
        return np.asarray(self.regressor.predict(X), dtype=float)

    def voi(self, X: pd.DataFrame) -> np.ndarray:
        return self.p_available(X) * self.gain(X)


def fit_panel_voi(
    X: pd.DataFrame,
    available: np.ndarray,
    gain: np.ndarray,
    *,
    classifier: Mapping[str, Any],
    regressor: Mapping[str, Any],
    seed: int,
) -> PanelVoi:
    """Fit P(available | x) on every row and E[gain | available, x] on the available rows.

    `gain` is NaN exactly where the panel is unavailable (the target table's format)."""
    available = np.asarray(available, dtype=int)
    gain = np.asarray(gain, dtype=float)
    if not len(X) == len(available) == len(gain):
        raise ValueError("X, available and gain need one entry per row")
    if not np.isin(available, [0, 1]).all():
        raise ValueError("available must be 0 or 1")
    hit = available == 1
    if np.isfinite(gain[~hit]).any():
        raise ValueError("a gain on an unavailable row: the gain is NaN where unavailable")
    if np.isnan(gain[hit]).any():
        raise ValueError("an available row has no gain")
    settings = _lightgbm_settings(seed)
    if available.min() == available.max():
        clf, p_constant = None, float(available[0]) if len(available) else 0.0
    else:
        clf = LGBMClassifier(**classifier, **settings).fit(X, available)
        p_constant = float(available.mean())
    if not hit.any():
        reg, g_constant = None, 0.0
    elif np.ptp(gain[hit]) == 0:
        reg, g_constant = None, float(gain[hit][0])
    else:
        reg = LGBMRegressor(**regressor, **settings).fit(X[hit], gain[hit])
        g_constant = float(gain[hit].mean())
    return PanelVoi(clf, p_constant, reg, g_constant)


@dataclass(frozen=True)
class Hurdle:
    """E[value | x] for a value >= 0 that is mostly 0: P(value > 0 | x) x E[value | value > 0, x].

    A part fitted on a constant target is stored as that constant (`None` model)."""

    classifier: LGBMClassifier | None
    p_constant: float
    regressor: LGBMRegressor | None
    value_constant: float

    def value(self, X: pd.DataFrame) -> np.ndarray:
        if self.classifier is None:
            p = np.full(len(X), self.p_constant)
        else:
            p = self.classifier.predict_proba(X)[:, 1]
        if self.regressor is None:
            size = np.full(len(X), self.value_constant)
        else:
            size = np.asarray(self.regressor.predict(X), dtype=float)
        return p * size


def fit_hurdle(
    X: pd.DataFrame,
    value: np.ndarray,
    *,
    classifier: Mapping[str, Any],
    regressor: Mapping[str, Any],
    seed: int,
) -> Hurdle:
    """Fit P(value > 0) on every row and E[value | value > 0] on the rows above 0."""
    value = np.asarray(value, dtype=float)
    if len(X) != len(value) or not np.isfinite(value).all() or (value < 0).any():
        raise ValueError("a hurdle part needs one finite value >= 0 per row")
    hit = value > 0
    settings = _lightgbm_settings(seed)
    if hit.all() or not hit.any():
        clf, p_constant = None, float(hit.all()) if len(hit) else 0.0
    else:
        clf = LGBMClassifier(**classifier, **settings).fit(X, hit.astype(int))
        p_constant = float(hit.mean())
    if not hit.any():
        reg, constant = None, 0.0
    elif np.ptp(value[hit]) == 0:
        reg, constant = None, float(value[hit][0])
    else:
        reg = LGBMRegressor(**regressor, **settings).fit(X[hit], value[hit])
        constant = float(value[hit].mean())
    return Hurdle(clf, p_constant, reg, constant)


@dataclass(frozen=True)
class SignSplitVoi:
    """VoI = P(available | x) x (E[helpful part | available, x] - E[|harmful part| | available, x]),
    each part a hurdle (ADR-0011 amendment): the rare +1 hours and the many -0.05 hours are
    modelled apart instead of averaged by one regressor."""

    available: Hurdle
    pos: Hurdle
    neg: Hurdle

    def voi(self, X: pd.DataFrame) -> np.ndarray:
        return self.available.value(X) * (self.pos.value(X) - self.neg.value(X))


def fit_sign_split_voi(
    X: pd.DataFrame,
    available: np.ndarray,
    pos: np.ndarray,
    neg: np.ndarray,
    *,
    classifier: Mapping[str, Any],
    regressor: Mapping[str, Any],
    seed: int,
) -> SignSplitVoi:
    """`pos` (>= 0) and `neg` (<= 0) are the gain's sign parts, NaN exactly where unavailable
    (the target table's format). The availability part is a hurdle on `available` (value 1)."""
    available = np.asarray(available, dtype=int)
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    if not len(X) == len(available) == len(pos) == len(neg):
        raise ValueError("X, available and the parts need one entry per row")
    if not np.isin(available, [0, 1]).all():
        raise ValueError("available must be 0 or 1")
    hit = available == 1
    for name, part in (("pos", pos), ("neg", neg)):
        if np.isfinite(part[~hit]).any():
            raise ValueError(f"{name} on an unavailable row: the parts are NaN where unavailable")
        if np.isnan(part[hit]).any():
            raise ValueError(f"an available row has no {name}")
    if (pos[hit] < 0).any() or (neg[hit] > 0).any():
        raise ValueError("pos must be >= 0 and neg <= 0")
    kwargs = {"classifier": classifier, "regressor": regressor, "seed": seed}
    return SignSplitVoi(
        available=fit_hurdle(X, available.astype(float), **kwargs),
        pos=fit_hurdle(X[hit], pos[hit], **kwargs),
        neg=fit_hurdle(X[hit], -neg[hit], **kwargs),
    )


# --- The action rule ------------------------------------------------------------------------------


def select_action(
    voi: Mapping[str, float],
    costs: Mapping[str, float],
    lam: float,
    eligible: frozenset[str],
) -> str | None:
    """The eligible panel with the largest VoI - lam * cost if that is above 0, else None (WAIT).

    Ties go to the panel order of `PANEL_NAMES`; a missing or NaN VoI is never chosen. Pure."""
    best, best_net = None, 0.0
    for panel in PANEL_NAMES:
        value = voi.get(panel)
        if panel not in eligible or value is None or not np.isfinite(value):
            continue
        net = float(value) - lam * float(costs[panel])
        if net > best_net:
            best, best_net = panel, net
    return best


def select_actions(
    voi: pd.DataFrame, eligible: pd.DataFrame, costs: Mapping[str, float], lam: float
) -> pd.Series:
    """`select_action` for every row of a table at once (columns: the panels)."""
    net = voi[list(PANEL_NAMES)].to_numpy(dtype=float) - lam * np.array(
        [float(costs[p]) for p in PANEL_NAMES]
    )
    ok = eligible[list(PANEL_NAMES)].to_numpy(dtype=bool) & np.isfinite(net)
    net = np.where(ok, net, -np.inf)
    best = net.argmax(axis=1)  # the first maximum: ties go to the panel order
    chosen = np.array(PANEL_NAMES, dtype=object)[best]
    pays = net[np.arange(len(net)), best] > 0 if len(net) else np.zeros(0, bool)
    return pd.Series(np.where(pays, chosen, None), index=voi.index, dtype=object)


# --- Eligibility ----------------------------------------------------------------------------------


def eligible_panels(
    lab_rows: pd.DataFrame, t: int, panels_config: Mapping[str, Any]
) -> pd.DataFrame:
    """Per row of `lab_rows` (one per patient at row t: the row each shown lab value was recorded
    at), whether each panel shows no value recorded in its look-back window (t - L, t]."""
    out = {}
    for panel in PANEL_NAMES:
        spec = panels_config["panels"][panel]
        labs = [lab for lab in spec["labs"] if lab in lab_rows.columns]
        if not labs:
            out[panel] = np.ones(len(lab_rows), dtype=bool)
            continue
        rows = lab_rows[labs].to_numpy(dtype=float)
        recent = rows > t - int(spec["lookback_rows"])  # NaN compares False
        out[panel] = ~recent.any(axis=1)
    return pd.DataFrame(out, index=lab_rows.index)


# --- The policy -----------------------------------------------------------------------------------


class VoiModel(Protocol):
    def voi(self, X: pd.DataFrame) -> np.ndarray: ...


class VoiPolicy:
    """Orders at most one panel per patient-hour by VoI (module docstring)."""

    name = "VOI"

    def __init__(
        self,
        models: Mapping[str, VoiModel],
        *,
        costs: Mapping[str, float],
        lam: float,
        cooldown_rows: int,
        panels_config: Mapping[str, Any],
        feature_columns: Sequence[str],
    ) -> None:
        if set(models) != set(PANEL_NAMES) or set(costs) != set(PANEL_NAMES):
            raise ValueError(f"models and costs must name exactly the panels {list(PANEL_NAMES)}")
        if lam < 0 or cooldown_rows < 0:
            raise ValueError("lam and cooldown_rows must be >= 0")
        self.models = dict(models)
        self.costs = {p: float(costs[p]) for p in PANEL_NAMES}
        self.lam = float(lam)
        self.cooldown_rows = int(cooldown_rows)
        self.panels_config = panels_config
        self.feature_columns = list(feature_columns)
        # Per panel: patient code -> the row of the policy's own latest request.
        self._last = {p: pd.Series(dtype=float) for p in PANEL_NAMES}

    def decide(self, step: Step) -> dict[str, frozenset[str]]:
        rows = step.features
        if rows.empty:
            return {}
        ids = rows["patient_id"].to_numpy()
        X = rows[self.feature_columns].reset_index(drop=True)
        voi = pd.DataFrame({p: self.models[p].voi(X) for p in PANEL_NAMES})
        lab_rows = step.view.lab_rows
        at_t = lab_rows[lab_rows["hour"] == step.t].set_index("patient_id").reindex(ids)
        eligible = eligible_panels(at_t.reset_index(drop=True), step.t, self.panels_config)
        for panel in PANEL_NAMES:  # cooldown after the policy's own requests
            last = self._last[panel].reindex(ids).to_numpy(dtype=float)
            eligible[panel] &= ~(step.t - last < self.cooldown_rows)  # NaN: never requested
        chosen = select_actions(voi, eligible, self.costs, self.lam)
        out = {}
        for panel in PANEL_NAMES:
            mine = ids[(chosen == panel).to_numpy()]
            if len(mine):
                self._last[panel] = pd.concat(
                    [self._last[panel].drop(mine, errors="ignore"), pd.Series(step.t, index=mine)]
                )
                out.update({str(pid): frozenset({panel}) for pid in mine})
        return out
