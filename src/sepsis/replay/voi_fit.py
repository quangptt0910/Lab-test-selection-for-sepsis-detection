"""Fit the VoI models of one setup or mix fold (M6-2, ADR-0011), for replay. Nothing is saved.

The training rows are the VoI targets (ADR-0010) of the setup being replayed, joined with the
without-view feature rows at each decision row (`sepsis.labels.voi_features`):
- A_to_B / B_to_A: every target row of the setup (its training hospital's dev patients);
- mix: only the rows with `outer_fold == k` for the model that replays fold k.

So no VoI model trains on a patient it is replayed on (checked). This module reads labels and
lives outside `sepsis.action`, which receives only the fitted models.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sepsis.action.voi import PanelVoi, fit_panel_voi
from sepsis.data.panels import PANEL_NAMES
from sepsis.risk.gbm import REFUSED_PARAMS

CONFIG_KEYS = {
    "device",
    "target",
    "cooldown_rows",
    "seed",
    "classifier",
    "regressor",
    "learnability",
    "provenance",
}
TARGETS = ("gain_h1", "gain_h6", "gain_h12", "dscore_t1")
ROW_KEYS = ["patient_id", "t", "panel"]


@dataclass(frozen=True)
class VoiPolicyConfig:
    """`configs/voi_policy.yaml`, checked."""

    target: str
    cooldown_rows: int
    seed: int
    classifier: dict[str, Any]
    regressor: dict[str, Any]
    top_share: float


def _params(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a mapping of LightGBM parameters")
    refused = sorted(REFUSED_PARAMS & set(value))
    if refused:
        raise ValueError(f"{what}: {refused} are set by the code (seed from `seed`), not here")
    return dict(value)


def load_voi_policy_config(raw: Mapping[str, Any]) -> VoiPolicyConfig:
    if not isinstance(raw, Mapping) or set(raw) != CONFIG_KEYS:
        raise ValueError(f"the VoI policy config needs exactly the keys {sorted(CONFIG_KEYS)}")
    if raw["device"] != "cpu":
        raise ValueError("device: only cpu (the installed LightGBM has no GPU build, ADR-0011)")
    if raw["target"] not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}, got {raw['target']!r}")
    cooldown, seed = raw["cooldown_rows"], raw["seed"]
    for name, value in (("cooldown_rows", cooldown), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    check = raw["learnability"]
    if not isinstance(check, Mapping) or set(check) != {"top_share"}:
        raise ValueError("learnability needs exactly the key top_share")
    share = check["top_share"]
    if isinstance(share, bool) or not isinstance(share, int | float) or not 0 < share < 1:
        raise ValueError(f"learnability.top_share must be in (0, 1), got {share!r}")
    return VoiPolicyConfig(
        target=str(raw["target"]),
        cooldown_rows=cooldown,
        seed=seed,
        classifier=_params(raw["classifier"], "classifier"),
        regressor=_params(raw["regressor"], "regressor"),
        top_share=float(share),
    )


def training_rows(
    targets: pd.DataFrame,
    features: pd.DataFrame,
    *,
    outer_fold: int | None,
    scored: Collection[str] = (),
) -> pd.DataFrame:
    """The target rows of one fit joined with their feature rows, one-to-one.

    `targets` is one setup's table; mix needs `outer_fold` (its rows of that fold only), the
    cross-hospital setups refuse one. `scored` are the patients the fit will be replayed on: none
    of them may be in the training rows."""
    setups = set(targets["setup"])
    if len(setups) > 1:
        raise ValueError(f"one setup's targets at a time, got {sorted(setups)}")
    is_mix = setups == {"mix"}
    if is_mix and outer_fold is None:
        raise ValueError("mix targets need the outer fold being replayed")
    if not is_mix and outer_fold is not None:
        raise ValueError("a cross-hospital setup has no outer fold")
    if is_mix:
        mine = targets[(targets["outer_fold"] == outer_fold).fillna(False).to_numpy()]
    else:
        mine = targets
    leaked = sorted(set(mine["patient_id"]) & set(scored))
    if leaked:
        raise ValueError(
            f"{len(leaked)} scored patients are in the training rows, e.g. {leaked[:3]}"
        )
    rows = mine.merge(features, on=ROW_KEYS, how="left", validate="one_to_one", indicator=True)
    missing = int((rows["_merge"] != "both").sum())
    if missing:
        raise ValueError(f"{missing} target rows have no feature row; rebuild the feature cache")
    return rows.drop(columns="_merge").reset_index(drop=True)


def _fit(part: pd.DataFrame, columns: Sequence[str], cfg: VoiPolicyConfig) -> PanelVoi:
    return fit_panel_voi(
        part[list(columns)],
        part["available"].to_numpy(dtype=int),
        part[cfg.target].to_numpy(dtype=float),
        classifier=cfg.classifier,
        regressor=cfg.regressor,
        seed=cfg.seed,
    )


def fit_voi_models(
    rows: pd.DataFrame, feature_columns: Sequence[str], cfg: VoiPolicyConfig
) -> dict[str, PanelVoi]:
    """One two-part model per panel, fitted on that panel's training rows."""
    models = {}
    for panel in PANEL_NAMES:
        part = rows[rows["panel"] == panel]
        if part.empty:
            raise ValueError(f"no training rows for {panel}")
        models[panel] = _fit(part, feature_columns, cfg)
    return models


def oof_voi(
    rows: pd.DataFrame,
    folds: pd.Series,
    feature_columns: Sequence[str],
    cfg: VoiPolicyConfig,
) -> np.ndarray:
    """The VoI of every row (aligned with `rows`), out of fold over the patients' stored folds
    (`folds`: patient_id -> fold): per panel, each fold is predicted by a fit on the others."""
    fold_of = rows["patient_id"].map(folds)
    if fold_of.isna().any():
        raise ValueError("every training patient needs a fold")
    predicted = np.full(len(rows), np.nan)
    for panel in PANEL_NAMES:
        mask = (rows["panel"] == panel).to_numpy()
        if not mask.any():
            continue
        part = rows[mask].reset_index(drop=True)
        fold = fold_of[mask].to_numpy()
        mine = np.full(len(part), np.nan)
        for k in np.unique(fold):
            held = fold == k
            model = _fit(part[~held], feature_columns, cfg)
            mine[held] = model.voi(part.loc[held, list(feature_columns)])
        predicted[mask] = mine
    return predicted


def learnability(
    rows: pd.DataFrame,
    folds: pd.Series,
    feature_columns: Sequence[str],
    cfg: VoiPolicyConfig,
) -> pd.DataFrame:
    """Per panel, out of fold (`oof_voi`): is the mean true value of the top `top_share` of rows
    by predicted VoI above the panel's mean? That is TOC(top_share) > 0 (`sepsis.eval.rate`).

    The true value is the target where available and 0 where not (a request there is worth 0).
    Reported, never a gate (ADR-0011)."""
    out = []
    every = oof_voi(rows, folds, feature_columns, cfg)
    for panel in PANEL_NAMES:
        mask = (rows["panel"] == panel).to_numpy()
        if not mask.any():
            continue
        part = rows[mask].reset_index(drop=True)
        predicted = every[mask]
        true = part[cfg.target].fillna(0.0).to_numpy(dtype=float)
        top = max(1, int(round(cfg.top_share * len(part))))
        order = np.argsort(-predicted, kind="stable")[:top]
        mean, top_mean = float(true.mean()), float(true[order].mean())
        out.append(
            {
                "panel": panel,
                "rows": len(part),
                "available": float(part["available"].mean()),
                "mean": mean,
                "top_mean": top_mean,
                "learnable": top_mean > mean,
            }
        )
    return pd.DataFrame(out)
