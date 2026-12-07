"""Fit the VoI models of one setup or mix fold (M6-2, ADR-0011), for replay. Nothing is saved.

The training rows are the VoI targets (ADR-0010) of the setup being replayed, joined with the
without-view feature rows at each decision row (`sepsis.labels.voi_features`):
- A_to_B / B_to_A: every target row of the setup (its training hospital's dev patients);
- mix: only the rows with `outer_fold == k` for the model that replays fold k.

So no VoI model trains on a patient it is replayed on (checked). This module reads labels and
lives outside `sepsis.action`, which receives only the fitted models.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sepsis.action.voi import PanelVoi, SignSplitVoi, fit_panel_voi, fit_sign_split_voi
from sepsis.data.panels import PANEL_NAMES
from sepsis.replay.reduce import band_distance
from sepsis.risk.gbm import REFUSED_PARAMS

CONFIG_KEYS = {
    "device",
    "model",
    "target",
    "cooldown_rows",
    "seed",
    "classifier",
    "regressor",
    "learnability",
    "provenance",
}
OPTIONAL_KEYS = {"model"}  # default two_part, so configs before the sign split stay valid
MODELS = ("two_part", "sign_split")
# A gain (hard or soft) at a horizon, or the t + 1 score change (ADR-0010 and its amendment).
GAIN_TARGET = re.compile(r"^(?P<stem>gain|soft[0-9.e+-]+)_h(?P<h>[0-9]+)$")


def check_target(name: str) -> str:
    """`name` if it names a VoI target column (`gain_h<h>`, `soft<tau>_h<h>`, `dscore_t1`)."""
    if not (name == "dscore_t1" or GAIN_TARGET.match(str(name))):
        raise ValueError(f"target must be gain_h<h>, soft<tau>_h<h> or dscore_t1, got {name!r}")
    return str(name)


ROW_KEYS = ["patient_id", "t", "panel"]


@dataclass(frozen=True)
class VoiPolicyConfig:
    """`configs/voi_policy.yaml`, checked."""

    target: str
    model: str
    cooldown_rows: int
    seed: int
    classifier: dict[str, Any]
    regressor: dict[str, Any]
    top_share: float

    @property
    def parts(self) -> tuple[str, str]:
        """The sign-part columns of the target (sign_split)."""
        found = GAIN_TARGET.match(self.target)
        if found is None:
            raise ValueError(f"{self.target!r} has no sign parts")
        stem, h = found["stem"], found["h"]
        return f"{stem}_pos_h{h}", f"{stem}_neg_h{h}"

    @property
    def true_column(self) -> str:
        """What the learnability check judges on: the hard gain at the target's horizon (a soft
        target is a training signal only), or `dscore_t1` itself."""
        found = GAIN_TARGET.match(self.target)
        return self.target if found is None else f"gain_h{found['h']}"

    @property
    def columns(self) -> list[str]:
        """The target columns a fit reads."""
        return ["available", *(self.parts if self.model == "sign_split" else [self.target])]


def _params(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a mapping of LightGBM parameters")
    refused = sorted(REFUSED_PARAMS & set(value))
    if refused:
        raise ValueError(f"{what}: {refused} are set by the code (seed from `seed`), not here")
    return dict(value)


def load_voi_policy_config(raw: Mapping[str, Any]) -> VoiPolicyConfig:
    if not isinstance(raw, Mapping) or not CONFIG_KEYS - OPTIONAL_KEYS <= set(raw) <= CONFIG_KEYS:
        raise ValueError(f"the VoI policy config needs the keys {sorted(CONFIG_KEYS)}")
    if raw["device"] != "cpu":
        raise ValueError("device: only cpu (the installed LightGBM has no GPU build, ADR-0011)")
    target = check_target(raw["target"])
    model = raw.get("model", "two_part")
    if model not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}, got {model!r}")
    if model == "sign_split" and not GAIN_TARGET.match(target):
        raise ValueError(f"sign_split needs a gain target with sign parts, got {target!r}")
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
        target=target,
        model=str(model),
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


def _fit(
    part: pd.DataFrame, columns: Sequence[str], cfg: VoiPolicyConfig
) -> PanelVoi | SignSplitVoi:
    missing = [c for c in cfg.columns if c not in part.columns]
    if missing:
        raise ValueError(f"the training rows have no {missing}; rebuild the VoI targets")
    X, available = part[list(columns)], part["available"].to_numpy(dtype=int)
    kwargs = {"classifier": cfg.classifier, "regressor": cfg.regressor, "seed": cfg.seed}
    if cfg.model == "sign_split":
        pos, neg = (part[c].to_numpy(dtype=float) for c in cfg.parts)
        return fit_sign_split_voi(X, available, pos, neg, **kwargs)
    return fit_panel_voi(X, available, part[cfg.target].to_numpy(dtype=float), **kwargs)


def fit_voi_models(
    rows: pd.DataFrame, feature_columns: Sequence[str], cfg: VoiPolicyConfig
) -> dict[str, PanelVoi | SignSplitVoi]:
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


def lambda_from_quantile(
    rows: pd.DataFrame, voi: np.ndarray, costs: Mapping[str, float], q: float
) -> float:
    """λ for one fit: the q-quantile, over the fit's training decision rows (`patient_id, t`), of
    the best VoI per cost, max over panels of VoI_P / cost_P (ADR-0011 amendment).

    `voi` is aligned with `rows` (`oof_voi`). A panel missing at a decision row is skipped there.
    Only training rows go in, so λ is frozen on the training side."""
    if isinstance(q, bool) or not isinstance(q, int | float) or not 0 < q < 1:
        raise ValueError(f"the lambda quantile must be in (0, 1), got {q!r}")
    voi = np.asarray(voi, dtype=float)
    if voi.shape != (len(rows),):
        raise ValueError(f"voi must be aligned with the rows: {voi.shape} vs {len(rows)} rows")
    unpriced = sorted(set(rows["panel"]) - set(costs))
    if unpriced:
        raise ValueError(f"no cost for the panels {unpriced}")
    per_cost = voi / rows["panel"].map(costs).to_numpy(dtype=float)
    keys = [rows["patient_id"].to_numpy(), rows["t"].to_numpy()]
    best = pd.Series(per_cost).groupby(keys).max().dropna()  # NaN VoI is skipped like a gap
    if best.empty:
        raise ValueError("no finite VoI at any decision row; λ cannot be set")
    return float(np.quantile(best.to_numpy(dtype=float), q))


def lambda_for_drop_share(
    rows: pd.DataFrame, voi: np.ndarray, costs: Mapping[str, float], q: float
) -> float:
    """λ of the reduction policy for one fit (ADR-0012): the q-quantile, over the fit's training
    draws (one per row of `rows`), of VoI_P / cost_P, so it drops about a share q of them.

    `voi` is aligned with `rows` (`oof_voi`); a NaN VoI is skipped. Never clipped: below 0 it
    keeps draws whose VoI is below 0 too. Only training rows go in, so λ is frozen on the
    training side."""
    if isinstance(q, bool) or not isinstance(q, int | float) or not 0 < q < 1:
        raise ValueError(f"the drop share must be in (0, 1), got {q!r}")
    voi = np.asarray(voi, dtype=float)
    if voi.shape != (len(rows),):
        raise ValueError(f"voi must be aligned with the rows: {voi.shape} vs {len(rows)} rows")
    unpriced = sorted(set(rows["panel"]) - set(costs))
    if unpriced:
        raise ValueError(f"no cost for the panels {unpriced}")
    per_cost = voi / rows["panel"].map(costs).to_numpy(dtype=float)
    per_cost = per_cost[np.isfinite(per_cost)]
    if not per_cost.size:
        raise ValueError("no finite VoI at any training draw; λ cannot be set")
    return float(np.quantile(per_cost, q))


def train_drop_share(
    rows: pd.DataFrame, voi: np.ndarray, costs: Mapping[str, float], lam: float
) -> float:
    """The share of the fit's training draws (`rows`, `voi` aligned) the reduction rule drops at
    `lam`: keep iff VoI_P > lam x cost_P, strictly, so a draw at or below the price, or with a NaN
    VoI, drops. With ties at λ this is above the drop share q that set λ (ADR-0012)."""
    voi = np.asarray(voi, dtype=float)
    if voi.shape != (len(rows),) or not len(rows):
        raise ValueError(f"voi must be aligned with non-empty rows: {voi.shape} vs {len(rows)}")
    per_cost = voi / rows["panel"].map(costs).to_numpy(dtype=float)
    return float(np.mean(~(per_cost > lam)))


def delta_for_skip_share(distances: np.ndarray, q: float) -> float:
    """The band of BAND_SKIP for one fit (M9-1, ADR-0014): the (1 - q)-quantile of the training
    side's distances |score - threshold| at its draw rows, so about a share q lies outside it.

    The sibling of `lambda_for_drop_share` in the other direction: REDUCE drops what is at or
    below its λ, BAND_SKIP skips what is strictly above its δ, so ties at δ are kept and the
    training skip share is at most q (`band_train_skip_share`). A NaN distance is skipped.
    q = 0 gives an infinite band (keep every draw, like KEEP_ALL). δ is never below 0: with the
    signed distances of the one-sided band, a quantile below 0 would skip draws above the
    threshold, so it is clipped and fewer than q are skipped."""
    if isinstance(q, bool) or not isinstance(q, int | float) or not 0 <= q < 1:
        raise ValueError(f"the skip share must be in [0, 1), got {q!r}")
    d = np.asarray(distances, dtype=float)
    d = d[np.isfinite(d)]
    if not d.size:
        raise ValueError("no finite distance at any training draw row; δ cannot be set")
    if q == 0:
        return math.inf
    return max(0.0, float(np.quantile(d, 1 - q)))


def band_train_skip_share(distances: np.ndarray, delta: float) -> float:
    """The share of the fit's training draw rows BAND_SKIP skips at `delta`: distance > delta,
    strictly (NaN distances left out). At most the q that set δ; below it with ties at δ."""
    d = np.asarray(distances, dtype=float)
    d = d[np.isfinite(d)]
    if not d.size:
        raise ValueError("no finite distance at any training draw row")
    return float(np.mean(d > delta))


def band_training_distances(
    predictions: pd.DataFrame,
    draw_rows: Collection[tuple[str, int]],
    threshold: float,
    *,
    outer_fold: int | None,
    trained_ids: Collection[str],
    side: str = "both",
) -> np.ndarray:
    """|score - threshold| at the training side's draw rows of one fit (M9-1, ADR-0014); with
    `side="low"` the signed threshold - score (`sepsis.replay.reduce.band_distance`).

    `predictions`: a source run's stored `<setup>/predictions.parquet` (`kind` oof | scored).
    Only its out-of-fold rows are read, and for mix only those of `outer_fold` (that outer fold's
    inner CV over its training side); a cross-hospital setup has no outer fold. `draw_rows`:
    `(patient_id, hour)` with a draw of any panel; only those of `trained_ids` (the fit's
    training side) count. Every out-of-fold patient must be in `trained_ids` and every training
    draw row needs an out-of-fold score, else it refuses."""
    oof = predictions[predictions["kind"] == "oof"]
    if outer_fold is not None:
        oof = oof[oof["outer_fold"].astype(float) == float(outer_fold)]
    trained = set(trained_ids)
    strangers = sorted(set(oof["patient_id"]) - trained)
    if strangers:
        raise ValueError(f"out-of-fold rows outside the fit's training side: {strangers[:3]}")
    if oof.duplicated(["patient_id", "hour"]).any():
        raise ValueError("more than one out-of-fold score per patient-hour")
    score = dict(
        zip(
            zip(oof["patient_id"], oof["hour"].astype(int), strict=True),
            oof["score"].astype(float),
            strict=True,
        )
    )
    mine = sorted((pid, int(hour)) for pid, hour in draw_rows if pid in trained)
    missing = [key for key in mine if key not in score]
    if missing:
        raise ValueError(f"no out-of-fold score at training draw rows {missing[:3]}")
    oof = np.array([score[key] for key in mine], dtype=float)
    return band_distance(oof, float(threshold), side)


def learnability(
    rows: pd.DataFrame,
    folds: pd.Series,
    feature_columns: Sequence[str],
    cfg: VoiPolicyConfig,
    *,
    voi: np.ndarray | None = None,
) -> pd.DataFrame:
    """Per panel, out of fold (`oof_voi`): is the mean true value of the top `top_share` of rows
    by predicted VoI above the panel's mean? That is TOC(top_share) > 0 (`sepsis.eval.rate`).

    The true value is the target where available and 0 where not (a request there is worth 0).
    `voi`: the `oof_voi` of `rows` if already computed (it is not recomputed then).
    Reported, never a gate (ADR-0011)."""
    out = []
    every = oof_voi(rows, folds, feature_columns, cfg) if voi is None else np.asarray(voi)
    for panel in PANEL_NAMES:
        mask = (rows["panel"] == panel).to_numpy()
        if not mask.any():
            continue
        part = rows[mask].reset_index(drop=True)
        predicted = every[mask]
        true = part[cfg.true_column].fillna(0.0).to_numpy(dtype=float)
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
