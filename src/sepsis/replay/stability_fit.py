"""Fit the stability models of STABLE / STABLE_BAND per fit (M9-1 Tier 2, ADR-0014), for replay.

Per panel P a LightGBM classifier of the stability target (`sepsis.labels.stability`, a label) on
the draw feature rows (`configs/voi_draws.yaml`, not base-masked), fitted on the fit's training
draws only: the draw-target rows of the setup (`sepsis.replay.voi_fit.training_rows`; mix: the rows
with `outer_fold == k`), so never on a patient the fit replays. The skip cut of a fit is the
smallest out-of-fold P(stable), over the stored folds of its training side, with at least a share
1 - q of the fit's training draws at or below it (one cut across panels): STABLE skips a draw iff
P(stable) > cut, strictly, so the training skip share is at most q (`stable_train_skip_share`).

Also the stability measures (base rate, AUROC, AUPRC, Brier, ICI / E50 / E90) and the replay-time
stability of a draw (against the last value the replay showed, the train/apply mismatch of
ADR-0014). Evaluation only; nothing here feeds a policy except the fitted models and the cut.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.nonparametric.smoothers_lowess import lowess

from sepsis.data.panels import PANEL_NAMES
from sepsis.eval.bootstrap import calibration_errors, lowess_well_posed
from sepsis.labels.stability import StabilityTolerances, within_tolerance
from sepsis.replay.clinical import shown_at_draws
from sepsis.risk.gbm import REFUSED_PARAMS

MODEL_KEYS = {"seed", "classifier", "ici_lowess", "provenance"}
LOWESS_KEYS = {"frac", "delta", "it"}
ROW_KEYS = ["patient_id", "t", "panel"]


@dataclass(frozen=True)
class StabilityModelConfig:
    """The `model` block of `configs/stability.yaml`, checked."""

    classifier: Mapping[str, Any]
    seed: int
    ici_lowess: Mapping[str, Any]


def load_stability_model_config(raw: Any) -> StabilityModelConfig:
    if not isinstance(raw, Mapping) or set(raw) != MODEL_KEYS:
        raise ValueError(f"the stability model config needs exactly the keys {sorted(MODEL_KEYS)}")
    seed = raw["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    classifier = raw["classifier"]
    if not isinstance(classifier, Mapping):
        raise ValueError("classifier must be a mapping of LightGBM parameters")
    refused = sorted(REFUSED_PARAMS & set(classifier))
    if refused:
        raise ValueError(f"classifier: {refused} are set by the code (seed from `seed`), not here")
    settings = raw["ici_lowess"]
    if not isinstance(settings, Mapping) or set(settings) != LOWESS_KEYS:
        raise ValueError(f"ici_lowess needs exactly the keys {sorted(LOWESS_KEYS)}")
    return StabilityModelConfig(dict(classifier), int(seed), dict(settings))


def _lightgbm_settings(seed: int) -> dict[str, Any]:
    return {"random_state": int(seed), "deterministic": True, "force_row_wise": True, "verbose": -1}


@dataclass
class PanelStability:
    """P(stable | x) of one panel: a LightGBM classifier, or a constant when the training draws
    were all stable or all not."""

    classifier: lgb.LGBMClassifier | None
    constant: float

    def p_stable(self, X: pd.DataFrame) -> np.ndarray:
        if self.classifier is None:
            return np.full(len(X), self.constant)
        return self.classifier.predict_proba(X)[:, 1]


def fit_panel_stability(
    X: pd.DataFrame, stable: np.ndarray, *, classifier: Mapping[str, Any], seed: int
) -> PanelStability:
    y = np.asarray(stable)
    if len(y) != len(X) or not len(y):
        raise ValueError("X and stable need one entry per row, at least one row")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("stable must be 0 or 1")
    y = y.astype(int)
    if y.min() == y.max():
        return PanelStability(None, float(y[0]))
    model = lgb.LGBMClassifier(**dict(classifier), **_lightgbm_settings(seed))
    model.fit(X, y)
    return PanelStability(model, float(y.mean()))


def stability_rows(rows: pd.DataFrame, stable: pd.DataFrame) -> pd.DataFrame:
    """`rows` (draw rows with their features, `patient_id, t, panel`) with the `stable` target of
    each draw attached, one-to-one. A row without a target is refused."""
    out = rows.merge(stable[[*ROW_KEYS, "stable"]], on=ROW_KEYS, how="left", validate="one_to_one")
    missing = int(out["stable"].isna().sum())
    if missing:
        raise ValueError(f"{missing} draw rows have no stability target")
    return out.assign(stable=out["stable"].astype(bool)).reset_index(drop=True)


def _fit(part: pd.DataFrame, columns: Sequence[str], cfg: StabilityModelConfig) -> PanelStability:
    return fit_panel_stability(
        part[list(columns)],
        part["stable"].to_numpy(dtype=int),
        classifier=cfg.classifier,
        seed=cfg.seed,
    )


def fit_stability_models(
    rows: pd.DataFrame, feature_columns: Sequence[str], cfg: StabilityModelConfig
) -> dict[str, PanelStability]:
    """One classifier per panel, fitted on that panel's training draws."""
    models = {}
    for panel in PANEL_NAMES:
        part = rows[rows["panel"] == panel]
        if part.empty:
            raise ValueError(f"no training draws for {panel}")
        models[panel] = _fit(part, feature_columns, cfg)
    return models


def oof_p_stable(
    rows: pd.DataFrame,
    folds: pd.Series,
    feature_columns: Sequence[str],
    cfg: StabilityModelConfig,
) -> np.ndarray:
    """P(stable) of every row (aligned with `rows`), out of fold over the patients' stored folds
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
            if held.all():  # one fold only: nothing to fit on
                continue
            model = _fit(part[~held], feature_columns, cfg)
            mine[held] = model.p_stable(part.loc[held, list(feature_columns)])
        predicted[mask] = mine
    return predicted


def _check_share(q: Any) -> float:
    if isinstance(q, bool) or not isinstance(q, int | float) or not 0 < q < 1:
        raise ValueError(f"the skip share must be in (0, 1), got {q!r}")
    return float(q)


def cut_for_skip_share(p_stable: np.ndarray, q: float) -> float:
    """The skip cut of one fit: the smallest out-of-fold P(stable) with at least a share 1 - q of
    the fit's training draws at or below it (numpy's `inverted_cdf` quantile), so P(stable) > cut
    skips at most a share q of them, fewer with ties at the cut. NaN probabilities are left out."""
    q = _check_share(q)
    p = np.asarray(p_stable, dtype=float)
    p = p[np.isfinite(p)]
    if not p.size:
        raise ValueError("no finite P(stable) at any training draw; the cut cannot be set")
    return float(np.quantile(p, 1 - q, method="inverted_cdf"))


def stable_train_skip_share(p_stable: np.ndarray, cut: float) -> float:
    """The share of the fit's training draws STABLE skips at `cut` (P(stable) > cut, strictly;
    NaN left out)."""
    p = np.asarray(p_stable, dtype=float)
    p = p[np.isfinite(p)]
    if not p.size:
        raise ValueError("no finite P(stable) at any training draw")
    return float(np.mean(p > cut))


def stability_measures(
    stable: np.ndarray, p_stable: np.ndarray, lowess_settings: Mapping[str, Any]
) -> dict[str, float | int | None]:
    """Base rate, mean P(stable), AUROC, AUPRC, Brier and ICI / E50 / E90 (LOWESS of `stable` on
    P(stable), `lowess_settings` as `configs/final_eval.yaml`'s) of one panel's draws with a finite
    P(stable). None where undefined (no draws, one class, an ill-posed LOWESS)."""
    y = np.asarray(stable, dtype=float)
    p = np.asarray(p_stable, dtype=float)
    keep = np.isfinite(p) & np.isfinite(y)
    y, p = y[keep], p[keep]
    out: dict[str, float | int | None] = {
        "draws": int(y.size),
        "base_rate": None,
        "mean_p_stable": None,
        "auroc": None,
        "auprc": None,
        "brier": None,
        "ici": None,
        "e50": None,
        "e90": None,
    }
    if not y.size:
        return out
    out["base_rate"] = float(y.mean())
    out["mean_p_stable"] = float(p.mean())
    out["brier"] = float(np.mean((p - y) ** 2))
    if 0 < y.sum() < y.size:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    frac = float(lowess_settings["frac"])
    if lowess_well_posed(p, frac):
        smoothed = lowess(
            y,
            p,
            frac=frac,
            it=int(lowess_settings["it"]),
            delta=float(lowess_settings["delta"]),
            return_sorted=False,
        )
        out.update(calibration_errors(p, smoothed))
    return out


def measures_by_panel(
    table: pd.DataFrame, lowess_settings: Mapping[str, Any]
) -> dict[str, dict[str, float | int | None]]:
    """`stability_measures` per panel of `table` (`panel, stable, p_stable`)."""
    return {
        panel: stability_measures(
            part["stable"].to_numpy(dtype=float),
            part["p_stable"].to_numpy(dtype=float),
            lowess_settings,
        )
        for panel in PANEL_NAMES
        for part in [table[table["panel"] == panel]]
    }


def replay_stable(
    decided: pd.DataFrame,
    requests: pd.DataFrame,
    record: pd.DataFrame,
    panels_config: Mapping[str, Any],
    tol: StabilityTolerances,
) -> np.ndarray:
    """Per decided draw (`patient_id, hour, panel`), its stability in the replay: the recorded
    values at the draw against the latest value of the same lab the replay's view showed at the
    draw's row (`shown_at_draws`; the training target compares with the previous *recorded*
    value). Evaluation only: reads the record."""
    out = np.zeros(len(decided), dtype=bool)
    decided = decided.reset_index(drop=True)
    values = record.set_index(["patient_id", "hour"])
    for panel in PANEL_NAMES:
        mask = (decided["panel"] == panel).to_numpy()
        if not mask.any():
            continue
        labs = list(panels_config["panels"][panel]["labs"])
        draws = decided.loc[mask, ["patient_id", "hour"]].astype({"hour": int})
        shown = shown_at_draws(draws, requests, record, panels_config, labs)
        index = pd.MultiIndex.from_frame(draws)
        now = values.reindex(index)[labs].reset_index(drop=True)
        out[mask] = within_tolerance(now, shown[labs], labs, tol)
    return out
