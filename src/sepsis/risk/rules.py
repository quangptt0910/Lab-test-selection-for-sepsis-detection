"""B0: a rule score from clinical scores, with a threshold tuned like every model's (M3-2)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


class RuleScore:
    """`score = Σ weight_c · X[c]`, by default `sirs_count + partial_sofa`.

    Nothing is fitted: the rule is fixed and only the alarm threshold is tuned on the training side
    (ADR-0007). The score takes few distinct integer values, so the threshold grid (quantiles of
    out-of-fold scores) has few distinct points; `score > k` alarms at k + 1 and above.
    """

    def __init__(self, weights: Mapping[str, float]) -> None:
        if not weights:
            raise ValueError("the rule score has no weights")
        self.weights = {str(c): float(w) for c, w in weights.items()}

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray) -> RuleScore:
        missing = sorted(set(self.weights) - set(X.columns))
        if missing:
            raise ValueError(f"rule score columns missing from the features: {missing}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        values = X[list(self.weights)].to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError("rule score columns must never be NaN (missing inputs count as 0)")
        return values @ np.array(list(self.weights.values()))


class NewsScore:
    """NEWS reference (M8-1): `score = Σ news_<vital>` over the given NEWS2 components.

    A partial NEWS2: the record has Resp, O2Sat, SBP, HR and Temp, not consciousness or
    supplemental oxygen. The component columns come from the `component_scores` feature block
    (`sepsis.features.clinical.news_components`, bands in `configs/features.yaml`), which leaves a
    component NaN when its vital is missing; here a missing component scores 0, as in
    PartialSOFA (ADR-0002). Nothing is fitted; the alarm threshold is tuned on the training side
    like B0's (ADR-0007). The fixed clinical trigger (score >= 5) is a second operating point
    computed afterwards from the saved scores (`sepsis.eval.operating_points`).
    """

    def __init__(self, components: list[str]) -> None:
        if not components:
            raise ValueError("the NEWS score needs at least one component")
        self.components = [str(c) for c in components]
        self.columns = [f"news_{c}" for c in self.components]

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray) -> NewsScore:
        missing = sorted(set(self.columns) - set(X.columns))
        if missing:
            raise ValueError(
                f"NEWS component columns missing from the features: {missing} "
                "(enable the component_scores block)"
            )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.nan_to_num(X[self.columns].to_numpy(dtype=float), nan=0.0).sum(axis=1)
