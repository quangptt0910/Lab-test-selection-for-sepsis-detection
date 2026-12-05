"""The NEWS reference (M8-1 slice 4): a partial NEWS2 rule score over the five vitals the data has.
Hand-worked from the NEWS2 bands in configs/features.yaml; toy tables only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sepsis.config import FEATURES_CONFIG, load_yaml
from sepsis.eval.experiment_config import check_model_type, validate_experiment_config
from sepsis.eval.threshold import SETUPS
from sepsis.features.clinical import news_components
from sepsis.risk.base import MODELS, make_model
from sepsis.risk.rules import NewsScore

FIVE = ["Resp", "O2Sat", "SBP", "HR", "Temp"]
NEWS2 = load_yaml(FEATURES_CONFIG)["thresholds"]["news2"]
nan = np.nan


def _components(rows: list[list[float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=[f"news_{v}" for v in FIVE])


def test_the_news_score_sums_the_components_and_a_missing_one_scores_0() -> None:
    X = _components([[3, 2, 1, 0, 2], [3, nan, 1, nan, 2], [nan] * 5]).assign(HR=80.0)
    model = NewsScore(FIVE).fit(X, np.zeros(3), np.ones(3))
    assert model.predict(X).tolist() == [8.0, 6.0, 0.0]


def test_the_news_score_from_raw_vitals_by_hand() -> None:
    # Resp 25 -> 3 (above 24); O2Sat 94 -> 1 (94..95); SBP 95 -> 2 (91..100); HR 95 -> 1
    # (91..110); Temp 38.5 -> 1 (38.1..39.0): 8. Second row: only HR 135 -> 3; the rest missing.
    values = pd.DataFrame(
        {
            "Resp": [25.0, nan],
            "O2Sat": [94.0, nan],
            "SBP": [95.0, nan],
            "HR": [95.0, 135.0],
            "Temp": [38.5, nan],
        }
    )
    X = news_components(values, NEWS2)
    model = NewsScore(FIVE).fit(X, np.zeros(2), np.ones(2))
    assert model.predict(X).tolist() == [8.0, 3.0]


def test_the_news_score_needs_its_component_columns() -> None:
    X = _components([[0, 0, 0, 0, 0]]).drop(columns="news_Temp")
    with pytest.raises(ValueError, match="news_Temp"):
        NewsScore(FIVE).fit(X, np.zeros(1), np.ones(1))
    with pytest.raises(ValueError, match="component"):
        NewsScore([])


def test_the_news_score_is_registered_with_checked_params() -> None:
    assert "news_score" in MODELS
    model = make_model("news_score", {"components": FIVE}, seed=0)
    assert isinstance(model, NewsScore) and model.columns == [f"news_{v}" for v in FIVE]
    with pytest.raises(ValueError, match="unknown"):
        make_model("news_score", {"components": FIVE, "weights": {}}, seed=0)
    with pytest.raises(ValueError, match="components"):
        make_model("news_score", {}, seed=0)
    with pytest.raises(ValueError, match="components"):
        make_model("news_score", {"components": "Resp"}, seed=0)
    # A component without a NEWS2 band (no news_<name> column) is refused at fit.
    with pytest.raises(ValueError, match="news_Lactate"):
        make_model("news_score", {"components": ["Lactate"]}, seed=0).fit(
            _components([[0, 0, 0, 0, 0]]), np.zeros(1), np.ones(1)
        )


def test_the_project_news_config() -> None:
    features = load_yaml(FEATURES_CONFIG)
    cfg = validate_experiment_config(load_yaml(Path("configs/news_rules.yaml")), features)
    check_model_type(cfg)
    assert cfg["id"] == "news-001" and set(cfg["split"]["setups"]) == set(SETUPS)
    assert cfg["model"] == {"type": "news_score", "params": {"components": FIVE}}
    assert set(cfg["model"]["params"]["components"]) == set(features["thresholds"]["news2"])
    # The NEWS2 component columns come from the component_scores feature block.
    assert "component_scores" in cfg["features"]["hand_crafted"]
