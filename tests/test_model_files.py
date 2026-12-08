"""Saved models of the final runs (M8-1 slice 4): LightGBM as text and joblib, rule models as JSON,
and the sha256 of each file. Toy tables only."""

import hashlib
import json

import joblib
import lightgbm
import numpy as np
import pandas as pd
import pytest

from sepsis.eval.model_files import (
    SAVABLE_MODEL_TYPES,
    check_savable,
    save_model_files,
    sha256_file,
)
from sepsis.risk.base import DummyModel
from sepsis.risk.gbm import LightGBMRegressor
from sepsis.risk.logistic import LogisticBaseline
from sepsis.risk.rules import NewsScore, RuleScore


def _toy(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"HR": rng.normal(90, 15, n), "Lactate": rng.normal(2, 1, n)})
    X.loc[rng.random(n) < 0.3, "Lactate"] = np.nan  # LightGBM's missing-value branches too
    return X


def test_sha256_of_a_file_by_hand(tmp_path) -> None:
    path = tmp_path / "f.txt"
    path.write_bytes(b"abc")
    # The FIPS 180-2 test vector for "abc".
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_reloaded_lightgbm_files_predict_exactly_what_the_fitted_model_predicted(tmp_path) -> None:
    X, test = _toy(300, 0), _toy(50, 1)
    y = 0.02 * X["HR"].to_numpy() + np.nan_to_num(X["Lactate"].to_numpy())
    model = LightGBMRegressor({"n_estimators": 30, "num_leaves": 7, "min_child_samples": 5}, 0)
    model.fit(X, y, np.ones(len(X)))
    expected = model.predict(test)
    files = save_model_files(model, tmp_path, threshold=0.5)
    assert sorted(files) == ["model.joblib", "model.txt"]
    for name, digest in files.items():
        assert digest == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    from_text = lightgbm.Booster(model_file=str(tmp_path / "model.txt"))
    from_joblib = joblib.load(tmp_path / "model.joblib")
    assert isinstance(from_joblib, lightgbm.Booster)
    np.testing.assert_array_equal(from_text.predict(test), expected)
    np.testing.assert_array_equal(from_joblib.predict(test), expected)
    assert from_text.feature_name() == ["HR", "Lactate"]


def test_rule_models_are_saved_as_json_with_their_threshold(tmp_path) -> None:
    files = save_model_files(RuleScore({"sirs_count": 1, "partial_sofa": 1}), tmp_path, threshold=2)
    assert list(files) == ["model.json"]
    assert json.loads((tmp_path / "model.json").read_text(encoding="utf-8")) == {
        "type": "rule_score",
        "weights": {"sirs_count": 1.0, "partial_sofa": 1.0},
        "threshold": 2.0,
        "alarm": "score > threshold",
    }
    news = tmp_path / "news"
    news.mkdir()
    save_model_files(NewsScore(["Resp", "HR"]), news, threshold=4)
    assert json.loads((news / "model.json").read_text(encoding="utf-8")) == {
        "type": "news_score",
        "components": ["Resp", "HR"],
        "columns": ["news_Resp", "news_HR"],
        "missing_component_scores": 0,
        "threshold": 4.0,
        "alarm": "score > threshold",
    }


def test_the_test_only_dummy_model_is_saved_as_json(tmp_path) -> None:
    model = DummyModel("HR").fit(pd.DataFrame({"HR": [np.nan, 70.0]}), np.zeros(2), np.ones(2))
    save_model_files(model, tmp_path, threshold=1)
    saved = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    assert saved == {
        "type": "dummy",
        "column": "HR",
        "fill": 70.0,
        "threshold": 1.0,
        "alarm": "score > threshold",
    }


def test_a_model_without_a_file_format_is_refused(tmp_path) -> None:
    assert SAVABLE_MODEL_TYPES == {"lightgbm_regressor", "rule_score", "news_score", "dummy"}
    with pytest.raises(ValueError, match="logistic"):
        check_savable("logistic")
    check_savable("lightgbm_regressor")
    model = LogisticBaseline(lab_fill={}, log_labs=[], C=1.0, max_iter=10, seed=0)
    with pytest.raises(ValueError, match="saved"):
        save_model_files(model, tmp_path, threshold=0)


def test_an_unfitted_lightgbm_model_is_refused(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        save_model_files(LightGBMRegressor({}, 0), tmp_path, threshold=0)


def test_the_model_file_and_smoother_packages_are_direct_dependencies() -> None:
    import tomllib
    from pathlib import Path

    deps = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    names = {d.split(">")[0].split("=")[0].strip() for d in deps["dependencies"]}
    assert {"joblib", "statsmodels", "lightgbm"} <= names
