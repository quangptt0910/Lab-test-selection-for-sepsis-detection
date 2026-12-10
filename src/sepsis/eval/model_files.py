"""Model files of the final runs (M8-1 slice 4), written to each setup folder of a final run
(gitignored, never committed): the one model that scored the test part, so it can be reloaded
for the demo and the alarm cards without a refit.

- LightGBM (`lightgbm_regressor`): `model.txt` (`Booster.save_model`, LightGBM's text format,
  human-readable) and `model.joblib` (the pickled `Booster`, binary, fast to load). Either one,
  reloaded, predicts exactly what the fitted model predicted (`tests/test_model_files.py`).
- Rule models (`rule_score` B0, `news_score`): `model.json`, their weights or components and the
  frozen threshold. The test-only `dummy` model is saved the same way.
Every file's sha256 goes into the run's `meta.json`; LightGBM and Python versions are there too.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

from sepsis.risk.base import DummyModel
from sepsis.risk.gbm import LightGBMRegressor
from sepsis.risk.rules import NewsScore, RuleScore

# Experiment `model.type`s a final run can save; any other is refused before a patient is loaded.
SAVABLE_MODEL_TYPES = {"lightgbm_regressor", "rule_score", "news_score", "dummy"}
ALARM_RULE = "score > threshold"  # strictly (ADR-0007)


def check_savable(model_type: str) -> None:
    """Raise `ValueError` if a final run of this model type could not save its model."""
    if model_type not in SAVABLE_MODEL_TYPES:
        raise ValueError(
            f"model type {model_type!r} has no saved-model format; a final run needs one of "
            f"{sorted(SAVABLE_MODEL_TYPES)}"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rule_record(model: Any) -> dict[str, Any]:
    if isinstance(model, RuleScore):
        return {"type": "rule_score", "weights": dict(model.weights)}
    if isinstance(model, NewsScore):
        return {
            "type": "news_score",
            "components": list(model.components),
            "columns": list(model.columns),
            "missing_component_scores": 0,
        }
    if isinstance(model, DummyModel):
        return {"type": "dummy", "column": model.column, "fill": model.fill_}
    raise ValueError(
        f"{type(model).__name__} cannot be saved; known: {sorted(SAVABLE_MODEL_TYPES)}"
    )


def save_model_files(model: Any, folder: Path, *, threshold: float) -> dict[str, str]:
    """Write the model files of one fitted model to `folder`; returns {file name: sha256}.
    `threshold`: the setup's frozen alarm threshold (written into a rule model's JSON)."""
    folder = Path(folder)
    if isinstance(model, LightGBMRegressor):
        booster = model.booster  # raises if not fitted
        booster.save_model(str(folder / "model.txt"))
        joblib.dump(booster, folder / "model.joblib")
        names = ["model.txt", "model.joblib"]
    else:
        record = {**_rule_record(model), "threshold": float(threshold), "alarm": ALARM_RULE}
        (folder / "model.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        names = ["model.json"]
    return {name: sha256_file(folder / name) for name in names}
