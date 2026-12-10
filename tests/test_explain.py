"""Explanations of M8-2 (`sepsis.explain`, issue #98 D): the alarm card, the light lab card and the
offline checks (additivity, deletion, hour-to-hour consistency). A linear stand-in for a booster
gives hand-worked contributions; one tiny LightGBM fit checks real TreeSHAP additivity. No
patient data."""

import math

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from sepsis.config import FEATURES_CONFIG, load_yaml
from sepsis.data.columns import DEMOGRAPHICS, LABS, VITALS
from sepsis.data.panels import PANELS_CONFIG
from sepsis.explain.cards import alarm_card, contributions, feature_kind, lab_card
from sepsis.explain.checks import additivity, deletion_test, hour_to_hour

PANELS = load_yaml(PANELS_CONFIG)


class Linear:
    """A booster stand-in: contribution of feature j = w_j * x_j (NaN counts 0), plus a bias."""

    def __init__(self, weights: dict[str, float], bias: float) -> None:
        self.weights, self.bias = weights, bias

    def predict(self, X: pd.DataFrame, pred_contrib: bool = False) -> np.ndarray:
        values = X[list(self.weights)].to_numpy(dtype=float)
        c = np.nan_to_num(values) * np.array(list(self.weights.values()))
        if pred_contrib:
            return np.column_stack([c, np.full(len(X), self.bias)])
        return c.sum(axis=1) + self.bias


W = {"ICULOS": 0.01, "HR": 0.002, "Lactate": 0.1, "hours_since_LACTATE": -0.001,
     "partial_sofa": 0.05}  # fmt: skip
FEATURES = list(W)


def _rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": "p",
            "hour": [4, 5],
            "ICULOS": [10.0, 11.0],
            "HR": [100.0, 120.0],
            "Lactate": [2.0, 4.0],
            "hours_since_LACTATE": [3.0, 1.0],
            "partial_sofa": [1.0, 2.0],
        }
    )


# --- Kinds and contributions ----------------------------------------------------------------------


def test_feature_kinds() -> None:
    assert feature_kind("ICULOS") == "time"
    assert feature_kind("Lactate") == "lab"
    assert feature_kind("hours_since_CHEM") == "lab_age"
    assert feature_kind("Age") == "demographic"
    assert feature_kind("HR") == feature_kind("HR_max_6") == feature_kind("shock_index") == "vital"
    assert feature_kind("partial_sofa") == feature_kind("bun_cr") == "clinical"


def test_contributions_have_one_column_per_feature_and_a_bias() -> None:
    c = contributions(Linear(W, -0.5), _rows()[FEATURES])
    assert c.columns.tolist() == [*FEATURES, "bias"]
    assert c.iloc[1].tolist() == pytest.approx([0.11, 0.24, 0.4, -0.001, 0.1, -0.5])


# --- Alarm card -----------------------------------------------------------------------------------


def test_the_alarm_card_of_a_hand_worked_row() -> None:
    # Row 5: contributions 0.11 (ICULOS), 0.24, 0.4, -0.001, 0.1, bias -0.5: score 0.349.
    # Row 4: 0.1, 0.2, 0.2, -0.003, 0.05: score 0.047.
    card = alarm_card(
        Linear(W, -0.5), _rows(), feature_columns=FEATURES, threshold=0.3, platt=(-2.0, 4.0),
        panels_config=PANELS, k=2,
    )  # fmt: skip
    assert card["patient_id"] == "p" and card["hour"] == 5
    assert card["score"] == pytest.approx(0.349)
    assert card["threshold"] == 0.3 and card["alarm"] is True
    assert card["display_probability"] == pytest.approx(1 / (1 + math.exp(-(-2 + 4 * 0.349))))
    assert card["bias"] == pytest.approx(-0.5)
    drivers = card["drivers"]
    assert [d["feature"] for d in drivers] == ["Lactate", "HR"]
    assert drivers[0] == pytest.approx(
        {"feature": "Lactate", "kind": "lab", "value": 4.0, "contribution": 0.4,
         "panel": "LACTATE", "hours_since_panel": 1.0}
    )  # fmt: skip
    assert drivers[1]["kind"] == "vital" and drivers[1]["value"] == 120.0
    assert "hours_since_panel" not in drivers[1]
    assert card["iculos"] == pytest.approx({"value": 11.0, "contribution": 0.11})
    change = card["change"]
    assert change["previous_hour"] == 4
    assert change["previous_score"] == pytest.approx(0.047)
    assert change["score_change"] == pytest.approx(0.302)
    assert [d["feature"] for d in change["drivers"]] == ["Lactate", "partial_sofa"]
    assert change["drivers"][0]["contribution_change"] == pytest.approx(0.2)
    assert change["iculos_contribution_change"] == pytest.approx(0.01)


def test_the_first_row_has_no_change() -> None:
    card = alarm_card(
        Linear(W, -0.5), _rows().iloc[[0]], feature_columns=FEATURES, threshold=0.3,
        platt=(-2.0, 4.0), panels_config=PANELS, k=2,
    )  # fmt: skip
    assert card["hour"] == 4 and card["alarm"] is False and card["change"] is None


def test_a_card_without_a_display_map_shows_no_probability() -> None:
    card = alarm_card(
        Linear(W, -0.5), _rows(), feature_columns=FEATURES, threshold=0.3, platt=None,
        panels_config=PANELS, k=1,
    )  # fmt: skip
    assert card["display_probability"] is None and len(card["drivers"]) == 1


def test_the_card_needs_one_patients_consecutive_rows() -> None:
    rows = _rows().assign(hour=[3, 5])
    with pytest.raises(ValueError, match="consecutive"):
        alarm_card(Linear(W, 0), rows, feature_columns=FEATURES, threshold=0, platt=None,
                   panels_config=PANELS, k=1)  # fmt: skip


# --- Light lab card -------------------------------------------------------------------------------


def _record() -> pd.DataFrame:
    """One patient, rows 0-5. Lactate 4.0 at row 1 and 2.0 at row 3; WBC 12 at row 0; a lactate
    at row 5 (after the card's row 4) must never be seen."""
    n = 6
    record = pd.DataFrame({"patient_id": "p", "hour": range(n), "ICULOS": range(1, n + 1)})
    for name in [*DEMOGRAPHICS, *VITALS, *LABS]:
        record[name] = np.nan
    record["HR"] = 90.0
    record.loc[1, "Lactate"] = 4.0
    record.loc[3, "Lactate"] = 2.0
    record.loc[5, "Lactate"] = 9.0
    record.loc[0, "WBC"] = 12.0
    return record


def _lab_card(threshold: float = 0.3) -> dict:
    return lab_card(
        Linear({"Lactate": 0.1, "WBC": 0.0}, 0.0), _record(), 4,
        feature_columns=["ICULOS", "Lactate", "WBC", "hours_since_LACTATE"],
        features_config=load_yaml(FEATURES_CONFIG), panels_config=PANELS,
        threshold=threshold, platt=(0.0, 1.0),
    )  # fmt: skip


def test_the_lab_card_shows_the_view_at_t() -> None:
    card = _lab_card()
    assert card["hour"] == 4
    assert card["score"] == pytest.approx(0.2)  # lactate of row 3, revealed at row 4
    assert card["alarm"] is False
    assert card["panels"] == {
        "LACTATE": {"Lactate": {"value": 2.0, "recorded_row": 3, "age_rows": 1}},
        "CBC": {"WBC": {"value": 12.0, "recorded_row": 0, "age_rows": 4}},
    }


def test_the_drop_what_if_hides_each_panels_latest_revealed_draw() -> None:
    whatif = {w["panel"]: w for w in _lab_card()["drop_what_if"]}
    assert set(whatif) == {"LACTATE", "CBC"}
    # Dropping the row-3 lactate shows the row-1 value 4.0: score 0.4 > 0.3, the alarm flips.
    assert whatif["LACTATE"]["draw_row"] == 3
    assert whatif["LACTATE"]["score"] == pytest.approx(0.4)
    assert whatif["LACTATE"]["alarm"] is True and whatif["LACTATE"]["flips"] is True
    assert whatif["LACTATE"]["display_probability"] == pytest.approx(1 / (1 + math.exp(-0.4)))
    assert whatif["CBC"]["draw_row"] == 0
    assert whatif["CBC"]["score"] == pytest.approx(0.2) and whatif["CBC"]["flips"] is False


def test_the_lab_card_never_reads_rows_after_t() -> None:
    record = _record()
    later = record.copy()
    later.loc[5, ["Lactate", "WBC", "HR"]] = [100.0, 100.0, 300.0]
    shorter = record[record["hour"] <= 4]
    kwargs = dict(
        feature_columns=["ICULOS", "Lactate", "WBC", "hours_since_LACTATE"],
        features_config=load_yaml(FEATURES_CONFIG), panels_config=PANELS,
        threshold=0.3, platt=None,
    )  # fmt: skip
    model = Linear({"Lactate": 0.1, "WBC": 0.01}, 0.0)
    cards = [lab_card(model, r, 4, **kwargs) for r in (record, later, shorter)]
    assert cards[0] == cards[1] == cards[2]


# --- Offline checks -------------------------------------------------------------------------------


def test_additivity_holds_for_a_real_lightgbm_model() -> None:
    gen = np.random.default_rng(0)
    X = pd.DataFrame(gen.normal(size=(200, 3)), columns=["a", "b", "c"])
    X.iloc[::7, 1] = np.nan
    y = X["a"].fillna(0) * 2 + X["b"].fillna(0) + gen.normal(scale=0.1, size=200)
    booster = LGBMRegressor(n_estimators=20, verbose=-1, random_state=0).fit(X, y).booster_
    out = additivity(booster, X, atol=1e-6)
    assert out["rows"] == 200 and out["passed"] is True and out["max_abs_error"] < 1e-6


def test_additivity_reports_a_failure() -> None:
    class Off(Linear):
        def predict(self, X, pred_contrib=False):
            out = super().predict(X, pred_contrib)
            return out if pred_contrib else out + 0.01

    out = additivity(Off({"a": 1.0}, 0.0), pd.DataFrame({"a": [1.0, 2.0]}), atol=1e-6)
    assert out["passed"] is False and out["max_abs_error"] == pytest.approx(0.01)


def test_the_deletion_test_removes_the_top_positive_drivers() -> None:
    # Contributions a 1, b 2, c -1, d 0.5 (score 2.5). Top-2 positive: b, a -> score -0.5.
    model = Linear({"ICULOS": 1.0, "a": 1.0, "b": 2.0, "c": -1.0, "d": 0.5}, 0.0)
    X = pd.DataFrame({"ICULOS": [0.0], "a": [1.0], "b": [1.0], "c": [1.0], "d": [1.0]})
    out = deletion_test(model, X, k=2, threshold=1.0, random_repeats=3, seed=0)
    assert out["rows"] == 1
    assert out["top_k_mean_score_drop"] == pytest.approx(3.0)
    assert out["top_k_cleared_share"] == pytest.approx(1.0)
    assert out["random_k_mean_score_drop"] is not None


def test_deleting_every_feature_drops_the_same_for_top_and_random() -> None:
    # k = all non-ICULOS features: random and top delete the same set.
    model = Linear({"ICULOS": 5.0, "a": 1.0, "b": 2.0}, 0.0)
    X = pd.DataFrame({"ICULOS": [1.0, 1.0], "a": [1.0, 2.0], "b": [1.0, 0.5]})
    out = deletion_test(model, X, k=2, threshold=5.5, random_repeats=4, seed=1)
    assert out["top_k_mean_score_drop"] == pytest.approx(3.0)  # (3 + 3) / 2
    assert out["random_k_mean_score_drop"] == pytest.approx(3.0)
    assert out["top_k_cleared_share"] == out["random_k_cleared_share"] == pytest.approx(1.0)


def test_the_random_deletion_is_seeded() -> None:
    model = Linear({"a": 1.0, "b": 2.0, "c": 3.0}, 0.0)
    X = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0], "c": [1.0, 1.0]})
    first = deletion_test(model, X, k=1, threshold=0.0, random_repeats=5, seed=3)
    assert first == deletion_test(model, X, k=1, threshold=0.0, random_repeats=5, seed=3)


def test_hour_to_hour_changes_add_up_and_name_the_top_driver_kind() -> None:
    # Pair 1: changes HR 0.04, Lactate 0.2 (top: lab). Pair 2: only HR changes (top: vital).
    model = Linear(W, -0.5)
    prev = _rows().iloc[[0, 0]][FEATURES].reset_index(drop=True)
    now = pd.concat([_rows().iloc[[1]], _rows().iloc[[0]]], ignore_index=True)[FEATURES]
    now.loc[1, "HR"] = 150.0  # +0.1
    out = hour_to_hour(model, prev, now, onset=np.array([True, True]), atol=1e-6)
    assert out["pairs"] == 2 and out["onsets"] == 2
    assert out["max_abs_residual"] < 1e-12 and out["passed"] is True
    assert out["onset_top_changed_driver_share"] == pytest.approx({"lab": 0.5, "vital": 0.5})


def test_hour_to_hour_counts_only_onsets_for_the_driver_share() -> None:
    model = Linear(W, -0.5)
    prev = _rows().iloc[[0, 0]][FEATURES].reset_index(drop=True)
    now = pd.concat([_rows().iloc[[1]], _rows().iloc[[0]]], ignore_index=True)[FEATURES]
    now.loc[1, "HR"] = 150.0
    out = hour_to_hour(model, prev, now, onset=np.array([False, True]), atol=1e-6)
    assert out["onsets"] == 1
    assert out["onset_top_changed_driver_share"] == pytest.approx({"vital": 1.0})


def test_the_lab_cards_feature_row_equals_the_batch_evaluation_row() -> None:
    # The same cleaned record, features config and panels: row t from rows <= t only, as the lab
    # card builds it, equals row t of the batch evaluation table (as the run's eval_X).
    from feature_toy import toy_record

    from sepsis.config import CLEANING_CONFIG
    from sepsis.data.clean import clean
    from sepsis.data.view import build_evaluation_view
    from sepsis.explain.cards import feature_row_at
    from sepsis.features.builder import build_features

    cleaning, features = load_yaml(CLEANING_CONFIG), load_yaml(FEATURES_CONFIG)
    record = toy_record()
    batch = build_features(
        build_evaluation_view(record, cleaning, PANELS), features, panels_config=PANELS
    )
    for pid, rows in clean(record, cleaning).groupby("patient_id"):
        for t in (0, 5, len(rows) - 1):
            mine = feature_row_at(rows, t, features, PANELS).reset_index(drop=True)
            theirs = batch[(batch["patient_id"] == pid) & (batch["hour"] == t)]
            pd.testing.assert_frame_equal(mine, theirs.reset_index(drop=True))
            model = Linear({"Lactate": 0.1, "WBC": 0.01, "HR": 0.001, "partial_sofa": 0.2}, 0.0)
            card = lab_card(
                model, rows, t, feature_columns=list(model.weights), features_config=features,
                panels_config=PANELS, threshold=0.0, platt=None,
            )  # fmt: skip
            assert card["score"] == pytest.approx(float(model.predict(theirs)[0]), abs=1e-12)
