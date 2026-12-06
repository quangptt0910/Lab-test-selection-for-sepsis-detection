"""The demo export (`sepsis.demo.export`): patient pick, the 'why' reasons and the hours table.
Hand-built tables and toy records only; the real-data smoke test is slow and skips without data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from feature_toy import toy_record
from lightgbm import LGBMRegressor
from test_replay_engine import RulePolicy, _replay

from sepsis.data.panels import PANEL_NAMES
from sepsis.demo.export import (
    answers_table,
    contributions,
    hours_table,
    pick_patients,
    top_contributions,
)
from sepsis.demo.record import RecordingPolicy, replay_codes
from sepsis.labels.utility import LABEL_COLUMNS

# --- pick_patients --------------------------------------------------------------------------------


def _patients() -> pd.DataFrame:
    rows = [
        # patient_id, n_hours, septic, t_sepsis
        ("A_01", 40, 1, 20.0),  # eligible
        ("A_02", 40, 1, 11.0),  # onset too early
        ("A_03", 20, 1, 15.0),  # too short
        ("A_04", 60, 1, 12.0),  # eligible (onset exactly at the minimum)
        ("A_05", 30, 1, 25.0),  # eligible
        ("A_06", 24, 0, np.nan),  # eligible (exactly min_hours)
        ("A_07", 23, 0, np.nan),  # too short
        ("A_08", 50, 0, np.nan),  # eligible
        ("A_09", 70, 0, np.nan),  # eligible
    ]
    return pd.DataFrame(rows, columns=["patient_id", "n_hours", "septic", "t_sepsis"])


PICK = {"septic": 2, "non_septic": 2, "min_hours": 24, "min_onset_hour": 12}


def test_pick_is_stratified_and_respects_the_minimums() -> None:
    picked = pick_patients(_patients(), **PICK, seed=0)
    assert len(picked) == len(set(picked)) == 4
    assert set(picked) <= {"A_01", "A_04", "A_05", "A_06", "A_08", "A_09"}
    assert len(set(picked) & {"A_01", "A_04", "A_05"}) == 2
    assert len(set(picked) & {"A_06", "A_08", "A_09"}) == 2


def test_pick_is_seeded() -> None:
    assert pick_patients(_patients(), **PICK, seed=3) == pick_patients(_patients(), **PICK, seed=3)
    draws = {tuple(pick_patients(_patients(), **PICK, seed=s)) for s in range(20)}
    assert len(draws) > 1  # the seed changes the pick or the bed order


def test_pick_does_not_depend_on_the_table_order() -> None:
    shuffled = _patients().sample(frac=1.0, random_state=1)
    assert pick_patients(shuffled, **PICK, seed=5) == pick_patients(_patients(), **PICK, seed=5)


def test_pick_refuses_when_too_few_patients_qualify() -> None:
    with pytest.raises(ValueError, match="septic"):
        pick_patients(_patients(), **{**PICK, "septic": 4}, seed=0)
    with pytest.raises(ValueError, match="non-septic"):
        pick_patients(_patients(), **{**PICK, "non_septic": 4}, seed=0)


# --- Reasons: LightGBM contributions --------------------------------------------------------------


def test_contributions_plus_bias_equal_the_prediction() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["HR", "MAP", "Lactate"])
    X.loc[::7, "Lactate"] = np.nan  # LightGBM's own NaN handling
    y = X["HR"].to_numpy() - 0.5 * X["MAP"].to_numpy() + rng.normal(scale=0.1, size=200)
    booster = LGBMRegressor(n_estimators=20, verbose=-1).fit(X, y).booster_
    contrib = contributions(booster, X)
    assert list(contrib.columns) == ["HR", "MAP", "Lactate", "bias"]
    np.testing.assert_allclose(contrib.sum(axis=1), booster.predict(X), atol=1e-9)


def test_top_contributions_are_the_largest_positive_pushes() -> None:
    contrib = pd.DataFrame(
        {
            "a": [0.3, -1.0, 0.2],
            "b": [-0.5, -1.0, 0.2],  # tie with a in row 2: column order wins
            "c": [0.1, 0.05, 0.0],
            "d": [0.2, 0.0, 0.1],
            "bias": [9.0, 9.0, 9.0],  # never a reason
        }
    )
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "c": [7.0, 8.0, 9.0], "d": 0.0})
    out = top_contributions(contrib, X, k=2)
    assert out["reason_1"].tolist() == ["a", "c", "a"]
    assert out["reason_2"].tolist() == ["d", None, "b"]  # row 1: d is 0, not a push up
    assert out["reason_1_contrib"].tolist() == [0.3, 0.05, 0.2]
    assert out["reason_1_value"].tolist() == [1.0, 8.0, 3.0]
    assert np.isnan(out.loc[1, "reason_2_contrib"]) and np.isnan(out.loc[1, "reason_2_value"])


# --- The hours table ------------------------------------------------------------------------------


def _recorded():  # noqa: ANN202
    hours = toy_record()
    recorder = RecordingPolicy(RulePolicy())
    result = _replay(hours, recorder)
    return recorder.table(replay_codes(hours["patient_id"])), result


BEDS = {"A_1": "Bed 01", "B_2": "Bed 02"}
BANDS = {"threshold": 1.5, "medium_margin": 0.5, "half_range": 1.0}


def test_hours_table_has_no_label_or_identity_columns() -> None:
    recorded, result = _recorded()
    table = hours_table(recorded, result.requests, policy="MODEL", beds=BEDS, **BANDS)
    forbidden = {*LABEL_COLUMNS, "SepsisLabel", "hospital", "patient_id", "septic", "t_sepsis"}
    assert not forbidden & set(table.columns)
    assert set(table["bed"]) == {"Bed 01", "Bed 02"}
    assert (table["policy"] == "MODEL").all()


def test_hours_table_bands_follow_the_alarm_and_requests_carry_their_status() -> None:
    recorded, result = _recorded()
    table = hours_table(recorded, result.requests, policy="MODEL", beds=BEDS, **BANDS)
    assert ((table["band"] == "HIGH") == (table["alarm"] == 1)).all()
    by_bed = result.requests.assign(bed=result.requests["patient_id"].map(BEDS))
    for panel in PANEL_NAMES:
        mine = by_bed[by_bed["panel"] == panel].set_index(["bed", "hour"])["status"]
        got = table.set_index(["bed", "hour"])[f"status_{panel}"].dropna()
        assert got.sort_index().to_dict() == mine.sort_index().to_dict()


def test_hours_table_takes_reasons_row_by_row() -> None:
    recorded, result = _recorded()
    reasons = pd.DataFrame({"reason_1": [f"r{i}" for i in range(len(recorded))]})
    table = hours_table(
        recorded, result.requests, policy="MODEL", beds=BEDS, reasons=reasons, **BANDS
    )
    first = recorded.assign(reason_1=reasons["reason_1"]).iloc[5]
    row = table[(table["bed"] == BEDS[first["patient_id"]]) & (table["hour"] == first["hour"])]
    assert row["reason_1"].item() == first["reason_1"]


def test_answers_table_names_beds_not_patients() -> None:
    patients = _patients()
    answers = answers_table(patients, {"A_01": "Bed 02", "A_06": "Bed 01"})
    assert list(answers.columns) == ["bed", "septic", "onset_hour"]
    assert answers["bed"].tolist() == ["Bed 01", "Bed 02"]
    assert answers["septic"].tolist() == [0, 1]
    assert np.isnan(answers.loc[0, "onset_hour"]) and answers.loc[1, "onset_hour"] == 20.0


# --- Slow: a two-patient export from the real data ------------------------------------------------


@pytest.mark.slow
def test_a_two_patient_export_from_the_real_data(tmp_path: Path) -> None:
    from sepsis.config import load_yaml
    from sepsis.demo.export import DEMO_CONFIG, export
    from sepsis.eval.run_experiment import RunRefusedError

    cfg = load_yaml(DEMO_CONFIG)
    if not (Path("experiments/runs") / cfg["source_run"]).is_dir():
        pytest.skip("source run folder not found")
    cfg = {**cfg, "patients": {**cfg["patients"], "septic": 1, "non_septic": 1}}
    try:
        meta = export(cfg, tmp_path)
    except (FileNotFoundError, RunRefusedError) as err:
        pytest.skip(f"real data or VoI cache not found: {err}")
    hours = pd.read_parquet(tmp_path / "hours.parquet")
    answers = pd.read_parquet(tmp_path / "answers.parquet")
    assert meta["patients"] == 2
    assert set(hours["policy"]) == {"MODEL", "DOCTORS"}
    assert set(hours["bed"]) == set(answers["bed"]) == {"Bed 01", "Bed 02"}
    assert sorted(answers["septic"]) == [0, 1]
    assert not {*LABEL_COLUMNS, "SepsisLabel", "patient_id"} & set(hours.columns)
