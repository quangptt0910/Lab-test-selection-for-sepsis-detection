"""The demo's RecordingPolicy (`sepsis.demo.record`): it changes nothing about a replay and records
only what the Step shows (rows <= t, revealed labs). Toy records only (tests/feature_toy.py)."""

import numpy as np
import pandas as pd
import pytest
from feature_toy import toy_record
from test_replay_engine import CLEANING, PANELS, RulePolicy, _replay

from sepsis.action.baselines import AllPolicy
from sepsis.data.clean import clean
from sepsis.data.columns import LABS
from sepsis.data.panels import PANEL_NAMES
from sepsis.demo.record import RecordingPolicy, replay_codes
from sepsis.replay.baselines import AsRecordedPolicy
from sepsis.replay.reduce import KeepAllPolicy

KEYS = ["patient_id", "hour"]


def _same(a, b) -> None:  # noqa: ANN001
    pd.testing.assert_frame_equal(a.predictions, b.predictions)
    pd.testing.assert_frame_equal(a.requests, b.requests)
    pd.testing.assert_frame_equal(a.reveal_rows, b.reveal_rows)


@pytest.mark.parametrize(
    "make",
    [
        RulePolicy,
        AllPolicy,
        lambda: AsRecordedPolicy(PANELS),  # needs_record + bind must reach the inner policy
        lambda: KeepAllPolicy(PANELS),  # lookback_rows (1) must reach the engine
    ],
)
def test_recording_changes_nothing_about_the_replay(make) -> None:  # noqa: ANN001
    plain = _replay(toy_record(), make())
    recorder = RecordingPolicy(make())
    recorded = _replay(toy_record(), recorder)
    _same(plain, recorded)


def test_the_wrapper_forwards_name_needs_record_and_lookback() -> None:
    assert RecordingPolicy(AsRecordedPolicy(PANELS)).name == "AS_RECORDED"
    assert RecordingPolicy(AsRecordedPolicy(PANELS)).needs_record is True
    assert RecordingPolicy(AllPolicy()).needs_record is False
    assert RecordingPolicy(KeepAllPolicy(PANELS)).lookback_rows == 1
    assert RecordingPolicy(AllPolicy()).lookback_rows is None


def test_replay_codes_follow_the_engine_convention() -> None:
    # Sorted ids -> p000000, p000001, ... whatever the input order and repeats.
    assert replay_codes(["B_2", "A_1", "B_2", "A_10"]) == {
        "p000000": "A_1",
        "p000001": "A_10",
        "p000002": "B_2",
    }


def test_the_recording_holds_one_row_per_scored_patient_hour_with_the_engine_scores() -> None:
    recorder = RecordingPolicy(RulePolicy())
    result = _replay(toy_record(), recorder)
    table = recorder.table(replay_codes(toy_record()["patient_id"]))
    mine = table[[*KEYS, "score", "alarm"]].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(mine, result.predictions, check_dtype=False)


def test_the_recorded_requests_are_the_policy_answers() -> None:
    recorder = RecordingPolicy(RulePolicy())
    result = _replay(toy_record(), recorder)
    table = recorder.table(replay_codes(toy_record()["patient_id"])).set_index(KEYS)
    asked = result.requests.groupby(KEYS)["panel"].apply(
        lambda p: ",".join(x for x in PANEL_NAMES if x in set(p))
    )
    got = table["requested"].dropna()
    assert got.to_dict() == asked.to_dict()


def test_the_recording_holds_only_revealed_labs_recorded_before_t() -> None:
    hours = toy_record()
    recorder = RecordingPolicy(RulePolicy())
    result = _replay(hours, recorder)
    table = recorder.table(replay_codes(hours["patient_id"]))
    record = clean(hours, CLEANING).set_index(KEYS)
    reveal = result.reveal_rows.set_index(KEYS)
    labs = [lab for lab in LABS if lab in record.columns]
    checked = 0
    for _, row in table.iterrows():
        pid, t = row["patient_id"], int(row["hour"])
        for lab in labs:
            seen_at = row[f"row_{lab}"]
            if np.isnan(seen_at):
                assert np.isnan(row[lab])  # nothing revealed, nothing shown
                continue
            seen_at = int(seen_at)
            assert seen_at < t  # recorded at a row <= t - delay (delay 1)
            assert reveal.loc[(pid, seen_at), lab] <= t  # revealed by t
            assert row[lab] == record.loc[(pid, seen_at), lab]  # the recorded value
            checked += 1
    assert checked > 0  # the rule policy reveals something


def test_none_like_policy_records_no_labs() -> None:
    class Wait:
        name = "WAIT"

        def decide(self, step):  # noqa: ANN001, ANN202
            return {}

    recorder = RecordingPolicy(Wait())
    _replay(toy_record(), recorder)
    table = recorder.table(replay_codes(toy_record()["patient_id"]))
    labs = [lab for lab in LABS if lab in table.columns]
    assert table[labs].isna().all().all()
    assert table["requested"].isna().all()


class _FakeVoi:
    def __init__(self, k: float) -> None:
        self.k = k

    def voi(self, X: pd.DataFrame) -> np.ndarray:
        return self.k * X["HR"].fillna(0.0).to_numpy(dtype=float)


class _VoiLike(RulePolicy):
    """Any inner policy with `models[panel].voi(X)` and `feature_columns` gets voi_<panel>."""

    def __init__(self) -> None:
        super().__init__()
        self.models = {p: _FakeVoi(i + 1.0) for i, p in enumerate(PANEL_NAMES)}
        self.feature_columns = ["HR", "Resp"]


def test_a_voi_policy_has_its_per_panel_voi_recorded() -> None:
    recorder = RecordingPolicy(_VoiLike())
    _replay(toy_record(), recorder)
    table = recorder.table(replay_codes(toy_record()["patient_id"]))
    hr = table["HR"].fillna(0.0)
    for i, panel in enumerate(PANEL_NAMES):
        np.testing.assert_allclose(table[f"voi_{panel}"], (i + 1.0) * hr)


def test_a_policy_without_models_has_no_voi_columns() -> None:
    recorder = RecordingPolicy(RulePolicy())
    _replay(toy_record(), recorder)
    table = recorder.table(replay_codes(toy_record()["patient_id"]))
    assert not [c for c in table.columns if c.startswith("voi_")]
