"""Alarm burden of M8-2 (`sepsis.eval.burden`, issue #98 C): alarm episodes, share ever alarmed,
re-alarm rate, NNE at first and every crossing, false-alarm hours, detected share and lead time.
One hand-worked table; no patient data."""

import numpy as np
import pandas as pd
import pytest

from sepsis.config import load_yaml
from sepsis.eval.bootstrap import measure_parts
from sepsis.eval.burden import alarm_episodes, burden_points, episodes_of, scored_episodes
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants

C = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))  # dt_early -12, dt_late 3
IDENTITY = (0.0, 1.0)


def _table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """s1, s2 septic: 14 rows, SepsisLabel 1 from row 2 (t_sepsis 8, dt = row - 8; rows 12, 13
    have dt 4, 5 > dt_late: not scored). s1 alarms at rows 1, 2, 5, 6, 7, 13: episodes {1, 2},
    {5, 6, 7} (start on scored hours) and {13} (starts after dt_late, not scored); first alarm dt
    -7 (detected, lead 7 h). s2 never alarms (missed). n1, n2 non-septic, 24 rows each: n1 alarms
    at rows 3, 10, 11 (2 episodes, 3 alarm hours), n2 never."""
    septic_label = [0, 0] + [1] * 12
    rows = {
        "n1": ([0] * 24, [1 if h in (3, 10, 11) else 0 for h in range(24)]),
        "n2": ([0] * 24, [0] * 24),
        "s1": (septic_label, [1 if h in (1, 2, 5, 6, 7, 13) else 0 for h in range(14)]),
        "s2": (septic_label, [0] * 14),
    }
    labels, preds = [], []
    for pid, (label, alarm) in rows.items():
        keys = {"patient_id": pid, "hour": range(len(label))}
        labels.append(pd.DataFrame({**keys, "SepsisLabel": label}))
        preds.append(pd.DataFrame({**keys, "score": np.asarray(alarm, float), "alarm": alarm}))
    return pd.concat(labels, ignore_index=True), pd.concat(preds, ignore_index=True)


def test_an_episode_is_a_run_of_consecutive_alarm_rows() -> None:
    _, preds = _table()
    assert alarm_episodes(preds).to_dict() == {"n1": 2, "n2": 0, "s1": 3, "s2": 0}


def test_scored_episodes_start_on_scored_hours_only() -> None:
    # s1's episode starting at row 13 (dt 5 > dt_late 3) is left out.
    labels, preds = _table()
    assert scored_episodes(labels, preds, C).to_dict() == {"n1": 2, "n2": 0, "s1": 2, "s2": 0}


def test_an_episode_starting_at_dt_late_is_scored() -> None:
    labels, preds = _table()
    preds.loc[(preds["patient_id"] == "s1") & (preds["hour"] == 11), "alarm"] = 1  # dt 3
    assert scored_episodes(labels, preds, C)["s1"] == 3


def test_episodes_do_not_depend_on_row_order() -> None:
    _, preds = _table()
    shuffled = preds.sample(frac=1, random_state=0)
    assert alarm_episodes(shuffled).to_dict() == {"n1": 2, "n2": 0, "s1": 3, "s2": 0}


def test_episodes_never_join_across_patients() -> None:
    # a's last row and b's first row both alarm: two episodes, not one.
    preds = pd.DataFrame(
        {"patient_id": ["a", "a", "b", "b"], "hour": [0, 1, 0, 1], "alarm": [0, 1, 1, 0]}
    )
    assert alarm_episodes(preds).to_dict() == {"a": 1, "b": 1}


def _points(labels: pd.DataFrame, preds: pd.DataFrame) -> dict:
    parts = measure_parts(labels, preds, C, IDENTITY)
    return burden_points(
        parts,
        episodes_of(alarm_episodes(preds), parts),
        episodes_of(scored_episodes(labels, preds, C), parts),
    )


def test_burden_points_of_the_hand_worked_table() -> None:
    out = _points(*_table())
    assert out["patients"] == 4
    assert out["alarmed_share"] == pytest.approx(0.5)  # s1, n1 of 4
    assert out["alarm_episodes"] == 5
    assert out["episodes_per_alarmed_patient"] == pytest.approx(2.5)  # 5 / 2
    assert out["re_alarm_rate"] == pytest.approx(1.5)  # (5 - 2) / 2: episodes after the first
    assert out["patient_ppv"] == pytest.approx(0.5)  # 1 detected / 2 alarmed
    assert out["nne_first_crossing"] == pytest.approx(2.0)
    assert out["scored_alarm_episodes"] == 4  # n1's 2 + s1's 2; s1's row-13 episode left out
    assert out["episodes_per_detected_septic_patient"] == pytest.approx(4.0)  # 4 / 1 detected
    assert "nne_every_crossing" not in out
    assert out["false_alarm_hours_per_patient_day"] == pytest.approx(1.5)  # 3 / (48 / 24)
    assert out["detected_share"] == pytest.approx(0.5)
    assert out["lead_h_median"] == pytest.approx(7.0)


def test_without_an_alarm_the_ratios_are_none() -> None:
    labels, preds = _table()
    out = _points(labels, preds.assign(alarm=0))
    assert out["alarmed_share"] == 0
    assert out["re_alarm_rate"] is None and out["episodes_per_alarmed_patient"] is None
    assert out["patient_ppv"] is None and out["nne_first_crossing"] is None
    assert out["episodes_per_detected_septic_patient"] is None
    assert out["lead_h_median"] is None


def test_episodes_must_cover_the_parts_patients() -> None:
    labels, preds = _table()
    parts = measure_parts(labels, preds, C, IDENTITY)
    with pytest.raises(ValueError, match="patients"):
        episodes_of(alarm_episodes(preds[preds["patient_id"] != "n2"]), parts)
