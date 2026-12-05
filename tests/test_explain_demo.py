"""Demo patient selection of M8-2 (`sepsis.explain.demo`): fixed rules, never picked by hand.
Hand-built table; no patient data."""

import pandas as pd
import pytest

from sepsis.config import load_yaml
from sepsis.explain.demo import RULES, flip_candidates, select_demo_patients
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants

C = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))  # dt_early -12, dt_late 3


def _table():
    """Septic: 14 rows, label 1 from row 2 (t_sepsis 8, dt = row - 8; rows 12, 13 not scored).
    s1: alarm at row 4 (dt -4, lead 4). s2: alarm at row 1 (dt -7, lead 7). s3: alarm at row 0
    (dt -8, lead 8). s4 and s5: no alarm, max score on a scored hour (row 11, dt 3) 0.4 and 0.9
    (closest miss s5); s4 scores 5.0 at row 13 (dt 5), which the scorer ignores.
    n1: 2 alarm hours, n2: 3 alarm hours, n3: 3 alarm hours (tie with n2: lower id n2)."""
    sep = [0, 0] + [1] * 12
    spec = {
        "s1": (sep, [4], 0.1),
        "s2": (sep, [1], 0.1),
        "s3": (sep, [0], 0.1),
        "s4": (sep, [], 0.4),
        "s5": (sep, [], 0.9),
        "n1": ([0] * 6, [1, 2], 0.1),
        "n2": ([0] * 6, [0, 2, 4], 0.1),
        "n3": ([0] * 6, [1, 3, 5], 0.1),
    }
    labels, preds = [], []
    for pid, (label, alarms, top) in spec.items():
        n = len(label)
        score = [top if h == n - 3 else 0.0 for h in range(n)]
        if pid == "s4":
            score[13] = 5.0
        alarm = [1 if h in alarms else 0 for h in range(n)]
        labels.append(pd.DataFrame({"patient_id": pid, "hour": range(n), "SepsisLabel": label}))
        preds.append(
            pd.DataFrame({"patient_id": pid, "hour": range(n), "score": score, "alarm": alarm})
        )
    return pd.concat(labels, ignore_index=True), pd.concat(preds, ignore_index=True)


def test_each_category_follows_its_rule() -> None:
    labels, preds = _table()
    picked = select_demo_patients(labels, preds, C, RULES)
    assert picked["early_catch"] == {"patient_id": "s3", "hour": 0}  # largest lead, 8 h
    assert picked["miss"] == {"patient_id": "s5", "hour": 11}  # highest max score, at its row
    assert picked["false_alarm"] == {"patient_id": "n2", "hour": 0}  # most alarm hours, lower id


def test_an_empty_category_is_none() -> None:
    labels, preds = _table()
    only_healthy = preds["patient_id"].str.startswith("n")
    picked = select_demo_patients(labels[only_healthy], preds[only_healthy], C, RULES)
    assert picked["early_catch"] is None and picked["miss"] is None


def test_flip_candidates_are_alarmed_patients_by_id_at_their_first_alarm() -> None:
    _, preds = _table()
    assert flip_candidates(preds, limit=3) == [
        {"patient_id": "n1", "hour": 1},
        {"patient_id": "n2", "hour": 0},
        {"patient_id": "n3", "hour": 1},
    ]


def test_an_unknown_rule_is_refused() -> None:
    labels, preds = _table()
    with pytest.raises(ValueError, match="rule"):
        select_demo_patients(labels, preds, C, {**RULES, "miss": "by_hand"})
