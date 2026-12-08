"""Never-skip rules (M9-1, ADR-0014 §4): measured on skipped draws, never enforced.

Each rule reads only what the replay showed at or before row t: the first alarm row (if it is at
or before t) and the latest shown value of a lab with the row it was recorded. Expected values
are worked by hand from the rule text in `never_skip.yaml`.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from sepsis.config import FEATURES_CONFIG, load_yaml
from sepsis.guideline.never_skip import (
    NEVER_SKIP_RULES,
    check_rules,
    load_never_skip_rules,
    protected_panels,
    rule_fires,
)

SOFA = load_yaml(FEATURES_CONFIG)["thresholds"]["sofa"]
RULES = load_never_skip_rules(NEVER_SKIP_RULES)
BY_ID = {r["rule_id"]: r for r in RULES}


def _table(**columns: list[float]) -> pd.DataFrame:
    """One row per (hypothetical) skipped draw; unset view columns are NaN (nothing shown)."""
    n = len(next(iter(columns.values())))
    base: dict[str, list[float]] = {"hour": [10.0] * n, "first_alarm": [np.nan] * n}
    for lab in ("Lactate", "Creatinine", "Bilirubin_total", "Platelets"):
        base[lab] = [np.nan] * n
        base[f"{lab}_row"] = [np.nan] * n
    return pd.DataFrame(base | columns)


def test_the_rule_file_has_the_five_rules_with_sources_and_provenance() -> None:
    assert sorted(r["action"]["panel"] for r in RULES) == sorted(
        ["LACTATE", "LACTATE", "CHEM", "LFT", "CBC"]
    )
    lactate = [r for r in RULES if r["action"]["panel"] == "LACTATE"]
    assert all(r["provenance"] == "guideline_statement" for r in lactate)
    assert all("Surviving Sepsis Campaign" in r["source"]["title"] for r in lactate)
    assert all(r["source"]["quote"] and "TODO" not in r["source"]["quote"] for r in lactate)
    sofa = [r for r in RULES if r["action"]["panel"] != "LACTATE"]
    assert all(r["provenance"] == "project_assumption" for r in sofa)


def test_lactate_after_alarm_fires_from_the_alarm_row_to_three_rows_after() -> None:
    rule = BY_ID["NSK-LACTATE-ALARM-01"]
    # first alarm at row 10; t = 9 (no alarm yet: the caller leaves it NaN) ... 14
    t = [9, 10, 11, 12, 13, 14]
    first = [np.nan, 10, 10, 10, 10, 10]
    fired = rule_fires(rule, _table(hour=t, first_alarm=first), SOFA)
    assert fired.tolist() == [False, True, True, True, True, False]


def test_lactate_after_alarm_does_not_fire_without_an_alarm() -> None:
    rule = BY_ID["NSK-LACTATE-ALARM-01"]
    assert rule_fires(rule, _table(hour=[3.0]), SOFA).tolist() == [False]


def test_lactate_repeat_fires_two_to_four_rows_after_an_elevated_draw() -> None:
    rule = BY_ID["NSK-LACTATE-REPEAT-01"]
    # shown lactate 2.5 recorded at row 5; t = 6 ... 10
    t = [6, 7, 8, 9, 10]
    fired = rule_fires(rule, _table(hour=t, Lactate=[2.5] * 5, Lactate_row=[5] * 5), SOFA)
    assert fired.tolist() == [False, True, True, True, False]


def test_lactate_repeat_needs_more_than_two_and_a_shown_value() -> None:
    rule = BY_ID["NSK-LACTATE-REPEAT-01"]
    table = _table(hour=[8, 8, 8], Lactate=[2.0, 2.01, np.nan], Lactate_row=[5, 5, np.nan])
    assert rule_fires(rule, table, SOFA).tolist() == [False, True, False]


@pytest.mark.parametrize(
    ("rule_id", "lab", "values", "expected"),
    [
        # renal: creatinine >= 1.2 scores a point (configs/features.yaml)
        ("NSK-SOFA-RENAL-01", "Creatinine", [1.19, 1.2, 4.0, np.nan], [False, True, True, False]),
        # liver: bilirubin >= 1.2
        ("NSK-SOFA-LIVER-01", "Bilirubin_total", [1.0, 1.2, np.nan], [False, True, False]),
        # coagulation: platelets < 150
        ("NSK-SOFA-COAG-01", "Platelets", [150.0, 149.0, 10.0, np.nan], [False, True, True, False]),
    ],
)
def test_a_sofa_rule_fires_when_the_shown_value_scores_a_point(
    rule_id, lab, values, expected
) -> None:
    n = len(values)
    table = _table(hour=[10.0] * n, **{lab: values, f"{lab}_row": [3.0] * n})
    assert rule_fires(BY_ID[rule_id], table, SOFA).tolist() == expected


def test_protected_panels_or_the_rules_per_panel() -> None:
    table = _table(
        hour=[10, 10, 10],
        first_alarm=[9, np.nan, np.nan],
        Creatinine=[np.nan, 2.0, np.nan],
        Creatinine_row=[np.nan, 4, np.nan],
    )
    out = protected_panels(RULES, table, SOFA)
    assert out["LACTATE"].tolist() == [True, False, False]
    assert out["CHEM"].tolist() == [False, True, False]
    assert not out["CBC"].any() and not out["LFT"].any()


def test_a_rule_reading_a_row_after_t_is_refused() -> None:
    table = _table(hour=[5], Lactate=[3.0], Lactate_row=[6])  # recorded after t: a leak
    with pytest.raises(ValueError, match="after"):
        rule_fires(BY_ID["NSK-LACTATE-REPEAT-01"], table, SOFA)
    late_alarm = _table(hour=[5], first_alarm=[6])
    with pytest.raises(ValueError, match="after"):
        rule_fires(BY_ID["NSK-LACTATE-ALARM-01"], late_alarm, SOFA)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(provenance="memory"),
        lambda r: r["action"].update(panel="BLOOD_CULTURE"),
        lambda r: r["condition"].update(type="anything"),
        lambda r: r["condition"].update(window_rows=[4, 2]),
        lambda r: r["source"].pop("quote"),
        lambda r: r.pop("rule_id"),
    ],
)
def test_a_malformed_rule_is_refused(change) -> None:
    rules = copy.deepcopy(RULES)
    change(rules[1])
    with pytest.raises(ValueError):
        check_rules(rules, SOFA)


def test_duplicate_rule_ids_are_refused() -> None:
    rules = copy.deepcopy(RULES)
    rules[1]["rule_id"] = rules[0]["rule_id"]
    with pytest.raises(ValueError, match="rule_id"):
        check_rules(rules, SOFA)
