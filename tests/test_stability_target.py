"""The stability target of STABLE (M9-1 Tier 2, ADR-0014): a draw (patient, row t, panel P) is
stable iff every lab of P recorded at t has an earlier recorded value of that lab and
|x_t - x_prev| <= max(abs_tol_lab, relative_tol x |x_prev|). A label, never a feature.
Hand-built records only; every expected value is worked by hand in the comments."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sepsis.config import load_yaml
from sepsis.data.columns import LABS
from sepsis.data.panels import PANELS_CONFIG
from sepsis.labels.stability import (
    StabilityTolerances,
    load_stability_tolerances,
    stable_draws,
    within_tolerance,
)

PANELS = load_yaml(PANELS_CONFIG)
# Hand-set tolerances for the tests: Creatinine abs 0.2, Lactate abs 0.5, every other lab abs 1.
TOL = StabilityTolerances(
    relative=0.10, absolute={lab: 1.0 for lab in LABS} | {"Creatinine": 0.2, "Lactate": 0.5}
)


def _record(rows: dict[tuple[str, int], dict[str, float]], n: int = 6) -> pd.DataFrame:
    pids = sorted({pid for pid, _ in rows})
    table = pd.DataFrame(
        {"patient_id": np.repeat(pids, n), "hour": np.tile(np.arange(n), len(pids))}
    )
    for lab in LABS:
        table[lab] = np.nan
    for (pid, hour), values in rows.items():
        for lab, value in values.items():
            table.loc[(table["patient_id"] == pid) & (table["hour"] == hour), lab] = value
    return table


def _stable(table: pd.DataFrame) -> dict[tuple[str, int, str], bool]:
    return {
        (pid, int(t), panel): bool(s)
        for pid, t, panel, s in table[["patient_id", "t", "panel", "stable"]].itertuples(
            index=False
        )
    }


def test_the_first_draw_of_a_panel_is_never_stable() -> None:
    out = _stable(stable_draws(_record({("P1", 2): {"Lactate": 2.0}}), PANELS, TOL))
    assert out == {("P1", 2, "LACTATE"): False}


def test_a_repeat_within_the_absolute_tolerance_is_stable() -> None:
    # Lactate 2.0 then 2.4: |0.4| <= max(0.5, 0.2) -> stable. Then 3.0: |0.6| > max(0.5, 0.24).
    record = _record(
        {("P1", 1): {"Lactate": 2.0}, ("P1", 3): {"Lactate": 2.4}, ("P1", 4): {"Lactate": 3.0}}
    )
    out = _stable(stable_draws(record, PANELS, TOL))
    assert out == {
        ("P1", 1, "LACTATE"): False,
        ("P1", 3, "LACTATE"): True,
        ("P1", 4, "LACTATE"): False,
    }


def test_the_relative_tolerance_takes_over_for_large_values() -> None:
    # Creatinine 5.0 then 5.45: |0.45| <= max(0.2, 0.5) -> stable; 5.45 then 6.1:
    # |0.65| > max(0.2, 0.545) -> not stable. At 1.0 -> 1.15: |0.15| <= max(0.2, 0.1) (absolute).
    record = _record(
        {
            ("P1", 0): {"Creatinine": 5.0},
            ("P1", 1): {"Creatinine": 5.45},
            ("P1", 2): {"Creatinine": 6.1},
            ("P2", 0): {"Creatinine": 1.0},
            ("P2", 3): {"Creatinine": 1.15},
        }
    )
    out = _stable(stable_draws(record, PANELS, TOL))
    assert out[("P1", 1, "CHEM")] is True
    assert out[("P1", 2, "CHEM")] is False
    assert out[("P2", 3, "CHEM")] is True


def test_a_change_exactly_at_the_tolerance_is_stable() -> None:
    # Lactate 1.0 -> 1.5: |0.5| <= max(0.5, 0.1), equality counts as stable.
    record = _record({("P1", 0): {"Lactate": 1.0}, ("P1", 1): {"Lactate": 1.5}})
    assert _stable(stable_draws(record, PANELS, TOL))[("P1", 1, "LACTATE")] is True


def test_every_lab_recorded_at_the_draw_needs_a_previous_value() -> None:
    # CBC at row 3: WBC has a previous value (10 -> 10.5 stable), Hgb has none -> not stable.
    # At row 5: WBC 10.5 -> 10.6 and Hgb 9 -> 9.2, both within tolerance -> stable.
    record = _record(
        {
            ("P1", 1): {"WBC": 10.0},
            ("P1", 3): {"WBC": 10.5, "Hgb": 9.0},
            ("P1", 5): {"WBC": 10.6, "Hgb": 9.2},
        }
    )
    out = _stable(stable_draws(record, PANELS, TOL))
    assert out == {("P1", 1, "CBC"): False, ("P1", 3, "CBC"): False, ("P1", 5, "CBC"): True}


def test_a_lab_not_recorded_at_the_draw_is_not_judged() -> None:
    # CBC at row 4 has only WBC (8 -> 8.5, stable); Hgb (never recorded) is not part of the draw.
    record = _record({("P1", 0): {"WBC": 8.0}, ("P1", 4): {"WBC": 8.5}})
    assert _stable(stable_draws(record, PANELS, TOL))[("P1", 4, "CBC")] is True


def test_one_unstable_lab_makes_the_draw_unstable() -> None:
    # WBC 8 -> 8.5 stable, Hgb 10 -> 12 (|2| > max(1, 1)) -> the CBC draw is not stable.
    record = _record({("P1", 0): {"WBC": 8.0, "Hgb": 10.0}, ("P1", 2): {"WBC": 8.5, "Hgb": 12.0}})
    assert _stable(stable_draws(record, PANELS, TOL))[("P1", 2, "CBC")] is False


def test_previous_values_never_cross_patients() -> None:
    # P2's first Lactate equals P1's last, but P2 has no earlier value of its own.
    record = _record({("P1", 4): {"Lactate": 2.0}, ("P2", 0): {"Lactate": 2.0}})
    out = _stable(stable_draws(record, PANELS, TOL))
    assert out[("P2", 0, "LACTATE")] is False


def test_the_previous_value_is_the_latest_earlier_one() -> None:
    # Lactate 1.0 (row 0), 4.0 (row 1), 4.2 (row 3): row 3 compares with 4.0 -> stable.
    record = _record(
        {("P1", 0): {"Lactate": 1.0}, ("P1", 1): {"Lactate": 4.0}, ("P1", 3): {"Lactate": 4.2}}
    )
    assert _stable(stable_draws(record, PANELS, TOL))[("P1", 3, "LACTATE")] is True


def test_panels_are_judged_apart_and_draws_sorted() -> None:
    record = _record(
        {("P1", 0): {"Lactate": 1.0, "WBC": 5.0}, ("P1", 1): {"Lactate": 1.1, "WBC": 9.0}}
    )
    table = stable_draws(record, PANELS, TOL)
    assert list(table.columns) == ["patient_id", "t", "panel", "stable"]
    assert list(zip(table["t"], table["panel"], strict=True)) == [
        (0, "LACTATE"),
        (0, "CBC"),
        (1, "LACTATE"),
        (1, "CBC"),
    ]
    assert list(table["stable"]) == [False, False, True, False]


def test_within_tolerance_compares_against_any_given_previous_values() -> None:
    # The replay judges against the last *shown* value: the same rule with another previous.
    now = pd.DataFrame({"Lactate": [2.0, 2.0, np.nan], "pH": [np.nan, 7.3, np.nan]})
    prev = pd.DataFrame({"Lactate": [2.4, 2.4, 1.0], "pH": [np.nan, np.nan, 7.3]})
    # row 0: Lactate |0.4| ok -> stable; row 1: pH recorded with nothing before -> not; row 2:
    # nothing recorded -> not a draw of these labs, never stable.
    assert list(within_tolerance(now, prev, ["Lactate", "pH"], TOL)) == [True, False, False]


# --- The config ---------------------------------------------------------------------------------


def test_the_project_tolerances_name_every_lab_once() -> None:
    tol = load_stability_tolerances(load_yaml(Path("configs/stability.yaml"))["stable"])
    assert set(tol.absolute) == set(LABS)
    assert tol.relative == 0.10
    assert all(v > 0 for v in tol.absolute.values())


@pytest.mark.parametrize(
    "change",
    [
        {"relative_tol": -0.1},
        {"relative_tol": True},
        {"abs_tol": {"Lactate": 0.5}},  # labs missing
        {"provenance": "data"},
        {"extra": 1},
    ],
)
def test_bad_tolerances_are_refused(change) -> None:
    raw = dict(load_yaml(Path("configs/stability.yaml"))["stable"]) | change
    with pytest.raises(ValueError):
        load_stability_tolerances(raw)


def test_a_negative_absolute_tolerance_is_refused() -> None:
    raw = dict(load_yaml(Path("configs/stability.yaml"))["stable"])
    raw["abs_tol"] = dict(raw["abs_tol"]) | {"Lactate": -0.1}
    with pytest.raises(ValueError, match="Lactate"):
        load_stability_tolerances(raw)
