"""Pure display helpers of the bedside demo (`sepsis.demo.view_model`). Hand-built tables only."""

import numpy as np
import pandas as pd
import pytest

from sepsis.demo.view_model import (
    bed_state,
    friendly_name,
    onset_window,
    panel_rows,
    risk_band,
    risk_index,
    trend,
    vital_axis,
    voi_bars,
    ward_rows,
)

# --- Risk band: HIGH is exactly the alarm (score > threshold, strictly) --------------------------


@pytest.mark.parametrize(
    ("score", "band"),
    [
        (0.011, "HIGH"),  # above the threshold: the alarm
        (0.010, "MEDIUM"),  # at the threshold: no alarm (strict), but within the margin
        (-0.005, "MEDIUM"),  # 0.01 - 0.02 = -0.01 < -0.005
        (-0.010, "LOW"),  # exactly threshold - margin: not above it
        (-0.300, "LOW"),
    ],
)
def test_risk_band_is_high_exactly_when_the_alarm_fires(score: float, band: str) -> None:
    assert risk_band(score, threshold=0.01, medium_margin=0.02) == band


def test_risk_index_puts_the_threshold_at_50_and_clips() -> None:
    # threshold 0.01, half range 0.04: 0.03 is half-way up -> 75; 0.05 is the top -> 100.
    assert risk_index(0.01, threshold=0.01, half_range=0.04) == pytest.approx(50.0)
    assert risk_index(0.03, threshold=0.01, half_range=0.04) == pytest.approx(75.0)
    assert risk_index(-0.01, threshold=0.01, half_range=0.04) == pytest.approx(25.0)
    assert risk_index(0.50, threshold=0.01, half_range=0.04) == 100.0
    assert risk_index(-0.50, threshold=0.01, half_range=0.04) == 0.0


# --- Trend arrow: score now vs `rows` rows ago ---------------------------------------------------


def test_trend_compares_with_the_score_rows_ago() -> None:
    history = [0.00, 0.10, 0.20, 0.05, 0.30]  # rows 0..4; 3 rows before row 4 is row 1 (0.10)
    assert trend(history, rows=3, min_change=0.01) == "up"  # 0.30 - 0.10 = 0.20
    assert trend([0.30, 0.0, 0.0, 0.10], rows=3, min_change=0.01) == "down"  # 0.10 - 0.30
    assert trend([0.10, 0.0, 0.0, 0.105], rows=3, min_change=0.01) == "flat"  # within 0.01


def test_trend_is_flat_without_enough_history() -> None:
    assert trend([0.0, 0.5, 0.9], rows=3, min_change=0.01) == "flat"
    assert trend([], rows=3, min_change=0.01) == "flat"


# --- Bed state: a patient whose record has ended is discharged -----------------------------------


def test_bed_state_is_discharged_after_the_last_recorded_row() -> None:
    assert bed_state(last_hour=9, t=0) == "in_icu"
    assert bed_state(last_hour=9, t=9) == "in_icu"
    assert bed_state(last_hour=9, t=10) == "discharged"


# --- Friendly names -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("column", "name"),
    [
        ("MAP_min_6", "Lowest MAP, last 6 h"),
        ("HR_max_6", "Highest heart rate, last 6 h"),
        ("hours_since_LACTATE", "Hours since last lactate"),
        ("Lactate", "Lactate"),
        ("partial_sofa", "Organ failure score (partial SOFA)"),
        ("ICULOS", "Hours in ICU"),
        ("some_new_column", "some_new_column"),  # unknown: shown as is
    ],
)
def test_friendly_name(column: str, name: str) -> None:
    assert friendly_name(column) == name


# --- Ward rows: one per bed at hour t, sorted by risk ---------------------------------------------


def _ward_hours() -> pd.DataFrame:
    """Three beds of one policy. Bed 02 leaves after row 1; Bed 03 alarms at row 2."""
    rows = [
        # bed, hour, score, alarm, requested
        ("Bed 01", 0, 0.00, 0, None),
        ("Bed 01", 1, 0.01, 0, "CBC"),
        ("Bed 01", 2, 0.02, 0, None),
        ("Bed 02", 0, 0.05, 1, None),
        ("Bed 02", 1, 0.06, 1, None),
        ("Bed 03", 0, -0.02, 0, None),
        ("Bed 03", 1, 0.00, 0, None),
        ("Bed 03", 2, 0.04, 1, "LACTATE"),
    ]
    return pd.DataFrame(rows, columns=["bed", "hour", "score", "alarm", "requested"])


def test_ward_rows_sort_alarms_first_then_by_score_and_discharged_last() -> None:
    out = ward_rows(
        _ward_hours(), t=2, threshold=0.03, medium_margin=0.02, trend_rows=2, min_change=0.01
    )
    assert out["bed"].tolist() == ["Bed 03", "Bed 01", "Bed 02"]
    assert out["state"].tolist() == ["in_icu", "in_icu", "discharged"]
    assert out["band"].tolist()[:2] == ["HIGH", "MEDIUM"]  # 0.04 > 0.03; 0.02 > 0.01
    assert out["trend"].tolist()[:2] == ["up", "up"]  # 0.04 vs -0.02; 0.02 vs 0.00
    assert out["suggestion"].tolist()[:2] == ["LACTATE", None]
    assert out["hours_in_icu"].tolist()[:2] == [3, 3]  # rows 0..2


def test_a_discharged_bed_keeps_its_last_state_but_no_suggestion() -> None:
    out = ward_rows(
        _ward_hours(), t=2, threshold=0.03, medium_margin=0.02, trend_rows=2, min_change=0.01
    ).set_index("bed")
    gone = out.loc["Bed 02"]
    assert gone["state"] == "discharged"
    assert gone["hours_in_icu"] == 2
    assert gone["suggestion"] is None
    assert gone["alarm"] == 0  # no live alarm for a patient who has left
    assert np.isnan(gone["score"])


# --- Patient screen: labs per panel, the answer-key window, VoI bars ------------------------------

PANEL_LABS = {"LACTATE": ["Lactate"], "CBC": ["WBC", "Platelets"]}


def _bed_history() -> pd.DataFrame:
    """One bed, rows 0..4: Lactate recorded at row 1 (shown from row 2), WBC at row 3 (shown
    from row 4); LACTATE requested at rows 1 and 3, CBC at row 3."""
    nan = np.nan
    return pd.DataFrame(
        {
            "hour": [0, 1, 2, 3, 4],
            "Lactate": [nan, nan, 2.5, 2.5, 2.5],
            "row_Lactate": [nan, nan, 1.0, 1.0, 1.0],
            "WBC": [nan, nan, nan, nan, 14.0],
            "row_WBC": [nan, nan, nan, nan, 3.0],
            "Platelets": nan,
            "row_Platelets": nan,
            "status_LACTATE": [None, "revealed", None, "nothing_new", None],
            "status_CBC": [None, None, None, "revealed", None],
        }
    )


def test_panel_rows_show_the_latest_revealed_values_and_the_last_request() -> None:
    rows = {r["panel"]: r for r in panel_rows(_bed_history(), t=4, panels=PANEL_LABS)}
    assert rows["LACTATE"]["labs"] == [("Lactate", 2.5, 3)]  # recorded row 1, now row 4
    assert rows["LACTATE"]["last_request"] == (3, "nothing_new")
    assert rows["CBC"]["labs"] == [("WBC", 14.0, 1)]  # Platelets never revealed: not listed
    assert rows["CBC"]["last_request"] == (3, "revealed")


def test_panel_rows_never_look_past_t() -> None:
    rows = {r["panel"]: r for r in panel_rows(_bed_history(), t=2, panels=PANEL_LABS)}
    assert rows["LACTATE"]["labs"] == [("Lactate", 2.5, 1)]
    assert rows["LACTATE"]["last_request"] == (1, "revealed")
    assert rows["CBC"]["labs"] == []
    assert rows["CBC"]["last_request"] is None


def test_panel_rows_freeze_hours_since_once_the_bed_is_discharged() -> None:
    # The record ends at row 4; at t = 10 the bed is discharged and the ages stay as at row 4.
    rows = {r["panel"]: r for r in panel_rows(_bed_history(), t=10, panels=PANEL_LABS)}
    assert rows["LACTATE"]["labs"] == [("Lactate", 2.5, 3)]
    assert rows["CBC"]["labs"] == [("WBC", 14.0, 1)]


def test_onset_window_is_the_scored_early_warning_window() -> None:
    # Onset row 30, the utility's dt_early -12 and dt_late 3: rows 18..33.
    assert onset_window(30.0, dt_early=-12, dt_late=3) == (18.0, 33.0)


def test_voi_bars_price_each_panel_at_lambda_times_cost() -> None:
    row = pd.Series({"voi_LACTATE": 0.004, "voi_CBC": -0.001})
    bars = voi_bars(row, lam=0.002, costs={"LACTATE": 1.0, "CBC": 2.0})
    assert bars == [("LACTATE", 0.004, 0.002, True), ("CBC", -0.001, 0.004, False)]


# --- Vital chart axis: the data and the normal range both fit, with padding ---------------------


def test_vital_axis_spans_the_values_and_the_normal_range() -> None:
    # Values 95..99, normal range 96..100: span 95..100, padded by 10% of 5 on each side.
    assert vital_axis([95.0, 99.0], low=96.0, high=100.0, pad_share=0.1) == (94.5, 100.5)


def test_vital_axis_with_one_sided_range_and_missing_values() -> None:
    # MAP 70..80 with only a lower bound 65: span 65..80, pad 1.5.
    assert vital_axis([70.0, np.nan, 80.0], low=65.0, high=None, pad_share=0.1) == (63.5, 81.5)


def test_vital_axis_without_values_or_range_is_none() -> None:
    assert vital_axis([np.nan], low=None, high=None, pad_share=0.1) is None


def test_vital_axis_never_has_zero_height() -> None:
    lo, hi = vital_axis([37.0, 37.0], low=None, high=None, pad_share=0.1)
    assert lo < 37.0 < hi
