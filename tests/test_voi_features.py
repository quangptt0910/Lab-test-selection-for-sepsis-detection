"""VoI model inputs (M6-2): the feature row at the decision row t of each panel's *without* view.

The without view of panel P hides P's values recorded in its look-back window (t - L_P, t] and
after t; everything else is as recorded, unmasked (ADR-0010 §3). That is the state a VoI target
assumes, so it is what the VoI model of P learns from. Toy records only.
"""

import numpy as np
import pandas as pd
import pytest
from feature_toy import toy_record

from sepsis.config import CLEANING_CONFIG, FEATURES_CONFIG, load_yaml
from sepsis.data.clean import clean
from sepsis.data.columns import LABS, present
from sepsis.data.panels import PANEL_NAMES, PANELS_CONFIG
from sepsis.data.view import KEYS, as_recorded_reveal_rows, view_table
from sepsis.features.builder import build_features
from sepsis.labels.voi import counterfactual_reveal_rows, make_copies
from sepsis.labels.voi_features import decision_feature_rows

CLEANING = load_yaml(CLEANING_CONFIG)
PANELS = load_yaml(PANELS_CONFIG)
FEATURES = load_yaml(FEATURES_CONFIG)


def _record() -> pd.DataFrame:
    record = clean(toy_record(), CLEANING)
    return record[record["patient_id"] == "A_1"].reset_index(drop=True)


def _hand_without(record: pd.DataFrame, t: int, panel: str) -> pd.Series:
    """The without-view feature row at t, built by plain loops independent of the module."""
    upto = record[record["hour"] <= t].reset_index(drop=True)
    lookback = PANELS["panels"][panel]["lookback_rows"]
    mine = set(PANELS["panels"][panel]["labs"])
    reveal = upto[KEYS].copy()
    for lab in present(LABS, upto.columns):
        rows = []
        for r, value in zip(upto["hour"], upto[lab], strict=True):
            hidden = lab in mine and r > t - lookback
            rows.append(np.nan if np.isnan(value) or hidden else r + 1.0)
        reveal[lab] = rows
    built = build_features(view_table(upto, reveal), FEATURES, panels_config=PANELS)
    return built[built["hour"] == t].iloc[0]


def _rows(record: pd.DataFrame, ts: list[int]) -> pd.DataFrame:
    decisions = pd.DataFrame({"patient_id": "A_1", "t": ts})
    return decision_feature_rows(record, decisions, panels_config=PANELS, features_config=FEATURES)


def test_one_row_per_decision_row_and_panel_keyed_by_the_real_patient() -> None:
    rows = _rows(_record(), [3, 9, 15])
    assert list(rows.columns[:3]) == ["patient_id", "t", "panel"]
    assert len(rows) == 3 * len(PANEL_NAMES)
    assert set(rows["patient_id"]) == {"A_1"}
    assert not rows.duplicated(["patient_id", "t", "panel"]).any()
    assert "hour" not in rows.columns


@pytest.mark.parametrize("panel", ["LACTATE", "CBC", "CHEM"])
def test_each_row_equals_an_independent_build_of_the_without_view(panel: str) -> None:
    record = _record()
    rows = _rows(record, [5, 13, 20])  # overlapping windows of one patient
    for t in (5, 13, 20):
        expected = _hand_without(record, t, panel)
        mine = rows[(rows["t"] == t) & (rows["panel"] == panel)].iloc[0]
        columns = [c for c in expected.index if c not in KEYS]
        pd.testing.assert_series_equal(
            mine[columns].astype(float), expected[columns].astype(float), check_names=False
        )


def test_rows_after_t_change_nothing() -> None:
    record = _record()
    t = 10
    changed = record.copy()
    later = changed["hour"] > t
    labs = present(LABS, changed.columns)
    changed.loc[later, labs] = 1.0  # values everywhere after t
    changed.loc[later, "HR"] = 200.0
    a, b = _rows(record, [t]), _rows(changed, [t])
    pd.testing.assert_frame_equal(a, b)


def test_where_the_window_is_empty_the_row_is_the_as_recorded_row() -> None:
    record = _record()
    t = 15
    lab_cols = present(PANELS["panels"]["LACTATE"]["labs"], record.columns)
    window = (record["hour"] > t - PANELS["panels"]["LACTATE"]["lookback_rows"]) & (
        record["hour"] <= t
    )
    record.loc[window, lab_cols] = np.nan  # LACTATE unavailable at t: nothing to hide
    upto = record[record["hour"] <= t].reset_index(drop=True)
    delay = PANELS["reveal_delay_rows"]
    built = build_features(
        view_table(upto, as_recorded_reveal_rows(upto, delay)), FEATURES, panels_config=PANELS
    )
    expected = built[built["hour"] == t].iloc[0]
    rows = _rows(record, [t])
    mine = rows[rows["panel"] == "LACTATE"].iloc[0]
    columns = [c for c in expected.index if c not in KEYS]
    pd.testing.assert_series_equal(
        mine[columns].astype(float), expected[columns].astype(float), check_names=False
    )


def _masked_rows(record: pd.DataFrame, ts: list[int], p: float) -> pd.DataFrame:
    decisions = pd.DataFrame({"patient_id": "A_1", "t": ts})
    return decision_feature_rows(
        record,
        decisions,
        panels_config=PANELS,
        features_config=FEATURES,
        base_masking_p=p,
        masking_seed=1,
    )


@pytest.mark.parametrize("panel", ["LACTATE", "CBC", "CHEM"])
def test_the_input_state_at_t_is_the_targets_without_state_at_t(panel: str) -> None:
    # The VoI target of (t, P) is built on copies of rows 0 .. t + 12 under the base mask; the
    # model input of (t, P) must be the feature row at t of that same without view.
    record = _record()
    ts = [5, 13, 20]
    rows = _masked_rows(record, ts, p=0.7)
    copies = make_copies(record, pd.DataFrame({"patient_id": "A_1", "t": ts}), horizon=12)
    reveal = counterfactual_reveal_rows(
        copies, PANELS, panel, with_request=False, base_masking_p=0.7, masking_seed=1
    )
    built = build_features(view_table(copies.record, reveal), FEATURES, panels_config=PANELS)
    at_t = built[(copies.record["hour"].to_numpy() == copies.t)].reset_index(drop=True)
    unmasked = _rows(record, ts)
    moved = False
    for i, t in enumerate(ts):
        expected = at_t.iloc[i]
        mine = rows[(rows["t"] == t) & (rows["panel"] == panel)].iloc[0]
        columns = [c for c in expected.index if c not in KEYS]
        pd.testing.assert_series_equal(
            mine[columns].astype(float), expected[columns].astype(float), check_names=False
        )
        plain = unmasked[(unmasked["t"] == t) & (unmasked["panel"] == panel)].iloc[0]
        moved |= not mine[columns].astype(float).equals(plain[columns].astype(float))
    assert moved  # the mask changed some input state


def test_base_masking_at_zero_gives_the_unmasked_rows() -> None:
    record = _record()
    pd.testing.assert_frame_equal(_masked_rows(record, [5, 13], p=0.0), _rows(record, [5, 13]))


def test_no_decision_rows_gives_an_empty_table() -> None:
    rows = decision_feature_rows(
        _record(),
        pd.DataFrame({"patient_id": pd.Series(dtype=object), "t": pd.Series(dtype=int)}),
        panels_config=PANELS,
        features_config=FEATURES,
    )
    assert rows.empty
    assert list(rows.columns[:3]) == ["patient_id", "t", "panel"]


# --- Draw decisions (M6-3, ADR-0012): each panel only at its own draws ----------------------------


def _draw_decisions() -> pd.DataFrame:
    return pd.DataFrame(
        {"patient_id": "A_1", "t": [5, 13, 13, 20], "panel": ["CBC", "LACTATE", "CBC", "CHEM"]}
    )


def test_draw_decisions_give_each_panel_a_row_at_its_own_draws_only() -> None:
    decisions = _draw_decisions()
    rows = decision_feature_rows(
        _record(), decisions, panels_config=PANELS, features_config=FEATURES, scope="draw"
    )
    keys = ["patient_id", "t", "panel"]
    assert list(rows.columns[:3]) == keys
    expected = decisions.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(rows[keys], expected)


def test_a_draw_row_at_t_is_the_as_recorded_row() -> None:
    # Dropping the draw at t hides only row t's values, which the view at t cannot show yet
    # (they would reveal at t + 1), so the input at t is the as-recorded feature row.
    record = _record()
    rows = decision_feature_rows(
        record, _draw_decisions(), panels_config=PANELS, features_config=FEATURES, scope="draw"
    )
    delay = PANELS["reveal_delay_rows"]
    for t, panel in [(5, "CBC"), (13, "LACTATE"), (13, "CBC"), (20, "CHEM")]:
        upto = record[record["hour"] <= t].reset_index(drop=True)
        built = build_features(
            view_table(upto, as_recorded_reveal_rows(upto, delay)), FEATURES, panels_config=PANELS
        )
        expected = built[built["hour"] == t].iloc[0]
        mine = rows[(rows["t"] == t) & (rows["panel"] == panel)].iloc[0]
        columns = [c for c in expected.index if c not in KEYS]
        pd.testing.assert_series_equal(
            mine[columns].astype(float), expected[columns].astype(float), check_names=False
        )
