"""VoI targets (M6-1, ADR-0010): decision rows, availability, the with/without views and the gain.

The acceptance test uses a stub risk model (score = the Lactate value in the view) on a hand-built
patient, with every expected gain worked out by hand from the official utility. Toy records only.
"""

import numpy as np
import pandas as pd
import pytest
from feature_toy import _patient, toy_record

from sepsis.config import CLEANING_CONFIG, FEATURES_CONFIG, load_yaml
from sepsis.data.clean import clean
from sepsis.data.columns import LABS, present
from sepsis.data.panels import PANEL_NAMES, PANELS_CONFIG
from sepsis.data.view import (
    KEYS,
    as_recorded_reveal_rows,
    mask_panel_draws,
    validate_reveal_rows,
    view_table,
)
from sepsis.features.builder import build_features
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants, utility_targets
from sepsis.labels.voi import (
    availability,
    counterfactual_features,
    counterfactual_reveal_rows,
    decision_rows,
    draw_rows,
    gains,
    load_voi_config,
    make_copies,
    panel_targets,
    target_columns,
)

CLEANING = load_yaml(CLEANING_CONFIG)
PANELS = load_yaml(PANELS_CONFIG)
FEATURES = load_yaml(FEATURES_CONFIG)
CONSTANTS = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))
VOI = load_yaml("configs/voi.yaml")
HORIZONS = (1, 6, 12)
THRESHOLD = 1.5
LACTATE_L = PANELS["panels"]["LACTATE"]["lookback_rows"]  # 12


class LactateModel:
    """Stub risk model: the Lactate value in the view, 0 where none is shown."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["Lactate"].fillna(0.0).to_numpy(dtype=float)


def _hand_patient(n: int = 24, septic_from: int | None = 10, lactate: dict | None = None):
    """One patient, no Lactate except `lactate` {row: value}; SepsisLabel 1 from `septic_from`."""
    record = _patient("A_1", n, seed=1, first_lab_row=0)
    record["Lactate"] = np.nan
    for row, value in (lactate or {3: 2.0}).items():
        record.loc[row, "Lactate"] = value
    label = [0] * n if septic_from is None else [0] * septic_from + [1] * (n - septic_from)
    return clean(record.assign(SepsisLabel=label), CLEANING)


def _targets(record: pd.DataFrame, t: int | list[int], panel: str = "LACTATE") -> pd.DataFrame:
    ts = [t] if isinstance(t, int) else t
    decisions = pd.DataFrame({"patient_id": "A_1", "t": ts})
    rows = counterfactual_features(
        record,
        decisions,
        panel,
        horizon=max(HORIZONS),
        panels_config=PANELS,
        features_config=FEATURES,
    )
    utility = utility_targets(record[[*KEYS, "SepsisLabel"]], CONSTANTS)
    ud = rows.keys.merge(utility, on=KEYS, how="left")["utility_diff"].to_numpy()
    model = LactateModel()
    found = gains(
        rows.keys,
        model.predict(rows.with_X),
        model.predict(rows.without_X),
        ud,
        threshold=THRESHOLD,
        horizons=HORIZONS,
    )
    return panel_targets(availability(record, PANELS, decisions), found, panel, HORIZONS)


# --- Config ---------------------------------------------------------------------------------------


def test_the_voi_config_names_every_panel_with_a_positive_cost() -> None:
    cfg = load_voi_config(VOI)
    assert set(cfg.costs) == set(PANEL_NAMES)
    assert all(cost > 0 for cost in cfg.costs.values())
    assert cfg.horizons == HORIZONS and cfg.max_horizon == 12
    assert cfg.provenance == "project_assumption"


@pytest.mark.parametrize(
    "change",
    [
        {"costs": {**VOI["costs"], "BLOOD_CULTURE": 1}},
        {"costs": {k: v for k, v in VOI["costs"].items() if k != "LACTATE"}},
        {"costs": {**VOI["costs"], "CBC": 0}},
        {"horizons": [0, 6]},
        {"horizons": [12, 6]},
        {"decision_every_rows": 0},
        {"refit_check": {**VOI["refit_check"], "max_share_off": 1.5}},
        {"refit_check": {**VOI["refit_check"], "atol": 0}},
        {"refit_check": {k: v for k, v in VOI["refit_check"].items() if k != "max_abs_diff"}},
        {"surprise": 1},
    ],
)
def test_a_bad_voi_config_is_refused(change: dict) -> None:
    with pytest.raises(ValueError):
        load_voi_config({**VOI, **change})


def test_a_missing_key_is_refused() -> None:
    with pytest.raises(ValueError):
        load_voi_config({k: v for k, v in VOI.items() if k != "seed"})


# --- Decision rows --------------------------------------------------------------------------------


def test_decision_rows_every_12_rows_from_an_offset_below_12() -> None:
    keys = toy_record()[KEYS]
    rows = decision_rows(keys, every=12, seed=0)
    n = keys.groupby("patient_id").size()
    for pid, ts in rows.groupby("patient_id")["t"]:
        ts = ts.to_list()
        assert 0 <= ts[0] < 12
        assert np.all(np.diff(ts) == 12)
        assert ts[-1] <= n[pid] - 2 < ts[-1] + 12  # t + 1 exists; none missed at the end
    assert list(rows.columns) == ["patient_id", "t"]


def test_a_patients_decision_rows_do_not_depend_on_the_other_patients() -> None:
    keys = toy_record()[KEYS]
    alone = decision_rows(keys[keys["patient_id"] == "A_1"], every=12, seed=0)
    together = decision_rows(keys, every=12, seed=0)
    pd.testing.assert_frame_equal(
        alone.reset_index(drop=True),
        together[together["patient_id"] == "A_1"].reset_index(drop=True),
    )


def test_the_seed_moves_the_offsets() -> None:
    keys = pd.DataFrame(
        {"patient_id": np.repeat([f"A_{i}" for i in range(40)], 30), "hour": np.tile(range(30), 40)}
    )
    first = decision_rows(keys, every=12, seed=0).groupby("patient_id")["t"].min()
    other = decision_rows(keys, every=12, seed=1).groupby("patient_id")["t"].min()
    assert (first != other).any()
    assert first.nunique() > 3  # offsets spread over [0, 12)


# --- Availability ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("t", "expected"), [(3, 1), (14, 1), (15, 0), (2, 0)])
def test_available_iff_a_value_is_in_the_look_back_window(t: int, expected: int) -> None:
    record = _hand_patient(lactate={3: 2.0})  # LACTATE window at t: rows t-11 .. t
    decisions = pd.DataFrame({"patient_id": ["A_1"], "t": [t]})
    found = availability(record, PANELS, decisions)
    row = found[found["panel"] == "LACTATE"]
    assert row["available"].to_list() == [expected]
    assert set(found["panel"]) == set(PANEL_NAMES)


# --- The two views --------------------------------------------------------------------------------


def _reveal(record: pd.DataFrame, t: int, with_request: bool) -> pd.DataFrame:
    copies = make_copies(record, pd.DataFrame({"patient_id": ["A_1"], "t": [t]}), horizon=12)
    reveal = counterfactual_reveal_rows(copies, PANELS, "LACTATE", with_request=with_request)
    validate_reveal_rows(copies.record, reveal, PANELS)
    return reveal.set_index("hour")


def test_without_hides_the_window_and_after_t_and_keeps_older_values() -> None:
    record = _hand_patient(lactate={3: 2.0, 4: 3.0, 20: 4.0})
    reveal = _reveal(record, t=15, with_request=False)  # window rows 4 .. 15
    assert reveal.loc[3, "Lactate"] == 4  # before the window: as recorded (row + 1)
    assert np.isnan(reveal.loc[4, "Lactate"])  # in the window: hidden
    assert np.isnan(reveal.loc[20, "Lactate"])  # after t: hidden


def test_with_reveals_the_window_at_t_plus_1_and_still_hides_after_t() -> None:
    record = _hand_patient(lactate={3: 2.0, 4: 3.0, 20: 4.0})
    reveal = _reveal(record, t=15, with_request=True)
    assert reveal.loc[3, "Lactate"] == 4
    assert reveal.loc[4, "Lactate"] == 16  # requested at 15, visible from 16
    assert np.isnan(reveal.loc[20, "Lactate"])  # a later draw is never revealed (ADR-0010 §3)


def test_other_panels_are_as_recorded_in_both_views() -> None:
    record = _hand_patient()
    for with_request in (False, True):
        reveal = _reveal(record, t=15, with_request=with_request)
        recorded = record.set_index("hour")
        for lab in present(PANELS["panels"]["CBC"]["labs"], record.columns):
            has = recorded[lab].notna()
            assert (reveal.loc[has, lab] == recorded.index[has] + 1).all()
            assert reveal.loc[~has, lab].isna().all()


def _hand_reveal(record: pd.DataFrame, t: int, with_request: bool) -> pd.DataFrame:
    """The ADR-0010 §3 reveal rule as plain loops, independent of the module."""
    upto = record[record["hour"] <= t + 12].reset_index(drop=True)
    lactate = set(PANELS["panels"]["LACTATE"]["labs"])
    out = upto[KEYS].copy()
    for lab in present(LABS, upto.columns):
        rows = []
        for r, value in zip(upto["hour"], upto[lab], strict=True):
            if np.isnan(value):
                rows.append(np.nan)
            elif lab not in lactate or r <= t - LACTATE_L:
                rows.append(r + 1.0)
            elif r <= t and with_request:
                rows.append(t + 1.0)
            else:
                rows.append(np.nan)
        out[lab] = rows
    return out


def test_copy_features_equal_an_independent_build_of_each_decision_row() -> None:
    record = clean(toy_record(), CLEANING)
    record = record[record["patient_id"] == "A_1"].reset_index(drop=True)
    decisions = pd.DataFrame({"patient_id": ["A_1", "A_1"], "t": [5, 13]})  # overlapping copies
    rows = counterfactual_features(
        record, decisions, "LACTATE", horizon=12, panels_config=PANELS, features_config=FEATURES
    )
    for t in (5, 13):
        for with_request, built in ((False, rows.without_X), (True, rows.with_X)):
            upto = record[record["hour"] <= t + 12].reset_index(drop=True)
            view = view_table(upto, _hand_reveal(record, t, with_request))
            expected = build_features(view, FEATURES, panels_config=PANELS)
            expected = expected[expected["hour"] > t].reset_index(drop=True)
            mine = built[(rows.keys["t"] == t).to_numpy()].reset_index(drop=True)
            assert (
                rows.keys.loc[rows.keys["t"] == t, "hour"].to_list() == expected["hour"].to_list()
            )
            columns = [c for c in expected.columns if c not in KEYS]
            pd.testing.assert_frame_equal(mine[columns], expected[columns])


# --- Base masking (base-state fix): the other draws partly hidden, one mask per real patient ------

BASE_P, MASK_SEED = 0.7, 1


def _toy_a1() -> pd.DataFrame:
    record = clean(toy_record(), CLEANING)
    return record[record["patient_id"] == "A_1"].reset_index(drop=True)


def _masked_copies(record: pd.DataFrame, ts: list[int], with_request: bool, p: float = BASE_P):
    copies = make_copies(record, pd.DataFrame({"patient_id": "A_1", "t": ts}), horizon=12)
    reveal = counterfactual_reveal_rows(
        copies,
        PANELS,
        "LACTATE",
        with_request=with_request,
        base_masking_p=p,
        masking_seed=MASK_SEED,
    )
    validate_reveal_rows(copies.record, reveal, PANELS)
    return copies, reveal


def _hand_masked_reveal(record: pd.DataFrame, t: int, with_request: bool) -> pd.DataFrame:
    """The real record's mask (keyed by its own id), then the ADR-0010 §3 rule for LACTATE: its
    window hidden (with: every recorded window value at t + 1, masked or not), after t hidden."""
    recorded = as_recorded_reveal_rows(record, delay=1)
    masked = mask_panel_draws(recorded, PANELS, BASE_P, MASK_SEED)
    out = masked[masked["hour"] <= t + 12].reset_index(drop=True)
    row = out["hour"].to_numpy()
    window = (row > t - LACTATE_L) & (row <= t)
    lactate = out["Lactate"].to_numpy().copy()
    lactate[window | (row > t)] = np.nan
    if with_request:
        lactate[window & recorded.loc[: len(out) - 1, "Lactate"].notna().to_numpy()] = t + 1.0
    return out.assign(Lactate=lactate)


@pytest.mark.parametrize("with_request", [False, True])
def test_every_copy_sees_the_real_records_mask(with_request: bool) -> None:
    record = _toy_a1()
    copies, reveal = _masked_copies(record, [3, 7, 13], with_request)
    for t in (3, 7, 13):
        mine = reveal[(copies.t == t)].reset_index(drop=True)
        expected = _hand_masked_reveal(record, t, with_request)
        pd.testing.assert_frame_equal(
            mine.drop(columns="patient_id"), expected.drop(columns="patient_id")
        )


def test_two_copies_hide_the_same_draws_at_shared_hours() -> None:
    record = _toy_a1()
    copies, reveal = _masked_copies(record, [3, 7], with_request=False)
    others = [lab for lab in present(LABS, record.columns) if lab != "Lactate"]
    early = reveal[copies.t == 3].set_index("hour")[others]
    late = reveal[copies.t == 7].set_index("hour").loc[early.index, others]
    pd.testing.assert_frame_equal(early.isna(), late.isna())
    plain = as_recorded_reveal_rows(record, delay=1).set_index("hour").loc[early.index, others]
    assert (plain.notna() & early.isna()).any().any()  # the mask hid something here


def test_with_reveals_a_masked_window_value() -> None:
    record = _toy_a1()
    t = 13
    plain = as_recorded_reveal_rows(record, delay=1)
    real_mask = mask_panel_draws(plain, PANELS, BASE_P, MASK_SEED)
    in_window = (record["hour"] > t - LACTATE_L) & (record["hour"] <= t)
    masked_here = in_window & record["Lactate"].notna() & real_mask["Lactate"].isna()
    assert masked_here.any()  # the case under test exists
    copies, with_ = _masked_copies(record, [t], with_request=True)
    _, without = _masked_copies(record, [t], with_request=False)
    rows = record.loc[masked_here, "hour"]
    assert (with_.set_index("hour").loc[rows, "Lactate"] == t + 1).all()
    assert without.set_index("hour").loc[rows, "Lactate"].isna().all()
    recorded_window = record.loc[in_window & record["Lactate"].notna(), "hour"]
    assert without.set_index("hour").loc[recorded_window, "Lactate"].isna().all()


def test_masked_copy_features_equal_an_independent_build_of_each_decision_row() -> None:
    record = _toy_a1()
    rows = counterfactual_features(
        record,
        pd.DataFrame({"patient_id": ["A_1", "A_1"], "t": [5, 13]}),
        "LACTATE",
        horizon=12,
        panels_config=PANELS,
        features_config=FEATURES,
        base_masking_p=BASE_P,
        masking_seed=MASK_SEED,
    )
    for t in (5, 13):
        for with_request, built in ((False, rows.without_X), (True, rows.with_X)):
            upto = record[record["hour"] <= t + 12].reset_index(drop=True)
            view = view_table(upto, _hand_masked_reveal(record, t, with_request))
            expected = build_features(view, FEATURES, panels_config=PANELS)
            expected = expected[expected["hour"] > t].reset_index(drop=True)
            mine = built[(rows.keys["t"] == t).to_numpy()].reset_index(drop=True)
            columns = [c for c in expected.columns if c not in KEYS]
            pd.testing.assert_frame_equal(mine[columns], expected[columns])


def test_base_masking_at_zero_is_the_unmasked_rule() -> None:
    record = _toy_a1()
    for with_request in (False, True):
        copies, zero = _masked_copies(record, [3, 15], with_request, p=0.0)
        plain = counterfactual_reveal_rows(copies, PANELS, "LACTATE", with_request=with_request)
        pd.testing.assert_frame_equal(zero, plain)
        for t in (3, 15):
            mine = zero[copies.t == t].reset_index(drop=True).drop(columns="patient_id")
            hand = _hand_reveal(record, t, with_request).drop(columns="patient_id")
            pd.testing.assert_frame_equal(mine, hand)


@pytest.mark.parametrize("with_request", [False, True])
def test_base_masking_never_reveals_or_moves_a_value(with_request: bool) -> None:
    record = _toy_a1()
    _, masked = _masked_copies(record, [3, 7, 13], with_request)
    _, plain = _masked_copies(record, [3, 7, 13], with_request, p=0.0)
    labs = present(LABS, record.columns)
    shown = masked[labs].notna()
    assert not (shown & plain[labs].isna()).any().any()
    assert ((masked[labs] == plain[labs]) | ~shown).all().all()  # a shown value is not moved
    assert (plain[labs].notna() & ~shown).any().any()  # and it does hide


# --- The gain (acceptance: the target matches its definition on a hand-built patient) -------------


def test_the_gain_matches_its_definition_on_a_hand_built_septic_patient() -> None:
    # Lactate 2.0 recorded at row 3; decision row t = 3. Without: no Lactate shown, score 0, no
    # alarm. With: shown from row 4, score 2.0 > 1.5, alarm at rows 4 .. 15.
    # SepsisLabel from row 10, so t_sepsis = 16 and dt = s - 16.
    #   dt <= -6:      U1 - U0 = max(dt / 6 + 2, -0.05)            (rows 4 .. 10: 0, 1/6, ..., 1)
    #   -6 < dt <= 3:  U1 - U0 = (3 - dt) / 9 - (-2 dt - 12) / 9   (rows 11 .. 15: 10/9 .. 14/9)
    found = _targets(_hand_patient(n=24, septic_from=10), t=3)
    assert found["available"].to_list() == [1]
    row = found.iloc[0]
    assert row["gain_h1"] == pytest.approx(0.0)  # row 4: dt = -12
    assert row["gain_h6"] == pytest.approx((0 + 1 + 2 + 3 + 4 + 5) / 6)  # rows 4 .. 9
    assert row["gain_h12"] == pytest.approx(21 / 6 + (10 + 11 + 12 + 13 + 14) / 9)  # rows 4 .. 15
    assert row["dscore_t1"] == pytest.approx(2.0)
    assert row["score_without_t1"] == 0.0 and row["alarm_without_t1"] == 0


def test_an_alarm_for_a_patient_who_never_becomes_septic_costs_u_fp_per_row() -> None:
    found = _targets(_hand_patient(n=24, septic_from=None), t=3)
    row = found.iloc[0]
    assert row["gain_h1"] == pytest.approx(-0.05)
    assert row["gain_h6"] == pytest.approx(-0.30)
    assert row["gain_h12"] == pytest.approx(-0.60)


def test_the_end_of_the_stay_cuts_the_horizon() -> None:
    found = _targets(_hand_patient(n=24, septic_from=None, lactate={18: 2.0}), t=20)
    row = found.iloc[0]  # only rows 21 .. 23 exist after t = 20
    assert row["gain_h1"] == pytest.approx(-0.05)
    assert row["gain_h6"] == pytest.approx(-0.15)
    assert row["gain_h12"] == pytest.approx(-0.15)


def test_rows_the_scorer_ignores_add_nothing() -> None:
    # Septic from row 2: t_sepsis = 8, so rows with dt > 3 (s >= 12) have U1 - U0 = 0.
    found = _targets(_hand_patient(n=24, septic_from=2, lactate={3: 2.0}), t=3)
    # rows 4 .. 11: dt -4 .. 3, U1 - U0 = (15 + dt) / 9; rows 12 .. 15 add 0
    assert found.iloc[0]["gain_h12"] == pytest.approx(sum(15 + dt for dt in range(-4, 4)) / 9)


def test_a_later_draw_after_t_does_not_enter_the_with_view() -> None:
    # Lactate 0.5 at row 6 would switch the alarm off from row 7 if it were revealed.
    once = _targets(_hand_patient(n=24, septic_from=None, lactate={3: 2.0}), t=3)
    later = _targets(_hand_patient(n=24, septic_from=None, lactate={3: 2.0, 6: 0.5}), t=3)
    assert later.iloc[0]["gain_h12"] == once.iloc[0]["gain_h12"] == pytest.approx(-0.60)


def test_an_unavailable_panel_has_no_gain() -> None:
    found = _targets(_hand_patient(lactate={3: 2.0}), t=[3, 20])  # row 3 is out of t=20's window
    by_t = found.set_index("t")
    assert by_t.loc[20, "available"] == 0
    assert by_t[["gain_h1", "gain_h6", "gain_h12"]].loc[20].isna().all()
    assert by_t.loc[3, "available"] == 1 and np.isfinite(by_t.loc[3, "gain_h12"])


def test_a_reveal_that_breaks_the_reveal_rules_is_refused(monkeypatch) -> None:
    import sepsis.labels.voi as voi

    real = voi.counterfactual_reveal_rows

    def too_old(copies, panels_config, panel, *, with_request, **masking):
        # Row 3 is outside the window (rows 4 .. 15) of a request at t = 15: revealing it at 16
        # breaks the look-back rule, which `view_table` alone would not notice.
        reveal = real(copies, panels_config, panel, with_request=with_request, **masking)
        reveal.loc[reveal["hour"] == 3, "Lactate"] = 16.0
        return reveal

    monkeypatch.setattr(voi, "counterfactual_reveal_rows", too_old)
    record = _hand_patient(lactate={3: 2.0})
    decisions = pd.DataFrame({"patient_id": ["A_1"], "t": [15]})
    with pytest.raises(ValueError, match="look-back"):
        counterfactual_features(
            record, decisions, "LACTATE", horizon=12, panels_config=PANELS, features_config=FEATURES
        )


# --- Sign parts and soft gains (ADR-0010 amendment) -----------------------------------------------


def _one_row(score_with, score_without, ud, *, soft_taus=(0.01,)) -> pd.Series:
    """One decision row t = 0 scored at hours 1 .. len(ud), threshold 0, horizon 12."""
    n = len(ud)
    keys = pd.DataFrame({"patient_id": "A_1", "t": 0, "hour": range(1, n + 1)})
    found = gains(
        keys,
        np.array(score_with),
        np.array(score_without),
        np.array(ud),
        threshold=0.0,
        horizons=(12,),
        soft_taus=soft_taus,
    )
    return found.iloc[0]


# Hours 1 .. 3: the reveal lifts hours 1 and 2 over the threshold (by 0.05 each side), not hour 3.
# Hour 1 is an early septic hour (+1), hour 2 a false-alarm hour (-0.05).
WITH, WITHOUT, UD = [0.05, 0.05, -0.05], [-0.05, -0.05, -0.05], [1.0, -0.05, 1.0]
SIG = 2 / (1 + np.exp(-5.0)) - 1  # sigma(0.05 / 0.01) - sigma(-0.05 / 0.01)


def test_the_sign_parts_split_the_hard_gain() -> None:
    row = _one_row(WITH, WITHOUT, UD)
    assert row["gain_h12"] == pytest.approx(0.95)
    assert row["gain_pos_h12"] == pytest.approx(1.0)
    assert row["gain_neg_h12"] == pytest.approx(-0.05)


def test_the_soft_gain_counts_each_move_by_its_smoothed_alarm_change() -> None:
    row = _one_row(WITH, WITHOUT, UD)
    assert row["soft0.01_h12"] == pytest.approx(0.95 * SIG)
    assert row["soft0.01_pos_h12"] == pytest.approx(SIG)
    assert row["soft0.01_neg_h12"] == pytest.approx(-0.05 * SIG)


def test_a_tiny_tau_gives_back_the_hard_gain() -> None:
    row = _one_row(WITH, WITHOUT, UD, soft_taus=(1e-6,))
    assert row["soft1e-06_h12"] == pytest.approx(row["gain_h12"])


def test_a_move_far_below_the_threshold_is_worth_almost_nothing() -> None:
    row = _one_row([-0.9], [-1.0], [1.0])
    assert row["gain_h12"] == 0.0
    assert abs(row["soft0.01_h12"]) < 1e-30


def test_a_move_toward_the_threshold_counts_partly() -> None:
    row = _one_row([-0.01], [-0.05], [1.0])
    expected = 1 / (1 + np.exp(1.0)) - 1 / (1 + np.exp(5.0))
    assert row["gain_h12"] == 0.0
    assert row["soft0.01_h12"] == pytest.approx(expected)


def test_target_columns_name_every_value_column() -> None:
    assert target_columns((1, 12), (0.01,)) == [
        "gain_h1",
        "gain_h12",
        "gain_pos_h12",
        "gain_neg_h12",
        "soft0.01_h1",
        "soft0.01_h12",
        "soft0.01_pos_h12",
        "soft0.01_neg_h12",
        "dscore_t1",
        "score_without_t1",
        "alarm_without_t1",
    ]


def test_the_new_columns_are_nan_where_unavailable() -> None:
    record = _hand_patient(lactate={3: 2.0})
    decisions = pd.DataFrame({"patient_id": "A_1", "t": [3, 20]})
    rows = counterfactual_features(
        record,
        decisions.iloc[:1],
        "LACTATE",
        horizon=12,
        panels_config=PANELS,
        features_config=FEATURES,
    )
    utility = utility_targets(record[[*KEYS, "SepsisLabel"]], CONSTANTS)
    ud = rows.keys.merge(utility, on=KEYS, how="left")["utility_diff"].to_numpy()
    model = LactateModel()
    found = gains(
        rows.keys,
        model.predict(rows.with_X),
        model.predict(rows.without_X),
        ud,
        threshold=THRESHOLD,
        horizons=HORIZONS,
        soft_taus=(0.01,),
    )
    table = panel_targets(
        availability(record, PANELS, decisions), found, "LACTATE", HORIZONS, (0.01,)
    ).set_index("t")
    new = ["gain_pos_h12", "gain_neg_h12", "soft0.01_h12", "soft0.01_pos_h12", "soft0.01_neg_h12"]
    assert table.loc[20, new].isna().all()
    assert np.isfinite(table.loc[3, new].to_numpy(dtype=float)).all()


@pytest.mark.parametrize("taus", [[], [0.0], [0.01, 0.01], [-1], "0.01"])
def test_bad_soft_taus_are_refused(taus) -> None:
    with pytest.raises(ValueError, match="soft_taus"):
        load_voi_config({**VOI, "soft_taus": taus})


def test_base_masking_is_off_unless_the_config_sets_it() -> None:
    assert "base_masking_p" not in VOI  # configs/voi.yaml: the r-voi-001/002 targets
    assert load_voi_config(VOI).base_masking_p == 0.0
    assert load_voi_config({**VOI, "base_masking_p": 0.7}).base_masking_p == 0.7
    assert load_voi_config({**VOI, "base_masking_p": 0}).base_masking_p == 0.0


def test_the_mask_seed_is_the_config_seed_plus_one() -> None:
    # Apart from the decision-row offsets, which use rng([seed, crc32(id)]) (base-state fix).
    assert load_voi_config({**VOI, "seed": 5}).masking_seed == 6


@pytest.mark.parametrize("p", [-0.1, 1.0, 1.5, True, "0.7", None, [0.7]])
def test_a_bad_base_masking_p_is_refused(p) -> None:
    with pytest.raises(ValueError, match="base_masking_p"):
        load_voi_config({**VOI, "base_masking_p": p})


def test_the_masked_voi_config_masks_70_percent_with_five_soft_taus() -> None:
    cfg = load_voi_config(load_yaml("configs/voi_masked.yaml"))
    assert cfg.base_masking_p == 0.7
    assert cfg.soft_taus == (0.003, 0.01, 0.03, 0.1, 0.3)
    assert cfg == load_voi_config({**VOI, "base_masking_p": 0.7, "soft_taus": list(cfg.soft_taus)})


def test_the_config_reads_the_soft_taus() -> None:
    assert load_voi_config({**VOI, "soft_taus": [0.003, 0.01]}).soft_taus == (0.003, 0.01)


# --- Draw targets (M6-3, ADR-0012): one decision per clinician draw -------------------------------

DRAWS = load_yaml("configs/voi_draws.yaml")


def test_decisions_default_to_every_rows_and_voi_yaml_does_not_name_them() -> None:
    # The configs/voi.yaml config is unchanged: the optional key is absent there (its cache key
    # still moves with the code, which it hashes).
    assert "decisions" not in VOI
    cfg = load_voi_config(VOI)
    assert cfg.decisions == "every_rows" and cfg.scope == "window"
    assert cfg.decision_every_rows == 12


def test_the_draw_config_is_voi_yaml_with_draw_decisions() -> None:
    cfg = load_voi_config(DRAWS)
    assert cfg.decisions == "draws" and cfg.scope == "draw"
    assert cfg.decision_every_rows is None
    assert "decision_every_rows" not in DRAWS
    same = {k: v for k, v in VOI.items() if k != "decision_every_rows"}
    assert {k: v for k, v in DRAWS.items() if k != "decisions"} == same


@pytest.mark.parametrize(
    "change",
    [
        {"decisions": "draws"},  # decision_every_rows still set: draws place the decisions
        {"decisions": "hourly"},
        {"decisions": None},
    ],
)
def test_a_bad_decisions_setting_is_refused(change: dict) -> None:
    with pytest.raises(ValueError, match="decision"):
        load_voi_config({**VOI, **change})


def test_every_rows_needs_its_spacing() -> None:
    with pytest.raises(ValueError, match="decision_every_rows"):
        load_voi_config({k: v for k, v in VOI.items() if k != "decision_every_rows"})


def _blank(pid: str, n: int) -> pd.DataFrame:
    """A record of `n` rows with every lab column empty."""
    record = pd.DataFrame({"patient_id": pid, "hour": range(n)})
    for lab in LABS:
        record[lab] = np.nan
    return record


def test_draw_rows_are_the_rows_with_a_value_of_the_panel_before_the_last_row() -> None:
    a, b = _blank("A_1", 6), _blank("B_2", 4)
    a.loc[1, "Lactate"] = 2.0
    a.loc[2, ["WBC", "Platelets", "pH"]] = [9.0, 200.0, 7.3]  # one CBC draw and one ABG draw
    a.loc[5, "Lactate"] = 1.0  # row n - 1: no row t + 1 to score, so no decision
    b.loc[2, "BUN"] = 20.0  # row n - 2 of B_2: still a decision
    b.loc[3, "WBC"] = 5.0  # row n - 1 of B_2
    found = draw_rows(pd.concat([b, a], ignore_index=True), PANELS)
    assert list(found.columns) == ["patient_id", "t", "panel"]
    assert list(found.itertuples(index=False, name=None)) == [
        ("A_1", 1, "LACTATE"),
        ("A_1", 2, "ABG"),
        ("A_1", 2, "CBC"),
        ("B_2", 2, "CHEM"),
    ]


def test_draw_rows_are_where_as_recorded_requests() -> None:
    # AS_RECORDED's definition (ADR-0009 amendment), on the toy records, minus each last row.
    from test_replay_engine import _replay

    from sepsis.replay.baselines import AsRecordedPolicy

    hours = toy_record()
    asked = _replay(hours, AsRecordedPolicy(PANELS)).requests
    last = hours.groupby("patient_id")["hour"].max()
    asked = asked[asked["hour"] < asked["patient_id"].map(last)]
    expected = set(zip(asked["patient_id"], asked["hour"], asked["panel"], strict=True))
    found = draw_rows(clean(hours, CLEANING), PANELS)
    assert set(found.itertuples(index=False, name=None)) == expected


def _draw_reveal(record: pd.DataFrame, t: int, with_request: bool, panel: str = "LACTATE"):
    copies = make_copies(record, pd.DataFrame({"patient_id": ["A_1"], "t": [t]}), horizon=12)
    reveal = counterfactual_reveal_rows(
        copies, PANELS, panel, with_request=with_request, scope="draw"
    )
    validate_reveal_rows(copies.record, reveal, PANELS)
    return copies, reveal.set_index("hour")


def test_dropping_a_draw_hides_only_its_row_and_keeps_later_draws() -> None:
    record = _hand_patient(lactate={3: 2.0, 4: 3.0, 10: 4.0})
    _, drop = _draw_reveal(record, t=4, with_request=False)
    assert drop.loc[3, "Lactate"] == 4  # an earlier draw in the window: as recorded
    assert np.isnan(drop.loc[4, "Lactate"])  # the dropped draw
    assert drop.loc[10, "Lactate"] == 11  # a later draw: as recorded (ADR-0012)


def test_keeping_a_draw_is_the_record_as_recorded() -> None:
    record = _hand_patient(lactate={3: 2.0, 4: 3.0, 10: 4.0})
    copies, keep = _draw_reveal(record, t=4, with_request=True)
    assert keep.loc[4, "Lactate"] == 5  # kept at t = 4, visible from 5
    recorded = as_recorded_reveal_rows(copies.record, PANELS["reveal_delay_rows"])
    pd.testing.assert_frame_equal(keep.reset_index()[list(recorded.columns)], recorded)


def test_dropping_a_draw_leaves_the_other_panels_as_recorded() -> None:
    record = _hand_patient(lactate={3: 2.0})
    copies, drop = _draw_reveal(record, t=3, with_request=False)
    recorded = as_recorded_reveal_rows(copies.record, 1).set_index("hour")
    others = [lab for lab in present(LABS, record.columns) if lab != "Lactate"]
    pd.testing.assert_frame_equal(drop[others], recorded[others])


def _draw_targets(record: pd.DataFrame) -> pd.DataFrame:
    from sepsis.labels.build_voi import Scorer, build_targets

    scorer = Scorer("A_to_B", None, 0, LactateModel(), THRESHOLD, frozenset({"A_1"}))
    tables = build_targets(
        record,
        utility_targets(record[[*KEYS, "SepsisLabel"]], CONSTANTS),
        [scorer],
        feature_columns=["Lactate"],
        features_config=FEATURES,
        panels_config=PANELS,
        decisions="draws",
        seed=0,
        horizons=HORIZONS,
    )
    return tables["A_to_B"]


def test_the_keep_gain_of_a_draw_on_a_hand_built_patient() -> None:
    # Never septic, so U1 - U0 = -0.05 on every row. Lactate 2.0 drawn at row 3 and 0.5 at row 6;
    # the stub alarms while the Lactate shown is above 1.5.
    # Draw at 3: drop shows no Lactate until 0.5 at 7 (the later draw, as recorded): no alarm.
    #   Keep shows 2.0 at rows 4 .. 6, then 0.5: alarms at 4, 5, 6 -> gain -0.05 per row.
    # Draw at 6: drop keeps showing 2.0 (row 3) at rows 7 .. 18: alarm. Keep shows 0.5 from 7:
    #   no alarm -> +0.05 per row over the 12 rows 7 .. 18.
    record = _hand_patient(n=24, septic_from=None, lactate={3: 2.0, 6: 0.5})
    table = _draw_targets(record)
    lactate = table[table["panel"] == "LACTATE"].set_index("t")
    assert lactate.index.to_list() == [3, 6]
    assert (lactate["available"] == 1).all()
    assert lactate.loc[3, ["gain_h1", "gain_h6", "gain_h12"]].to_list() == pytest.approx(
        [-0.05, -0.15, -0.15]
    )
    assert lactate.loc[6, ["gain_h1", "gain_h6", "gain_h12"]].to_list() == pytest.approx(
        [0.05, 0.30, 0.60]
    )
    assert lactate.loc[6, "dscore_t1"] == pytest.approx(1.5)  # 2.0 without, 0.5 with


def test_draw_targets_have_one_row_per_draw_and_no_window_gain() -> None:
    record = _hand_patient(n=24, septic_from=None, lactate={3: 2.0, 6: 0.5})
    table = _draw_targets(record)
    keys = list(table[["patient_id", "t", "panel"]].itertuples(index=False, name=None))
    assert sorted(keys) == sorted(draw_rows(record, PANELS).itertuples(index=False, name=None))
    assert (table["available"] == 1).all() and table["gain_h12"].notna().all()
    others = table[table["panel"] != "LACTATE"]  # the stub reads Lactate only
    assert (others[["gain_h1", "gain_h6", "gain_h12"]] == 0).all().all()


def test_an_unknown_scope_is_refused() -> None:
    copies = make_copies(_hand_patient(), pd.DataFrame({"patient_id": ["A_1"], "t": [3]}), 12)
    with pytest.raises(ValueError, match="scope"):
        counterfactual_reveal_rows(copies, PANELS, "LACTATE", with_request=False, scope="row")


def test_draw_decisions_refuse_base_masking() -> None:
    with pytest.raises(ValueError, match="base_masking_p"):
        load_voi_config({**DRAWS, "base_masking_p": 0.7})
    assert load_voi_config({**DRAWS, "base_masking_p": 0}).base_masking_p == 0.0
