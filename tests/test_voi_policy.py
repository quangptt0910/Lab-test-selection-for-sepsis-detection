"""The VoI policy (M6-2, ADR-0011): VoI = P(available) x E[gain | available] per panel, the best
panel whose VoI exceeds lambda x cost, or WAIT. View only: it reads the Step and nothing else.
Toy data only."""

import numpy as np
import pandas as pd
import pytest
from feature_toy import toy_record
from test_replay_engine import _columns, _replay

from sepsis.action.policy import Step
from sepsis.action.voi import (
    PanelVoi,
    SignSplitVoi,
    VoiPolicy,
    eligible_panels,
    fit_panel_voi,
    fit_sign_split_voi,
    select_action,
    select_actions,
)
from sepsis.config import load_yaml
from sepsis.data.columns import LABS
from sepsis.data.panels import PANEL_NAMES, PANELS_CONFIG
from sepsis.data.view import ViewTable

PANELS = load_yaml(PANELS_CONFIG)
COSTS = dict.fromkeys(PANEL_NAMES, 1.0)
ALL_ELIGIBLE = frozenset(PANEL_NAMES)
PARAMS = {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 2, "learning_rate": 0.3}


# --- select_action: pure, deterministic ties ------------------------------------------------------


def test_the_best_net_value_wins() -> None:
    voi = dict.fromkeys(PANEL_NAMES, 0.0) | {"CBC": 0.3, "ABG": 0.5}
    assert select_action(voi, COSTS, 0.1, ALL_ELIGIBLE) == "ABG"


def test_wait_when_no_net_value_is_above_zero() -> None:
    voi = dict.fromkeys(PANEL_NAMES, 0.1)
    assert select_action(voi, COSTS, 0.1, ALL_ELIGIBLE) is None  # 0.1 - 0.1 = 0, not > 0
    assert select_action(dict.fromkeys(PANEL_NAMES, -0.2), COSTS, 0.0, ALL_ELIGIBLE) is None


def test_costs_shift_the_choice() -> None:
    voi = dict.fromkeys(PANEL_NAMES, 0.0) | {"CBC": 0.3, "ABG": 0.5}
    costs = COSTS | {"ABG": 5.0}
    assert select_action(voi, costs, 0.1, ALL_ELIGIBLE) == "CBC"  # 0.5 - 0.5 < 0.3 - 0.1


def test_ties_go_to_the_panel_order() -> None:
    voi = dict.fromkeys(PANEL_NAMES, 0.2)
    assert select_action(voi, COSTS, 0.0, ALL_ELIGIBLE) == PANEL_NAMES[0]
    later = frozenset(PANEL_NAMES[3:])
    assert select_action(voi, COSTS, 0.0, later) == PANEL_NAMES[3]


def test_ineligible_and_missing_panels_are_never_chosen() -> None:
    voi = dict.fromkeys(PANEL_NAMES, 0.0) | {"ABG": 0.9, "CBC": np.nan, "LFT": 0.2}
    assert select_action(voi, COSTS, 0.0, ALL_ELIGIBLE - {"ABG"}) == "LFT"
    assert select_action(voi, COSTS, 0.0, frozenset()) is None


def test_the_table_version_agrees_with_one_row_at_a_time() -> None:
    rng = np.random.default_rng(0)
    voi = pd.DataFrame(rng.normal(0, 0.2, (40, 7)).round(1), columns=PANEL_NAMES)
    eligible = pd.DataFrame(rng.random((40, 7)) > 0.3, columns=PANEL_NAMES)
    chosen = select_actions(voi, eligible, COSTS, 0.05)
    for i in range(40):
        ok = frozenset(p for p in PANEL_NAMES if eligible.loc[i, p])
        assert chosen.iloc[i] == select_action(voi.loc[i].to_dict(), COSTS, 0.05, ok)


# --- Eligibility: P only where the view shows no P value in its window ----------------------------


def _lab_rows(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    labs = [lab for lab in LABS if lab != "EtCO2"]
    table = pd.DataFrame(np.nan, index=list(rows), columns=labs)
    for pid, values in rows.items():
        for lab, row in values.items():
            table.loc[pid, lab] = row
    return table.rename_axis("patient_id").reset_index()


def test_a_panel_with_a_value_in_its_window_is_not_eligible() -> None:
    t = 30  # LACTATE window 12 rows: 19 .. 30; CBC 24 rows: 7 .. 30
    table = _lab_rows(
        {
            "p1": {"Lactate": 19.0},  # in the window
            "p2": {"Lactate": 18.0},  # just outside
            "p3": {"WBC": 7.0, "Lactate": 3.0},  # CBC in its window, Lactate long ago
            "p4": {},  # nothing ever revealed
        }
    )
    ok = eligible_panels(table, t, PANELS).set_index(table["patient_id"])
    assert not ok.loc["p1", "LACTATE"]
    assert ok.loc["p2", "LACTATE"]
    assert not ok.loc["p3", "CBC"] and ok.loc["p3", "LACTATE"]
    assert ok.loc["p4"].all()


# --- The two-part model ---------------------------------------------------------------------------


def _toy_rows(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    available = (X["a"] > 0).astype(int).to_numpy()
    gain = np.where(available == 1, 0.1 * (X["b"] > 0), np.nan)
    return X, available, gain


def test_voi_is_the_chance_of_a_value_times_its_gain() -> None:
    X, available, gain = _toy_rows()
    model = fit_panel_voi(X, available, gain, classifier=PARAMS, regressor=PARAMS, seed=0)
    p, g = model.p_available(X), model.gain(X)
    np.testing.assert_allclose(model.voi(X), p * g)
    assert p[available == 1].mean() > p[available == 0].mean()  # it learned availability
    assert (0 <= p).all() and (p <= 1).all()


def test_a_panel_that_is_never_or_always_available_still_predicts() -> None:
    X, _, _ = _toy_rows()
    never = fit_panel_voi(
        X,
        np.zeros(len(X), int),
        np.full(len(X), np.nan),
        classifier=PARAMS,
        regressor=PARAMS,
        seed=0,
    )
    np.testing.assert_array_equal(never.voi(X), np.zeros(len(X)))
    always = fit_panel_voi(
        X,
        np.ones(len(X), int),
        np.full(len(X), 0.25),
        classifier=PARAMS,
        regressor=PARAMS,
        seed=0,
    )
    np.testing.assert_allclose(always.p_available(X), 1.0)


def test_the_fit_is_deterministic() -> None:
    X, available, gain = _toy_rows()
    a = fit_panel_voi(X, available, gain, classifier=PARAMS, regressor=PARAMS, seed=3)
    b = fit_panel_voi(X, available, gain, classifier=PARAMS, regressor=PARAMS, seed=3)
    np.testing.assert_array_equal(a.voi(X), b.voi(X))


def test_a_gain_on_an_unavailable_row_is_refused() -> None:
    X, available, gain = _toy_rows()
    gain = gain.copy()
    gain[np.flatnonzero(available == 0)[0]] = 0.5
    with pytest.raises(ValueError, match="unavailable"):
        fit_panel_voi(X, available, gain, classifier=PARAMS, regressor=PARAMS, seed=0)


# --- The sign-split model -------------------------------------------------------------------------


def _signed_rows(n: int = 600, seed: int = 0):
    """Available iff a > 0. Where available: b > 1 helps (+1 per row), b < -1 harms (-0.05),
    in between nothing. The hard gain's sign parts follow."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    available = (X["a"] > 0).astype(int).to_numpy()
    b = X["b"].to_numpy()
    pos = np.where(available == 1, np.where(b > 1, 1.0, 0.0), np.nan)
    neg = np.where(available == 1, np.where(b < -1, -0.05, 0.0), np.nan)
    return X, available, pos, neg


def test_sign_split_voi_values_help_above_and_harm_below_zero() -> None:
    X, available, pos, neg = _signed_rows()
    model = fit_sign_split_voi(X, available, pos, neg, classifier=PARAMS, regressor=PARAMS, seed=0)
    assert isinstance(model, SignSplitVoi)
    voi = model.voi(X)
    hit = available == 1
    helps, harms = hit & (X["b"] > 1.5).to_numpy(), hit & (X["b"] < -1.5).to_numpy()
    assert voi[helps].mean() > 0.3
    assert voi[harms].mean() < 0
    assert voi[helps].mean() > voi[hit & (np.abs(X["b"]) < 0.5).to_numpy()].mean()


def test_sign_split_voi_is_availability_times_helpful_minus_harmful() -> None:
    X, available, pos, neg = _signed_rows()
    model = fit_sign_split_voi(X, available, pos, neg, classifier=PARAMS, regressor=PARAMS, seed=0)
    expected = model.available.value(X) * (model.pos.value(X) - model.neg.value(X))
    np.testing.assert_allclose(model.voi(X), expected)


def test_sign_split_parts_that_never_happen_are_constants() -> None:
    X, available, pos, _ = _signed_rows()
    no_harm = np.where(available == 1, 0.0, np.nan)
    model = fit_sign_split_voi(
        X, available, pos, no_harm, classifier=PARAMS, regressor=PARAMS, seed=0
    )
    assert model.neg.classifier is None and model.neg.regressor is None
    np.testing.assert_array_equal(model.neg.value(X), np.zeros(len(X)))


def test_sign_split_refuses_parts_of_the_wrong_sign_or_on_unavailable_rows() -> None:
    X, available, pos, neg = _signed_rows()
    for bad_pos, bad_neg in ((-np.abs(pos), neg), (pos, -neg), (np.nan_to_num(pos), neg)):
        with pytest.raises(ValueError):
            fit_sign_split_voi(
                X, available, bad_pos, bad_neg, classifier=PARAMS, regressor=PARAMS, seed=0
            )


# --- The policy: view only ------------------------------------------------------------------------


class FixedVoi:
    """Stub panel model: VoI is a fixed column of the feature row."""

    def __init__(self, column: str) -> None:
        self.column = column

    def voi(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.column].to_numpy(dtype=float)


def _step(t: int, ids: list[str], features: dict[str, list[float]], lab_rows=None) -> Step:
    keys = pd.DataFrame({"patient_id": ids, "hour": t})
    labs = _lab_rows(lab_rows or {pid: {} for pid in ids})
    labs = labs.assign(hour=t)[
        ["patient_id", "hour", *labs.columns.drop(["patient_id", "hour"], errors="ignore")]
    ]
    view = ViewTable(values=keys.copy(), lab_rows=labs)
    rows = keys.assign(**features)
    index = pd.Index(ids, name="patient_id")
    return Step(
        t=t,
        view=view,
        features=rows,
        scores=pd.Series(0.0, index=index, name="score"),
        alarms=pd.Series(0, index=index, name="alarm"),
    )


def _policy(lam: float = 0.0, cooldown: int = 12) -> VoiPolicy:
    models = {p: FixedVoi("v_" + p) for p in PANEL_NAMES}
    columns = ["v_" + p for p in PANEL_NAMES]
    return VoiPolicy(
        models,
        costs=COSTS,
        lam=lam,
        cooldown_rows=cooldown,
        panels_config=PANELS,
        feature_columns=columns,
    )


def _values(**chosen: float) -> dict[str, list[float]]:
    return {"v_" + p: [chosen.get(p, 0.0)] for p in PANEL_NAMES}


def test_the_policy_orders_the_best_panel_or_waits() -> None:
    policy = _policy(lam=0.1)
    step = _step(5, ["p000000", "p000001"], {k: v * 2 for k, v in _values().items()})
    step.features.loc[0, "v_ABG"] = 0.5  # p000000: ABG pays; p000001: nothing does
    assert policy.decide(step) == {"p000000": frozenset({"ABG"})}


def test_the_cooldown_follows_the_policys_own_requests() -> None:
    policy = _policy(cooldown=12)
    # ABG at 5; at 6 ABG cools down, so CBC; at 16 both cool down (11 and 10 rows): WAIT;
    # at 17 ABG is 12 rows past its request and eligible again.
    for t, expected in [(5, {"ABG"}), (6, {"CBC"}), (16, None), (17, {"ABG"})]:
        step = _step(t, ["p000000"], _values(ABG=0.5, CBC=0.4))
        got = policy.decide(step).get("p000000")
        assert got == (None if expected is None else frozenset(expected)), t


def test_a_recent_value_in_the_view_blocks_the_panel() -> None:
    policy = _policy()
    step = _step(
        30, ["p000000"], _values(LACTATE=0.5, CBC=0.1), lab_rows={"p000000": {"Lactate": 25.0}}
    )
    assert policy.decide(step) == {"p000000": frozenset({"CBC"})}


def test_the_policy_reads_only_its_feature_columns() -> None:
    a = _step(5, ["p000000"], _values(ABG=0.5))
    b = _step(5, ["p000000"], _values(ABG=0.5) | {"SepsisLabel": [1], "extra": [9.0]})
    assert _policy().decide(a) == _policy().decide(b)


def test_relabelled_ids_change_no_decision() -> None:
    a = _policy().decide(
        _step(5, ["p000000", "p000001"], {k: [0.0, 0.0] for k in _values()} | {"v_CBC": [0.3, 0.0]})
    )
    b = _policy().decide(
        _step(5, ["p000007", "p000003"], {k: [0.0, 0.0] for k in _values()} | {"v_CBC": [0.3, 0.0]})
    )
    assert list(a.values()) == list(b.values()) == [frozenset({"CBC"})]


def test_end_to_end_on_toy_patients() -> None:
    hours = toy_record()
    columns = _columns(hours)
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(rng.normal(size=(n, len(columns))), columns=columns)
    models = {}
    for k, panel in enumerate(PANEL_NAMES):
        available = (rng.random(n) < 0.5).astype(int)
        gain = np.where(available == 1, rng.normal(0.01 * (k - 3), 0.01, n), np.nan)
        models[panel] = fit_panel_voi(
            X, available, gain, classifier=PARAMS, regressor=PARAMS, seed=0
        )
    policy = VoiPolicy(
        models,
        costs=COSTS,
        lam=0.0,
        cooldown_rows=12,
        panels_config=PANELS,
        feature_columns=columns,
    )
    result = _replay(hours, policy)
    assert len(result.predictions) == len(hours)
    per_hour = result.requests.groupby(["patient_id", "hour"]).size()
    assert (per_hour <= 1).all()  # at most one panel per patient-hour
    assert isinstance(models["CBC"], PanelVoi)
