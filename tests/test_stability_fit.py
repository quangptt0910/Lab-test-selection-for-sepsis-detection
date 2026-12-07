"""The stability models of STABLE (M9-1 Tier 2, ADR-0014), fitted per fit on the training side.

Per panel a LightGBM classifier of the stability target on the draw feature rows; the skip cut of a
fit is the (1 - q)-quantile of the out-of-fold P(stable) over the fit's training draws, so a draw
is skipped iff P(stable) > cut (strict, ties kept: skip share <= q). Hand-built tables only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sepsis.config import load_yaml
from sepsis.data.panels import PANEL_NAMES
from sepsis.replay.stability_fit import (
    PanelStability,
    StabilityModelConfig,
    cut_for_skip_share,
    fit_panel_stability,
    fit_stability_models,
    load_stability_model_config,
    oof_p_stable,
    stability_measures,
    stability_rows,
    stable_train_skip_share,
)

CFG = StabilityModelConfig(
    classifier={"n_estimators": 5, "min_child_samples": 2, "num_leaves": 3},
    seed=0,
    ici_lowess={"frac": 0.75, "delta": 0.0, "it": 0},
)


# --- The cut --------------------------------------------------------------------------------------


def test_the_cut_skips_a_share_q_of_distinct_probabilities() -> None:
    # 10 distinct p = 0.0 ... 0.9; q 0.3: the smallest p with at least 70% of draws at or below it
    # is 0.6 (7 of 10), so 0.7, 0.8 and 0.9 are skipped: 3 of 10.
    p = np.arange(10) / 10
    cut = cut_for_skip_share(p, 0.3)
    assert cut == pytest.approx(0.6)
    assert stable_train_skip_share(p, cut) == pytest.approx(0.3)


def test_the_cut_never_skips_more_than_q_between_two_draws() -> None:
    # q 0.25 of 10 draws is 2.5 draws: the cut is 0.7 (8 of 10 at or below), skipping 2 (0.8,
    # 0.9). A linear quantile (0.675) would skip 3 of 10, more than q.
    p = np.arange(10) / 10
    cut = cut_for_skip_share(p, 0.25)
    assert cut == pytest.approx(0.7)
    assert stable_train_skip_share(p, cut) == pytest.approx(0.2)


@pytest.mark.parametrize("q", [0.25, 0.5, 0.75])
def test_ties_at_the_cut_are_kept_so_the_skip_share_is_at_most_q(q) -> None:
    # Half the draws tie at 0.6: the cut lands on it and the ties are kept.
    p = np.array([0.6] * 6 + [0.1, 0.2, 0.9, 0.95, 0.3, 0.8])
    cut = cut_for_skip_share(p, q)
    share = stable_train_skip_share(p, cut)
    assert share <= q
    assert share == pytest.approx(np.mean(p > cut))


def test_nan_probabilities_are_left_out_of_the_cut() -> None:
    p = np.array([0.1, np.nan, 0.5, 0.9])
    # Of 0.1, 0.5, 0.9 the smallest with at least half at or below it is 0.5.
    assert cut_for_skip_share(p, 0.5) == pytest.approx(0.5)


@pytest.mark.parametrize("q", [0, 1, -0.1, 1.5, True, "0.5"])
def test_a_bad_skip_share_is_refused(q) -> None:
    with pytest.raises(ValueError, match="skip share"):
        cut_for_skip_share(np.array([0.1, 0.2]), q)


# --- One panel's classifier -----------------------------------------------------------------------


def test_a_constant_target_gives_a_constant_model() -> None:
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    model = fit_panel_stability(X, np.array([1, 1, 1]), classifier=CFG.classifier, seed=0)
    assert model.classifier is None
    assert list(model.p_stable(X)) == [1.0, 1.0, 1.0]


def test_the_classifier_learns_a_separable_target() -> None:
    X = pd.DataFrame({"a": np.r_[np.zeros(20), np.ones(20)]})
    y = np.r_[np.zeros(20), np.ones(20)].astype(int)
    model = fit_panel_stability(X, y, classifier=CFG.classifier, seed=0)
    p = model.p_stable(X)
    assert p[:20].max() < p[20:].min()


def test_the_target_must_be_0_or_1() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        fit_panel_stability(
            pd.DataFrame({"a": [1.0, 2.0]}), np.array([0, 2]), classifier={}, seed=0
        )


# --- Rows, fits and out-of-fold -------------------------------------------------------------------


def _rows(n_patients: int = 10, per: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    out = []
    for i in range(n_patients):
        for t in range(per):
            for panel in PANEL_NAMES:
                out.append({"patient_id": f"p{i:06d}", "t": t, "panel": panel})
    rows = pd.DataFrame(out)
    rows["x"] = rng.normal(size=len(rows))
    return rows


def _stable_table(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[["patient_id", "t", "panel"]].assign(stable=(rows["x"] > 0).to_numpy())


def test_stability_rows_attach_the_target_one_to_one() -> None:
    rows = _rows(2, 2)
    out = stability_rows(rows, _stable_table(rows))
    assert len(out) == len(rows)
    assert list(out["stable"]) == list(rows["x"] > 0)


def test_a_row_without_a_stability_target_is_refused() -> None:
    rows = _rows(2, 2)
    with pytest.raises(ValueError, match="stability target"):
        stability_rows(rows, _stable_table(rows).iloc[1:])


def test_one_model_per_panel() -> None:
    rows = stability_rows(_rows(), _stable_table(_rows()))
    models = fit_stability_models(rows, ["x"], CFG)
    assert set(models) == set(PANEL_NAMES)
    assert all(isinstance(m, PanelStability) for m in models.values())


def test_the_out_of_fold_p_stable_never_sees_the_patients_fold() -> None:
    # Fold k's rows are predicted by a model fitted without fold k: a patient whose label is the
    # opposite of everybody else's is mispredicted out of fold.
    rows = stability_rows(_rows(), _stable_table(_rows()))
    rows["x"] = 1.0
    rows["stable"] = True
    odd = rows["patient_id"] == "p000003"
    rows.loc[odd, "stable"] = False
    folds = pd.Series({f"p{i:06d}": i % 5 for i in range(10)})
    p = oof_p_stable(rows, folds, ["x"], CFG)
    assert p.shape == (len(rows),)
    # p000003's fold (3) also holds p000008 (all stable): the others are all stable -> constant 1.
    assert (p[odd.to_numpy()] == 1.0).all()


def test_every_training_patient_needs_a_fold() -> None:
    rows = stability_rows(_rows(), _stable_table(_rows()))
    with pytest.raises(ValueError, match="fold"):
        oof_p_stable(rows, pd.Series({"p000000": 0}), ["x"], CFG)


# --- Measures -------------------------------------------------------------------------------------


def test_the_measures_of_a_hand_worked_example() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = stability_measures(y, p, CFG.ici_lowess)
    assert m["draws"] == 4
    assert m["base_rate"] == pytest.approx(0.5)
    # Pairs (pos, neg): (0.4, 0.1) ok, (0.4, 0.6) wrong, (0.9, both) ok -> 3/4.
    assert m["auroc"] == pytest.approx(0.75)
    # Ranked 0.9 (1), 0.6 (0), 0.4 (1), 0.1 (0): AP = (1/1 + 2/3) / 2.
    assert m["auprc"] == pytest.approx((1 + 2 / 3) / 2)
    # Brier: (0.01 + 0.36 + 0.36 + 0.01) / 4.
    assert m["brier"] == pytest.approx(0.185)
    assert set(m) >= {"ici", "e50", "e90"}


def test_one_class_has_no_auroc() -> None:
    m = stability_measures(np.array([1, 1]), np.array([0.2, 0.8]), CFG.ici_lowess)
    assert m["auroc"] is None and m["auprc"] is None
    assert m["base_rate"] == 1.0


def test_no_draws_give_empty_measures() -> None:
    m = stability_measures(np.array([], dtype=int), np.array([]), CFG.ici_lowess)
    assert m["draws"] == 0 and m["base_rate"] is None and m["brier"] is None


# --- The config -----------------------------------------------------------------------------------


def test_the_project_model_config_loads() -> None:
    cfg = load_stability_model_config(load_yaml(Path("configs/stability.yaml"))["model"])
    assert cfg.classifier["n_estimators"] > 0
    assert set(cfg.ici_lowess) == {"frac", "delta", "it"}


@pytest.mark.parametrize(
    "change",
    [
        {"seed": -1},
        {"seed": True},
        {"classifier": {"random_state": 3}},  # set by the code
        {"classifier": 5},
        {"ici_lowess": {"frac": 0.75}},
        {"extra": 1},
    ],
)
def test_a_bad_model_config_is_refused(change) -> None:
    raw = dict(load_yaml(Path("configs/stability.yaml"))["model"]) | change
    with pytest.raises(ValueError):
        load_stability_model_config(raw)


# --- Replay-time stability (the train/apply mismatch) ---------------------------------------------


def test_replay_stability_compares_with_the_last_value_the_replay_showed() -> None:
    from test_replay_engine import PANELS

    from sepsis.data.columns import LABS
    from sepsis.labels.stability import StabilityTolerances, stable_draws
    from sepsis.replay.stability_fit import replay_stable

    tol = StabilityTolerances(0.10, dict.fromkeys(LABS, 0.5))
    # Lactate recorded at rows 0 (2.0), 2 (2.2) and 3 (2.6); only row 0's draw was requested.
    record = pd.DataFrame(
        {"patient_id": "p000000", "hour": [0, 1, 2, 3], "Lactate": [2.0, np.nan, 2.2, 2.6]}
    )
    requests = pd.DataFrame({"patient_id": ["p000000"], "hour": [0], "panel": ["LACTATE"]})
    decided = pd.DataFrame({"patient_id": "p000000", "hour": [0, 2, 3], "panel": "LACTATE"})
    got = replay_stable(decided, requests, record, PANELS, tol)
    # Row 0: nothing shown before it -> not stable. Row 2: shown 2.0, |0.2| <= 0.5 -> stable.
    # Row 3: still shown 2.0 (row 2 was skipped), |0.6| > max(0.5, 0.2) -> not stable.
    assert list(got) == [False, True, False]
    # The training target compares row 3 with the previous recorded 2.2: |0.4| <= 0.5, stable.
    target = stable_draws(record.assign(**{c: np.nan for c in LABS if c != "Lactate"}), PANELS, tol)
    assert list(target["stable"]) == [False, True, True]
