"""Fitting the VoI models (M6-2, ADR-0011): training rows per setup and outer fold, the config,
and the learnability check. Hand-built tables only."""

import numpy as np
import pandas as pd
import pytest

from sepsis.action.voi import PanelVoi, SignSplitVoi
from sepsis.data.panels import PANEL_NAMES
from sepsis.replay.voi_fit import (
    fit_voi_models,
    lambda_for_drop_share,
    lambda_from_quantile,
    learnability,
    load_voi_policy_config,
    oof_voi,
    train_drop_share,
    training_rows,
)

RAW = {
    "device": "cpu",
    "target": "gain_h12",
    "cooldown_rows": 12,
    "seed": 0,
    "classifier": {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 2},
    "regressor": {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 2},
    "learnability": {"top_share": 0.1},
    "provenance": "project_assumption",
}


def _targets(setup: str, patients: list[str], outer: list[int | None]) -> pd.DataFrame:
    rows = []
    for k in outer:
        for pid in patients:
            for t in (0, 12):
                for panel in PANEL_NAMES:
                    rows.append(
                        {
                            "setup": setup,
                            "outer_fold": k,
                            "inner_fold": 0,
                            "patient_id": pid,
                            "t": t,
                            "panel": panel,
                            "available": 1,
                            "gain_h12": 0.01 * (k or 0),
                        }
                    )
    table = pd.DataFrame(rows)
    table["outer_fold"] = table["outer_fold"].astype("Int64")
    return table


def _features(patients: list[str]) -> pd.DataFrame:
    rows = [
        {"patient_id": pid, "t": t, "panel": panel, "f": float(i)}
        for i, pid in enumerate(patients)
        for t in (0, 12)
        for panel in PANEL_NAMES
    ]
    return pd.DataFrame(rows)


# --- Config ---------------------------------------------------------------------------------------


def test_the_config_is_checked() -> None:
    cfg = load_voi_policy_config(RAW)
    assert cfg.target == "gain_h12" and cfg.cooldown_rows == 12 and cfg.top_share == 0.1


@pytest.mark.parametrize(
    "change",
    [
        {"device": "gpu"},  # no GPU build on this machine (ADR-0011)
        {"target": "sepsis_label"},
        {"cooldown_rows": -1},
        {"classifier": {"seed": 3}},  # the seed comes from `seed`
        {"regressor": {"deterministic": False}},
        {"learnability": {"top_share": 1.5}},
        {"extra": 1},
        {"model": "three_part"},
        {"target": "gain_pos_h12"},  # a sign part is not a target
        {"model": "sign_split", "target": "dscore_t1"},  # no sign parts
    ],
)
def test_a_bad_config_is_refused(change: dict) -> None:
    with pytest.raises(ValueError):
        load_voi_policy_config(RAW | change)


# --- Training rows --------------------------------------------------------------------------------


def test_a_cross_hospital_setup_trains_on_all_its_rows() -> None:
    targets = _targets("A_to_B", ["A_1", "A_2"], [None])
    rows = training_rows(targets, _features(["A_1", "A_2"]), outer_fold=None)
    assert len(rows) == len(targets)
    assert {"available", "gain_h12", "f"} <= set(rows.columns)


def test_mix_fold_k_trains_only_on_its_own_rows() -> None:
    patients = ["A_1", "A_2", "B_1"]
    targets = _targets("mix", patients, [0, 1, 2])
    rows = training_rows(targets, _features(patients), outer_fold=1)
    assert (rows["outer_fold"] == 1).all()
    assert len(rows) == len(targets) // 3
    assert np.allclose(rows["gain_h12"], 0.01)


def test_mix_needs_an_outer_fold_and_cross_hospital_refuses_one() -> None:
    mix = _targets("mix", ["A_1"], [0])
    with pytest.raises(ValueError, match="outer fold"):
        training_rows(mix, _features(["A_1"]), outer_fold=None)
    cross = _targets("A_to_B", ["A_1"], [None])
    with pytest.raises(ValueError, match="outer fold"):
        training_rows(cross, _features(["A_1"]), outer_fold=0)


def test_a_target_row_without_its_feature_row_is_refused() -> None:
    targets = _targets("A_to_B", ["A_1", "A_2"], [None])
    with pytest.raises(ValueError, match="feature"):
        training_rows(targets, _features(["A_1"]), outer_fold=None)


def test_scored_patients_are_never_in_the_training_rows() -> None:
    targets = _targets("A_to_B", ["A_1", "A_2"], [None])
    rows = training_rows(targets, _features(["A_1", "A_2"]), outer_fold=None, scored={"B_1"})
    assert set(rows["patient_id"]) == {"A_1", "A_2"}
    with pytest.raises(ValueError, match="scored"):
        training_rows(targets, _features(["A_1", "A_2"]), outer_fold=None, scored={"A_2"})


# --- Fit and learnability -------------------------------------------------------------------------


def _learnable(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """One panel's rows where the gain follows feature `f` (learnable) and `noise` is noise."""
    rng = np.random.default_rng(seed)
    pid = [f"A_{i // 2}" for i in range(n)]
    f = rng.normal(size=n)
    gain = np.where(f > 1.0, 0.2, 0.0) + rng.normal(0, 0.001, n)
    rows = pd.DataFrame(
        {
            "patient_id": pid,
            "t": [12 * (i % 2) for i in range(n)],
            "panel": "LACTATE",
            "available": 1,
            "gain_h12": gain,
            "f": f,
            "noise": rng.normal(size=n),
        }
    )
    folds = pd.Series({p: int(p.split("_")[1]) % 5 for p in set(pid)}, name="fold")
    return rows, folds


def test_fit_gives_one_model_per_panel() -> None:
    rows, _ = _learnable()
    every = pd.concat([rows.assign(panel=p) for p in PANEL_NAMES], ignore_index=True)
    models = fit_voi_models(every, ["f", "noise"], load_voi_policy_config(RAW))
    assert set(models) == set(PANEL_NAMES)
    X = every.loc[every["panel"] == "LACTATE", ["f", "noise"]]
    assert (
        models["LACTATE"].voi(X[X["f"] > 1.5]).mean() > models["LACTATE"].voi(X[X["f"] < 0]).mean()
    )


def test_learnability_finds_a_learnable_gain_and_flags_noise() -> None:
    rows, folds = _learnable()
    cfg = load_voi_policy_config(
        RAW | {"regressor": {"n_estimators": 30, "num_leaves": 4, "min_child_samples": 5}}
    )
    good = learnability(rows, folds, ["f"], cfg)
    assert good.loc[good["panel"] == "LACTATE", "learnable"].item()
    noise = rows.assign(gain_h12=np.random.default_rng(1).normal(0, 0.01, len(rows)))
    bad = learnability(noise, folds, ["noise"], cfg)
    row = bad[bad["panel"] == "LACTATE"].iloc[0]
    assert (
        row["top_mean"] - row["mean"]
        < good.loc[good["panel"] == "LACTATE", "top_mean"].item()
        - good.loc[good["panel"] == "LACTATE", "mean"].item()
    )
    assert set(good.columns) >= {"panel", "rows", "mean", "top_mean", "learnable"}


def test_oof_voi_predicts_each_row_from_a_fit_without_its_fold() -> None:
    rows, folds = _learnable()
    two = pd.concat([rows, rows.assign(panel="CBC", gain_h12=0.0)], ignore_index=True)
    cfg = load_voi_policy_config(RAW)
    predicted = oof_voi(two, folds, ["f"], cfg)
    assert predicted.shape == (len(two),) and np.isfinite(predicted).all()
    # A held-out fold changes nothing outside it: refit with fold 0's gains scrambled.
    held = (two["patient_id"].map(folds) == 0).to_numpy()
    scrambled = two.copy()
    scrambled.loc[held, "gain_h12"] = scrambled.loc[held, "gain_h12"].to_numpy()[::-1]
    again = oof_voi(scrambled, folds, ["f"], cfg)
    assert np.array_equal(again[held], predicted[held])


def test_learnability_is_toc_at_the_top_share_of_the_oof_voi() -> None:
    rows, folds = _learnable()
    cfg = load_voi_policy_config(RAW)
    report = learnability(rows, folds, ["f"], cfg).iloc[0]
    predicted = oof_voi(rows, folds, ["f"], cfg)
    true = rows["gain_h12"].to_numpy()
    top = np.argsort(-predicted, kind="stable")[: int(round(0.1 * len(rows)))]
    assert report["top_mean"] == pytest.approx(true[top].mean())


# --- Models and targets (ADR-0011 amendment) ------------------------------------------------------


def test_the_model_defaults_to_two_parts_and_targets_follow_a_name_pattern() -> None:
    assert load_voi_policy_config(RAW).model == "two_part"
    for target in ("gain_h6", "soft0.01_h12", "soft1e-06_h12", "dscore_t1"):
        assert load_voi_policy_config(RAW | {"target": target}).target == target
    split = load_voi_policy_config(RAW | {"model": "sign_split", "target": "soft0.01_h12"})
    assert split.parts == ("soft0.01_pos_h12", "soft0.01_neg_h12")


def _with_parts(rows: pd.DataFrame) -> pd.DataFrame:
    gain = rows["gain_h12"]
    return rows.assign(gain_pos_h12=gain.clip(lower=0), gain_neg_h12=gain.clip(upper=0))


def test_sign_split_fits_a_sign_split_model_per_panel() -> None:
    rows, folds = _learnable()
    every = _with_parts(pd.concat([rows.assign(panel=p) for p in PANEL_NAMES], ignore_index=True))
    split = load_voi_policy_config(RAW | {"model": "sign_split"})
    models = fit_voi_models(every, ["f"], split)
    assert all(isinstance(m, SignSplitVoi) for m in models.values())
    assert np.isfinite(oof_voi(every, folds, ["f"], split)).all()
    two = fit_voi_models(every, ["f"], load_voi_policy_config(RAW))
    assert all(isinstance(m, PanelVoi) for m in two.values())


def test_a_target_column_the_rows_lack_is_refused() -> None:
    rows, _ = _learnable()
    every = pd.concat([rows.assign(panel=p) for p in PANEL_NAMES], ignore_index=True)
    with pytest.raises(ValueError, match="soft0.01_h12"):
        fit_voi_models(every, ["f"], load_voi_policy_config(RAW | {"target": "soft0.01_h12"}))
    with pytest.raises(ValueError, match="gain_pos_h12"):
        fit_voi_models(every, ["f"], load_voi_policy_config(RAW | {"model": "sign_split"}))


def test_learnability_judges_a_soft_target_on_the_hard_gain() -> None:
    rows, folds = _learnable()
    # A soft column that is pure noise: judged on itself it would look learnable or not at
    # random; judged on the hard gain it must match the hard-gain check of the same ranking.
    soft = rows.assign(**{"soft0.01_h12": rows["gain_h12"]})
    cfg = load_voi_policy_config(RAW | {"target": "soft0.01_h12"})
    assert cfg.true_column == "gain_h12"
    judged = learnability(soft.assign(gain_h12=0.0), folds, ["f"], cfg).iloc[0]
    assert judged["mean"] == 0.0 and judged["top_mean"] == 0.0


# --- Lambda from a training-side quantile (ADR-0011 amendment, M6-3) ------------------------------


def _decision_rows() -> tuple[pd.DataFrame, np.ndarray]:
    """Three decision rows; A_2 at t 0 has no CBC row."""
    rows = pd.DataFrame(
        {
            "patient_id": ["A_1", "A_1", "A_1", "A_1", "A_2"],
            "t": [0, 0, 12, 12, 0],
            "panel": ["LACTATE", "CBC", "LACTATE", "CBC", "LACTATE"],
        }
    )
    return rows, np.array([0.2, 0.3, 0.5, 0.2, 0.1])


def test_lambda_is_the_quantile_of_the_best_voi_per_cost_over_decision_rows() -> None:
    rows, voi = _decision_rows()
    costs = {"LACTATE": 1.0, "CBC": 2.0}
    # Per decision row, max over panels of VoI / cost: (A_1, 0) max(0.2, 0.15) = 0.2,
    # (A_1, 12) max(0.5, 0.1) = 0.5, (A_2, 0) 0.1 (its CBC is missing, so skipped).
    # Sorted [0.1, 0.2, 0.5]: median 0.2; q 0.75 at position 1.5 -> 0.35.
    assert lambda_from_quantile(rows, voi, costs, 0.5) == pytest.approx(0.2)
    assert lambda_from_quantile(rows, voi, costs, 0.75) == pytest.approx(0.35)


def test_lambda_from_quantile_needs_q_in_the_open_unit_interval_and_aligned_voi() -> None:
    rows, voi = _decision_rows()
    costs = {"LACTATE": 1.0, "CBC": 1.0}
    for q in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="quantile"):
            lambda_from_quantile(rows, voi, costs, q)
    with pytest.raises(ValueError, match="aligned"):
        lambda_from_quantile(rows, voi[:-1], costs, 0.5)


def test_learnability_can_reuse_a_precomputed_oof_voi() -> None:
    rows, folds = _learnable()
    cfg = load_voi_policy_config(RAW)
    predicted = oof_voi(rows, folds, ["f"], cfg)
    pd.testing.assert_frame_equal(
        learnability(rows, folds, ["f"], cfg, voi=predicted),
        learnability(rows, folds, ["f"], cfg),
    )
    # The given VoI is the ranking: reversed, the top share is the other end.
    flipped = learnability(rows, folds, ["f"], cfg, voi=-predicted).iloc[0]
    true = rows["gain_h12"].to_numpy()
    top = np.argsort(predicted, kind="stable")[: int(round(0.1 * len(rows)))]
    assert flipped["top_mean"] == pytest.approx(true[top].mean())


def test_lambda_from_quantile_ignores_the_row_index_and_needs_every_cost() -> None:
    rows, voi = _decision_rows()
    shuffled = rows.set_axis([40, 3, 17, 8, 1])
    assert lambda_from_quantile(shuffled, voi, {"LACTATE": 1.0, "CBC": 2.0}, 0.5) == 0.2
    with pytest.raises(ValueError, match="CBC"):
        lambda_from_quantile(rows, voi, {"LACTATE": 1.0}, 0.5)


def test_lambda_from_quantile_skips_nan_voi_and_refuses_when_nothing_is_left() -> None:
    rows, voi = _decision_rows()
    costs = {"LACTATE": 1.0, "CBC": 2.0}
    # (A_1, 12) LACTATE NaN -> that row's best is CBC 0.2 / 2 = 0.1; (A_2, 0) all NaN -> dropped.
    # Left: (A_1, 0) 0.2 and (A_1, 12) 0.1; median 0.15.
    holes = np.array([0.2, 0.3, np.nan, 0.2, np.nan])
    assert lambda_from_quantile(rows, holes, costs, 0.5) == pytest.approx(0.15)
    with pytest.raises(ValueError, match="no finite"):
        lambda_from_quantile(rows, np.full(len(rows), np.nan), costs, 0.5)


# --- Lambda for a drop share (M6-3, ADR-0012): one quantile over the training draws --------------


def _draws() -> tuple[pd.DataFrame, np.ndarray]:
    """Five training draws (one row each); two share a decision row but count apart."""
    rows = pd.DataFrame(
        {
            "patient_id": ["A_1", "A_1", "A_1", "A_2", "A_2"],
            "t": [0, 0, 5, 3, 9],
            "panel": ["LACTATE", "CBC", "CBC", "ABG", "CBC"],
        }
    )
    return rows, np.array([0.4, -0.1, 0.3, np.nan, 0.05])


def test_lambda_for_a_drop_share_is_the_quantile_of_voi_per_cost_over_every_draw() -> None:
    rows, voi = _draws()
    costs = {"LACTATE": 2.0, "CBC": 1.0, "ABG": 1.0}
    # VoI / cost per draw: 0.2, -0.1, 0.3, NaN (skipped), 0.05 -> sorted [-0.1, 0.05, 0.2, 0.3].
    # q 0.5 at position 1.5 -> 0.125; q 0.25 at 0.75 -> -0.1 + 0.75 * 0.15 = 0.0125.
    assert lambda_for_drop_share(rows, voi, costs, 0.5) == pytest.approx(0.125)
    assert lambda_for_drop_share(rows, voi, costs, 0.25) == pytest.approx(0.0125)


def test_lambda_for_a_drop_share_is_never_clipped() -> None:
    rows, _ = _draws()
    costs = {"LACTATE": 1.0, "CBC": 1.0, "ABG": 1.0}
    voi = np.array([-0.4, -0.3, -0.2, -0.1, -0.5])
    # Sorted [-0.5, -0.4, -0.3, -0.2, -0.1]: the median -0.3 stays negative, so half are kept.
    assert lambda_for_drop_share(rows, voi, costs, 0.5) == pytest.approx(-0.3)


def test_lambda_for_a_drop_share_refuses_no_finite_voi_bad_q_and_misalignment() -> None:
    rows, voi = _draws()
    costs = {"LACTATE": 1.0, "CBC": 1.0, "ABG": 1.0}
    with pytest.raises(ValueError, match="no finite"):
        lambda_for_drop_share(rows, np.full(len(rows), np.nan), costs, 0.5)
    with pytest.raises(ValueError, match="no finite"):
        lambda_for_drop_share(rows.iloc[:0], np.empty(0), costs, 0.5)
    for q in (0.0, 1.0, -0.1, True):
        with pytest.raises(ValueError, match="share"):
            lambda_for_drop_share(rows, voi, costs, q)
    with pytest.raises(ValueError, match="aligned"):
        lambda_for_drop_share(rows, voi[:-1], costs, 0.5)
    with pytest.raises(ValueError, match="ABG"):
        lambda_for_drop_share(rows, voi, {"LACTATE": 1.0, "CBC": 1.0}, 0.5)


def test_the_training_drop_share_counts_ties_at_lambda_as_dropped() -> None:
    # 4 CBC draws at VoI 0 and 4 TROPONIN at 0.1 .. 0.4 (cost 1): the 0.25-quantile sits at
    # position 1.75 of the sorted values, so lambda = 0. Keep iff VoI > 0, strictly: the 4 tied
    # CBC draws are all dropped, a training drop share of 0.5, not 0.25.
    rows = pd.DataFrame(
        {"patient_id": "A_1", "t": range(8), "panel": ["CBC"] * 4 + ["TROPONIN"] * 4}
    )
    voi = np.array([0.0] * 4 + [0.1, 0.2, 0.3, 0.4])
    costs = {"CBC": 1.0, "TROPONIN": 1.0}
    lam = lambda_for_drop_share(rows, voi, costs, 0.25)
    assert lam == 0.0
    assert train_drop_share(rows, voi, costs, lam) == 0.5
    assert train_drop_share(rows, voi, costs, 0.25) == 0.75  # 0.1 and 0.2 drop too


def test_the_training_drop_share_drops_a_nan_voi() -> None:
    # The strict rule keeps iff VoI > lambda x cost; a NaN VoI never passes it.
    rows = pd.DataFrame({"patient_id": "A_1", "t": [0, 1], "panel": ["CBC", "CBC"]})
    assert train_drop_share(rows, np.array([np.nan, 1.0]), {"CBC": 1.0}, 0.0) == 0.5
