"""The EDC screen (M9-1 Tier 3, ADR-0014 §5): residual-bootstrap samples, the expected decision
change, the injected view, the drop-score guard and the go/no-go rule. Hand-built tables only;
every expected value is worked out by hand in the comments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from feature_toy import _patient
from test_build_voi_features import _run, _setup
from test_runner import CLEAN, shared, toy  # noqa: F401  (pytest fixtures)

import sepsis.labels.build_voi as targets_cli
import sepsis.labels.build_voi_features as features_cli
import sepsis.replay.edc_screen as screen_cli
from sepsis.config import CLEANING_CONFIG, FEATURES_CONFIG, load_yaml
from sepsis.data.clean import clean
from sepsis.data.panels import PANELS_CONFIG
from sepsis.data.view import view_table
from sepsis.eval.run_experiment import RunRefusedError
from sepsis.labels.voi import counterfactual_reveal_rows, make_copies
from sepsis.replay.edc import (
    check_drop_scores,
    check_keep_scores,
    edc_decision,
    edc_share,
    fold_samples,
    injected_variants,
    interval_coverage,
    load_edc_config,
    oof_lab_means,
    report_parts,
    sample_draws,
    sample_values,
    signal_measures,
    variant_rows_t1,
)

CLEANING = load_yaml(CLEANING_CONFIG)
PANELS = load_yaml(PANELS_CONFIG)
FEATURES = load_yaml(FEATURES_CONFIG)
NAN = np.nan


# --- Seam 1: sample_values ------------------------------------------------------------------------


def _hand_samples() -> np.ndarray:
    # One draw, labs (a, b, c); a and b recorded at t, c not. Mean forecast (1, 10, 100).
    # Residual pool rows: r0 = (0.5, -2, 5), r1 = (-1.3, NaN, 1), r2 = (10, 50, 0).
    # Picks for k = 0, 1, 2: r0, r2, r1. Range a [0, 5], b [0, 30], c [0, 1000].
    mean = np.array([[1.0, 10.0, 100.0]])
    recorded = np.array([[True, True, False]])
    pool = np.array([[0.5, -2.0, 5.0], [-1.3, NAN, 1.0], [10.0, 50.0, 0.0]])
    picks = np.array([[0, 2, 1]])
    # k = 2 draws r1, which has no residual for b: b falls back to one of b's finite pool
    # residuals (-2 from r0, 50 from r2); u = 0.2 picks floor(0.2 * 2) = 0, i.e. -2.
    fallback = np.full((1, 3, 3), 0.9)
    fallback[0, 2, 1] = 0.2
    return sample_values(
        mean,
        recorded,
        pool,
        picks,
        fallback,
        low=np.array([0.0, 0.0, 0.0]),
        high=np.array([5.0, 30.0, 1000.0]),
    )


def test_samples_are_the_mean_plus_one_shared_residual_row() -> None:
    samples = _hand_samples()
    assert samples.shape == (1, 3, 3)
    np.testing.assert_allclose(samples[0, 0, :2], [1.5, 8.0])  # (1 + 0.5, 10 - 2): both from r0


def test_samples_are_clipped_to_the_plausible_range() -> None:
    samples = _hand_samples()
    np.testing.assert_allclose(samples[0, 1, :2], [5.0, 30.0])  # (11, 60) from r2, clipped
    np.testing.assert_allclose(samples[0, 2, 0], 0.0)  # 1 - 1.3 = -0.3, clipped at 0


def test_a_missing_shared_residual_falls_back_to_the_labs_own_pool() -> None:
    np.testing.assert_allclose(_hand_samples()[0, 2, 1], 8.0)  # 10 + (-2)


def test_unrecorded_labs_are_never_sampled() -> None:
    assert np.isnan(_hand_samples()[0, :, 2]).all()


def test_sample_values_refuses_misshapen_inputs() -> None:
    with pytest.raises(ValueError):
        sample_values(
            np.zeros((1, 2)),
            np.ones((1, 2), dtype=bool),
            np.zeros((3, 3)),
            np.zeros((1, 2), dtype=int),
            np.zeros((1, 2, 2)),
            low=np.zeros(2),
            high=np.ones(2),
        )


# --- Seam 2: edc_share ----------------------------------------------------------------------------


def test_edc_is_the_share_of_samples_that_flip_the_drop_alarm() -> None:
    # Threshold 0.5, alarm iff score > 0.5 (strictly).
    # Draw 0: drop no alarm; samples 0.2, 0.8, 0.5, 0.4 alarm 0, 1, 0, 0: 1 of 4 differ.
    # Draw 1: drop alarm; samples 0.9, 0.9, 0.1, 0.7 alarm 1, 1, 0, 1: 1 of 4 differ.
    # Draw 2: drop no alarm; samples 0.6, 0.7, 0.8, 0.9 all alarm: 4 of 4 differ.
    scores = np.array([[0.2, 0.8, 0.5, 0.4], [0.9, 0.9, 0.1, 0.7], [0.6, 0.7, 0.8, 0.9]])
    out = edc_share(scores, np.array([0, 1, 0]), threshold=0.5)
    np.testing.assert_allclose(out, [0.25, 0.25, 1.0])


def test_a_sample_equal_to_the_recorded_value_reproduces_the_keep_view() -> None:
    record, draws = _lactate_patient()
    variants = injected_variants(record, draws, "LACTATE", np.array([[[3.0]]]), PANELS)
    keys, X = variant_rows_t1(variants, FEATURES, PANELS)
    keep = X[(keys["variant"] == 1).to_numpy()].reset_index(drop=True)
    same = X[(keys["variant"] == 2).to_numpy()].reset_index(drop=True)
    pd.testing.assert_frame_equal(keep, same)  # same features, so any scorer gives the same alarm


def test_interval_coverage_counts_recorded_values_inside_the_sample_interval() -> None:
    # Lab 0: samples 1..5 have 10%-90% interval [1.4, 4.6]; recorded 2 inside, 5 outside.
    # Lab 1 is recorded only at draw 0 (3 inside [1.4, 4.6]).
    samples = np.zeros((2, 5, 2))
    samples[:, :, 0] = [1, 2, 3, 4, 5]
    samples[:, :, 1] = [1, 2, 3, 4, 5]
    samples[1, :, 1] = NAN
    recorded = np.array([[2.0, 3.0], [5.0, NAN]])
    share, count = interval_coverage(samples, recorded, (0.1, 0.9))
    np.testing.assert_allclose(share, [0.5, 1.0])
    np.testing.assert_array_equal(count, [2, 1])


# --- Seam 3: the injected view --------------------------------------------------------------------


def _lactate_patient() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One patient of 12 rows, Lactate only at rows 3 (2.0) and 6 (3.0); the draw is row 6."""
    record = _patient("A_1", 12, seed=1, first_lab_row=0)
    record["Lactate"] = NAN
    record.loc[3, "Lactate"] = 2.0
    record.loc[6, "Lactate"] = 3.0
    return clean(record, CLEANING), pd.DataFrame({"patient_id": ["A_1"], "t": [6]})


def _variant_view(variants, variant: int) -> pd.DataFrame:
    view = view_table(variants.record, variants.reveal)
    mine = (variants.variant == variant)[view.values.index]
    values = view.values[mine].set_index("hour")
    lab_rows = view.lab_rows[mine].set_index("hour")
    return values.assign(lactate_row=lab_rows["Lactate"])


def test_a_sample_written_at_t_is_shown_from_t_plus_1_never_at_t() -> None:
    record, draws = _lactate_patient()
    variants = injected_variants(record, draws, "LACTATE", np.array([[[7.5]]]), PANELS)
    shown = _variant_view(variants, 2)
    assert shown.index.max() == 7  # copies run to t + 1
    assert shown.loc[6, "Lactate"] == 2.0 and shown.loc[6, "lactate_row"] == 3  # not at t
    assert shown.loc[7, "Lactate"] == 7.5 and shown.loc[7, "lactate_row"] == 6  # from t + 1


def test_the_feature_row_at_t_plus_1_shows_the_sample_with_hours_since_1() -> None:
    record, draws = _lactate_patient()
    variants = injected_variants(record, draws, "LACTATE", np.array([[[7.5]]]), PANELS)
    keys, X = variant_rows_t1(variants, FEATURES, PANELS)
    assert list(keys["variant"]) == [0, 1, 2] and (keys["hour"] == 7).all()
    assert (keys["patient_id"] == "A_1").all() and (keys["t"] == 6).all()
    assert list(X["Lactate"]) == [2.0, 3.0, 7.5]  # drop shows row 3; keep row 6; sample
    assert list(X["hours_since_LACTATE"]) == [4, 1, 1]  # 7 - 3, 7 - 6, 7 - 6


def test_the_drop_view_is_the_draw_scope_without_request() -> None:
    record, draws = _lactate_patient()
    variants = injected_variants(record, draws, "LACTATE", np.array([[[7.5]]]), PANELS)
    copies = make_copies(record, draws, horizon=1)
    expected = counterfactual_reveal_rows(
        copies, PANELS, "LACTATE", with_request=False, scope="draw"
    )
    drop = variants.reveal[variants.variant == 0].reset_index(drop=True)
    labs = [c for c in expected.columns if c not in ("patient_id", "hour")]
    pd.testing.assert_frame_equal(drop[["hour", *labs]], expected[["hour", *labs]])


def test_a_sample_for_a_lab_not_recorded_at_t_is_refused() -> None:
    record, _ = _lactate_patient()
    draws = pd.DataFrame({"patient_id": ["A_1"], "t": [5]})  # no Lactate recorded at row 5
    with pytest.raises(ValueError, match="recorded"):
        injected_variants(record, draws, "LACTATE", np.array([[[7.5]]]), PANELS)


# --- Seam 4: the guard ----------------------------------------------------------------------------


def test_drop_scores_within_atol_pass() -> None:
    check_drop_scores(np.array([0.1, 0.2]), np.array([0.1, 0.2 + 1e-9]), atol=1e-6)


def test_a_mismatched_score_without_t1_raises() -> None:
    with pytest.raises(ValueError, match="score_without_t1"):
        check_drop_scores(np.array([0.1, 0.2]), np.array([0.1, 0.2 + 1e-3]), atol=1e-6)


def test_a_missing_cached_score_raises() -> None:
    with pytest.raises(ValueError, match="score_without_t1"):
        check_drop_scores(np.array([0.1, 0.2]), np.array([0.1, NAN]), atol=1e-6)


def test_keep_scores_matching_the_cached_change_pass() -> None:
    # |keep - drop| = 0.05 and 0.0, as cached in dscore_t1.
    check_keep_scores(np.array([0.15, 0.2]), np.array([0.1, 0.2]), np.array([0.05, 0.0]), atol=1e-6)


def test_a_keep_score_off_the_cached_change_raises() -> None:
    with pytest.raises(ValueError, match="dscore_t1"):
        check_keep_scores(
            np.array([0.15, 0.3]), np.array([0.1, 0.2]), np.array([0.05, 0.0]), atol=1e-6
        )


# --- Subsample, measures, decision ----------------------------------------------------------------


def test_the_subsample_takes_patients_in_turn() -> None:
    # LACTATE: A_1 has 10 draws, A_2 and A_3 one each. n = 4: one per patient (3), then A_1 again.
    draws = pd.DataFrame(
        {
            "patient_id": ["A_1"] * 10 + ["A_2", "A_3"],
            "t": [*range(10), 4, 5],
            "panel": "LACTATE",
        }
    )
    for seed in range(5):
        out = sample_draws(draws, 4, np.random.default_rng(seed))
        assert out["patient_id"].value_counts().to_dict() == {"A_1": 2, "A_2": 1, "A_3": 1}
    assert len(sample_draws(draws, 50, np.random.default_rng(0))) == 12  # fewer than n: all


def test_the_subsample_is_per_panel() -> None:
    draws = pd.DataFrame(
        {"patient_id": ["A_1"] * 3 + ["A_2"] * 3, "t": [1, 2, 3] * 2, "panel": ["CBC"] * 6}
    )
    draws.loc[[0, 3], "panel"] = "LACTATE"
    out = sample_draws(draws, 1, np.random.default_rng(0))
    assert sorted(out["panel"]) == ["CBC", "LACTATE"]


def test_the_paired_autoc_difference_of_edc_and_band() -> None:
    # True (1, 0, 0). EDC (0.9, 0.1, 0.2) ranks the true row first: top-k means 1, 1/2, 1/3,
    # their mean 11/18, minus the mean 1/3: AUTOC 5/18. BAND (0.1, 0.9, 0.2) ranks it last:
    # top-k means 0, 0, 1/3, mean 1/9, minus 1/3: -2/9. Difference 5/18 + 4/18 = 1/2.
    rows = signal_measures(
        {"gain_h12": np.array([1.0, 0.0, 0.0])},
        {"EDC": np.array([0.9, 0.1, 0.2]), "BAND": np.array([0.1, 0.9, 0.2])},
        np.array(["A_1", "A_2", "A_3"]),
        qs=[0.5],
        reps=20,
        rng=0,
        level=0.95,
        candidate="EDC",
        reference="BAND",
    )
    by = {(r["signal"], r["measure"]): r for r in rows}
    assert by[("EDC", "autoc")]["est"] == pytest.approx(5 / 18)
    assert by[("BAND", "autoc")]["est"] == pytest.approx(-2 / 9)
    assert by[("EDC-BAND", "autoc")]["est"] == pytest.approx(0.5)
    for r in rows:
        assert r["lo"] <= r["est"] <= r["hi"]


def _gate_rows(part: str, outer: int | None, edc_lo: float, diff_lo: float) -> list[dict]:
    base = {"part": part, "outer_fold": outer, "true_value": "gain_h12", "measure": "autoc"}
    return [
        base | {"signal": "EDC", "lo": edc_lo},
        base | {"signal": "EDC-BAND", "lo": diff_lo},
        base | {"signal": "EDC", "lo": 1.0, "true_value": "flip_t1"},  # never gates
    ]


def test_the_decision_needs_both_bounds_in_enough_setups_and_mix_majorities() -> None:
    rows = _gate_rows("A_to_B", None, 0.01, 0.02)  # pass
    rows += _gate_rows("B_to_A", None, 0.01, -0.01)  # EDC > 0 but not above BAND: fail
    for k in range(5):  # mix_to_A passes in 3 of 5 folds: a majority
        rows += _gate_rows("mix_to_A", k, 0.01 if k < 3 else -0.01, 0.01)
    for k in range(5):  # mix_to_B passes in 2 of 5 folds: no majority
        rows += _gate_rows("mix_to_B", k, 0.01, 0.01 if k < 2 else -0.01)
    out = edc_decision(rows, true_value="gain_h12", candidate="EDC", reference="BAND", min_setups=2)
    assert out["passed"] == {"A_to_B": True, "B_to_A": False, "mix_to_A": True, "mix_to_B": False}
    assert out["go"] is True
    stricter = edc_decision(
        rows, true_value="gain_h12", candidate="EDC", reference="BAND", min_setups=3
    )
    assert stricter["go"] is False


# --- Config ---------------------------------------------------------------------------------------


def test_the_edc_screen_config_loads() -> None:
    cfg = load_edc_config(load_yaml("configs/edc_screen.yaml"))
    assert cfg.samples == 10 and cfg.true_value == "gain_h12"


@pytest.mark.parametrize(
    "change",
    [
        {"samples": 0},
        {"n_per_panel": -1},
        {"coverage_interval": [0.9, 0.1]},
        {"forecaster": {"seed": 3}},
        {"true_value": "soft0.1_h12"},
        {"min_setups": 5},
        {"bootstrap": {"reps": 1, "seed": 0, "ci": 0.95}},
    ],
)
def test_a_bad_edc_screen_config_is_refused(change: dict) -> None:
    raw = load_yaml("configs/edc_screen.yaml") | change
    with pytest.raises(ValueError):
        load_edc_config(raw)


# --- Forecaster -----------------------------------------------------------------------------------


def test_the_forecast_of_a_fold_never_sees_that_folds_values() -> None:
    # 12 rows in folds 0, 1, 2; lab 0 recorded everywhere, lab 1 only in fold 0.
    X = pd.DataFrame({"x": np.arange(12, dtype=float)})
    folds = np.repeat([0, 1, 2], 4)
    values = np.c_[np.arange(12, dtype=float), np.full(12, NAN)]
    values[folds == 0, 1] = 5.0
    params = {"n_estimators": 5, "min_child_samples": 1, "min_data_in_bin": 1}
    before = oof_lab_means(X, values, folds, params, seed=0)
    changed = values.copy()
    changed[folds == 0, 0] += 100.0  # fold 0's own values change, its forecast must not
    after = oof_lab_means(X, changed, folds, params, seed=0)
    np.testing.assert_allclose(before[folds == 0], after[folds == 0])
    assert np.isnan(before[folds == 0, 1]).all()  # no other fold recorded lab 1
    assert np.allclose(before[folds != 0, 1], 5.0)  # one value seen: the forecast is it


def test_a_draw_is_sampled_from_the_residuals_of_other_folds_only() -> None:
    # Draws in folds 0 and 1 (mean 0, one lab recorded). Fold 0's residuals are all +1, fold 1's
    # all -1: a fold-0 draw may only get -1, a fold-1 draw only +1.
    residual = np.array([[1.0], [1.0], [-1.0], [-1.0]])
    pool_folds = np.array([0, 0, 1, 1])
    out = fold_samples(
        mean=np.zeros((2, 1)),
        recorded=np.ones((2, 1), dtype=bool),
        draw_folds=np.array([0, 1]),
        residual=residual,
        pool_folds=pool_folds,
        samples=5,
        rng=np.random.default_rng(0),
        low=np.array([-10.0]),
        high=np.array([10.0]),
    )
    assert out.shape == (2, 5, 1)
    assert (out[0] == -1.0).all() and (out[1] == 1.0).all()


def test_a_fold_without_other_residuals_is_refused() -> None:
    with pytest.raises(ValueError, match="other folds"):
        fold_samples(
            mean=np.zeros((1, 1)),
            recorded=np.ones((1, 1), dtype=bool),
            draw_folds=np.array([0]),
            residual=np.array([[1.0]]),
            pool_folds=np.array([0]),
            samples=2,
            rng=np.random.default_rng(0),
            low=np.array([-10.0]),
            high=np.array([10.0]),
        )


def test_mix_draws_are_reported_per_hospital_and_cross_setups_as_themselves() -> None:
    hospital = pd.Series({"A_1": "A", "B_1": "B"})
    ids = pd.Series(["A_1", "B_1", "A_1"])
    assert list(report_parts("mix", ids, hospital)) == ["mix_to_A", "mix_to_B", "mix_to_A"]
    assert list(report_parts("A_to_B", ids[[0, 2]], hospital)) == ["A_to_B", "A_to_B"]


# --- The CLI on the toy project of the runner tests (no real data) -------------------------------

SMALL = {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 2}


def _edc_config(project: dict, voi: Path, id: str = "edc-toy") -> Path:  # noqa: F811
    stability = project["root"] / "stability.yaml"
    body = load_yaml("configs/stability.yaml")
    body["model"]["classifier"] = SMALL
    stability.write_text(yaml.safe_dump(body))
    raw = load_yaml("configs/edc_screen.yaml") | {
        "id": id,
        "source_run": "toy-src",
        "targets_config": str(voi),
        "stability_config": str(stability),
        "samples": 3,
        "n_per_panel": 4,
        "chunk_draws": 3,
        "forecaster": SMALL,
        "bootstrap": {"reps": 5, "seed": 0, "ci": 0.95},
    }
    path = project["root"] / f"{id}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _draw_caches(project: dict) -> Path:  # noqa: F811
    _setup(project)
    voi = project["root"] / "voi_draws.yaml"
    body = load_yaml("configs/voi_draws.yaml")
    voi.write_text(yaml.safe_dump(body | {"source_run": "toy-src", "chunk_patients": 7}))
    assert _run(project, voi, targets_cli) == 0
    assert _run(project, voi, features_cli) == 0
    return voi


def _edc(project: dict, config: Path, *extra: str) -> int:  # noqa: F811
    return screen_cli.main([str(config), *extra], root=project["root"], git_check=CLEAN)


@pytest.mark.slow
def test_the_edc_screen_writes_every_fit_and_no_log_row(toy, capsys) -> None:  # noqa: F811
    voi = _draw_caches(toy)
    log = toy["root"] / "experiments" / "LOG.md"
    before = log.read_text(encoding="utf-8")
    config = _edc_config(toy, voi)
    assert _edc(toy, config, "--pilot", "14") == 0  # one fit, timed, nothing written
    out = toy["root"] / "experiments" / "runs" / "edc-toy"
    assert not out.exists() and "[edc pilot]" in capsys.readouterr().out
    assert _edc(toy, config) == 0
    draws = pd.read_parquet(out / "draws.parquet")
    assert {"A_to_B", "B_to_A", "mix"} == set(draws["setup"])
    assert set(draws["part"]) == {"A_to_B", "B_to_A", "mix_to_A", "mix_to_B"}
    assert draws["edc"].between(0, 1).all() and draws["flip_t1"].isin([0, 1]).all()
    assert (draws["band"] <= 0).all() and draws["stable_signal"].between(0, 1).all()
    # never more than n_per_panel draws of a panel in one fit
    assert draws.groupby(["setup", "outer_fold", "panel"], dropna=False).size().max() <= 4
    measures = pd.read_parquet(out / "measures.parquet")
    assert {"EDC", "BAND", "STABLE", "EDC-BAND"} <= set(measures["signal"])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["decision"]["go"] in (True, False)
    assert log.read_text(encoding="utf-8") == before
    with pytest.raises(RunRefusedError, match="exists"):
        _edc(toy, config)


@pytest.mark.slow
def test_the_screen_stops_when_the_drop_view_misses_the_cache(toy, monkeypatch) -> None:  # noqa: F811
    voi = _draw_caches(toy)
    real = screen_cli.load_voi_inputs

    def shifted(*args, **kwargs):  # the cached score_without_t1 off by 1, on disk untouched
        inputs = real(*args, **kwargs)
        for table in inputs.targets.values():
            table["score_without_t1"] = table["score_without_t1"] + 1.0
        return inputs

    monkeypatch.setattr(screen_cli, "load_voi_inputs", shifted)
    with pytest.raises(ValueError, match="score_without_t1"):
        _edc(toy, _edc_config(toy, voi))
