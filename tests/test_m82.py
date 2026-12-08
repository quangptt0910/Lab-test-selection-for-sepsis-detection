"""The M8-2 dev driver (`sepsis.eval.m82`): its config, the stored-alarm and dev-only checks, one
toy setup through calibration and burden, and the explanation checks on a fit's eval rows.
Hand-built tables (tests/eval_toy.py); no patient data. The head chef runs the driver."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from eval_toy import hours, split_table
from test_explain import FEATURES, Linear, W, _rows

import sepsis.eval.bootstrap as bootstrap_module
from sepsis.config import load_yaml
from sepsis.data.panels import PANELS_CONFIG
from sepsis.eval.calibration import fit_thresholds
from sepsis.eval.m82 import (
    _previous_rows,
    analyse_setup,
    check_stored_alarms,
    explain_checks,
    log_keys,
    validate_m82_config,
)
from sepsis.eval.scorer import score
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants, utility_targets

C = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))
PROJECT = load_yaml("configs/m82_dev.yaml")


# --- Config ---------------------------------------------------------------------------------------


def test_the_project_config_is_valid_and_dev_only() -> None:
    cfg = validate_m82_config(PROJECT)
    assert cfg["source_run"] == "b2-001" and cfg["reference_runs"] == ["b0-001", "news-001"]
    assert (
        cfg["persistence"]
        == load_yaml("configs/final_eval.yaml")["operating_points"]["persistence"]
    )


@pytest.mark.parametrize(
    "change",
    [
        {"source_run": "final-b2-s0"},
        {"reference_runs": ["final-b0"]},
        {"bootstrap": {**PROJECT["bootstrap"], "measures": ["auroc"]}},
        {"reference_measures": ["calibration_slope"]},
        {"rank_measures": ["brier"]},
        {"demo": {**PROJECT["demo"], "setup": "mix"}},
        {"demo": {**PROJECT["demo"], "selection": {**PROJECT["demo"]["selection"], "miss": "x"}}},
        {"utility_bins": 0},
        {"extra": 1},
    ],
)
def test_a_bad_config_is_refused(change: dict) -> None:
    with pytest.raises(ValueError):
        validate_m82_config({**PROJECT, **change})


# --- Checks ---------------------------------------------------------------------------------------


def test_stored_alarms_must_be_score_above_the_fits_threshold() -> None:
    scored = pd.DataFrame({"outer_fold": [0, 0, 1], "score": [0.1, 0.3, 0.3], "alarm": [0, 1, 0]})
    check_stored_alarms(scored, {0: 0.2, 1: 0.3})  # 0.3 > 0.3 is no alarm (strict)
    with pytest.raises(ValueError, match="alarms"):
        check_stored_alarms(scored.assign(alarm=[0, 1, 1]), {0: 0.2, 1: 0.3})


def test_previous_rows_stay_within_a_patient_and_need_row_t_minus_1() -> None:
    keys = pd.DataFrame({"patient_id": ["a", "a", "a", "b", "b"], "hour": [0, 1, 3, 0, 1]})
    assert _previous_rows(keys).tolist() == [-1, 0, -1, -1, 3]


def test_mix_is_reported_per_hospital() -> None:
    scored = pd.DataFrame({"patient_id": ["A_s", "B_s", "A_n"]})
    masks = log_keys(scored, "mix", split_table())
    assert {k: v.tolist() for k, v in masks.items()} == {
        "mix_A": [True, False, True],
        "mix_B": [False, True, False],
    }


# --- One toy setup through calibration and burden -------------------------------------------------


def _toy_a_to_b(threshold: float = 0.5) -> tuple[pd.DataFrame, list]:
    """A_to_B: out-of-fold rows of A_s, A_n (the training side), scored rows of B_s, B_n."""
    gen = np.random.default_rng(0)
    table = hours()
    score = gen.normal(size=len(table)) + table["SepsisLabel"].to_numpy()
    pred = table[["patient_id", "hour"]].assign(score=score, outer_fold=None, inner_fold=-1)
    train = table["patient_id"].str.startswith("A")
    pred["kind"] = np.where(train, "oof", "scored")
    pred["alarm"] = (pred["score"] > threshold).astype(int)
    return pred, [{"outer_fold": None, "threshold": threshold}]


def _analyse(pred: pd.DataFrame, entries: list, setup: str = "A_to_B", **kwargs) -> dict:
    table = hours()
    settings = {**PROJECT["bootstrap"], "resamples": 20}
    defaults = dict(
        targets=utility_targets(table[["patient_id", "hour", "SepsisLabel"]], C),
        cleaned=table.assign(Lactate=np.nan),
        panels_config=load_yaml(PANELS_CONFIG),
        settings=settings,
        measures=list(settings["measures"]),
        persistence={"alarms": 3, "window_rows": 5},
        rank_measures=["auroc", "auprc"],
        utility_bins=4,
        calibrate=True,
    )
    return analyse_setup(pred, entries, table, split_table(), setup, C, **{**defaults, **kwargs})


def test_a_toy_setup_gets_its_map_curves_cis_and_burden() -> None:
    pred, entries = _toy_a_to_b()
    out = _analyse(pred, entries)
    (fit,) = out["calibration"]["fits"]
    assert fit["outer_fold"] is None and fit["threshold"] == 0.5 and fit["platt"]["b"] > 0
    assert set(out["utility_calibration"]["oof"]) == {"A_to_B"}
    assert out["utility_calibration"]["eval"]["A_to_B"]["positions"][0]["threshold"] == 0.5
    ci = out["measures"]["A_to_B"]
    assert {"calibration_slope", "utility", "patient_ppv"} <= set(ci["ci"])
    assert "persistence" in ci["secondary"] and "reliability_curve" in ci["point"]
    burden = out["burden"]["A_to_B"]
    assert set(burden) == {"alarm", "persistence", "labs_per_patient_day_as_recorded"}
    assert burden["alarm"]["patients"] == 2  # B_s, B_n
    assert burden["labs_per_patient_day_as_recorded"] == 0.0  # no lab recorded in the toy


def test_a_reference_run_gets_no_calibration_and_no_calibration_points(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("ICI computed for a reference run")

    monkeypatch.setattr(bootstrap_module, "ici_points", forbidden)
    monkeypatch.setattr(bootstrap_module, "reliability_curve", forbidden)
    pred, entries = _toy_a_to_b()
    out = _analyse(pred, entries, calibrate=False, measures=["utility", "patient_ppv"])
    assert "calibration" not in out and "utility_calibration" not in out
    point = out["measures"]["A_to_B"]["point"]
    assert "reliability_curve" not in point and "ici" not in point
    assert set(out["measures"]["A_to_B"]["ci"]) == {"utility", "patient_ppv", "auroc", "auprc"}


def test_nne_at_first_crossing_has_the_inverted_ppv_interval() -> None:
    pred, entries = _toy_a_to_b()
    out = _analyse(pred, entries)
    low, high = out["measures"]["A_to_B"]["ci"]["patient_ppv"]["ci"]
    alarm = out["burden"]["A_to_B"]["alarm"]
    expected = [None if not high else 1 / high, None if not low else 1 / low]
    assert alarm["nne_first_crossing_ci"] == pytest.approx(expected)
    alert = out["measures"]["A_to_B"]["secondary"]["persistence"]["nne"]["ci"]
    assert out["burden"]["A_to_B"]["persistence"]["nne_first_crossing_ci"] == alert


def _toy_mix(threshold: float = 0.5) -> tuple[pd.DataFrame, list]:
    """Mix on the toy dev patients: folds 0 (A_s, B_n) and 1 (A_n, B_s). Each patient is scored
    by its own fold and out of fold in the other; the two fits get different score scales, so
    their display logits rank differently from the raw scores."""
    gen = np.random.default_rng(1)
    table = hours()
    fold = table["patient_id"].map(split_table().set_index("patient_id")["fold"]).astype(int)
    y = table["SepsisLabel"].to_numpy()
    parts = []
    for outer in (0, 1):
        raw = gen.normal(size=len(table)) + y
        scale = 1.0 if outer == 0 else 5.0
        rows = table[["patient_id", "hour"]].assign(
            score=raw * scale, outer_fold=outer, inner_fold=-1
        )
        rows["kind"] = np.where(fold.to_numpy() == outer, "scored", "oof")
        parts.append(rows)
    pred = pd.concat(parts, ignore_index=True)
    pred["alarm"] = (pred["score"] > threshold).astype(int)
    return pred, [
        {"outer_fold": "0", "threshold": threshold},
        {"outer_fold": "1", "threshold": threshold},
    ]


def test_mix_ranks_raw_scores_per_hospital_like_the_scorer() -> None:
    pred, entries = _toy_mix()
    out = _analyse(pred, entries, setup="mix")
    assert set(out["measures"]) == set(out["burden"]) == {"mix_A", "mix_B"}
    assert [f["outer_fold"] for f in out["calibration"]["fits"]] == [0, 1]
    scored = pred[pred["kind"] == "scored"]
    for key in ("mix_A", "mix_B"):
        mine = scored[scored["patient_id"].str.startswith(key[-1])]
        own = hours()[hours()["patient_id"].isin(set(mine["patient_id"]))]
        official = score(own, mine[["patient_id", "hour", "score", "alarm"]])
        assert out["measures"][key]["ci"]["auroc"]["estimate"] == pytest.approx(official.auroc)
        assert out["measures"][key]["ci"]["auprc"]["estimate"] == pytest.approx(official.auprc)


def test_a_decreasing_platt_map_is_recorded_not_used() -> None:
    # Scores that fall with the label give b < 0: no display probability, no calibration measures.
    pred, entries = _toy_a_to_b()
    labels = hours()["SepsisLabel"].to_numpy()
    pred["score"] = np.random.default_rng(0).normal(size=len(pred)) - 3 * labels
    pred["alarm"] = (pred["score"] > 0.5).astype(int)
    out = _analyse(pred, entries)
    assert out["calibration"]["platt"] is None
    assert "not increasing" in out["calibration"]["platt_error"]
    ci = out["measures"]["A_to_B"]
    assert "calibration_slope" not in ci["ci"] and "reliability_curve" not in ci["point"]
    assert "auroc" in ci["ci"]


def test_a_stored_alarm_that_is_not_the_threshold_rule_stops_the_setup() -> None:
    pred, entries = _toy_a_to_b()
    pred.loc[pred.index[-1], "alarm"] = 1 - pred.loc[pred.index[-1], "alarm"]
    with pytest.raises(ValueError, match="alarms"):
        _analyse(pred, entries)


def test_a_test_patient_stops_the_setup() -> None:
    pred, entries = _toy_a_to_b()
    test_rows = hours(["A_t"])[["patient_id", "hour"]].assign(
        score=0.0, outer_fold=None, inner_fold=-1, kind="scored", alarm=0
    )
    with pytest.raises(ValueError, match="dev"):
        _analyse(pd.concat([pred, test_rows], ignore_index=True), entries)


def test_thresholds_of_the_toy_are_read_per_fit() -> None:
    assert fit_thresholds(_toy_a_to_b()[1]) == {None: 0.5}


# --- Explanation checks on a fit's eval rows ------------------------------------------------------


def test_explain_checks_use_alarm_hours_and_their_previous_rows() -> None:
    model = Linear(W, -0.5)
    rows = _rows()  # p rows 4, 5: scores 0.047, 0.349
    X, keys = rows[FEATURES], rows[["patient_id", "hour"]]
    scores = model.predict(X)
    cfg = {"deletion_k": 2, "random_repeats": 2, "seed": 0, "additivity_atol": 1e-6}
    out = explain_checks(model, X, keys, scores, 0.3, cfg)
    assert out["alarm_hours"] == 1
    assert out["additivity"]["rows"] == 2 and out["additivity"]["passed"] is True
    assert out["deletion"]["rows"] == 1
    # Top-2 positive drivers at row 5 (ICULOS apart): Lactate 0.4, HR 0.24 -> drop 0.64.
    assert out["deletion"]["top_k_mean_score_drop"] == pytest.approx(0.64)
    assert out["hour_to_hour"]["pairs"] == 1 and out["hour_to_hour"]["onsets"] == 1
    assert out["hour_to_hour"]["onset_top_changed_driver_share"] == {"lab": 1.0}


# --- The driver end to end on the toy project -----------------------------------------------------

from runner_toy import GRID, experiment  # noqa: E402
from test_final_eval import CLEAN, LIGHTGBM, TEST_IDS, _requested, shared, toy  # noqa: E402, F401

import sepsis.eval.m82 as m82  # noqa: E402
import sepsis.eval.run_experiment as cli  # noqa: E402


def _toy_m82(toy: dict) -> Path:  # noqa: F811
    """A LightGBM dev run (`toy-gbm`, every setup) as the source, the fixture's dummy dev run
    `toy-ref` as the reference, and a small M8-2 config."""
    source = experiment(toy["root"], id="toy-gbm", model=LIGHTGBM)
    assert cli.main([str(source), "--jobs", "1"], root=toy["root"], git_check=CLEAN, grid=GRID) == 0
    cfg = {
        **PROJECT,
        "id": "m82-toy",
        "source_run": "toy-gbm",
        "reference_runs": ["toy-ref"],
        "bootstrap": {**PROJECT["bootstrap"], "resamples": 20},
        "explain": {**PROJECT["explain"], "k": 2, "deletion_k": 2, "random_repeats": 2},
        "demo": {**PROJECT["demo"], "flip_search_max_patients": 5},
    }
    path = toy["root"] / "m82_toy.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    toy["calls"].clear()
    return path


def _m82(toy: dict, config: Path) -> int:  # noqa: F811
    return m82.main([str(config)], root=toy["root"], load=cli.load_dev_tables, git_check=CLEAN)


def test_the_driver_writes_every_output_from_dev_patients_only(toy: dict) -> None:  # noqa: F811
    config = _toy_m82(toy)
    assert _m82(toy, config) == 0
    out = toy["root"] / "experiments" / "runs" / "m82-toy"
    assert not out.with_name("m82-toy.partial").exists()
    for name in ("config.yaml", "measures.json", "burden.json", "utility_calibration.json",
                 "reliability.csv", "utility_calibration.csv", "explain_checks.json",
                 "meta.json", "figures/reliability.png", "figures/utility_calibration.png",
                 "cards/selection.json"):  # fmt: skip
        assert (out / name).exists(), name
    for setup in ("A_to_B", "B_to_A", "mix"):
        assert (out / "toy-gbm" / setup / "calibration.json").exists()
        assert not (out / "toy-ref" / setup).exists()  # references get no calibration
    measures = json.loads((out / "measures.json").read_text(encoding="utf-8"))
    assert set(measures) == {"toy-gbm", "toy-ref"}
    assert set(measures["toy-gbm"]["mix"]) == {"mix_A", "mix_B"}
    assert "reliability_curve" not in measures["toy-ref"]["A_to_B"]["A_to_B"]["point"]
    burden = json.loads((out / "burden.json").read_text(encoding="utf-8"))
    assert "episodes_per_detected_septic_patient" in burden["toy-gbm"]["B_to_A"]["B_to_A"]["alarm"]
    checks = json.loads((out / "explain_checks.json").read_text(encoding="utf-8"))
    expected = {"A_to_B_B", "B_to_A_A"} | {f"mix_fold{k}_{h}" for k in range(5) for h in "AB"}
    assert set(checks) == expected
    assert all(c["additivity"]["passed"] in (True, None) for c in checks.values())
    selection = json.loads((out / "cards" / "selection.json").read_text(encoding="utf-8"))
    assert selection["setup"] == "A_to_B"
    assert set(selection["patients"]) == {"early_catch", "miss", "false_alarm", "drop_flip"}
    for category, pid in selection["patients"].items():
        if pid is None:
            continue
        card = json.loads((out / "cards" / f"{category}.json").read_text(encoding="utf-8"))
        assert card["patient_id"] == pid and card["alarm_cards"]
        assert card["lab_card"]["hour"] == card["card_hour"]
    assert any(selection["patients"].values())
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["eval"] == "dev"
    assert not _requested(toy) & TEST_IDS


def test_the_step_one_outputs_are_written_before_any_refit(toy: dict, monkeypatch) -> None:  # noqa: F811
    config = _toy_m82(toy)

    def stop(*args, **kwargs):
        raise RuntimeError("refit")

    monkeypatch.setattr(m82, "refit_plan", stop)
    with pytest.raises(RuntimeError, match="refit"):
        _m82(toy, config)
    partial = toy["root"] / "experiments" / "runs" / "m82-toy.partial"
    for name in ("measures.json", "burden.json", "utility_calibration.json"):
        assert (partial / name).exists(), name
    assert (partial / "toy-gbm" / "A_to_B" / "calibration.json").exists()
    assert not (partial / "explain_checks.json").exists()


def test_a_final_source_run_is_refused(toy: dict) -> None:  # noqa: F811
    config = _toy_m82(toy)
    meta = toy["root"] / "experiments" / "runs" / "toy-gbm" / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text("utf-8")), "eval": "test"}), "utf-8")
    with pytest.raises(cli.RunRefusedError, match="final"):
        _m82(toy, config)
