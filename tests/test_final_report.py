"""The test-side analysis driver (`sepsis.eval.final_report`, M8-1 slice 5) and the generalised
`sepsis.eval.m82.analyse_setup` it reuses. Hand-built tables (tests/eval_toy.py,
tests/runner_toy.py); no patient data, and the driver never runs on a real run folder here."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from eval_toy import hours, split_table
from runner_toy import GRID, experiment
from test_final_eval import (  # noqa: F401
    CLEAN,
    NEWS_MODEL,
    TAGGED,
    TEST_IDS,
    _replay,
    _replay_config,
    _requested,
    shared,
    toy,
)

import sepsis.data.splits as splits_module
import sepsis.eval.final_eval as fe
import sepsis.eval.final_report as fr
import sepsis.eval.run_experiment as cli
from sepsis.config import load_yaml
from sepsis.data.panels import PANELS_CONFIG
from sepsis.eval.bootstrap import PlattFitError, platt_from_oof
from sepsis.eval.final_report import paired_differences, seed_spread, stored_platt_maps
from sepsis.eval.m82 import analyse_setup
from sepsis.eval.run_experiment import RunRefusedError
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants, utility_targets

C = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))
FINAL = load_yaml("configs/final_eval.yaml")
ALL = ["A_s", "A_n", "B_s", "B_n", "A_t"]  # eval_toy: A_t is the one (septic) A-test patient
SETTINGS = {**FINAL["bootstrap"], "resamples": 20}
ALARM_ONLY = ["utility", "patient_sensitivity", "patient_ppv"]


def _toy_b_to_a(threshold: float = 0.5, seed: int = 0) -> tuple[pd.DataFrame, list]:
    """A final B_to_A setup folder: out-of-fold rows of B-dev (B_s, B_n), scored rows of A-test
    (A_t); one model, one threshold (`outer_fold` None)."""
    table = hours(["B_s", "B_n", "A_t"])
    score = np.random.default_rng(seed).normal(size=len(table)) + table["SepsisLabel"].to_numpy()
    pred = table[["patient_id", "hour"]].assign(score=score, outer_fold=None, inner_fold=-1)
    pred["kind"] = np.where(table["patient_id"] == "A_t", "scored", "oof")
    pred["alarm"] = (pred["score"] > threshold).astype(int)
    return pred, [{"outer_fold": None, "threshold": threshold}]


def _final_analyse(pred: pd.DataFrame, entries: list, **kwargs) -> dict:
    table = hours(ALL)
    defaults = dict(
        targets=utility_targets(table[["patient_id", "hour", "SepsisLabel"]], C),
        cleaned=hours(["A_t"]).assign(Lactate=np.nan),
        panels_config=load_yaml(PANELS_CONFIG),
        settings=SETTINGS,
        measures=ALARM_ONLY,
        rank_measures=["auroc", "auprc"],
        persistence={"alarms": 3, "window_rows": 5},
        utility_bins=4,
        calibrate=False,
        scored_part="test",
    )
    return analyse_setup(pred, entries, table, split_table(), "B_to_A", C, **{**defaults, **kwargs})


# --- analyse_setup: scored rows of the expected part, out-of-fold rows dev -----------------------


def test_a_final_setup_is_analysed_on_its_test_patients() -> None:
    pred, entries = _toy_b_to_a()
    out = _final_analyse(pred, entries)
    assert set(out["measures"]) == {"B_to_A"}
    assert out["burden"]["B_to_A"]["alarm"]["patients"] == 1  # A_t only


def test_the_default_part_is_dev_so_m82_refuses_test_patients() -> None:
    pred, entries = _toy_b_to_a()
    with pytest.raises(ValueError, match="not dev patients"):
        _final_analyse(pred, entries, scored_part="dev")


def test_a_scored_dev_patient_is_refused_in_a_final_setup() -> None:
    pred, entries = _toy_b_to_a()
    pred.loc[pred["patient_id"] == "B_n", "kind"] = "scored"
    with pytest.raises(ValueError, match="not test patients"):
        _final_analyse(pred, entries)


@pytest.mark.parametrize("kind", ["other", None])
def test_a_row_that_is_neither_scored_nor_out_of_fold_is_refused(kind) -> None:
    pred, entries = _toy_b_to_a()
    pred["kind"] = pred["kind"].astype(object)
    pred.loc[pred.index[0], "kind"] = kind  # a B-dev row of no known kind
    with pytest.raises(ValueError, match="kind"):
        _final_analyse(pred, entries)


def _integer_scores(threshold: float) -> tuple[pd.DataFrame, list]:
    """A NEWS-like run: integer scores 0..8 rising with the label, alarm `score > threshold`."""
    pred, _ = _toy_b_to_a(threshold)
    pred["score"] = (pred["hour"] % 7 + 2 * hours(["B_s", "B_n", "A_t"])["SepsisLabel"]).astype(
        float
    )
    pred["alarm"] = (pred["score"] > threshold).astype(int)
    return pred, [{"outer_fold": None, "threshold": threshold}]


def test_the_news_trigger_at_least_5_equals_score_above_4_on_integer_scores() -> None:
    pred, entries = _integer_scores(threshold=6.0)
    out = _final_analyse(pred, entries, fixed_trigger=5)
    trigger = out["measures"]["B_to_A"]["secondary"]["fixed_trigger"]
    as_threshold = _final_analyse(*_integer_scores(threshold=4.0))["measures"]["B_to_A"]
    for name in ALARM_ONLY:
        assert trigger["ci"][name] == as_threshold["ci"][name]
    assert set(out["burden"]["B_to_A"]) == {
        "alarm", "persistence", "fixed_trigger", "labs_per_patient_day_as_recorded"
    }  # fmt: skip
    assert out["burden"]["B_to_A"]["fixed_trigger"] == {
        **_final_analyse(*_integer_scores(threshold=4.0))["burden"]["B_to_A"]["alarm"]
    }


def test_without_a_fixed_trigger_there_is_no_trigger_point() -> None:
    out = _final_analyse(*_toy_b_to_a())
    assert set(out["measures"]["B_to_A"]["secondary"]) == {"persistence"}
    assert "fixed_trigger" not in out["burden"]["B_to_A"]


def test_an_out_of_fold_test_patient_is_refused() -> None:
    pred, entries = _toy_b_to_a()
    pred.loc[pred["patient_id"] == "A_t", "kind"] = "oof"
    with pytest.raises(ValueError, match="out-of-fold"):
        _final_analyse(pred, entries)


# --- The stored Platt map must equal its refit from the run's out-of-fold rows --------------------


CALIBRATION_MEASURES = [m for m in FINAL["bootstrap"]["measures"] if m not in ("auroc", "auprc")]


def _stored(pred: pd.DataFrame, labels: pd.DataFrame | None = None, **change) -> dict:
    """`calibration.json` as `final_eval.calibration_record` writes it for B_to_A."""
    labels = hours(ALL) if labels is None else labels
    a, b = platt_from_oof(labels, pred, split_table(), "B_to_A", C)
    return {"setup": "B_to_A", "threshold": 0.5, "platt": {"a": a, "b": b}, **change}


def test_the_stored_platt_map_is_used_when_it_equals_its_refit() -> None:
    pred, entries = _toy_b_to_a()
    stored = _stored(pred)
    maps = stored_platt_maps(stored)(hours(ALL), pred, split_table(), "B_to_A", C)
    assert maps == {None: (stored["platt"]["a"], stored["platt"]["b"])}
    out = _final_analyse(
        pred, entries, calibrate=True, measures=CALIBRATION_MEASURES,
        platt_maps=stored_platt_maps(stored), training_side="B-dev",
    )  # fmt: skip
    (fit,) = out["calibration"]["fits"]
    assert fit["platt"] == stored["platt"] and out["calibration"]["training_side"] == "B-dev"
    assert {"calibration_slope", "brier"} <= set(out["measures"]["B_to_A"]["ci"])


@pytest.mark.parametrize("field", ["a", "b"])
def test_a_stored_platt_map_that_differs_from_its_refit_stops_the_report(field: str) -> None:
    pred, _ = _toy_b_to_a()
    stored = _stored(pred)
    stored["platt"][field] += 1e-6
    with pytest.raises(ValueError, match="Platt"):
        stored_platt_maps(stored)(hours(ALL), pred, split_table(), "B_to_A", C)


def test_a_stored_null_map_must_be_a_failed_refit_too() -> None:
    pred, entries = _toy_b_to_a()
    with pytest.raises(ValueError, match="null"):
        stored_platt_maps({"setup": "B_to_A", "platt": None, "platt_error": "x"})(
            hours(ALL), pred, split_table(), "B_to_A", C
        )
    # Out-of-fold labels all 0: no finite refit, as stored: no calibration measures.
    labels = hours(ALL)
    labels.loc[labels["patient_id"].str.startswith("B"), "SepsisLabel"] = 0
    null = {"setup": "B_to_A", "platt": None, "platt_error": "no finite fit"}
    with pytest.raises(PlattFitError):
        stored_platt_maps(null)(labels, pred, split_table(), "B_to_A", C)
    out = analyse_setup(
        pred, entries, labels, split_table(), "B_to_A", C,
        targets=utility_targets(labels[["patient_id", "hour", "SepsisLabel"]], C),
        cleaned=hours(["A_t"]).assign(Lactate=np.nan), panels_config=load_yaml(PANELS_CONFIG),
        settings=SETTINGS, measures=CALIBRATION_MEASURES, rank_measures=["auroc"],
        persistence={"alarms": 3, "window_rows": 5}, utility_bins=4, calibrate=True,
        scored_part="test", platt_maps=stored_platt_maps(null),
    )  # fmt: skip
    assert out["calibration"]["platt"] is None
    assert "calibration_slope" not in out["measures"]["B_to_A"]["ci"]


def test_a_stored_map_with_no_refit_or_of_another_setup_stops_the_report() -> None:
    pred, _ = _toy_b_to_a()
    labels = hours(ALL)
    labels.loc[labels["patient_id"].str.startswith("B"), "SepsisLabel"] = 0
    stored = {"setup": "B_to_A", "platt": {"a": -3.0, "b": 1.0}}
    with pytest.raises(ValueError, match="no finite refit"):
        stored_platt_maps(stored)(labels, pred, split_table(), "B_to_A", C)
    with pytest.raises(ValueError, match="setup"):
        stored_platt_maps(_stored(pred, setup="A_to_B"))(
            hours(ALL), pred, split_table(), "B_to_A", C
        )


# --- Paired B2 - B0 on the same draws; seed spread --------------------------------------------


def _six_test_patients() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labels and split of six A-test patients, three septic (two per stratum at least)."""
    frames, rows = [], []
    for k in range(6):
        septic = k < 3
        label = np.zeros(20, dtype=int)
        if septic:
            label[8 + k :] = 1
        pid = f"A_t{k}"
        frames.append(pd.DataFrame({"patient_id": pid, "hospital": "A", "hour": range(20),
                                    "SepsisLabel": label}))  # fmt: skip
        rows.append((pid, "A", int(septic), "test", None))
    split = pd.DataFrame(rows, columns=["patient_id", "hospital", "septic", "split", "fold"])
    split["fold"] = split["fold"].astype("Int64")
    return pd.concat(frames, ignore_index=True), split


def _scored(labels: pd.DataFrame, seed: int, threshold: float) -> pd.DataFrame:
    score = np.random.default_rng(seed).normal(size=len(labels)) + labels["SepsisLabel"]
    return labels[["patient_id", "hour"]].assign(
        score=score.to_numpy(), alarm=(score > threshold).astype(int).to_numpy(), kind="scored",
        outer_fold=None,
    )  # fmt: skip


def test_a_run_paired_with_itself_differs_by_exactly_zero_on_every_draw() -> None:
    labels, split = _six_test_patients()
    run = _scored(labels, seed=0, threshold=0.5)
    paired = paired_differences(run, run, labels, split, "B_to_A", C, SETTINGS)
    assert set(paired) == {"B_to_A"}
    assert set(paired["B_to_A"]) == set(FINAL["bootstrap"]["paired"])
    for entry in paired["B_to_A"].values():
        assert entry["estimate"] == 0 and entry["ci"] == [0, 0]


def test_the_paired_estimate_is_the_difference_of_the_two_runs_estimates() -> None:
    labels, split = _six_test_patients()
    b2, b0 = _scored(labels, seed=0, threshold=0.5), _scored(labels, seed=1, threshold=1.5)
    paired = paired_differences(b2, b0, labels, split, "B_to_A", C, SETTINGS)["B_to_A"]
    from sepsis.eval.scorer import score

    keys = ["patient_id", "hour", "score", "alarm"]
    official = {name: score(labels, run[keys]) for name, run in (("b2", b2), ("b0", b0))}
    assert paired["utility"]["estimate"] == pytest.approx(
        official["b2"].utility - official["b0"].utility
    )
    assert paired["auroc"]["estimate"] == pytest.approx(official["b2"].auroc - official["b0"].auroc)


def test_paired_differences_need_the_same_patients() -> None:
    labels, split = _six_test_patients()
    run = _scored(labels, seed=0, threshold=0.5)
    fewer = run[run["patient_id"] != "A_t5"]
    with pytest.raises(ValueError, match="same"):
        paired_differences(run, fewer, labels, split, "B_to_A", C, SETTINGS)


def test_seed_spread_is_max_minus_min_over_the_seed_repeats() -> None:
    scores = {
        "s0": {"A_to_B": {"utility": 0.30, "auroc": 0.80}},
        "s1": {"A_to_B": {"utility": 0.25, "auroc": 0.82}},
        "s2": {"A_to_B": {"utility": 0.32, "auroc": 0.79}},
    }
    spread = seed_spread(scores, ["utility", "auroc"])
    assert spread["A_to_B"]["utility"]["spread"] == pytest.approx(0.07)
    assert spread["A_to_B"]["auroc"]["spread"] == pytest.approx(0.03)
    assert spread["A_to_B"]["utility"]["runs"] == {"s0": 0.30, "s1": 0.25, "s2": 0.32}


def test_seed_spread_needs_every_log_key_in_every_repeat() -> None:
    scores = {"s0": {"A_to_B": {"utility": 0.3}}, "s1": {"B_to_A": {"utility": 0.2}}}
    with pytest.raises(ValueError, match="LOG keys"):
        seed_spread(scores, ["utility"])


# --- The report section of configs/final_eval.yaml ----------------------------------------------


def test_the_project_report_settings_follow_the_plan() -> None:
    report = fe.validate_final_config(FINAL)["report"]
    assert report == {
        "id": "final-report",
        "primary": "final-b2-s0",
        "seed_repeats": ["final-b2-s0", "final-b2-s1", "final-b2-s2"],
        "paired_reference": "final-b0",
        "references": ["final-b0", "final-news"],
        "replay_none": "final-r-none",
        "rank_measures": ["auroc", "auprc"],
        "utility_bins": 20,
        "dev_measures": "m82-dev",
    }
    # The dev number beside each test number: the run's reference run.
    assert {r["id"]: r["reference"] for r in FINAL["runs"]}["final-news"] == "news-001"


def test_a_final_config_without_a_report_section_stays_valid() -> None:
    fe.validate_final_config({k: v for k, v in FINAL.items() if k != "report"})


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 1},
        {"primary": "final-b0"},  # the primary run is a reference too
        {"primary": "final-x"},
        {"seed_repeats": ["final-b2-s1", "final-b2-s2"]},  # without the primary run
        {"paired_reference": "final-b2-s1"},  # not a reference
        {"references": ["final-b0"]},  # the fixed trigger's run is not analysed
        {"replay_none": "r-none"},
        {"rank_measures": ["brier"]},
        {"utility_bins": 0},
        {"id": "Final Report"},
        {"id": "final-b0"},  # an input run's id
        {"dev_measures": "final-m82"},  # dev numbers come from dev runs only
    ],
)
def test_a_bad_report_section_is_refused(change: dict) -> None:
    with pytest.raises(ValueError):
        fe.validate_final_config({**FINAL, "report": {**FINAL["report"], **change}})


# --- Guards: nothing is loaded when the report must not start -------------------------------------


RUNS = Path("experiments") / "runs"


class Loaded(Exception):
    """Raised by the guard tests' loader: every guard passed."""


def _loader():
    raise Loaded


def _folders(root: Path, **meta_changes: dict) -> Path:
    """Finished final and dev run folders (meta.json only) for the project's final config, and
    the config itself, under `root`. `meta_changes`: {run id with _ for -: changed meta keys}."""
    final = {run["id"]: run["reference"] for run in FINAL["runs"]}
    metas = {run: {"id": run, "eval": "test", "tag": FINAL["tag"]} for run in final}
    metas["final-r-none"] = {
        "id": "final-r-none", "eval": "test", "tag": FINAL["tag"], "policy": "NONE",
        "source_run": "final-b2-s0",
    }  # fmt: skip
    metas.update({dev: {"id": dev, "eval": "dev"} for dev in final.values()})
    for run, change in meta_changes.items():
        metas[run.replace("_", "-")].update(change)
    for run, meta in metas.items():
        (root / RUNS / run).mkdir(parents=True)
        (root / RUNS / run / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    config = root / "final_eval.yaml"
    config.write_text(Path("configs/final_eval.yaml").read_text(encoding="utf-8"), "utf-8")
    return config


def _report(root: Path, config: Path, *, git=lambda: ("abc1234", False), tags=None, untracked=None):
    return fr.main(
        [str(config)],
        root=root,
        load=_loader,
        git_check=git,
        tag_check=tags or (lambda: {"final-eval-v1"}),
        untracked_check=untracked or (lambda paths: []),
    )


def test_every_guard_passes_on_finished_final_runs(tmp_path: Path) -> None:
    with pytest.raises(Loaded):
        _report(tmp_path, _folders(tmp_path))


def test_an_untagged_head_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RunRefusedError, match="final-eval-v1"):
        _report(tmp_path, _folders(tmp_path), tags=lambda: {"v0"})


def test_a_dirty_tree_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RunRefusedError, match="dirty"):
        _report(tmp_path, _folders(tmp_path), git=lambda: ("abc1234", True))


def test_an_untracked_source_file_is_refused(tmp_path: Path) -> None:
    seen = []

    def untracked(paths):
        seen.extend(paths)
        return ["src/sepsis/eval/new.py"]

    config = _folders(tmp_path)
    with pytest.raises(RunRefusedError, match="untracked"):
        _report(tmp_path, config, untracked=untracked)
    assert seen == [config]


def test_an_existing_output_or_partial_folder_is_refused(tmp_path: Path) -> None:
    config = _folders(tmp_path)
    (tmp_path / RUNS / "final-report.partial").mkdir()
    with pytest.raises(RunRefusedError, match="partial"):
        _report(tmp_path, config)
    (tmp_path / RUNS / "final-report").mkdir()
    with pytest.raises(RunRefusedError, match="exists"):
        _report(tmp_path, config)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"final_b0": {"eval": "dev"}}, "not a final run"),  # a dev run as input
        ({"final_b2_s1": {"tag": "final-eval-v0"}}, "tag"),
        ({"final_r_none": {"source_run": "final-b2-s1"}}, "NONE replay"),
        ({"final_r_none": {"policy": "ALL"}}, "NONE replay"),
        ({"b0_001": {"eval": "test"}}, "final run, not a dev"),
    ],
)
def test_a_wrong_input_run_is_refused(tmp_path: Path, change: dict, match: str) -> None:
    with pytest.raises(RunRefusedError, match=match):
        _report(tmp_path, _folders(tmp_path, **change))


def test_a_missing_input_run_is_refused(tmp_path: Path) -> None:
    config = _folders(tmp_path)
    (tmp_path / RUNS / "final-news" / "meta.json").unlink()
    with pytest.raises(RunRefusedError, match="final-news"):
        _report(tmp_path, config)


def test_a_final_m82_analysis_is_refused_as_dev_numbers(tmp_path: Path) -> None:
    config = _folders(tmp_path)
    (tmp_path / RUNS / "m82-dev").mkdir()
    (tmp_path / RUNS / "m82-dev" / "measures.json").write_text("{}", encoding="utf-8")
    (tmp_path / RUNS / "m82-dev" / "meta.json").write_text('{"eval": "test"}', encoding="utf-8")
    with pytest.raises(RunRefusedError, match="m82-dev"):
        _report(tmp_path, config)


def test_a_final_config_without_a_report_section_is_refused(tmp_path: Path) -> None:
    config = _folders(tmp_path)
    cfg = {k: v for k, v in FINAL.items() if k != "report"}
    config.write_text(json.dumps(cfg), encoding="utf-8")  # JSON is YAML
    with pytest.raises(ValueError, match="report"):
        _report(tmp_path, config)


# --- End to end on the toy project: real final run folders, then the report ---------------------


TOY_IDS = {
    "final-b2-s0": "toy-ref",
    "final-b2-s1": "toy-ref",
    "final-b2-s2": "toy-ref",
    "final-b0": "toy-ref",
    "final-news": "toy-news",
}


def _toy_final(toy: dict) -> Path:  # noqa: F811
    """Every final run of the project's config on the toy project (dummy models for B2 and B0,
    NEWS on its own toy dev run), the NONE replay of the primary run, and the report config."""
    root = toy["root"]
    news = experiment(
        root, id="toy-news", model=NEWS_MODEL,
        features={"hand_crafted": ["component_scores"], "signatures": None, "lab_masking_p": 0.3},
    )  # fmt: skip
    assert cli.main([str(news), "--jobs", "1"], root=root, git_check=CLEAN, grid=GRID) == 0
    news_src = experiment(
        root, id="toy-news-src", model=NEWS_MODEL, note="frozen",
        features={"hand_crafted": ["component_scores"], "signatures": None, "lab_masking_p": 0.3},
    )  # fmt: skip
    cfg = {
        **{k: v for k, v in FINAL.items() if k not in ("runs", "bootstrap")},
        "reference_run": "toy-ref",
        "runs": [
            {
                "id": run,
                "config": str(news_src if run == "final-news" else toy["source"]),
                "note": f"toy {run}",
                "reference": reference,
            }
            for run, reference in TOY_IDS.items()
        ],
        "bootstrap": {**FINAL["bootstrap"], "resamples": 30},
    }
    config = root / "final_eval.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    assert fe.main([str(config)], root=root, git_check=CLEAN, tag_check=TAGGED,
                   untracked_check=lambda paths: [], grid=GRID) == 0  # fmt: skip
    replay = _replay_config(toy, "final-b2-s0", policies={"NONE": "final-r-none"})
    assert _replay(toy, replay) == 0
    toy["calls"].clear()
    return config


def _toy_report(toy: dict, config: Path, monkeypatch) -> int:  # noqa: F811
    configs = {"_data_config": toy["data_config"], "_protocol_config": toy["protocol_config"]}
    for name in ("load_project_split", "load_patient_hours"):
        monkeypatch.setattr(fr, name, partial(getattr(splits_module, name), **configs))
    return fr.main(
        [str(config)], root=toy["root"], git_check=CLEAN, tag_check=TAGGED,
        untracked_check=lambda paths: [],
    )  # fmt: skip


def test_end_to_end_the_report_writes_every_output(toy: dict, monkeypatch) -> None:  # noqa: F811
    config = _toy_final(toy)
    assert _toy_report(toy, config, monkeypatch) == 0
    out = toy["root"] / RUNS / "final-report"
    assert not out.with_name("final-report.partial").exists()
    for name in (
        "final_eval.yaml", "measures.json", "burden.json", "summary.csv", "meta.json",
        "figures/forest.png", "figures/reliability.png", "figures/utility_calibration.png",
        *(f"calibration/{s}/{f}" for s in ("A_to_B", "B_to_A", "mix")
          for f in ("calibration.json", "reliability.csv", "utility_calibration.csv")),
    ):  # fmt: skip
        assert (out / name).exists(), name
    measures = json.loads((out / "measures.json").read_text(encoding="utf-8"))
    assert set(measures["runs"]) == {"final-b2-s0", "final-b0", "final-news"}
    keys = {"A_to_B", "B_to_A", "mix_A", "mix_B"}
    primary = measures["runs"]["final-b2-s0"]
    assert {k for by_setup in primary.values() for k in by_setup} == keys
    b2 = primary["B_to_A"]["B_to_A"]
    assert set(FINAL["bootstrap"]["measures"]) <= set(b2["ci"])  # the stored map was used
    assert "persistence" in b2["secondary"] and "reliability_curve" in b2["point"]
    # The toy's A_to_B map falls (b < 0, as stored by the final run): no calibration measures.
    calibration = json.loads((out / "calibration/A_to_B/calibration.json").read_text("utf-8"))
    assert calibration["platt"] is None and "not increasing" in calibration["platt_error"]
    assert "calibration_slope" not in primary["A_to_B"]["A_to_B"]["ci"]
    assert "auroc" in primary["A_to_B"]["A_to_B"]["ci"]
    news = measures["runs"]["final-news"]["mix"]["mix_B"]
    assert set(news["secondary"]) == {"persistence", "fixed_trigger"}
    assert "calibration_slope" not in news["ci"] and "auroc" in news["ci"]
    (pair,) = measures["paired"].values()
    assert set(pair) == keys
    # B0 is the toy's B2 (same dummy model), so every paired difference is exactly 0.
    assert all(e["ci"] == [0, 0] for by_m in pair.values() for e in by_m.values())
    assert set(measures["seed_spread"]) == keys
    assert measures["seed_spread"]["mix_A"]["utility"]["spread"] == 0  # same toy model
    none = measures["replay_none"]["A_to_B"]
    assert none["none_labs_per_patient_day"] == 0 and none["as_recorded_labs_per_patient_day"] > 0
    assert measures["dev"]["final-news"]["B_to_A"]["run"] == "toy-news"
    summary = pd.read_csv(out / "summary.csv")
    assert len(summary) == 6 * 4  # five final runs and the replay, four LOG keys each
    primary_rows = summary[summary["run"] == "final-b2-s0"]
    assert set(primary_rows["septic_patients"]) == {1}  # one septic test patient per hospital
    assert (summary["septic_patients"] == 1).all()  # beside every number, the replay's included
    assert primary_rows["utility_official"].notna().all()
    assert primary_rows["seed_spread_utility"].notna().all()
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["eval"] == "test" and meta["tag"] == "final-eval-v1"
    assert set(meta["inputs"]) == {*TOY_IDS, "final-r-none"}
    assert meta["dev_measures"] is None  # no M8-2 dev analysis in the toy
    assert TEST_IDS <= _requested(toy)  # test labels and records, through the unlock


@pytest.mark.parametrize(("field", "match"), [("platt", "Platt"), ("threshold", "threshold")])
def test_a_tampered_calibration_record_stops_the_report(
    toy: dict,  # noqa: F811
    monkeypatch,
    field: str,
    match: str,
) -> None:
    config = _toy_final(toy)
    path = toy["root"] / RUNS / "final-b2-s0" / "mix" / "calibration.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if field == "platt":
        record["platt"]["b"] *= 1.01
    else:
        record["threshold"] += 1e-12
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        _toy_report(toy, config, monkeypatch)
    assert not (toy["root"] / RUNS / "final-report").exists()
    assert not (toy["root"] / RUNS / "final-report.partial").exists()


def test_the_stored_threshold_must_equal_the_setups_one_threshold() -> None:
    entries = [{"outer_fold": None, "threshold": 0.5, "tuning_utility": 0.2}]
    fr.check_stored_threshold({"setup": "mix", "threshold": 0.5}, entries, "mix")
    with pytest.raises(ValueError, match="threshold"):
        fr.check_stored_threshold({"setup": "mix", "threshold": 0.5000001}, entries, "mix")
    with pytest.raises(ValueError, match="one threshold"):
        fr.check_stored_threshold({"setup": "mix", "threshold": 0.5}, entries * 2, "mix")


def test_dev_numbers_come_from_each_runs_reference_and_the_m82_analysis(tmp_path: Path) -> None:
    (tmp_path / "b2-001").mkdir()
    scores = {"A_to_B": {"utility": 0.31, "auroc": 0.71, "auprc": 0.1, "accuracy": 0.9}}
    (tmp_path / "b2-001" / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
    m82 = {"b2-001": {"A_to_B": {"A_to_B": {"ci": {"brier": {"estimate": 0.05, "ci": [0, 1]}}}}}}
    runs = [{"id": "final-b2-s0", "reference": "b2-001"}]
    dev = fr.dev_numbers(runs, tmp_path, m82)["final-b2-s0"]
    assert dev["A_to_B"] == {
        "run": "b2-001", "utility": 0.31, "auroc": 0.71, "auprc": 0.1, "m82": {"brier": 0.05}
    }  # fmt: skip
    assert dev["mix_A"] == {"run": "b2-001", "utility": None, "auroc": None, "auprc": None}
    assert "m82" not in fr.dev_numbers(runs, tmp_path, None)["final-b2-s0"]["A_to_B"]


# --- Patient counts: each run's own, or a checked equal scored set --------------------------------

REPORT = FINAL["report"]


def _result(patients: int, septic: int) -> dict:
    """An `analyse_setup` result for one LOG key (A_to_B) with only what the summary reads."""
    burden = {"patients": patients, "septic_patients": septic}
    ci = {"utility": {"estimate": 0.1, "ci": [0.0, 0.2]}}
    return {
        "A_to_B": {
            "measures": {"A_to_B": {"ci": ci}},
            "burden": {"A_to_B": {"alarm": burden, "labs_per_patient_day_as_recorded": 30.0}},
        }
    }


def test_each_analysed_run_shows_its_own_patient_counts() -> None:
    results = {"final-b2-s0": _result(10, 3), "final-b0": _result(9, 2), "final-news": {}}
    table = fr.summary_table(REPORT, results, {}, {}, {}, {})
    rows = table[table["log_key"] == "A_to_B"].set_index("run")
    assert rows.loc["final-b0", ["patients", "septic_patients"]].tolist() == [9, 2]
    assert rows.loc["final-b2-s0", ["patients", "septic_patients"]].tolist() == [10, 3]
    # Runs without an analysis (seed repeats, the replay) take the primary run's counts, which
    # `check_same_scored_patients` has checked are of the same patients.
    assert rows.loc["final-b2-s1", ["patients", "septic_patients"]].tolist() == [10, 3]


def _scored_folder(root: Path, run: str, setup: str, ids: list[str], kind: bool = True) -> None:
    table = pd.DataFrame({"patient_id": ids, "hour": 0})
    if kind:
        table = pd.concat([table.assign(kind="scored"), table.assign(patient_id="dev", kind="oof")])
    (root / run / setup).mkdir(parents=True, exist_ok=True)
    table.to_parquet(root / run / setup / "predictions.parquet", index=False)


def test_runs_without_an_analysis_must_score_the_primary_runs_patients(tmp_path: Path) -> None:
    for setup in ("A_to_B", "B_to_A", "mix"):
        _scored_folder(tmp_path, "final-b2-s0", setup, ["t1", "t2"])
        _scored_folder(tmp_path, "final-b2-s1", setup, ["t2", "t1"])
        _scored_folder(tmp_path, "final-r-none", setup, ["t1", "t2"], kind=False)  # replay
    fr.check_same_scored_patients(tmp_path, ["final-b2-s1", "final-r-none"], "final-b2-s0")
    _scored_folder(tmp_path, "final-b2-s2", "A_to_B", ["t1"])
    with pytest.raises(ValueError, match="final-b2-s2"):
        fr.check_same_scored_patients(tmp_path, ["final-b2-s2"], "final-b2-s0")
