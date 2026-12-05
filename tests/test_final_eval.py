"""The final evaluation (M8-1) on the toy project: plans, guards and a toy end-to-end run.

Every table is hand-built (`runner_toy`); the real split, cache and LOG are never touched. The
all-patient readers are patched to fail, as in the runner tests.
"""

import ast
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from runner_toy import GRID, experiment, patients, project, records
from test_tables import settings

import sepsis.data.load as load_module
import sepsis.data.splits as splits_module
import sepsis.eval.final_eval as fe
import sepsis.eval.run_experiment as cli
import sepsis.replay.run_policies as rp
from sepsis.eval.final_eval import final_plans, run_final_setup
from sepsis.eval.run_experiment import RunRefusedError, append_log_row, logged_ids
from sepsis.eval.runner import log_row
from sepsis.eval.scorer import Scores
from sepsis.eval.tables import KEYS, Tables, build_tables
from sepsis.eval.threshold import SETUPS
from sepsis.risk.base import DummyModel

SPLIT = patients()
DEV = SPLIT[SPLIT["split"] == "dev"]
TEST = SPLIT[SPLIT["split"] == "test"]
DEV_IDS, TEST_IDS = set(DEV["patient_id"]), set(TEST["patient_id"])
SCORED = {
    "A_to_B": set(TEST.loc[TEST["hospital"] == "B", "patient_id"]),
    "B_to_A": set(TEST.loc[TEST["hospital"] == "A", "patient_id"]),
    "mix": TEST_IDS,
}
TRAIN = {
    "A_to_B": set(DEV.loc[DEV["hospital"] == "A", "patient_id"]),
    "B_to_A": set(DEV.loc[DEV["hospital"] == "B", "patient_id"]),
    "mix": DEV_IDS,
}
CLEAN = lambda: ("abc1234", False)  # noqa: E731
BOOTSTRAP = {
    "resamples": 2000,
    "level": 0.95,
    "seed": 0,
    "measures": ["utility", "auroc"],
    "paired": ["utility"],
    "reliability_bins": 10,
}
TAGGED = lambda: {"final-eval-v1"}  # noqa: E731


# --- Plans: train on dev, score test --------------------------------------------------------------


@pytest.mark.parametrize("setup", SETUPS)
def test_final_plans_train_on_the_dev_side_and_score_the_test_side(setup) -> None:
    (plan,) = final_plans(SPLIT, setup)
    assert plan.setup == setup and plan.outer_fold is None
    assert set(plan.refit) == TRAIN[setup]
    assert set(plan.scored) == SCORED[setup]
    side = DEV[DEV["patient_id"].isin(TRAIN[setup])]
    assert [fold for fold, _, _ in plan.inner] == [0, 1, 2, 3, 4]
    for fold, fit, oof in plan.inner:
        assert set(oof) == set(side.loc[side["fold"] == fold, "patient_id"])
        assert set(fit) == TRAIN[setup] - set(oof)


def test_the_pooled_mix_plan_folds_hold_both_hospitals() -> None:
    (plan,) = final_plans(SPLIT, "mix")
    for _, _, oof in plan.inner:
        assert {pid[0] for pid in oof} == {"A", "B"}


def test_final_plans_need_test_patients_on_the_scored_side() -> None:
    with pytest.raises(ValueError, match="test"):
        final_plans(DEV, "A_to_B")


# --- One setup on a toy table holding dev and test patients ---------------------------------------


@pytest.fixture(scope="module")
def tables() -> Tables:
    return build_tables(records(), settings())


@pytest.fixture(scope="module")
def labels(tables: Tables) -> pd.DataFrame:
    hospital = tables.targets["patient_id"].str[0]
    return tables.targets[[*KEYS, "SepsisLabel"]].assign(hospital=hospital)


class Spy(DummyModel):
    log: list = []

    def fit(self, X, y, sample_weight):
        self.fit_index = X.index
        Spy.log.append(self)
        return super().fit(X, y, sample_weight)

    def predict(self, X):
        self.predict_index = X.index
        return super().predict(X)


def _final_setup(tables, labels, setup, new_model=lambda: DummyModel("partial_sofa")):
    return run_final_setup(
        tables, labels, SPLIT, setup, new_model=new_model, target="utility_diff", grid=GRID
    )


@pytest.mark.parametrize("setup", SETUPS)
def test_final_models_fit_on_dev_only_and_score_test_only(tables, labels, setup) -> None:
    Spy.log = []
    result = _final_setup(tables, labels, setup, lambda: Spy("partial_sofa"))
    pid = tables.targets["patient_id"]
    assert len(Spy.log) == 6  # 5 inner models, then the one refit
    for model in Spy.log[:-1]:
        assert set(pid[model.fit_index]) < TRAIN[setup]
        assert set(pid[model.predict_index]) < TRAIN[setup]
    refit = Spy.log[-1]
    assert set(pid[refit.fit_index]) == TRAIN[setup]
    assert set(pid[refit.predict_index]) == SCORED[setup]
    p = result.predictions
    assert set(p.loc[p["kind"] == "scored", "patient_id"]) == SCORED[setup]
    assert set(p.loc[p["kind"] == "oof", "patient_id"]) == TRAIN[setup]
    assert len(result.thresholds) == 1  # one threshold; for mix, both hospitals share it
    assert set(result.scores) == ({"A", "B"} if setup == "mix" else {"all"})


def test_a_final_model_fitted_on_a_test_patient_is_refused(tables, labels, monkeypatch) -> None:
    (honest,) = final_plans(SPLIT, "A_to_B")
    forged = fe.FoldPlan(honest.setup, None, honest.inner, honest.refit + ("A_t0",), honest.scored)
    monkeypatch.setattr(fe, "final_plans", lambda split, setup: [forged])
    with pytest.raises(ValueError, match="dev"):
        _final_setup(tables, labels, "A_to_B")


def test_the_pooled_mix_alarms_both_hospitals_with_one_threshold(tables, labels) -> None:
    result = _final_setup(tables, labels, "mix")
    (threshold,) = [t["threshold"] for t in result.thresholds]
    scored = result.predictions[result.predictions["kind"] == "scored"]
    np.testing.assert_array_equal(scored["alarm"], (scored["score"] > threshold).astype(int))


# --- LOG row --------------------------------------------------------------------------------------


def test_a_final_log_row_says_test() -> None:
    s = Scores(auroc=0.8, auprc=0.1, accuracy=0.9, f_measure=0.2, utility=0.3)
    empty = [pd.DataFrame()] * 3
    results = {
        "A_to_B": fe.SetupResult("A_to_B", {"all": s}, [], *empty),
        "B_to_A": fe.SetupResult("B_to_A", {"all": s}, [], *empty),
        "mix": fe.SetupResult("mix", {"A": s, "B": s}, [], *empty),
    }
    cfg = {"id": "f-1", "note": ""}
    row = log_row(cfg, "c.yaml", results, sha="s", date="d", flags=[], eval_part="test")
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[4] == "test"


# --- The CLI on the toy project -------------------------------------------------------------------


@pytest.fixture(scope="module")
def shared(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("final_toy_data")


@pytest.fixture
def toy(tmp_path: Path, shared: Path, monkeypatch) -> dict:
    p = project(tmp_path, data_dir=shared)
    calls: list[list[str]] = []

    def forbidden(*args, **kwargs):
        raise AssertionError("an all-patient reader was called")

    real = splits_module.read_cache_patients

    def spy(hospitals, cache_dir, ids):
        ids = list(ids)
        calls.append(ids)
        return real(hospitals, cache_dir, ids)

    for name in ("read_cache", "read_raw_hospital", "read_raw_all"):
        monkeypatch.setattr(load_module, name, forbidden)
    monkeypatch.setattr(splits_module, "read_cache_patients", spy)
    configs = {"_data_config": p["data_config"], "_protocol_config": p["protocol_config"]}
    monkeypatch.setattr(cli, "DATA_CONFIG", p["data_config"])
    for module in (cli, fe):
        monkeypatch.setattr(module, "PROTOCOL_CONFIG", p["protocol_config"])
        monkeypatch.setattr(
            module, "load_project_split", partial(splits_module.load_project_split, **configs)
        )
        monkeypatch.setattr(
            module, "load_patient_hours", partial(splits_module.load_patient_hours, **configs)
        )
    for name in ("load_project_split", "load_patient_hours"):
        monkeypatch.setattr(rp, name, getattr(fe, name))
    p["calls"] = calls
    # The reference run: a dev run of the dummy config, as b2-001 is for the real project. The
    # final run's source config differs from it only in id, hypothesis and note.
    reference = experiment(tmp_path, id="toy-ref")
    assert cli.main([str(reference), "--jobs", "1"], root=tmp_path, git_check=CLEAN, grid=GRID) == 0
    p["source"] = experiment(tmp_path, id="toy-src", hypothesis="the frozen toy", note="frozen")
    calls.clear()
    return p


def _final_config(p: dict, ids=("final-toy-1",), **changes) -> Path:
    cfg = {
        "tag": "final-eval-v1",
        "reference_run": "toy-ref",
        "runs": [
            {"id": i, "config": str(p["source"]), "note": f"toy {i}", "reference": "toy-ref"}
            for i in ids
        ],
        "bootstrap": BOOTSTRAP,
        **changes,
    }
    path = p["root"] / "final_eval.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _run(
    p: dict, config: Path, *extra: str, git=CLEAN, tags=TAGGED, untracked=None, grid=GRID
) -> int:
    return fe.main(
        [str(config), *extra],
        root=p["root"],
        git_check=git,
        tag_check=tags,
        untracked_check=(lambda paths: []) if untracked is None else untracked,
        grid=grid,
    )


def _requested(p: dict) -> set[str]:
    return set().union(*map(set, p["calls"])) if p["calls"] else set()


def test_end_to_end_final_run_writes_test_results_and_one_log_row(toy: dict) -> None:
    assert _run(toy, _final_config(toy)) == 0
    run = toy["root"] / "experiments" / "runs" / "final-toy-1"
    for name in [
        "config.yaml",
        "final_eval.yaml",
        "meta.json",
        "scores.json",
        "measures.json",
        "feature_columns.json",
        "resolved/features.yaml",
        *(
            f"{s}/{f}"
            for s in SETUPS
            for f in ("thresholds.json", "threshold_curve.csv", "folds.csv", "predictions.parquet")
        ),
    ]:
        assert (run / name).exists(), name
    assert not (run.parent / "final-toy-1.partial").exists()
    for setup in SETUPS:
        p = pd.read_parquet(run / setup / "predictions.parquet")
        assert set(p.loc[p["kind"] == "scored", "patient_id"]) == SCORED[setup]
        assert set(p.loc[p["kind"] == "oof", "patient_id"]) == TRAIN[setup]
        assert p["alarm"].isin([0, 1]).all()
        assert len(json.loads((run / setup / "thresholds.json").read_text())) == 1
    scores = json.loads((run / "scores.json").read_text(encoding="utf-8"))
    assert set(scores) == {"A_to_B", "B_to_A", "mix_A", "mix_B"}
    measures = json.loads((run / "measures.json").read_text(encoding="utf-8"))
    assert set(measures) == set(scores)
    for m in measures.values():
        assert {"hour_sensitivity", "patient_specificity", "seconds_per_patient_hour"} <= set(m)
        assert m["septic_patients"] == 1  # one septic test patient per hospital
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["tag"] == "final-eval-v1" and meta["eval"] == "test"
    assert meta["reference_check"]["run"] == "toy-ref"
    assert meta["reference_check"]["threshold_A_to_B"] == pytest.approx(
        json.loads((toy["root"] / "experiments/runs/toy-ref/A_to_B/thresholds.json").read_text())[
            0
        ]["threshold"]
    )
    assert meta["bootstrap"] == BOOTSTRAP
    assert meta["test_patients"] == {"A": 2, "B": 2} and meta["test_septic"] == {"A": 1, "B": 1}
    log = (toy["root"] / "experiments" / "LOG.md").read_text(encoding="utf-8").splitlines()
    rows = [r for r in log if r.startswith("| final-toy-1 |")]
    assert len(rows) == 1
    cells = [c.strip() for c in rows[0].strip("|").split("|")]
    assert cells[4] == "test" and all(c not in ("", "—") for c in cells[5:9])
    assert TEST_IDS <= _requested(toy)


def test_one_run_can_be_selected(toy: dict) -> None:
    config = _final_config(toy, ids=("final-toy-1", "final-toy-2"))
    assert _run(toy, config, "--runs", "final-toy-2") == 0
    ids = logged_ids(toy["root"] / "experiments" / "LOG.md")
    assert "final-toy-2" in ids and "final-toy-1" not in ids
    with pytest.raises(ValueError, match="final-toy-9"):
        _run(toy, config, "--runs", "final-toy-9")


# --- Guards: nothing is loaded when a run must not start ------------------------------------------


def test_an_untagged_head_is_refused(toy: dict) -> None:
    with pytest.raises(RunRefusedError, match="final-eval-v1"):
        _run(toy, _final_config(toy), tags=lambda: {"other-tag"})
    assert toy["calls"] == []


def test_a_dirty_tree_is_refused(toy: dict) -> None:
    with pytest.raises(RunRefusedError, match="dirty"):
        _run(toy, _final_config(toy), git=lambda: ("abc1234", True))
    assert toy["calls"] == []


def test_a_logged_id_is_refused(toy: dict) -> None:
    log = toy["root"] / "experiments" / "LOG.md"
    append_log_row(log, "| final-toy-2 | d | s | c | test | 0 | 0 | 0 | 0 | 0 | — |  |")
    with pytest.raises(RunRefusedError, match="final-toy-2"):
        _run(toy, _final_config(toy, ids=("final-toy-1", "final-toy-2")))
    assert toy["calls"] == []
    assert "final-toy-1" not in logged_ids(log)


def test_a_finished_run_folder_is_refused(toy: dict) -> None:
    (toy["root"] / "experiments" / "runs" / "final-toy-1").mkdir(parents=True)
    with pytest.raises(RunRefusedError, match="exists"):
        _run(toy, _final_config(toy))
    assert toy["calls"] == []


def test_a_bad_final_config_is_refused(toy: dict) -> None:
    with pytest.raises(ValueError, match="unknown"):
        _run(toy, _final_config(toy, extra=1))
    with pytest.raises(ValueError, match="final-"):
        _run(toy, _final_config(toy, ids=("toy-1",)))
    assert toy["calls"] == []


def test_an_untracked_config_or_source_file_is_refused(toy: dict) -> None:
    seen = []

    def untracked(paths):
        seen.extend(Path(x).as_posix() for x in paths)
        return ["src/sepsis/eval/new_module.py"]

    with pytest.raises(RunRefusedError, match="untracked"):
        _run(toy, _final_config(toy), untracked=untracked)
    # The final config and every run's experiment config are asked about.
    assert Path(toy["root"] / "final_eval.yaml").as_posix() in seen
    assert Path(toy["source"]).as_posix() in seen
    assert toy["calls"] == []


def test_untracked_paths_and_files_come_from_git(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "configs" / "final.yaml").write_text("x: 1\n")
    (tmp_path / "src" / "new.py").write_text("")
    (tmp_path / "src" / "ignored.pyc").write_text("")
    (tmp_path / ".gitignore").write_text("*.pyc\n")
    (tmp_path / "notes.md").write_text("")  # outside src/ and configs/: not asked about
    assert fe.untracked_paths([Path("configs/final.yaml")], cwd=tmp_path) == ["configs/final.yaml"]
    assert fe.untracked_under(cwd=tmp_path) == ["configs/final.yaml", "src/new.py"]


def test_a_tracked_project_config_is_not_reported() -> None:
    # A read-only git query on this repository.
    assert fe.untracked_paths([Path("configs/b2_lightgbm.yaml")]) == []


def test_a_config_that_differs_from_its_reference_run_is_refused(toy: dict) -> None:
    changed = experiment(
        toy["root"], id="toy-src", model={"type": "dummy", "params": {"column": "HR"}}
    )
    toy["source"] = changed
    with pytest.raises(RunRefusedError, match="toy-ref"):
        _run(toy, _final_config(toy))
    assert toy["calls"] == []


def test_a_missing_reference_run_is_refused(toy: dict) -> None:
    config = _final_config(toy)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["runs"][0]["reference"] = "toy-missing"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(RunRefusedError, match="toy-missing"):
        _run(toy, config)
    assert toy["calls"] == []


def test_a_threshold_grid_that_differs_from_the_reference_is_refused(toy: dict) -> None:
    with pytest.raises(RunRefusedError, match="grid"):
        _run(toy, _final_config(toy), grid={**GRID, "n_points": 7})
    assert toy["calls"] == []


def test_a_threshold_that_differs_from_the_reference_stops_before_any_test_patient(
    toy: dict,
) -> None:
    path = toy["root"] / "experiments" / "runs" / "toy-ref" / "A_to_B" / "thresholds.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored[0]["threshold"] += 1e-6
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="threshold"):
        _run(toy, _final_config(toy))
    assert toy["calls"] and not _requested(toy) & TEST_IDS


def test_a_refit_that_differs_from_the_reference_stops_before_any_test_patient(
    toy: dict,
) -> None:
    path = toy["root"] / "experiments" / "runs" / "toy-ref" / "B_to_A" / "predictions.parquet"
    stored = pd.read_parquet(path)
    stored.loc[stored["kind"] == "scored", "score"] += 1e-6
    stored.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="does not reproduce"):
        _run(toy, _final_config(toy))
    assert toy["calls"] and not _requested(toy) & TEST_IDS
    assert not (toy["root"] / "experiments" / "runs" / "final-toy-1").exists()
    assert "final-toy-1" not in logged_ids(toy["root"] / "experiments" / "LOG.md")


# --- The replay's final flag (NONE on a final source run) -----------------------------------------


def _replay_config(p: dict, source: str, *, final: bool = True, policies=None) -> Path:
    cfg = {
        "source_run": source,
        "policies": policies or {"NONE": "final-r-toy-none"},
        "note": "toy final replay",
    }
    if final:
        cfg["final_eval"] = True
    path = p["root"] / "replay_final.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _replay(p: dict, config: Path, *extra: str, git=CLEAN, tags=TAGGED, untracked=None) -> int:
    return rp.main(
        [str(config), *extra],
        root=p["root"],
        git_check=git,
        tag_check=tags,
        untracked_check=(lambda paths: []) if untracked is None else untracked,
    )


@pytest.fixture
def final_source(toy: dict) -> dict:
    assert _run(toy, _final_config(toy)) == 0
    toy["calls"].clear()
    return toy


def test_the_final_replay_scores_test_patients_only_and_logs_eval_test(final_source) -> None:
    toy = final_source
    assert _replay(toy, _replay_config(toy, "final-toy-1")) == 0
    run = toy["root"] / "experiments" / "runs" / "final-r-toy-none"
    for setup in SETUPS:
        predictions = pd.read_parquet(run / setup / "predictions.parquet")
        assert set(predictions["patient_id"]) == SCORED[setup]
        assert len(pd.read_parquet(run / setup / "requests.parquet")) == 0
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["eval"] == "test" and meta["tag"] == "final-eval-v1"
    scores = json.loads((run / "scores.json").read_text(encoding="utf-8"))
    assert set(scores) == {"A_to_B", "B_to_A", "mix_A", "mix_B"}
    log = (toy["root"] / "experiments" / "LOG.md").read_text(encoding="utf-8").splitlines()
    (row,) = [r for r in log if r.startswith("| final-r-toy-none |")]
    assert [c.strip() for c in row.strip("|").split("|")][4] == "test"
    assert TEST_IDS <= _requested(toy)


def test_the_final_replay_models_are_the_final_runs_dev_refits(final_source, monkeypatch) -> None:
    import sepsis.replay.models as replay_models_module

    fitted = []
    real = replay_models_module.refit_plan

    def spy(cfg, preprocessing, tables, plan):
        fitted.append(set(plan.refit))
        return real(cfg, preprocessing, tables, plan)

    monkeypatch.setattr(replay_models_module, "refit_plan", spy)
    assert _replay(final_source, _replay_config(final_source, "final-toy-1")) == 0
    assert fitted == [TRAIN[s] for s in SETUPS]  # one dev refit per setup, never a test patient


def test_a_final_replay_needs_a_final_source_run(toy) -> None:
    with pytest.raises(RunRefusedError, match="final"):
        _replay(toy, _replay_config(toy, "toy-ref"))
    assert toy["calls"] == []


def test_a_final_source_run_needs_the_final_flag(final_source) -> None:
    with pytest.raises(RunRefusedError, match="final_eval"):
        _replay(final_source, _replay_config(final_source, "final-toy-1", final=False))
    assert final_source["calls"] == []


def test_a_final_replay_runs_none_only(final_source) -> None:
    config = _replay_config(final_source, "final-toy-1", policies={"ALL": "final-r-toy-all"})
    with pytest.raises(RunRefusedError, match="NONE"):
        _replay(final_source, config)
    assert final_source["calls"] == []


def test_a_final_replay_needs_final_ids(final_source) -> None:
    config = _replay_config(final_source, "final-toy-1", policies={"NONE": "r-none-toy"})
    with pytest.raises(RunRefusedError, match="final-"):
        _replay(final_source, config)


def test_a_final_replay_needs_the_source_runs_tag_on_head(final_source) -> None:
    with pytest.raises(RunRefusedError, match="final-eval-v1"):
        _replay(final_source, _replay_config(final_source, "final-toy-1"), tags=lambda: {"v2"})
    assert final_source["calls"] == []


def test_a_final_replay_refuses_a_dirty_tree_even_when_allowed(final_source) -> None:
    config = _replay_config(final_source, "final-toy-1")
    with pytest.raises(RunRefusedError, match="dirty"):
        _replay(final_source, config, "--allow-dirty", git=lambda: ("abc1234", True))
    assert final_source["calls"] == []


def test_a_final_replay_refuses_untracked_files(final_source) -> None:
    config = _replay_config(final_source, "final-toy-1")
    with pytest.raises(RunRefusedError, match="untracked"):
        _replay(final_source, config, untracked=lambda paths: [Path(paths[0]).as_posix()])
    assert final_source["calls"] == []


def test_a_logged_final_replay_id_is_refused(final_source) -> None:
    config = _replay_config(final_source, "final-toy-1")
    assert _replay(final_source, config) == 0
    with pytest.raises(RunRefusedError, match="already in"):
        _replay(final_source, config)


def test_the_project_final_replay_config() -> None:
    cfg = rp.load_replay_config(Path("configs/replay_final_none.yaml"))
    assert cfg["final_eval"] is True and cfg["source_run"] == "final-b2-s0"
    assert cfg["policies"] == {"NONE": "final-r-none"}


# --- Only the final evaluation unlocks the test part ----------------------------------------------

SRC = Path(__file__).resolve().parents[1] / "src"
UNLOCKERS = {"sepsis/eval/final_eval.py", "sepsis/replay/run_policies.py"}
FORWARDER = "sepsis/data/splits.py"  # its loaders pass their own `final_eval` parameter on


def _unlocking_values(path: Path) -> list[ast.expr]:
    """Every `final_eval=` keyword value in a call, except the constant False."""
    return [
        kw.value
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg == "final_eval"
        and not (isinstance(kw.value, ast.Constant) and kw.value.value is False)
    ]


def test_only_the_final_evaluation_passes_final_eval_true() -> None:
    found = {
        path.relative_to(SRC).as_posix(): _unlocking_values(path) for path in SRC.rglob("*.py")
    }
    found = {name: values for name, values in found.items() if values}
    assert set(found) == UNLOCKERS | {FORWARDER}
    # The split module only forwards its own parameter, never a constant or another name.
    assert all(isinstance(v, ast.Name) and v.id == "final_eval" for v in found[FORWARDER])


def test_a_dev_only_caller_cannot_load_test_patients(toy: dict) -> None:
    with pytest.raises(splits_module.TestSplitLockedError):
        cli.load_patient_hours(["A", "B"], sorted(TEST_IDS))
    with pytest.raises(splits_module.TestSplitLockedError):
        cli.load_project_split(part="test")
    assert not _requested(toy) & TEST_IDS


# --- The project's final config (configs only; no data) -------------------------------------------


def test_the_project_final_config_follows_the_plan() -> None:
    from sepsis.config import FEATURES_CONFIG, load_yaml
    from sepsis.eval.experiment_config import check_model_type, validate_experiment_config

    final = fe.validate_final_config(load_yaml(Path("configs/final_eval.yaml")))
    assert final["tag"] == "final-eval-v1" and final["reference_run"] == "b2-001"
    assert {r["id"]: (r["config"], r["reference"]) for r in final["runs"]} == {
        "final-b2-s0": ("configs/b2_lightgbm.yaml", "b2-001"),
        "final-b2-s1": ("configs/b2_011_seed1.yaml", "b2-011"),
        "final-b2-s2": ("configs/b2_012_seed2.yaml", "b2-012"),
        "final-b0": ("configs/b0_rules.yaml", "b0-001"),
    }
    assert final["bootstrap"]["resamples"] == 2000 and final["bootstrap"]["level"] == 0.95
    assert final["bootstrap"]["measures"] == [
        "utility",
        "auroc",
        "auprc",
        "patient_sensitivity",
        "patient_specificity",
        "patient_ppv",
        "false_alarm_hours_per_patient_day",
        "calibration_intercept",
        "calibration_slope",
        "brier",
        "scaled_brier",
    ]
    assert final["bootstrap"]["paired"] == ["utility", "auroc", "auprc", "patient_sensitivity"]
    for run in final["runs"]:
        cfg = validate_experiment_config(load_yaml(Path(run["config"])), load_yaml(FEATURES_CONFIG))
        check_model_type(cfg)
        assert set(cfg["split"]["setups"]) == set(SETUPS)


def test_a_partial_final_run_folder_is_refused(toy: dict) -> None:
    (toy["root"] / "experiments" / "runs" / "final-toy-1.partial").mkdir(parents=True)
    with pytest.raises(RunRefusedError, match="partial"):
        _run(toy, _final_config(toy))
    assert toy["calls"] == []


def test_a_partial_final_replay_folder_is_refused(final_source) -> None:
    (final_source["root"] / "experiments" / "runs" / "final-r-toy-none.partial").mkdir()
    with pytest.raises(RunRefusedError, match="partial"):
        _replay(final_source, _replay_config(final_source, "final-toy-1"))
    assert final_source["calls"] == []
