"""The replay-baselines CLI (M5-2): refusals, run folders, LOG rows and the hard M5 check.

Runs on the toy project of the runner tests (no real patient data).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from runner_toy import LOG_HEADER, experiment
from test_runner import CLEAN, _main, shared, toy  # noqa: F401  (pytest fixtures)

import sepsis.replay.run_policies as cli
from sepsis.action.policy import Step
from sepsis.eval.run_experiment import RunRefusedError, logged_ids
from sepsis.eval.runner import PARTIAL_NOTE
from sepsis.replay.baselines import AsRecordedPolicy
from sepsis.replay.voi_fit import load_voi_policy_config

IDS = {"NONE": "r-none-t", "ALL": "r-all-t", "AS_RECORDED": "r-asrec-t"}
SETUP_KEYS = {"A_to_B": ["A_to_B"], "B_to_A": ["B_to_A"], "mix": ["mix_A", "mix_B"]}


def _source(toy: dict, setups: list[str]) -> str:  # noqa: F811
    config = experiment(toy["root"], id="toy-src", split={"setups": setups})
    assert _main(toy, config) == 0
    return "toy-src"


def _config(toy: dict, source: str, policies: dict | None = None, note: str = "") -> Path:  # noqa: F811
    path = toy["root"] / "replay.yaml"
    body = {"source_run": source, "policies": IDS if policies is None else policies, "note": note}
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def _run(toy: dict, config: Path, *extra: str, git=CLEAN) -> int:  # noqa: F811
    return cli.main([str(config), *extra], root=toy["root"], git_check=git)


def _runs(toy: dict) -> Path:  # noqa: F811
    return toy["root"] / "experiments" / "runs"


def _log(toy: dict) -> Path:  # noqa: F811
    return toy["root"] / "experiments" / "LOG.md"


# --- Refusals, before any computation ------------------------------------------------------------


@pytest.fixture
def fake_source(toy: dict) -> str:  # noqa: F811
    (_runs(toy) / "toy-src").mkdir(parents=True)
    log = _log(toy)
    log.write_text(log.read_text(encoding="utf-8") + "| toy-src | x |\n", encoding="utf-8")
    return "toy-src"


def _no_compute(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("computed before refusing")

    monkeypatch.setattr(cli, "load_run", forbidden)
    monkeypatch.setattr(cli.run_experiment, "load_dev_tables", forbidden)


def test_refuses_an_id_already_in_the_log(toy, fake_source, monkeypatch) -> None:  # noqa: F811
    _no_compute(monkeypatch)
    log = _log(toy)
    log.write_text(log.read_text(encoding="utf-8") + "| r-all-t | x |\n", encoding="utf-8")
    with pytest.raises(RunRefusedError, match="r-all-t"):
        _run(toy, _config(toy, fake_source))


def test_refuses_an_existing_run_folder(toy, fake_source, monkeypatch) -> None:  # noqa: F811
    _no_compute(monkeypatch)
    (_runs(toy) / "r-none-t").mkdir()
    with pytest.raises(RunRefusedError, match="r-none-t"):
        _run(toy, _config(toy, fake_source))


def test_refuses_a_dirty_tree_unless_allowed(toy, fake_source, monkeypatch) -> None:  # noqa: F811
    _no_compute(monkeypatch)
    with pytest.raises(RunRefusedError, match="dirty"):
        _run(toy, _config(toy, fake_source), git=lambda: ("abc1234", True))
    with pytest.raises(AssertionError, match="computed"):  # allowed: it gets past the refusals
        _run(toy, _config(toy, fake_source), "--allow-dirty", git=lambda: ("abc1234", True))


def test_refuses_a_missing_source_run(toy, monkeypatch) -> None:  # noqa: F811
    _no_compute(monkeypatch)
    with pytest.raises(RunRefusedError, match="no-such-run"):
        _run(toy, _config(toy, "no-such-run"))


def test_refuses_a_source_run_that_is_not_in_the_log(toy, monkeypatch) -> None:  # noqa: F811
    _no_compute(monkeypatch)
    (_runs(toy) / "unlogged").mkdir(parents=True)
    with pytest.raises(RunRefusedError, match="unlogged"):
        _run(toy, _config(toy, "unlogged"))


def test_refuses_an_unknown_policy(toy, fake_source, monkeypatch) -> None:  # noqa: F811
    _no_compute(monkeypatch)
    with pytest.raises(RunRefusedError, match="RANDOM"):
        _run(toy, _config(toy, fake_source, {**IDS, "RANDOM": "r-rand-t"}))


# --- A full run -----------------------------------------------------------------------------------


def test_writes_one_run_folder_and_one_log_row_per_policy(toy) -> None:  # noqa: F811
    source = _source(toy, ["A_to_B", "B_to_A", "mix"])
    assert _run(toy, _config(toy, source, note="toy baselines")) == 0
    source_scores = json.loads((_runs(toy) / source / "scores.json").read_text())
    header = next(
        line
        for line in _log(toy).read_text(encoding="utf-8").splitlines()
        if line.startswith("| id")
    )
    # Only the rows this run appended: the toy LOG starts as a copy of the real one, which holds
    # real replay rows (r-...-001) since M5-2.
    appended = _log(toy).read_text(encoding="utf-8").splitlines()[len(LOG_HEADER.splitlines()) :]
    rows = {line.split("|")[1].strip(): line for line in appended if line.startswith("| r-")}
    assert set(rows) == set(IDS.values()) <= logged_ids(_log(toy))
    for policy, run_id in IDS.items():
        folder = _runs(toy) / run_id
        assert not folder.with_name(run_id + ".partial").exists()
        assert (folder / "config.yaml").exists()
        for setup in SETUP_KEYS:
            predictions = pd.read_parquet(folder / setup / "predictions.parquet")
            assert list(predictions.columns) == ["patient_id", "hour", "score", "alarm"]
            requests = pd.read_parquet(folder / setup / "requests.parquet")
            assert not requests["patient_id"].astype(str).str.startswith("p0").any()  # real ids
        scores = json.loads((folder / "scores.json").read_text())
        assert sorted(scores) == ["A_to_B", "B_to_A", "mix_A", "mix_B"]
        for value in scores.values():
            assert {"utility", "auroc", "labs_per_patient_day", "unavailable_rate"} <= set(value)
            assert "nothing_new_rate" in value
        meta = json.loads((folder / "meta.json").read_text())
        assert meta["id"] == run_id and meta["policy"] == policy and meta["source_run"] == source
        assert {"sha", "dirty", "date", "command", "scorer_sha256", "versions"} <= set(meta)
        row = rows[run_id]
        assert row.count("|") == header.count("|")
        assert "source toy-src" in row and "toy baselines" in row
    alls = json.loads((_runs(toy) / "r-all-t" / "scores.json").read_text())
    nones = json.loads((_runs(toy) / "r-none-t" / "scores.json").read_text())
    asrec = json.loads((_runs(toy) / "r-asrec-t" / "scores.json").read_text())
    for key in alls:
        assert alls[key]["utility"] == source_scores[key]["utility"]
        assert alls[key]["labs_per_patient_day"] == pytest.approx(7 * 24)
        assert nones[key]["labs_per_patient_day"] == 0.0
        assert nones[key]["unavailable_rate"] is None and nones[key]["nothing_new_rate"] is None
        assert asrec[key]["utility"] == alls[key]["utility"]
        assert 0 < asrec[key]["labs_per_patient_day"] < alls[key]["labs_per_patient_day"]
        assert asrec[key]["unavailable_rate"] == 0.0
    assert "| 168.0 |" in rows["r-all-t"] and "| 0.0 |" in rows["r-none-t"]


# --- The hard M5 check ----------------------------------------------------------------------------


def _assert_refused(toy: dict, code: int) -> None:  # noqa: F811
    assert code != 0
    assert not set(IDS.values()) & logged_ids(_log(toy))
    for run_id in IDS.values():
        assert not (_runs(toy) / run_id).exists()
        assert (_runs(toy) / f"{run_id}.partial").exists()


def test_a_none_policy_that_requests_fails_the_m5_check(toy, monkeypatch, capsys) -> None:  # noqa: F811
    source = _source(toy, ["A_to_B"])

    class Leaky:
        name = "NONE"

        def decide(self, step: Step) -> dict[str, frozenset[str]]:
            first = step.scores.index[0]
            return {first: frozenset({"LACTATE"})} if step.t == 0 else {}

    monkeypatch.setitem(cli.POLICIES, "NONE", lambda panels: Leaky())
    _assert_refused(toy, _run(toy, _config(toy, source)))
    assert "NONE" in capsys.readouterr().err


def test_all_differing_from_the_source_run_fails_the_m5_check(toy, capsys) -> None:  # noqa: F811
    source = _source(toy, ["A_to_B"])
    path = _runs(toy) / source / "A_to_B" / "predictions.parquet"
    stored = pd.read_parquet(path)
    first = stored.index[stored["kind"] == "scored"][0]
    stored.loc[first, "alarm"] = 1 - stored.loc[first, "alarm"]
    stored.to_parquet(path, index=False)
    _assert_refused(toy, _run(toy, _config(toy, source)))
    assert "ALL" in capsys.readouterr().err


def test_as_recorded_requests_that_find_nothing_fail_the_m5_check(toy, monkeypatch, capsys) -> None:  # noqa: F811
    source = _source(toy, ["A_to_B"])

    class Greedy(AsRecordedPolicy):
        """Predicts like ALL (CBC reveals only values up to t) but over-requests."""

        def decide(self, step: Step) -> dict[str, frozenset[str]]:
            out = super().decide(step)
            return {pid: out.get(pid, frozenset()) | {"CBC"} for pid in step.scores.index}

    monkeypatch.setitem(cli.POLICIES, "AS_RECORDED", Greedy)
    _assert_refused(toy, _run(toy, _config(toy, source)))
    assert "AS_RECORDED" in capsys.readouterr().err


def test_a_partial_source_run_is_marked_in_the_log_row() -> None:
    value = {"utility": 0.3, "auroc": 0.8, "labs_per_patient_day": 10.0, "unavailable_rate": 0.0}
    row = cli.replay_log_row(
        "r-x",
        date="d",
        sha="s",
        config_path="c.yaml",
        scores={"A_to_B": value},
        note="",
        source_run="src",
    )
    assert PARTIAL_NOTE in row and "0.800 (1 of 4)" in row


# --- The VoI policy (M6-2) ------------------------------------------------------------------------

VOI_TARGETS = yaml.safe_load(Path("configs/voi.yaml").read_text(encoding="utf-8"))
VOI_POLICY = yaml.safe_load(Path("configs/voi_policy.yaml").read_text(encoding="utf-8"))


def _voi_project(toy: dict, *, build_features: bool = True) -> Path:  # noqa: F811
    import sepsis.labels.build_voi as targets_cli
    import sepsis.labels.build_voi_features as features_cli

    source = _source(toy, ["A_to_B", "B_to_A", "mix"])
    targets = toy["root"] / "voi.yaml"
    targets.write_text(
        yaml.safe_dump({**VOI_TARGETS, "source_run": source, "chunk_patients": 7}),
        encoding="utf-8",
    )
    assert targets_cli.main([str(targets)], root=toy["root"], git_check=CLEAN) == 0
    if build_features:
        assert features_cli.main([str(targets)], root=toy["root"], git_check=CLEAN) == 0
    small = {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 2}
    policy = toy["root"] / "voi_policy.yaml"
    policy.write_text(
        yaml.safe_dump({**VOI_POLICY, "classifier": small, "regressor": small}), encoding="utf-8"
    )
    path = toy["root"] / "replay_voi.yaml"
    body = {
        "source_run": source,
        "policies": {"VOI": "r-voi-t"},
        "voi": {"targets_config": str(targets), "policy_config": str(policy), "lambda": 0.0},
        "note": "screening",
    }
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def test_a_voi_config_needs_its_voi_block_and_only_then() -> None:
    with pytest.raises(ValueError, match="voi"):
        cli.check_replay_config(
            {"source_run": "s", "policies": {"VOI": "r-voi"}, "note": ""}, Path("x.yaml")
        )
    with pytest.raises(ValueError, match="voi"):
        cli.check_replay_config(
            {
                "source_run": "s",
                "policies": {"NONE": "r-none"},
                "voi": {"targets_config": "a", "policy_config": "b", "lambda": 0.0},
                "note": "",
            },
            Path("x.yaml"),
        )
    with pytest.raises(ValueError, match="lambda"):
        cli.check_replay_config(
            {
                "source_run": "s",
                "policies": {"VOI": "r-voi"},
                "voi": {"targets_config": "a", "policy_config": "b", "lambda": -1.0},
                "note": "",
            },
            Path("x.yaml"),
        )


@pytest.mark.slow
def test_the_voi_policy_replays_every_setup_and_logs_one_row(toy, capsys) -> None:  # noqa: F811
    config = _voi_project(toy)
    assert _run(toy, config) == 0
    folder = _runs(toy) / "r-voi-t"
    assert (folder / "voi_check.json").exists()
    check = json.loads((folder / "voi_check.json").read_text(encoding="utf-8"))
    assert {row["setup"] for row in check} == {"A_to_B", "B_to_A", "mix"}
    assert {row["outer_fold"] for row in check if row["setup"] == "mix"} == set(range(5))
    for setup in SETUP_KEYS:
        requests = pd.read_parquet(folder / setup / "requests.parquet")
        assert (requests.groupby(["patient_id", "hour"]).size() <= 1).all()
    assert "r-voi-t" in logged_ids(_log(toy))
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["policy"] == "VOI" and meta["voi"]["lambda"] == 0.0


def test_a_voi_run_refuses_missing_feature_rows(toy, monkeypatch) -> None:  # noqa: F811
    import sepsis.labels.build_voi_features as features_cli

    config = _voi_project(toy, build_features=False)
    # The toy cache is shared across tests: point the loader at a key nobody built.
    monkeypatch.setattr(features_cli, "feature_key", lambda key: "feat-never-built")
    with pytest.raises(RunRefusedError, match="build_voi_features"):
        _run(toy, config)
    assert not (_runs(toy) / "r-voi-t.partial").exists()


def test_the_base_state_replay_differs_from_r_voi_002_in_its_targets_only() -> None:
    old = cli.load_replay_config(Path("configs/replay_voi_002.yaml"))
    new = cli.load_replay_config(Path("configs/replay_voi_003.yaml"))
    assert new["policies"] == {"VOI": "r-voi-003"}
    assert new["voi"]["targets_config"] == "configs/voi_masked.yaml"
    assert {k: v for k, v in new["voi"].items() if k != "targets_config"} == {
        k: v for k, v in old["voi"].items() if k != "targets_config"
    }
    assert new["source_run"] == old["source_run"]


# --- Lambda from a training-side quantile (M6-3, ADR-0011 amendment) ------------------------------


def _voi_config(**voi) -> dict:
    return {
        "source_run": "s",
        "policies": {"VOI": "r-voi"},
        "voi": {"targets_config": "a", "policy_config": "b", **voi},
        "note": "",
    }


def test_a_voi_config_takes_exactly_one_of_lambda_and_lambda_quantile() -> None:
    assert cli.check_replay_config(_voi_config(**{"lambda": 0.0}), Path("x.yaml"))
    assert cli.check_replay_config(_voi_config(lambda_quantile=0.9), Path("x.yaml"))
    for both_or_neither in (_voi_config(**{"lambda": 0.0, "lambda_quantile": 0.5}), _voi_config()):
        with pytest.raises(ValueError, match="lambda_quantile"):
            cli.check_replay_config(both_or_neither, Path("x.yaml"))


@pytest.mark.parametrize("q", [0, 1, 0.0, 1.0, -0.5, 1.5, True, "0.5", None])
def test_a_lambda_quantile_outside_the_open_unit_interval_is_refused(q) -> None:
    with pytest.raises(ValueError, match="lambda_quantile"):
        cli.check_replay_config(_voi_config(lambda_quantile=q), Path("x.yaml"))


class _StubVoi:
    def voi(self, X: pd.DataFrame):
        return np.zeros(len(X))


def _stub_inputs(patients: list[str], outer: list[int | None], setup: str):
    from sepsis.data.panels import PANEL_NAMES
    from sepsis.labels.build_voi_features import VoiInputs

    targets = pd.DataFrame(
        [
            {
                "setup": setup,
                "outer_fold": k,
                "inner_fold": 0,
                "patient_id": pid,
                "t": t,
                "panel": panel,
                "available": 1,
                "gain_h12": 0.0,
            }
            for k in outer
            for pid in patients
            for t in (0, 12)
            for panel in PANEL_NAMES
        ]
    )
    targets["outer_fold"] = targets["outer_fold"].astype("Int64")
    features = targets[["patient_id", "t", "panel"]].drop_duplicates().assign(f=1.0)
    return VoiInputs({setup: targets}, features, ["f"], Path("."), Path("."))


def _factory(inputs, checks, *, lam=None, lambda_quantile=None):
    from sepsis.data.panels import PANEL_NAMES

    return cli.voi_policy_factory(
        inputs,
        load_voi_policy_config(VOI_POLICY),
        costs=dict.fromkeys(PANEL_NAMES, 1.0) | {"LACTATE": 2.0},
        lam=lam,
        lambda_quantile=lambda_quantile,
        panels=yaml.safe_load(Path("configs/panels.yaml").read_text(encoding="utf-8")),
        folds=pd.Series(dtype=int),
        checks=checks,
    )


def _stub_fits(monkeypatch, voi_of_row) -> list[pd.DataFrame]:
    """No LightGBM: every fit is a stub, and the out-of-fold VoI of a row is `voi_of_row(row)`.
    Returns the rows each out-of-fold call saw."""
    from sepsis.data.panels import PANEL_NAMES

    seen: list[pd.DataFrame] = []

    def oof(rows, folds, columns, cfg):
        seen.append(rows.copy())
        return rows.apply(voi_of_row, axis=1).to_numpy(dtype=float)

    def learn(rows, folds, columns, cfg, *, voi=None):
        assert voi is not None  # the out-of-fold VoI is computed once and reused
        return pd.DataFrame([{"panel": "LACTATE", "learnable": True}])

    monkeypatch.setattr(cli, "oof_voi", oof)
    monkeypatch.setattr(cli, "learnability", learn)
    monkeypatch.setattr(cli, "fit_voi_models", lambda *a, **k: {p: _StubVoi() for p in PANEL_NAMES})
    return seen


def _item(setup: str, outer_fold: int | None, scored: tuple[str, ...]):
    from sepsis.replay.models import ReplayModel

    return ReplayModel(
        setup, outer_fold, model=None, threshold=0.0, trained_ids=(), scored_ids=scored
    )


def test_the_factory_sets_lambda_to_the_quantile_of_the_training_voi(monkeypatch) -> None:
    # VoI per row: 0.4 for LACTATE (cost 2 -> 0.2 per cost), else 0.1 on A_1 and 0.3 on A_2.
    # Best per decision row: A_1 rows 0.2, A_2 rows 0.3; sorted [0.2, 0.2, 0.3, 0.3].
    _stub_fits(
        monkeypatch,
        lambda r: 0.4 if r["panel"] == "LACTATE" else (0.1 if r["patient_id"] == "A_1" else 0.3),
    )
    checks: list[dict] = []
    inputs = _stub_inputs(["A_1", "A_2"], [None], "A_to_B")
    median = _factory(inputs, checks, lambda_quantile=0.5)(_item("A_to_B", None, ("B_1",)))
    assert median.lam == pytest.approx(0.25)
    high = _factory(inputs, checks, lambda_quantile=0.9)(_item("A_to_B", None, ("B_1",)))
    assert high.lam == pytest.approx(0.3)  # position 2.7 of [0.2, 0.2, 0.3, 0.3]
    assert [c["lambda"] for c in checks] == pytest.approx([0.25, 0.3])
    fixed = _factory(inputs, [], lam=0.07)(_item("A_to_B", None, ("B_1",)))
    assert fixed.lam == 0.07


def test_a_negative_lambda_quantile_is_clipped_to_zero_and_recorded(monkeypatch) -> None:
    # The sign-split VoI can be negative: a price below 0 would pay for orders, so λ is 0 then.
    _stub_fits(monkeypatch, lambda r: -0.1)
    checks: list[dict] = []
    inputs = _stub_inputs(["A_1", "A_2"], [None], "A_to_B")
    policy = _factory(inputs, checks, lambda_quantile=0.5)(_item("A_to_B", None, ("B_1",)))
    assert policy.lam == 0.0
    assert checks[0]["lambda"] == 0.0
    # Best VoI per cost at each row: LACTATE -0.1 / 2 = -0.05 beats the other panels' -0.1.
    assert checks[0]["lambda_raw"] == pytest.approx(-0.05)


def test_lambda_never_uses_the_patients_a_fit_replays(monkeypatch) -> None:
    seen = _stub_fits(monkeypatch, lambda r: 1.0 if r["patient_id"].startswith("B") else 0.0)
    patients = ["A_1", "A_2", "B_1", "B_2"]
    inputs = _stub_inputs(patients, [0, 1], "mix")
    # Fold 0 replays B_1 and B_2: drop their fold-0 target rows, as the stored table has none.
    table = inputs.targets["mix"]
    inputs.targets["mix"] = table[
        ~((table["outer_fold"] == 0) & table["patient_id"].str.startswith("B"))
    ].reset_index(drop=True)
    policy = _factory(inputs, [], lambda_quantile=0.95)(_item("mix", 0, ("B_1", "B_2")))
    assert set(seen[-1]["patient_id"]) == {"A_1", "A_2"}
    assert (seen[-1]["outer_fold"] == 0).all()
    assert policy.lam == 0.0  # the B patients' VoI of 1 never enters


def test_the_lambda_sweep_differs_from_r_voi_002_in_lambda_only() -> None:
    old = cli.load_replay_config(Path("configs/replay_voi_002.yaml"))
    # 004 sets lambda by a training-side quantile; 005-007 by a fixed grid (set after 004).
    sweep = {
        "004": {"lambda_quantile": 0.5},
        "005": {"lambda": 0.0005},
        "006": {"lambda": 0.001},
        "007": {"lambda": 0.002},
    }
    for number, price in sweep.items():
        new = cli.load_replay_config(Path(f"configs/replay_voi_{number}.yaml"))
        assert new["policies"] == {"VOI": f"r-voi-{number}"}
        assert new["voi"] == {
            **{k: v for k, v in old["voi"].items() if k != "lambda"},
            **price,
        }
        assert new["voi"]["targets_config"] == "configs/voi.yaml"  # unmasked, like r-voi-002
        assert new["source_run"] == old["source_run"]
