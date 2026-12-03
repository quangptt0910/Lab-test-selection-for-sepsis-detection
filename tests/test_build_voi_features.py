"""The VoI-feature CLI (M6-2, ADR-0011): refusals, one row per target (patient, t, panel), the
cache and the loader. Runs on the toy project of the runner tests (no real patient data)."""

from pathlib import Path

import pandas as pd
import pytest
import yaml
from runner_toy import experiment
from test_runner import CLEAN, _main, shared, toy  # noqa: F401  (pytest fixtures)

import sepsis.labels.build_voi as targets_cli
import sepsis.labels.build_voi_features as cli
from sepsis.eval import run_experiment
from sepsis.eval.refit import load_run
from sepsis.eval.run_experiment import RunRefusedError

VOI = yaml.safe_load(Path("configs/voi.yaml").read_text(encoding="utf-8"))


def _setup(toy: dict) -> Path:  # noqa: F811
    assert _main(toy, experiment(toy["root"], id="toy-src")) == 0
    path = toy["root"] / "voi.yaml"
    path.write_text(yaml.safe_dump({**VOI, "source_run": "toy-src", "chunk_patients": 7}))
    return path


def _run(toy: dict, config: Path, module=cli) -> int:  # noqa: F811
    return module.main([str(config)], root=toy["root"], git_check=CLEAN)


def _dev(toy: dict):  # noqa: F811
    source = toy["root"] / "experiments" / "runs" / "toy-src"
    cfg, _ = load_run(source)
    return source, run_experiment.load_dev_tables(cfg)


@pytest.fixture
def built(toy, capsys):  # noqa: F811
    config = _setup(toy)
    assert _run(toy, config, targets_cli) == 0
    assert _run(toy, config) == 0
    return toy, config, capsys.readouterr().out


def test_refuses_when_the_targets_are_not_built(toy) -> None:  # noqa: F811
    config = _setup(toy)
    with pytest.raises(RunRefusedError, match="build_voi"):
        _run(toy, config)


def test_one_feature_row_per_target_row_key_with_the_runs_columns(built) -> None:
    project, config, _ = built
    source, dev = _dev(project)
    inputs = cli.load_voi_inputs(config, source, dev)
    keys = ["patient_id", "t", "panel"]
    wanted = pd.concat([t[keys] for t in inputs.targets.values()]).drop_duplicates()
    assert len(inputs.features) == len(wanted)
    merged = wanted.merge(inputs.features[keys], on=keys, how="left", indicator=True)
    assert (merged["_merge"] == "both").all()
    assert inputs.feature_columns == list(dev.tables.feature_columns)


def test_a_second_build_reuses_the_rows(built, capsys) -> None:
    project, config, _ = built
    assert _run(project, config) == 0
    assert "[voi-features] cached:" in capsys.readouterr().out


def test_the_loader_refuses_missing_feature_rows(built) -> None:
    project, config, _ = built
    source, dev = _dev(project)
    inputs = cli.load_voi_inputs(config, source, dev)
    (inputs.feature_dir / "meta.json").unlink()
    with pytest.raises(RunRefusedError, match="build_voi_features"):
        cli.load_voi_inputs(config, source, dev)


def test_the_masking_code_is_part_of_the_feature_key() -> None:
    assert "data/view.py" in cli.KEY_SOURCES


def test_the_rows_are_masked_like_the_targets(toy, monkeypatch) -> None:  # noqa: F811
    _setup(toy)
    path = toy["root"] / "voi.yaml"
    path.write_text(
        yaml.safe_dump(
            {**VOI, "source_run": "toy-src", "chunk_patients": 7, "base_masking_p": 0.7, "seed": 4}
        )
    )
    assert _run(toy, path, targets_cli) == 0
    real, seen = cli.decision_feature_rows, set()

    def spy(*args, **kwargs):
        seen.add((kwargs["base_masking_p"], kwargs["masking_seed"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "decision_feature_rows", spy)
    assert _run(toy, path) == 0
    assert seen == {(0.7, 5)}


def test_draw_targets_get_one_feature_row_per_draw_in_the_draw_scope(toy, monkeypatch) -> None:  # noqa: F811
    _setup(toy)
    path = toy["root"] / "voi_draws.yaml"
    body = {k: v for k, v in VOI.items() if k != "decision_every_rows"}
    path.write_text(
        yaml.safe_dump(body | {"source_run": "toy-src", "chunk_patients": 7, "decisions": "draws"})
    )
    assert _run(toy, path, targets_cli) == 0
    real, seen = cli.decision_feature_rows, set()

    def spy(*args, **kwargs):
        seen.add(kwargs["scope"])
        assert "panel" in args[1].columns  # each panel at its own draws
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "decision_feature_rows", spy)
    assert _run(toy, path) == 0
    assert seen == {"draw"}
    source, dev = _dev(toy)
    inputs = cli.load_voi_inputs(path, source, dev)
    keys = ["patient_id", "t", "panel"]
    wanted = pd.concat([t[keys] for t in inputs.targets.values()]).drop_duplicates()
    found = inputs.features[keys]
    assert len(found) == len(wanted)
    assert (wanted.merge(found, on=keys, how="left", indicator=True)["_merge"] == "both").all()
