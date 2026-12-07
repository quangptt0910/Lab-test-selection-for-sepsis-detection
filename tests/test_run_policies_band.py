"""BAND_SKIP in the replay CLI (M9-1, ADR-0014): the `band` block, the per-fit factory and the
band configs. Hand-built tables only; no replay of real data."""

import math
from pathlib import Path

import pandas as pd
import pytest
import yaml
from test_run_policies import _log, _run, _runs, _source
from test_runner import shared, toy  # noqa: F401  (pytest fixtures)

import sepsis.replay.run_policies as cli
from sepsis.config import load_yaml
from sepsis.data.panels import PANELS_CONFIG
from sepsis.eval.run_experiment import logged_ids
from sepsis.replay.models import ReplayModel
from sepsis.replay.reduce import BandSkipPolicy

PANELS = load_yaml(PANELS_CONFIG)


def _band_config(q=0.5, policies=None, **extra) -> dict:
    return {
        "source_run": "b2-001",
        "policies": policies or {"BAND_SKIP": "r-band-t"},
        "band": {"drop_share": q},
        "note": "",
        **extra,
    }


def test_a_band_config_is_accepted() -> None:
    cfg = cli.check_replay_config(_band_config(0.25), Path("x.yaml"))
    assert cfg["band"] == {"drop_share": 0.25}


@pytest.mark.parametrize("q", [0, 0.0, 1, 1.0, -0.2, 1.5, True, "0.5", None])
def test_a_band_share_outside_zero_to_one_is_refused(q) -> None:
    with pytest.raises(ValueError, match="band.drop_share"):
        cli.check_replay_config(_band_config(q), Path("x.yaml"))


def test_a_band_side_is_optional_and_only_both_or_low() -> None:
    cfg = cli.check_replay_config(_band_config(0.5), Path("x.yaml"))
    assert cli.band_side(cfg["band"]) == "both"
    body = _band_config(0.5)
    body["band"]["side"] = "low"
    assert cli.band_side(cli.check_replay_config(body, Path("x.yaml"))["band"]) == "low"
    body["band"]["side"] = "high"
    with pytest.raises(ValueError, match="band.side"):
        cli.check_replay_config(body, Path("x.yaml"))


def test_the_low_band_factory_reads_signed_distances(tmp_path) -> None:
    source = _stored(tmp_path)
    build = cli.band_policy_factory(source, "mix", DRAW_ROWS, 0.5, PANELS, [], side="low")
    fold0 = ReplayModel("mix", 0, None, 0.5, ("A_1", "B_2"), ("A_3",))  # type: ignore[arg-type]
    p0 = build(fold0)
    # fold 0 signed distances 0.5 - score: A_1 -0.4, 0.3; B_2 0.0, 0.5 -> 0.5-quantile 0.15
    assert p0.side == "low" and p0.delta == pytest.approx(0.15)


def test_the_band_block_comes_exactly_with_band_skip() -> None:
    with pytest.raises(ValueError, match="band"):  # BAND_SKIP without its block
        body = _band_config()
        del body["band"]
        cli.check_replay_config(body, Path("x.yaml"))
    with pytest.raises(ValueError, match="band"):  # a block without BAND_SKIP
        cli.check_replay_config(_band_config(policies={"KEEP_ALL": "r-k"}), Path("x.yaml"))
    with pytest.raises(ValueError, match="band"):  # an unknown key in the block
        body = _band_config()
        body["band"]["seed"] = 0
        cli.check_replay_config(body, Path("x.yaml"))


@pytest.mark.parametrize(
    ("name", "q", "run_id"),
    [("025", 0.25, "r-band-001"), ("050", 0.5, "r-band-002"), ("075", 0.75, "r-band-003")],
)
def test_the_three_band_configs_load(name, q, run_id) -> None:
    path = Path(f"configs/replay_band_{name}.yaml")
    cfg = cli.load_replay_config(path)
    assert cfg["source_run"] == "b2-001"
    assert cfg["policies"] == {"BAND_SKIP": run_id}
    assert cfg["band"]["drop_share"] == q


@pytest.mark.parametrize(
    ("name", "q", "run_id"),
    [("025", 0.25, "r-band-004"), ("050", 0.5, "r-band-005"), ("075", 0.75, "r-band-006")],
)
def test_the_three_low_band_configs_load(name, q, run_id) -> None:
    cfg = cli.load_replay_config(Path(f"configs/replay_band_low_{name}.yaml"))
    assert cfg["source_run"] == "b2-001"
    assert cfg["policies"] == {"BAND_SKIP": run_id}
    assert cfg["band"] == {"drop_share": q, "side": "low"}


def _stored(tmp_path: Path) -> Path:
    """A source run's mix predictions: outer fold 0 trains on A_1, B_2 (oof) and scores A_3;
    outer fold 1 trains on A_1, A_3 and scores B_2. Threshold 0.5 in both."""
    rows = [
        ("A_1", 0, "oof", 0, 0.9),
        ("A_1", 1, "oof", 0, 0.2),
        ("B_2", 0, "oof", 0, 0.5),
        ("B_2", 1, "oof", 0, 0.0),
        ("A_3", 0, "scored", 0, 5.0),
        ("A_1", 0, "oof", 1, 0.7),
        ("A_1", 1, "oof", 1, 0.45),
        ("A_3", 0, "oof", 1, 0.5),
        ("B_2", 0, "scored", 1, 9.0),
    ]
    table = pd.DataFrame(rows, columns=["patient_id", "hour", "kind", "outer_fold", "score"])
    (tmp_path / "mix").mkdir(parents=True)
    table.assign(inner_fold=0, alarm=0).to_parquet(tmp_path / "mix" / "predictions.parquet")
    return tmp_path


DRAW_ROWS = {("A_1", 0), ("A_1", 1), ("B_2", 0), ("B_2", 1), ("A_3", 0)}


def test_the_band_factory_sets_delta_per_fit_from_its_own_training_side(tmp_path) -> None:
    source = _stored(tmp_path)
    checks: list = []
    build = cli.band_policy_factory(source, "mix", DRAW_ROWS, 0.5, PANELS, checks)
    fold0 = ReplayModel("mix", 0, None, 0.5, ("A_1", "B_2"), ("A_3",))  # type: ignore[arg-type]
    fold1 = ReplayModel("mix", 1, None, 0.5, ("A_1", "A_3"), ("B_2",))  # type: ignore[arg-type]
    p0, p1 = build(fold0), build(fold1)
    assert isinstance(p0, BandSkipPolicy) and p0.threshold == 0.5
    # fold 0 distances: A_1 0.4, 0.3; B_2 0.0, 0.5 -> sorted 0, .3, .4, .5; 0.5-quantile 0.35
    assert p0.delta == pytest.approx(0.35)
    # fold 1 distances: A_1 0.2, 0.05; A_3 0.0 -> 0.5-quantile 0.05 (A_3's 5.0 is never read)
    assert p1.delta == pytest.approx(0.05)
    assert [c["outer_fold"] for c in checks] == [0, 1]
    assert checks[0]["train_draw_rows"] == 4 and checks[0]["train_skip_share"] == 0.5
    assert checks[1]["train_draw_rows"] == 3
    assert checks[1]["train_skip_share"] == pytest.approx(1 / 3)
    assert all(not math.isinf(c["delta"]) for c in checks)


def test_the_band_check_carries_the_fits_and_the_realised_eval_skip_shares() -> None:
    fits = [{"setup": "A_to_B", "outer_fold": None, "delta": 0.1}]
    scores = {
        "A_to_B": {"skipped_draw_row_share": 0.4, "skipped_draw_share": 0.45},
        "B_to_A": {"skipped_draw_row_share": 0.6, "skipped_draw_share": 0.62},
    }
    check = cli.band_check(fits, scores)
    assert check["fits"] == fits
    assert check["eval_skip_share"] == {"A_to_B": 0.4, "B_to_A": 0.6}
    assert check["eval_skipped_draw_share"] == {"A_to_B": 0.45, "B_to_A": 0.62}


def test_the_band_configs_name_only_band_skip_and_no_voi_parts() -> None:
    for name in ("025", "050", "075"):
        body = yaml.safe_load(Path(f"configs/replay_band_{name}.yaml").read_text(encoding="utf-8"))
        assert set(body) == {"source_run", "policies", "band", "note"}


# --- End to end on the toy project of the runner tests (no real patient data) ------------------


def test_band_skip_replays_logs_and_records_its_band(toy) -> None:  # noqa: F811
    source = _source(toy, ["A_to_B", "mix"])
    path = toy["root"] / "replay.yaml"
    body = {
        "source_run": source,
        "policies": {"BAND_SKIP": "r-band-t"},
        "band": {"drop_share": 0.5},
    }
    path.write_text(yaml.safe_dump({**body, "note": "toy"}), encoding="utf-8")
    assert _run(toy, path) == 0
    assert "r-band-t" in logged_ids(_log(toy))
    folder = _runs(toy) / "r-band-t"
    check = yaml.safe_load((folder / "band_check.json").read_text(encoding="utf-8"))
    fits = check["fits"]
    assert [(f["setup"], f["outer_fold"]) for f in fits][0] == ("A_to_B", None)
    assert {f["outer_fold"] for f in fits if f["setup"] == "mix"} == set(range(5))
    assert all(f["delta"] >= 0 and 0 <= f["train_skip_share"] <= 0.5 for f in fits)
    assert set(check["eval_skip_share"]) == {"A_to_B", "mix_A", "mix_B"}
    scores = yaml.safe_load((folder / "scores.json").read_text(encoding="utf-8"))
    for part in ("A_to_B", "mix_A", "mix_B"):
        assert check["eval_skip_share"][part] == scores[part]["skipped_draw_row_share"]
        assert "critical_missed_share" in scores[part]
        assert "guideline_protected_skip_share" in scores[part]
    meta = yaml.safe_load((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["policy"] == "BAND_SKIP" and meta["band"] == {"drop_share": 0.5}
