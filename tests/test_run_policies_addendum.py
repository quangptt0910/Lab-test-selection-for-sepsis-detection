"""The M9-2 addendum to the replay's final flag (plan docs/plans/m9-2-band-test-addendum.md):
KEEP_ALL, BAND_SKIP and RANDOM_DROP on a final source run, under a pre-registered plan, and the
frozen-δ check of a final BAND replay. Hand-built folders and fake git checks; no patient data."""

import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

import sepsis.replay.run_policies as cli
from sepsis.config import load_yaml
from sepsis.data.panels import PANELS_CONFIG
from sepsis.eval.run_experiment import RunRefusedError
from sepsis.replay.models import ReplayModel

PANELS = load_yaml(PANELS_CONFIG)
PLAN = "docs/plans/m9-2-band-test-addendum.md"
TAG = "final-eval-v1"
LOG_HEADER = "| id |" + chr(10) + "|---|" + chr(10)
# The frozen δ of r-band-002 (`band_check.json`, copied in docs/experiments/m9-1-freeze.md §3).
FROZEN = {"A_to_B": 0.04088062621393141, "B_to_A": 0.05432448608517594}
REDUCE_BLOCK = {
    "targets_config": "configs/voi_draws.yaml",
    "policy_config": "configs/voi_policy_006.yaml",
    "drop_share": 0.5,
    "seed": 0,
}


def _source(tmp_path: Path, *, eval_part: str = "test", name: str = "final-b2-s0") -> Path:
    folder = tmp_path / name
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps({"eval": eval_part, "tag": TAG}))
    return folder


def _cfg(policies: dict | None = None, **extra) -> dict:
    policies = policies or {"KEEP_ALL": "final-r-keep"}
    cfg = {
        "source_run": "final-b2-s0",
        "policies": policies,
        "final_eval": True,
        "addendum": "m9-2",
        "addendum_plan": PLAN,
        "note": "",
    }
    if "RANDOM_DROP" in policies:
        cfg["reduce"] = dict(REDUCE_BLOCK)
    if "BAND_SKIP" in policies:
        cfg["band"] = {"drop_share": 0.5, "side": "both", "frozen_delta": dict(FROZEN)}
    cfg.update(extra)
    return cfg


class Git:
    """Fake git checks that record what they were asked."""

    def __init__(self, *, head_tags=(), ancestor=True, unchanged=True, untracked=()):
        self.head_tags, self.ancestor, self.unchanged = set(head_tags), ancestor, unchanged
        self.untracked = list(untracked)
        self.asked: dict[str, list] = {"ancestor": [], "unchanged": [], "untracked": []}

    def tags(self) -> set[str]:
        return self.head_tags

    def is_ancestor(self, tag: str) -> bool:
        self.asked["ancestor"].append(tag)
        return self.ancestor

    def is_unchanged(self, path: Path) -> bool:
        self.asked["unchanged"].append(Path(path).as_posix())
        return self.unchanged

    def untracked_files(self, paths) -> list[str]:
        self.asked["untracked"].append([Path(p).as_posix() for p in paths])
        return self.untracked


# The seven pinned runs of the addendum: id -> committed config.
CONFIG_OF = {
    "final-r-keep": "configs/replay_final_keep.yaml",
    "final-r-band": "configs/replay_final_band.yaml",
    "final-r-rnd-s0": "configs/replay_final_rnd_s0.yaml",
    "final-r-rnd-s1": "configs/replay_final_rnd_s1.yaml",
    "final-r-rnd-s2": "configs/replay_final_rnd_s2.yaml",
    "final-r-rnd-025": "configs/replay_final_rnd_025.yaml",
    "final-r-rnd-075": "configs/replay_final_rnd_075.yaml",
}


def _check(
    cfg: dict,
    source: Path,
    git: Git | None = None,
    *,
    dirty: bool = False,
    config: str | None = None,
):
    git = git or Git()
    run_id = next(iter(cfg["policies"].values()))
    return cli.check_final_replay(
        cfg,
        source,
        Path(config or CONFIG_OF.get(run_id, "configs/replay_final_keep.yaml")),
        dirty=dirty,
        tag_check=git.tags,
        untracked_check=git.untracked_files,
        ancestor_check=git.is_ancestor,
        unchanged_check=git.is_unchanged,
    )


# --- The addendum path ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policies",
    [
        {"KEEP_ALL": "final-r-keep"},
        {"BAND_SKIP": "final-r-band"},
        {"RANDOM_DROP": "final-r-rnd-s0"},
    ],
)
def test_the_addendum_allows_its_three_policies_without_the_tag_on_head(tmp_path, policies):
    git = Git(head_tags=())  # HEAD is after the tag: the plan was committed after it
    assert _check(_cfg(policies), _source(tmp_path), git) == TAG
    assert git.asked["ancestor"] == [TAG]
    assert git.asked["unchanged"] == [PLAN]
    assert git.asked["untracked"] == [[CONFIG_OF[next(iter(policies.values()))]]]


def test_an_unknown_addendum_is_refused(tmp_path) -> None:
    with pytest.raises(RunRefusedError, match="addendum"):
        _check(_cfg(addendum="m9-3"), _source(tmp_path))


def test_an_addendum_naming_another_plan_is_refused(tmp_path) -> None:
    cfg = _cfg(addendum_plan="docs/plans/m9-1-lab-skip.md")
    with pytest.raises(RunRefusedError, match="m9-2-band-test-addendum"):
        _check(cfg, _source(tmp_path))


@pytest.mark.parametrize("name", ["NONE", "ALL", "AS_RECORDED", "STABLE"])
def test_the_addendum_refuses_policies_outside_its_plan(tmp_path, name) -> None:
    with pytest.raises(RunRefusedError, match="addendum"):
        _check(_cfg({name: "final-r-x"}), _source(tmp_path))


def test_the_addendum_needs_final_ids(tmp_path) -> None:
    with pytest.raises(RunRefusedError, match="final-"):
        _check(_cfg({"KEEP_ALL": "r-keep-009"}), _source(tmp_path))


def test_the_addendum_needs_a_final_source_run(tmp_path) -> None:
    with pytest.raises(RunRefusedError, match="final source run"):
        _check(_cfg(), _source(tmp_path, eval_part="dev"))
    with pytest.raises(RunRefusedError, match="final source run"):
        _check(_cfg(), _source(tmp_path, name="b2-001"))


def test_the_addendum_refuses_a_dirty_tree(tmp_path) -> None:
    with pytest.raises(RunRefusedError, match="dirty"):
        _check(_cfg(), _source(tmp_path), dirty=True)


def test_the_addendum_needs_the_source_tag_to_be_an_ancestor_of_head(tmp_path) -> None:
    with pytest.raises(RunRefusedError, match="ancestor"):
        _check(_cfg(), _source(tmp_path), Git(ancestor=False))


def test_the_addendum_needs_its_plan_tracked_and_unchanged(tmp_path) -> None:
    with pytest.raises(RunRefusedError, match="plan"):
        _check(_cfg(), _source(tmp_path), Git(unchanged=False))


def test_the_addendum_refuses_untracked_files(tmp_path) -> None:
    with pytest.raises(RunRefusedError, match="untracked"):
        _check(_cfg(), _source(tmp_path), Git(untracked=["src/sepsis/new.py"]))


def test_a_final_band_replay_needs_the_frozen_delta_of_both_cross_hospital_setups(tmp_path):
    cfg = _cfg({"BAND_SKIP": "final-r-band"})
    source = _source(tmp_path)
    del cfg["band"]["frozen_delta"]
    with pytest.raises(RunRefusedError, match="frozen_delta"):
        _check(cfg, source)
    cfg["band"]["frozen_delta"] = {"A_to_B": FROZEN["A_to_B"]}
    with pytest.raises(RunRefusedError, match="frozen_delta"):
        _check(cfg, source)


# --- NONE's rule is unchanged ---------------------------------------------------------------------


def _none_cfg(**extra) -> dict:
    return {
        "source_run": "final-b2-s0",
        "policies": {"NONE": "final-r-none"},
        "final_eval": True,
        "note": "",
        **extra,
    }


def test_without_an_addendum_head_must_still_carry_the_tag(tmp_path) -> None:
    git = Git(head_tags=(), ancestor=True)
    with pytest.raises(RunRefusedError, match="HEAD does not carry"):
        _check(_none_cfg(), _source(tmp_path), git)
    assert git.asked["ancestor"] == [] and git.asked["unchanged"] == []
    git = Git(head_tags=[TAG], ancestor=False, unchanged=False)
    assert _check(_none_cfg(), tmp_path / "final-b2-s0", git) == TAG
    assert git.asked["ancestor"] == [] and git.asked["unchanged"] == []


def test_without_an_addendum_only_none_is_allowed(tmp_path) -> None:
    cfg = _none_cfg(policies={"KEEP_ALL": "final-r-keep"})
    with pytest.raises(RunRefusedError, match="runs only"):
        _check(cfg, _source(tmp_path), Git(head_tags=[TAG]))


# --- The config schema ----------------------------------------------------------------------------


def test_an_addendum_config_is_accepted() -> None:
    cfg = cli.check_replay_config(_cfg({"BAND_SKIP": "final-r-band"}), Path("x.yaml"))
    assert cfg["addendum"] == "m9-2" and cfg["band"]["frozen_delta"] == FROZEN


@pytest.mark.parametrize(
    "change",
    [
        {"final_eval": False},  # an addendum is a final replay
        {"addendum": None},  # the plan without its addendum
        {"addendum_plan": None},  # the addendum without its plan
        {"addendum": 92},
        {"addendum_plan": ["x.md"]},
    ],
)
def test_a_bad_addendum_config_is_refused(change) -> None:
    cfg = _cfg()
    for key, value in change.items():
        if value is None:
            del cfg[key]
        else:
            cfg[key] = value
    with pytest.raises(ValueError, match="addendum"):
        cli.check_replay_config(cfg, Path("x.yaml"))


def test_an_addendum_without_the_final_flag_is_refused() -> None:
    cfg = _cfg()
    del cfg["final_eval"]
    with pytest.raises(ValueError, match="addendum"):
        cli.check_replay_config(cfg, Path("x.yaml"))


@pytest.mark.parametrize(
    "frozen",
    [{"mix": 0.1}, {"A_to_B": "0.1"}, {"A_to_B": True}, {"A_to_B": -0.1}, [0.1], {}],
)
def test_a_bad_frozen_delta_is_refused(frozen) -> None:
    cfg = _cfg({"BAND_SKIP": "final-r-band"})
    cfg["band"]["frozen_delta"] = frozen
    with pytest.raises(ValueError, match="frozen_delta"):
        cli.check_replay_config(cfg, Path("x.yaml"))


# --- The frozen-δ check and the training side of a final BAND fit ---------------------------------


def _final_stored(tmp_path: Path, setup: str) -> Path:
    """A final source run's predictions: dev patients A_1, A_2 out of fold (one model, no outer
    fold), test patient B_9 scored with extreme scores that must never reach δ. Threshold 0.5."""
    rows = [
        ("A_1", 0, "oof", 0.9),
        ("A_1", 1, "oof", 0.2),
        ("A_2", 0, "oof", 0.5),
        ("A_2", 1, "oof", 0.0),
        ("B_9", 0, "scored", 50.0),
        ("B_9", 1, "scored", -50.0),
    ]
    table = pd.DataFrame(rows, columns=["patient_id", "hour", "kind", "score"])
    table["outer_fold"] = None
    (tmp_path / setup).mkdir(parents=True)
    table.assign(inner_fold=0, alarm=0).to_parquet(tmp_path / setup / "predictions.parquet")
    return tmp_path


# Every row is a draw row, test patient included: only the fit's training side may count.
FINAL_DRAWS = {("A_1", 0), ("A_1", 1), ("A_2", 0), ("A_2", 1), ("B_9", 0), ("B_9", 1)}


def _fit(setup: str) -> ReplayModel:
    return ReplayModel(setup, None, None, 0.5, ("A_1", "A_2"), ("B_9",))  # type: ignore[arg-type]


@pytest.mark.parametrize("setup", ["A_to_B", "mix"])
def test_a_final_band_fit_reads_only_the_training_sides_out_of_fold_scores(tmp_path, setup):
    source = _final_stored(tmp_path, setup)
    checks: list = []
    policy = cli.band_policy_factory(source, setup, FINAL_DRAWS, 0.5, PANELS, checks)(_fit(setup))
    # distances |score - 0.5|: A_1 0.4, 0.3; A_2 0.0, 0.5 -> sorted 0, .3, .4, .5; median 0.35
    assert policy.delta == pytest.approx(0.35)
    assert checks[0]["train_draw_rows"] == 4


def test_a_delta_equal_to_the_frozen_one_passes_and_is_recorded(tmp_path) -> None:
    source = _final_stored(tmp_path, "A_to_B")
    checks: list = []
    build = cli.band_policy_factory(
        source, "A_to_B", FINAL_DRAWS, 0.5, PANELS, checks, frozen_delta=0.35 + 5e-10
    )
    assert build(_fit("A_to_B")).delta == pytest.approx(0.35)
    assert checks[0]["frozen_delta"] == 0.35 + 5e-10


@pytest.mark.parametrize("frozen", [0.35 + 2e-9, 0.35 - 2e-9, 0.040881])
def test_a_delta_off_the_frozen_one_by_more_than_1e_9_stops_the_run(tmp_path, frozen) -> None:
    source = _final_stored(tmp_path, "A_to_B")
    build = cli.band_policy_factory(
        source, "A_to_B", FINAL_DRAWS, 0.5, PANELS, [], frozen_delta=frozen
    )
    with pytest.raises(RunRefusedError, match="frozen"):
        build(_fit("A_to_B"))


def test_without_a_frozen_delta_nothing_is_checked(tmp_path) -> None:
    source = _final_stored(tmp_path, "mix")
    checks: list = []
    cli.band_policy_factory(source, "mix", FINAL_DRAWS, 0.5, PANELS, checks)(_fit("mix"))
    assert "frozen_delta" not in checks[0]


# --- The seven committed addendum configs ---------------------------------------------------------

FINAL_CONFIGS = {
    "keep": ({"KEEP_ALL": "final-r-keep"}, None),
    "band": ({"BAND_SKIP": "final-r-band"}, None),
    "rnd_s0": ({"RANDOM_DROP": "final-r-rnd-s0"}, (0.5, 0)),
    "rnd_s1": ({"RANDOM_DROP": "final-r-rnd-s1"}, (0.5, 1)),
    "rnd_s2": ({"RANDOM_DROP": "final-r-rnd-s2"}, (0.5, 2)),
    "rnd_025": ({"RANDOM_DROP": "final-r-rnd-025"}, (0.25, 0)),
    "rnd_075": ({"RANDOM_DROP": "final-r-rnd-075"}, (0.75, 0)),
}


@pytest.mark.parametrize("name", sorted(FINAL_CONFIGS))
def test_the_addendum_configs_follow_the_plan(name) -> None:
    path = Path(f"configs/replay_final_{name}.yaml")
    cfg = cli.load_replay_config(path)
    policies, random = FINAL_CONFIGS[name]
    assert cfg["source_run"] == "final-b2-s0" and cfg["final_eval"] is True
    assert cfg["addendum"] == "m9-2" and cfg["addendum_plan"] == PLAN
    assert cfg["policies"] == policies
    if random is not None:
        assert (cfg["reduce"]["drop_share"], cfg["reduce"]["seed"]) == random
    assert "M9-2" in path.read_text(encoding="utf-8") and PLAN in path.read_text(encoding="utf-8")


def test_the_final_band_config_is_r_band_002s_band_with_its_frozen_delta() -> None:
    cfg = cli.load_replay_config(Path("configs/replay_final_band.yaml"))
    dev = yaml.safe_load(Path("configs/replay_band_050.yaml").read_text(encoding="utf-8"))
    assert cli.band_side(cfg["band"]) == cli.band_side(dev["band"]) == "both"
    assert cfg["band"]["drop_share"] == dev["band"]["drop_share"] == 0.5
    frozen = cfg["band"]["frozen_delta"]
    assert set(frozen) == set(FROZEN)
    assert all(math.isclose(frozen[s], FROZEN[s], rel_tol=0, abs_tol=0) for s in FROZEN)


def test_the_random_configs_match_their_dev_runs() -> None:
    # r-rnd-001..003: q 0.5 seeds 0, 1, 2; r-rnd-004: q 0.25 seed 0; r-rnd-005: q 0.75 seed 0
    dev = {
        f"rnd_{s}": yaml.safe_load(Path(f"configs/replay_red_00{n}.yaml").read_text("utf-8"))
        for s, n in (("s0", 1), ("s1", 2), ("s2", 3), ("025", 4), ("075", 5))
    }
    for name, body in dev.items():
        final = cli.load_replay_config(Path(f"configs/replay_final_{name}.yaml"))
        assert final["reduce"] == body["reduce"]


# --- The seven pinned runs of the addendum (ADDENDA) ----------------------------------------------


def test_the_addendum_pins_exactly_its_seven_runs_and_their_configs() -> None:
    runs = cli.ADDENDA["m9-2"].runs
    assert {i: r.config for i, r in runs.items()} == CONFIG_OF
    assert cli.ADDENDA["m9-2"].source_run == "final-b2-s0"
    assert {i: r.policy for i, r in runs.items()} == {
        "final-r-keep": "KEEP_ALL",
        "final-r-band": "BAND_SKIP",
        **{i: "RANDOM_DROP" for i in CONFIG_OF if i.startswith("final-r-rnd")},
    }
    assert runs["final-r-band"].blocks == {
        "band": {"drop_share": 0.5, "side": "both", "frozen_delta": FROZEN}
    }
    pinned = {
        i: (r.blocks["reduce"]["drop_share"], r.blocks["reduce"]["seed"])
        for i, r in runs.items()
        if r.policy == "RANDOM_DROP"
    }
    assert pinned == {
        "final-r-rnd-s0": (0.5, 0),
        "final-r-rnd-s1": (0.5, 1),
        "final-r-rnd-s2": (0.5, 2),
        "final-r-rnd-025": (0.25, 0),
        "final-r-rnd-075": (0.75, 0),
    }
    assert runs["final-r-keep"].blocks == {}


@pytest.mark.parametrize("run_id", sorted(CONFIG_OF))
def test_every_committed_addendum_config_passes_the_pinned_check(tmp_path, run_id) -> None:
    cfg = cli.load_replay_config(Path(CONFIG_OF[run_id]))
    assert _check(cfg, _source(tmp_path), Git(head_tags=())) == TAG


def test_an_id_outside_the_pinned_runs_is_refused(tmp_path) -> None:
    cfg = _cfg({"BAND_SKIP": "final-r-band-2"})
    with pytest.raises(RunRefusedError, match="pinned"):
        _check(cfg, _source(tmp_path), config="configs/replay_final_band.yaml")


def test_a_pinned_id_under_another_policy_is_refused(tmp_path) -> None:
    cfg = _cfg({"KEEP_ALL": "final-r-band"})
    with pytest.raises(RunRefusedError, match="pinned"):
        _check(cfg, _source(tmp_path))


def test_a_pinned_id_from_another_config_file_is_refused(tmp_path) -> None:
    cfg = _cfg({"BAND_SKIP": "final-r-band"})
    with pytest.raises(RunRefusedError, match="replay_final_band"):
        _check(cfg, _source(tmp_path), config="configs/replay_final_keep.yaml")


def test_a_second_source_run_is_refused(tmp_path) -> None:
    cfg = _cfg(source_run="final-b2-s1")
    with pytest.raises(RunRefusedError, match="final-b2-s0"):
        _check(cfg, _source(tmp_path, name="final-b2-s1"))


@pytest.mark.parametrize(
    ("run_id", "block", "key", "value"),
    [
        ("final-r-band", "band", "drop_share", 0.25),
        ("final-r-band", "band", "side", "low"),
        ("final-r-band", "band", "frozen_delta", {**FROZEN, "A_to_B": FROZEN["A_to_B"] + 1e-12}),
        ("final-r-rnd-s0", "reduce", "seed", 3),
        ("final-r-rnd-s0", "reduce", "drop_share", 0.4),
        ("final-r-rnd-s1", "reduce", "seed", 0),  # s1 is seed 1
        ("final-r-rnd-s0", "reduce", "policy_config", "configs/voi_policy_005.yaml"),
    ],
)
def test_a_setting_off_the_pinned_one_is_refused(tmp_path, run_id, block, key, value) -> None:
    cfg = cli.load_replay_config(Path(CONFIG_OF[run_id]))
    cfg[block] = {**cfg[block], key: value}
    with pytest.raises(RunRefusedError, match="pinned"):
        _check(cfg, _source(tmp_path))


def test_a_keep_all_config_with_a_settings_block_is_refused(tmp_path) -> None:
    cfg = cli.load_replay_config(Path(CONFIG_OF["final-r-keep"]))
    cfg["band"] = {"drop_share": 0.5}
    with pytest.raises(RunRefusedError, match="pinned"):
        _check(cfg, _source(tmp_path))


@pytest.mark.parametrize("run_id", sorted(CONFIG_OF))
def test_an_existing_addendum_run_folder_is_never_overwritten(tmp_path, run_id) -> None:
    # run_policies.main refuses an existing run folder before anything else is loaded.
    (tmp_path / "experiments" / "runs" / run_id).mkdir(parents=True)
    (tmp_path / "experiments" / "LOG.md").write_text(LOG_HEADER, encoding="utf-8")

    def never(*args):
        raise AssertionError("refused before any git check")

    with pytest.raises(RunRefusedError, match="never overwritten"):
        cli.main(
            [CONFIG_OF[run_id]],
            root=tmp_path,
            git_check=never,
            tag_check=never,
            untracked_check=never,
            ancestor_check=never,
            unchanged_check=never,
        )
