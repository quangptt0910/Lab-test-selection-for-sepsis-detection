"""The VoI screen (ADR-0011 §5): the cross-panel check and the CLI. Hand-built tables and the toy
project of the runner tests only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_build_voi_features import _run, _setup
from test_runner import CLEAN, shared, toy  # noqa: F401  (pytest fixtures)

import sepsis.labels.build_voi as targets_cli
import sepsis.labels.build_voi_features as features_cli
import sepsis.replay.voi_screen as screen
from sepsis.data.panels import PANEL_NAMES
from sepsis.eval.run_experiment import RunRefusedError
from sepsis.replay.voi_screen import cross_panel, panel_screen


def _two_rows() -> tuple[pd.DataFrame, np.ndarray]:
    """Row (A_1, 0): ABG and CHEM tie at 0.5 (ABG first in panel order), true ABG 1, CHEM 2.
    Row (A_2, 12): every VoI negative, TROPONIN highest; true LACTATE 0.7, the rest 0."""
    true = {("A_1", 0): {"ABG": 1.0, "CHEM": 2.0}, ("A_2", 12): {"LACTATE": 0.7}}
    pred = {("A_1", 0): {"ABG": 0.5, "CHEM": 0.5}, ("A_2", 12): {"TROPONIN": -0.05}}
    base = {("A_1", 0): 0.0, ("A_2", 12): -0.1}
    rows, predicted = [], []
    for key in true:
        for panel in PANEL_NAMES:
            rows.append({"patient_id": key[0], "t": key[1], "panel": panel})
            rows[-1]["value"] = true[key].get(panel, 0.0)
            predicted.append(pred[key].get(panel, base[key]))
    return pd.DataFrame(rows), np.array(predicted)


def test_cross_panel_judges_the_argmax_panel() -> None:
    rows, predicted = _two_rows()
    out = cross_panel(rows, predicted, rows["value"].to_numpy(), reps=10, rng=0, level=0.95)
    assert out["decision_rows"] == 2
    assert out["picked_mean"] == pytest.approx((1.0 + 0.0) / 2)
    assert out["random_mean"] == pytest.approx((3.0 / 7 + 0.7 / 7) / 2)
    assert out["oracle_mean"] == pytest.approx((2.0 + 0.7) / 2)
    assert out["lift"] == pytest.approx(out["picked_mean"] - out["random_mean"])
    assert out["lift_lo"] <= out["lift"] <= out["lift_hi"]
    # Only (A_1, 0) has a VoI above 0: the lambda = 0 policy orders there.
    assert out["share_positive"] == pytest.approx(0.5)
    assert out["positive_mean"] == pytest.approx(1.0)


def test_cross_panel_needs_every_panel_of_a_decision_row() -> None:
    rows, predicted = _two_rows()
    with pytest.raises(ValueError, match="panel"):
        cross_panel(
            rows.iloc[1:], predicted[1:], rows["value"].to_numpy()[1:], reps=5, rng=0, level=0.95
        )


def test_panel_screen_verdicts() -> None:
    groups = np.repeat(np.arange(40), 2)
    true = np.tile([1.0, 0.0], 40) * (np.arange(80) % 4 == 0)
    _, good = panel_screen(true, true, groups, qs=[0.1], reps=50, rng=0, level=0.95)
    assert good["verdict"] == "learnable"
    _, bad = panel_screen(true, -true, groups, qs=[0.1], reps=50, rng=0, level=0.95)
    assert bad["verdict"] == "harmful"
    flat = np.zeros(80)
    curve, none = panel_screen(flat, true, groups, qs=[0.1], reps=5, rng=0, level=0.95)
    assert none["verdict"] == "no_value" and curve[0]["est"] == 0.0


# --- The CLI, on the toy project of the runner tests ----------------------------------------------

POLICY = yaml.safe_load(Path("configs/voi_policy.yaml").read_text(encoding="utf-8"))
SMALL = {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 2}


def _screen_config(
    project: dict,  # noqa: F811
    voi: Path,
    id: str = "screen-toy",
    override: dict | None = None,
) -> Path:
    policy = project["root"] / "voi_policy.yaml"
    policy.write_text(yaml.safe_dump(POLICY | {"classifier": SMALL, "regressor": SMALL}))
    path = project["root"] / f"{id}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "id": id,
                "source_run": "toy-src",
                "targets_config": str(voi),
                "policy_config": str(policy),
                "true_value": "gain_h12",
                "toc_q": [0.1, 0.5],
                "bootstrap": {"reps": 5, "seed": 0, "ci": 0.95},
                "note": "toy",
                "provenance": "project_assumption",
                **({"policy_override": override} if override is not None else {}),
            }
        )
    )
    return path


def _screen(project: dict, config: Path) -> int:  # noqa: F811
    return screen.main([str(config)], root=project["root"], git_check=CLEAN)


def test_the_screen_writes_every_fit_and_no_log_row(toy) -> None:  # noqa: F811
    voi = _setup(toy)
    assert _run(toy, voi, targets_cli) == 0
    assert _run(toy, voi, features_cli) == 0
    log = toy["root"] / "experiments" / "LOG.md"
    before = log.read_text(encoding="utf-8")
    config = _screen_config(toy, voi)
    assert _screen(toy, config) == 0
    out = toy["root"] / "experiments" / "runs" / "screen-toy"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    units = {(c["setup"], c["outer_fold"]) for c in summary["cross_panel"]}
    assert {s for s, _ in units} == {"A_to_B", "B_to_A", "mix"}
    assert len(summary["fits"]) == 7 * len(units)
    assert sum(summary["verdicts"].values()) == len(summary["fits"])
    curve = pd.read_parquet(out / "toc.parquet")
    assert len(curve) == 2 * len(summary["fits"])
    assert (curve["lo"] <= curve["est"]).all() and (curve["est"] <= curve["hi"]).all()
    assert log.read_text(encoding="utf-8") == before
    with pytest.raises(RunRefusedError, match="exists"):
        _screen(toy, config)
    # A sign-split arm on a soft target, judged on the same hard gain.
    arm = _screen_config(
        toy, voi, id="screen-arm", override={"model": "sign_split", "target": "soft0.01_h12"}
    )
    assert _screen(toy, arm) == 0
    meta = json.loads((out.parent / "screen-arm" / "meta.json").read_text(encoding="utf-8"))
    assert meta["policy"]["model"] == "sign_split" and meta["true_value"] == "gain_h12"


def test_the_screen_refuses_missing_feature_rows(toy, monkeypatch) -> None:  # noqa: F811
    voi = _setup(toy)
    assert _run(toy, voi, targets_cli) == 0
    # The toy caches are shared across tests: point at a feature key nobody built.
    monkeypatch.setattr(features_cli, "feature_key", lambda key: "feat-never-built")
    with pytest.raises(RunRefusedError, match="build_voi_features"):
        _screen(toy, _screen_config(toy, voi, id="screen-missing"))


def test_the_screen_config_is_checked() -> None:
    raw = {
        "id": "x",
        "source_run": "b2-001",
        "targets_config": "configs/voi.yaml",
        "policy_config": "configs/voi_policy.yaml",
        "true_value": "gain_h12",
        "toc_q": [0.1],
        "bootstrap": {"reps": 200, "seed": 0, "ci": 0.95},
        "note": "",
        "provenance": "project_assumption",
    }
    assert screen.load_screen_config(raw).reps == 200
    for change in (
        {"true_value": "sepsis_label"},
        {"toc_q": [0.0]},
        {"bootstrap": {"reps": 1, "seed": 0, "ci": 0.95}},
        {"bootstrap": {"reps": 10, "seed": 0, "ci": 1.5}},
        {"extra": 1},
        {"true_value": "gain_pos_h12"},
        {"true_value": "soft0.01_h12"},  # never judged on a soft target (circular)
        {"policy_override": ["model"]},
        {"policy_override": {"seed": 3}},  # arms differ in model or target only
    ):
        with pytest.raises(ValueError):
            screen.load_screen_config(raw | change)
    arm = screen.load_screen_config(raw | {"policy_override": {"model": "sign_split"}})
    assert arm.policy_override == {"model": "sign_split"}
    assert screen.load_screen_config(raw).policy_override == {}


def test_screen_007_is_arm_006_on_the_masked_targets() -> None:
    old = screen.load_screen_config(yaml.safe_load(Path("configs/voi_screen_006.yaml").read_text()))
    new = screen.load_screen_config(yaml.safe_load(Path("configs/voi_screen_007.yaml").read_text()))
    assert new.targets_config == Path("configs/voi_masked.yaml")
    assert new.id == "voi-screen-007"
    for field in ("source_run", "policy_config", "true_value", "toc_q", "reps", "seed", "ci"):
        assert getattr(new, field) == getattr(old, field)
    assert (
        new.policy_override
        == old.policy_override
        == {
            "model": "sign_split",
            "target": "soft0.03_h12",
        }
    )


# --- Draw targets (M6-3, ADR-0012): per-panel decisions, no cross-panel argmax --------------------


def _fits() -> list[dict]:
    """A_to_B: CBC learnable. B_to_A: none. Mix, 5 folds: CBC learnable in fold 0 only (1 of 5),
    CHEM learnable in folds 0, 1 and 2 (3 of 5, a majority)."""
    rows = [
        ("A_to_B", None, "CBC", "learnable", 0.02),
        ("A_to_B", None, "CHEM", "underpowered", 0.0),
        ("B_to_A", None, "CBC", "harmful", -0.01),
    ]
    for k in range(5):
        rows.append(("mix", k, "CBC", "learnable" if k == 0 else "underpowered", 0.0))
        rows.append(("mix", k, "CHEM", "learnable" if k < 3 else "no_value", 0.01))
    return [
        {"setup": s, "outer_fold": k, "panel": p, "verdict": v, "autoc_est": a}
        for s, k, p, v, a in rows
    ]


def test_the_summary_counts_learnable_panels_per_setup_and_the_mean_autoc() -> None:
    summary = screen.screen_summary(_fits(), [{"setup": "A_to_B"}], ci=0.95, draws=False)
    # Mix counts a panel only if it is learnable in a majority of its folds: CHEM (3 of 5),
    # not CBC (1 of 5), so one learnable fold alone cannot pick an arm.
    assert summary["learnable_by_setup"] == {"A_to_B": 1, "B_to_A": 0, "mix": 1}
    assert summary["mean_autoc"] == pytest.approx((0.02 - 0.01 + 5 * 0.01) / 13)
    assert summary["verdicts"] == {
        "learnable": 5,
        "underpowered": 5,
        "harmful": 1,
        "no_value": 2,
    }
    assert summary["expected_outside_zero_by_chance"] == pytest.approx(round(11 * 0.05, 1))
    assert summary["cross_panel"] == [{"setup": "A_to_B"}] and "cross_panel_skipped" not in summary


def test_a_mix_panel_learnable_in_two_of_five_folds_does_not_count() -> None:
    fits = [
        {"setup": "mix", "outer_fold": k, "panel": "CBC", "verdict": v, "autoc_est": 0.0}
        for k, v in enumerate(["learnable", "learnable", "harmful", "underpowered", "no_value"])
    ]
    assert screen.screen_summary(fits, [], ci=0.95, draws=True)["learnable_by_setup"] == {"mix": 0}


def test_the_summary_of_draw_targets_skips_the_cross_panel_check() -> None:
    summary = screen.screen_summary(_fits(), [], ci=0.95, draws=True)
    assert summary["cross_panel"] is None
    assert "draw" in summary["cross_panel_skipped"]


def test_the_reduction_screens_are_the_two_arms_on_the_draw_targets() -> None:
    def load(name: str):
        return screen.load_screen_config(yaml.safe_load(Path(name).read_text(encoding="utf-8")))

    hard, soft = load("configs/voi_screen_red_001.yaml"), load("configs/voi_screen_red_002.yaml")
    assert (hard.id, soft.id) == ("voi-screen-red-001", "voi-screen-red-002")
    for arm in (hard, soft):
        assert arm.targets_config == Path("configs/voi_draws.yaml")
        assert arm.true_value == "gain_h12" and arm.policy_override == {}
    assert hard.policy_config == Path("configs/voi_policy.yaml")
    assert soft.policy_config == Path("configs/voi_policy_006.yaml")
    base = load("configs/voi_screen.yaml")
    for field in ("source_run", "toc_q", "reps", "seed", "ci"):
        assert getattr(hard, field) == getattr(soft, field) == getattr(base, field)


@pytest.mark.slow
def test_the_screen_on_draw_targets_skips_the_cross_panel_check(toy, capsys) -> None:  # noqa: F811
    _setup(toy)
    voi = toy["root"] / "voi_draws.yaml"
    body = yaml.safe_load(Path("configs/voi_draws.yaml").read_text(encoding="utf-8"))
    voi.write_text(yaml.safe_dump(body | {"source_run": "toy-src", "chunk_patients": 7}))
    assert _run(toy, voi, targets_cli) == 0
    assert _run(toy, voi, features_cli) == 0
    assert _screen(toy, _screen_config(toy, voi, id="screen-draws")) == 0
    out = toy["root"] / "experiments" / "runs" / "screen-draws"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["cross_panel"] is None and "draw" in summary["cross_panel_skipped"]
    assert set(summary["learnable_by_setup"]) == {"A_to_B", "B_to_A", "mix"}
    assert "cross-panel check skipped" in capsys.readouterr().out
