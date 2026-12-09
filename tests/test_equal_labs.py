"""The equal-labs comparison (M9-1 success rule, reused unchanged for the M9-2 addendum,
`docs/plans/m9-2-band-test-addendum.md`). Hand-built numbers; expected values worked by hand."""

import json
from pathlib import Path

import pytest

from sepsis.eval.equal_labs import (
    TIE_ATOL,
    check_config,
    compare_setup,
    evaluate,
    interpolate,
    load_config,
    main,
    merge_metrics,
)

SETUPS = ["A_to_B", "B_to_A", "mix_A", "mix_B"]
CFG = {
    "arm": "arm",
    "keep_all": "keep",
    "random": [
        {"drop_share": 0.25, "runs": ["rnd-025"]},
        {"drop_share": 0.5, "runs": ["rnd-s0", "rnd-s1", "rnd-s2"]},
        {"drop_share": 0.75, "runs": ["rnd-075"]},
    ],
    "margin_drop_share": 0.5,
    "setups": SETUPS,
    "min_setups": 2,
    "backfill": False,
}


def _m(labs, utility, detected, critical=None, protected=0.1) -> dict:
    return {
        "labs_per_patient_day": labs,
        "utility": utility,
        "lead_detected_share": detected,
        "critical_missed_share": critical,
        "guideline_protected_skip_share": protected,
    }


# RANDOM, one setup. q 0.75: labs 2. q 0.5 seeds: labs 4.2 / 4.0 / 3.8 (mean 4.0), utility
# 0.24 / 0.25 / 0.26 (mean 0.25, spread 0.02), detected 0.60 / 0.62 / 0.61 (mean 0.61, spread
# 0.02), critical 0.08 / 0.10 / 0.09 (mean 0.09, spread 0.02), protected 0.10 / 0.12 / 0.11.
# q 0.25: labs 6. KEEP_ALL: labs 8, skips nothing (no safety values).
RANDOM = {
    "rnd-075": _m(2.0, 0.20, 0.50, 0.10, 0.14),
    "rnd-s0": _m(4.2, 0.24, 0.60, 0.08, 0.10),
    "rnd-s1": _m(4.0, 0.25, 0.62, 0.10, 0.12),
    "rnd-s2": _m(3.8, 0.26, 0.61, 0.09, 0.11),
    "rnd-025": _m(6.0, 0.28, 0.64, 0.07, 0.08),
    "keep": _m(8.0, 0.30, 0.66, None, None),
}


def _runs(arms: dict[str, dict]) -> dict[str, dict[str, dict]]:
    """Every run gets the same RANDOM and KEEP_ALL numbers in every setup; the arm its own."""
    out = {run: dict.fromkeys(SETUPS, m) for run, m in RANDOM.items()}
    out["arm"] = arms
    return out


def test_interpolation_is_linear_in_labs_and_clamped_outside_the_curve() -> None:
    points = [(2.0, 0.20), (4.0, 0.25), (8.0, 0.30)]
    assert interpolate(points, 3.0) == pytest.approx(0.225)
    assert interpolate(points, 6.0) == pytest.approx(0.275)
    assert interpolate(points, 1.0) == pytest.approx(0.20)  # clamped below
    assert interpolate(points, 9.0) == pytest.approx(0.30)  # clamped above
    assert interpolate(list(reversed(points)), 3.0) == pytest.approx(0.225)  # any order


def test_an_arm_between_q075_and_q05_is_compared_on_the_random_curve() -> None:
    # labs 3: utility 0.20 + (0.25 - 0.20) / 2 = 0.225; detected (0.50 + 0.61) / 2 = 0.555;
    # critical (0.10 + 0.09) / 2 = 0.095; protected (0.14 + 0.11) / 2 = 0.125.
    row = compare_setup(_runs({"A_to_B": _m(3.0, 0.26, 0.58, 0.09, 0.05)}), CFG, "A_to_B")
    assert row["random_utility"] == pytest.approx(0.225)
    assert row["d_utility"] == pytest.approx(0.035)
    assert row["d_detected"] == pytest.approx(0.025)
    assert row["d_critical"] == pytest.approx(-0.005)
    assert row["d_protected"] == pytest.approx(-0.075)
    assert row["margin_utility"] == pytest.approx(0.02)
    assert row["margin_detected"] == pytest.approx(0.02)
    assert row["margin_critical"] == pytest.approx(0.02)
    assert row["passes"] is True


def test_keep_all_ends_the_utility_curve_but_not_the_safety_curves() -> None:
    # labs 7: utility between q 0.25 (6) and KEEP_ALL (8): 0.29; detected, critical and
    # protected clamped at q 0.25 (the RANDOM curve ends at labs 6): 0.64, 0.07, 0.08
    # (m9-1-lab-skip.md section 3: KEEP_ALL is left out of the safety measures' curve).
    row = compare_setup(_runs({"A_to_B": _m(7.0, 0.32, 0.64, 0.07, 0.08)}), CFG, "A_to_B")
    assert row["random_utility"] == pytest.approx(0.29)
    assert row["random_detected"] == pytest.approx(0.64)
    assert row["random_critical"] == pytest.approx(0.07)
    assert row["random_protected"] == pytest.approx(0.08)
    assert row["passes"] is True


def test_utility_must_beat_random_by_more_than_the_seed_spread() -> None:
    # labs 4: random utility 0.25, margin 0.02. 0.2699 beats it by 0.0199: not enough.
    row = compare_setup(_runs({"A_to_B": _m(4.0, 0.2699, 0.61, 0.09)}), CFG, "A_to_B")
    assert row["d_utility"] == pytest.approx(0.0199) and row["passes"] is False
    row = compare_setup(_runs({"A_to_B": _m(4.0, 0.2701, 0.61, 0.09)}), CFG, "A_to_B")
    assert row["passes"] is True


def test_detected_and_critical_must_be_no_worse_than_the_seed_spread() -> None:
    # labs 4: random detected 0.61 (spread 0.02), critical 0.09 (spread 0.02). "No worse" means
    # not worse by more than RANDOM's seed spread of that measure (m9-1-lab-skip.md section 3).
    inside = compare_setup(_runs({"A_to_B": _m(4.0, 0.30, 0.595, 0.105)}), CFG, "A_to_B")
    assert inside["passes"] is True  # 0.015 fewer detected, 0.015 more missed: inside 0.02
    fewer = compare_setup(_runs({"A_to_B": _m(4.0, 0.30, 0.585, 0.09)}), CFG, "A_to_B")
    assert fewer["passes"] is False  # 0.025 fewer detected
    missed = compare_setup(_runs({"A_to_B": _m(4.0, 0.30, 0.61, 0.115)}), CFG, "A_to_B")
    assert missed["passes"] is False  # 0.025 more critical missed


def test_an_exact_tie_on_the_margin_is_not_failed_by_rounding() -> None:
    # labs 2.12 lies between q 0.75 (2) and q 0.5 (4). By hand: detected curve
    # 0.50 + 0.06 * 0.11 = 0.5066, margin 0.02, so arm 0.4866 is exactly at the margin (in floats
    # 0.4866 - curve < -(0.62 - 0.60): it would fail without the tolerance); critical curve
    # 0.10 - 0.06 * 0.01 = 0.0994, so arm 0.1194 is exactly at the margin too.
    row = compare_setup(_runs({"A_to_B": _m(2.12, 0.30, 0.4866, 0.1194)}), CFG, "A_to_B")
    assert row["d_detected"] == pytest.approx(-0.02) and row["d_critical"] == pytest.approx(0.02)
    assert row["d_detected"] < -row["margin_detected"]  # the rounding the tolerance absorbs
    assert row["passes"] is True
    # beyond the tolerance it fails
    row = compare_setup(_runs({"A_to_B": _m(2.12, 0.30, 0.4866 - 1e-9, 0.1194)}), CFG, "A_to_B")
    assert row["passes"] is False
    row = compare_setup(_runs({"A_to_B": _m(2.12, 0.30, 0.4866, 0.1194 + 1e-9)}), CFG, "A_to_B")
    assert row["passes"] is False


def test_the_tie_tolerance_is_float_rounding_size_not_a_margin() -> None:
    assert 0 < TIE_ATOL <= 1e-9


def test_a_utility_tie_on_the_margin_fails() -> None:
    # labs 4: random utility 0.25, margin 0.02 (0.26 - 0.24): beats by exactly the spread.
    row = compare_setup(_runs({"A_to_B": _m(4.0, 0.25 + (0.26 - 0.24), 0.61, 0.09)}), CFG, "A_to_B")
    assert row["d_utility"] == row["margin_utility"] and row["passes"] is False


def test_the_guideline_protected_share_is_reported_never_gated() -> None:
    row = compare_setup(_runs({"A_to_B": _m(4.0, 0.30, 0.61, 0.09, 0.99)}), CFG, "A_to_B")
    assert row["d_protected"] == pytest.approx(0.88) and row["passes"] is True


def test_the_verdict_needs_min_setups_passing() -> None:
    passing, failing = _m(4.0, 0.30, 0.61, 0.09), _m(4.0, 0.25, 0.61, 0.09)
    one = evaluate(
        _runs({"A_to_B": passing, "B_to_A": failing, "mix_A": failing, "mix_B": failing}), CFG
    )
    assert one["passed"] == ["A_to_B"] and one["confirmed"] is False
    two = evaluate(
        _runs({"A_to_B": passing, "B_to_A": failing, "mix_A": failing, "mix_B": passing}), CFG
    )
    assert two["passed"] == ["A_to_B", "mix_B"] and two["confirmed"] is True
    assert [r["setup"] for r in two["rows"]] == SETUPS


def test_a_missing_measure_is_refused() -> None:
    runs = _runs(dict.fromkeys(SETUPS, _m(4.0, 0.30, 0.61, None)))
    with pytest.raises(ValueError, match="critical_missed_share"):
        evaluate(runs, CFG)
    runs = _runs(dict.fromkeys(SETUPS, _m(4.0, 0.30, 0.61, 0.09)))
    runs["rnd-s1"] = dict.fromkeys(SETUPS, _m(4.0, 0.25, 0.62, None))
    with pytest.raises(ValueError, match="rnd-s1"):
        evaluate(runs, CFG)


def test_the_backfill_fills_missing_measures_and_must_agree_with_scores() -> None:
    scores = {"r": {"A_to_B": {"utility": 0.3, "critical_missed_share": None, "x": 1.0}}}
    filled = {"r": {"A_to_B": {"critical_missed_share": 0.05, "x": 1.0}}}
    merged = merge_metrics(scores, filled, atol=1e-9)
    assert merged == {"r": {"A_to_B": {"utility": 0.3, "critical_missed_share": 0.05, "x": 1.0}}}
    with pytest.raises(ValueError, match="x"):
        merge_metrics(scores, {"r": {"A_to_B": {"x": 1.1}}}, atol=1e-9)


def test_the_config_is_checked() -> None:
    assert check_config(CFG, Path("c.yaml")) == CFG
    for broken in (
        {**CFG, "extra": 1},
        {**CFG, "min_setups": 5},
        {**CFG, "margin_drop_share": 0.3},  # no RANDOM group at that share
        {**CFG, "random": [{"drop_share": 0.5, "runs": ["rnd-s0"]}]},  # no seed spread
        {**CFG, "setups": ["A_to_B", "mix"]},
        {**CFG, "arm": "rnd-s0"},  # the arm is also a comparator
    ):
        with pytest.raises(ValueError):
            check_config(broken, Path("c.yaml"))


@pytest.mark.parametrize(
    ("name", "arm", "keep", "rnd"),
    [
        (
            "m91",
            "r-band-002",
            "r-keep-001",
            ["r-rnd-004", "r-rnd-001", "r-rnd-002", "r-rnd-003", "r-rnd-005"],
        ),
        (
            "m92",
            "final-r-band",
            "final-r-keep",
            [
                "final-r-rnd-025",
                "final-r-rnd-s0",
                "final-r-rnd-s1",
                "final-r-rnd-s2",
                "final-r-rnd-075",
            ],
        ),
    ],
)
def test_the_committed_configs_name_the_plans_runs(name, arm, keep, rnd) -> None:
    cfg = load_config(Path(f"configs/equal_labs_{name}.yaml"))
    assert cfg["arm"] == arm and cfg["keep_all"] == keep
    assert [r for g in cfg["random"] for r in g["runs"]] == rnd
    assert [g["drop_share"] for g in cfg["random"]] == [0.25, 0.5, 0.75]
    assert cfg["margin_drop_share"] == 0.5 and cfg["min_setups"] == 2
    assert cfg["setups"] == SETUPS and cfg["backfill"] is True


def test_the_cli_reads_scores_json_and_prints_the_verdict(tmp_path, capsys) -> None:
    runs = _runs(
        {
            "A_to_B": _m(4.0, 0.30, 0.61, 0.09),
            "B_to_A": _m(4.0, 0.25, 0.61, 0.09),
            "mix_A": _m(4.0, 0.30, 0.61, 0.09),
            "mix_B": _m(4.0, 0.25, 0.61, 0.09),
        }
    )
    for run, scores in runs.items():
        folder = tmp_path / "experiments" / "runs" / run
        folder.mkdir(parents=True)
        (folder / "scores.json").write_text(json.dumps(scores))
    config = tmp_path / "c.yaml"
    config.write_text(json.dumps(CFG))  # JSON is YAML
    assert main([str(config)], root=tmp_path) == 0
    out = capsys.readouterr().out
    assert "passes in 2 of 4" in out and "confirmed" in out
    assert {p.name for p in tmp_path.glob("experiments/runs/*/*")} == {"scores.json"}  # no writes
