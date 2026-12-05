"""The utility plane (M6): utility vs labs per patient-day, read from hand-built LOG text only."""

import math
from pathlib import Path

import pytest

from sepsis.eval.plane import plane_table, series_points

HEADER = (
    "| id | date | sha | config | eval | A→B utility (pessimistic) | B→A utility (pessimistic) "
    "| mix→A utility (optimistic) | mix→B utility (optimistic) | AUROC (mean of 4) | labs/pt-day "
    "| note |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n"
)


def _row(run_id: str, utils: str, note: str) -> str:
    head = f"| {run_id} | 2026-12-01 | abc1234 | configs/x.yaml | dev"
    return f"{head} | {utils} | 0.800 | 5.0 | {note} |\n"


LOG = (
    "# Experiment log\n\nSome text.\n\n"
    + HEADER
    + "| b2-001 | 2026-11-19 | 13837f8 | configs/b2.yaml | dev | 0.309 | 0.314 | 0.426 | 0.363 "
    "| 0.807 | — |  |\n"
    + _row(
        "r-a",
        "0.100 | 0.200 | 0.300 | 0.400",
        "src run; labs/pt-day A→B 1.5, B→A 2.0, mix→A 3.0, mix→B 4.5; unavailable rate A→B 0.1",
    )
    + _row(
        "r-b",
        "0.200 | — | 0.500 | 0.600",
        "labs/pt-day A→B 2.5, B→A —, mix→A 5.0, mix→B 6.5; unavailable rate A→B —",
    )
    + _row(
        "r-d",
        "0.200 | 0.250 | 0.500 | 0.600",
        "labs/pt-day A→B 2.5, B→A 2.0, mix→A 5.0, mix→B 6.5",
    )
    + _row(
        "r-c",
        "0.400 | 0.100 | 0.100 | 0.200",
        "labs/pt-day A→B 3.5, B→A 1.0, mix→A 1.0, mix→B 2.5",
    )
    + _row(
        "r-all",
        "0.300 | 0.300 | 0.400 | 0.400",
        "labs/pt-day A→B 168.0, B→A 168.0, mix→A 168.0, mix→B 168.0",
    )
)


def _cell(table, run_id: str, setup: str, column: str) -> float:
    hit = table[(table["id"] == run_id) & (table["setup"] == setup)]
    assert len(hit) == 1
    return float(hit[column].iloc[0])


def test_plane_table_reads_the_four_setups_and_their_labs_from_the_note() -> None:
    table = plane_table(LOG, ["r-a"])
    assert list(table.columns) == ["id", "setup", "utility", "labs_per_patient_day"]
    assert list(table["setup"]) == ["A_to_B", "B_to_A", "mix_A", "mix_B"]
    assert list(table["utility"]) == [0.1, 0.2, 0.3, 0.4]
    assert list(table["labs_per_patient_day"]) == [1.5, 2.0, 3.0, 4.5]


def test_plane_table_keeps_a_dash_as_nan() -> None:
    table = plane_table(LOG, ["r-a", "r-b"])
    assert len(table) == 8
    assert math.isnan(_cell(table, "r-b", "B_to_A", "utility"))
    assert math.isnan(_cell(table, "r-b", "B_to_A", "labs_per_patient_day"))
    assert _cell(table, "r-b", "mix_B", "utility") == 0.6
    assert _cell(table, "r-b", "mix_B", "labs_per_patient_day") == 6.5


def test_plane_table_refuses_an_unknown_id() -> None:
    with pytest.raises(ValueError, match="r-zzz"):
        plane_table(LOG, ["r-a", "r-zzz"])


def test_plane_table_refuses_a_row_without_per_setup_labs() -> None:
    with pytest.raises(ValueError, match="b2-001"):
        plane_table(LOG, ["b2-001"])


def test_plane_table_refuses_a_duplicate_id() -> None:
    with pytest.raises(ValueError, match="r-a"):
        plane_table(LOG, ["r-a", "r-a"])
    twice = LOG + _row("r-a", "0.1 | 0.1 | 0.1 | 0.1", "labs/pt-day A→B 1, B→A 1, mix→A 1, mix→B 1")
    with pytest.raises(ValueError, match="r-a"):
        plane_table(twice, ["r-a"])


def test_series_points_averages_a_group_and_keeps_its_utility_range() -> None:
    table = plane_table(LOG, ["r-a", "r-d", "r-c"])
    series = [{"name": "S", "groups": [["r-a", "r-c"], ["r-d"]]}]
    points = series_points(table, series)
    group = points[(points["series"] == "S") & (points["setup"] == "A_to_B")]
    pooled = group[group["n_runs"] == 2].iloc[0]
    # A→B: utilities 0.1 and 0.4 -> mean 0.25, range 0.1..0.4; labs 1.5 and 3.5 -> mean 2.5.
    assert pooled["utility"] == pytest.approx(0.25)
    assert pooled["utility_min"] == pytest.approx(0.1)
    assert pooled["utility_max"] == pytest.approx(0.4)
    assert pooled["x"] == pytest.approx(2.5)
    assert pooled["ids"] == "r-a, r-c"
    single = group[group["n_runs"] == 1].iloc[0]
    assert single["utility"] == pytest.approx(0.2)
    assert single["utility_min"] == pytest.approx(0.2)
    assert single["utility_max"] == pytest.approx(0.2)


def test_series_points_are_ordered_by_labs_within_a_series_and_setup() -> None:
    table = plane_table(LOG, ["r-a", "r-d", "r-c"])
    # Config order r-d, r-c, r-a; mix→A labs 5.0, 1.0, 3.0 -> joined in order r-c, r-a, r-d.
    series = [{"name": "S", "groups": [["r-d"], ["r-c"], ["r-a"]]}]
    points = series_points(table, series)
    mix_a = points[points["setup"] == "mix_A"]
    assert list(mix_a["ids"]) == ["r-c", "r-a", "r-d"]
    assert list(mix_a["x"]) == [1.0, 3.0, 5.0]


def test_series_points_leave_an_hline_series_off_the_x_axis() -> None:
    table = plane_table(LOG, ["r-a", "r-all"])
    series = [
        {"name": "ALL", "groups": [["r-all"]], "hline": True},
        {"name": "S", "groups": [["r-a"]]},
    ]
    points = series_points(table, series)
    all_rows = points[points["series"] == "ALL"]
    assert len(all_rows) == 4
    assert all_rows["hline"].all()
    assert all_rows["x"].isna().all()
    assert list(all_rows["labs_per_patient_day"]) == [168.0] * 4
    assert list(all_rows["utility"]) == [0.3, 0.3, 0.4, 0.4]
    assert not points[points["series"] == "S"]["hline"].any()


def test_series_points_refuse_an_id_missing_from_the_table() -> None:
    table = plane_table(LOG, ["r-a"])
    with pytest.raises(ValueError, match="r-b"):
        series_points(table, [{"name": "S", "groups": [["r-b"]]}])


def test_series_points_refuse_a_group_with_a_nan_setup() -> None:
    # r-b has `—` for B→A: a partial run must not drop out of the figure silently.
    table = plane_table(LOG, ["r-a", "r-b"])
    with pytest.raises(ValueError, match="r-b"):
        series_points(table, [{"name": "S", "groups": [["r-a"], ["r-b"]]}])


def test_series_points_mark_single_runs_hollow_only_where_the_series_asks() -> None:
    table = plane_table(LOG, ["r-a", "r-c", "r-all"])
    series = [
        {
            "name": "S",
            "groups": [["r-a", "r-c"], ["r-a"], ["r-all"]],
            "hollow_single_runs": True,
            "filled_single_runs": ["r-all"],
        },
        {"name": "T", "groups": [["r-c"]]},
    ]
    points = series_points(table, series)
    s = points[(points["series"] == "S") & (points["setup"] == "A_to_B")]
    filled = dict(zip(s["ids"], s["filled"], strict=True))
    assert filled == {"r-a, r-c": True, "r-a": False, "r-all": True}
    assert points[points["series"] == "T"]["filled"].all()


def _config(tmp_path: Path, figure: bool = True) -> tuple[Path, Path]:
    log = tmp_path / "LOG.md"
    log.write_text(LOG, encoding="utf-8")
    out = tmp_path / "fig" / "plane.png"
    lines = [
        f"log: {log.as_posix()}",
        f"out: {out.as_posix()}",
        "title: toy plane",
        "series:",
        "  - {name: ALL, hline: true, groups: [[r-all]]}",
        "  - {name: S, hollow_single_runs: true, groups: [[r-a, r-c], [r-c]]}",
    ]
    if figure:
        lines += [
            "figure:",
            "  figsize: [6, 5]",
            "  dpi: 40",
            "  x_label: labs",
            "  y_label: utility",
            "  legend_columns: 2",
            "  legend_space: 0.15",
            "  x_margin: 0.05",
            "  note: filled = mean, hollow = single run",
        ]
    path = tmp_path / "plane.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, out


def test_main_writes_the_figure_from_a_hand_built_log(tmp_path: Path) -> None:
    from sepsis.eval.plane import main

    config, out = _config(tmp_path)
    assert main([str(config)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_main_refuses_a_config_without_the_figure_block(tmp_path: Path) -> None:
    from sepsis.eval.plane import main

    config, out = _config(tmp_path, figure=False)
    with pytest.raises(ValueError, match="figure"):
        main([str(config)])
    assert not out.exists()
