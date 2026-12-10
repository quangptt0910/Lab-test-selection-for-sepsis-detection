"""Utility vs labs per patient-day (M6): every policy's replay placed on one plane per setup.

Analysis only: reads `experiments/LOG.md` (the one source every plotted number traces to), writes
one figure and prints the table it plotted. No replay, no LOG row.

    uv run python -m sepsis.eval.plane configs/plane_m6.yaml
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from sepsis.config import load_yaml

# Setup name -> the arrow the LOG uses for it (header columns and the note's labs text).
SETUPS = {"A_to_B": "A→B", "B_to_A": "B→A", "mix_A": "mix→A", "mix_B": "mix→B"}
DASH = "—"
_NUMBER = rf"(-?\d+(?:\.\d+)?|{DASH})"
LABS_NOTE = re.compile(
    r"labs/pt-day " + ", ".join(f"{re.escape(arrow)} {_NUMBER}" for arrow in SETUPS.values())
)
TABLE_COLUMNS = ["id", "setup", "utility", "labs_per_patient_day"]
# Plot style keys a series may set in the config; passed through to the points unchanged.
STYLE_KEYS = ("color", "marker", "linestyle", "size", "zorder")


def _number(cell: str) -> float:
    cell = cell.strip()
    return math.nan if cell == DASH else float(cell)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _log_rows(log_text: str) -> tuple[list[str], list[list[str]]]:
    """The header cells and the data rows of the LOG's markdown table."""
    lines = [line for line in log_text.splitlines() if line.lstrip().startswith("|")]
    header_at = next((i for i, line in enumerate(lines) if _cells(line)[0] == "id"), None)
    if header_at is None:
        raise ValueError("no LOG table header (a row starting with `| id |`)")
    header = _cells(lines[header_at])
    rows = []
    for line in lines[header_at + 1 :]:
        cells = _cells(line)
        if set("".join(cells)) <= set("-: "):
            continue  # the |---| separator
        if len(cells) > len(header):  # a `|` inside the note
            cells = [*cells[: len(header) - 1], " | ".join(cells[len(header) - 1 :])]
        rows.append(cells)
    return header, rows


def _utility_column(header: list[str], arrow: str) -> int:
    hits = [i for i, name in enumerate(header) if name.split(" ")[0] == arrow]
    if len(hits) != 1:
        raise ValueError(f"LOG header has {len(hits)} utility columns for {arrow}, expected 1")
    return hits[0]


def plane_table(log_text: str, ids: Sequence[str]) -> pd.DataFrame:
    """One row per (run id, setup): its official utility and its labs per patient-day.

    Utilities come from the LOG's four setup columns, labs per patient-day from the note's
    `labs/pt-day A→B x, B→A y, mix→A z, mix→B w`. A `—` gives NaN (the row is kept). Refuses an id
    not in the LOG, an id requested or logged twice, and a row whose note has no per-setup labs.
    """
    seen = [i for i in ids if list(ids).count(i) > 1]
    if seen:
        raise ValueError(f"duplicate ids requested: {sorted(set(seen))}")
    header, rows = _log_rows(log_text)
    columns = {setup: _utility_column(header, arrow) for setup, arrow in SETUPS.items()}
    note_at = header.index("note")
    out = []
    for run_id in ids:
        matches = [r for r in rows if r[0] == run_id]
        if not matches:
            raise ValueError(f"{run_id} is not in the LOG")
        if len(matches) > 1:
            raise ValueError(f"{run_id} appears {len(matches)} times in the LOG")
        row = matches[0]
        labs = LABS_NOTE.search(row[note_at])
        if labs is None:
            raise ValueError(f"{run_id}: note has no per-setup `labs/pt-day A→B ...` text")
        for k, setup in enumerate(SETUPS):
            out.append(
                {
                    "id": run_id,
                    "setup": setup,
                    "utility": _number(row[columns[setup]]),
                    "labs_per_patient_day": _number(labs.group(k + 1)),
                }
            )
    return pd.DataFrame(out, columns=TABLE_COLUMNS)


def series_points(table: pd.DataFrame, series_cfg: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """The plotted points: one per (series, group, setup).

    Each series lists groups of run ids. A group sits at its runs' mean utility and mean labs per
    patient-day, with `utility_min` / `utility_max` its range (equal to the mean for one run).
    Within a series and setup the points are ordered by labs, the order they are joined in. An
    `hline: true` series keeps its labs but gets `x` NaN: it is drawn as a horizontal line, not
    placed on the x axis. `filled` is False for a single-run group of a series with
    `hollow_single_runs: true`, unless its id is in the series' `filled_single_runs`. The
    `STYLE_KEYS` are passed through. Refuses an id missing from `table` and a group with a NaN
    utility or labs in any setup (a partial run would drop out of the figure silently).
    """
    known = set(table["id"])
    out = []
    for order, series in enumerate(series_cfg):
        hline = bool(series.get("hline", False))
        hollow_single = bool(series.get("hollow_single_runs", False))
        filled_single = set(series.get("filled_single_runs", []))
        for group in series["groups"]:
            missing = [i for i in group if i not in known]
            if missing:
                raise ValueError(f"series {series['name']!r}: {missing} not in the plane table")
            runs = table[table["id"].isin(group)]
            gaps = runs[runs[["utility", "labs_per_patient_day"]].isna().any(axis=1)]
            if not gaps.empty:
                where = sorted(set(zip(gaps["id"], gaps["setup"], strict=True)))
                raise ValueError(f"series {series['name']!r}: NaN utility or labs at {where}")
            single = len(group) == 1
            filled = not (hollow_single and single and group[0] not in filled_single)
            for setup in SETUPS:
                at = runs[runs["setup"] == setup]
                labs = at["labs_per_patient_day"].mean()
                out.append(
                    {
                        "series": series["name"],
                        "series_order": order,
                        "setup": setup,
                        "ids": ", ".join(group),
                        "n_runs": len(group),
                        "utility": at["utility"].mean(),
                        "utility_min": at["utility"].min(),
                        "utility_max": at["utility"].max(),
                        "labs_per_patient_day": labs,
                        "x": math.nan if hline else labs,
                        "hline": hline,
                        "filled": filled,
                        **{key: series.get(key) for key in STYLE_KEYS},
                    }
                )
    points = pd.DataFrame(out)
    points["setup_order"] = points["setup"].map({s: k for k, s in enumerate(SETUPS)})
    points = points.sort_values(["series_order", "setup_order", "x"], kind="stable")
    return points.drop(columns=["series_order", "setup_order"]).reset_index(drop=True)


def _style(value: Any, default: Any) -> Any:
    """A style key of the config, or `default` where the series left it out (None or NaN)."""
    return default if value is None or (isinstance(value, float) and math.isnan(value)) else value


def _labs_text(values: pd.Series) -> str:
    return "/".join(f"{v:g}" for v in dict.fromkeys(values.round(1)))


FIGURE_KEYS = (
    "figsize",
    "dpi",
    "x_label",
    "y_label",
    "legend_columns",
    "legend_space",
    "x_margin",
    "note",
)


def plot_plane(points: pd.DataFrame, path: Path, title: str, figure: Mapping[str, Any]) -> Path:
    """One subplot per setup (never merged), a shared legend below them; saves a PNG at `path`.

    `figure` is the config's layout block; every key of `FIGURE_KEYS` is required. Points of a
    series are joined by a line; filled points carry the utility range as a bar, hollow ones
    (single runs) do not.
    """
    missing = [key for key in FIGURE_KEYS if key not in figure]
    if missing:
        raise ValueError(f"figure block lacks {missing}")
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=tuple(figure["figsize"]), sharex=True)
    handles: dict[str, Any] = {}
    x_max = points.loc[~points["hline"], "x"].max()
    margin = x_max * figure["x_margin"]
    for ax, setup in zip(axes.flat, SETUPS, strict=True):
        at = points[points["setup"] == setup]
        for name, s in at.groupby("series", sort=False):
            style = s.iloc[0]
            given = {
                "color": _style(style["color"], None),
                "linestyle": _style(style["linestyle"], None),
                "zorder": _style(style["zorder"], None),
                "marker": _style(style["marker"], None),
                "ms": _style(style["size"], None),
            }
            kw = {key: value for key, value in given.items() if value is not None}
            dots = {key: value for key, value in kw.items() if key != "linestyle"}
            if style["hline"]:
                label = f"{name} ({_labs_text(s['labs_per_patient_day'])} labs/pt-day)"
                for _, point in s.iterrows():
                    line = ax.axhline(point["utility"], **{k: kw[k] for k in kw if k != "ms"})
                handles[label] = line
                continue
            line_kw = {k: v for k, v in kw.items() if k not in ("marker", "ms")}
            (line,) = ax.plot(s["x"], s["utility"], **line_kw)
            full = s[s["filled"]]
            ax.errorbar(
                full["x"],
                full["utility"],
                yerr=[full["utility"] - full["utility_min"], full["utility_max"] - full["utility"]],
                linestyle="none",
                capsize=3,
                **dots,
            )
            hollow = s[~s["filled"]]
            ax.plot(
                hollow["x"],
                hollow["utility"],
                markerfacecolor="none",
                linestyle="none",
                **dots,
            )
            legend_kw = {k: v for k, v in dots.items() if k != "zorder"}
            joined = line.get_linestyle() if len(s) > 1 else "none"  # one point: no line drawn
            handles[str(name)] = Line2D([], [], linestyle=joined, **legend_kw)
        ax.set_title(SETUPS[setup])
        ax.grid(alpha=0.3)
        ax.set_xlim(-margin, x_max + margin)
    for ax in axes[-1]:
        ax.set_xlabel(figure["x_label"])
    for ax in axes[:, 0]:
        ax.set_ylabel(figure["y_label"])
    fig.suptitle(title)
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=figure["legend_columns"],
        frameon=False,
    )
    fig.text(0.5, 0.01, figure["note"], ha="center", va="bottom", fontsize="small")
    fig.tight_layout(rect=(0, figure["legend_space"], 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=figure["dpi"])
    plt.close(fig)
    return path


def plotted_table(points: pd.DataFrame) -> str:
    """The plotted points as text, per setup, for the report to quote."""
    shown = points.assign(setup=points["setup"].map(SETUPS))[
        ["setup", "series", "ids", "labs_per_patient_day", "utility", "utility_min", "utility_max"]
    ].rename(columns={"labs_per_patient_day": "labs/pt-day", "utility_min": "u_min"})
    shown = shown.rename(columns={"utility_max": "u_max"})
    shown["setup"] = pd.Categorical(shown["setup"], list(SETUPS.values()), ordered=True)
    shown = shown.sort_values(["setup", "labs/pt-day"], kind="stable")
    return shown.to_string(
        index=False,
        formatters={
            "labs/pt-day": "{:.1f}".format,
            "utility": "{:.3f}".format,
            "u_min": "{:.3f}".format,
            "u_max": "{:.3f}".format,
        },
    )


def main(argv: list[str] | None = None) -> int:
    """Read the config and the LOG, write the figure, print the plotted table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    if not isinstance(cfg.get("figure"), Mapping):
        raise ValueError(f"{args.config}: the `figure` block is required")
    series = cfg["series"]
    ids = list(dict.fromkeys(i for s in series for group in s["groups"] for i in group))
    table = plane_table(Path(cfg["log"]).read_text(encoding="utf-8"), ids)
    points = series_points(table, series)
    out = plot_plane(points, Path(cfg["out"]), cfg["title"], cfg["figure"])
    if hasattr(sys.stdout, "reconfigure"):  # the arrows and λ on Windows consoles
        sys.stdout.reconfigure(encoding="utf-8")
    print(plotted_table(points))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
