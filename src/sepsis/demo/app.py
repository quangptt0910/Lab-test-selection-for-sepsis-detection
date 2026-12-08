"""The bedside demo app (NiceGUI): a ward overview and a patient screen, hour by hour.

    uv run --extra demo python -m sepsis.demo.app data/demo/<name> [--port 8080]

It only reads a folder written by `sepsis.demo.export`: no model, no record, no labels. The
answer key (`answers.parquet`) is shown only when its toggle is on, as a marker on the chart.
The ICU hour, play/pause, speed, the suggestion toggle (Model / Doctors), the answer key and dark
mode live in `app.storage.general`, so every open page stays in step.

Research prototype on recorded data. Not for clinical use.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis.demo.view_model import (
    DISCHARGED,
    DOWN,
    HIGH,
    MEDIUM,
    UP,
    friendly_name,
    onset_window,
    panel_rows,
    risk_band,
    risk_index,
    vital_axis,
    voi_bars,
    ward_rows,
)

MODEL, DOCTORS = "MODEL", "DOCTORS"
VITAL_CHARTS = [  # column, title, unit, colour (display only)
    ("HR", "Heart rate", "/min", "#ef4444"),
    ("MAP", "Mean arterial pressure", "mmHg", "#3b82f6"),
    ("Temp", "Temperature", "°C", "#f59e0b"),
    ("Resp", "Respiratory rate", "/min", "#10b981"),
    ("O2Sat", "Oxygen saturation", "%", "#8b5cf6"),
]
BAND_COLOR = {HIGH: "red", MEDIUM: "amber", "LOW": "green"}
STATUS_COLOR = {"revealed": "green", "nothing_new": "grey", "unavailable": "orange"}
STATUS_TEXT = {
    "revealed": "new result",
    "nothing_new": "no new result",
    "unavailable": "not available",
}
SPEEDS = {0.5: "0.5x", 1.0: "1x", 2.0: "2x", 4.0: "4x"}
TICK_SECONDS = 0.2  # how often the clock and the pages check for a new hour
CSS = """
@keyframes alarm-pulse {
  0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.75); }
  70% { box-shadow: 0 0 0 12px rgba(239, 68, 68, 0); }
  100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
}
.alarm-pulse { animation: alarm-pulse 1.4s infinite; border-radius: 9999px; }
.bed-card { transition: transform .15s ease, box-shadow .15s ease; cursor: pointer; }
.bed-card:hover { transform: translateY(-2px); box-shadow: 0 10px 24px rgba(0,0,0,.12); }
.alarm-card { outline: 2px solid rgba(239, 68, 68, .65); }
"""


class Demo:
    """The demo folder, read once."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.meta: dict[str, Any] = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.hours = pd.read_parquet(folder / "hours.parquet")
        self.answers = pd.read_parquet(folder / "answers.parquet").set_index("bed")
        self.policies = [p for p in (MODEL, DOCTORS) if p in set(self.hours["policy"])]
        self.max_hour = int(self.hours["hour"].max())
        self.threshold = float(self.meta["threshold"])
        self.bands = self.meta["risk_bands"]
        self.trend = self.meta["trend"]
        self.lam = float(self.meta["lambda"])
        self.costs = {p: float(c) for p, c in self.meta["costs"].items()}
        self.panels = self.meta["panels"]
        # Display-only normal ranges (configs/demo.yaml); absent in folders exported before them.
        self.vital_ranges: dict[str, Any] = dict(
            self.meta.get("config", {}).get("vital_ranges", {})
        )
        self.seconds_per_hour = float(self.meta.get("app", {}).get("seconds_per_hour", 1.5))

    def policy_hours(self, policy: str) -> pd.DataFrame:
        return self.hours[self.hours["policy"] == policy]

    def bed_hours(self, policy: str, bed: str) -> pd.DataFrame:
        table = self.policy_hours(policy)
        return table[table["bed"] == bed].sort_values("hour")


def _slug(bed: str) -> str:
    return bed.split()[-1]


def _fmt(value: float, digits: int = 1) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def build(demo: Demo) -> None:
    from nicegui import app, ui

    state = app.storage.general
    clock = {"last": time.monotonic()}

    @app.on_startup
    def _reset() -> None:
        first = MODEL if MODEL in demo.policies else demo.policies[0]
        state.update(hour=0, playing=False, speed=1.0, policy=first, answer_key=False, dark=False)

    def _advance() -> None:
        now = time.monotonic()
        if not state.get("playing"):
            clock["last"] = now
            return
        if now - clock["last"] < demo.seconds_per_hour / float(state.get("speed", 1.0)):
            return
        clock["last"] = now
        if int(state.get("hour", 0)) >= demo.max_hour:
            state["playing"] = False
        else:
            state["hour"] = int(state["hour"]) + 1

    app.timer(TICK_SECONDS, _advance)

    def step(delta: int) -> None:
        state["hour"] = int(np.clip(int(state.get("hour", 0)) + delta, 0, demo.max_hour))

    def frame(title: str) -> None:
        ui.add_css(CSS)
        ui.dark_mode().bind_value(state, "dark")
        ui.colors(primary="#0f766e")
        ui.page_title(title)
        with ui.header().classes(
            "items-center gap-4 px-6 py-3 bg-white/90 dark:bg-slate-900/90 text-slate-800 "
            "dark:text-slate-100 backdrop-blur shadow-sm"
        ):
            with ui.link(target="/").classes("no-underline text-inherit"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("monitor_heart", size="28px").classes("text-teal-600")
                    ui.label("ICU Sepsis Tracker").classes("text-xl font-semibold tracking-tight")
            ui.space()
            ui.label().bind_text_from(state, "hour", lambda h: f"ICU hour {h}").classes(
                "text-lg font-medium tabular-nums w-32 text-right"
            )
            with ui.button_group().props("flat"):
                ui.button(icon="skip_previous", on_click=lambda: step(-1)).props("flat")
                ui.button(on_click=lambda: state.update(playing=not state.get("playing"))).props(
                    "flat"
                ).bind_icon_from(state, "playing", lambda p: "pause" if p else "play_arrow")
                ui.button(icon="skip_next", on_click=lambda: step(1)).props("flat")
            ui.select(SPEEDS, label="Speed").bind_value(state, "speed").props(
                "dense outlined options-dense"
            ).classes("w-24")
            ui.slider(min=0, max=demo.max_hour, step=1).bind_value(state, "hour").classes("w-56")
            ui.toggle({MODEL: "Model", DOCTORS: "Doctors"}).bind_value(state, "policy").props(
                "rounded unelevated toggle-color=teal"
            ).tooltip("Whose lab orders to replay: the model's suggestions or the doctors'")
            ui.switch().bind_value(state, "dark").props("icon=dark_mode color=teal").tooltip(
                "Dark mode"
            )

    def watch(render: Any, keys: tuple[str, ...]) -> None:
        """Re-render when any of `keys` changes in the shared state."""
        seen = {"v": tuple(state.get(k) for k in keys)}

        def check() -> None:
            now = tuple(state.get(k) for k in keys)
            if now != seen["v"]:
                seen["v"] = now
                render.refresh()

        ui.timer(TICK_SECONDS, check)

    # --- Ward overview ----------------------------------------------------------------------------

    @ui.page("/")
    def ward() -> None:
        frame("ICU Sepsis Tracker · Ward")

        @ui.refreshable
        def beds() -> None:
            t, policy = int(state.get("hour", 0)), state.get("policy", MODEL)
            rows = ward_rows(
                demo.policy_hours(policy),
                t=t,
                threshold=demo.threshold,
                medium_margin=float(demo.bands["medium_margin"]),
                trend_rows=int(demo.trend["rows"]),
                min_change=float(demo.trend["min_change"]),
            )
            alarms = int((rows["alarm"] == 1).sum())
            with ui.row().classes("items-end gap-6 w-full"):
                with ui.column().classes("gap-0"):
                    ui.label("Ward overview").classes("text-2xl font-semibold")
                    who = "the model's" if policy == MODEL else "the doctors'"
                    ui.label(f"{len(rows)} beds, sorted by risk · lab orders: {who}").classes(
                        "text-slate-500"
                    )
                ui.space()
                with ui.row().classes("gap-3"):
                    _stat("Active alarms", str(alarms), "notifications_active", "red")
                    in_icu = int((rows["state"] != DISCHARGED).sum())
                    _stat("Monitored", str(in_icu), "bed", "teal")
            with ui.grid().classes("w-full gap-4 grid-cols-1 sm:grid-cols-2 xl:grid-cols-4"):
                for _, row in rows.iterrows():
                    _bed_card(row)

        def _stat(label: str, value: str, icon: str, color: str) -> None:
            with ui.card().classes("px-4 py-2 rounded-xl shadow-none border dark:border-slate-700"):
                with ui.row().classes("items-center gap-3"):
                    ui.icon(icon, color=color, size="24px")
                    with ui.column().classes("gap-0"):
                        ui.label(value).classes("text-xl font-semibold leading-none")
                        ui.label(label).classes("text-xs text-slate-500")

        def _bed_card(row: pd.Series) -> None:
            bed, gone = str(row["bed"]), row["state"] == DISCHARGED
            alarm = int(row["alarm"]) == 1
            card = ui.card().classes(
                "bed-card rounded-2xl p-4 gap-3 shadow-sm"
                + (" opacity-50" if gone else "")
                + (" alarm-card" if alarm else "")
            )
            card.on("click", lambda _=None, b=bed: ui.navigate.to(f"/patient/{_slug(b)}"))
            with card:
                with ui.row().classes("items-center w-full"):
                    ui.icon("bed", size="22px").classes("text-slate-400")
                    ui.label(bed).classes("text-lg font-semibold")
                    ui.space()
                    if alarm:
                        ui.badge("ALARM", color="red").classes("alarm-pulse px-3 py-1 text-sm")
                    elif gone:
                        ui.badge("record ended", color="grey").props("outline")
                if gone:
                    ui.label(f"Data ends after {int(row['hours_in_icu'])} h in ICU").classes(
                        "text-slate-500"
                    )
                    return
                ui.label(f"{int(row['hours_in_icu'])} h in ICU").classes("text-sm text-slate-500")
                index = risk_index(
                    float(row["score"]),
                    threshold=demo.threshold,
                    half_range=float(demo.bands["bar_half_range"]),
                )
                color = BAND_COLOR[str(row["band"])]
                with ui.row().classes("items-center w-full gap-2"):
                    ui.linear_progress(value=index / 100, show_value=False, size="10px").props(
                        f"rounded color={color}"
                    ).classes("flex-1")
                    arrow = {UP: "trending_up", DOWN: "trending_down"}.get(
                        str(row["trend"]), "trending_flat"
                    )
                    ui.icon(arrow, size="22px").classes(
                        {UP: "text-red-500", DOWN: "text-green-600"}.get(
                            str(row["trend"]), "text-slate-400"
                        )
                    ).tooltip(f"vs {demo.trend['rows']} h ago")
                with ui.row().classes("items-center gap-1 w-full flex-wrap"):
                    ui.chip(f"{row['band']} risk", color=color).props(
                        "dense square text-color=white"
                    )
                    suggestion = row["suggestion"]
                    if suggestion:
                        verb = "Consider" if state.get("policy") == MODEL else "Ordered"
                        ui.label(verb).classes("text-xs text-slate-500 ml-1")
                        for panel in str(suggestion).split(","):
                            ui.chip(panel.strip(), icon="science", color="teal").props(
                                "dense outline"
                            )
                    else:
                        ui.chip("Wait", icon="hourglass_empty", color="grey").props("dense outline")

        with ui.column().classes("w-full max-w-7xl mx-auto p-6 gap-6"):
            beds()
        watch(beds, ("hour", "policy"))

    # --- Patient screen ---------------------------------------------------------------------------

    @ui.page("/patient/{number}")
    def patient(number: str) -> None:
        bed = f"Bed {number}"
        frame(f"ICU Sepsis Tracker · {bed}")
        if bed not in set(demo.hours["bed"]):
            ui.label(f"No {bed} in this demo.").classes("p-6 text-lg")
            return

        @ui.refreshable
        def screen() -> None:
            t, policy = int(state.get("hour", 0)), state.get("policy", MODEL)
            history = demo.bed_hours(policy, bed)
            if history.empty:
                ui.label(f"This demo folder has no {policy} replay.").classes("text-lg")
                return
            last = int(history["hour"].max())
            seen = history[history["hour"] <= t]
            gone = t > last
            now = seen.iloc[-1]
            band = risk_band(
                float(now["score"]),
                threshold=demo.threshold,
                medium_margin=float(demo.bands["medium_margin"]),
            )
            with ui.row().classes("items-center w-full gap-4"):
                ui.button(icon="arrow_back", on_click=lambda: ui.navigate.to("/")).props(
                    "flat round"
                )
                with ui.column().classes("gap-0"):
                    ui.label(bed).classes("text-3xl font-semibold")
                    ui.label(
                        f"Data ends after {last + 1} h in ICU"
                        if gone
                        else f"{int(now['hour']) + 1} h in ICU"
                    ).classes("text-slate-500")
                ui.space()
                if not gone:
                    ui.chip(f"{band} risk", color=BAND_COLOR[band]).props(
                        "square text-color=white"
                    ).classes("text-base")
                    if int(now["alarm"]) == 1:
                        ui.badge("SEPSIS ALARM", color="red").classes(
                            "alarm-pulse px-4 py-2 text-base"
                        )
                ui.switch("Answer key").bind_value(state, "answer_key").props(
                    "color=deep-orange"
                ).tooltip("Show when sepsis really began (display only; never used by the model)")
            with ui.grid().classes("w-full gap-4 grid-cols-1 lg:grid-cols-3"):
                with ui.card().classes("rounded-2xl lg:col-span-2 p-4"):
                    _risk_chart(history, t)
                with ui.column().classes("gap-4"):
                    _suggestion(now, policy, gone)
                    _reasons(now, band)
            with ui.grid().classes("w-full gap-4 grid-cols-1 lg:grid-cols-3"):
                with ui.card().classes("rounded-2xl p-4 lg:col-span-2"):
                    ui.label("Vital signs").classes("text-lg font-semibold")
                    with ui.grid().classes(
                        "w-full gap-2 grid-cols-1 md:grid-cols-2 xl:grid-cols-3"
                    ):
                        for column, title, unit, color in VITAL_CHARTS:
                            _vital_chart(history, t, column, title, unit, color)
                _labs(history, t)
            _legend()

        def _risk_chart(history: pd.DataFrame, t: int) -> None:
            seen = history[history["hour"] <= t]
            last = demo.max_hour  # ward-wide, so the axis never shows this stay's length
            ui.label("Sepsis risk").classes("text-lg font-semibold")
            ui.label("Risk index: 50 is the alarm line").classes("text-xs text-slate-500")
            series: dict[str, Any] = {
                "type": "line",
                "name": "Risk",
                "data": [
                    [int(h), round(float(r), 1)]
                    for h, r in zip(seen["hour"], seen["risk_index"], strict=True)
                ],
                "smooth": True,
                "showSymbol": False,
                "lineStyle": {"width": 3, "color": "#0f766e"},
                "areaStyle": {"opacity": 0.12, "color": "#0f766e"},
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": [
                        {
                            "yAxis": 50,
                            "lineStyle": {"color": "#ef4444", "type": "dashed"},
                            "label": {"formatter": "alarm", "color": "#ef4444"},
                        }
                    ],
                },
            }
            answer = demo.answers.loc[bed] if bed in demo.answers.index else None
            if state.get("answer_key") and answer is not None and int(answer["septic"]) == 1:
                onset = float(answer["onset_hour"])
                start, end = onset_window(
                    onset,
                    dt_early=float(demo.meta["early_warning"]["dt_early"]),
                    dt_late=float(demo.meta["early_warning"]["dt_late"]),
                )
                series["markLine"]["data"].append(
                    {
                        "xAxis": onset,
                        "lineStyle": {"color": "#ea580c", "width": 2},
                        "label": {
                            "formatter": "sepsis onset",
                            "color": "#ea580c",
                            "position": "end",
                            "distance": 4,
                        },
                    }
                )
                series["markArea"] = {
                    "silent": True,
                    "itemStyle": {"color": "rgba(234, 88, 12, 0.10)"},
                    "label": {
                        "show": True,
                        "position": "top",
                        "distance": 22,
                        "formatter": "early-warning window",
                        "color": "#ea580c",
                    },
                    "data": [[{"xAxis": max(start, 0)}, {"xAxis": end}]],
                }
            ui.echart(
                {
                    "animation": False,
                    "grid": {"left": 40, "right": 20, "top": 58, "bottom": 30},
                    "tooltip": {"trigger": "axis"},
                    "xAxis": {"type": "value", "min": 0, "max": last, "name": "hour"},
                    "yAxis": {"type": "value", "min": 0, "max": 100},
                    "series": [series],
                }
            ).classes("w-full h-72")
            if state.get("answer_key") and answer is not None:
                text = (
                    f"Answer key: sepsis onset at hour {int(answer['onset_hour'])}."
                    if int(answer["septic"]) == 1
                    else "Answer key: this patient did not develop sepsis."
                )
                ui.label(text).classes("text-sm text-orange-600")

        def _vital_chart(
            history: pd.DataFrame, t: int, column: str, title: str, unit: str, color: str
        ) -> None:
            seen = history[history["hour"] <= t]
            if column not in seen.columns:
                return
            values = seen[column].to_numpy(dtype=float)
            latest = values[np.isfinite(values)][-1] if np.isfinite(values).any() else np.nan
            bounds = demo.vital_ranges.get(column, {})
            low, high = bounds.get("low"), bounds.get("high")
            axis = vital_axis(
                values, low=low, high=high, pad_share=float(demo.vital_ranges.get("pad_share", 0.1))
            )
            y_axis: dict[str, Any] = {"type": "value", "scale": True, "splitNumber": 4}
            if axis is not None:
                y_axis.update(min=axis[0], max=axis[1])
            band: dict[str, Any] = {}
            if low is not None or high is not None:
                band = {
                    "silent": True,
                    "itemStyle": {"color": "rgba(16, 185, 129, 0.12)"},
                    "data": [
                        [
                            {"yAxis": low if low is not None else axis[0] if axis else 0},
                            {"yAxis": high if high is not None else axis[1] if axis else 0},
                        ]
                    ],
                }
            with ui.column().classes("gap-0 w-full"):
                with ui.row().classes("items-baseline gap-2"):
                    ui.label(title).classes("text-sm text-slate-500")
                    ui.label(f"{_fmt(latest)} {unit}").classes("text-base font-semibold")
                ui.echart(
                    {
                        "animation": False,
                        "grid": {"left": 44, "right": 8, "top": 10, "bottom": 24},
                        "tooltip": {"trigger": "axis"},
                        "xAxis": {"type": "value", "min": 0, "max": demo.max_hour},
                        "yAxis": y_axis,
                        "series": [
                            {
                                "type": "line",
                                "markArea": band,
                                "data": [
                                    [int(h), None if not np.isfinite(v) else round(float(v), 1)]
                                    for h, v in zip(seen["hour"], values, strict=True)
                                ],
                                "showSymbol": False,
                                "connectNulls": True,
                                "lineStyle": {"width": 2, "color": color},
                            }
                        ],
                    }
                ).classes("w-full h-44")

        def _legend() -> None:
            """What the screen's thresholds mean: the alarm line and the vitals' normal bands."""
            with ui.card().classes("rounded-2xl p-4 w-full"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("info", color="teal", size="22px")
                    ui.label("How to read this screen").classes("text-lg font-semibold")
                margin = float(demo.bands["medium_margin"])
                ui.label(
                    "Risk: 50 on the risk chart is the alarm line, the model's frozen threshold "
                    f"(score {demo.threshold:.4f}, tuned on the training hospital). Above it: "
                    f"HIGH and an alarm. Within {margin:g} below it: MEDIUM. Lower: LOW."
                ).classes("text-sm")
                ui.label(
                    "Data ends: the recorded data stops here, which is not a discharge. "
                    "The PhysioNet dataset ends every septic patient's record at most "
                    f"{float(demo.meta['early_warning']['dt_late']):g} h after onset."
                ).classes("text-sm")
                rows = [
                    (title, unit, demo.vital_ranges[column])
                    for column, title, unit, _ in VITAL_CHARTS
                    if column in demo.vital_ranges
                ]
                if not rows:
                    return
                ui.label(
                    "Vitals: the green band is the normal range. It is shown for reading only; "
                    "the model learns its own cut-offs from the data."
                ).classes("text-sm")
                with ui.grid().classes("w-full gap-x-6 gap-y-1 grid-cols-1 md:grid-cols-2 text-sm"):
                    for title, unit, bound in rows:
                        low, high = bound.get("low"), bound.get("high")
                        span = (
                            f"{low:g}–{high:g}"
                            if low is not None and high is not None
                            else f"{low:g} or more"
                            if low is not None
                            else f"{high:g} or less"
                        )
                        with ui.row().classes("w-full gap-2"):
                            ui.label(title).classes("font-medium")
                            ui.label(f"{span} {unit}")
                            ui.space()
                            ui.label(str(bound.get("source", ""))).classes("text-xs text-slate-500")

        def _labs(history: pd.DataFrame, t: int) -> None:
            with ui.card().classes("rounded-2xl p-4"):
                ui.label("Lab results").classes("text-lg font-semibold")
                ui.label("Only results that were ordered in this replay are shown").classes(
                    "text-xs text-slate-500"
                )
                for row in panel_rows(history, t=t, panels=demo.panels):
                    with ui.column().classes("gap-1 w-full py-2 border-b dark:border-slate-700"):
                        with ui.row().classes("items-center w-full"):
                            ui.label(row["panel"]).classes("font-semibold")
                            ui.space()
                            if row["last_request"] is None:
                                ui.label("never ordered").classes("text-xs text-slate-400")
                            else:
                                hour, status = row["last_request"]
                                ui.chip(
                                    f"ordered at hour {hour}: {STATUS_TEXT.get(status, status)}",
                                    color=STATUS_COLOR.get(status, "grey"),
                                ).props("dense outline")
                        for lab, value, ago in row["labs"][:4]:
                            with ui.row().classes("w-full text-sm"):
                                ui.label(friendly_name(lab))
                                ui.space()
                                ui.label(f"{value:g}").classes("font-medium tabular-nums")
                                ui.label(f"{ago} h ago").classes("text-slate-400 w-16 text-right")

        def _suggestion(now: pd.Series, policy: str, gone: bool) -> None:
            with ui.card().classes("rounded-2xl p-4 w-full"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("science", color="teal", size="22px")
                    title = "Suggested test" if policy == MODEL else "Doctors' orders"
                    ui.label(title).classes("text-lg font-semibold")
                requested = now["requested"] if isinstance(now["requested"], str) else None
                if gone:
                    ui.label("The record ends here: no more data for this patient.").classes(
                        "text-slate-500"
                    )
                    return
                if policy == DOCTORS:
                    text = (
                        f"Doctors ordered {requested.replace(',', ', ')} this hour."
                        if requested
                        else "No lab orders this hour."
                    )
                    ui.label(text).classes("text-base")
                    return
                if requested:
                    ui.label(f"Consider {requested} now").classes(
                        "text-xl font-semibold text-teal-700 dark:text-teal-400"
                    )
                else:
                    ui.label("Wait: no test is worth ordering now").classes("text-base")
                bars = voi_bars(now, lam=demo.lam, costs=demo.costs)
                ui.label(
                    "Expected benefit of each test (value of information) vs the ordering threshold"
                ).classes("text-xs text-slate-500")
                ui.echart(
                    {
                        "animation": False,
                        "grid": {"left": 80, "right": 16, "top": 8, "bottom": 36},
                        "tooltip": {"trigger": "axis"},
                        "xAxis": {
                            "type": "value",
                            "axisLabel": {"hideOverlap": True, "margin": 12},
                            "splitNumber": 3,
                        },
                        "yAxis": {
                            "type": "category",
                            "data": [b[0] for b in bars],
                            "inverse": True,
                        },
                        "series": [
                            {
                                "type": "bar",
                                "data": [
                                    {
                                        "value": None if not np.isfinite(v) else round(v, 5),
                                        "itemStyle": {
                                            "color": "#0f766e"
                                            if p == requested
                                            else ("#5eead4" if pays else "#cbd5e1")
                                        },
                                    }
                                    for p, v, _, pays in bars
                                ],
                                "markLine": {
                                    "silent": True,
                                    "symbol": "none",
                                    "data": [{"xAxis": demo.lam}],
                                    "label": {"show": False},
                                    "lineStyle": {"color": "#ef4444", "type": "dashed"},
                                },
                            }
                        ],
                    }
                ).classes("w-full h-60")
                ui.label(
                    f"Red dashed line: the ordering threshold (λ = {demo.lam:g} score points). "
                    "A test is suggested when its benefit is above it and no recent result exists. "
                    "Advisory only."
                ).classes("text-xs text-slate-500")

        def _reasons(now: pd.Series, band: str) -> None:
            with ui.card().classes("rounded-2xl p-4 w-full"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("lightbulb", color="amber", size="22px")
                    title = (
                        "Why is the risk high?"
                        if band in (HIGH, MEDIUM)
                        else "What raises the risk"
                    )
                    ui.label(title).classes("text-lg font-semibold")
                found = [
                    (now[f"reason_{i}"], now[f"reason_{i}_value"], now[f"reason_{i}_contrib"])
                    for i in range(1, 10)
                    if f"reason_{i}" in now.index and isinstance(now[f"reason_{i}"], str)
                ]
                if not found:
                    ui.label("Nothing is pushing the risk up right now.").classes("text-slate-500")
                    return
                ui.label(
                    "Number: the input's value now. Bar: how strongly it pushes the risk up "
                    "(SHAP contribution)."
                ).classes("text-xs text-slate-500")
                top = max(float(c) for _, _, c in found)
                for name, value, contrib in found:
                    with ui.column().classes("gap-0 w-full"):
                        with ui.row().classes("w-full text-sm"):
                            ui.label(friendly_name(name))
                            ui.space()
                            ui.label(_fmt(float(value), 2)).classes("font-medium tabular-nums")
                        ui.linear_progress(
                            value=float(contrib) / top if top > 0 else 0, show_value=False
                        ).props("rounded color=amber").classes("h-1.5")

        with ui.column().classes("w-full max-w-7xl mx-auto p-6 gap-4"):
            screen()
        watch(screen, ("hour", "policy", "answer_key"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="a demo folder from sepsis.demo.export")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    demo = Demo(args.folder)
    # The shared state is stored next to the demo data (under data/, gitignored), not in the repo.
    os.environ.setdefault("NICEGUI_STORAGE_PATH", str((args.folder / ".nicegui").resolve()))
    from nicegui import ui

    build(demo)
    ui.run(
        title="Sepsis Watch",
        port=args.port,
        reload=False,
        show=not args.no_browser,
        favicon="🩺",
        dark=None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
