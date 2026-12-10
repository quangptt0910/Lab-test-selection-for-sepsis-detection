"""Secondary operating points of the final evaluation (M8-1 slice 4): alert persistence ("x of the
last w rows alarmed") and a fixed score trigger. Hand-worked tables only; no real patient data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from eval_toy import hours, in_best_window, predictions

from sepsis.config import load_yaml
from sepsis.eval.bootstrap import bootstrap_measures, measure_parts
from sepsis.eval.operating_points import (
    check_news_trigger_model,
    fixed_trigger_alarms,
    main,
    persistence_report,
    persistent_alerts,
    validate_operating_points,
)
from sepsis.eval.scorer import score
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants

C = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))
IDENTITY = (0.0, 1.0)
PERSISTENCE = {"alarms": 3, "window_rows": 5}


def _alarms(rows: dict[str, list[int]]) -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame({"patient_id": pid, "hour": range(len(a)), "score": 0.0, "alarm": a})
            for pid, a in rows.items()
        ],
        ignore_index=True,
    )


# --- Alert persistence ----------------------------------------------------------------------------


def test_an_alert_needs_three_alarms_among_the_last_five_rows() -> None:
    table = _alarms({"P": [1, 1, 1, 0, 0, 1, 1, 0, 1]})
    # Row 2: rows 0..2 hold 3 alarms. Row 5: rows 1..5 -> 1,1,0,0,1. Row 7: rows 3..7 ->
    # 0,0,1,1,0 = 2. Row 8: rows 4..8 -> 0,1,1,0,1 = 3.
    alerts = persistent_alerts(table, **PERSISTENCE)
    assert alerts.tolist() == [0, 0, 1, 1, 1, 1, 1, 0, 1]


def test_the_stay_start_counts_only_the_rows_that_exist() -> None:
    # Fewer than 3 rows can never hold 3 alarms; the window is not padded.
    table = _alarms({"P": [1, 1], "Q": [1, 1, 1]})
    assert persistent_alerts(table, **PERSISTENCE).tolist() == [0, 0, 0, 0, 1]


def test_a_window_never_reaches_into_another_patient_and_keeps_the_input_order() -> None:
    # P ends with 2 alarms; Q's first row is an alarm: across patients it would be 3 of 5.
    table = _alarms({"P": [0, 1, 1], "Q": [1, 0, 0]})
    shuffled = table.iloc[[5, 0, 3, 2, 4, 1]]
    alerts = persistent_alerts(shuffled, **PERSISTENCE)
    assert list(alerts.index) == list(shuffled.index)
    assert alerts.tolist() == [0, 0, 0, 0, 0, 0]


def test_one_alarm_in_one_row_is_the_alarm_itself() -> None:
    table = _alarms({"P": [0, 1, 0, 1]})
    assert persistent_alerts(table, alarms=1, window_rows=1).tolist() == [0, 1, 0, 1]


@pytest.mark.parametrize(
    "settings",
    [
        {"alarms": 0, "window_rows": 5},
        {"alarms": 6, "window_rows": 5},
        {"alarms": 3, "window_rows": 2.5},
        {"alarms": True, "window_rows": 5},
    ],
)
def test_bad_persistence_settings_are_refused(settings) -> None:
    with pytest.raises(ValueError):
        persistent_alerts(_alarms({"P": [1]}), **settings)


# --- Fixed trigger --------------------------------------------------------------------------------


def test_a_fixed_trigger_alarms_at_or_above_its_score() -> None:
    table = _alarms({"P": [0, 0, 0, 0]}).assign(score=[3.0, 4.0, 5.0, 6.0])
    # NEWS2's clinical trigger is "score >= 5"; the tuned alarm is "score > threshold" strictly.
    assert fixed_trigger_alarms(table, at_least=5).tolist() == [0, 0, 1, 1]


# --- The secondary operating point in the bootstrap -----------------------------------------------

SETTINGS = {
    "resamples": 40,
    "level": 0.9,
    "seed": 0,
    "measures": ["utility", "auroc", "patient_sensitivity", "patient_ppv"],
    "paired": ["utility"],
    "reliability_bins": 2,
    "ici_lowess": {"frac": 0.75, "delta": 0.0, "it": 0},
}


def _run():
    table = hours()
    rng = np.random.default_rng(3)
    raw = np.where(in_best_window(table), 0.6, 0.2) + rng.normal(0, 0.3, len(table))
    preds = predictions(table, raw, (raw > 0.4).astype(int))
    return table, preds


def test_a_secondary_operating_point_is_scored_on_the_same_draws() -> None:
    table, preds = _run()
    alerts = preds.assign(alarm=persistent_alerts(preds, **PERSISTENCE).to_numpy())
    primary = measure_parts(table, preds, C, IDENTITY)
    secondary = measure_parts(table, alerts, C, IDENTITY)
    out = bootstrap_measures(primary, SETTINGS, secondary={"persistence": secondary})
    alone = bootstrap_measures(secondary, SETTINGS)
    second = out["secondary"]["persistence"]
    # Alarm measures only (the ranking and calibration ones do not depend on the alarm); the same
    # seed and patients give the same draws, so the CIs equal the secondary run's own.
    assert set(second["ci"]) == {"utility", "patient_sensitivity", "patient_ppv"}
    for name, m in second["ci"].items():
        assert m == alone["ci"][name], name
    assert second["nne"] == alone["nne"]
    assert second["ci"]["utility"]["estimate"] == pytest.approx(score(table, alerts).utility)
    assert {"hour_sensitivity", "lead_h_median"} <= set(second["point"])
    # The primary results are unchanged by the secondary point.
    assert out["ci"] == bootstrap_measures(primary, SETTINGS)["ci"]


def test_a_secondary_operating_point_needs_the_same_patients() -> None:
    table, preds = _run()
    primary = measure_parts(table, preds, C, IDENTITY)
    fewer = hours(["A_s", "A_n"])
    other = measure_parts(fewer, predictions(fewer, 0.0, 0), C, IDENTITY)
    with pytest.raises(ValueError, match="same patients"):
        bootstrap_measures(primary, SETTINGS, secondary={"persistence": other})


# --- Settings and the dev report ------------------------------------------------------------------


def test_operating_point_settings_are_checked() -> None:
    good = {
        "persistence": dict(PERSISTENCE),
        "news_trigger": {"run": "final-news", "score_at_least": 5},
    }
    assert validate_operating_points(good, run_ids={"final-news"}) == good
    with pytest.raises(ValueError, match="final-news"):
        validate_operating_points(good, run_ids={"final-b0"})
    with pytest.raises(ValueError, match="unknown"):
        validate_operating_points({**good, "extra": 1}, run_ids={"final-news"})
    with pytest.raises(ValueError, match="persistence"):
        validate_operating_points(
            {**good, "persistence": {"alarms": 6, "window_rows": 5}}, run_ids={"final-news"}
        )


def _dev_run(tmp_path: Path, meta: dict | None = None) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """A dev run folder with A_to_B scored predictions of the toy patients (and out-of-fold rows
    that the report must leave out)."""
    table, preds = _run()
    split = pd.DataFrame(
        {
            "patient_id": ["A_s", "A_n", "B_s", "B_n"],
            "hospital": ["A", "A", "B", "B"],
            "split": "dev",
        }
    )
    run = tmp_path / "experiments" / "runs" / "toy-1"
    (run / "A_to_B").mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps(meta or {"id": "toy-1"}), encoding="utf-8")
    scored = preds.assign(kind="scored")
    oof = preds.assign(kind="oof", alarm=1)  # every alarm on: would change the alerts if read
    pd.concat([scored, oof], ignore_index=True).to_parquet(run / "A_to_B" / "predictions.parquet")
    return run, table, split


def test_the_persistence_report_refuses_runs_it_cannot_vouch_for(tmp_path) -> None:
    run, table, split = _dev_run(tmp_path)
    # A scored patient that is not a dev patient of the split (here: marked test).
    locked = split.assign(split=["dev", "test", "dev", "dev"])
    with pytest.raises(ValueError, match="dev"):
        persistence_report(run, table, locked, C, PERSISTENCE)
    # A scored patient missing from the split.
    with pytest.raises(ValueError, match="dev"):
        persistence_report(run, table, split[split["patient_id"] != "A_s"], C, PERSISTENCE)
    # No meta.json: not a finished run folder.
    (run / "meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="meta.json"):
        persistence_report(run, table, split, C, PERSISTENCE)
    # A final run.
    final, _, _ = _dev_run(tmp_path / "final", meta={"id": "final-x", "eval": "test"})
    with pytest.raises(ValueError, match="final"):
        persistence_report(final, table, split, C, PERSISTENCE)


def test_the_news_trigger_names_a_news_score_run() -> None:
    check_news_trigger_model("news_score", "final-news")
    with pytest.raises(ValueError, match="news_score"):
        check_news_trigger_model("rule_score", "final-b0")


def test_scored_alarms_is_public() -> None:
    import sepsis.replay.clinical as clinical

    assert callable(clinical.scored_alarms) and not hasattr(clinical, "_scored_alarms")


def test_the_persistence_report_scores_alarms_and_alerts_with_the_official_scorer(tmp_path) -> None:
    run, table, split = _dev_run(tmp_path)
    _, preds = _run()
    report = persistence_report(run, table, split, C, PERSISTENCE)
    assert set(report) == {"A_to_B"}
    alerts = preds.assign(alarm=persistent_alerts(preds, **PERSISTENCE).to_numpy())
    assert report["A_to_B"]["alarm"]["utility"] == pytest.approx(score(table, preds).utility)
    assert report["A_to_B"]["persistence"]["utility"] == pytest.approx(score(table, alerts).utility)
    assert report["A_to_B"]["persistence"]["patient_sensitivity"] is not None


def test_the_persistence_cli_prints_and_writes_nothing(tmp_path, capsys) -> None:
    run, table, split = _dev_run(tmp_path)
    config = tmp_path / "final_eval.yaml"
    config.write_text(
        json.dumps({"operating_points": {"persistence": PERSISTENCE}}), encoding="utf-8"
    )
    before = sorted(p.as_posix() for p in tmp_path.rglob("*"))
    assert main(["toy-1", "--config", str(config)], root=tmp_path, load=lambda: (table, split)) == 0
    assert "persistence" in capsys.readouterr().out
    assert sorted(p.as_posix() for p in tmp_path.rglob("*")) == before
