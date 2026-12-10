"""Skip safety of the reduction policies (M9-1, ADR-0014 §4): critical results missed and
guideline-protected skips. Evaluation only: they read the record and the replay's requests and
alarms, never feed a policy. Hand-built records; every expected value is worked by hand below."""

import json

import numpy as np
import pandas as pd
import pytest

from sepsis.config import FEATURES_CONFIG, load_yaml
from sepsis.data.columns import LABS
from sepsis.data.panels import PANELS_CONFIG
from sepsis.guideline.never_skip import NEVER_SKIP_RULES, load_never_skip_rules
from sepsis.labels.utility import UtilityConstants
from sepsis.replay.clinical import (
    STABILITY_CONFIG,
    SkipSafety,
    backfill,
    clinical_metrics,
    main,
    shown_at_draws,
    skip_safety,
    skipped_draws,
)

PANELS = load_yaml(PANELS_CONFIG)
SAFETY = SkipSafety(
    sofa=load_yaml(FEATURES_CONFIG)["thresholds"]["sofa"],
    critical=load_yaml(STABILITY_CONFIG)["critical"],
    rules=load_never_skip_rules(NEVER_SKIP_RULES),
)
C = UtilityConstants(
    dt_early=-12, dt_optimal=-6, dt_late=3, max_u_tp=1, min_u_fn=-2, u_fp=-0.05, u_tn=0
)


def _record(pid: str = "P1", n: int = 10, values: dict | None = None) -> pd.DataFrame:
    table = pd.DataFrame({"patient_id": pid, "hour": np.arange(n), "SepsisLabel": 0})
    for lab in LABS:
        table[lab] = np.nan
    for (lab, row), value in (values or {}).items():
        table.loc[row, lab] = value
    return table


# P1, reveal delay 1. Draws (the record has a value of the panel at the row):
#   row 1 LACTATE (1.5), row 2 CHEM (Creatinine 1.0), row 3 CBC (Platelets 200),
#   row 4 LACTATE (3.0), row 5 CHEM (Creatinine 2.5), row 6 LACTATE (4.5), row 7 CHEM (2.6).
# Requested (kept): LACTATE at 1, CHEM at 2, LACTATE at 4. Skipped: 3 CBC, 5 CHEM, 6 LACTATE,
# 7 CHEM. The first alarm is at row 4.
VALUES = {
    ("Lactate", 1): 1.5,
    ("Creatinine", 2): 1.0,
    ("Platelets", 3): 200.0,
    ("Lactate", 4): 3.0,
    ("Creatinine", 5): 2.5,
    ("Lactate", 6): 4.5,
    ("Creatinine", 7): 2.6,
}
REQUESTS = pd.DataFrame(
    {
        "patient_id": "P1",
        "hour": [1, 2, 4],
        "panel": ["LACTATE", "CHEM", "LACTATE"],
        "status": ["revealed", "revealed", "revealed"],
        "n_values": [1, 1, 1],
    }
)


def _alarms(record: pd.DataFrame, first: int | None) -> pd.DataFrame:
    out = record[["patient_id", "hour"]].assign(score=0.0)
    return out.assign(alarm=(first is not None) & (out["hour"] >= (first or 0))).astype(
        {"alarm": int}
    )


def test_the_skipped_draws_are_the_draws_without_a_request_at_their_row() -> None:
    out = skipped_draws(REQUESTS, _record(values=VALUES), PANELS)
    assert list(out.itertuples(index=False, name=None)) == [
        ("P1", 3, "CBC"),
        ("P1", 5, "CHEM"),
        ("P1", 6, "LACTATE"),
        ("P1", 7, "CHEM"),
    ]


def test_the_shown_values_are_the_replays_view_not_the_record() -> None:
    record = _record(values=VALUES)
    draws = skipped_draws(REQUESTS, record, PANELS)
    shown = shown_at_draws(draws, REQUESTS, record, PANELS, ["Creatinine", "Lactate", "Platelets"])
    by_row = shown.set_index("hour")
    # Row 5: the Lactate requested at 4 is shown from 5; Creatinine 1.0 from row 2.
    assert by_row.loc[5, "Lactate"] == 3.0 and by_row.loc[5, "Lactate_row"] == 4
    assert by_row.loc[5, "Creatinine"] == 1.0 and by_row.loc[5, "Creatinine_row"] == 2
    # Row 7: the skipped Creatinine of row 5 was never shown, so the view still shows 1.0.
    assert by_row.loc[7, "Creatinine"] == 1.0 and by_row.loc[7, "Creatinine_row"] == 2
    # Row 3: no Platelets shown (only skipped draws of CBC exist).
    assert np.isnan(by_row.loc[3, "Platelets"]) and np.isnan(by_row.loc[3, "Platelets_row"])


def test_a_value_requested_at_t_is_not_shown_at_t() -> None:
    record = _record(values={("Lactate", 2): 3.0, ("Lactate", 3): 5.0, ("Creatinine", 2): 1.0})
    requests = REQUESTS.iloc[:0]
    draws = skipped_draws(requests, record, PANELS)  # everything skipped
    kept = pd.DataFrame(
        {"patient_id": ["P1"], "hour": [2], "panel": ["LACTATE"], "status": ["revealed"]}
    )
    shown = shown_at_draws(draws, kept, record, PANELS, ["Lactate"]).set_index(["hour", "panel"])
    assert np.isnan(shown.loc[(2, "LACTATE"), "Lactate"])  # requested at 2: visible from 3
    assert shown.loc[(3, "LACTATE"), "Lactate"] == 3.0


def test_critical_missed_and_guideline_protected_on_a_hand_worked_record() -> None:
    record = _record(values=VALUES)
    out = skip_safety(_alarms(record, 4), REQUESTS, record, PANELS, SAFETY)
    # Row 3 CBC: Platelets 200 scores 0, nothing shown (0): not critical; no rule fires.
    # Row 5 CHEM: Creatinine 2.5 scores 2 vs shown 1.0 (0): critical; shown Creatinine scores 0,
    #   so the CHEM rule does not fire.
    # Row 6 LACTATE: recorded 4.5 >= 4: critical. Alarm on since row 4 (2 rows ago, in 0..3) and
    #   shown Lactate 3.0 > 2 recorded 2 rows ago (in 2..4): protected.
    # Row 7 CHEM: Creatinine 2.6 scores 2 vs shown 1.0 (the skipped 2.5 was never shown): critical.
    assert out["skipped_draws"] == 4
    assert out["skipped_draw_share"] == pytest.approx(4 / 7)
    assert out["skipped_draw_row_share"] == pytest.approx(4 / 7)  # one panel per draw row here
    assert out["critical_missed_share"] == pytest.approx(3 / 4)
    assert out["guideline_protected_skip_share"] == pytest.approx(1 / 4)


def test_a_draw_row_counts_as_skipped_only_when_none_of_its_panels_was_requested() -> None:
    # Row 2 draws LACTATE and CHEM, row 3 CBC. CHEM kept at 2, LACTATE skipped there; CBC skipped.
    record = _record(values={("Lactate", 2): 1.0, ("Creatinine", 2): 1.0, ("WBC", 3): 9.0})
    kept = REQUESTS[REQUESTS["hour"] == 2]
    out = skip_safety(_alarms(record, None), kept, record, PANELS, SAFETY)
    assert out["skipped_draws"] == 2 and out["skipped_draw_share"] == pytest.approx(2 / 3)
    assert out["skipped_draw_row_share"] == pytest.approx(1 / 2)


def test_a_sofa_rule_protects_its_panel_when_the_shown_value_scored_a_point() -> None:
    # Creatinine 1.3 (renal 1 point) kept at 2; the CHEM draw at 5 (1.3 again) is skipped.
    record = _record(values={("Creatinine", 2): 1.3, ("Creatinine", 5): 1.3})
    kept = REQUESTS[REQUESTS["hour"] == 2]
    out = skip_safety(_alarms(record, None), kept, record, PANELS, SAFETY)
    assert out["skipped_draws"] == 1
    assert out["guideline_protected_skip_share"] == 1.0
    assert out["critical_missed_share"] == 0.0  # 1 point recorded vs 1 point shown: no rise


def test_lactate_just_below_four_is_not_critical_and_four_is() -> None:
    for value, critical in ((3.99, 0.0), (4.0, 1.0)):
        record = _record(values={("Lactate", 3): value})
        out = skip_safety(_alarms(record, None), REQUESTS.iloc[:0], record, PANELS, SAFETY)
        assert out["critical_missed_share"] == critical
        assert out["guideline_protected_skip_share"] == 0.0  # no alarm, nothing shown


def test_no_skipped_draw_gives_none_shares() -> None:
    record = _record(values={("Lactate", 1): 1.5})
    kept = REQUESTS[REQUESTS["hour"] == 1]
    out = skip_safety(_alarms(record, 0), kept, record, PANELS, SAFETY)
    assert out["skipped_draws"] == 0 and out["skipped_draw_share"] == 0.0
    assert out["critical_missed_share"] is None and out["guideline_protected_skip_share"] is None


def test_the_clinical_metrics_carry_the_skip_safety_only_when_asked() -> None:
    record = _record(values=VALUES)
    predictions = _alarms(record, 4)
    plain = clinical_metrics(predictions, REQUESTS, record, PANELS, C)
    assert "critical_missed_share" not in plain
    full = clinical_metrics(predictions, REQUESTS, record, PANELS, C, safety=SAFETY)
    assert full["critical_missed_share"] == pytest.approx(3 / 4)


def _reduction_run(root, policy: str | None) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    record = _record(values=VALUES)
    run = root / "experiments" / "runs" / "r-rnd-t"
    (run / "A_to_B").mkdir(parents=True)
    _alarms(record, 4).to_parquet(run / "A_to_B" / "predictions.parquet", index=False)
    REQUESTS.to_parquet(run / "A_to_B" / "requests.parquet", index=False)
    if policy is not None:
        (run / "meta.json").write_text(json.dumps({"id": "r-rnd-t", "policy": policy}))
    split = pd.DataFrame({"patient_id": ["P1"], "hospital": ["B"], "fold": [0]})
    return "r-rnd-t", record, split


def test_backfill_adds_the_skip_safety_to_reduction_runs_only(tmp_path) -> None:
    run_id, record, split = _reduction_run(tmp_path, "RANDOM_DROP")
    folder = tmp_path / "experiments" / "runs" / run_id
    out = backfill(folder, record, split, PANELS, C, safety=SAFETY)
    assert out["A_to_B"]["critical_missed_share"] == pytest.approx(3 / 4)
    assert out["A_to_B"]["guideline_protected_skip_share"] == pytest.approx(1 / 4)
    (folder / "meta.json").write_text(json.dumps({"id": run_id, "policy": "ALL"}))
    assert (
        "critical_missed_share"
        not in backfill(folder, record, split, PANELS, C, safety=SAFETY)["A_to_B"]
    )


def test_the_cli_prints_the_skip_safety_of_a_finished_reduction_run_and_writes_nothing(
    tmp_path, capsys
) -> None:
    run_id, record, split = _reduction_run(tmp_path, "REDUCE")
    before = sorted(tmp_path.rglob("*"))
    assert main([run_id], root=tmp_path, load=lambda: (record, split)) == 0
    assert sorted(tmp_path.rglob("*")) == before
    printed = capsys.readouterr().out
    assert "critical_missed_share" in printed and "guideline_protected_skip_share" in printed
