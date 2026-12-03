"""Clinical replay metrics: lead time and agreement near onset (evaluation only; they read the
record and labels like the scorer). Hand-built patient tables, windows from the official utility
constants (dt_early -12, dt_late 3, external_spec)."""

import numpy as np
import pandas as pd
import pytest

from sepsis.labels.utility import UtilityConstants
from sepsis.replay.clinical import (
    backfill,
    clinical_metrics,
    draw_kept_shares,
    lead_time,
    main,
    onset_agreement,
)

C = UtilityConstants(
    dt_early=-12, dt_optimal=-6, dt_late=3, max_u_tp=1, min_u_fn=-2, u_fp=-0.05, u_tn=0
)


def _labels(pid: str, n: int, first_label_row: int | None) -> pd.DataFrame:
    """One patient's record keys and SepsisLabel; t_sepsis = first_label_row + 6."""
    label = np.zeros(n, dtype=int)
    if first_label_row is not None:
        label[first_label_row:] = 1
    return pd.DataFrame({"patient_id": pid, "hour": np.arange(n), "SepsisLabel": label})


def _predictions(hours: pd.DataFrame, alarms: dict[str, list[int]]) -> pd.DataFrame:
    """Every row of `hours`, alarm 1 at the listed hours."""
    out = hours[["patient_id", "hour"]].copy()
    out["score"] = 0.0
    out["alarm"] = [
        int(h in alarms.get(p, [])) for p, h in zip(out["patient_id"], out["hour"], strict=True)
    ]
    return out


# --- Lead time ------------------------------------------------------------------------------------

# Septic patients, all with t_sepsis = 20 (first label row 14), 30 rows; the alarm rows give dt:
LEAD_CASES = {
    "A_s1": [12],  # dt -8: detected, lead 8
    "A_s2": [6],  # dt -14 only: too early, not detected
    "A_s3": [],  # never alarmed
    "A_s4": [24],  # dt +4, after dt_late: not detected
    "A_s5": [23],  # dt +3 = dt_late (edge): detected, lead -3
    "A_s6": [8, 25],  # dt -12 = dt_early (edge): detected, lead 12
}


def _lead_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    septic = [_labels(pid, 30, 14) for pid in LEAD_CASES]
    healthy = [_labels("A_n1", 48, None), _labels("A_n2", 24, None)]
    hours = pd.concat([*septic, *healthy], ignore_index=True)
    alarms = {**LEAD_CASES, "A_n1": [1, 2, 40]}  # three false alarms on A_n1, none on A_n2
    return hours, _predictions(hours, alarms)


def test_lead_time_on_a_hand_worked_example() -> None:
    hours, predictions = _lead_table()
    out = lead_time(predictions, hours, C)
    # 3 of 6 septic patients detected (s1, s5, s6), leads 8, -3, 12 h.
    assert out["detected_share"] == pytest.approx(3 / 6)
    assert out["lead_h_median"] == pytest.approx(8.0)
    # Sorted leads [-3, 8, 12], linear quantiles: p25 at position 0.5, p75 at 1.5.
    assert out["lead_h_p25"] == pytest.approx(2.5)
    assert out["lead_h_p75"] == pytest.approx(10.0)
    # Only s2 alarmed before dt_early (s6's alarm at dt -12 is in the window).
    assert out["early_alarm_share"] == pytest.approx(1 / 6)


def test_false_alarms_are_counted_per_non_septic_patient_day() -> None:
    hours, predictions = _lead_table()
    # Three alarms over 48 + 24 = 72 non-septic patient-hours = 3 days.
    assert lead_time(predictions, hours, C)["false_alarms_per_patient_day"] == pytest.approx(1.0)


def test_non_septic_patients_do_not_change_the_lead_time() -> None:
    hours, predictions = _lead_table()
    septic_only = ~predictions["patient_id"].isin(["A_n1", "A_n2"])
    with_healthy = lead_time(predictions, hours, C)
    without = lead_time(predictions[septic_only], hours, C)
    for key in ("detected_share", "lead_h_median", "lead_h_p25", "early_alarm_share"):
        assert with_healthy[key] == without[key]
    assert without["false_alarms_per_patient_day"] is None  # no non-septic patient-day


def test_only_patients_in_the_predictions_count() -> None:
    hours, predictions = _lead_table()
    out = lead_time(predictions[predictions["patient_id"] == "A_s1"], hours, C)
    assert out["detected_share"] == 1.0 and out["lead_h_median"] == 8.0


def test_lead_time_without_a_detection_is_none() -> None:
    hours, predictions = _lead_table()
    out = lead_time(predictions[predictions["patient_id"] == "A_s3"], hours, C)
    assert out["detected_share"] == 0.0
    assert out["lead_h_median"] is None and out["lead_h_p25"] is None
    assert out["lead_h_p75"] is None


def test_lead_time_counts_rows_not_iculos() -> None:
    hours, predictions = _lead_table()
    hours = hours.assign(ICULOS=hours["hour"] + 100)
    assert lead_time(predictions, hours, C)["lead_h_median"] == pytest.approx(8.0)


# --- Agreement near onset -------------------------------------------------------------------------

PANELS = {
    "reveal_delay_rows": 1,
    "panels": {
        "LACTATE": {"labs": ["Lactate"], "lookback_rows": 12},
        "CBC": {"labs": ["WBC", "Platelets"], "lookback_rows": 24},
        "COAG": {"labs": ["PTT"], "lookback_rows": 24},  # never recorded
    },
}
LABS = ["Lactate", "WBC", "Platelets", "PTT"]


def _record() -> pd.DataFrame:
    # A_s1: t_sepsis 20 (first label row 14), 30 rows, onset window rows 8 ... 23.
    # A_s2: t_sepsis 10 (first label row 4), 12 rows, window rows -2 ... 13 -> 0 ... 11.
    # A_n1: never septic, ignored.
    hours = pd.concat(
        [_labels("A_s1", 30, 14), _labels("A_s2", 12, 4), _labels("A_n1", 30, None)],
        ignore_index=True,
    )
    for lab in LABS:
        hours[lab] = np.nan

    def put(pid: str, hour: int, lab: str) -> None:
        hours.loc[(hours["patient_id"] == pid) & (hours["hour"] == hour), lab] = 1.0

    put("A_s1", 8, "Lactate")  # at the window's first row: clinician LACTATE
    put("A_s1", 7, "WBC")  # one row before the window: not counted
    put("A_s1", 24, "Platelets")  # one row after the window: not counted
    put("A_s2", 11, "Platelets")  # clinician CBC
    put("A_n1", 10, "Lactate")  # non-septic: ignored
    return hours


def _requests(rows: list[tuple[str, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(pid, hour, panel, "unavailable", 0) for pid, hour, panel in rows],
        columns=["patient_id", "hour", "panel", "status", "n_values"],
    )


REQUESTS = _requests(
    [
        ("A_s1", 23, "LACTATE"),  # at the window's last row (any status counts): both
        ("A_s1", 10, "CBC"),  # policy only
        ("A_s1", 24, "COAG"),  # one row after the window: not counted
        ("A_s2", 0, "LACTATE"),  # A_s2 window starts before its stay: inside
        ("A_n1", 10, "LACTATE"),  # non-septic: ignored
    ]
)


def test_agreement_on_a_hand_worked_example() -> None:
    requests = REQUESTS[~(REQUESTS["patient_id"] == "A_s2")]
    out = onset_agreement(requests, _record(), PANELS, C)
    # LACTATE: clinician s1, policy s1 -> both s1.
    assert out["onset_LACTATE_clinician_share"] == pytest.approx(1 / 2)
    assert out["onset_LACTATE_policy_share"] == pytest.approx(1 / 2)
    assert out["onset_LACTATE_both_share"] == pytest.approx(1 / 2)
    assert out["onset_LACTATE_recall"] == pytest.approx(1.0)
    # CBC: clinician s2 only, policy s1 only -> no agreement.
    assert out["onset_CBC_clinician_share"] == pytest.approx(1 / 2)
    assert out["onset_CBC_policy_share"] == pytest.approx(1 / 2)
    assert out["onset_CBC_both_share"] == 0.0
    assert out["onset_CBC_recall"] == 0.0
    # ANY: clinician s1 and s2, policy s1 -> recall 1 / 2.
    assert out["onset_ANY_clinician_share"] == pytest.approx(1.0)
    assert out["onset_ANY_policy_share"] == pytest.approx(1 / 2)
    assert out["onset_ANY_both_share"] == pytest.approx(1 / 2)
    assert out["onset_ANY_recall"] == pytest.approx(1 / 2)


def test_recall_is_none_when_clinicians_never_ordered_the_panel() -> None:
    out = onset_agreement(REQUESTS, _record(), PANELS, C)
    assert out["onset_COAG_clinician_share"] == 0.0
    assert out["onset_COAG_policy_share"] == 0.0  # its one request is after the window
    assert out["onset_COAG_recall"] is None


def test_window_edges_are_inclusive_and_rows_before_the_stay_do_not_count() -> None:
    # A_s2's window starts at dt_early = row -2; its request at row 0 is inside.
    out = onset_agreement(REQUESTS, _record(), PANELS, C)
    assert out["onset_LACTATE_policy_share"] == pytest.approx(1.0)
    assert out["onset_LACTATE_both_share"] == pytest.approx(1 / 2)
    assert out["onset_LACTATE_recall"] == pytest.approx(1.0)


def test_every_panel_and_any_is_reported() -> None:
    out = onset_agreement(REQUESTS, _record(), PANELS, C)
    stats = ("clinician_share", "policy_share", "both_share", "recall")
    assert set(out) == {f"onset_{p}_{s}" for p in ["LACTATE", "CBC", "COAG", "ANY"] for s in stats}


def test_without_requests_only_the_clinician_side_is_reported() -> None:
    out = onset_agreement(None, _record(), PANELS, C)
    assert out["onset_LACTATE_clinician_share"] == pytest.approx(1 / 2)
    for panel in ("LACTATE", "CBC", "COAG", "ANY"):
        for stat in ("policy_share", "both_share", "recall"):
            assert out[f"onset_{panel}_{stat}"] is None


def test_no_requests_at_all_is_zero_agreement() -> None:
    out = onset_agreement(REQUESTS.iloc[0:0], _record(), PANELS, C)
    assert out["onset_ANY_policy_share"] == 0.0 and out["onset_ANY_recall"] == 0.0


def test_without_septic_patients_every_share_is_none() -> None:
    record = _record()
    out = onset_agreement(REQUESTS, record[record["patient_id"] == "A_n1"], PANELS, C)
    assert all(value is None for value in out.values())


# --- Draws kept (M6-3, ADR-0012): the share of the clinicians' draws a policy requested -----------

KEPT = _requests(
    [
        ("A_s1", 8, "LACTATE"),  # a draw (Lactate at 8), A_s1's first LACTATE draw: kept
        ("A_s1", 9, "LACTATE"),  # no draw at 9: not a kept draw
        ("A_s1", 24, "CBC"),  # A_s1's second CBC draw (its first, WBC at 7, is dropped)
        ("A_s2", 11, "CBC"),  # A_s2's only CBC draw: kept
        ("A_n1", 10, "CBC"),  # A_n1 drew LACTATE at 10, not CBC: its draw is dropped
    ]
)


def test_draw_kept_shares_on_a_hand_worked_example() -> None:
    # Draws: LACTATE (A_s1, 8), (A_n1, 10); CBC (A_s1, 7), (A_s1, 24), (A_s2, 11); COAG none.
    out = draw_kept_shares(KEPT, _record(), PANELS)
    assert out["draw_kept_share_LACTATE"] == pytest.approx(1 / 2)
    assert out["first_draw_kept_share_LACTATE"] == pytest.approx(1 / 2)
    assert out["draw_kept_share_CBC"] == pytest.approx(2 / 3)
    assert out["first_draw_kept_share_CBC"] == pytest.approx(1 / 2)  # (A_s1, 7) no, (A_s2, 11) yes
    assert out["draw_kept_share_COAG"] is None and out["first_draw_kept_share_COAG"] is None
    assert set(out) == {
        f"{stat}_{p}"
        for p in PANELS["panels"]
        for stat in ("draw_kept_share", "first_draw_kept_share")
    }


def test_without_requests_no_draw_is_kept_and_without_a_log_none() -> None:
    zero = draw_kept_shares(KEPT.iloc[0:0], _record(), PANELS)
    assert zero["draw_kept_share_CBC"] == 0.0 and zero["first_draw_kept_share_LACTATE"] == 0.0
    assert all(value is None for value in draw_kept_shares(None, _record(), PANELS).values())


def test_the_clinical_metrics_carry_the_draw_kept_shares() -> None:
    record = _record()
    predictions = _predictions(record, {})
    out = clinical_metrics(predictions, KEPT, record, PANELS, C)
    assert out["draw_kept_share_CBC"] == pytest.approx(2 / 3)


# --- Backfill CLI (reads finished run folders, writes nothing) ------------------------------------


def _run_folder(root, record: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """A finished replay run: A_to_B scores the B patients, mix both hospitals; B_to_A as an
    experiment run (out-of-fold rows, `kind`, no `alarm`: the frozen threshold applies)."""
    run = root / "experiments" / "runs" / "r-toy"
    alarms = {"B_s1": [12], "A_s1": [6, 23], "A_n1": [3]}
    for setup, ids in (("A_to_B", ["B_s1"]), ("mix", ["A_s1", "A_n1", "B_s1"])):
        (run / setup).mkdir(parents=True)
        hours = record[record["patient_id"].isin(ids)]
        _predictions(hours, alarms).to_parquet(run / setup / "predictions.parquet", index=False)
        REQUESTS.to_parquet(run / setup / "requests.parquet", index=False)
    (run / "B_to_A").mkdir()
    hours = record[record["patient_id"].isin(["A_s1", "A_n1"])]
    scored = _predictions(hours, alarms).drop(columns="alarm")
    scored["score"] = scored["patient_id"].map({"A_s1": 0.5, "A_n1": 0.1}).astype(float)
    scored["kind"], scored["outer_fold"] = "scored", None
    oof = scored.assign(kind="oof", score=9.0)  # never scored: out-of-fold training rows
    pd.concat([scored, oof]).to_parquet(run / "B_to_A" / "predictions.parquet", index=False)
    (run / "B_to_A" / "thresholds.json").write_text('[{"outer_fold": null, "threshold": 0.3}]')
    split = pd.DataFrame(
        {"patient_id": ["A_s1", "A_n1", "B_s1"], "hospital": ["A", "A", "B"], "fold": [0, 1, 2]}
    )
    return "r-toy", split


def _toy_record() -> pd.DataFrame:
    record = pd.concat(
        [_labels("A_s1", 30, 14), _labels("A_n1", 24, None), _labels("B_s1", 30, 14)],
        ignore_index=True,
    )
    for lab in LABS:
        record[lab] = np.nan
    record.loc[(record["patient_id"] == "A_s1") & (record["hour"] == 9), "Lactate"] = 1.0
    return record


def test_backfill_reads_a_run_folder_per_setup_and_hospital(tmp_path) -> None:
    record = _toy_record()
    run_id, split = _run_folder(tmp_path, record)
    out = backfill(tmp_path / "experiments" / "runs" / run_id, record, split, PANELS, C)
    assert list(out) == ["A_to_B", "B_to_A", "mix_A", "mix_B"]
    # A_to_B: B_s1 alarmed at dt -8.
    assert out["A_to_B"]["lead_h_median"] == 8.0
    # B_to_A: only the scored rows count; A_s1 has score 0.5 > 0.3 at every row, so its first
    # alarm in reach is at dt -12; A_n1 (0.1) never alarms.
    assert out["B_to_A"]["lead_h_median"] == 12.0
    assert out["B_to_A"]["lead_false_alarms_per_patient_day"] == 0.0
    assert out["B_to_A"]["onset_ANY_policy_share"] is None  # an experiment run has no requests
    # mix, scored apart: A has A_s1 (alarm dt -14, then dt +3) and A_n1; B has B_s1.
    assert out["mix_A"]["lead_h_median"] == -3.0 and out["mix_A"]["lead_early_alarm_share"] == 1.0
    assert out["mix_A"]["lead_false_alarms_per_patient_day"] == 1.0
    assert out["mix_A"]["onset_LACTATE_recall"] == 1.0  # A_s1: Lactate at 9, requested at 23
    assert out["mix_B"]["lead_h_median"] == 8.0
    assert out["mix_B"]["onset_ANY_clinician_share"] == 0.0
    # Draws kept: A_s1's Lactate at 9 is its only draw, never requested at 9.
    assert out["mix_A"]["draw_kept_share_LACTATE"] == 0.0
    assert out["B_to_A"]["draw_kept_share_LACTATE"] is None  # an experiment run has no requests


def test_the_backfill_cli_prints_and_writes_nothing(tmp_path, capsys) -> None:
    record = _toy_record()
    run_id, split = _run_folder(tmp_path, record)
    before = sorted(p for p in tmp_path.rglob("*"))
    assert main([run_id], root=tmp_path, load=lambda: (record, split)) == 0
    assert sorted(p for p in tmp_path.rglob("*")) == before
    printed = capsys.readouterr().out
    assert run_id in printed and "lead_h_median" in printed and "mix_B" in printed


def test_the_backfill_cli_refuses_a_missing_run(tmp_path) -> None:
    record = _toy_record()
    with pytest.raises(FileNotFoundError, match="r-missing"):
        main(["r-missing"], root=tmp_path, load=lambda: (record, pd.DataFrame()))
