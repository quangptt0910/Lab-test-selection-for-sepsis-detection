"""Bootstrap measures of the final evaluation (M8-1, owner-approved addition): per-patient parts,
each CI measure a pure function of parts + draw counts, the frozen Platt map, and one driver.
Hand-worked examples, and the official scorer as the spec for AUPRC. No real patient data."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from eval_toy import hours, in_best_window, predictions

from sepsis.config import load_yaml
from sepsis.data.panels import PANELS_CONFIG
from sepsis.eval.bootstrap import (
    CI_MEASURES,
    PAIRED_MEASURES,
    PlattFitError,
    as_recorded_labs_per_patient_day,
    auroc,
    bootstrap_measures,
    brier,
    calibration_errors,
    calibration_intercept,
    calibration_slope,
    false_alarm_hours_per_patient_day,
    finite_interval,
    fit_platt,
    ici_points,
    lead_time_points,
    lowess_well_posed,
    measure_parts,
    patient_ppv,
    patient_sensitivity,
    patient_specificity,
    platt_from_oof,
    reliability_curve,
    scaled_brier,
    utility,
    validate_bootstrap_settings,
    weighted_auprc,
)
from sepsis.eval.measures import PatientParts
from sepsis.eval.scorer import score
from sepsis.eval.threshold import ThresholdLeakError
from sepsis.labels.utility import LABELS_CONFIG, UtilityConstants

C = UtilityConstants.from_config(load_yaml(LABELS_CONFIG))  # dt_early -12, dt_late 3
IDENTITY = (0.0, 1.0)  # Platt map a + b * score = score


def _table(rows: dict[str, tuple[list[int], list[int], list[float]]]):
    """Labels and predictions from {patient: (SepsisLabel, alarm, score) per hour}."""
    labels, preds = [], []
    for pid, (label, alarm, raw) in rows.items():
        keys = {"patient_id": pid, "hour": range(len(label))}
        labels.append(pd.DataFrame({**keys, "SepsisLabel": label}))
        preds.append(pd.DataFrame({**keys, "score": np.asarray(raw, float), "alarm": alarm}))
    return pd.concat(labels, ignore_index=True), pd.concat(preds, ignore_index=True)


def _flat(n: int, label: list[int] | None = None, alarm_at=(), value: float = 0.0):
    label = [0] * n if label is None else label
    return label, [int(h in alarm_at) for h in range(n)], [value] * n


def _septic(n: int, first: int, alarm_at=()):
    return _flat(n, [0] * first + [1] * (n - first), alarm_at)


ONES = lambda parts: np.ones((1, len(parts.patients.patient_id)), dtype=int)  # noqa: E731


# --- Patient-level measures ----------------------------------------------------------------------


def _patients():
    # S1: t_sepsis 6, alarm at row 3 (dt -3): detected. S2: t_sepsis 6, no alarm.
    # S3: t_sepsis 22, its only alarm at row 5 (dt -17 < dt_early): alarmed, not detected.
    # N1: 48 hours, 3 alarm hours. N2: 24 hours, none.
    return _table(
        {
            "S1": _septic(8, 0, alarm_at=[3]),
            "S2": _septic(8, 0),
            "S3": _septic(24, 16, alarm_at=[5]),
            "N1": _flat(48, alarm_at=[0, 1, 2]),
            "N2": _flat(24),
        }
    )


def test_patient_sensitivity_specificity_and_ppv() -> None:
    parts = measure_parts(*_patients(), C, IDENTITY)
    assert list(parts.patients.patient_id) == ["N1", "N2", "S1", "S2", "S3"]
    ones = ONES(parts)
    assert patient_sensitivity(parts, ones) == pytest.approx([1 / 3])
    assert patient_specificity(parts, ones) == pytest.approx([1 / 2])
    # PPV: detected septic / every alarmed patient (S1, S3 and N1) = 1 / 3.
    assert patient_ppv(parts, ones) == pytest.approx([1 / 3])
    # N1 drawn twice, S1 three times: sensitivity 3 / 5, specificity 1 / 3, PPV 3 / (2 + 3 + 1).
    counts = np.array([[2, 1, 3, 1, 1]])
    assert patient_sensitivity(parts, counts) == pytest.approx([3 / 5])
    assert patient_specificity(parts, counts) == pytest.approx([1 / 3])
    assert patient_ppv(parts, counts) == pytest.approx([1 / 2])


def test_false_alarm_hours_per_non_septic_patient_day() -> None:
    parts = measure_parts(*_patients(), C, IDENTITY)
    # 3 alarm hours over (48 + 24) / 24 = 3 non-septic days; the septic alarms do not count.
    assert false_alarm_hours_per_patient_day(parts, ONES(parts)) == pytest.approx([1.0])
    # N1 twice, N2 never: 6 alarm hours over 96 / 24 days.
    counts = np.array([[2, 0, 1, 1, 1]])
    assert false_alarm_hours_per_patient_day(parts, counts) == pytest.approx([1.5])


def test_utility_is_a_ratio_of_count_weighted_sums() -> None:
    patients = PatientParts(
        patient_id=np.array(["a", "b", "c"]),
        septic=np.array([True, False, True]),
        gain=np.array([1.0, -0.1, 0.5]),
        span=np.array([4.0, 0.0, 2.0]),
    )
    parts = SimpleNamespace(patients=patients)
    # Once each: (1 - 0.1 + 0.5) / 6. a twice, b never, c once: (2 + 0.5) / (8 + 2).
    assert utility(parts, np.array([[1, 1, 1], [2, 0, 1]])) == pytest.approx([1.4 / 6, 2.5 / 10])


def test_lead_time_points_over_detected_septic_patients() -> None:
    labels, preds = _table(
        {
            "S1": _septic(12, 0, alarm_at=[10]),  # t_sepsis 6: dt 4 > dt_late, not detected
            "S2": _septic(12, 0, alarm_at=[2, 9]),  # dt -4: lead 4
            "S3": _septic(12, 0, alarm_at=[4]),  # dt -2: lead 2
            "S4": _septic(12, 0, alarm_at=[6]),  # dt 0: lead 0
        }
    )
    points = lead_time_points(measure_parts(labels, preds, C, IDENTITY))
    assert points == pytest.approx({"lead_h_median": 2.0, "lead_h_p25": 1.0, "lead_h_p75": 3.0})


# --- Ranking measures ----------------------------------------------------------------------------


def _one_row_patients(scores, labels):
    rows = {pid: ([y], [0], [s]) for pid, s, y in zip("abcd", scores, labels, strict=False)}
    return measure_parts(*_table(rows), C, IDENTITY)


def test_auroc_counts_each_drawn_patient_once_per_draw() -> None:
    # Positives 0.35 (c) and 0.8 (d); negatives 0.1 (a) and 0.4 (b): 3 of 4 pairs.
    # With c drawn twice: (2 * 1 + 1 * 2) / (3 * 2).
    parts = _one_row_patients([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
    assert auroc(parts, np.array([[1, 1, 1, 1], [1, 1, 2, 1]])) == pytest.approx([3 / 4, 4 / 6])


def test_auroc_ties_count_half() -> None:
    parts = _one_row_patients([0.5, 0.5], [1, 0])
    assert auroc(parts, ONES(parts)) == pytest.approx([0.5])


def test_auprc_is_the_scorers_step_average_precision() -> None:
    # Ranked 0.9 (y1), 0.8 (y0), 0.7 (y1), 0.1 (y0): 1/2 * 1 + 1/2 * 2/3.
    parts = _one_row_patients([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0])
    assert weighted_auprc(parts, ONES(parts)) == pytest.approx([5 / 6])
    # 0.9 drawn twice: P = 3; 2/3 * 1 + 1/3 * 3/4.
    assert weighted_auprc(parts, np.array([[2, 1, 1, 1]])) == pytest.approx([11 / 12])


def test_auprc_ties_form_one_step() -> None:
    parts = _one_row_patients([0.5, 0.5], [1, 0])
    assert weighted_auprc(parts, ONES(parts)) == pytest.approx([0.5])


def test_full_sample_utility_auroc_and_auprc_equal_the_official_scorer() -> None:
    table = hours()
    rng = np.random.default_rng(4)
    raw = np.where(in_best_window(table), 0.6, 0.2) + rng.normal(0, 0.3, len(table))
    preds = predictions(table, raw, (raw > 0.4).astype(int))
    parts = measure_parts(table, preds, C, IDENTITY)
    official = score(table, preds)
    assert utility(parts, ONES(parts))[0] == pytest.approx(official.utility, abs=1e-12)
    assert auroc(parts, ONES(parts))[0] == pytest.approx(official.auroc, abs=1e-12)
    assert weighted_auprc(parts, ONES(parts))[0] == pytest.approx(official.auprc, abs=1e-12)


# --- Platt map and calibration -------------------------------------------------------------------


def _calibration_rows(groups):
    """One patient per (score, y, n) group, n one-hour rows each made of single-row patients."""
    rows, k = {}, 0
    for raw, y, n in groups:
        for _ in range(n):
            rows[f"P{k:03d}"] = ([y], [0], [raw])
            k += 1
    return _table(rows)


def test_platt_fit_recovers_two_hand_worked_rates() -> None:
    # Score 0: rate 1/2 -> a = 0. Score 1: rate 3/4 -> a + b = log 3.
    s = np.array([0, 0, 1, 1, 1, 1], float)
    y = np.array([1, 0, 1, 1, 1, 0])
    a, b = fit_platt(s, y, np.ones(6))
    assert (a, b) == pytest.approx((0.0, np.log(3)), abs=1e-8)
    # A weight-0 row is left out: the same map with a contradicting row of weight 0.
    a0, b0 = fit_platt(np.r_[s, 1.0], np.r_[y, 0], np.r_[np.ones(6), 0.0])
    assert (a0, b0) == pytest.approx((a, b), abs=1e-8)


SPLIT = pd.DataFrame(
    [
        ("S", "A", 1, "dev", 0),
        ("N", "A", 0, "dev", 1),
        ("X", "B", 0, "dev", 0),
        ("T", "A", 1, "test", None),
    ],
    columns=["patient_id", "hospital", "septic", "split", "fold"],
).astype({"fold": "Int64"})


def _oof_run() -> tuple[pd.DataFrame, pd.DataFrame]:
    # S: t_sepsis 6; rows 10, 11 have dt 4, 5 > dt_late (weight 0) and score 0, so including them
    # would raise the score-0 rate to 6/10. Kept: score 0 -> S 4 of (S 4 + N 4) = 1/2, score 1 ->
    # S 6 of (S 6 + N 2) = 3/4: a = 0, b = log 3. X is scored (another hospital), not out-of-fold.
    s = pd.DataFrame({"patient_id": "S", "hour": range(12), "SepsisLabel": 1})
    n = pd.DataFrame({"patient_id": "N", "hour": range(6), "SepsisLabel": 0})
    x = pd.DataFrame({"patient_id": "X", "hour": range(3), "SepsisLabel": 0})
    labels = pd.concat([s, n, x], ignore_index=True)
    run = pd.concat(
        [
            s[["patient_id", "hour"]].assign(score=[0.0] * 4 + [1.0] * 6 + [0.0] * 2, kind="oof"),
            n[["patient_id", "hour"]].assign(score=[0.0] * 4 + [1.0] * 2, kind="oof"),
            x[["patient_id", "hour"]].assign(score=9.0, kind="scored"),
        ],
        ignore_index=True,
    )
    return labels, run


def test_platt_from_oof_uses_training_side_oof_rows_and_scored_hours_only() -> None:
    labels, run = _oof_run()
    a, b = platt_from_oof(labels, run, SPLIT, "A_to_B", C)
    assert (a, b) == pytest.approx((0.0, np.log(3)), abs=1e-8)


def test_platt_from_oof_refuses_patients_outside_the_training_side() -> None:
    labels, run = _oof_run()
    leaked = run.assign(kind="oof")  # X (hospital B) among the out-of-fold rows of A_to_B
    with pytest.raises(ThresholdLeakError):
        platt_from_oof(labels, leaked, SPLIT, "A_to_B", C)
    # The pooled mix side is every dev patient, so X is allowed there; a test patient never is.
    t = pd.DataFrame({"patient_id": "T", "hour": range(2), "SepsisLabel": 0})
    with_test = pd.concat([leaked, t[["patient_id", "hour"]].assign(score=0.0, kind="oof")])
    with pytest.raises(ThresholdLeakError):
        platt_from_oof(pd.concat([labels, t]), with_test, SPLIT, "mix", C)


def test_calibration_slope_and_intercept_by_hand() -> None:
    # Display logit 0 with rate 1/2 and logit log 3 with rate 3/4: perfectly calibrated.
    rows = [(0.0, 1, 1), (0.0, 0, 1), (np.log(3), 1, 3), (np.log(3), 0, 1)]
    parts = measure_parts(*_calibration_rows(rows), C, IDENTITY)
    ones = ONES(parts)
    assert calibration_slope(parts, ones) == pytest.approx([1.0], abs=1e-8)
    assert calibration_intercept(parts, ones) == pytest.approx([0.0], abs=1e-6)
    # Rate 1/2 at both logits: slope 0.
    rows = [(0.0, 1, 1), (0.0, 0, 1), (np.log(3), 1, 1), (np.log(3), 0, 1)]
    flat = measure_parts(*_calibration_rows(rows), C, IDENTITY)
    assert calibration_slope(flat, ONES(flat)) == pytest.approx([0.0], abs=1e-8)
    # Only logit 0, rate 3/4: calibration-in-the-large = logit(3/4) - 0 = log 3.
    big = measure_parts(*_calibration_rows([(0.0, 1, 3), (0.0, 0, 1)]), C, IDENTITY)
    assert calibration_intercept(big, ONES(big)) == pytest.approx([np.log(3)], abs=1e-8)


def test_brier_and_scaled_brier_by_hand() -> None:
    # p = 0.75 for one y = 1 and one y = 0: (0.0625 + 0.5625) / 2; reference 0.5 * 0.5.
    parts = measure_parts(*_calibration_rows([(np.log(3), 1, 1), (np.log(3), 0, 1)]), C, IDENTITY)
    assert brier(parts, ONES(parts)) == pytest.approx([0.3125])
    assert scaled_brier(parts, ONES(parts)) == pytest.approx([1 - 0.3125 / 0.25])
    # The y = 1 row (P000) drawn twice: (2 * 0.0625 + 0.5625) / 3; prevalence 2/3.
    assert brier(parts, np.array([[2, 1]])) == pytest.approx([(2 * 0.0625 + 0.5625) / 3])
    assert scaled_brier(parts, np.array([[2, 1]])) == pytest.approx(
        [1 - ((2 * 0.0625 + 0.5625) / 3) / (2 / 3 * 1 / 3)]
    )


def test_a_degenerate_resample_gives_nan_and_the_interval_drops_it() -> None:
    rows = [(0.0, 1, 1), (0.0, 0, 1), (np.log(3), 1, 3), (np.log(3), 0, 1)]
    parts = measure_parts(*_calibration_rows(rows), C, IDENTITY)
    # Only P000 (logit 0, y = 1) drawn: one logit value (singular slope fit) and one class (no
    # finite intercept).
    only_one = np.array([[1, 0, 0, 0, 0, 0]])
    assert np.isnan(calibration_slope(parts, only_one)).all()
    assert np.isnan(calibration_intercept(parts, only_one)).all()
    # 0..100 and two NaN draws: the interval of the 101 finite draws, 2 dropped.
    out = finite_interval(np.r_[np.arange(101.0), np.nan, np.nan], level=0.9)
    assert out == {"ci": pytest.approx([5.0, 95.0]), "dropped": 2}


def test_calibration_uses_the_frozen_platt_map_and_scored_hours_only() -> None:
    # Raw score 2 with the map a = -2, b = 1 shows logit 0, p = 1/2.
    parts = measure_parts(*_calibration_rows([(2.0, 1, 1), (2.0, 0, 1)]), C, (-2.0, 1.0))
    assert brier(parts, ONES(parts)) == pytest.approx([0.25])
    # S: t_sepsis 6; rows 10, 11 (dt > 3) are weight 0 and leave the Brier score unchanged.
    labels = pd.DataFrame({"patient_id": "S", "hour": range(12), "SepsisLabel": 1})
    preds = labels[["patient_id", "hour"]].assign(score=[0.0] * 10 + [-50.0] * 2, alarm=0)
    s = measure_parts(labels, preds, C, IDENTITY)
    assert brier(s, ONES(s)) == pytest.approx([0.25])


def test_reliability_curve_in_equal_count_bins() -> None:
    rows = [(0.0, 1, 1), (0.0, 0, 1), (np.log(3), 1, 2), (np.log(3), 0, 0)]
    parts = measure_parts(*_calibration_rows(rows), C, IDENTITY)
    curve = reliability_curve(parts, bins=2)
    assert curve["mean_predicted"].tolist() == pytest.approx([0.5, 0.75])
    assert curve["observed"].tolist() == pytest.approx([0.5, 1.0])
    assert curve["rows"].tolist() == [2, 2]


# --- ICI / E50 / E90 (LOWESS calibration curve, point estimates) ---------------------------------

LOWESS = {"frac": 0.75, "delta": 0.0, "it": 0}
LOGIT = lambda p: float(np.log(p / (1 - p)))  # noqa: E731


def test_calibration_errors_by_hand() -> None:
    # |smoothed - predicted| = 0, 0.1, 0.3, 0.4, 0: mean 0.16, median 0.1, 90th percentile
    # (linear between order statistics, as R's default) 0.3 + 0.6 * (0.4 - 0.3) = 0.36.
    out = calibration_errors(
        np.array([0.1, 0.2, 0.3, 0.4, 0.5]), np.array([0.1, 0.3, 0.6, 0.0, 0.5])
    )
    assert out == pytest.approx({"ici": 0.16, "e50": 0.1, "e90": 0.36})


def _levels(groups):
    """Scored one-hour patients: (display probability, positives, rows) per group."""
    rows = []
    for p, positives, n in groups:
        rows += [(LOGIT(p), 1, positives), (LOGIT(p), 0, n - positives)]
    return measure_parts(*_calibration_rows([r for r in rows if r[2]]), C, IDENTITY)


def test_ici_is_zero_on_a_perfectly_calibrated_toy() -> None:
    # 10 hours shown 0.1 with 1 positive, 10 shown 0.9 with 9. With two display values the local
    # linear fit at each value is that value's observed rate (the other value sits at the
    # neighbourhood's edge, tricube weight 0), so the curve equals the prediction everywhere.
    parts = _levels([(0.1, 1, 10), (0.9, 9, 10)])
    assert ici_points(parts, LOWESS) == pytest.approx(
        {"ici": 0.0, "e50": 0.0, "e90": 0.0}, abs=1e-9
    )


def test_ici_of_a_shifted_toy() -> None:
    # Observed rates 0.1 (10 hours) and 0.9 (20 hours), shown as 0.2 and 0.6: errors 0.1 on 10
    # hours and 0.3 on 20. ICI = (10 * 0.1 + 20 * 0.3) / 30 = 7/30; E50 = E90 = 0.3.
    parts = _levels([(0.2, 1, 10), (0.6, 18, 20)])
    assert ici_points(parts, LOWESS) == pytest.approx({"ici": 7 / 30, "e50": 0.3, "e90": 0.3})


def test_ici_uses_scored_hours_only() -> None:
    # S: SepsisLabel 1 from row 0, t_sepsis 6; rows 10, 11 (dt 4, 5 > dt_late) are weight 0.
    # Scored: S's rows 0..9 shown 0.9 (10 positives) with 8 positive and 2 negative one-hour
    # patients -> 18 of 20 at 0.9; 1 positive and 9 negative one-hour patients at 0.1 -> 1 of 10.
    # Perfectly calibrated: ICI 0. S's rows 10, 11 are shown 0.1 with label 1; were they kept,
    # the 0.1 rate would be 3/12 and the ICI positive.
    s_labels = pd.DataFrame({"patient_id": "S", "hour": range(12), "SepsisLabel": 1})
    s_preds = s_labels[["patient_id", "hour"]].assign(
        score=[LOGIT(0.9)] * 10 + [LOGIT(0.1)] * 2, alarm=0
    )
    groups = [(LOGIT(0.9), 1, 8), (LOGIT(0.9), 0, 2), (LOGIT(0.1), 1, 1), (LOGIT(0.1), 0, 9)]
    labels, preds = _calibration_rows(groups)
    parts = measure_parts(
        pd.concat([labels, s_labels], ignore_index=True),
        pd.concat([preds, s_preds], ignore_index=True),
        C,
        IDENTITY,
    )
    assert len(parts.cal_logit) == 30
    assert ici_points(parts, LOWESS) == pytest.approx(
        {"ici": 0.0, "e50": 0.0, "e90": 0.0}, abs=1e-9
    )


def test_lowess_is_refused_where_a_neighbourhood_has_one_distinct_value() -> None:
    # n = 40, frac 0.75: k = 30 neighbours. 30 hours share 0.6: their neighbourhood is that one
    # value (radius 0), so the local fit is undefined.
    tied = np.r_[np.full(30, 0.6), np.full(10, 0.2)]
    assert not lowess_well_posed(tied, 0.75)
    parts = _levels([(0.2, 1, 10), (0.6, 27, 30)])
    assert ici_points(parts, LOWESS) == {"ici": None, "e50": None, "e90": None}
    # n = 22, k = 16: one hour at 0.95 whose 15 other neighbours all sit at 0.6, the
    # neighbourhood's edge (weight 0): one weighted row, no fit.
    lone = np.r_[0.95, np.full(21, 0.6)]
    assert not lowess_well_posed(lone, 0.75)
    # Below k: 20 of 30 at one value (k = 22), and the shifted toy above, are fine.
    assert lowess_well_posed(np.r_[np.full(20, 0.6), np.full(10, 0.2)], 0.75)
    assert lowess_well_posed(np.linspace(0.01, 0.99, 50), 0.75)


# --- Point-only extras ---------------------------------------------------------------------------


def test_as_recorded_labs_per_patient_day_counts_the_records_draws() -> None:
    nan = np.nan
    p1 = pd.DataFrame({"patient_id": "P1", "hour": range(24)})
    p1["Lactate"] = [1.0 if h in (0, 5) else nan for h in range(24)]  # LACTATE: 2 draws
    p1["WBC"] = [9.0 if h == 0 else nan for h in range(24)]  # CBC at row 0: one draw ...
    p1["Platelets"] = [200.0 if h == 0 else nan for h in range(24)]  # ... with WBC
    p1["Creatinine"] = [1.0 if h == 0 else nan for h in range(24)]  # CHEM: 1 draw
    p2 = pd.DataFrame({"patient_id": "P2", "hour": range(24)}).assign(
        Lactate=nan, WBC=nan, Platelets=nan, Creatinine=nan
    )
    record = pd.concat([p1, p2], ignore_index=True)
    # 4 draws over 48 patient-hours = 2 patient-days.
    assert as_recorded_labs_per_patient_day(record, load_yaml(PANELS_CONFIG)) == pytest.approx(2.0)


# --- The driver ----------------------------------------------------------------------------------


SETTINGS = {
    "resamples": 50,
    "level": 0.9,
    "seed": 0,
    "measures": list(CI_MEASURES),
    "paired": list(PAIRED_MEASURES),
    "reliability_bins": 2,
    "ici_lowess": {"frac": 0.75, "delta": 0.0, "it": 0},
}


def _run_parts(shift: float):
    table = hours()
    rng = np.random.default_rng(7)
    raw = np.where(in_best_window(table), 0.6, 0.2) + rng.normal(0, 0.3, len(table)) + shift
    preds = predictions(table, raw, (raw > 0.4).astype(int))
    return measure_parts(table, preds, C, IDENTITY), table, preds


def test_the_driver_reports_estimates_cis_nne_points_and_paired_differences() -> None:
    a, table, preds = _run_parts(0.0)
    b, _, _ = _run_parts(-0.1)
    out = bootstrap_measures(a, SETTINGS, reference=b)
    assert set(out["ci"]) == set(CI_MEASURES)
    assert all(m["dropped"] == 0 for m in out["ci"].values())
    official = score(table, preds)
    assert out["ci"]["utility"]["estimate"] == pytest.approx(official.utility, abs=1e-12)
    assert out["ci"]["auroc"]["estimate"] == pytest.approx(official.auroc, abs=1e-12)
    for name, m in out["ci"].items():
        lo, hi = m["ci"]
        assert lo <= hi, name
    ppv = out["ci"]["patient_ppv"]
    assert out["nne"]["estimate"] == pytest.approx(1 / ppv["estimate"])
    assert out["nne"]["ci"] == pytest.approx([1 / ppv["ci"][1], 1 / ppv["ci"][0]])
    assert set(out["paired"]) == set(PAIRED_MEASURES)
    assert out["paired"]["utility"]["estimate"] == pytest.approx(
        out["ci"]["utility"]["estimate"]
        - bootstrap_measures(b, SETTINGS)["ci"]["utility"]["estimate"]
    )
    assert {"lead_h_median", "patient_any_alarm_share", "hour_sensitivity"} <= set(out["point"])
    assert len(out["point"]["reliability_curve"]) == 2
    assert out["resamples"] == 50 and out["level"] == 0.9


def test_the_driver_uses_the_same_draws_for_both_runs() -> None:
    a, _, _ = _run_parts(0.0)
    # B2 against itself: every paired difference is exactly 0 on every draw.
    out = bootstrap_measures(a, SETTINGS, reference=a)
    for m in out["paired"].values():
        assert m["estimate"] == 0 and m["ci"] == [0.0, 0.0]


def test_a_paired_difference_has_the_hand_worked_sign() -> None:
    # Run a alarms exactly in the best window (utility 1 on any draw), run b never alarms
    # (utility 0 on any draw): a - b = 1 on every draw.
    table = hours()
    inside = in_best_window(table).to_numpy()
    a = measure_parts(table, predictions(table, inside * 1.0, inside.astype(int)), C, IDENTITY)
    b = measure_parts(table, predictions(table, 0.0, 0), C, IDENTITY)
    out = bootstrap_measures(a, {**SETTINGS, "paired": ["utility"]}, reference=b)
    assert out["paired"]["utility"]["estimate"] == pytest.approx(1.0)
    assert out["paired"]["utility"]["ci"] == pytest.approx([1.0, 1.0])


def test_a_paired_difference_needs_the_same_patients() -> None:
    a, _, _ = _run_parts(0.0)
    table = hours(["A_s", "A_n"])
    b = measure_parts(table, predictions(table, 0.0, 0), C, IDENTITY)
    with pytest.raises(ValueError, match="same patients"):
        bootstrap_measures(a, SETTINGS, reference=b)


def test_bootstrap_settings_are_checked() -> None:
    validate_bootstrap_settings(SETTINGS)
    with pytest.raises(ValueError, match="unknown"):
        validate_bootstrap_settings({**SETTINGS, "measures": ["utility", "ici"]})
    with pytest.raises(ValueError, match="paired"):
        validate_bootstrap_settings({**SETTINGS, "paired": ["brier"]})


def test_a_platt_fit_that_does_not_exist_is_refused() -> None:
    # Only S's out-of-fold rows, all label 1: no finite maximum-likelihood map.
    labels, run = _oof_run()
    only_septic = run[(run["patient_id"] == "S") | (run["kind"] == "scored")]
    with pytest.raises(PlattFitError, match="finite"):
        platt_from_oof(labels, only_septic, SPLIT, "A_to_B", C)
    assert issubclass(PlattFitError, ValueError)


def test_auprc_is_nan_on_a_resample_without_positive_rows() -> None:
    parts = _one_row_patients([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0])
    # a and c (the positives) not drawn.
    assert np.isnan(weighted_auprc(parts, np.array([[0, 1, 0, 1]]))).all()


def test_the_driver_reports_the_ici_points_with_its_lowess_settings() -> None:
    a, _, _ = _run_parts(0.0)
    out = bootstrap_measures(a, SETTINGS)
    assert {k: out["point"][k] for k in ("ici", "e50", "e90")} == ici_points(
        a, SETTINGS["ici_lowess"]
    )
    assert out["point"]["ici"] is not None


@pytest.mark.parametrize(
    "lowess",
    [
        {"frac": 0.0, "delta": 0.0, "it": 0},
        {"frac": 1.5, "delta": 0.0, "it": 0},
        {"frac": 0.75, "delta": -0.1, "it": 0},
        {"frac": 0.75, "delta": 0.0, "it": -1},
        {"frac": 0.75, "delta": 0.0, "it": 0.5},
        {"frac": 0.75, "delta": 0.0},
        {"frac": 0.75, "delta": 0.0, "it": 0, "span": 1},
    ],
)
def test_bad_lowess_settings_are_refused(lowess) -> None:
    with pytest.raises(ValueError, match="ici_lowess"):
        validate_bootstrap_settings({**SETTINGS, "ici_lowess": lowess})
