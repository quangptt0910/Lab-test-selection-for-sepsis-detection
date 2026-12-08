# Plan: M8-2 calibration, burden and explanations on dev (issue #98, P1)

Owner: "stop after M8-2" (2026-12-05). Dev patients only; the test parts stay locked. Reuses the M8-1 code (`sepsis.eval.bootstrap`, `measures`, `operating_points`, `model_files`). The same functions are run on the test outputs after the tag (M8-1 day 4), so every method here is frozen with `final-eval-v1`.

In scope: #98 A (risk-model calibration), C (burden), D (alarm card, light lab card, offline checks).
Out of scope, stated in the report: B (VoI calibration, a research extra), E (demo viewer, held by the owner), F (usability test with people).

## A. Calibration (`sepsis.eval.calibration`, ADR-0013)
1. **Utility calibration** of the raw score: equal-count bins of the score, mean realised weighted U1 − U0 per bin, on out-of-fold rows and on the eval side; where the tuned threshold sits relative to the score at which the binned mean crosses 0.
2. **Display probability**: the Platt map (`bootstrap.platt_from_oof`) per setup; for dev mix one map per outer fold, fitted on that fold's inner out-of-fold rows only (the mix fold's training side). Saved as `calibration.json` beside `thresholds.json` in an analysis folder, never in the source run folder. Test: alarms are identical before and after (the map is monotone; the alarm stays `score > threshold`).
3. **Metrics per setup** (A→B, B→A, mix→A, mix→B): calibration-in-the-large, slope, Brier, scaled Brier with stratified patient-bootstrap CIs (`bootstrap_measures`), ICI/E50/E90 and the reliability curve as points.
4. **Cross-hospital shift**: A→B and B→A intercept and slope reported as they are, before any update (no update fitted on the eval hospital).

## C. Burden (`sepsis.eval.burden`, pure functions)
Per setup, for the primary alarm and the 3-of-5 alert: patient PPV and NNE (1/PPV), NNE at every crossing (alarm episodes ÷ detected septic patients; an episode = a run of consecutive alarm rows), share of patients ever alarmed, re-alarm rate (episodes per alarmed patient), false-alarm hours per non-septic patient-day, detected share, median lead time (p25–p75), labs per patient-day (AS_RECORDED). Hand-worked tests. Added to the bootstrap driver where they have CIs (as decided in M8-1).

## D. Explanations (`sepsis.explain`)
1. **Alarm card** per alarm hour: raw score and threshold, display probability, top-k TreeSHAP drivers (LightGBM `pred_contrib` on the setup's refit model) with each driver's value and, for labs, `hours_since_<panel>`; the change in score since the previous row with its top-k changed contributions; `ICULOS` shown apart from physiology. A pure function from (model, feature row(s), calibration, config) to a dict; k in config.
2. **Light lab card** per row: which panels the view has (value, age), and for each drawn panel what the score would be with that panel's labs hidden (the drop what-if from the record's draws), with whether the alarm flips. No VoI model, no λ.
3. **Offline checks**, reported including failures: SHAP additivity (contributions + bias = raw score, to 1e-6); a deletion test on alarm hours (set the top-k drivers to NaN, as LightGBM sees a missing value, and report the mean score drop against deleting k random features); hour-to-hour consistency (the sum of changed contributions equals the score change, by additivity; report the share of alarm onsets where the top changed driver is a vital vs a lab).
4. Models come from `sepsis.eval.refit` (refit, checked against the stored run, never saved to git); dev eval sides only.

## Driver and outputs
`uv run python -m sepsis.eval.m82 configs/m82_dev.yaml`: source run b2-001 (B2) plus b0-001 and news-001 as references; writes `experiments/runs/m82-dev/` (gitignored): `calibration.json` per setup, `measures.json` (CIs), `burden.json`, reliability and utility-calibration CSVs, figures (reliability curves per setup, utility calibration), example alarm cards (JSON) for 4 hand-picked patients (one early catch, one miss, one false alarm, one where a drop what-if flips the alarm), and `explain_checks.json`. No LOG row (analysis, like the VoI screen). Report: `docs/experiments/m8-2-calibration-usability.md`.

## Order
1. Cook: A + C + D code test-first (hand-built tables), the driver, `configs/m82_dev.yaml`, ADR-0013.
2. Review (taster, leakage-reviewer), fixes.
3. Run the driver on dev (refits: about the length of b2-001's three setups, ~20 min; bootstrap a few minutes).
4. Report, then stop for the owner (commit needs a yes).

## Dev results so far (for the report)
- news-001 (LOG): utility −0.007 / 0.063 / 0.089 / 0.047 (A→B / B→A / mix→A / mix→B), AUROC 0.629; b0-001 0.055 / 0.078 / 0.096 / 0.055; b2-001 0.309 / 0.314 / 0.426 / 0.363.
- 3-of-5 alert on b2-001 dev (`python -m sepsis.eval.operating_points b2-001`), alarm → alert:

  | Setup | Utility | Septic caught in time | Non-septic never alarmed |
  |---|---|---|---|
  | A→B | 0.309 → 0.290 | 0.665 → 0.582 | 0.766 → 0.847 |
  | B→A | 0.314 → 0.303 | 0.899 → 0.844 | 0.346 → 0.415 |
  | mix→A | 0.426 → 0.410 | 0.828 → 0.762 | 0.606 → 0.690 |
  | mix→B | 0.363 → 0.331 | 0.757 → 0.697 | 0.763 → 0.823 |
