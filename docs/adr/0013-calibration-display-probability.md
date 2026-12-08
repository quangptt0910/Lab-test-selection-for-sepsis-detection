# ADR-0013: Calibration and the display probability

Status: accepted (M8-2, issue #98 A). Code in `sepsis.eval.calibration` (pure) and the driver `sepsis.eval.m82`; settings in `configs/m82_dev.yaml` (dev) and `configs/final_eval.yaml` (`bootstrap`, test). Plan: `docs/plans/m8-2-calibration-usability.md`.

## Context
The risk model regresses U1 − U0 (ADR-0001), so its raw score is not a probability, and the file value `PredictedProbability` is only a fixed logistic of it (ADR-0007). A clinician-facing card needs a number that reads as a probability, and TRIPOD+AI asks for calibration measures with their CIs (`docs/research/usability-and-calibration.md`). Open were:
- how to check the score on its own scale;
- what probability to show, against which label, fitted where;
- whether showing it may change the alarm;
- how the cross-hospital setups are reported.

## Decision
1. **Utility calibration first.** On the scored hours (target weight > 0), equal-count bins of the raw score against the weighted mean realised U1 − U0 (`utility_calibration_curve`, `utility_bins` in config), on each fit's out-of-fold rows and on each eval side. Where the binned mean first rises through 0 (linear interpolation, `zero_crossing`) is where an alarm starts to pay on average; the tuned threshold's offset from it is reported (`threshold_position`), never used to move the threshold.
2. **Display probability: a Platt map per fit.** p = σ(a + b · score), `fit_platt` of `SepsisLabel` (the hourly, already-shifted label) on the scored hours of the fit's training-side out-of-fold scores only:
   - A → B and B → A: one map each, from the training hospital's dev out-of-fold rows (`platt_from_oof`).
   - Dev mix: one map per outer fold, from that fold's inner out-of-fold rows; any row of a patient the fold scores raises `ThresholdLeakError` (`fit_maps`).
   - Final (M8-1): one map per setup, the pooled mix one for both hospitals, as its one threshold.
   Platt, not isotonic: it is strictly monotone and adds no ties. The map must be increasing (b > 0); a map with b ≤ 0 or no finite fit is recorded (`platt: null`, with the fitted values and the reason) and not used: no display probability and no calibration measures for that setup. It is saved as `calibration.json` beside the fit's threshold in an analysis folder (dev: `experiments/runs/m82-dev/<run>/<setup>/`), never in the source run folder.
3. **The display probability never changes an alarm.** The alarm stays `score > threshold` on the raw score (ADR-0007); the map only adds a displayed number. `check_alarms_unchanged` guards it in the driver: the rows and alarms are identical before and after, and each alarm equals "display probability > σ(a + b × threshold)" of the row's own fit; a display probability from another map fails it (tested).
4. **Metrics of the display probability** are `sepsis.eval.bootstrap`'s, computed on each row's own display logit (a mix row by its fold's map): calibration-in-the-large and slope, Brier and scaled Brier with stratified patient-bootstrap CIs; ICI / E50 / E90 and the reliability curve as points. AUROC and AUPRC are computed on the raw scores, on the same draws, never on display values (per-fold maps would change the pooled ranking).
5. **Cross-hospital shift is reported as it is.** A → B and B → A intercept and slope come from the training hospital's map, before any update. No update is fitted on the eval hospital.

## Consequences
- The probability means "this hour carries `SepsisLabel` 1" (onset within about 6 h or past it), not a patient-level risk; the cards and the report say so.
- A → B and B → A show the uncorrected transport error, as intended; a recalibration on the target hospital would break the training-side rule (ADR-0004) and is out of scope.
- A rule score with few distinct values (B0, NEWS) can make the map or LOWESS undefined; the rule references get alarm and burden measures only.
- Dev bootstrap uses fewer resamples than the final 2000 (cost, `configs/m82_dev.yaml`); dev numbers are descriptive.
