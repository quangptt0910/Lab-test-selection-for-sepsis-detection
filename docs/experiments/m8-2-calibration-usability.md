# M8-2: calibration, burden and explanations on dev (issue #98, P1)

**Result.**
- **Discrimination and utility:** B2 (b2-001) beats both bedside references, B0 (SIRS + PartialSOFA) and partial NEWS2, by a wide margin in every setup, with CIs that do not overlap.
- **Calibration:** its display probability is reasonably calibrated in absolute terms (ICI ≤ 0.011). It is not well calibrated across hospitals: B→A has slope 0.75, and A→B has intercept −0.35.
- **Alarm burden:** depends on the training hospital. A→B alarms 26% of patients, B→A 68%.
- **Explanations:** pass every offline check.

Dev patients only. Plan: `docs/plans/m8-2-calibration-usability.md`. Method: ADR-0013.

**Run.**
- Command: `uv run python -m sepsis.eval.m82 configs/m82_dev.yaml`. Output: `experiments/runs/m82-dev/` (gitignored), sha 3f9b791 with a dirty tree (the M8-2 code was not yet committed). Runtime 2543 s.
- No LOG row (analysis).
- CIs: 500 stratified patient resamples on dev, 95% percentile. The test run uses 2000.

## 1. Discrimination, utility and patient-level alarms (alarm = score > frozen threshold)

| Setup | Run | Utility | AUROC | AUPRC | Septic caught in time | Non-septic never alarmed | Patient PPV | False-alarm h / pt-day |
|---|---|---|---|---|---|---|---|---|
| A→B | **B2** | **0.309** [0.278, 0.336] | **0.794** [0.780, 0.808] | 0.066 [0.059, 0.074] | 0.665 [0.636, 0.695] | 0.766 [0.760, 0.773] | 0.146 [0.140, 0.153] | 1.60 [1.48, 1.73] |
| | B0 | 0.055 [0.025, 0.082] | 0.682 | 0.031 | 0.646 | 0.631 | 0.095 | 4.20 |
| | NEWS | −0.007 [−0.034, 0.017] | 0.642 | 0.027 | 0.788 | 0.274 | 0.061 | 4.72 |
| B→A | **B2** | **0.314** [0.294, 0.331] | **0.776** [0.766, 0.786] | 0.094 [0.088, 0.102] | 0.899 [0.884, 0.915] | 0.346 [0.338, 0.353] | 0.117 [0.115, 0.119] | 6.80 [6.67, 6.94] |
| | B0 | 0.078 [0.059, 0.095] | 0.625 | 0.033 | 0.394 | 0.732 | 0.122 | 2.49 |
| | NEWS | 0.063 [0.049, 0.075] | 0.617 | 0.033 | 0.507 | 0.559 | 0.097 | 1.61 |
| mix→A | **B2** | **0.426** [0.406, 0.445] | **0.819** [0.809, 0.828] | 0.110 [0.103, 0.121] | 0.828 [0.808, 0.847] | 0.606 [0.598, 0.613] | 0.168 [0.163, 0.172] | 3.07 [2.97, 3.18] |
| | B0 | 0.096 [0.076, 0.117] | 0.625 | 0.033 | 0.605 | 0.508 | 0.105 | 4.66 |
| | NEWS | 0.089 [0.072, 0.105] | 0.617 | 0.033 | 0.667 | 0.359 | 0.090 | 3.15 |
| mix→B | **B2** | **0.363** [0.336, 0.390] | **0.837** [0.825, 0.847] | 0.102 [0.090, 0.117] | 0.757 [0.729, 0.784] | 0.763 [0.756, 0.769] | 0.161 [0.155, 0.168] | 1.86 [1.75, 1.99] |
| | B0 | 0.055 [0.025, 0.082] | 0.682 | 0.031 | 0.646 | 0.631 | 0.095 | 4.20 |
| | NEWS | 0.047 [0.022, 0.067] | 0.642 | 0.027 | 0.650 | 0.465 | 0.068 | 2.55 |

**Caught in time:** first alarm at dt ≥ −12 has dt ≤ 3, the scorer's window. A rule score has a fixed value, so its AUROC on one hospital's patients is the same under every setup; only its threshold changes. All CIs are in `measures.json`.

**Reading.**
- **Utility and ranking:** B2's utility is 4–6× the bedside scores', and its AUROC CI lies above theirs in every setup.
- **B→A over-alarms:** B2 catches 90% of septic patients, but alarms 65% of non-septic patients, with 6.8 false-alarm hours per patient-day. Section 2 shows why: the threshold tuned on B sits too low for A.
- **PPV is low for every model (0.12–0.17 for B2):** sepsis is rare (5.7–8.8% of patients). Even so, about 1 in 6–8 alarmed patients becomes septic, against 1 in 10–16 for NEWS.
- **Lead time (B2, detected patients):** median 11–12 h before onset (p25 4–7 h). The window caps it at 12 h.

## 2. Calibration

### Utility calibration (raw score vs realised U1 − U0)
![utility calibration](figures/m82-utility-calibration.png)
- **On the training side (out of fold):** realised U1 − U0 crosses 0 near the tuned threshold. In A→B the threshold is 0.0082 and the crossing 0.0079; in the mix folds the threshold is 0.006–0.011 and the crossing 0.008–0.009. The threshold is where the score says "alarming now gains utility", as intended.
- **B→A on the eval side:** the crossing sits far to the right (about 0.05), while the threshold is 0.013. On hospital A the same score is worth less, so B's threshold over-alarms. This is the cross-hospital shift behind section 1's burden.
- **mix:** eval-side and training-side curves overlap.

### Display probability (Platt map, training-side OOF only; ADR-0013)
![reliability](figures/m82-reliability.png)

| Setup | Calibration intercept | Calibration slope | ICI | E50 | E90 | Brier | Scaled Brier |
|---|---|---|---|---|---|---|---|
| A→B | −0.345 [−0.400, −0.297] | 0.935 [0.873, 0.993] | 0.0086 | 0.0057 | 0.0104 | 0.0139 | 0.000 [−0.015, 0.012] |
| B→A | −0.085 [−0.152, −0.024] | 0.749 [0.712, 0.795] | 0.0088 | 0.0035 | 0.0149 | 0.0215 | −0.022 [−0.043, −0.002] |
| mix→A | 0.093 [0.038, 0.143] | 0.954 [0.896, 1.013] | 0.0105 | 0.0058 | 0.0232 | 0.0206 | 0.026 [0.014, 0.037] |
| mix→B | −0.086 [−0.131, −0.043] | 1.164 [1.063, 1.267] | 0.0073 | 0.0051 | 0.0163 | 0.0134 | 0.034 [0.020, 0.045] |

**Reading.**
- **Absolute error is small, but so is the base rate.** Probabilities are mostly 0.01–0.1 for an hourly label at about 1.4–2% prevalence. ICI under 0.011 sounds good, but scaled Brier is about 0: the hourly probability adds almost nothing over the base rate. The display probability is honest about scale ("about 3–8% chance of sepsis label this hour"); it is not a confident forecast.
- **Cross-hospital shift, without any update:**
  - A→B over-predicts on B (intercept −0.35).
  - B→A is overconfident on A (slope 0.75: high probabilities too high, low ones too low).
  - mix is closest to ideal: intercepts −0.09 to 0.09, slopes 0.95–1.16.
- **Recalibrating on the target hospital** is the first fix before deployment (intercept, then slope; `docs/future-work.md` §3.5). It would break the training-side rule here, so it is not done.
- **Alarms are unchanged by the display probability** (`check_alarms_unchanged` per fit). B0 and NEWS get no display probability (ADR-0013).

## 3. Burden (B2; alarm → 3-of-5 alert)

| Setup | Patients ever alarmed | Re-alarm rate | Alarm episodes per detected septic patient (NNE every crossing) | NNE first crossing | Septic caught in time | Utility |
|---|---|---|---|---|---|---|
| A→B | 26.0% → 17.9% | 0.90 → 0.34 | 13.0 → 7.2 | 6.84 [6.52, 7.15] → 5.38 | 0.665 → 0.582 | 0.309 → 0.290 |
| B→A | 67.7% → 60.9% | 1.08 → 0.42 | 17.8 → 11.7 | 8.55 [8.41, 8.70] → 8.20 | 0.899 → 0.844 | 0.314 → 0.303 |
| mix→A | 43.4% → 35.1% | 1.16 → 0.45 | 12.9 → 7.6 | 5.96 [5.80, 6.12] → 5.24 | 0.828 → 0.762 | 0.426 → 0.410 |
| mix→B | 26.8% → 20.8% | 1.05 → 0.46 | 12.7 → 7.6 | 6.19 [5.97, 6.45] → 5.22 | 0.757 → 0.697 | 0.363 → 0.331 |

**Definitions.**
- **Re-alarm rate:** extra episodes per alarmed patient. An episode is a run of consecutive alarm rows.
- **NNE first crossing:** 1/patient PPV.
- **Every crossing:** episodes that start on scored hours ÷ detected septic patients. Septic records end at dt = 3 in this data (checked: 0 rows with dt > 3 across 2346 septic patients), so every episode starts on a scored hour.
- **Labs per patient-day (AS_RECORDED):** 9.1 (hospital B) and 14.1 (hospital A).

**Reading.**
- **Repeated alarms dominate the burden.** About one extra episode per alarmed patient, and 13–18 episodes per detected case.
- **The 3-of-5 rule** (Gupta et al. 2024; fixed, not tuned) cuts the re-alarm rate by 60%, episodes per detected case by 35–45%, and NNE by 4–21%. It costs 5–8 points of septic patients caught in time and 0.011–0.032 utility.
- **For comparison:** Wong et al. 2021 report an NNE of 8 at first crossing and 109 at every crossing for the Epic Sepsis Model. The populations and horizons differ, so this is a reference point, not a comparison.

## 4. Explanations
**Offline checks** (`explain_checks.json`, per fit and hospital, on every alarm hour):

| Check | Result |
|---|---|
| SHAP additivity (contributions + bias = raw score) | Passed in all 12 fits; max error ≤ 1.2e−15 |
| Deletion: set the top-5 positive drivers to missing | Mean score drop 0.067–0.100, against 0.008–0.015 for 5 random features. The alarm clears in 45–80% of alarm hours, against 10–14% for random. |

The hour-to-hour consistency figures (score change = the sum of the changed contributions, by additivity, and onset driver shares) are in the same file.

**Example cards** (`cards/`, A→B, picked by fixed rules in `configs/m82_dev.yaml`):

| Card | Patient | What it shows |
|---|---|---|
| early catch | B_p100013, h74 | P = 0.076. ICULOS contributes +0.163 of a 0.192 score; the physiology drivers are Temp 38.0, shock index 1.10, and FiO2 (ABG, 6 h old). |
| miss | B_p107563, h3 | An early alarm (Temp 38.65) more than 12 h before onset: alarmed, but not in time. |
| false alarm | B_p112520, h8 | Shock index 1.05, ABG 1 h old, bilirubin. |
| drop what-if | B_p100008, h5 | Top driver `hours_since_LACTATE` = 1, then creatinine 2.17 and BUN 38 (CHEM). Hiding the lactate draw (1.95 mmol/L, normal) flips the alarm off: score 0.028 → −0.009. Hiding ABG, CHEM or CBC does not. The alarm rests on a lactate having been drawn an hour ago, not on its value: the ordering signal, seen in one patient. |

**What the cards show honestly.**
- **ICULOS can dominate a score** (the early-catch card), so the card shows it apart from the physiology, as #98 asks.
- **Lab ages (`hours_since_<panel>`) appear as drivers.** This is the ordering signal ADR-0002 still lets through (`docs/future-work.md` §1).
- **Explanations show why the model alarmed, not whether it is right** (Jabbour et al. 2023). The error-exposure arm (#98 F) is not done.

## 5. Not done in M8-2 (#98)
- **B**, calibration of the VoI model: a research extra, cut for time.
- **E**, the demo viewer: held by the owner.
- **F**, the usability test with people.
- **P2 items:** curves by ICULOS band, decision curve, global SHAP, stability across seeds.
- **Dev CIs** use 500 resamples; test uses 2000.
- These numbers are dev. The same frozen code scores test once in M8-1.
