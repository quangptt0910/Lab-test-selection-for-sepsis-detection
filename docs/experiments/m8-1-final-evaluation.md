# M8-1: final evaluation on the locked test parts (issue #66)

**Result.**
- **Utility.** On patients never used in development, B2 (b2-001's config) reaches 0.347 / 0.300 / 0.414 / 0.383 (A→B / B→A / mix→A / mix→B). Each test point is inside or next to the dev CI (A→B's 0.347 lies just above its dev CI [0.278, 0.336]).
- **Against the bedside scores.** B2 beats the B0 rules by +0.24 to +0.36 utility (paired CIs far from 0) and partial NEWS2 by a similar margin. AUROC is 0.76–0.85 against 0.60–0.68.
- **Weakest setup.** B→A is the weakest and the least stable across seeds. It over-alarms: only 35% of non-septic patients are never alarmed.
- **Labs.** Hiding all labs (NONE) costs 0.05–0.15 utility.

Plan: `docs/plans/m8-1-final-evaluation.md`. The system was frozen and run once, from tag `final-eval-v1` (commit 93ec1bf, clean tree).

**Run.**
- **Test runs.** `uv run python -m sepsis.eval.final_eval configs/final_eval.yaml` produced `final-b2-s0`, `final-b2-s1`, `final-b2-s2`, `final-b0` and `final-news`. `uv run python -m sepsis.replay.run_policies configs/replay_final_none.yaml` produced `final-r-none`. All six are LOG rows with split `test`.
- **Analysis.** `uv run python -m sepsis.eval.final_report configs/final_eval.yaml` wrote `experiments/runs/final-report/` (gitignored; no LOG row) in 1468 s.
- **Uncertainty.** CIs are 95% percentiles over 2000 patient resamples, stratified by septic. Every measure and every paired difference uses the same draws.
- **Test sets.** A-test has 4,068 patients (358 septic); B-test has 4,000 (228 septic).
- **Nothing was tuned on test.** Each model is refit on dev with b2-001's settings. The threshold and the Platt map come from training-side out-of-fold scores (dev). Before any test patient was loaded, the refit reproduced b2-001's dev predictions and its A→B threshold.

**Disclosure: one crash, no rerun.** `final-b0` was fully written (run folder and LOG row), then the process crashed while echoing the LOG row to the console. Python could not encode "→" in the Windows cp1252 code page. Nothing was rerun. The remaining steps (`--runs final-news`, the NONE replay, the report) were started again on the same tag with no code change, with `PYTHONIOENCODING=utf-8`. That follows the crash rule (a resume with the tagged `--runs` option, not a rerun). The crash log did echo b0's complete test scores before NEWS ran; NEWS's method had been fixed since slice 4, so nothing was tuned or changed after that. The clean tree is enforced by the guards of `final_eval` and `final_report` (they refuse a dirty tree); only the replay also records `dirty: false` in its `meta.json`.

## 1. Utility and discrimination
![forest](figures/m81-forest.png)

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| **B2 utility** | **0.347** [0.290, 0.400] | **0.300** [0.261, 0.337] | **0.414** [0.376, 0.455] | **0.383** [0.332, 0.433] |
| B2 utility, dev (b2-001) | 0.309 | 0.314 | 0.426 | 0.363 |
| B0 rules | 0.030 [−0.024, 0.087] | 0.064 [0.028, 0.100] | 0.055 [0.013, 0.097] | 0.030 [−0.024, 0.087] |
| Partial NEWS2, tuned threshold | 0.004 [−0.047, 0.055] | 0.044 [0.022, 0.067] | 0.070 [0.041, 0.101] | 0.059 [0.014, 0.105] |
| **B2 − B0 utility, paired** | +0.317 [0.252, 0.379] | +0.236 [0.192, 0.282] | +0.359 [0.312, 0.410] | +0.353 [0.293, 0.413] |
| B2 AUROC | 0.813 [0.789, 0.837] | 0.764 [0.743, 0.786] | 0.814 [0.796, 0.833] | 0.853 [0.834, 0.871] |
| B0 / NEWS AUROC | 0.679 / 0.650 | 0.596 / 0.602 | 0.596 / 0.602 | 0.679 / 0.650 |
| B2 − B0 AUROC, paired | +0.134 [0.107, 0.162] | +0.169 [0.143, 0.195] | +0.219 [0.195, 0.243] | +0.174 [0.148, 0.199] |
| B2 AUPRC | 0.079 [0.064, 0.101] | 0.094 [0.079, 0.118] | 0.116 [0.097, 0.145] | 0.121 [0.100, 0.149] |
| B2 seed spread, utility / AUROC (seeds 0–2) | 0.005 / 0.002 | 0.032 / 0.008 | 0.002 / 0.004 | 0.022 / 0.002 |

The seed spread is reported beside the CI and never mixed into it; the full values are in `measures.json` under `seed_spread`.

**Reading.**
- **Test against dev.** Test agrees with dev: each test point lies inside or next to the dev point's range. A→B is higher on test than on dev, which is within noise for 228 septic patients.
- **Rule scores repeat across setups.** A rule score is fixed, so its AUROC on one hospital is the same in every setup. B0's tuned thresholds also coincide for A→B and mix→B, which is why their utilities are equal; this was already so on dev.

## 2. Patients: caught, false alarms and burden

Each cell is **alarm → 3-of-5 alert**. The alert is fixed (Gupta et al. 2024) and never tuned.

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| Septic caught in time | 0.693 [0.632, 0.750] → 0.596 | 0.888 [0.855, 0.919] → 0.818 | 0.818 [0.779, 0.858] → 0.754 | 0.789 [0.737, 0.842] → 0.711 |
| Non-septic never alarmed | 0.757 [0.743, 0.770] → 0.839 | **0.348** [0.333, 0.363] → 0.419 | 0.622 [0.606, 0.637] → 0.704 | 0.752 [0.738, 0.766] → 0.820 |
| Patient PPV (NNE at first crossing) | 0.147 (6.8) → (5.5) | 0.116 (8.6) → (8.4) | 0.172 (5.8) → (5.1) | 0.161 (6.2) → (5.2) |
| False-alarm hours per non-septic patient-day | 1.65 [1.44, 1.89] | **6.76** [6.49, 7.03] | 2.93 [2.72, 3.15] | 1.88 [1.66, 2.11] |
| Re-alarm rate | 0.93 → 0.33 | 1.08 → 0.42 | 1.17 → 0.44 | 1.04 → 0.44 |
| Alarm episodes per detected septic patient | 13.1 → 7.3 | 17.9 → 11.9 | 12.6 → 7.3 | 12.7 → 7.5 |
| Utility | 0.347 → 0.327 | 0.300 → 0.296 | 0.414 → 0.402 | 0.383 → 0.340 |
| Median lead, detected (p25–p75), hours | 12 (3–12) | 12 (7–12) | 12 (6–12) | 9 (3–12) |

Definitions are as in the M8-2 report (`docs/experiments/m8-2-calibration-usability.md` §3). "Caught in time" means the first alarm at dt ≥ −12 has dt ≤ 3. The window caps lead time at 12 h.

**Partial NEWS2, fixed trigger ≥ 5:**

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| Utility | 0.059 [0.014, 0.105] | 0.070 [0.041, 0.101] | 0.070 | 0.059 |
| Septic caught | 0.64 | 0.66 | 0.66 | 0.64 |
| Non-septic never alarmed | 0.46 | 0.36 | 0.36 | 0.46 |

In mix the tuned NEWS threshold sits at the same integer cut as the trigger, so the two operating points coincide there.

**Reading.**
- **B→A over-alarms.** It catches 89% of septic patients, but at 6.8 false-alarm hours per patient-day. Its threshold, tuned on hospital B, is too low for hospital A (dev §2 of M8-2; the test utility-calibration figure below shows the same shift).
- **The 3-of-5 rule.** It cuts repeat alarms by about 60% and episodes per caught case by 34–44%. It costs 6–10 points of septic patients caught in time and 0.004–0.043 utility, the same trade as on dev.
- **PPV is low for every model.** About 1 in 6–9 alarmed patients becomes septic, which follows from the base rate (5.6–8.8% of patients). NEWS ≥ 5 alarms about half of non-septic patients for lower catch rates.

## 3. Calibration (B2 display probability, Platt map from training-side out-of-fold scores)
![reliability](figures/m81-reliability.png)
![utility calibration](figures/m81-utility_calibration.png)

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| Intercept | −0.287 [−0.384, −0.193] | −0.030 [−0.160, 0.094] | 0.089 [−0.022, 0.195] | −0.078 [−0.167, 0.002] |
| Slope | 1.041 [0.931, 1.190] | 0.784 [0.683, 0.920] | 0.951 [0.827, 1.100] | 1.189 [1.076, 1.368] |
| ICI / E50 / E90 | 0.009 / 0.007 / 0.013 | 0.007 / 0.003 / 0.011 | 0.009 / 0.006 / 0.023 | 0.008 / 0.006 / 0.017 |
| Brier | 0.014 | 0.021 | 0.020 | 0.013 |
| Scaled Brier | 0.016 [−0.005, 0.036] | −0.002 [−0.053, 0.040] | 0.032 [−0.005, 0.058] | 0.046 [0.031, 0.062] |

**Reading.**
- **Absolute error is small; information over the base rate is too.** ICI is at most 0.01, as on dev. Scaled Brier near 0 means the hourly probability adds little over the base rate: it is honest about scale, not a confident forecast.
- **The cross-hospital pattern repeats on test.**
  - A→B over-predicts on B (intercept −0.29).
  - B→A is overconfident on A (slope 0.78).
  - mix is closest to ideal.
- **First fix before deployment.** Recalibrate on the target hospital (`docs/future-work.md` §3.5). That was not done here, because it would fit on the evaluated hospital.

## 4. Are labs worth ordering? (NONE replay)

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| AS_RECORDED (= `final-b2-s0`): utility, labs per patient-day | 0.347, 9.4 | 0.300, 14.4 | 0.414, 14.4 | 0.383, 9.4 |
| NONE (`final-r-none`): utility, labs per patient-day | 0.301, 0 | 0.154, 0 | 0.347, 0 | 0.284, 0 |
| Utility lost without labs | 0.046 | **0.146** | 0.067 | 0.099 |

**Reading.**
- **Labs carry real signal on test, most of all for B→A.**
- **This is a point comparison.** The report gives NONE no CI.
- **AS_RECORDED was not replayed** (plan, round 3). With a reveal delay of 1 it predicts exactly like the risk run. Its labs per patient-day are counted from the test patients' recorded draws.
- **REDUCE and RANDOM_DROP were not run on test** (plan, round 3). The mix→B reduction finding stays dev-only.

## 5. Scalability
- **Prediction time.** About 2 µs per patient-hour for B2 (1.5–2.2 × 10⁻⁶ s, from the runner's predict timings in `measures.json`) and about 0.3 µs for the rules.
- **Training time.** A full refit on 16,000–32,000 patients takes 3–6 s per model (`folds.csv`).

## 6. Saved models (gitignored, sha256 in each run's `meta.json`)

`final-b2-s0/<setup>/` holds three files:
- `model.joblib`: LightGBM `Booster`, about 310 KB.
- `model.txt`: the same model in LightGBM's text format.
- `calibration.json`: the threshold and the Platt a and b.

Setups:
- `A_to_B` is trained on A-dev and is used for hospital B patients.
- `B_to_A` is trained on B-dev and is used for hospital A patients.
- `mix` is the one pooled A-dev + B-dev model.

`final-b0` and `final-news` save `model.json` (rule weights and threshold) instead.

## 7. Limits
- **Test was used once.** The numbers are for this split of two hospitals; hospital C was not available.
- **Rule references are partial.** NEWS2 lacks consciousness and supplemental O2, and B0 lacks bands; both score a missing vital as normal.
- **Explanations were not rerun on test.** The alarm and lab cards and their offline checks are on dev patients (M8-2).
- **No target-hospital recalibration**, and no usability test with people.
