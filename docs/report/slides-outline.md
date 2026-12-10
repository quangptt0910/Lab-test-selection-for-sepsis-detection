# Slide outline: final presentation

Same numbers as `docs/report/final-report.md`. Test numbers are from the one-time run at tag `final-eval-v1`; dev numbers are labelled dev. Figure paths are relative to the repo root.

---

## 1. Hourly sepsis decision support with labs revealed on request
- PhysioNet/CinC 2019, hospitals A and B; every ICU patient-hour gets a risk score.
- Three planned parts: risk model, lab-ordering (action) model, guideline layer.
- Validated by replay: labs stay hidden until the system requests them.

**Figure:** none (title slide).
**Notes:** We built and tested the first two parts. The guideline layer was not built; we say so in the limitations.

## 2. Data and endpoint
- Dev: A 16,268 patients (8.8% septic), B 16,000 (5.7%). Test: A 4,068 (358 septic), B 4,000 (228).
- `SepsisLabel` is already shifted 6 h early; onset = first label-1 row + 6.
- Endpoint: the official normalized utility (0 = never alarm, 1 = best); AUROC is secondary.

**Figure:** `docs/eda/figures/hospital_shift.png`
**Notes:** The hospitals differ in record start, charting and blood pressure. Hospital C of the challenge is not available, so our "new hospital" is always the other of A and B.

## 3. Protocol: three setups, training side only, test opened once
- Split by patient: 80% dev, 20% test per hospital, stratified by septic (ADR-0004).
- A→B and B→A (pessimistic) and mix with nested CV, reported per hospital (optimistic); never merged.
- Threshold, Platt map and λ fitted on the training side only; test run once from a tagged, clean commit.

**Figure:** none (table of setups from report §2).
**Notes:** One crash during the test run (a console encoding error after `final-b0` was fully written). It was resumed on the same tag with no code change and disclosed.

## 4. Risk model ladder (dev)
- B0 rules 0.055 / 0.078 / 0.096 / 0.055; B1 logistic 0.224 / 0.293 / 0.332 / 0.268.
- B2 LightGBM on U1 − U0 (rank-1 recipe): 0.309 / 0.314 / 0.426 / 0.363, AUROC 0.807 (mean of 4 setups) [b2-001].
- No lab counts or missingness flags (ADR-0002); training hides each panel draw with p = 0.3.

**Figure:** none (ladder table from report §3.1).
**Notes:** Order is A→B / B→A / mix→A / mix→B. Without ordering features our system's own lab choices cannot leak into the risk model's meaning.

## 5. What we kept and dropped (dev)
- Five B2 tuning changes: none passed the keep rule; b2-001 stays.
- Signatures (B3): +0.0026 mix mean over 3 seeds, below the 0.0054 margin; dropped.
- Ordering diagnostic: adding lab-count and just-revealed columns changes utility by −0.000 (A→B) and +0.007 (B→A).
- B→A seed spread 0.031: single-seed gains below that are noise.

**Figure:** none.
**Notes:** The keep rule uses seed repeats, never a single LOG row. Removing `hours_since_<panel>` moved A→B and B→A in opposite directions (b2-006).

## 6. Lab ordering: baseline policies (dev)
- ALL and AS_RECORDED reproduce b2-001 exactly; AS_RECORDED uses 11.6 labs per patient-day against ALL's 168.
- NONE (no labs): 0.268 / 0.166 / 0.337 / 0.262, a loss of 0.04–0.15.
- These set the floor and the bar for any learned policy.

**Figure:** none (table from report §4.1).
**Notes:** The exact reproduction is a hard check in the replay CLI. 92–94% of ALL's requests find nothing new.

## 7. VoI and reduction policies (dev)
- VoI policy at λ = 0: 10.8 labs per patient-day, lower utility than AS_RECORDED in 3 of 4 setups [r-voi-001].
- 52–73% of VoI requests found no value; the VoI models ranked panels only weakly.
- REDUCE (keep or drop each clinician draw) beat random drop only in mix→B: +0.028 at 3.8 labs per patient-day.

**Figure:** `docs/experiments/figures/m6-plane.png`
**Notes:** The plane shows utility against labs per patient-day per setup. The M6 check is not met: in B→A random drop scores highest, so points above AS_RECORDED there are not evidence for a useful policy.

## 7b. Lab skip review (M9-1, dev)
- BAND: skip the draws of an hour whose risk score is far from the threshold. It beats random skipping at equal labs in 3 of 4 setups at q 0.5 (+0.012 to +0.037 utility) [r-band-002]. On the locked test (M9-2) it passes only 1 of 4: not confirmed, about as good as random skipping.
- BAND_LOW (skip only far below) has the best utility, but misses more critical results than random. STABLE (skip a lab predicted unchanged) misses 2.5–4× fewer critical results, but skips the most guideline-protected draws.
- No skip rule tested is safe on both measures.

**Figure:** `docs/experiments/figures/m91-plane.png`
**Notes:** Done after the final evaluation; dev only, one seed per arm, risk model unchanged. The labs a skip rule saves are labs the risk model does not need, not labs the patient does not need, which is why utility alone cannot judge it. Details: `docs/experiments/m9-1-lab-skip.md`.

## 8. Final system and test headline
- B2 (b2-001's config) refit on dev, labs as recorded.
- Test utility: 0.347 [0.290, 0.400] / 0.300 [0.261, 0.337] / 0.414 [0.376, 0.455] / 0.383 [0.332, 0.433].
- AUROC 0.813 / 0.764 / 0.814 / 0.853.

**Figure:** `docs/experiments/figures/m81-forest.png`
**Notes:** Each test point lies inside or next to its dev range. A→B is higher on test than dev (0.347 vs 0.309), within noise for 228 septic patients.

## 9. Policy table on test
- B2, labs as recorded: utility above, 9.4 (B) / 14.4 (A) labs per patient-day.
- NONE: 0.301 / 0.154 / 0.347 / 0.284; losing labs costs 0.046 / 0.146 / 0.067 / 0.099.
- B0: 0.030 / 0.064 / 0.055 / 0.030; partial NEWS2: 0.004 / 0.044 / 0.070 / 0.059.
- Paired B2 − B0 utility: +0.24 to +0.36, every CI far from 0.

**Figure:** none (policy table from report §5.1).
**Notes:** No adherence column, because the guideline layer was not built. Seed spread of B2 utility on test: 0.005 / 0.032 / 0.002 / 0.022.

## 10. Transfer between hospitals (test)
- Hospital A: 0.414 with A in training (mix→A), 0.300 without (B→A), a drop of 0.114.
- Hospital B: 0.383 (mix→B) vs 0.347 (A→B), a drop of 0.036.
- B→A over-alarms: 89% of septic patients caught, but only 35% of non-septic patients never alarmed, 6.8 false-alarm hours per patient-day.

**Figure:** `docs/experiments/figures/m81-utility_calibration.png`
**Notes:** A threshold tuned on hospital B sits too low for hospital A. On dev the eval-side crossing was about 0.05 against a threshold of 0.013.

## 11. Calibration (test)
- Display probability: Platt map fitted on training-side out-of-fold scores; it never changes an alarm.
- ICI at most 0.009, but scaled Brier near 0: honest about scale, not a confident hourly forecast.
- A→B intercept −0.29 (over-predicts on B); B→A slope 0.78 (overconfident on A); mix closest to ideal.

**Figure:** `docs/experiments/figures/m81-reliability.png`
**Notes:** Recalibrating on the target hospital is the first fix before deployment. We did not do it, because it would fit on the evaluated hospital.

## 12. Alarm burden (test)
- Patient PPV 0.12–0.17; NNE at first crossing 5.8–8.6.
- 12.6–17.9 alarm episodes per detected septic patient.
- The 3-of-5 alert (from SepsisAI, not tuned) cuts episodes per caught case by 34–44%, at 6–10 points of septic patients caught and 0.004–0.043 utility.

**Figure:** none (burden table from report §6.2).
**Notes:** Low PPV follows from the base rate. Wong et al. 2021 report NNE 8 (first crossing) and 109 (every crossing) for the Epic Sepsis Model; that is a reference point, not a comparison.

## 13. Explanations (dev)
- Alarm card: score, threshold, display probability, top TreeSHAP drivers, lab ages, `ICULOS` shown apart.
- Offline checks pass: SHAP additivity in all 12 fits. Deleting the top-5 drivers clears 45–80% of alarms, against 10–14% for random features.
- One card shows an alarm resting on a lactate having been drawn, not on its normal value: the ordering signal.

**Figure:** `docs/experiments/figures/m82-reliability.png` (or one example card from the M8-2 run, if shown live).
**Notes:** Explanations show why the model alarmed, not whether it is right (Jabbour et al. 2023). They were checked on dev only.

## 14. How this compares with published work
- Rank 1 (2019): 0.430 in pooled CV, 0.360 on the hidden test including hospital C. Our mix 0.383–0.414 and cross-hospital 0.300–0.347 on test, measured differently.
- SepsisAI reports AUROC 0.94–0.96 on the same data, under different conditions:
  - pooled hospitals;
  - a 50%-septic test set (432/432) or a 34-septic prevalence set;
  - onsets < 4 h and stays < 8 h excluded;
  - an LSTM on 4-h windows.
- Neither is like for like with our per-hospital, natural-prevalence, utility-based test.

**Figure:** none (comparison table from report §7.2).
**Notes:** SepsisAI gives no CIs, calibration or explanations. We borrowed its 3-of-5 alert as a fixed secondary operating point.

## 15. Limitations and next steps
- No hospital C; no target-hospital recalibration; no usability test with people; no guideline layer (M7).
- REDUCE and the M9-1 skip rules are dev-only; B→A over-alarms; the ordering signal still enters through `hours_since_<panel>`.
- Next: train without reliance on ordering (varied masking), a lab policy that transfers, M7 rules, and a clinician usability test.

**Figure:** none.
**Notes:** Everything is reproducible from tag `final-eval-v1`. Without the data, `uv sync` and the fast check run. Every experiment command needs the PhysioNet files.
