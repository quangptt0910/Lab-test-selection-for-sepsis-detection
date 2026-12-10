# Hourly sepsis decision support on PhysioNet/CinC 2019: final report

*Status: final. Test numbers come from the one-time evaluation of the locked test parts (tag `final-eval-v1`, `docs/experiments/m8-1-final-evaluation.md`). Every other number is from dev patients and is labelled dev. A run id in brackets, e.g. [final-b2-s0], points to a row of `experiments/LOG.md`. Vocabulary follows `CONTEXT.md`.*

## Abstract

ICU patients who become septic need early action, but every alarm and every lab draw has a cost. We built an hourly decision-support prototype on the PhysioNet/CinC 2019 data (hospitals A and B). It has three planned parts: a **risk model** that alarms when sepsis is near, an **action model** that chooses which lab panel to order next (or WAIT), and a **guideline layer**. We validate it by **replay**: each patient record is re-run hour by hour, with labs hidden until the system requests them. We built and evaluated the first two parts. The guideline layer was not built.

The risk model is LightGBM trained on the utility gain of an alarm (the 2019 rank-1 recipe), without lab count or missingness features. On the locked test parts, under the official normalized utility, it scores **0.347** [0.290, 0.400] (A→B), **0.300** [0.261, 0.337] (B→A), **0.414** [0.376, 0.455] (mix→A) and **0.383** [0.332, 0.433] (mix→B) [final-b2-s0]. It beats a SIRS + PartialSOFA rule (B0) by +0.24 to +0.36 utility, with paired 95% CIs far from 0. A learned lab policy did not beat the clinicians' own ordering at equal lab use on dev, so the final system uses labs as recorded. A later dev-only review (M9-1) found that skipping draws at hours whose risk score is far from the threshold beats random skipping in 3 of 4 setups, but no skip rule tested was safe on both critical results and guideline-protected draws. A one-time test addendum (M9-2) did not confirm BAND: it passed 1 of 4 setups. Hiding all labs costs 0.05–0.15 test utility. The weakest setup is B→A: a threshold tuned on hospital B over-alarms on hospital A.

## 1. Problem and data

**Task.** For every patient-hour t, output a risk score from data up to t. An **alarm** is raised when the score is strictly above a frozen threshold.

**Data.** PhysioNet/CinC 2019 training sets A and B, from two hospital systems: hourly vitals, 26 labs, demographics and `SepsisLabel`. The challenge's hidden hospital C is not available.

| | Hospital A | Hospital B |
|---|---|---|
| Dev patients (septic %) | 16,268 (8.8%) | 16,000 (5.7%) |
| Test patients (septic) | 4,068 (358) | 4,000 (228) |

Sources: `docs/eda/README.md` (dev), `docs/experiments/m8-1-final-evaluation.md` (test).

**Label.** `SepsisLabel` is already shifted: it is 1 from 6 h before clinical onset. So t_sepsis = first label-1 row + 6, and we never shift it again.

**Endpoint.** The challenge's official **normalized utility**, from the unmodified scorer in `third_party/` (hash-checked on every run; ADR-0007). It rewards an alarm by its timing relative to onset. 0 means never alarm and 1 the best possible. A missed alarm near onset costs up to 40 times more than a false alarm (`docs/Report_on_risk_models.md` §1). AUROC and AUPRC are secondary.

**The hospitals differ** (`docs/experiments/m3-3-baselines.md` §2, from the dev EDA):
- 36.7% of A records start after ICU hour 1, against 6.4% in B, so `ICULOS` means something different per hospital.
- Charting density and test timing differ.
- Blood pressures are lower in A (MAP 78.7 vs 86.3).
- A has more septic patients (8.8% vs 5.7%).

![Hospital shift (dev EDA)](../eda/figures/hospital_shift.png)

## 2. Protocol

**Split once, by patient** (ADR-0004). Each hospital is split into dev (80%) and test (20%), stratified by septic. The split file `data/splits/split.csv` is committed and fingerprint-checked; experiments never re-split.

**Three setups**, all reported, never merged:

| Setup | Train and tune on | Evaluate on | Reading |
|---|---|---|---|
| A→B | A-dev | B | pessimistic (new hospital) |
| B→A | B-dev | A | pessimistic (new hospital) |
| mix | A-dev + B-dev, nested 5-fold CV | each held-out fold, reported for A and B patients separately (mix→A, mix→B) | optimistic |

**Training side only.** Every fitted statistic comes from the training side: fill values, the alarm threshold, the Platt map, λ. The threshold is tuned on out-of-fold predictions with the scorer's own utility, then frozen (ADR-0007).

**One scoring and logging path** (ADR-0008). One command runs, scores and logs an experiment. Each run writes one append-only LOG row. A change is kept only if its mix mean over seed repeats beats the reference by more than the seed spread, and neither A→B nor B→A drops by more than 0.01.

**No ordering features** (ADR-0002). No lab counts, missing/present patterns or "measured this hour" flags. In replay, which labs exist is decided by our own policy, so those features would describe the policy, not the patient. Lab recency (`hours_since_<panel>`) is allowed. Training hides each panel draw with probability 0.3, so the model learns to work on partial views.

**Locked test.** The test parts were read once, from tag `final-eval-v1` on a clean tree. Code guards refuse a dirty tree, an untagged HEAD, a final id already in the LOG, or a config that differs from its dev reference run. Before any test patient was loaded, the refit had to reproduce b2-001's dev predictions and its A→B threshold.

**Crash rule.** A crashed run may be resumed unchanged from the same tag without looking at partial numbers; a code fix needs a new tag. One crash happened: `final-b0` was fully written, then the process crashed while printing "→" to a cp1252 console. Nothing was rerun. The remaining steps were resumed on the same tag with `PYTHONIOENCODING=utf-8` and no code change (`docs/experiments/m8-1-final-evaluation.md`, Disclosure).

## 3. Risk model

### 3.1 The ladder (dev)

| Model | What it is | A→B | B→A | mix→A | mix→B | AUROC (mean of 4) |
|---|---|---|---|---|---|---|
| B0 [b0-001] | fixed sum of SIRS count and PartialSOFA, tuned threshold | 0.055 | 0.078 | 0.096 | 0.055 | 0.654 |
| Partial NEWS2 [news-001] | five NEWS2 vital components, tuned threshold | −0.007 | 0.063 | 0.089 | 0.047 | 0.629 |
| B1 [b1-001] | logistic regression on `SepsisLabel` | 0.224 | 0.293 | 0.332 | 0.268 | 0.752 |
| **B2 [b2-001]** | LightGBM on U1 − U0 (rank-1 recipe) | **0.309** | **0.314** | **0.426** | **0.363** | **0.807** |

B2 follows the rank-1 recipe (ADR-0001): forward-fill, `ICULOS`, raw values, PartialSOFA and its 24 h change, shock index, BUN/creatinine, rolling vital max/min and `hours_since_<panel>`, trained to regress U1 − U0. It beat B0 and B1 in all four columns (`docs/experiments/m3-3-baselines.md`).

### 3.2 What was kept or dropped (dev)

- **B2 tuning.** Five one-change variants (bagging, slower learning, fewer leaves, larger leaves, no `hours_since_<panel>`) were tried [b2-002 … b2-006]. None passed the keep rule, so b2-001 stayed the tuned B2. Removing `hours_since_<panel>` [b2-006] cost A→B 0.023 and gained B→A 0.022: the feature carries hospital-specific ordering behaviour (`docs/experiments/m3-3-baselines.md` §3).
- **Signatures (B3) dropped.** Over three seeds, the best signature set raised the mix mean by +0.0026, below the required margin of 0.0054 (the larger mix-mean seed spread) [b3-002, b3-011, b3-012 vs b2-001, b2-011, b2-012]. The signatures took 13–15% of the model's SHAP mass but mostly replaced columns it already had (`docs/experiments/m4-1-signatures.md`).
- **Seed noise.** The B→A seed spread of b2-001 is 0.031 on dev [b2-001, b2-011, b2-012]. Any single-seed change smaller than that is not read as a gain.

### 3.3 The ordering diagnostic (dev, analysis only)

ADR-0002 allows an analysis with the forbidden columns, never a model. Adding lab counts and just-revealed flags to b2-001 at `lab_masking_p = 0` changed utility by −0.000 (A→B) and +0.007 (B→A), within seed noise (`docs/experiments/m3-3-baselines.md` §5). This is a null result for the cross-hospital setups only. It does not measure the within-hospital ordering signal, and part of that signal is already reachable through `hours_since_<panel>` and LightGBM's NaN branches (§9).

### 3.4 What the model uses (dev)

`ICULOS` ranks first in both cross-hospital directions; `hours_since_ABG` ranks second (`docs/experiments/m3-3-baselines.md` §4). Higher temperature, heart rate, shock index, FiO2 and BUN raise risk; lower MAP and O2Sat raise it. Six top features flip direction between A→B and B→A, among them `HospAdmTime` and `hours_since_LACTATE`. A leakage review found no leakage behind these flips; they reflect differences between the hospitals.

## 4. Lab ordering in replay (dev)

The replay engine steps all patients through each hour: view → risk → alarm → policy → reveal. A requested panel reveals the recorded values in its look-back window from the next row (ADR-0006, ADR-0009). Each replayed patient is scored by a refit that never trained on them, with that setup's frozen threshold. The threshold is not re-tuned per policy.

### 4.1 Baseline policies (M5-2)

| Policy [id] | A→B | B→A | mix→A | mix→B | Labs per patient-day (mean of 4) |
|---|---|---|---|---|---|
| ALL [r-all-001] | 0.309 | 0.314 | 0.426 | 0.363 | 168.0 |
| AS_RECORDED [r-asrec-001] | 0.309 | 0.314 | 0.426 | 0.363 | 11.6 (B 9.1, A 14.1) |
| NONE [r-none-001] | 0.268 | 0.166 | 0.337 | 0.262 | 0.0 |

- **The replay is exact.** ALL reproduces b2-001 in every setup. This hard check is built into the CLI, which refuses to log otherwise.
- **AS_RECORDED equals ALL** at 5–8% of the requests. 92–94% of ALL's requests find nothing new or nothing at all (`docs/experiments/m5-2-baseline-policies.md`).
- **Labs are worth 0.04–0.15 utility.** The largest loss is B→A (−0.148).

### 4.2 The VoI policy (M6-2)

A value-of-information (VoI) model per panel predicts how much a request would change the utility of the alarm decision (ADR-0010, ADR-0011). Each hour the policy orders the panel with the largest VoI − λ × cost, or WAITs.

| Policy [id] | A→B | B→A | mix→A | mix→B | Labs per patient-day (mean of 4) |
|---|---|---|---|---|---|
| VoI two-part, λ = 0 [r-voi-001] | 0.274 | 0.319 | 0.396 | 0.315 | 10.8 |
| VoI sign split on soft gain, λ = 0 [r-voi-002] | 0.270 | 0.320 | 0.385 | 0.296 | 8.0 |
| λ sweep [r-voi-004 … r-voi-007] | 0.267–0.270 | 0.173–0.290 | 0.349–0.384 | 0.269–0.295 | 0.4–4.2 |

- **The first VoI policy has lower utility than AS_RECORDED in 3 of 4 setups** [r-voi-001]; only B→A is higher (0.319 against 0.314).
- **The first VoI models ranked no better than chance.** In the VoI screen, 36 of 49 AUTOC estimates were below 0 (`docs/experiments/m6-2-voi-policy.md` §2).
- **The best target/model arm ranks only weakly.** Its picked panel is worth about 2.5× a random panel, but only about 5% of the best panel's value (§3 of the same report).
- **Most VoI requests are unavailable**: 52–73% of requests at λ = 0 found no value in the look-back window [r-voi-001, r-voi-002].
- **Shape of the λ curve.** It is flat at NONE's level in A→B and plateaus below AS_RECORDED in mix.

### 4.3 The reduction policy (M6-3)

To make every decision observable, the question changed to: at each draw the clinicians made, keep or drop (ADR-0012)? REDUCE keeps a draw when its predicted keep value exceeds λ, with λ set on the training draws to drop a share q. Its pre-registered baseline is RANDOM_DROP at the same burden. KEEP_ALL reproduced b2-001 exactly [r-keep-001].

At q = 0.5 (3-seed means; random interpolated to REDUCE's labs per patient-day; `docs/experiments/m6-3-reduction.md` §3):

| Setup | REDUCE utility | Labs/pt-day | Random at same labs | Difference | Margin (seed spread) | Pass |
|---|---|---|---|---|---|---|
| A→B | 0.2740 | 5.16 | 0.2836 | −0.0096 | 0.0024 | no |
| B→A | 0.3187 | 8.49 | 0.3225 | −0.0038 | 0.0053 | no |
| mix→A | 0.4145 | 6.19 | 0.4103 | +0.0042 | 0.0106 | no |
| mix→B | 0.3490 | 3.82 | 0.3214 | **+0.0276** | 0.0135 | **yes** |

Runs: [r-red-001 … r-red-003], [r-rnd-001 … r-rnd-003]; q 0.25 and 0.75 single runs [r-red-004, r-rnd-004, r-red-005, r-rnd-005].

- **REDUCE beat random drop only in mix→B.** It used 3.8 labs per patient-day against 9.1 for the clinicians' ordering, at utility 0.349 against 0.363. The rule needed 2 of 4 setups.
- **A→B is a clear loss.** The screen had found no learnable panel in this setup.
- **λ does not transfer.** At q = 0.5, REDUCE drops 40–43% of eval-side draws across hospitals and 56–58% in mix.

### 4.4 The utility plane and the M6 check

![M6 policies on the utility vs labs-per-patient-day plane (dev)](../experiments/figures/m6-plane.png)

**The M6 check is not met.** No M6 policy reaches AS_RECORDED's utility with fewer labs in A→B, mix→A or mix→B. In B→A several points lie above AS_RECORDED with fewer labs, but RANDOM_DROP at q = 0.5 scores highest of all there (0.327 at 7.0 labs per patient-day, 3-seed mean [r-rnd-001 … r-rnd-003]). In that setup the risk model may score slightly better with some labs hidden at random, so these points are not evidence for a useful policy. The gap over AS_RECORDED (0.013) is smaller than the B→A seed spread of b2-001 (0.031) (`docs/experiments/m6-3-reduction.md` §3a).

The M6-2 report (§8) called the check "partly met". M6-3 revised that to "not met" once random drop was seen to score higher in the same setup.

**Consequence for the final system.** The lab policy is AS_RECORDED, with NONE as the floor. REDUCE is reported as a dev-only finding for mix→B. It was not run on test.

### 4.5 Lab skip review after the final evaluation (M9-1, dev)

After the final evaluation, M9-1 tried cheaper skip signals in the same reduction framing: at each clinician draw, keep or skip (`docs/experiments/m9-1-lab-skip.md`, ADR-0014 accepted, plan `docs/plans/m9-1-lab-skip.md`). The risk model and its thresholds are unchanged (b2-001), so §5 still stands. Dev only, one seed per arm.

- **BAND** skips every panel drawn at an hour whose risk score is far from the frozen threshold (two-sided; **BAND_LOW**: only far below it).
- **STABLE** skips a panel that a per-panel LightGBM classifier expects to be unchanged from its last value. **STABLE_BAND** needs both.
- Each arm at drop share q 0.25, 0.5 and 0.75, against RANDOM_DROP at equal labs per patient-day.

![M9-1 lab skip policies on the utility vs labs-per-patient-day plane (dev)](../experiments/figures/m91-plane.png)

**The success rule** (fixed in the plan before any run): at q 0.5, utility above RANDOM interpolated at the same labs per patient-day by more than RANDOM's seed spread, in at least 2 of 4 setups, with detected share and critical results missed no worse.

| Arm (q 0.5) | Setups passed | ΔU vs RANDOM, A→B / B→A / mix→A / mix→B | Why |
|---|---|---|---|
| **BAND** [r-band-002] | **3 of 4, kept** | +0.018 / −0.003 / +0.012 / +0.037 | B→A is a tie |
| BAND_LOW [r-band-005] | 0 of 4 | +0.015 / +0.011 / +0.012 / +0.039 | misses more critical results in every setup |
| STABLE [r-stab-002] | 0 of 4 | −0.001 / −0.004 / −0.002 / +0.010 | utility tie at q 0.5 |
| STABLE_BAND [r-stab-004] | 1 of 4 | +0.004 / +0.002 / −0.000 / +0.010 | skips only 0.07–0.21 of draws |

**Skip safety** (shares of skipped draws, q 0.5, `m9-1-lab-skip.md` §4):

| Policy | Critical results missed | Guideline-protected skips |
|---|---|---|
| RANDOM [r-rnd-001] | 0.089 / 0.061 / 0.062 / 0.090 | 0.151 / 0.099 / 0.095 / 0.153 |
| BAND | 0.089 / 0.064 / 0.061 / 0.097 | 0.101 / 0.085 / 0.072 / 0.085 |
| BAND_LOW | 0.105 / 0.076 / 0.072 / 0.108 | **0.046 / 0.027 / 0.032 / 0.032** |
| STABLE | **0.039 / 0.022 / 0.015 / 0.026** | 0.256 / 0.146 / 0.114 / 0.249 |

The stability classifiers rank well on the eval side (AUROC 0.70–0.97 per panel), but a cut fitted on A skips only 0.18 of B's draws instead of 0.5, and A's TROPONIN model is constant (AUROC 0.50).

**Reading.** The distance of the risk score from its threshold, one number per hour with no model of the lab, beats random skipping where the VoI models of M6 did not. The labs it saves are labs the risk model does not need, not labs the patient does not need: no arm is safe on both measures. BAND_LOW avoids guideline-protected draws and skips critical results; STABLE does the opposite. The never-skip rules are measured, not enforced, and were drafted for this review.

### 4.6 BAND on the test parts (M9-2, one-time addendum)

BAND was tested once on the locked test parts, with the success rule, runs and settings fixed in a plan committed before any test part was read (`docs/experiments/m9-2-band-test.md`, plan `docs/plans/m9-2-band-test-addendum.md`). KEEP_ALL reproduces `final-b2-s0`'s test utility exactly.

| Setup | Labs/pt-day | ΔU vs RANDOM (margin) | Pass |
|---|---|---|---|
| A→B | 3.2 | +0.018 (0.022) | no: inside the seed spread |
| B→A | 8.5 | −0.001 (0.011) | no: more critical results missed (+0.004, margin 0.003) |
| mix→A | 7.0 | +0.005 (0.011) | no: inside the seed spread |
| mix→B | 3.3 | +0.048 (0.036) | yes |

**BAND is not confirmed (1 of 4).** It is never worse than random skipping on utility, and it detects more septic patients in every setup, but it is not clearly better. The gap any lab policy can win is small: on test, KEEP_ALL uses 9.4 labs per patient-day for 0.347 in A→B, and RANDOM at q 0.75 uses 2.3 for 0.305. The final system keeps AS_RECORDED; a BAND hint may be shown only as a labelled research feature.

**Expected decision change (EDC), offline screen.** EDC forecasts the lab's value and counts how often a plausible value would flip the next-hour alarm. It ranks next-hour flips far better than BAND (AUTOC 0.14–0.16 against 0.03–0.05), but not the 12-hour utility gain: it passed the pre-registered gate in 1 of 4 setups (2 needed), so it was not replayed (`m9-1-lab-skip.md` §8). BAND remains the skip rule.

## 5. Final evaluation on test

**Frozen system** (`docs/plans/m8-1-final-evaluation.md`): b2-001's config (seed 0), refit on all of each setup's dev training side. The threshold and the Platt map come from training-side out-of-fold scores. Mix is one pooled model with one threshold for both hospitals. Lab policy: AS_RECORDED. CIs are 95% percentiles over 2000 patient resamples, stratified by septic. Every measure and every paired difference uses the same draws.

### 5.1 Policy table (test)

Utility per setup [CI where computed], AUROC per setup, and labs per patient-day (B patients / A patients). There is no guideline adherence column, because the guideline layer was not built (§9).

| Policy | A→B | B→A | mix→A | mix→B | AUROC A→B / B→A / mix→A / mix→B (mean of 4) | Labs per patient-day |
|---|---|---|---|---|---|---|
| **B2, labs as recorded** [final-b2-s0] | **0.347** [0.290, 0.400] | **0.300** [0.261, 0.337] | **0.414** [0.376, 0.455] | **0.383** [0.332, 0.433] | 0.813 / 0.764 / 0.814 / 0.853 (0.811) | 9.4 / 14.4 |
| B2, NONE (no labs) [final-r-none] | 0.301 | 0.154 | 0.347 | 0.284 | per setup not reported (0.775) | 0 |
| B0 rules [final-b0] | 0.030 [−0.024, 0.087] | 0.064 [0.028, 0.100] | 0.055 [0.013, 0.097] | 0.030 [−0.024, 0.087] | 0.679 / 0.596 / 0.596 / 0.679 (0.637) | not a lab policy |
| Partial NEWS2, tuned threshold [final-news] | 0.004 [−0.047, 0.055] | 0.044 [0.022, 0.067] | 0.070 [0.041, 0.101] | 0.059 [0.014, 0.105] | 0.650 / 0.602 / 0.602 / 0.650 (0.626) | none needed (vitals only) |

- **AS_RECORDED was not replayed on test.** With a reveal delay of 1 it predicts exactly like the risk run (M5-2), so its utility is [final-b2-s0]'s. Its labs per patient-day are counted from the test patients' recorded draws.
- **NONE is a point comparison**, with no CI.
- **B0 has equal A→B and mix→B values.** A rule score is fixed, so its AUROC on one hospital is the same in every setup. B0's tuned thresholds also coincide for A→B and mix→B.
- **B0's B→A beats its mix→A** [final-b0]. The LOG flags this as a red flag. For a rule with no fitted weights, only the threshold differs between the two setups.

### 5.2 Forest plot, paired differences and seed spread (test)

![Test utility and AUROC with 95% CIs, dev point beside](../experiments/figures/m81-forest.png)

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| B2 − B0 utility, paired | +0.317 [0.252, 0.379] | +0.236 [0.192, 0.282] | +0.359 [0.312, 0.410] | +0.353 [0.293, 0.413] |
| B2 − B0 AUROC, paired | +0.134 [0.107, 0.162] | +0.169 [0.143, 0.195] | +0.219 [0.195, 0.243] | +0.174 [0.148, 0.199] |
| B2 AUPRC | 0.079 [0.064, 0.101] | 0.094 [0.079, 0.118] | 0.116 [0.097, 0.145] | 0.121 [0.100, 0.149] |
| B2 seed spread, utility / AUROC (seeds 0–2) | 0.005 / 0.002 | 0.032 / 0.008 | 0.002 / 0.004 | 0.022 / 0.002 |
| B2 utility, dev [b2-001] | 0.309 | 0.314 | 0.426 | 0.363 |

Seed runs: [final-b2-s0, final-b2-s1, final-b2-s2]. The seed spread is reported beside the CI, never mixed into it. Seeds 1 and 2 were used only to measure spread; nothing was chosen from them.

- **Test agrees with dev.** Each test point lies inside or next to the dev point's range. A→B is higher on test than on dev (0.347 vs 0.309), within noise for 228 septic patients.
- **B→A is the least stable setup**, with a seed spread of 0.032 on test and 0.031 on dev.

### 5.3 From mix to cross-hospital

On test, the score on a hospital drops when that hospital is left out of training: A from 0.414 (mix→A) to 0.300 (B→A), a drop of 0.114; B from 0.383 (mix→B) to 0.347 (A→B), a drop of 0.036 [final-b2-s0]. On dev the drops were 0.112 and 0.054 (`docs/experiments/m3-3-baselines.md` §2). Hospital A loses more in both, which fits the hospital differences in §1.

## 6. Calibration, burden and explanations

### 6.1 Calibration (test)

The raw score is a utility regression, not a probability. For display we map it with a Platt map, p = σ(a + b × score), fitted once on the training side's out-of-fold scores. The display probability never changes an alarm (ADR-0013). It is the probability that this hour carries `SepsisLabel` 1, not a patient-level risk.

![Reliability per setup (test)](../experiments/figures/m81-reliability.png)

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| Intercept | −0.287 [−0.384, −0.193] | −0.030 [−0.160, 0.094] | 0.089 [−0.022, 0.195] | −0.078 [−0.167, 0.002] |
| Slope | 1.041 [0.931, 1.190] | 0.784 [0.683, 0.920] | 0.951 [0.827, 1.100] | 1.189 [1.076, 1.368] |
| ICI / E50 / E90 | 0.009 / 0.007 / 0.013 | 0.007 / 0.003 / 0.011 | 0.009 / 0.006 / 0.023 | 0.008 / 0.006 / 0.017 |
| Scaled Brier | 0.016 [−0.005, 0.036] | −0.002 [−0.053, 0.040] | 0.032 [−0.005, 0.058] | 0.046 [0.031, 0.062] |

Source: `docs/experiments/m8-1-final-evaluation.md` §3. ICI, E50 and E90 follow Austin & Steyerberg (2019) and are point estimates.

- **Absolute error is small, and so is the information over the base rate.** ICI is at most 0.009, but scaled Brier is near 0. The hourly probability is honest about scale; it is not a confident forecast.
- **The cross-hospital pattern seen on dev repeats.** A→B over-predicts on B (intercept −0.29). B→A is overconfident on A (slope 0.78). Mix is closest to ideal.
- **Utility calibration.** The raw score's realised U1 − U0 crosses 0 near the tuned threshold on the training side. For B→A on the eval side the crossing sits far to the right of the threshold (dev: about 0.05 against a threshold of 0.013; `docs/experiments/m8-2-calibration-usability.md` §2). The test figure shows the same shift.

![Utility calibration (test)](../experiments/figures/m81-utility_calibration.png)

### 6.2 Alarm burden (test)

Each cell reads **alarm → 3-of-5 alert**. The alert is a fixed secondary operating point borrowed from SepsisAI (Gupta et al. 2024): an alert at row t when at least 3 of rows t − 4 … t are alarms. It was never tuned.

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| Septic caught in time | 0.693 [0.632, 0.750] → 0.596 | 0.888 [0.855, 0.919] → 0.818 | 0.818 [0.779, 0.858] → 0.754 | 0.789 [0.737, 0.842] → 0.711 |
| Non-septic never alarmed | 0.757 → 0.839 | **0.348** → 0.419 | 0.622 → 0.704 | 0.752 → 0.820 |
| Patient PPV (NNE at first crossing) | 0.147 (6.8) → (5.5) | 0.116 (8.6) → (8.4) | 0.172 (5.8) → (5.1) | 0.161 (6.2) → (5.2) |
| False-alarm hours per non-septic patient-day | 1.65 | **6.76** | 2.93 | 1.88 |
| Alarm episodes per detected septic patient | 13.1 → 7.3 | 17.9 → 11.9 | 12.6 → 7.3 | 12.7 → 7.5 |
| Utility | 0.347 → 0.327 | 0.300 → 0.296 | 0.414 → 0.402 | 0.383 → 0.340 |
| Median lead, detected (p25–p75), h | 12 (3–12) | 12 (7–12) | 12 (6–12) | 9 (3–12) |

Source: `docs/experiments/m8-1-final-evaluation.md` §2. "Caught in time" means the first alarm at dt ≥ −12 falls at dt ≤ 3, the scorer's window, so lead time is capped at 12 h.

- **B→A over-alarms.** It catches 89% of septic patients, but only 35% of non-septic patients are never alarmed, with 6.8 false-alarm hours per patient-day.
- **Repeated alarms dominate the burden.** The 3-of-5 alert cuts episodes per detected case by 34–44%. In exchange it catches 6–10 points fewer septic patients in time and loses 0.004–0.043 utility.
- **PPV is low for every model.** About 1 in 6–9 alarmed patients becomes septic, which follows from the base rate. For reference, Wong et al. (2021) report an NNE of 8 at first crossing and 109 at every crossing for the Epic Sepsis Model. Their population and horizon differ, so this is not a comparison.
- **Partial NEWS2 at its fixed clinical trigger ≥ 5** reaches 0.059–0.070 utility. It alarms about half or more of non-septic patients (never-alarmed share 0.36–0.46) and catches 0.64–0.66 of septic patients.

### 6.3 Explanations (dev)

Explanations were built and checked on dev patients only (`docs/experiments/m8-2-calibration-usability.md` §4). They were not rerun on test.

- **Alarm card.** It shows the raw score, the frozen threshold and the display probability. It lists the top TreeSHAP drivers, with labs shown next to their age (`hours_since_<panel>`) and `ICULOS` shown apart. It also shows the change since the previous hour.
- **Lab card (light).** It lists the panels in view and, per panel, a drop what-if: would the alarm flip had the latest draw been dropped?
- **Offline checks, all passed.**
  - SHAP additivity holds in all 12 fits, with a maximum error ≤ 1.2e−15.
  - Setting the top-5 drivers to missing lowers the score by 0.067–0.100 on average, against 0.008–0.015 for 5 random features.
  - That deletion clears the alarm in 45–80% of alarm hours, against 10–14% for random features.
- **What the cards show honestly.**
  - `ICULOS` can dominate a score.
  - In one example the alarm rests on a lactate having been drawn an hour earlier, not on its normal value (1.95 mmol/L). That is the ordering signal, seen in a single patient.
  - Explanations show why the model alarmed, not whether it is right (Jabbour et al. 2023).

![Reliability per setup (dev)](../experiments/figures/m82-reliability.png)

### 6.4 Scalability (test)

Prediction takes about 2 µs per patient-hour for B2 and about 0.3 µs for the rules. A full refit on 16,000–32,000 patients takes 3–6 s per model (`docs/experiments/m8-1-final-evaluation.md` §5). The slow part is the replay engine: a replay config took 2.5–4 hours on CPU during dev (`docs/future-work.md` §5).

## 7. Comparison with published work

### 7.1 The 2019 rank-1 team

Morrill et al. ("Can I get your signature?") reported 0.430 utility in 5-fold CV on pooled A + B and 0.360 on the challenge's hidden test set, which includes the unseen hospital C (ADR-0001; `docs/research/1_CanIgetyoursignature_The-Signature-Based-Model-for-Early-Detection-of-Sepsis-From-EHR-in-the-ICU.md`). Our mix→A on test (0.414) is close to their CV number; our mix→B (0.383) is lower (as on dev, `docs/experiments/m3-3-baselines.md` §6). Our cross-hospital 0.300–0.347 is the nearest analogue to their hidden test. These numbers are not like for like:

- **Pooled vs per-hospital.** They report one pooled number. We report each hospital separately.
- **No ordering features.** Their features include measurement counts (ADR-0002). Ours do not, and we train with lab masking.
- **Threshold.** Ours is tuned on training-side out-of-fold scores only and frozen.
- **Hospital C.** Their test includes hospital C; ours cannot.

### 7.2 SepsisAI (Gupta et al. 2024)

SepsisAI uses the same PhysioNet data and reports AUROC 0.94–0.96. Its numbers are not comparable with ours, for these reasons:

| | SepsisAI | This project |
|---|---|---|
| Hospitals | A and B pooled | per hospital, plus cross-hospital setups |
| Test set | a "balanced" set with 50% septic patients (432/432), or a 34-septic prevalence set | every test patient at natural prevalence (358 of 4,068 septic in A-test, 228 of 4,000 in B-test) |
| Exclusions | early onsets (< 4 h) and stays < 8 h removed | none |
| Model input | LSTM on 4-h windows of 21 features, missing values set to −1 | LightGBM on hourly feature rows from the view |
| Endpoint | AUROC | official normalized utility; AUROC secondary |
| Uncertainty, calibration, explanations | not reported | patient-bootstrap CIs, calibration, TreeSHAP cards |

- **Exclusions remove the hard cases.** Dropping early onsets and short stays removes the patients who are hardest to catch in time.
- **AUROC depends on the test-set mix.** A balanced test set and pooled hospitals change what the number measures, so its scale differs from our hourly AUROC at natural prevalence.
- **No transfer between hospitals is measured.** Pooling means SepsisAI's numbers say nothing about transfer to a new hospital.
- **What we borrowed.** We borrowed its 3-of-5 alert rule as a fixed secondary operating point (§6.2).

## 8. What the project shows

1. **A utility-trained gradient-boosting model beats bedside rule scores by a wide margin** on patients never used in development. It beats B0 in every setup (paired CIs above 0) and partial NEWS2 by a similar margin (unpaired CIs).
2. **Transfer between hospitals is the main weakness.** Leaving a hospital out of training costs utility, and a threshold tuned on B over-alarms on A.
3. **Labs carry signal for the risk model.** Hiding them costs 0.05–0.15 test utility.
4. **A learned lab-ordering policy did not beat the clinicians' ordering** at equal lab use across hospitals on dev. Draw-level VoI beat random drop in one setup of four (mix→B) on dev.
5. **The risk score itself is a better skip signal than a learned VoI** (M9-1, dev), **but not confirmed on test** (M9-2). BAND beats random skipping at equal labs in 3 of 4 setups on dev and in 1 of 4 on test. Utility alone is not enough to judge a skip rule: the arm with the best utility (BAND_LOW) misses more critical results than random, and the arm that misses the fewest (STABLE) skips the most guideline-protected draws.

## 9. Limitations

- **No hospital C.** A-test and B-test come from the same hospitals as the dev data used to choose what to keep. The test numbers estimate transfer between these two hospitals, not to a new one (ADR-0004).
- **Partial rule references.** NEWS2 lacks consciousness and supplemental O2. B0 lacks bands. Both score a missing vital as normal.
- **No target-hospital recalibration.** It would fit on the evaluated hospital, which the protocol forbids. It is the first fix before any deployment.
- **No usability test with people** (#98 F). Replay assumes clinicians act on every alarm. It cannot measure trust, workload or overrides.
- **No guideline layer (M7).** The Surviving Sepsis Campaign rules (FORCE / BLOCK / PRIOR, ADR-0003) were not built, so there is no guideline adherence measure.
- **REDUCE is dev-only.** Its mix→B gain was not confirmed on test. Its margins are seed spreads from 3 seeds, with no patient bootstrap. The q 0.25 / 0.75 points and every VoI replay are single runs.
- **M9-1 is dev-only, one seed per arm.** Its keep margin is RANDOM's seed spread. The never-skip rules and critical cut-offs are drafts (the lactate ≥ 4 mmol/L cut-off lacks a verified quote), and they are measured, not enforced. The skip cut-offs do not transfer between hospitals.
- **B→A over-alarms** and is the least stable setup across seeds.
- **The ordering signal still enters through `hours_since_<panel>`.** ADR-0002 bans counts and missingness flags, but lab recency and LightGBM's NaN branch ("never ordered") still encode when clinicians ordered. Removing it moves A→B and B→A in opposite directions [b2-006]. On dev, random dropping of draws scores slightly above keeping them all in B→A (0.327, 3-seed mean [r-rnd-001 … r-rnd-003], against 0.314 [r-keep-001]), but the gap (0.013) is smaller than the 0.031 seed spread.
- **Dev numbers are optimistic.** The keep rules chose b2-001 on eval-side dev scores (`docs/experiments/m3-3-baselines.md` §3). Test is the honest number.

## 10. Future work

`docs/future-work.md` ranks the options. The main ones:
- **Stop relying on the clinicians' ordering pattern.**
  - Train with masking at a varied rate.
  - Train on policy-produced views.
  - Make training hospital-invariant.
- **A lab policy that transfers.**
  - A per-panel learnability gate.
  - A denser value target.
  - A per-panel λ.
- **The guideline layer (M7)**, with guideline adherence as a metric.
- **A skip rule safe on both measures** (M9-1, M9-2): a patient-centred skip target (is the next value abnormal or changed), with the never-skip rules enforced and verified critical cut-offs. The test parts are used up, so any new rule needs new data or a prospective, silent evaluation.
- **Evaluation.**
  - Patient-bootstrap CIs on policy differences.
  - More seeds.
  - Any third hospital.
  - Recalibration on the target hospital, with drift monitoring.
- **A formative usability test with clinicians**, including an error-exposure arm.

## 11. Reproducibility

**Code.** The tag `final-eval-v1` (commit 93ec1bf) holds the frozen system and every analysis of the test outputs. Run folders are gitignored. The only data file in git is the split file `data/splits/split.csv`.

**Without data:**
```bash
uv sync
uv run ruff check src tests; uv run ruff format --check src tests; uv run pytest -q -m "not slow"   # or: make check
```

**Data needed.** Every command below needs the PhysioNet files in `data/training_setA/` and `data/training_setB/`, which are not in git (see `README.md`):
```bash
uv run python -m sepsis.data.build_cache                                   # parquet cache
uv run python -m sepsis.data.make_split                                    # checks split.csv against its fingerprint
uv run python -m sepsis.eval.run_experiment configs/b2_lightgbm.yaml       # a dev run (here b2-001's config)
uv run python -m sepsis.replay.run_policies configs/replay_b2.yaml         # NONE / ALL / AS_RECORDED on dev
uv run python -m sepsis.eval.m82 configs/m82_dev.yaml                      # M8-2 dev calibration, burden, cards
uv run python -m sepsis.eval.final_eval configs/final_eval.yaml            # final test runs (tag only; refuses ids already logged)
uv run python -m sepsis.replay.run_policies configs/replay_final_none.yaml # NONE on test
uv run python -m sepsis.eval.final_report configs/final_eval.yaml          # test analysis and figures
```
The final commands refuse to run unless HEAD carries the tag and the tree is clean. They also refuse final ids already in the LOG, so the test runs cannot be repeated by accident.

## 12. References

- Austin PC, Steyerberg EW. The Integrated Calibration Index (ICI) and related metrics for quantifying the calibration of logistic regression models. *Stat Med* 2019;38(21):4051–4065.
- Gupta et al. 2024. SepsisAI (3-of-5 alert persistence; comparison in §7.2).
- Jabbour S, et al. 2023. Randomized vignette study of 457 hospitalists: explanations did not help clinicians recognise a biased model. https://pmc.ncbi.nlm.nih.gov/articles/PMC10731487
- Morrill J, Kormilitzin A, Nevado-Holgado A, Swaminathan S, Howison S, Lyons T. Can I get your signature? The signature-based model for early detection of sepsis from EHR in the ICU. Computing in Cardiology 2019.
- Wong A, et al. External validation of a widely implemented proprietary sepsis prediction model in hospitalized patients. *JAMA Intern Med* 2021. https://pmc.ncbi.nlm.nih.gov/articles/PMC8218233
- Yadlowsky S, et al. Evaluating treatment prioritization rules via rank-weighted average treatment effects (RATE). *JASA* 2025.
- PhysioNet/CinC Challenge 2019 data and official scorer (`third_party/evaluate_sepsis_score.py`).

Project sources: `docs/adr/0001`–`0013`, `docs/experiments/*.md`, `docs/future-work.md`, `experiments/LOG.md`.
