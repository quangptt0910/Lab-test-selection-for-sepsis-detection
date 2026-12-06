# Plan: M8-1 final evaluation (issue #66)

Score the frozen system once on A-test and B-test (20% of each hospital, locked since M0). Settled in a design session (three rounds, 2026-12-05) and scope-reviewed against the deadline (about 5 days to the final presentation). About 26 hours of work.

## The frozen system
| Part | Frozen as |
|---|---|
| Risk model | b2-001's config: LightGBM on U1 − U0, core features, panel-draw masking 0.3, seed 0. Kept by the M3-3 keep rule; b2-003 was not seed-repeated and its gain is within the B→A seed spread. |
| Fit | A→B: all of A-dev. B→A: all of B-dev. mix: one model on all of A-dev + B-dev. |
| Threshold | Tuned on out-of-fold scores over the stored folds of that training side. Mix gets one threshold for both hospitals (the hospital is never an input, ADR-0002). |
| Lab policy | AS_RECORDED (the M6 check was not met); NONE as the floor. |
| Code | One tagged commit, `final-eval-v1`, clean tree; the tag only after the owner's yes. |

## Runs on test (once)
| Id | What | Purpose |
|---|---|---|
| `final-b2-s0` | b2-001 | primary result |
| `final-b2-s1`, `final-b2-s2` | b2-011, b2-012 configs (seeds 1, 2) | spread only; nothing is chosen from them |
| `final-b0` | B0 rules (`configs/b0_rules.yaml`) | rule reference; paired CI B2 − B0 |
| `final-r-none` | NONE replay on `final-b2-s0` | test evidence that labs are worth ordering |

- **AS_RECORDED is not replayed.** With a reveal delay of 1 it predicts exactly like the risk run (M5-2: equal to b2-001 in every setup), so its test utility is `final-b2-s0`'s. Its labs per patient-day are counted directly from the test patients' recorded draws. Lost: onset agreement on test.
- **REDUCE / RANDOM_DROP are not run on test** (about 12 h for the new mix draw targets, replay and review). The mix→B finding is reported as dev-only, with its test confirmation pre-registered but not run for time.
- Setups: A-dev → B-test, B-dev → A-test, (A-dev + B-dev) → A-test and B-test, reported separately, never merged. LOG rows carry split `test`.

## Measures
- From the official scorer: utility (normalized), AUROC, AUPRC, accuracy, F-measure.
- Sensitivity and specificity at the frozen threshold, per hour and per patient.
- Prediction time per patient-hour (from the runner's recorded predict seconds), for scalability.
- Patient-bootstrap 95% percentile CIs, 2000 resamples stratified by septic, per setup, on utility and AUROC; paired CI on B2 − B0. Utility per resample from per-patient parts (a ratio of sums), tested equal to the official scorer on the full sample. The seed spread of the three B2 runs is reported beside the CIs, never mixed in.
- Septic counts beside every number (B-test: 228 septic patients; A-test: 358).
- **Fixed now, computed afterwards from saved outputs (M8-2 code):**
  - calibration on the primary run: Platt map logit P = a + b·score fitted to `SepsisLabel` on training-side out-of-fold scores only, weight-0 hours excluded; calibration-in-the-large, slope, ICI/E50/E90, Brier and scaled Brier, reliability curve;
  - burden: alarm PPV, number needed to evaluate (first crossing and every crossing), share of patients ever alarmed, re-alarm rate, false alarms per patient-day, lead time.
  No method changes after test numbers are seen.
- Every test number is set next to b2-001's dev number for the same setup (descriptive; the dev numbers are optimistic because they chose b2-001).

## Code (test-first, then taster and leakage-reviewer)
1. `src/sepsis/eval/final_eval.py` + `configs/final_eval.yaml`:
   - guards: clean tree and HEAD tag `final-eval-v1`; refuse any final id already in the LOG;
   - before any test patient is loaded: refit A→B and B→A and require dev predictions equal to b2-001's (`refit.check_against_run`, atol 1e-9); this also proves the generic single-plan path that builds the pooled mix model;
   - pooled mix: the runner's `_plan` on all of A-dev + B-dev (OOF threshold over the 5 stored folds, then one model on all);
   - train sides from dev, eval sides from test (`final_eval=True`);
   - saves test predictions, alarms and training-side OOF scores; writes run folders and LOG rows.
2. `run_policies`: a `final_eval: true` replay flag, allowed only with a final source run (NONE).
3. Pure functions for sensitivity/specificity, per-hour runtime and the fast bootstrap.
4. Tests on hand-built tables: the guards; a dev-only caller cannot load test (`final_eval=True` only from these two entry points); bootstrap on the full sample equals the scorer; toy end-to-end run.

## Crash rule
A crashed run may be rerun unchanged (same tag and config) without looking at partial numbers. A code fix needs a new tag. Both are disclosed in the report.

## Days
| Day | Work |
|---|---|
| 1 | Final-eval code test-first, sensitivity/specificity and runtime; start M8-2 calibration (`sepsis.eval.calibration`) |
| 2 | M8-2 calibration, burden metrics and bootstrap; NONE replay flag; reviews |
| 3 | TreeSHAP alarm cards; freeze; owner's yes for the tag; run B0, the three B2 seeds and NONE overnight (about 2–3 h) |
| 4 | Calibration, burden and CIs on the saved test outputs; demo viewer on dev patients |
| 5 | M8-3 report and slides |

## Out of scope
Any tuning after test results; REDUCE on test (stretch only if day 3 ends early); M7; changes to b2-001.

## Decision log
- Before the session: b2-001 as the risk model; seeds 1–2 for spread; B0 as reference.
- Round 1: single pooled mix refit; pre-test refit equality check; methods fixed now, computed later from saved outputs; guards; crash rule; bootstrap CIs; ids and the `test` split label.
- Round 2: one generic plan path proven on A-dev; one mix threshold; replays only on the primary run; tag without waiting for M8-2 demo work; dev-vs-test comparison.
- Round 3 (after the scope review): REDUCE / RANDOM_DROP on test dropped (round 2's new mix draw targets withdrawn); no AS_RECORDED replay; lighter guards; fast exact bootstrap; AUPRC, sensitivity/specificity and per-hour runtime added; the day order above.
- After the code review (owner, 2026-12-05):
  - Extra guards: untracked code or configs refused; each final config must equal its reference run's stored config (b2-001, b2-011, b2-012, b0-001) and the threshold grid b2-001's; the single-plan path must reproduce b2-001's A→B threshold.
  - Per-patient detection: a septic patient is detected when its first alarm with dt ≥ −12 has dt ≤ 3 (the scorer's window, as `lead_detected_share`). On b2-001 dev predictions this gives 0.665 / 0.899 / 0.828 / 0.757 (A→B / B→A / mix→A / mix→B) against 0.690 / 0.918 / 0.850 / 0.777 for "any alarm during the stay"; the gap is patients alarmed only more than 12 h before onset, which the scorer does not reward. The window definition is primary; the any-alarm share is reported beside it under its own name.
  - CIs (same 2000 resamples): utility, AUROC, AUPRC, patient sensitivity (detected share), patient specificity, patient-level PPV (detected septic ÷ every alarmed patient, so septic patients alarmed only outside dt −12…+3 count as alarmed but not caught; changed after the round-2 leakage review, which found the first form inflated PPV; NNE = 1/PPV from its bounds), false-alarm hours per non-septic patient-day, calibration intercept, slope, Brier and scaled Brier; paired B2 − B0 for utility, AUROC, AUPRC and sensitivity. Point estimates only: median lead time (p25–p75), per-hour sensitivity/specificity, ICI/E50/E90 and the reliability curve, labs per patient-day, runtime, the any-alarm share. The Platt map is fitted once on training-side OOF scores and never refitted per resample.

## Slice 4 (owner, 2026-12-05): before the tag
Committed so far: 3f9b791. Everything below is fixed before `final-eval-v1`; none of it is tuned on test.

1. **ICI / E50 / E90** (point estimates, no CI). `statsmodels` becomes a project dependency. On each setup's scored hours: LOWESS of the label on the display probability (`statsmodels.nonparametric.lowess`, `frac` and `delta` fixed in `configs/final_eval.yaml`; `delta` set so ~400k hours run in seconds), then ICI = mean |smoothed − predicted|, E50 / E90 = its median / 90th percentile (Austin & Steyerberg 2019). Hand-worked test on a perfectly calibrated toy (ICI 0) and a shifted one.
2. **Alert persistence ("3 of 5"), secondary operating point.** From the saved alarms, no refit: an *alert* at row t when at least 3 of rows t−4 … t are alarms (window counts rows, ADR-0005). x = 3 and w = 5 are taken from SepsisAI (Gupta et al. 2024) and fixed, not tuned. Scored by the official scorer and the same bootstrap; reported next to the primary alarm, never replacing it. Reported on dev for b2-001 first (descriptive).
3. **NEWS reference.** A rule model `news_score` = sum of the five available NEWS2 components (Resp, O2Sat, SBP, HR, Temp; consciousness and supplemental O2 are not in the data, so it is a *partial* NEWS2; a missing vital scores 0, like PartialSOFA). Two operating points: the threshold tuned on training-side OOF like B0, and the fixed clinical trigger ≥ 5. Dev run `news-001` first (LOG row, all three setups), then `final-news` on test with `news-001` as its reference.
4. **Saved models**, in each final run's setup folder (gitignored, never committed):
   - `model.txt`: LightGBM's text format (`Booster.save_model`), human-readable;
   - `model.joblib`: the pickled `Booster`, binary, fast to load; LightGBM and Python versions in `meta.json`;
   - `model.json` for the rule models (B0, NEWS): weights and threshold;
   - `calibration.json`: threshold, Platt a and b, the setup and the training side;
   - sha256 of every file in `meta.json`.
   Test: both reloaded LightGBM files predict exactly what the in-run model predicted on the toy test rows.

## Slice 5 (owner, 2026-12-06): the test-side analysis driver, before the tag
Every analysis of the test outputs is code under `final-eval-v1`, so "no method change after test numbers" can be checked from the tag.

`uv run python -m sepsis.eval.final_report configs/final_eval.yaml` reads the finished final run folders and writes `experiments/runs/final-report/` (gitignored, via `.partial`; analysis, no LOG row). Nothing is refit or tuned; no model is loaded.

1. **Guards** (as `final_eval`): HEAD carries the tag, clean tree, no untracked src/configs; every input run folder exists, has `meta.json` with `eval: test` and the same tag; the output folder does not exist. It is the third unlocker of the test labels (`final_eval=True`), added to the AST allow-list test; it loads only the labels (`SepsisLabel`, hospital) and cleaned records of the test patients, which AS_RECORDED's labs per patient-day need. It also loads the dev labels (dev path, no unlock), which the stored-vs-refit Platt check and the out-of-fold utility calibration need.
2. **Per run, setup and LOG key** (A_to_B, B_to_A, mix_A, mix_B, never merged), reusing `sepsis.eval.m82.analyse_setup` (generalised so its patient check is "scored rows are the run's eval part, out-of-fold rows are dev"):
   - `final-b2-s0`: every `bootstrap.measures` of `configs/final_eval.yaml` (2000 resamples) on the display probability, AUROC/AUPRC on the raw score, the 3-of-5 alert as a secondary point, burden of alarm and alert, ICI/E50/E90 and the reliability curve, utility calibration. The Platt map is the one stored in `<setup>/calibration.json`; it must equal the refit from the run's out-of-fold rows (`platt_from_oof`), and a `platt: null` setup gets no calibration measures.
   - `final-b0`, `final-news`: the alarm measures and AUROC/AUPRC on the same draws; paired B2 − B0 of `bootstrap.paired`. `final-news` also gets the fixed trigger score ≥ 5 (`operating_points.news_trigger`) as a secondary point.
   - `final-b2-s1`, `final-b2-s2`: utility and AUROC points from `scores.json`; seed spread = max − min over s0–s2, reported beside the CIs.
   - `final-r-none`: utility and labs per patient-day from its `scores.json`, next to AS_RECORDED (= `final-b2-s0`, labs counted from the records).
3. **Dev vs test**: each test number next to its dev number (each final run's `reference` run: b2-001, b2-011, b2-012, b0-001, news-001; scores and `m82-dev/measures.json` when present), descriptive.
4. **Outputs**: `measures.json`, `burden.json`, `calibration/` (per setup, reliability and utility-calibration CSVs), `summary.csv` (one row per run × LOG key, with patient and septic counts, and the per-hour sensitivity/specificity and seconds per patient-hour from each run's `measures.json`), figures (forest plot of utility and AUROC with CIs for B2/B0/NEWS per LOG key, dev point beside; reliability per setup; utility calibration), `meta.json` (sha, tag, input run ids and their meta hashes, wall seconds).
5. **Tests** (hand-built final run folders, no real data): the guards; refusing a dev run as input; the stored-vs-refit Platt check; NEWS ≥ 5 equals `score > 4` on integer scores; paired difference on the same draws; seed spread; the AST allow-list updated; an end-to-end toy run writes every output.

Out of scope: explanations on test (the offline checks and cards stay on dev patients; the saved models are not loaded), REDUCE on test.
