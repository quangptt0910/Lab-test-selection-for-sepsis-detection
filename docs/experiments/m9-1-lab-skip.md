# M9-1: lab skip review (BAND, BAND_LOW, STABLE, STABLE_BAND) on b2-001

**Result:**
- **Under the pre-registered success rule only two-sided BAND is kept. It passes in 3 of 4 setups (A→B, mix→A, mix→B).** At q 0.5 it beats RANDOM_DROP at the same labs per patient-day by +0.018, +0.012 and +0.037 utility. Its detected share is higher and it misses no more critical results there. B→A is a tie (−0.003).
- **BAND_LOW (one-sided) has the best utility: it beats RANDOM by more than the seed spread in all 4 setups.** It fails the rule on safety: at q 0.5 it misses more critical results than RANDOM in every setup (+0.002 to +0.021 of skipped draws). It is the safest policy for the guideline: only 0.027–0.046 of its skips are guideline-protected, against 0.095–0.153 for RANDOM.
- **STABLE fails the utility part (0 of 4 at q 0.5) but solves the critical-result problem.** It misses 0.015–0.039 of its skipped draws as critical, against 0.061–0.090 for RANDOM, 2.5 to 4 times fewer. It is also the worst for the guideline: 0.11–0.26 of its skips are guideline-protected. At q 0.75 it is above RANDOM in all 4 setups (+0.009 to +0.019), but the rule is fixed at q 0.5.
- **STABLE_BAND skips little (0.07–0.21 of draws) and passes in 1 of 4 setups.** Requiring both conditions does not fix STABLE's guideline problem.
- **No single policy is safe on both measures.** BAND_LOW protects guideline draws because the patients they protect are high-risk. STABLE protects critical results because a critical value is rarely unchanged. Guarding STABLE with the never-skip rules is the obvious combination; it is not built (§7).
- **The skip share does not transfer between hospitals.** δ and the stability cut are fitted on the training side to skip a share q. The share they skip on the eval side ranges from 0.18 to 0.74 at q 0.5. All comparisons are therefore made at equal labs per patient-day, never at equal q.

**Conditions:**
- Dev results only (ADR-0004); the test parts were not touched.
- Source run b2-001 (B2 LightGBM): its models and frozen thresholds; the risk model is unchanged.
- One seed per arm; RANDOM_DROP has three at q 0.5. The keep margin is RANDOM's seed spread at q 0.5.
- The safety measures read the record and labels; they never feed a policy. The never-skip rules and the critical cut-offs are drafts (§5).
- Design: ADR-0014 (accepted). Frozen handoff for the showcase/demo: `docs/experiments/m9-1-freeze.md`. Plan: `docs/plans/m9-1-lab-skip.md`.

## 1. Runs
`uv run python -m sepsis.replay.run_policies configs/<config>.yaml`, one LOG row per run. BAND and BAND_LOW were run three at a time, STABLE one at a time (`scripts/run_m91.ps1 -Batch stable -Jobs 1`): four parallel STABLE runs ran out of memory on a 16 GB machine and wrote nothing.

| Config | Run | Policy | q |
|---|---|---|---|
| `replay_band_025` / `_050` / `_075` | r-band-001 / 002 / 003 | BAND (two-sided, \|score − threshold\| ≤ δ kept) | 0.25 / 0.5 / 0.75 |
| `replay_band_low_025` / `_050` / `_075` | r-band-004 / 005 / 006 | BAND_LOW (one-sided, threshold − score ≤ δ kept) | 0.25 / 0.5 / 0.75 |
| `replay_stable_025` / `_050` / `_075` | r-stab-001 / 002 / 003 | STABLE | 0.25 / 0.5 / 0.75 |
| `replay_stable_band_050` | r-stab-004 | STABLE_BAND (stable q 0.5, low band q 0.5) | 0.5 |

References from M6-3: NONE (r-none-001), KEEP_ALL (r-keep-001, equal to AS_RECORDED), RANDOM_DROP (r-rnd-004 at 0.25, r-rnd-001..003 at 0.5, r-rnd-005 at 0.75) and REDUCE (r-red-001..005).

## 2. Utility per run (LOG rows)

| id | policy | q | A→B | B→A | mix→A | mix→B | labs/pt-day A→B / B→A / mix→A / mix→B |
|---|---|---|---|---|---|---|---|
| r-none-001 | NONE | — | 0.268 | 0.166 | 0.337 | 0.262 | 0 |
| r-keep-001 | KEEP_ALL | — | 0.309 | 0.314 | 0.426 | 0.363 | 9.1 / 14.1 / 14.1 / 9.1 |
| r-rnd-004 | RANDOM | 0.25 | 0.295 | 0.316 | 0.425 | 0.348 | 6.8 / 10.5 / 10.5 / 6.8 |
| r-rnd-001..003 | RANDOM (mean) | 0.5 | 0.280 | 0.327 | 0.414 | 0.332 | 4.5 / 7.0 / 7.0 / 4.5 |
| r-rnd-005 | RANDOM | 0.75 | 0.272 | 0.319 | 0.398 | 0.300 | 2.3 / 3.5 / 3.5 / 2.3 |
| r-band-001 | BAND | 0.25 | 0.303 | 0.316 | 0.426 | 0.359 | 6.1 / 11.0 / 10.6 / 6.8 |
| r-band-002 | BAND | 0.5 | 0.293 | 0.320 | 0.426 | 0.348 | 3.0 / 8.3 / 6.9 / 3.1 |
| r-band-003 | BAND | 0.75 | 0.283 | 0.328 | 0.409 | 0.314 | 1.0 / 4.1 / 2.6 / 0.9 |
| r-band-004 | BAND_LOW | 0.25 | 0.302 | 0.318 | 0.426 | 0.360 | 5.2 / 12.8 / 10.8 / 5.9 |
| r-band-005 | BAND_LOW | 0.5 | 0.287 | 0.330 | 0.424 | 0.344 | 2.4 / 9.5 / 6.5 / 2.6 |
| r-band-006 | BAND_LOW | 0.75 | 0.270 | 0.313 | 0.388 | 0.296 | 0.9 / 5.2 / 2.5 / 0.9 |
| r-stab-001 | STABLE | 0.25 | 0.306 | 0.316 | 0.417 | 0.361 | 8.6 / 11.9 / 9.7 / 8.1 |
| r-stab-002 | STABLE | 0.5 | 0.298 | 0.320 | 0.412 | 0.352 | 7.5 / 8.0 / 6.8 / 6.0 |
| r-stab-003 | STABLE | 0.75 | 0.289 | 0.332 | 0.412 | 0.333 | 4.6 / 3.2 / 4.0 / 3.3 |
| r-stab-004 | STABLE_BAND | 0.5 | 0.307 | 0.317 | 0.425 | 0.362 | 8.1 / 13.1 / 11.1 / 7.4 |

![M9-1 plane](figures/m91-plane.png)

`uv run python -m sepsis.eval.plane configs/plane_m9.yaml` (LOG rows only). In A→B and mix→B, BAND lies above RANDOM along the whole curve and BAND_LOW from q 0.25 to 0.5; at q 0.75 BAND_LOW falls to RANDOM's level. STABLE lies between the BAND curves and RANDOM. REDUCE (M6-3) is below RANDOM in A→B, within its seed spread in B→A and mix→A, and above it only in mix→B, where it nearly matches BAND. In mix→A every policy is within about 0.01 of KEEP_ALL down to 6–7 labs per patient-day. In B→A all curves overlap: random dropping already scores above KEEP_ALL there (0.327 against 0.314), as in M6-3.

## 3. The success rule at equal labs per patient-day
The rule (plan, fixed before any run): an arm is kept if at q 0.5 its utility beats RANDOM's, interpolated at the arm's labs per patient-day, by more than RANDOM's seed spread in at least 2 of 4 setups, with detected share and critical results missed no worse at the same labs.

How it is computed:
- RANDOM's curve per setup: q 0.75, the 3-seed mean at q 0.5, q 0.25 and KEEP_ALL, interpolated linearly in labs per patient-day and clamped outside its range.
- For the two safety measures, KEEP_ALL is left out of the curve, because it skips nothing.
- "No worse" means not worse by more than RANDOM's seed spread of that measure.
- Inputs: `scores.json` of each run, plus the skip safety from `sepsis.replay.clinical`'s backfill. The script is analysis only, not committed. Margins are RANDOM's q 0.5 seed spreads.

Differences at q 0.5: arm minus interpolated RANDOM.

| Setup (margin U / det / crit) | Arm | labs | ΔU | Δ detected | Δ critical missed | Pass |
|---|---|---|---|---|---|---|
| A→B (0.0008 / 0.014 / 0.0017) | BAND | 3.0 | **+0.0182** | +0.035 | −0.010 | **yes** |
| | BAND_LOW | 2.4 | **+0.0148** | +0.024 | +0.0020 | no (critical) |
| | STABLE | 7.5 | −0.0013 | +0.008 | −0.039 | no |
| | STABLE_BAND | 8.1 | **+0.0038** | +0.014 | −0.051 | **yes** |
| B→A (0.0053 / 0.010 / 0.0007) | BAND | 8.3 | −0.0026 | +0.014 | +0.006 | no |
| | BAND_LOW | 9.5 | **+0.0108** | −0.007 | +0.021 | no (critical) |
| | STABLE | 8.0 | −0.0040 | +0.011 | −0.036 | no |
| | STABLE_BAND | 13.1 | +0.0022 | +0.005 | −0.037 | no |
| mix→A (0.0106 / 0.004 / 0.0014) | BAND | 6.9 | **+0.0124** | +0.032 | −0.0005 | **yes** |
| | BAND_LOW | 6.5 | **+0.0119** | +0.023 | +0.010 | no (critical) |
| | STABLE | 6.8 | −0.0015 | +0.003 | −0.047 | no |
| | STABLE_BAND | 11.1 | −0.0002 | −0.002 | −0.044 | no |
| mix→B (0.0135 / 0.002 / 0.0015) | BAND | 3.1 | **+0.0365** | +0.090 | −0.0003 | **yes** |
| | BAND_LOW | 2.6 | **+0.0386** | +0.065 | +0.008 | no (critical) |
| | STABLE | 6.0 | +0.0101 | +0.036 | −0.058 | no |
| | STABLE_BAND | 7.4 | +0.0103 | +0.024 | −0.063 | no |

**Verdict:**
- BAND: 3 of 4, **keep**.
- BAND_LOW: 0 of 4 (passes utility in 4 of 4 but fails on critical results missed in every setup).
- STABLE: 0 of 4.
- STABLE_BAND: 1 of 4.

The A→B utility margin (0.0008) is very small; BAND's lead there is 20 times it. A single seed per arm cannot show the arms' own spread.

At the other drop shares (single runs, not part of the rule), ΔU at q 0.25 / 0.75:
- BAND: A→B +0.012 / +0.011; B→A −0.000 / +0.007; mix→A +0.001 / +0.011; mix→B +0.012 / +0.014.
- BAND_LOW: A→B +0.017 / −0.002; B→A +0.003 / −0.010; mix→A +0.001 / −0.009; mix→B +0.019 / −0.005. At q 0.75 it skips 0.63–0.90 of draws and falls below RANDOM.
- STABLE: A→B +0.000 / +0.009; B→A +0.001 / +0.013; mix→A −0.005 / +0.013; mix→B +0.005 / +0.019. STABLE improves as it skips more, the opposite of BAND_LOW.

## 4. Skip safety at q 0.5
From `uv run python -m sepsis.replay.clinical <run ids>`, per setup A→B / B→A / mix→A / mix→B. The shares are of skipped draws.

| Policy | Skipped draw share | Critical results missed | Guideline-protected skips | Detected share |
|---|---|---|---|---|
| RANDOM (r-rnd-001) | 0.50 / 0.50 / 0.50 / 0.50 | 0.089 / 0.061 / 0.062 / 0.090 | 0.151 / 0.099 / 0.095 / 0.153 | 0.595 / 0.848 / 0.787 / 0.656 |
| BAND (r-band-002) | 0.67 / 0.41 / 0.51 / 0.66 | 0.089 / 0.064 / 0.061 / 0.097 | 0.101 / 0.085 / 0.072 / 0.085 | 0.617 / 0.876 / 0.818 / 0.706 |
| BAND_LOW (r-band-005) | 0.74 / 0.32 / 0.53 / 0.71 | 0.105 / 0.076 / 0.072 / 0.108 | 0.046 / 0.027 / 0.032 / 0.032 | 0.600 / 0.863 / 0.805 / 0.666 |
| STABLE (r-stab-002) | 0.18 / 0.43 / 0.51 / 0.34 | **0.039 / 0.022 / 0.015 / 0.026** | 0.256 / 0.146 / 0.114 / 0.249 | 0.643 / 0.871 / 0.788 / 0.730 |
| STABLE_BAND (r-stab-004) | 0.11 / 0.07 / 0.21 / 0.19 | 0.027 / 0.016 / 0.011 / 0.017 | 0.238 / 0.118 / 0.107 / 0.194 | 0.662 / 0.898 / 0.823 / 0.751 |

The measures:
- **Critical result missed:** the skipped draw's recorded value was critical. Either lactate ≥ 4 mmol/L, or a SOFA component point higher than the last value the replay view showed (`configs/stability.yaml`, `critical`).
- **Guideline-protected skip:** a never-skip rule protected the draw (`src/sepsis/guideline/rules/never_skip.yaml`, read on the view and alarms at or before the draw):
  - lactate within 3 h after the alarm first turns on (SSC, measure lactate when sepsis is suspected);
  - lactate within 2–4 h after a lactate > 2 mmol/L (SSC, remeasure if elevated);
  - CHEM, LFT or CBC when the last value of creatinine, bilirubin or platelets scored a SOFA point (`project_assumption`).

What the table shows:
- **BAND_LOW protects the guideline draws** because they belong to high-risk patients, and BAND_LOW never skips a draw above the threshold band. Its price is critical results: below the threshold the risk model does not see a lab coming back critical, and BAND_LOW skips most of those rows.
- **STABLE protects critical results**, because a critical value is rarely within tolerance of the previous one. Its price is the guideline: a protected repeat draw (a second lactate, a SOFA lab already abnormal) is often unchanged, so "stable" and "protected" overlap.
- **The two measures pull in opposite directions.** No single arm is better than RANDOM on both.
- **First draws:** every policy keeps 100% of first draws per panel, as designed. The exception is ABG under STABLE at q 0.75 in A→B (0.976): the classifier can score a first draw high even though its label can never be stable, and the cut is shared.

## 5. The stability models (STABLE, r-stab-002)
One LightGBM classifier per panel and fit, on the training side's draw-feature rows; `stability_check.json`. Eval-side figures per panel: base rate of stable draws, AUROC, AUPRC, Brier score, ICI.

| Panel | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| LACTATE | .37 / .88 / .75 / .14 / .04 | .50 / .91 / .89 / .12 / .08 | .50 / .93 / .93 / .10 / .02 | .37 / .90 / .78 / .13 / .01 |
| ABG | .26 / .81 / .53 / .17 / .11 | .55 / .72 / .70 / .27 / .22 | .55 / .78 / .79 / .19 / .01 | .26 / .83 / .58 / .15 / .03 |
| CHEM | .38 / .70 / .53 / .23 / .12 | .29 / .81 / .61 / .16 / .06 | .29 / .85 / .73 / .13 / .02 | .38 / .75 / .61 / .19 / .00 |
| CBC | .19 / .83 / .46 / .12 / .03 | .40 / .81 / .69 / .20 / .15 | .40 / .87 / .83 / .14 / .01 | .19 / .85 / .51 / .12 / .01 |
| LFT | .11 / .93 / .53 / .07 / .02 | .23 / .91 / .70 / .14 / .12 | .23 / .97 / .93 / .05 / .02 | .11 / .94 / .61 / .06 / .01 |
| COAG | .15 / .88 / .47 / .10 / .04 | .30 / .86 / .63 / .16 / .12 | .30 / .89 / .72 / .12 / .02 | .15 / .88 / .48 / .09 / .02 |
| TROPONIN | .20 / **.50** / .20 / .17 / — | .09 / .82 / .24 / .07 / .04 | .09 / .83 / .23 / .07 / .04 | .20 / .90 / .70 / .10 / .03 |

What the models show:
- **Stability is learnable from the feature row.** LACTATE, LFT and COAG reach AUROC 0.86–0.97 in every setup; ABG and CHEM are the weakest (0.70–0.85).
- **Calibration holds within a hospital mix and breaks across hospitals.** ICI is at most 0.04 in mix, but reaches 0.22 for ABG in B→A. Hospital A has more stable ABG and CBC draws than B (base rate 0.55 against 0.26, 0.40 against 0.19), so a cut fitted on one hospital skips a different share on the other. In A→B STABLE skips 0.18 of eval draws for a training share of 0.50.
- **TROPONIN in A→B is constant** (AUROC 0.50; out of fold 0.42). Hospital A has very few troponin draws, so the model has nothing to learn, and with one cut shared across panels B's troponin draws are never skipped. A limitation, not a bug.
- **Train/apply mismatch** (ADR-0014): the label compares with the previous *recorded* value; in replay the policy acts against the last *revealed* one. Measured on the replay (`stability_check.json`, `replay`), AUROC drops by 0.00–0.11 against the eval side (largest for ABG: 0.78 to 0.67 in mix→A), and calibration stays close in mix (ICI ≤ 0.07, ABG 0.12 in mix→A).

## 6. Reading
- The cheap signal wins on utility. The distance of the risk score from its frozen threshold, one number per draw row with no model of the lab, beats random skipping at equal burden in 3 of 4 setups (BAND) or 4 of 4 (BAND_LOW). The VoI models of M6 managed 1 of 4 (REDUCE, mix→B only). The skip decision mostly needs to know whether the alarm is close to changing, and the risk score already says that.
- The labs these policies save are labs the risk model does not need, not labs the patient does not need. The safety measures show the gap: BAND_LOW skips critical results the risk model cannot foresee, STABLE skips guideline repeat draws whose value is unchanged.
- B→A is flat for every policy. Hospital A's records score about the same with half their labs at random, so no skip policy can show an advantage there.
- For the demo, BAND is the policy the rule keeps. The card should show both measures, for example: "CHEM ordered: risk far from the threshold (BAND); likely unchanged (P = 0.9, STABLE); no guideline rule applies → consider skipping."

## 7. Limitations and next steps
- One seed per arm. A seed repeat of BAND and BAND_LOW at q 0.5 (two runs each, about 1 h each) would give their own spread.
- The never-skip rules are measured, not enforced, and are drafts. The lactate ≥ 4 mmol/L critical cut-off still lacks a verified quote. Enforcing the rules inside STABLE (skip only stable draws that no rule protects) is the combination §4 points to. It needs a new plan, because nothing is tuned after a run.
- δ and the stability cut do not transfer between hospitals; a cut on the eval side's own draws would leak.
- `hours_since_<panel>` still carries the clinicians' ordering pattern into the risk model (ADR-0014). The policies were run on b2-001 only.
- Tier 3 (the expected decision change screen) ran as a minimal offline screen: no-go (§8).
- Dev only. Whether to replay any lab policy on the test parts is a separate decision; the final evaluation (M8-1) evaluated the risk model only.

## 8. Tier 3: minimal EDC screen (offline, dev training side)
**EDC** (expected decision change) of a draw: the share of K = 10 plausible values of the lab whose alarm at t + 1 differs from the alarm without the draw. The values are a LightGBM forecast of the lab from the view before the draw, plus an out-of-fold residual from the training folds. Each draw is rescored with the out-of-fold refit of b2-001 and its frozen threshold. About 14,000 draws per fit (2,000 per panel), 7 fits, training side only. No replay, no LOG row.

`uv run python -m sepsis.replay.edc_screen configs/edc_screen.yaml` (screen `edc-001`, clean tree, about 45 min). Gate fixed before the run (ADR-0014 §5 plus the plan): in at least 2 of 4 setups, the lower 95% CI bound of EDC's AUTOC against `gain_h12` is above 0 **and** that of the paired EDC − BAND difference is above 0. A mix setup passes when both hold in at least 3 of its 5 outer folds.

**Verdict: no-go, 1 of 4 setups** (`summary.json`: `go: false`).

| AUTOC against `gain_h12` | EDC | BAND | EDC − BAND | Pass |
|---|---|---|---|---|
| A→B | 0.007 [−0.008, 0.021] | 0.012 [0.002, 0.021] | −0.005 [−0.018, 0.008] | no |
| B→A | 0.029 [0.010, 0.048] | 0.009 [0.001, 0.018] | +0.020 [0.003, 0.036] | yes |
| mix→A (mean of 5 folds; folds with lower bound > 0) | 0.017 (2) | 0.010 (2) | 0.007 (0) | no |
| mix→B | 0.020 (2) | 0.004 (0) | 0.016 (1) | no |

STABLE's AUTOC against `gain_h12` is about 0 in every setup.

**Against the next-row flip** (`flip_t1`, reported, not gated), EDC is strong: AUTOC 0.14–0.16 in every setup, against 0.03–0.05 for BAND and about 0 for STABLE. The EDC − BAND difference is above 0 in every setup and every mix fold.

**Forecaster quality.** Only 0.51–0.75 of recorded values fall inside the 10–90% sample interval (0.80 expected), so the samples are too narrow and EDC likely understates how often a lab could flip the alarm.

**Reading.** EDC predicts which skipped draw changes the decision at the next hour, but that signal fades over the 12-hour keep gain, the same sparse target that limited the M6 VoI models. It does not replace BAND, which stays the kept skip rule. Changing the gate or the truth after the run would be tuning, so the verdict stands. EDC remains a candidate for a forward-looking hint on the lab card ("this lab would change the alarm now"), which is a display, not a skip rule.
