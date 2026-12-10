# M9-2: one-time test addendum for BAND

**Verdict: BAND is not confirmed on test.** It passes the success rule in 1 of 4 setups (mix→B); the rule needs 2. The final system's lab policy stays AS_RECORDED (labs as the clinicians ordered them). A BAND hint may be shown only as a labelled research feature, never as a validated one.

- Plan, pre-registered before any test part was read: `docs/plans/m9-2-band-test-addendum.md` (commit `8db9d2c`). Code and pinned configs: `bfea4b1`. LOG rows: `40ad440`.
- Source run `final-b2-s0` (the M8-1 final model, not refitted), test parts A-test and B-test. This is the second and last pre-registered use of the test parts (ADR-0004); its numbers are an addendum to M8-1 and never mixed into M8-1's tables.
- BAND as frozen in M9-1 (`docs/experiments/m9-1-freeze.md`): two-sided, q 0.5, the frozen δ per fit, the frozen thresholds.

## 1. Runs

| Run | Policy | A→B | B→A | mix→A | mix→B | Labs/pt-day A→B / B→A / mix→A / mix→B |
|---|---|---|---|---|---|---|
| final-r-keep | KEEP_ALL | 0.347 | 0.300 | 0.414 | 0.383 | 9.4 / 14.4 / 14.4 / 9.4 |
| final-r-band | BAND, q 0.5 | 0.329 | 0.308 | 0.410 | 0.362 | 3.2 / 8.5 / 7.0 / 3.3 |
| final-r-rnd-s0 | RANDOM q 0.5, seed 0 | 0.322 | 0.312 | 0.400 | 0.347 | 4.7 / 7.2 / 7.2 / 4.7 |
| final-r-rnd-s1 | RANDOM q 0.5, seed 1 | 0.336 | 0.322 | 0.404 | 0.321 | 4.7 / 7.2 / 7.2 / 4.6 |
| final-r-rnd-s2 | RANDOM q 0.5, seed 2 | 0.313 | 0.314 | 0.411 | 0.311 | 4.7 / 7.2 / 7.2 / 4.7 |
| final-r-rnd-025 | RANDOM q 0.25 | 0.330 | 0.297 | 0.410 | 0.371 | 7.0 / 10.8 / 10.8 / 7.0 |
| final-r-rnd-075 | RANDOM q 0.75 | 0.305 | 0.310 | 0.393 | 0.307 | 2.3 / 3.6 / 3.6 / 2.3 |

Source: `experiments/LOG.md`, rows final-r-keep … final-r-rnd-075.

**Replay check passed.** KEEP_ALL reproduces `final-b2-s0`'s test utility exactly (0.347 / 0.300 / 0.414 / 0.383).

## 2. Success rule (same as dev)

From `docs/experiments/m9-1-lab-skip.md` §3: at q 0.5, BAND's utility must beat RANDOM interpolated at BAND's labs per patient-day by more than RANDOM's q 0.5 seed spread. Detected share and critical results missed must be no worse than RANDOM by more than RANDOM's seed spread of that measure. A setup passes only if all three hold; the verdict needs 2 of 4 setups.

Command: `uv run python -m sepsis.eval.equal_labs configs/equal_labs_m92.yaml`

| Setup | Labs/pt-day | ΔU (margin) | Δ detected (margin) | Δ critical missed (margin) | Δ protected skips (reported only) | Pass |
|---|---|---|---|---|---|---|
| A→B | 3.2 | +0.0178 (0.0224) | +0.0254 (0.0132) | −0.0085 (0.0043) | −0.0135 | no: ΔU inside the seed spread |
| B→A | 8.5 | −0.0011 (0.0106) | +0.0168 (0.0196) | **+0.0043** (0.0033) | −0.0217 | no: more critical results missed |
| mix→A | 7.0 | +0.0054 (0.0113) | +0.0155 (0.0112) | −0.0001 (0.0033) | −0.0259 | no: ΔU inside the seed spread |
| mix→B | 3.3 | **+0.0475** (0.0363) | +0.0957 (0.0175) | −0.0011 (0.0044) | −0.0313 | **yes** |

Output: `passes in 1 of 4 (mix_B): not confirmed`.

Positive Δ means BAND is higher than RANDOM at equal labs. For critical missed and protected skips, lower is better.

## 3. Skip safety on the test record (q 0.5)

Command: `uv run python -m sepsis.replay.clinical final-r-band final-r-rnd-s0 …`

| Policy | Draw rows skipped | Critical results missed | Guideline-protected skips | Septic patients detected |
|---|---|---|---|---|
| BAND | 0.684 / 0.406 / 0.512 / 0.672 | 0.090 / 0.062 / 0.061 / 0.097 | 0.114 / 0.085 / 0.070 / 0.093 | 0.658 / 0.866 / 0.802 / 0.732 |
| RANDOM seed 0 | 0.402 / 0.331 / 0.331 / 0.399 | 0.088 / 0.060 / 0.060 / 0.092 | 0.164 / 0.100 / 0.098 / 0.159 | 0.645 / 0.835 / 0.782 / 0.684 |
| KEEP_ALL | 0 | — | — | 0.693 / 0.888 / 0.818 / 0.789 |

Setups in the order A→B / B→A / mix→A / mix→B. Shares of critical and protected are over skipped draws; the equal-labs comparison in §2 interpolates RANDOM to BAND's labs.

## 4. What it means

- **BAND is not worse than random skipping, and not clearly better.** Its utility is never below RANDOM at equal labs by more than the seed spread, it detects more septic patients in every setup, and it skips fewer guideline-protected draws. But only mix→B clears the utility margin.
- **Dev and test agree on the size of the gain, not on the verdict.** A→B gives +0.018 on both; on test, RANDOM's seed spread is wider (0.022), so the same gain no longer counts.
- **B→A is BAND's weak setup on both parts:** a tie on dev, and slightly more critical results missed on test.
- **There is little room for any lab policy.** KEEP_ALL uses 9.4 labs per patient-day for 0.347 in A→B; RANDOM at q 0.75 uses 2.3 for 0.305. A policy can only gain inside that gap, and the run-to-run noise is of the same size.

## 5. Consequences

- The final system's lab policy is AS_RECORDED. No learned or rule-based lab policy is validated on test (VoI failed M6, REDUCE was dev-only, BAND is not confirmed here).
- A BAND hint in the demo must be labelled "research feature: helped on development data, not confirmed on the locked test set", must never block an order, and must not be presented as saving tests.
- The test parts are now used twice (M8-1 and this addendum). No further test replays are planned.
- Future work (not run): a patient-centred skip target (is the next value abnormal or changed), with guideline never-skip rules enforced; prospective or silent evaluation of lab hints.
