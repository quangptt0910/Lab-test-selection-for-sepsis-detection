# Plan: M9-2, one-time test addendum for the BAND action layer

Status: approved 2026-12-08 (two-sided BAND, RANDOM with 3 seeds at q 0.5, KEEP_ALL check). Work on `develop`, no new branch or tag. Pre-registered by the commit of this plan on `develop`, before any test part is read.

## Why
The final system's action layer is AS_RECORDED + BAND (advisory). BAND was kept on dev only (`docs/experiments/m9-1-lab-skip.md` §3, frozen at `m9-1-frozen`). This addendum tests it once on the locked test parts so the action layer has a test result, as the risk model does (M8-1). It is a second, pre-registered use of the test parts (ADR-0004), reported as an addendum to M8-1, never mixed into its numbers.

## What is frozen (no change after this plan)
- **Source run:** `final-b2-s0` (tag `final-eval-v1`): the risk model, its thresholds and its out-of-fold training-side scores. Not refitted.
- **BAND:** two-sided (`side: both`), drop share q = 0.5, the config of r-band-002. δ per fit is computed by the same frozen rule (the (1 − q)-quantile of the training side's out-of-fold distances, clipped at 0) from `final-b2-s0`'s training side, and recorded in `band_check.json`. For A→B and B→A the training side and threshold equal b2-001's, so δ must equal the frozen δ of `m9-1-freeze.md`; a difference above 1e-9 stops the run.
- **Comparator:** RANDOM_DROP at q 0.25, 0.5 (seeds 0, 1, 2) and 0.75, plus KEEP_ALL, as on dev.
- **Success rule (identical to dev, `docs/plans/m9-1-lab-skip.md`):** BAND is confirmed if its utility beats RANDOM interpolated at BAND's labs per patient-day by more than RANDOM's q 0.5 seed spread in at least 2 of 4 setups (A→B, B→A, mix→A, mix→B), with detected share and critical results missed no worse at the same labs. Guideline-protected skip share is reported, not gated.
- **Outcome either way is reported.** If BAND fails on test, the action layer is reported as AS_RECORDED with BAND as a dev-only, test-failed hint. No rerun, no retuning.

## Runs (one job at a time; about 15 min each, from the NONE test replay's 13 min)
| id | policy |
|---|---|
| final-r-keep | KEEP_ALL (sanity: must equal `final-b2-s0`'s test utility) |
| final-r-band | BAND_SKIP, q 0.5, side both |
| final-r-rnd-s0 / s1 / s2 | RANDOM_DROP q 0.5, seeds 0 / 1 / 2 |
| final-r-rnd-025, final-r-rnd-075 | RANDOM_DROP q 0.25, 0.75 |

Seven runs, about 2 h. Each appends one LOG row (eval `test`).

## Code (test-first, then taster and leakage-reviewer)
1. **Guard** (`run_policies.check_final_replay`): a final replay may also run KEEP_ALL, BAND_SKIP and RANDOM_DROP, only when the config sets `addendum: m9-2` and names this plan (`addendum_plan`), the plan file is tracked and unchanged since its commit, the source run's tag (`final-eval-v1`) is an ancestor of HEAD, the tree is clean, every config and source file is tracked, and the ids start with `final-`. NONE keeps its current rule unchanged. Each refusal gets a test.
2. **δ check:** for a final BAND replay, refuse if δ of A→B or B→A differs from the frozen δ given in the config.
3. **Skip safety on test** (`sepsis.replay.clinical`): load the test record for a final run (by its `meta.json` eval `test`), dev otherwise. Tested on toy tables.
4. **Configs:** `configs/replay_final_*.yaml`, each with `final_eval: true`, `addendum: m9-2`, `addendum_plan: docs/plans/m9-2-band-test-addendum.md` and the frozen δ.
5. **Comparison:** the equal-labs table is computed by a committed script (`sepsis.eval.equal_labs`, from the M9-1 scratch script) reading `scores.json` and the safety backfill, so the test numbers are reproducible.

## Sequence
1. Approve this plan → commit it on `develop`.
2. Build the code (cook), review (taster, leakage-reviewer), commit on `develop`.
3. Run the seven replays from that clean commit, one at a time, then the safety backfill and the equal-labs table.
4. Report: `docs/experiments/m9-2-band-test.md`, then the final report §4.5 and §5 (action layer), slides and the freeze document.
