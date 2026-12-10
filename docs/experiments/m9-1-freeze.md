# M9-1 lab skip review: frozen final version (handoff)

Status: **frozen on 2026-12-08.** Nothing in M9-1 is tuned, rerun or extended after this point. This page is the single entry point for any agent or work section that builds the showcase, the demo or the report from M9-1. Results and reasoning: `docs/experiments/m9-1-lab-skip.md`. Decision: ADR-0014 (accepted). Plans: `docs/plans/m9-1-lab-skip.md`.

## 1. What M9-1 is, in one paragraph
The final system (M8-1, tag `final-eval-v1`) uses labs as the clinicians ordered them. M9-1 asked, on dev only, whether a simple rule can flag some of the clinicians' own lab orders as *unlikely to change the sepsis alert*. The rule never orders a lab and never blocks one. It reads only what is known when the order is placed: the current risk score of the frozen risk model b2-001, never the lab's result.

## 2. The frozen result
| Policy | What it does | Verdict (dev, q 0.5) |
|---|---|---|
| **BAND** (two-sided) | At an hour with clinician draws, flag every drawn panel when \|score − threshold\| > δ | **Kept on dev**: beats random skipping at equal labs in 3 of 4 setups [r-band-002]; not confirmed on test (M9-2: 1 of 4 setups, `docs/experiments/m9-2-band-test.md`) |
| BAND_LOW | Flag only when threshold − score > δ (far below) | Not kept: misses more critical results than random |
| STABLE | Flag a panel predicted to repeat its last value | Not kept: utility tie; skips the most guideline-protected draws |
| STABLE_BAND | STABLE and outside the low band | Not kept: 1 of 4 setups |
| EDC (screen only) | Share of forecast lab values that would flip the next-hour alarm | Not replayed: gate passed in 1 of 4 setups [edc-001]; strong on the next-row flip only |
| REDUCE (M6-3) | Learned VoI per draw | Not kept (M6-3) |

**No rule is safe on both safety measures** (critical results missed; guideline-protected draws skipped). See `m9-1-lab-skip.md` §4.

## 3. The frozen BAND artefact
Kept arm: `configs/replay_band_050.yaml`, run **r-band-002** (code `7c5c708`, clean tree), source risk run **b2-001**. δ is the 0.5-quantile of |score − threshold| over each fit's training-side draw rows (out-of-fold scores), so about half the training draws fall outside the band. Values from `experiments/runs/r-band-002/band_check.json` (gitignored; copied here):

| Setup (fit) | Threshold (frozen, b2-001) | δ (BAND, two-sided, q 0.5) |
|---|---|---|
| A→B | 0.008186 | 0.040881 |
| B→A | 0.012890 | 0.054324 |
| mix fold 0 | 0.008679 | 0.044893 |
| mix fold 1 | 0.010476 | 0.045650 |
| mix fold 2 | 0.010028 | 0.045111 |
| mix fold 3 | 0.006146 | 0.042064 |
| mix fold 4 | 0.011386 | 0.046983 |

The rule, for one patient at hour t with a clinician draw: `flag = abs(score_t - threshold) > delta`. score_t is b2-001's raw score from the view at t (labs revealed up to t − 1). The decision is per patient-hour: every panel drawn at that hour gets the same flag. Code: `sepsis.replay.reduce.BandSkipPolicy`, `band_distance`; δ fit: `sepsis.replay.voi_fit.band_training_distances`, `delta_for_skip_share`.

Reproduce: `uv run python -m sepsis.replay.run_policies configs/replay_band_050.yaml` (needs the b2-001 run folder; about 1 h, one job).

## 4. What a showcase may and may not claim
May claim (dev, one seed):
- "The distance of the risk score from its alarm line is a better skip signal than random skipping, and better than the learned VoI of M6, in 3 of 4 setups."
- "EDC predicts which order would flip the alert in the next hour (AUTOC 0.14–0.16 against 0.03–0.05 for BAND), but not the 12-hour utility."

Must not claim:
- that BAND is safe, or that a flagged lab is *not needed*. It is not needed **for the sepsis alert** only;
- that BAND is validated on test (the M9-2 addendum did not confirm it: 1 of 4 setups; a hint must be labelled "helped on development data, not confirmed on the locked test set");
- that BAND is part of the final evaluated system (it is not; `final-eval-v1` uses labs as recorded).

## 5. Open decisions left to the showcase/demo owner
1. **Above-the-line flags.** Two-sided BAND also flags orders when risk is far *above* the line, e.g. at an alarm, where labs are clinically needed (lactate in the hour-1 bundle). A display may suppress flags above the line. If it does, it is showing BAND's low side, which is close to BAND_LOW (not kept), and must say so.
2. **Never-skip rules.** `src/sepsis/guideline/rules/never_skip.yaml` (NSK-LACTATE-ALARM-01, NSK-LACTATE-REPEAT-01, NSK-SOFA-RENAL-01, NSK-SOFA-LIVER-01, NSK-SOFA-COAG-01) were *measured* in M9-1, not enforced. A display that enforces them shows an untested combination and must label it as such.
3. **Format.** Existing demo material is the M8-2 cards (`uv run python -m sepsis.eval.m82 configs/m82_dev.yaml` writes `experiments/runs/m82-dev/cards/*.json`: alarm card, lab card, score timeline for 4 dev patients). A BAND flag fits as one field on the lab card, or as a band shaded around the threshold on the score timeline. Nothing of this is built.
4. **Wording.** Suggested: "Sepsis risk is far from the alert line; this order is unlikely to change the sepsis alert." Never "skip this lab".

## 6. Known limits (all reported in `m9-1-lab-skip.md` §7)
- Dev only, one seed per arm; the keep margin is RANDOM's seed spread.
- δ is fitted on one hospital and applied to another; the realised skip share differs from 0.5.
- The lactate ≥ 4 mmol/L critical cut-off (`configs/stability.yaml`) is a `project_assumption` until checked word for word.
- `hours_since_<panel>` carries the clinicians' ordering pattern into the risk model (ADR-0002, ADR-0014).

## 7. Where everything is
| What | Where |
|---|---|
| Results, tables, safety, EDC | `docs/experiments/m9-1-lab-skip.md` (§3 success rule, §4 safety, §5 stability models, §8 EDC) |
| Plane figure | `docs/experiments/figures/m91-plane.png` (`uv run python -m sepsis.eval.plane configs/plane_m9.yaml`) |
| Final report section | `docs/report/final-report.md` §4.5 |
| Slide | `docs/report/slides-outline.md` slide 7b |
| Decision | `docs/adr/0014-lab-skip-band-and-stability.md` (accepted) |
| LOG rows | `experiments/LOG.md`: r-band-001…006, r-stab-001…004 |
| Configs | `configs/replay_band_*.yaml`, `replay_band_low_*.yaml`, `replay_stable_*.yaml`, `edc_screen.yaml`, `stability.yaml` |
| Code | `sepsis.replay.reduce` (BAND, STABLE), `sepsis.replay.stability_fit`, `sepsis.labels.stability`, `sepsis.replay.edc`, `sepsis.replay.edc_screen`, `sepsis.replay.clinical` (skip safety) |
| Run all M9-1 replays | `scripts/run_m91.ps1 -Batch band|band_low|stable -Jobs 1` (16 GB machine: one job) |
