# ADR-0014: Lab skip review: band rule, stability predictor, guideline and safety measures

Status: accepted (2026-12-08, M9-1: BAND kept on dev; STABLE, STABLE_BAND and EDC recorded as not kept). Builds on ADR-0012 (the reduction framing) and ADR-0003 (rule format). Plan: `docs/plans/m9-1-lab-skip.md`.

## Context
The action models of M6 learned the value of a lab from its effect on the alarm over 12 hours (ADR-0010, ADR-0011, ADR-0012). That target is non-zero for only 2–27% of draws. Neither the VoI policy nor REDUCE beat random dropping in at least 2 of 4 setups, and none was frozen, so the final system had no action part.

A narrower action is still useful: at each panel the clinicians ordered, say whether it is likely to add anything. On the training side, 21–25% of draws in the quartile nearest the threshold carry a non-zero keep gain, against 1–2% in the farthest quartile. So the distance of the risk from the threshold is a strong, model-free skip signal. Whether a panel will come back unchanged is a second, dense signal that needs no alarm label.

## Decision
1. **Keep the reduction framing.** Decisions are made only at the clinicians' draws, read through `bind` as panel sets only, never lab values, with a look-back of 1 (ADR-0012 §1–2). The policy cannot recommend a lab nobody ordered.
2. **BAND.** At a draw row t, skip every drawn panel when |score_t − threshold| > δ.
   - δ per fit is the quantile of |score − threshold| over the training side's draw rows, using out-of-fold scores at row t, that skips a share q of them (mix: per outer fold).
   - The threshold is each fit's frozen one.
   - δ comes from `delta_for_skip_share`, a sibling of `lambda_for_drop_share`, not that function itself: BAND cuts the (1 − q)-quantile of a distance and keeps ties at δ, so the training skip share is ≤ q.
   - δ is fitted on the source run's out-of-fold scores (training-time views, as recorded) and applied to replay scores (look-back-1 views). This is not a leak, but the realised skip share drifts from q; `band_check.json` records it per scored part.
3. **STABLE.**
   - The target is a label: every lab of the panel recorded at t is within max(abs_tol, rel_tol × |previous|) of its previous recorded value.
   - The tolerances are a `project_assumption`, fixed before any data is looked at. A first draw is never stable.
   - Per panel, a LightGBM classifier on the draw-feature rows, fitted on the training side; the cut per fit comes from out-of-fold P(stable).
   - STABLE_BAND skips only draws that are both stable and outside the band.
   - The classifiers are saved in the run folder (gitignored, sha256 in `meta.json`) for the demo card. This differs from ADR-0011.
4. **Guideline rules and safety are measured, not enforced.**
   - Never-skip rules live in `src/sepsis/guideline/rules/never_skip.yaml` (ADR-0003 format, one source and provenance per rule, with time windows). *Guideline-protected skips* is the share of skipped draws a rule would have kept.
   - *Critical results missed* is the share of skipped draws whose recorded value was critical.
   - Both read the record, so they are evaluation only. They are computed for every reduction run, old ones included, without rerunning.
   - Enforcing the rules inside the policy is future work: the rules read the view, which depends on earlier skips, so every reference would need rerunning.
5. **EDC is screened offline only.** The expected decision change through a lab forecaster gets a replay only in a later plan, and only if the lower CI bound of its AUTOC against the 12-hour keep gain is above 0 in at least 2 of 4 setups.
6. **Success.**
   - At q 0.5, an arm must beat RANDOM_DROP's curve at equal labs per patient-day by more than its seed spread in at least 2 of 4 setups.
   - It must be no worse in detected share or critical results missed at equal labs.
   - Dev only.

## Consequences
- The risk model and its thresholds are unchanged, so the final evaluation (M8-1) still stands.
- The action part is a skip review of the clinicians' orders. It saves labs; it does not raise the risk model's AUROC or utility.
- Skipping a subset of recorded draws is the case where the replay is unbiased (`docs/research/lab-ordering-methods.md` §3).
- δ and the stability cut are fitted on one hospital and applied to the other, so the realised skip share on the eval side differs from q. It is logged.
- STABLE learns against the previous recorded value but is applied against the last revealed one. This train/apply mismatch is reported, not hidden.
- `hours_since_<panel>` still carries the ordering pattern into the risk model. Rerunning on b2-006 is future work.
- The guideline layer gets a measured presence (never-skip rules as a safety check), not the full M7 layer.
- Outcome on dev (2026-12-08): BAND passes the success rule in 3 of 4 setups; BAND_LOW, STABLE and STABLE_BAND do not. EDC (screen `edc-001`) passes the §5 gate in 1 of 4 setups, so it gets no replay (`docs/experiments/m9-1-lab-skip.md` §3, §8).
- Outcome on test (2026-12-10, M9-2 addendum): BAND passes the same rule in 1 of 4 setups (mix→B) and is not confirmed. The final system keeps AS_RECORDED; a BAND hint is a labelled research feature only (`docs/experiments/m9-2-band-test.md`).
