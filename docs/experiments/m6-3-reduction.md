# M6-3: the reduction policy (keep or drop the clinicians' draws) on b2-001

**Result:**
- **The pre-registered success rule is not met: REDUCE beats random drop in 1 of 4 setups, and the rule needs 2.**
  - **mix → B: a clear win.** +0.028 utility over random drop at the same burden (margin 0.014), and a higher detected share. 3.8 labs per patient-day, against 9.1 for the clinicians' own ordering, at utility 0.349 against 0.363.
  - **mix → A:** +0.004, within the seed spread (0.011), and a lower detected share.
  - **B → A:** −0.004, within the seed spread (0.005).
  - **A → B: a clear loss.** −0.010, about 4 times the margin of 0.002, and a lower detected share (0.553 against 0.597). The screen had found no learnable panel in this setup.
- **λ does not transfer between hospitals.** λ is set on the training draws and drops exactly q of them there. On the eval side REDUCE drops 40–43% of draws at q 0.5 in A → B and B → A, but 56–58% in mix. That is why every comparison is at equal labs per patient-day on random's curve, never at equal q.
- **KEEP_ALL hard check passed.** `r-keep-001` equals b2-001 bit for bit in all four setups.
- **Not a keep decision for the final system.** It is a negative cross-hospital result for draw-level VoI. Tuning after this result would break the pre-registration.

**Conditions:**
- Dev results only (ADR-0004); the test parts were not touched.
- Utilities come from the official scorer, unmodified.
- Replayed patients are scored by refits of b2-001 that never trained on them, with each setup's frozen threshold (ADR-0009).
- Design: ADR-0012. Arm: VoI screen arm `voi-screen-red-002` (sign-split model on `soft0.03_h12`, `configs/voi_policy_006.yaml`, draw targets `configs/voi_draws.yaml`), picked by the pre-registered screen rule.

## 1. Runs
`uv run python -m sepsis.replay.run_policies configs/replay_red_00N.yaml`, N = 001–005, each on a clean tree (`dirty: false` in every `meta.json`). One LOG row per run.

| Config | Runs | Drop share q | Seed |
|---|---|---|---|
| `replay_red_001` | r-red-001, r-rnd-001, r-keep-001 | 0.5 | 0 |
| `replay_red_002` | r-red-002, r-rnd-002 | 0.5 | 1 |
| `replay_red_003` | r-red-003, r-rnd-003 | 0.5 | 2 |
| `replay_red_004` | r-red-004, r-rnd-004 | 0.25 | 0 |
| `replay_red_005` | r-red-005, r-rnd-005 | 0.75 | 0 |

The first chain was interrupted (the machine stopped) during `replay_red_002`; nothing of it was written, and 002–005 were rerun from the start.

## 2. Utility per run (LOG rows)

| id | policy | q | A→B | B→A | mix→A | mix→B | labs/pt-day (mean of 4) |
|---|---|---|---|---|---|---|---|
| r-none-001 | NONE | — | 0.268 | 0.166 | 0.337 | 0.262 | 0.0 |
| r-asrec-001 | AS_RECORDED | — | 0.309 | 0.314 | 0.426 | 0.363 | 11.6 |
| r-keep-001 | KEEP_ALL | — | 0.309 | 0.314 | 0.426 | 0.363 | 11.6 |
| r-red-004 | REDUCE | 0.25 | 0.282 | 0.323 | 0.417 | 0.356 | 8.4 |
| r-rnd-004 | RANDOM_DROP | 0.25 | 0.295 | 0.316 | 0.425 | 0.348 | 8.7 |
| r-red-001 | REDUCE | 0.5 | 0.274 | 0.318 | 0.414 | 0.346 | 5.9 |
| r-red-002 | REDUCE | 0.5 | 0.275 | 0.319 | 0.416 | 0.350 | 5.9 |
| r-red-003 | REDUCE | 0.5 | 0.273 | 0.318 | 0.414 | 0.351 | 5.9 |
| r-rnd-001 | RANDOM_DROP | 0.5 | 0.280 | 0.327 | 0.416 | 0.325 | 5.8 |
| r-rnd-002 | RANDOM_DROP | 0.5 | 0.279 | 0.324 | 0.419 | 0.339 | 5.8 |
| r-rnd-003 | RANDOM_DROP | 0.5 | 0.280 | 0.330 | 0.408 | 0.331 | 5.8 |
| r-red-005 | REDUCE | 0.75 | 0.266 | 0.296 | 0.405 | 0.331 | 3.7 |
| r-rnd-005 | RANDOM_DROP | 0.75 | 0.272 | 0.319 | 0.398 | 0.300 | 2.9 |

## 3. The success rule at q 0.5
Per setup, random's utility is linearly interpolated over its labs-per-patient-day curve (KEEP_ALL, the RANDOM_DROP 3-seed mean at q 0.5, and the single runs at q 0.25 and 0.75). Success in a setup: REDUCE's 3-seed mean minus random's interpolated utility at REDUCE's mean labs/pt-day exceeds the larger seed spread at q 0.5, with REDUCE's detected share at least random's. Computed from `scores.json` and recomputed independently; both agree.

| Setup | REDUCE utility | REDUCE labs/pt-day | Random at same labs | Difference | Margin | Detected share REDUCE / random | Pass |
|---|---|---|---|---|---|---|---|
| A→B | 0.2740 | 5.16 | 0.2836 | −0.0096 | 0.0024 | 0.553 / 0.597 | no |
| B→A | 0.3187 | 8.49 | 0.3225 | −0.0038 | 0.0053 | 0.866 / 0.853 | no |
| mix→A | 0.4145 | 6.19 | 0.4103 | +0.0042 | 0.0106 | 0.775 / 0.787 | no |
| mix→B | 0.3490 | 3.82 | 0.3214 | **+0.0276** | 0.0135 | 0.690 / 0.657 | **yes** |

At the single-seed points, REDUCE minus interpolated random is, for q 0.25 and q 0.75: A→B −0.016 / −0.009; B→A +0.007 / −0.028; mix→A −0.005 / +0.008; mix→B +0.013 / +0.031. Only mix→B is above random along the whole curve. The two q 0.75 mix points lie just below random's lowest point, so they are clamped extrapolations.

In B→A random's curve is not monotone: random drop at q 0.5 (0.327) scores above KEEP_ALL (0.314). Dropping labs at random raises B→A utility, so a policy that drops less faces a higher bar there.

## 3a. The utility vs labs-per-patient-day plane (all M6 policies)
![M6 policies on the utility / test-burden plane](figures/m6-plane.png)

`uv run python -m sepsis.eval.plane configs/plane_m6.yaml` (reads only `experiments/LOG.md`; series in the config). Each panel is one setup with its own y scale, so compare heights within a panel, not across panels. Filled REDUCE / RANDOM_DROP points are 3-seed means at drop share 0.5 with the seed range as a bar; hollow points are single runs (q 0.25 and 0.75), so a gap at those points has no noise estimate. The keep test (§3) is at q 0.5 only. Both reduction lines end at KEEP_ALL (drop share 0). The VoI policy's labs per patient-day count every request, unavailable ones included (ADR-0009; 15–73% of its requests found no value), while the reduction policies only request recorded draws, so VoI and REDUCE at the same x are not the same burden of results seen.

**Does VoI or REDUCE beat AS_RECORDED at equal lab count (issue #48)?** No, except where random drop does too:
- **A→B, mix→A, mix→B:** no M6 policy reaches AS_RECORDED's utility with fewer labs. The closest point overall is RANDOM_DROP at q 0.25 in mix→A, 0.425 at 10.5 labs against 0.426 at 14.1 (single run); the closest REDUCE point is q 0.25 in mix→B, 0.356 at 6.1 against 0.363 at 9.1 (single run).
- **B→A:** almost every reduction and VoI point near the top lies above AS_RECORDED (0.314) with fewer labs: RANDOM_DROP at q 0.5 (0.327 at 7.0), q 0.75 (0.319 at 3.5) and q 0.25 (0.316 at 10.5); REDUCE at q 0.25 (0.323 at 10.5) and q 0.5 (0.318–0.319 at 8.5); VoI `r-voi-002` (0.320 at 8.5) and `r-voi-001` (0.319 at 11.5). Random drop is the highest of them, so this is not a sign of a useful policy: in B→A the risk model scores better with some labs hidden. The b2 seed repeats also vary by 0.031 in B→A (b2-001, b2-011, b2-012: 0.314, 0.283, 0.309), larger than any of these gaps.

**The M6 check is therefore not met.** The M6-2 report (§8) called it "partly met" because VoI matched AS_RECORDED at fewer labs in B→A; with random drop scoring higher in the same setup, that match is not evidence for the policy.

The margin used in §3 is the seed spread over the 3 seeds, the project's convention for keep decisions (ADR-0008); it covers the policy refits and random draws, but no patient-level bootstrap was run.

## 4. What REDUCE drops (q 0.5, 3-seed means)
Random keeps about 0.50 of every panel. REDUCE's kept share per panel (`draw_kept_share_<P>`):

| Setup | LACTATE | ABG | CHEM | CBC | LFT | COAG | TROPONIN |
|---|---|---|---|---|---|---|---|
| A→B | 0.25 | 0.41 | 0.54 | 0.81 | 0.09 | 0.75 | 1.00 |
| B→A | 0.59 | 0.90 | 0.33 | 0.56 | 0.51 | 0.33 | 0.38 |
| mix→A | 0.53 | 0.35 | 0.41 | 0.53 | 0.60 | 0.60 | 0.00 |
| mix→B | 0.61 | 0.69 | 0.36 | 0.53 | 0.55 | 0.70 | 0.00 |

- ABG, the one panel the screen found learnable in B→A and mix, is kept most in B→A (0.90) and on mix B patients (0.69), and its onset recall there is above random's.
- In A→B the model keeps every TROPONIN draw and drops 91% of LFT draws. The screen had flagged both panels as ranked backwards in A→B.
- REDUCE keeps the first CHEM and CBC draw of a stay (0.77–1.0) and drops repeats, yet its CHEM onset recall is below random's in every setup. That suggests the dropped repeat CHEM draws cluster near onset (inferred).
- Onset recall over any panel is about random's (0.94–0.96 against 0.95–0.97). False alarms per non-septic patient-day: REDUCE 1.17 / 5.94 / 2.18 / 1.39, random 1.44 / 5.28 / 2.41 / 1.34 (A→B / B→A / mix→A / mix→B). Median lead time is 12 h for both.

## 5. λ
`voi_check.json`: the training drop share equals q in every fit. λ at q 0.5 is about 2.0e-4 (A→B), 3.9e-4 (B→A) and 3.1–6.2e-4 (mix folds), stable across seeds. At q 0.25 λ is negative in every fit (about −1e-3): a quarter of the training draws have a negative predicted keep value. λ is never clipped for REDUCE (ADR-0012).

## 6. Reading
- Draw-level VoI holds a real signal within the pooled mix setup for hospital B patients, consistent with the screen (ABG and CHEM learnable in mix). It does not transfer across hospitals: no gain in B→A, a loss in A→B.
- Two causes are visible, both inferred: the model's panel ranking is wrong in A→B (LFT and TROPONIN), and λ fitted on one hospital's draws gives a different drop share on the other.
- Against the M6-2 per-hour VoI policy, the reduction framing is the fairer test, because every decision is observable in replay (no unavailable requests). Its answer is the same at the cross-hospital level.

## 7. Next
- For the final system (M8-1), the candidates are AS_RECORDED or KEEP_ALL as the lab policy, plus REDUCE reported as a mix-only finding. Choosing between them is a decision for the milestone, not made here.
- Possible follow-ups, not run: per-panel λ, or restricting REDUCE to panels the screen found learnable. Either would be a new pre-registered experiment.
