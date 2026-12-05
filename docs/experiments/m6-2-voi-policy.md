# M6-2: the VoI policy on b2-001, and screens of its training target

**Result:**
- **First replay.** The first VoI policy (`r-voi-001`, λ = 0) lands between NONE and ALL, but the clinicians' ordering does better:
  - VOI: 10.8 labs per patient-day;
  - AS_RECORDED: 11.6 labs per patient-day, with ALL's utility.
- **Why.** Its models rank rows no better than chance on the value they are meant to predict.
- **Screens of six target/model arms, without replay.**
  - The best arm is a **sign-split model trained on the soft gain at τ = 0.03** (`voi-screen-006`). It is the only arm with a positive mean AUTOC (+0.00009), but it is still weak: 24 of 49 AUTOCs above 0.
  - Its argmax panel beats a random one significantly in 4 of 7 fits.
  - It reaches about 2.5× a random panel's value, but only about 5% of the oracle's.
- **Replay of 006 (`r-voi-002`, λ = 0, §6).** It orders 26% fewer labs than `r-voi-001` (8.0 against 10.8 per patient-day) and loses utility in three of four setups (−0.004 to −0.019). Not a clear improvement: the screen gain mostly did not carry into replay.
- **Base-state screen and the λ sweep (§8).**
  - Base masking (`voi-screen-007`) gives no ranking signal: the argmax panel is no better than a random one.
  - The λ curve of arm 006 beats AS_RECORDED only in B→A, at λ = 0 (single seed, within the seed spread).
  - It is flat at NONE in A→B and plateaus below AS_RECORDED in mix from about 2–3 labs per patient-day.
  - VoI detects fewer septic patients in time than all labs in every setup.
- **Not a keep decision.**

**Conditions:**
- Dev results only (ADR-0004); the test parts were not touched.
- Utilities come from the official scorer, unmodified.
- Replayed patients are scored by refits of b2-001 that never trained on them, with each setup's frozen threshold (ADR-0009). The threshold is not re-tuned.
- Versions: Python 3.13.12, pandas 3.1.0, numpy 2.5.4, LightGBM 4.7.0, scikit-learn 1.9.1.

## 1. The replay `r-voi-001` (λ = 0)
**Run:** commit `66d67cb` (clean tree), using `uv run python -m sepsis.replay.run_policies configs/replay_voi.yaml`.

**Setup:**
- VoI targets: `data/cache/voi/voi-fddf20b4…`, 100,780 decision rows. The refit check was clean, 30 of 30.
- Feature rows: 705,460.
- One LOG row.

**Utility per setup** (LOG rows; NONE, ALL and AS_RECORDED from M5-2):

| id | policy | A→B | B→A | mix→A | mix→B | AUROC (mean of 4) | labs/pt-day (mean of 4) |
|---|---|---|---|---|---|---|---|
| r-all-001 | ALL | 0.309 | 0.314 | 0.426 | 0.363 | 0.807 | 168.0 |
| r-asrec-001 | AS_RECORDED | 0.309 | 0.314 | 0.426 | 0.363 | 0.807 | 11.6 |
| **r-voi-001** | **VOI, λ = 0** | **0.274** | **0.319** | **0.396** | **0.315** | **0.785** | **10.8** |
| r-none-001 | NONE | 0.268 | 0.166 | 0.337 | 0.262 | 0.761 | 0.0 |

**Burden** (`r-voi-001/scores.json`):

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| labs/pt-day | 11.5 | 11.5 | 9.9 | 10.2 |
| unavailable rate | 0.729 | 0.642 | 0.591 | 0.713 |

**Reading the replay:**
- **B→A:** VOI recovers about all of ALL's utility.
- **A→B:** it gains only +0.006 over NONE.
- **Mix:** it sits about 0.03–0.05 below ALL.
- **Wasted orders:** most orders are unavailable. COAG is never ordered cross-hospital (its mean gain is below 0).
- **Accuracy and F1 rise** in three setups, because fewer labs mean fewer alarms. AUROC falls in all four by 0.02–0.03.
- **Learnability check** (`voi_check.json`): it passed in only 14 of 49 fits.

## 2. Is the failure real? The screen `voi-screen-001`
**What the check is.** It is TOC(0.1) > 0 (RATE, Yadlowsky et al.), with no uncertainty attached.

**The screen** (`sepsis.replay.voi_screen`, ADR-0011 §5 amendment; commit `8df75f9`, `configs/voi_screen.yaml`):
- It refits the same 49 fits (7 per setup or mix fold × 7 panels) out of fold over the stored folds of the training side.
- **Ranking per panel:** the TOC curve and AUTOC, with CIs from 200 patient resamples.
- **Cross-panel check:** the realised hard gain of the argmax-VoI panel against a random and the best panel.
- **Fairness:** every arm is judged on the hard `gain_h12`, the value the scorer pays. Tied predictions share their mean.

**What it found:** the failure is real, and slightly worse than chance.
- **AUTOC:** 36 of 49 estimates are below 0. Verdicts: 43 underpowered, 5 harmful, 1 learnable, against about 2.5 outside 0 expected by chance.
- **Cross-panel lift:** significant only in B→A (+0.0024, CI [+0.0006, +0.0041]).
- **Headroom:** the best panel per decision row is worth 0.043 on average, against 0.0009 for a random one.

The reading (`docs/research/voi-gain-target-alternatives.md`) is that the regressor averages the rare +1 hours with the many −0.05 hours. So it ranks "a reveal flips alarms", not "a reveal helps".

## 3. Target and model arms
**What changed** (ADR-0010 and ADR-0011 amendments, commit `3f7ab77`):
- **New target columns:** the hard gain's sign parts, and soft gains at τ ∈ {0.003, 0.01, 0.03} (each alarm replaced by σ((score − threshold)/τ)).
- **New model:** a sign-split VoI model, P(available) × [hurdle(pos) − hurdle(|neg|)].
- **One rebuild:** targets `voi-8aada0ff…` and feature rows `feat-3f705936…`.
  - The refit check was clean, 30 of 30.
  - Every key and every old column (`gain_h*`, `dscore_t1`, …) is identical to the old cache, and the feature rows are identical. So `voi-screen-001` remains the baseline.

**Each arm changes only `model` or `target`,** with the same rows, folds, seed, parameters and bootstrap draws:

```
uv run python -m sepsis.replay.voi_screen configs/voi_screen_00N.yaml   # N = 2 … 6, at 3f7ab77
```

| screen | model | trained on | mean AUTOC | AUTOC > 0 (of 49) | learnable / harmful | mean cross-panel lift | lift CI > 0 (of 7) |
|---|---|---|---|---|---|---|---|
| 001 | two-part | `gain_h12` | −0.00057 | 13 | 1 / 5 | +0.00043 | 1 |
| 002 | two-part | `soft0.003_h12` | −0.00057 | 13 | 1 / 6 | +0.00084 | 1 |
| 003 | two-part | `soft0.01_h12` | −0.00047 | 14 | 1 / 6 | +0.00078 | 1 |
| 004 | two-part | `soft0.03_h12` | −0.00032 | 18 | 1 / 2 | +0.00117 | 2 |
| 005 | sign split | `gain_h12` | −0.00023 | 15 | 4 / 9 | +0.00016 | 0 |
| **006** | **sign split** | **`soft0.03_h12`** | **+0.00009** | **24** | **3 / 5** | **+0.00139** | **4** |

With 49 uncorrected 95% intervals, about 2.5 verdicts outside 0 are expected by chance.

**Mean true value per decision row of the picked panel** (`summary.json`, mean over the 7 fits):

| | random panel | 001 | 004 | 005 | 006 | best panel (oracle) |
|---|---|---|---|---|---|---|
| value | 0.00094 | 0.00137 | 0.00211 | 0.00110 | 0.00233 | 0.0427 |

**AUTOC above 0, per panel (of 7 fits):**

| | ABG | CBC | CHEM | COAG | LACTATE | LFT | TROPONIN |
|---|---|---|---|---|---|---|---|
| 001 | 5 | 0 | 2 | 0 | 1 | 2 | 3 |
| 004 | 5 | 2 | 1 | 3 | 2 | 2 | 3 |
| 005 | 0 | 4 | 5 | 2 | 0 | 1 | 3 |
| 006 | 4 | 4 | 5 | 3 | 0 | 4 | 4 |

**Cross-panel lift of 006 per fit:**

| fit | lift | 95% CI |
|---|---|---|
| A→B | +0.0028 | [+0.0004, +0.0052] |
| B→A | +0.0001 | [−0.0017, +0.0019] |
| mix 0 | +0.0026 | [+0.0006, +0.0045] |
| mix 1 | +0.0018 | [+0.0002, +0.0034] |
| mix 2 | +0.0020 | [+0.0001, +0.0038] |
| mix 3 | +0.0007 | [−0.0005, +0.0019] |
| mix 4 | −0.0002 | [−0.0021, +0.0018] |

## 4. Reading
- **The soft gain helps, more as τ grows.** Moving from 0.003 to 0.03 lifts the mean AUTOC and the number of positive AUTOCs, and halves the harmful fits. τ = 0.03 is the largest tried. A larger τ may help further, but it needs another rebuild.
- **The sign split on the hard gain alone spreads the verdicts.** It gives more learnable and more harmful fits and loses ABG. On the hard gain, its hurdles see very few non-zero hours.
- **Together they are the first arm that ranks at all.**
  - 006 meets two of the three success signals set beforehand: mean AUTOC above 0, and lift CIs above 0 beyond B→A (4 of 7).
  - It misses "most AUTOCs above 0" by one (24 of 49).
  - On a soft target the "is it non-zero" stage of each hurdle is almost always "yes", so 006 is in effect two regressors (a helpful part and a harmful part) times availability.
- **Still small.** The picked panel is worth 0.0023 per decision row against 0.043 for the best. The models capture about 3% of the headroom over a random panel.
- **Weakest panel.** LACTATE is positive in 0 of 7 fits under 006.

## 5. Limits
- **Only 006 is replayed (§6).** Screens use the as-recorded training states. Replay states differ: the other panels are those the policy ordered, not those recorded (ADR-0011 consequences). An arm can win the screen and lose in replay.
- **Soft targets change VoI's units.** λ for those arms is a threshold on that scale, so arms are compared on utility against labs per patient-day, never at one shared λ (ADR-0011 amendment).
- **One seed per arm.** The bootstrap CIs hold the fitted models fixed (grf's RATE convention), so refit variance is not in them.

## 6. The replay of arm 006, `r-voi-002` (λ = 0)
**Run:** commit `d93cc70` (clean tree), `uv run python -m sepsis.replay.run_policies configs/replay_voi_002.yaml`, with `configs/voi_policy_006.yaml` (`model: sign_split`, `target: soft0.03_h12`; all else as `r-voi-001`). One LOG row.

**Utility @ labs per patient-day** (LOG rows):

| id | policy | A→B | B→A | mix→A | mix→B | AUROC (mean of 4) | labs/pt-day (mean of 4) |
|---|---|---|---|---|---|---|---|
| r-all-001 | ALL | 0.309 | 0.314 | 0.426 | 0.363 | 0.807 | 168.0 |
| r-asrec-001 | AS_RECORDED | 0.309 @ 9.1 | 0.314 @ 14.1 | 0.426 @ 14.1 | 0.363 @ 9.1 | 0.807 | 11.6 |
| r-voi-001 | VOI two-part, `gain_h12` | 0.274 @ 11.5 | 0.319 @ 11.5 | 0.396 @ 9.9 | 0.315 @ 10.2 | 0.785 | 10.8 |
| **r-voi-002** | **VOI sign split, `soft0.03_h12`** | **0.270 @ 9.0** | **0.320 @ 8.5** | **0.385 @ 7.2** | **0.296 @ 7.2** | **0.779** | **8.0** |
| r-none-001 | NONE | 0.268 | 0.166 | 0.337 | 0.262 | 0.761 | 0.0 |

**Unavailable rate** (`scores.json`): 0.690, 0.533, 0.520, 0.704, against 0.729, 0.642, 0.591, 0.713 for `r-voi-001`.

**Utility gained over NONE per lab per patient-day:**

| | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| r-voi-001 | 0.0005 | 0.0133 | 0.0060 | 0.0052 |
| r-voi-002 | 0.0002 | 0.0181 | 0.0067 | 0.0047 |

**Reading:**
- **Burden differs.** At λ = 0 the two arms order different amounts, so this is not a comparison at equal burden. 002 orders fewer labs, and fewer of its orders are unavailable.
- **Per lab it is mixed.** 002 is better in B→A and mix→A, and worse in A→B and mix→B.
- **B→A.** 002 beats AS_RECORDED (0.320 against 0.314) with 40% fewer labs (8.5 against 14.1).
- **A→B and mix→B.** Both arms stay far below AS_RECORDED. A→B is barely above NONE in both.
- **Overall.** The screen gain of 006 mostly did not become utility. The more likely bottleneck is the state mismatch: VoI is trained on states where the other panels are as recorded, but replay shows only what the policy ordered (§5).

## 7. Next
1. **The base-state fix:** train the VoI models on states where the other panels are partly hidden, as in replay, and fold soft τ ∈ {0.1, 0.3} into the same rebuild. Judged by replay only, because it also changes the screen's true value.
2. **The λ sweep (M6-3):** place each arm on the utility against labs per patient-day plane next to AS_RECORDED.

**Status after §8:** item 1 was built and screened, but its replay (`r-voi-003`) was not run (§8.1). Item 2 is §8.2.

## 8. Base masking screen, clinical measures and the λ sweep (M6-3)

### 8.1 Base masking: `voi-screen-007`
**Run:** commit `39f48cc`; `build_voi` and `build_voi_features` on `configs/voi_masked.yaml` (p = 0.7), then `uv run python -m sepsis.replay.voi_screen configs/voi_screen_007.yaml` (arm 006 on the masked cache). The 30 refitted risk models reproduced the run's out-of-fold scores.

| Screen | Mean AUTOC | AUTOC > 0 | Lift CI > 0 | Picked / random / oracle |
|---|---|---|---|---|
| 006 (unmasked) | +0.00009 | 24/49 | 4/7 | 0.00233 / 0.00094 / 0.0427 |
| 007 (masked) | −0.00021 | 15/49 | 0/7 | 0.00166 / 0.00173 / 0.0440 |

- Verdicts: 41 underpowered, 5 harmful, 3 learnable; about 2.5 would fall outside 0 by chance.
- The true value differs (the masked-state gain), so the rows are not directly comparable. Still, no evidence that masking helps the model rank. The replay `r-voi-003` was left unrun, pending the owner.

### 8.2 New replay measures
Every replay's `scores.json` now carries (`sepsis.replay.clinical`, commit `0cdf669`):
- **Lead time:** a septic patient is *detected* when its first alarm at dt ≥ −12 falls at dt ≤ 3; `lead_detected_share`, lead hours (capped at 12, so the median rarely separates policies), the share alarmed before dt −12, and false alarms per non-septic patient-day.
- **Onset agreement:** per panel, among septic patients, the share where clinicians recorded the panel in [dt −12, dt +3], the share where the policy requested it, and recall (both ÷ clinician).
- Earlier runs were backfilled with `uv run python -m sepsis.replay.clinical b2-001 r-voi-001 r-voi-002`.

### 8.3 The λ sweep of arm 006
**Runs:** `configs/replay_voi_004.yaml` … `007.yaml`, commits `5f570c1` (004 logged), `ec36df5` (005–007 configs), `b373f1d`, `9dd8403`, `c3141a2`. Each is arm 006 on `configs/voi.yaml` (unmasked; the cache was rebuilt under its new key). One LOG row each.

**Deviation from the plan:** `r-voi-004` set λ per fit to the training-side q = 0.5 quantile of the best out-of-fold VoI per cost: 0.0060 (A→B), 0.0029 (B→A), 0.0031–0.0044 (mix folds). That left only 0.4 labs per patient-day, so q = 0.75 / 0.9 / 0.95 would all have sat at NONE. 005–007 use a fixed λ of 0.0005 / 0.001 / 0.002 instead, **chosen after seeing 004's burden**: these points draw a curve; none is a frozen M6-3 λ.

**Utility / labs per patient-day** (LOG rows):

| Point | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| NONE (`r-none-001`) | 0.268 / 0 | 0.166 / 0 | 0.337 / 0 | 0.262 / 0 |
| q 0.5 (`r-voi-004`) | 0.267 / 0.5 | 0.173 / 0.2 | 0.349 / 0.7 | 0.269 / 0.4 |
| λ 0.002 (`r-voi-007`) | 0.270 / 2.8 | 0.190 / 0.8 | 0.366 / 1.8 | 0.274 / 1.0 |
| λ 0.001 (`r-voi-006`) | 0.270 / 4.0 | 0.241 / 2.2 | 0.383 / 3.3 | 0.295 / 2.0 |
| λ 0.0005 (`r-voi-005`) | 0.270 / 4.9 | 0.290 / 4.1 | 0.384 / 4.5 | 0.294 / 3.2 |
| λ 0 (`r-voi-002`) | 0.270 / 9.0 | **0.320 / 8.5** | 0.385 / 7.2 | 0.296 / 7.2 |
| `r-voi-001` (arm 001, λ 0) | 0.274 / 11.5 | **0.319 / 11.5** | 0.396 / 9.9 | 0.315 / 10.2 |
| AS_RECORDED (`r-asrec-001`) | 0.309 / 9.1 | 0.314 / 14.1 | 0.426 / 14.1 | 0.363 / 9.1 |

**Detected share / false alarms per non-septic patient-day** (`scores.json`; b2-001, 001, 002 from the backfill):

| Run | A→B | B→A | mix→A | mix→B |
|---|---|---|---|---|
| b2-001 (= ALL = AS_RECORDED) | 0.665 / 1.60 | 0.899 / 6.80 | 0.828 / 3.07 | 0.757 / 1.86 |
| `r-voi-001` | 0.594 / 1.50 | 0.814 / 4.21 | 0.746 / 2.00 | 0.628 / 1.24 |
| `r-voi-002` (λ 0) | 0.556 / 1.33 | 0.784 / 3.60 | 0.702 / 1.62 | 0.571 / 1.07 |
| `r-voi-005` (λ 0.0005) | 0.544 / 1.30 | 0.705 / 2.86 | 0.700 / 1.54 | 0.566 / 0.99 |
| `r-voi-006` (λ 0.001) | 0.539 / 1.25 | 0.614 / 2.20 | 0.692 / 1.48 | 0.556 / 0.92 |
| `r-voi-007` (λ 0.002) | 0.538 / 1.23 | 0.540 / 1.74 | 0.669 / 1.40 | 0.535 / 0.86 |
| `r-voi-004` (q 0.5) | 0.549 / 1.38 | 0.514 / 1.62 | 0.640 / 1.31 | 0.510 / 0.81 |

**Reading:**
- **B→A** is the only setup where labs chosen by VoI pay off steadily, and the only one where VoI beats AS_RECORDED: 0.320 at 8.5 labs against 0.314 at 14.1. The margin (+0.006) is far inside the b2 seed spread (0.031, rows b2-001/011/012), so it is not established.
- **A→B is flat:** 0.267–0.274 from 0.5 to 11.5 labs, at NONE's level; detection stays at 0.54–0.55. The policy's labs do not move the B patients' alarms, while clinicians' labs are worth +0.041.
- **Mix plateaus:** about 0.384 (A) and 0.295 (B) from 2–3 labs on, 0.030 and 0.048 below AS_RECORDED.
- **Fewer labs, fewer alarms:** detection and false alarms fall together; part of what VoI gives up in B→A is alarm volume (b2-001 raises 6.8 false alarms per non-septic patient-day there), so the frozen threshold matters too.
- **Repeating failures:** TROPONIN recall near onset is 0 in every swept run, and COAG recall is at most 0.29. The hospital-B setups (A→B, mix→B) have the highest unavailable rates at every λ. The learnability check fails 24 of 49 fits, yet B→A, which fails 6 of 7 panels, is the setup where VoI does best, so the check does not predict replay utility.

**Success signal:** partly met. VoI matches AS_RECORDED at fewer labs in 1 of 4 setups (needed 2), and the curve shows where it falls short (hospital-B evaluation; mix plateau).

**Limits:** single seed for every VoI replay; the λ grid was set after 004 on the eval side; lead hours are capped at 12.

## 9. Next (owner's choice)
1. **Reduction framing** (`docs/research/lab-ordering-methods.md`, recommendation 1): start from the clinicians' recorded orders and learn which to drop, sweeping λ down from AS_RECORDED. It removes unavailable requests and is where replay evaluation is unbiased.
2. **Model-based dense VoI** (recommendation 2): forecast each panel's value, push samples through the frozen risk model, and train on the expected alarm-flip gain.
3. **Run `r-voi-003`** (base masking) to close §8.1, or drop it. *Outcome: dropped at the close of M6. Its screen gave no ranking signal (§8.1), its p = 0.7 came from eval-side burden, and M6-3 moved to the reduction framing. `configs/replay_voi_003.yaml` stays as a record; the id `r-voi-003` was never used.*
4. **Seed repeats** of `r-voi-002` and AS_RECORDED in B→A, if the B→A win is to be claimed.
