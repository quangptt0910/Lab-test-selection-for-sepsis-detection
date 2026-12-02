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
