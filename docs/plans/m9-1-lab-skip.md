# Plan: M9-1 lab skip review: band rule (C), stability predictor (B), expected decision change (A, offline)

Status: draft for the owner's review, revised after the leakage-reviewer and pantry checks. Design: ADR-0014 (draft). Dev only; the test parts stay untouched. Shortest route first: each tier is complete on its own, so the work can stop after any tier.

## Why
The M6 action models (VoI policy, REDUCE) did not beat the clinicians' ordering or random dropping (`docs/experiments/m6-2-voi-policy.md`, `m6-3-reduction.md`). Their target, the alarm flip a lab causes over 12 h, is non-zero for only 2–27% of draws. This milestone keeps the reduction framing of ADR-0012 (the policy sees each panel the clinicians drew and decides keep or skip) and tries cheaper signals.

**Evidence that BAND can win** (pantry, measured on the training side of the draw-target cache, b2-001 thresholds): draws split into quartiles by distance of the score from the threshold.

| | Nearest quartile: draws with a non-zero gain / net gain | Farthest quartile: same |
|---|---|---|
| A→B | 25.1% / +288 | 1.0% / +17 |
| B→A | 21.4% / +494 | 1.6% / +5 |

Skipping the far half loses almost no gain, while random skipping at q 0.5 loses about half. Risks:
- δ is fitted on one hospital and used on the other (M6-3's λ skipped 40–43% of eval draws for a training share of 50%);
- the check used as-recorded scores, not the replay's.

## Dropped after review (with reason)
- **Slice 0, rebuilding only the recent rows.** Measured over all 40,336 stays (median 38 rows, p99 133, max 336), a 25-row window builds 27.0 M rows instead of 41.1 M. That is 1.5×, below the 2× cut-off. Parallel runs save more.
- **ORACLE.** The draw-target cache covers training-side draws only; eval-side gains would need new targets. `gain_h12` is also the gain of one draw with all others kept, so it does not bound skipping many draws. Future work.
- **Guideline filter G as a policy wrapper.** G reads the view, which depends on earlier skips. RANDOM+G would need rerunning, and no batch path could be exact. G becomes an evaluation measure instead (Tier 1, item 4), which costs no reruns.
- **Batch replay path.** Only RANDOM+G and ORACLE needed it.

## Tier 1 (day 1): BAND against the existing RANDOM runs
1. **`BandSkipPolicy`** (`sepsis.replay.reduce`, a `_DrawPolicy`): at each draw row t, keep every drawn panel if |score_t − threshold| ≤ δ, else skip them all. The decision is per patient-hour, unlike RANDOM's per-panel drops; the report states this.
   - `score_t` is `step.scores` at t, before the draw reveals (t + 1).
   - The threshold is each fit's own frozen threshold.
2. **δ per fit, training side only.**
   - δ is the (1 − q)-quantile of |score − threshold| over the training side's draw rows, using b2-001's out-of-fold scores **at row t**. Those come from the run's saved out-of-fold predictions; if they were not saved, the cook regenerates them with the run's inner models.
   - Mix: per outer fold, from the rows with `outer_fold == k` only.
   - The existing quantile code is reused (`lambda_for_drop_share`, `voi_fit.py:242`).
   - The run logs the realised skip share on the eval side next to q.
3. **Factory and configs:** a `band` branch in the reduce factory (`run_policies.py:420`). One config per q: `configs/replay_band_025.yaml`, `_050.yaml`, `_075.yaml`.
4. **Guideline and safety measures** (evaluation only, `sepsis.replay.clinical`; they read the record and never feed a policy). Computed for every reduction run, the old RANDOM and REDUCE runs included, from their `requests.parquet`:
   - **critical results missed:** share of skipped draws whose recorded value was critical: lactate ≥ 4 mmol/L, or a SOFA component point higher than the last value the *replay view* showed. Thresholds in `configs/stability.yaml` under `critical`.
   - **guideline-protected skips:** share of skipped draws that a never-skip rule would have protected. Rules in `src/sepsis/guideline/rules/never_skip.yaml` (ADR-0003's location), each with its source and provenance:
     - LACTATE within 3 h after the alarm first turns on (SSC hour-1 bundle: measure lactate when sepsis is suspected); `guideline_statement`, quote to be checked word for word;
     - LACTATE within 2–4 h after a lactate > 2 mmol/L (SSC: remeasure if elevated); `guideline_statement`, quote to be checked;
     - CHEM (creatinine), LFT (bilirubin) or CBC (platelets) when that lab's last value scored a SOFA point; `project_assumption` (Sepsis-3 defines organ dysfunction but does not prescribe repeat labs).
5. **LOG lock** so parallel runs never lose a row: `append_log_row` (`eval/run_experiment.py:171`) reads and rewrites the whole file. A lock file created with `os.open(O_CREAT | O_EXCL)`, retried, is placed around it (stdlib only).
6. **Run script** `scripts/run_m91.ps1` (below).

Test-first: the δ quantile, ties, a score exactly at the threshold, q = 0 equals KEEP_ALL, each guideline rule and its time window on hand-built rows, the critical measure, and two concurrent LOG appends both landing.

**Run:** 3 BAND replays in parallel, about 1 h. Reference: the existing RANDOM runs `r-rnd-001…005` (q 0.5 × 3 seeds, q 0.25 and 0.75), `r-keep-001` (q = 0) and the dev NONE run (q = 1).

## Tier 2 (day 2): STABLE
1. **Target** (`sepsis.labels.stability`, pure, label only): a draw is *stable* if every lab of the panel recorded at t has an earlier recorded value and |x_t − x_prev| ≤ max(abs_tol_lab, 0.10 × |x_prev|). The tolerances are in `configs/stability.yaml`, `project_assumption`, fixed before any data is looked at. A first draw is never stable.
2. **Model:** per panel, a LightGBM classifier on the draw-feature rows (not base-masked: `voi.py:171`), fitted on the training side only (mix: per outer fold).
   - The skip cut per fit comes from **out-of-fold** P(stable) over the stored folds.
   - Measured per panel and setup: base rate, AUROC, AUPRC, Brier and ICI, out of fold and on the eval side, reported whatever the replay shows.
3. **Known train/apply mismatch (not leakage):**
   - The model learns stability against the previous *recorded* value.
   - In replay, a draw is judged against the last *revealed* value, which is older after earlier skips, and the inputs drift the same way.
   - The run reports the realised skip share and the calibration of P(stable) under replay.
4. **Saved models:** `experiments/runs/<id>/<setup>/stability_<PANEL>.joblib`, sha256 in `meta.json`, for the demo card.
5. **STABLE_BAND:** skip only if the draw is both stable and outside the band.

**Run:** STABLE at q 0.25 / 0.5 / 0.75 and STABLE_BAND at 0.5, 4 in parallel, about 1 h.

## Tier 3 (day 3, optional): EDC offline screen, no replay
1. **Cache fix first:** `dscore_t1` is an absolute value (`voi.py:470`), so the true next-row alarm change cannot be recovered. Add the signed difference or `alarm_with_t1` to `TARGET_STATS` and rebuild the draw targets (a few hours, one process, overnight).
2. **Forecaster:** per lab, a LightGBM regressor of the drawn value from the draw-feature row, fitted per fit (mix: per outer fold) on the training side.
   - Out-of-fold residuals are kept as whole rows per panel draw.
   - A sample is the forecast plus one residual row from training draws of the same panel that measured the same labs.
   - Forecast error is reported against carrying the last value forward.
3. **Rescoring:** K = 20 samples per draw. Each is written into the panel's lab columns of the view at **t + 1** (the real reveal row, so `hours_since_P` = 1 as in replay), with row t's vitals standing in. The features are rebuilt with `build_features` and scored with the frozen b2-001. The claim covers the next row only.
4. **Two terms:**
   - **EDC** = share of samples whose alarm differs from the alarm without the panel;
   - **value term** = share differing from the alarm at the forecast median (freshness held fixed).
5. **Screen,** out of fold on the training side as `voi_screen` does: AUTOC with patient-bootstrap CIs of EDC and the value term against the true next-row change and against `gain_h12`.
6. **Stop rule (fixed now):** EDC goes to a replay (a later plan) only if the **lower** CI bound of its AUTOC against `gain_h12` is above 0 in at least 2 of 4 setups. If EDC passes but the value term does not, the finding is "EDC works through freshness, not values".
7. **Equality test:** written with the real recorded value, the rebuilt row equals the builder's row for the as-recorded view at t + 1.

## Success rule (fixed before any run)
- **Keep an arm** if, at q 0.5, its utility beats RANDOM's, interpolated at the arm's labs per patient-day along the RANDOM curve (end points `r-keep-001` and NONE), by more than RANDOM's seed spread in at least 2 of 4 setups.
- **Detected share and critical results missed** are compared at the same labs per patient-day, not raw. An arm must be no worse on both.
- Arms have one seed against RANDOM's three; the report says so.
- **"BAND ≈ STABLE" is a valid result.**
- Nothing is tuned after a run; a second try needs a new plan.

## Running it without an agent
`scripts/run_m91.ps1` (committed), run from the repo root in a plain PowerShell:
```powershell
.\scripts\run_m91.ps1 -Batch band              # Tier 1: the 3 BAND replays, in parallel
.\scripts\run_m91.ps1 -Batch stable -Jobs 4    # Tier 2
.\scripts\run_m91.ps1 -Status                  # finished / failed / last log lines
```
- It refuses a dirty tree and sets `PYTHONIOENCODING=utf-8`.
- It starts each config with `uv run python -m sepsis.replay.run_policies <config>` as its own process, logging to `experiments/logs/<run id>.log` (gitignored).
- It skips a run id already in the LOG, so rerunning after a crash continues where it stopped.
- The batches are plain lists of configs at the top of the script.
- Next morning, also without an agent: `uv run python -m sepsis.eval.plane configs/plane_m91.yaml` draws the curves from LOG rows.

## Reviews
After each tier: fast check, then leakage-reviewer and taster. Only panel sets may come through `bind`, never lab values; a test checks that decisions do not change when the bound values are permuted.

## Outputs
- LOG rows for every replay.
- `docs/experiments/m9-1-lab-skip.md`: the plane (utility against labs per patient-day) with NONE, AS_RECORDED, RANDOM, REDUCE, BAND, STABLE and STABLE_BAND; critical results missed and guideline-protected skips for each; the stability measures; the EDC screen if Tier 3 ran.
- An action-model section in `docs/report/final-report.md` and one or two slides. The 17 M6 runs stay in as the negative result that led here.
- Demo card text: "CHEM ordered: likely unchanged (P = 0.9); risk far from the threshold; no guideline rule applies → consider skipping."

## Time
| | Build | Runs |
|---|---|---|
| Tier 1 | about 0.5–1 day | about 1 h, parallel |
| Tier 2 | about 1 day | about 1 h, parallel |
| Tier 3 | about 1 day | cache rebuild overnight |
| Report | half a day | |

The shortest version with a likely gain is Tier 1 plus the report: about 1.5 days.
