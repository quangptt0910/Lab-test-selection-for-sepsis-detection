# ADR-0011: VoI models and the VoI policy

Status: accepted (M6-2). The code is in:
- `sepsis.labels.voi_features` and the CLI `sepsis.labels.build_voi_features` (model inputs);
- `sepsis.action.voi` (the models' interface, the action rule and the policy);
- `sepsis.replay.voi_fit` (training rows, fitting, learnability);
- the `VOI` path of `sepsis.replay.run_policies`.

The settings are in `configs/voi_policy.yaml` and `configs/replay_voi.yaml`.

## Context
M6-1 (ADR-0010) built the VoI targets. For each decision row t and panel P they give:
- `available` (the record has a P value in P's look-back window);
- the gain of one request (`gain_h12`), on each setup's training side, scored out-of-fold.

M6-2 turns them into a policy that orders a panel or WAITs, replayed through the M5 interface (ADR-0009). Open were:
- what the models see;
- how many models there are;
- how VoI becomes an action;
- which replay states the models may score;
- where they are fitted;
- what the first run is.

## Decision
1. **Inputs: the without view at t.** The model of P learns from the feature row at t of P's *without* view: P's values in (t − L_P, t] and after t hidden, everything else as recorded and unmasked. That is exactly the state a target of (t, P) assumes.
   - The rows read only rows ≤ t, so they are view features. They are built from the record beside the targets (`sepsis.labels.voi_features`), because `sepsis.features` and `sepsis.action` never read the record.
   - They do not depend on the setup or the outer fold, so each (patient, t, panel) is built once and cached under `data/cache/voi/<voi key>/features/<feature key>/`. The feature key hashes the target key and the code that builds the rows. The columns are the source run's feature columns, which are also the `Step.features` columns.
2. **Two parts per panel:** VoI_P = P(available | x) × E[gain_h12 | available, x].
   - The parts are a LightGBM classifier (binary log-loss) on every decision row and a LightGBM regressor (L2, whose prediction is the mean) on the available rows.
   - Keeping them apart (ADR-0010 §4) shows how much of the policy is availability, which is the clinicians' ordering pattern and differs a lot between the hospitals, and how much is value.
   - A part with a constant target is stored as that constant.
   - Settings: B2's regularised parameters, untuned, deterministic, seeded from the config.
3. **Action:** each hour, per patient, the policy orders the eligible panel with the largest VoI_P − λ × cost_P if that is strictly above 0, and WAITs otherwise.
   - It orders at most one panel per patient-hour, because the targets value one request on its own and the values of two requests overlap.
   - Ties go to the panel order of `PANEL_NAMES`.
   - `select_action` is pure.
   - The costs are the relative costs in `configs/voi.yaml`. λ is the price of one order in utility points and is set in the replay config.
4. **Eligibility.** The models only know states where P shows no value in its window, so P is eligible only if:
   - the view (`step.view.lab_rows` at t) shows no P value recorded in (t − L_P, t]; and
   - the policy's own last request of P is at least `cooldown_rows` (12) rows ago, which stops repeated orders after an unavailable request.

   The policy remembers only its own requests, keyed by the per-replay patient code.
5. **Target `gain_h12`, with a learnability check.** For each fit and panel, the check runs out of fold over the stored folds of the training side. It asks whether the mean true value of the top 10% of rows by predicted VoI is above the panel's mean. The true value is the gain where available and 0 where not.
   - The result is written to `voi_check.json` and printed. It is never a gate.
   - The `dscore_t1` fallback (ADR-0010) is chosen for all panels at once, and only if most panels fail.
   - *Amendment (after `r-voi-001`).* The check is TOC(0.1) > 0 (RATE, Yadlowsky et al.) and has no uncertainty, so with panel means near 0.001 a failure may be noise. The **VoI screen** (`sepsis.replay.voi_screen`, `configs/voi_screen.yaml`) refits the same fits out of fold without replay and reports, per panel, the TOC curve and the AUTOC with CIs from 200 patient resamples (predictions held fixed), and per fit the true value of the argmax-VoI panel against a random and the best panel. Every target arm is judged on the hard `gain_h12`, whatever it was trained on (`docs/research/voi-gain-target-alternatives.md`). It is analysis: no LOG row; `voi_check.json` is unchanged. A switch of target goes through the screen first.
6. **Fitted inside the replay run; nothing saved** (ADR-0008). For each fold model of a setup (`replay_setup` takes a policy factory), the run fits the VoI models on that fit's training rows and checks that none of them belong to a patient the fold replays:
   - A → B: every target row of A_to_B (A-dev);
   - B → A: likewise on B-dev;
   - mix fold k: only the rows with `outer_fold == k`, because the mix table has 4 rows per patient, one per outer fold whose training side it is in.
7. **CPU only.** The installed LightGBM wheel (4.7.0, `win_amd64`) refuses `device="gpu"`, PyPI says the CUDA build is not supported on Windows, and building from source was ruled out. The fits take seconds; the slow parts (building the rows, the replay) are pandas work. `device: cpu` is the only accepted value.
8. **First run: one screening replay at λ = 0** (`r-voi-001` on b2-001), one LOG row. λ = 0 means "order the best eligible panel whose expected gain is above 0". It is the one value that involves no tuning, and it gives the high-utility end of M6-3's curve. It is not a keep decision. M6-3 sweeps λ and freezes one on the training side. *(Outcome, M6-3: λ was swept, but none was frozen, because no VoI policy met the M6 check; `docs/experiments/m6-3-reduction.md` §3a.)*

## Consequences
- **The training states cover only part of replay.** In training, the other six panels are as recorded at every row. In replay, they are whatever the policy ordered. So the inputs drift as the policy orders less than the record. M6-3's replay is the test of whether that matters.
- **Repeated replays refit.** Every replay refits 14 models per fold plan (98 per run). That costs seconds per fit, so a λ sweep pays mostly for the replay, not the fits.
- **Availability may transfer badly across hospitals.** It is ordering behaviour. The A → B vs B → A gap, and the learnability check per setup, show how much.
- **The burden is capped.** One panel per hour and a cooldown cap it at 24 orders per patient-day. Eligibility lowers it further.

## Amendment: the sign-split model and target names (after `voi-screen-001`)
- **Target name.** `target` in `configs/voi_policy.yaml` is any target column (`gain_h<h>`, `soft<τ>_h<h>`, `dscore_t1`; ADR-0010 amendment), checked by name pattern. A fit refuses a column its rows lack.
- **`model: two_part` (default) or `sign_split`.** The sign split is VoI = P(available) × [P(pos > 0)·E[pos | pos > 0] − P(neg < 0)·E[|neg| | neg < 0]]. It uses five LightGBM models per panel, each part a hurdle fitted on the available rows (`Hurdle`, `SignSplitVoi` in `sepsis.action.voi`). It needs a gain target with sign parts. The policy calls only `voi(X)`, so the action rule, eligibility and replay are unchanged.
- **Screen arms.** A screen config may carry `policy_override`, limited to `model` and `target` so arms stay like for like (same seed and parameters). One config describes one arm. Every arm is judged on the hard `gain_h12`: `true_value` refuses a soft target. Likewise the learnability check in `voi_check.json` judges a soft-trained policy on the hard gain at its horizon.
- **λ.** With a soft target, VoI is in soft-gain units, so λ is a threshold on that scale and no longer a price in utility points. M6-3 compares arms on the utility against labs per patient-day, never at one shared λ.

## Amendment: λ from a training-side quantile (M6-3)
λ = 0 (§8) is untuned, and a fixed λ grid has no scale: predicted VoI is never logged, and its size differs by target (a soft target's VoI is in soft-gain units). So a replay config may give `voi.lambda_quantile: q` instead of `voi.lambda` (exactly one of the two; 0 < q < 1).
- **Per fit:** λ = the q-quantile, over that fit's **training** decision rows (one value per `patient_id, t`), of max over panels of VoI_P / cost_P, where VoI_P is the out-of-fold VoI the learnability check already computes (`oof_voi`, computed once and used for both; `lambda_from_quantile` in `sepsis.replay.voi_fit`). A panel without a row at a decision row is skipped there.
- **Reading:** the policy orders at a share of about 1 − q of the training decision rows' best panels before eligibility and cooldown, so q sets the burden on a scale that does not depend on the target's units.
- **Training side only.** The rows are the fit's training rows (`training_rows`, which refuses the patients the fit replays), so λ never sees a replayed patient; this is also the M6-3 freeze: λ is fixed before the replay.
- **Recorded:** every `voi_check.json` row carries the `lambda` of its fit (also for a fixed λ).
- **Never below 0:** the sign-split VoI can be negative, so the quantile can be too; a negative price would pay for orders, so λ = max(quantile, 0). The unclipped value is recorded as `lambda_raw`. A NaN VoI is skipped like a missing panel; a fit with no finite VoI is refused.
- **q is a price, not a wait rate:** the quantile is over decision rows (every 12 rows) and every panel, out of fold, while the policy acts every hour on eligible panels with the model fitted on all training rows. So q is not the share of hours that WAIT; read the sweep by its labs per patient-day.
- **The sweep** (`configs/replay_voi_004.yaml` … `007.yaml`, `r-voi-004` … `007`): arm 006 on `configs/voi.yaml`. `r-voi-004` used q = 0.5; its λ (0.003–0.006 per fit) left 0.4 labs per patient-day, so 005–007 use a fixed λ of 0.0005, 0.001 and 0.002 (`project_assumption`), set after seeing 004's burden. Those points draw the curve; none is a frozen λ. It places the VoI policy on the utility vs labs-per-patient-day plane next to AS_RECORDED; it is not a keep decision.
