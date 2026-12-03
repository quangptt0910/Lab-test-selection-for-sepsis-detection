# ADR-0012: The reduction policy: keep or drop the clinicians' draws

Status: accepted (M6-3). Amends ADR-0009 (what a policy may see, the reveal rule) and ADR-0010 (draw targets). The code is in:
- `sepsis.labels.voi` (`draw_rows`, the draw scope of `counterfactual_reveal_rows`) and the CLI `sepsis.labels.build_voi` (`decisions: draws`);
- `sepsis.labels.voi_features` (inputs at each panel's own draws);
- `sepsis.replay.reduce` (KEEP_ALL, RANDOM_DROP, REDUCE), `sepsis.replay.engine` (a policy's own look-back) and `lambda_for_drop_share` in `sepsis.replay.voi_fit`;
- the KEEP_ALL, RANDOM_DROP and REDUCE paths of `sepsis.replay.run_policies`;
- the draw mode of `sepsis.replay.voi_screen` and the draw kept shares of `sepsis.replay.clinical`.

The settings are in `configs/voi_draws.yaml` and `configs/voi_screen_red_001.yaml` / `_002.yaml`.

## Context
The VoI policy of M6-2 (ADR-0011) orders labs where the record often has none: half or more of its requests are `unavailable`. Replay cannot value such a request (its reveal is empty by definition), and the VoI model mostly learns the clinicians' ordering pattern through P(available). The λ sweep (`docs/experiments/m6-2-voi-policy.md` §8) met its success signal only partly.

So the policy changes question. Instead of "which panel to order now", it asks, at each panel the clinicians drew: **keep or drop?** Every decision is then observable in replay: a kept draw reveals the recorded values, a dropped one hides them. Open were:
- what the policy may see of the draws;
- what keeping and dropping reveal;
- the target and the model inputs;
- how λ is set;
- the baseline;
- how arms are screened and what counts as success.

## Decision
1. **Draws place the decisions, never the inputs.** A *draw* is (patient, row t, panel P) where the cleaned record has a value of one of P's labs at t: AS_RECORDED's definition (ADR-0009 amendment).
   - The reduction policies get the draws through `bind`, like AS_RECORDED. They read the record, so they live in `sepsis.replay`, not `sepsis.action`; the import guard and the "no `needs_record` in `sepsis.action`" test still hold.
   - The draws tell a policy *where* to decide. They are never an input of the VoI model, which sees only the Step's feature row at t (the view: rows ≤ t, labs revealed by t). A draw's own values reveal at t + 1, so they are not in that row either. ADR-0002 holds for every model.
   - This amends ADR-0009 §2: a policy may know where the clinicians drew, to place its decisions.
2. **Look-back 1: a dropped draw is gone for good.** A policy may set `lookback_rows`; the engine then reveals a request at t from that many rows ending at t, for every panel, and checks the final reveal rows against it. Features keep the real panels config.
   - The reduction policies set 1. A kept draw reveals exactly its recorded values, at t + 1. A dropped draw never joins the view, not even through a later request of the same panel. This amends ADR-0009 §4 for these policies; it is the definition of keep and drop, not a tunable.
   - **Hard check** (`draw_reveal_check` in `run_policies`): for KEEP_ALL, RANDOM_DROP and REDUCE, every revealed value of a lab of panel P recorded at row r must be revealed at r + delay, and P must have been requested at r. Otherwise the CLI exits non-zero, writes no LOG row and leaves the folders `.partial`, as for the M5 check.
   - Each drawn panel is decided on its own: no cap, cooldown or eligibility.
3. **Three policies** (`sepsis.replay.reduce`).
   - **KEEP_ALL** keeps every draw. With a reveal delay of 1 it reveals exactly what AS_RECORDED reveals. It is part of the hard check of `run_policies`, like the M5 check: its predictions must equal the source run's scored predictions in every setup and each of its requests must be `revealed`. Otherwise the CLI exits non-zero, writes no LOG row and leaves the folders `.partial`.
   - **RANDOM_DROP** drops each draw iff u < q, with u from `rng([seed, crc32(patient code), t, panel index])`: the baseline at the same drop share. It depends on nothing but where the draws are.
   - **REDUCE** keeps P iff VoI_P(x_t) > λ × cost_P, strictly; a NaN VoI drops (`kept_panels`, pure).
4. **Draw targets** (amends ADR-0010 §3–§5). The VoI config may set `decisions: draws` (`configs/voi_draws.yaml`); the default `every_rows` leaves the `configs/voi.yaml` config unchanged (its cache key moves with the code, see Consequences). With draws:
   - P's decision rows are its draws with t ≤ n − 2, each `available` = 1; `decision_every_rows` is refused.
   - The **keep gain** is gain_h of *keep* vs *drop*: *drop* hides only P's values at row t; *keep* is the record as recorded (row t revealed at t + delay).
   - Everything else is as recorded and unmasked, **later draws of P included**: in the policy's world a later draw is a decision of its own. ADR-0010 §3 hid them; here they stay. `base_masking_p` must be 0.
   - Scoring is unchanged (ADR-0010 §6): out of fold, frozen threshold, training side only. Sign parts and soft gains are built as in the ADR-0010 amendment.
5. **Inputs.** The feature row at t of P's drop view, per (patient, t, panel) of the targets (`decision_feature_rows` with a `panel` column and the draw scope). It equals the as-recorded row at t, because the dropped values would only reveal at t + 1.
6. **λ from the drop share.** λ per fit is the q-quantile, over the fit's training draws (one per target row), of the out-of-fold VoI_P / cost_P (`lambda_for_drop_share`).
   - A NaN VoI is skipped; a fit with no finite VoI is refused.
   - **Never clipped:** with q above the share of draws whose VoI is below 0, λ is below 0 and REDUCE keeps some of those too. The quantile, not a price, is what sets the drop share, so REDUCE drops about a share q of the training draws whatever the units of the target.
   - **Ties:** the keep rule is strict (VoI > λ × cost), so every draw tied at λ drops. Where many draws share one VoI (e.g. a part fitted as a constant), the share dropped on the training side is above q. It is recorded per fit as `train_drop_share`: the share of the fit's training draws with VoI / cost ≤ λ or NaN.
   - Training rows only (`training_rows` refuses the fit's replayed patients), so λ is frozen before the replay. `voi_check.json` records `drop_share`, `lambda` and `train_drop_share` with the learnability check of each fit; the run prints them.
   - The replay config's `reduce` block holds `targets_config` (must be draw targets), `policy_config`, `drop_share` (0 < q < 1) and `seed`. The seed overrides the VoI policy config's model seed and seeds RANDOM_DROP, so seed repeats change both.
7. **Screen before replay.** Two arms on the draw targets, judged per panel by the AUTOC of the hard `gain_h12` (ADR-0011 §5 amendment):
   - `voi-screen-red-001`: two_part on `gain_h12` (`configs/voi_policy.yaml`);
   - `voi-screen-red-002`: sign_split on `soft0.03_h12` (`configs/voi_policy_006.yaml`).

   The cross-panel argmax check is skipped for draw targets (detected from `decisions: draws`): each draw is a decision of its own panel, with no choice between panels. The summary gives `learnable_by_setup` and `mean_autoc`.
   **Pre-registered pick:** an arm with at least 1 learnable panel per setup in at least 2 setups (`learnable_by_setup`). A panel is learnable in A → B or B → A if its verdict is `learnable`; in mix only if it is `learnable` in a majority (at least 3) of the 5 outer folds, because 7 panels × 5 folds of uncorrected 95% CIs would give one chance `learnable` fold often. If both arms qualify, the one with the higher mean AUTOC. If neither does, stop: no replay. (The mix majority rule was added after review, before any screen ran.)
8. **Replays and success** (after the screen, configs written then). q = 0.5 with 3 seeds; q = 0.25 and 0.75 with 1 seed each; each with REDUCE and RANDOM_DROP; one KEEP_ALL run: 11 replays.
   - **Success, at matched burden:** REDUCE's replayed drop share need not equal q (ties, and another population than the training draws), so it is compared with RANDOM_DROP at the same labs per patient-day, not at the same q. Per setup, RANDOM_DROP's utility is interpolated linearly over its labs-per-patient-day curve through KEEP_ALL and the seed means of RANDOM_DROP at q = 0.25, 0.5 and 0.75. Success: at q = 0.5, REDUCE's mean utility over seeds minus that interpolated utility at REDUCE's mean labs per patient-day exceeds the larger seed spread of REDUCE and RANDOM_DROP at q = 0.5, in at least 2 of the 4 setups, with a lead-time detected share at least RANDOM_DROP's at q = 0.5. The report applies it. (Refined after review, before any replay: the first version compared the two at equal q.)
   - Also reported: the first-draw drops, onset recall and lead time. `scores.json` carries `draw_kept_share_<P>` and `first_draw_kept_share_<P>`: the share of the clinicians' draws of P (all, and each patient's first) that the policy requested at the same row. No always-keep rules.

## Consequences
- **Every decision is observable.** No reduction request is `unavailable` or `nothing_new`, and KEEP_ALL's burden is the clinicians' (AS_RECORDED's labs per patient-day), so a drop share reads directly as burden saved.
- **The policy can only remove orders.** It cannot order where the clinicians did not (no earlier lactate); a gain from earlier testing is out of its reach.
- **The train/replay mismatch remains.** Targets and inputs see every other draw as recorded; in replay the earlier dropped draws are hidden. Replay is the test of whether that matters.
- **q is a share of training draws, not of replayed draws.** The models are fitted on all training draws and the eval side is another population, so the replayed drop share differs from q; it is read from labs per patient-day.
- **RANDOM_DROP is keyed by the per-replay codes.** A patient's code depends on the patients replayed with it, so its drops differ between setups; within one replay they are fixed by the seed.
- **Cache keys move.** `labels/voi.py` is hashed into the target key, so the code change gives `configs/voi.yaml` a new key too; its targets rebuild if asked for again.
