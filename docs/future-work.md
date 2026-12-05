# Future work

What could improve the system after the current project, ranked by expected value within each group. Each item names the evidence that motivates it. None of these is part of the frozen final evaluation (M8-1).

## 1. Risk model: stop relying on the clinicians' ordering pattern
The risk model learned from labs as the clinicians ordered them, so part of its signal is *when* a lab was measured (informative missingness, or shortcut learning on the ordering pattern). The pattern differs between hospitals and changes under any lab policy.

Evidence: random dropping of draws scores above keeping every draw in B→A (0.327 against 0.314, M6-3); dropping `hours_since_<panel>` (b2-006) raised B→A to 0.336 but lowered A→B to 0.286 (from 0.314 and 0.309).

1. **Varied masking (missingness augmentation).** Hide panel draws at a random rate per patient (for example 0–70%) instead of the fixed 0.3, so the model cannot rely on one ordering density. A config change in the M3 runner; judge with `compare-runs` over 3 seeds against b2-001. About 1 day plus runs.
2. **Policy-aware training.** Retrain the risk model on views produced by the lab policy it will run with (active feature acquisition; joint acquisition and prediction), so its inputs in replay look like its training inputs.
3. **Inverse-probability weighting of observations.** Reweight training rows by how likely each lab was to be ordered, to undo the ordering bias.
4. **Hospital-invariant training** (domain-adversarial training, invariant risk minimisation): penalise features whose relation to sepsis differs between A and B. Research-level effort.

## 2. Action model: a lab policy that transfers between hospitals
M6 did not beat the clinicians' ordering at equal labs (`docs/experiments/m6-3-reduction.md`). REDUCE beat random dropping only in mix → B.

1. **A learnability gate per panel.** Let REDUCE drop only panels whose ranking is learnable in its own training-side check, and keep every draw of the others. Expected: no loss in A→B, smaller savings elsewhere. Needs a new pre-registered rule.
2. **A denser value target.** `dscore_t1` (change in risk score) or information gain on "sepsis soon" (needs the calibrated probability of M8-2) instead of alarm flips, which are non-zero for only 2–27% of draws. Screen first with `sepsis.replay.voi_screen`; judge on the hard gain.
3. **Lab predictability as the target.** Predict whether a drawn lab's result is predictable from earlier values (normal, or close to its forecast) and skip it if so, a common framing in lab-reduction work. Dense, learned straight from the record, and less tied to one hospital's alarm threshold.
4. **A per-panel λ, or λ re-set per hospital on unlabelled draws.** λ set on training draws drops 40–43% of draws across hospitals instead of 50%, and 56–58% in mix.
5. **Clinical-score value.** Value a lab by whether it changes SOFA (for example a rise of 2 or more, the Sepsis-3 sign of organ dysfunction), independent of the model's alarm. Useful for explanations even where it does not raise utility.
6. **The guideline layer (M7).** Surviving Sepsis Campaign rules as FORCE / BLOCK / PRIOR on top of the lab policy, with guideline adherence as a metric (ADR-0003; issues #53–#56).

## 3. Evaluation
1. **Patient-bootstrap CIs on policy differences** (REDUCE − random at equal labs), redoing the random-curve interpolation in each resample. Today the margin is the seed spread only.
2. **More seeds at every point of the curves.** The q 0.25 / 0.75 points and every VoI replay are single runs.
3. **A learning curve** (utility against training-set size) to show whether more data would help; relevant for the low septic counts (5.7% of B patients).
4. **The hidden hospital C** of the challenge is not available; any third hospital would be the strongest test of transfer.
5. **Calibration drift monitoring** if the system were deployed: recalibration by intercept, then slope, then refit (`docs/research/usability-and-calibration.md`).

## 4. Usability and explanation
1. **A formative usability test** with clinicians: 5–8 participants, replayed cases with and without the tool, think-aloud, SUS and NASA-TLX, reported against the DECIDE-AI human-factors items.
2. **An error-exposure arm**: a few cases from a deliberately degraded model, to test whether the explanation cards reveal model errors (Jabbour et al. 2023 found explanations did not).
3. **Explanations of the lab card validated with users**: no published study of explanations for lab-ordering recommendations was found.
4. **Burden in deployment terms**: alarm acknowledgment and override rates, which replay cannot measure.

## 5. Engineering
1. **A single frozen system config** naming the source run, threshold, lab policy and calibrators, tagged with its commit, so "test opened once, by this system" is checkable from one file.
2. **Faster replays.** A replay config takes 2.5–4 hours on CPU, mostly pandas work; vectorising the per-hour loop would make seed repeats and sweeps cheaper.
