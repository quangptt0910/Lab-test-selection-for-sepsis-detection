# SepsisAI (Gupta et al., PLOS Digital Health 2024): what it did and why its numbers are not comparable to ours

Source: Gupta et al., "Improving sepsis prediction in intensive care with SepsisAI: A clinical decision support system with a focus on minimizing false alarms", *PLOS Digital Health* 2024, https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000569 (publisher full text, read 2026-12-05; the PubMed Central copy, PMC11318852, was behind a reCAPTCHA).

## What the paper reports
| Item | SepsisAI |
|---|---|
| Data | PhysioNet/CinC 2019, hospitals A and B pooled: 40,336 stays, 7.26% septic |
| Exclusions | Stays under 8 h; sepsis onset within 4 h of ICU admission |
| Split | Random 15% patient holdout, hospitals pooled; no cross-hospital test |
| Test sets | "Balanced": 432 septic / 432 non-septic. "Prevalence": 34 septic / 432 non-septic |
| Model | LSTM on 4-hour windows of 21 features; missing values imputed as −1; non-septic training examples undersampled |
| Alert rule | Alert only when 3 of the last 5 hourly predictions exceed 0.5 |
| Headline results | AUROC 0.94–0.96; sensitivity 88–97%; PPV 70%; "utility 0.77"; false-alarm ratio 3.18% (formula given only as an image) |
| Clinical-score references | SIRS, NEWS, pSOFA: false-alarm ratio 35–43% |
| Uncertainty, calibration, explanations | No CIs; calibration not reported; explainability mentioned, not applied |
| Generalisation | The authors state the results "cannot be claimed to be generalized" |

## Why the numbers are not comparable to ours
1. **The test sets are not at natural prevalence.** The balanced set is 50% septic, which inflates PPV and the false-alarm ratio. "Utility 0.77" on it is not the official normalized utility. The prevalence set has 34 septic patients, so "97% sensitivity" is about 33 of 34, with a wide (unreported) CI.
2. **The hardest cases are excluded.** Removing onsets within 4 h of admission and stays under 8 h drops the patients who are hardest to catch early.
3. **The hospitals are pooled.** That corresponds to our optimistic mix setup at best; there is no transfer to an unseen hospital.
4. **The −1 imputation exposes missingness.** The model can see whether, and when, a lab was drawn, which encodes clinician suspicion. ADR-0002 forbids that signal in our models.

## What we took from it
The 3-of-5 alert persistence rule, fixed and never tuned. It is reported as a secondary operating point next to the alarm (`sepsis.eval.operating_points`; M8-1 slice 4).
