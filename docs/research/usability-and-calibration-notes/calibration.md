# Calibration assessment and recalibration for an hourly sepsis early-warning model

Scope: what calibration means, which metrics and plots to report, how to recalibrate without leakage, and how this applies to our LightGBM model that regresses U1 − U0 (a utility difference, not a probability), plus the VoI action model.

Source status. Sources marked **[fetched]** were read in this session (full text or abstract or official page). Sources marked **[not fetched]** are standard references cited from prior knowledge. Their bibliographic details are believed correct but were not re-checked here, so verify them before quoting in a report. Text under *Inferences* is opinion or reasoning applied to our setting, not evidence.

## 1. Calibration hierarchy, metrics and plots; what TRIPOD+AI requires

### Takeaway
Calibration means agreement between predicted risk and observed event rates. It has four levels (mean, weak, moderate, strong). **Moderate calibration** (a calibration curve on the diagonal) is the recommended target, because it guarantees non-harmful decisions. Strong calibration is unrealistic. For reporting, use a flexible (loess or spline) calibration curve together with calibration-in-the-large (intercept) and slope. ICI/E50/E90 are numeric summaries for comparing models. Brier score and log loss mix calibration with discrimination. TRIPOD+AI asks for calibration plots and calibration slope, clinical utility (decision curves), CIs including for key subgroups, heterogeneity across clusters, and any recalibration done.

### Cited Findings
- **Hierarchy.** Van Calster et al. define four increasingly strict levels: *mean* (average predicted risk equals the event rate), *weak* (calibration intercept 0 and slope 1), *moderate* (event rate equals predicted risk for every predicted-risk value, i.e. the curve lies on the diagonal) and *strong* (correct for every covariate pattern). Strong calibration "occurs only in utopia", is "unrealistic and counterproductive by stimulating the development of overly complex models". Moderate calibration "guarantees nonharmful decision making" and "is sufficient from a decision-analytic point of view". Development and external validation "should focus on moderate calibration". Flexible calibration assessment in small validation sets is "problematic". — Van Calster B, Nieboer D, Vergouwe Y, De Cock B, Pencina MJ, Steyerberg EW. A calibration hierarchy for risk models was defined: from utopia to empirical data. *J Clin Epidemiol* 2016;74:167–176. doi:10.1016/j.jclinepi.2015.12.005 [abstract fetched via search] — [Lirias](https://lirias.kuleuven.be/retrieve/577522); [EUR repository](https://repub.eur.nl/pub/87511)
- **"Achilles heel".** STRATOS paper: calibration is assessed far less often than discrimination. Poorly calibrated risks can mislead clinicians and patients. Weak calibration is assessed with the calibration intercept and slope. Calibration curves need sufficiently large samples at external validation, and model complexity should be balanced against sample size. — Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Med* 2019;17:230. doi:10.1186/s12916-019-1466-7 [abstract-level via search; full text blocked] — [PubMed](https://pubmed.ncbi.nlm.nih.gov/31842878/); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996)
- From the same paper, cited from prior knowledge [not fetched]: the calibration intercept (target 0) is the logistic recalibration intercept with the slope fixed at 1 (offset = logit of the predicted risk). A negative intercept means overestimation. A slope below 1 means predictions are too extreme (typical of overfitting), and above 1 too modest. The Hosmer–Lemeshow test is discouraged (arbitrary grouping, low power, no information on direction or size). As a rule of thumb, flexible calibration curves need at least about 200 events and 200 non-events. Treat the "200" figure as unverified until checked in the PMC full text.
- **ICI / E50 / E90 / Emax.** Fit a loess of the observed outcome on the predicted probability. Take |smoothed − predicted| for each subject. ICI is the mean, weighted by the empirical density of predictions. E50 is the median, which is less affected by a few badly calibrated subjects. E90 is the 90th percentile. Emax is the maximum, which can be driven by sparse regions. The authors recommend using these "to compare the relative calibration of competing prediction methods", say no universal acceptable ICI exists, and advise reporting them with calibration plots (with the prediction density shown) and decision curve analysis. — Austin PC, Steyerberg EW. The Integrated Calibration Index (ICI) and related metrics for quantifying the calibration of logistic regression models. *Stat Med* 2019;38(21):4051–4065. doi:10.1002/sim.8281 [fetched] — [PMC6771733](https://pmc.ncbi.nlm.nih.gov/articles/PMC6771733/)
- **ECE (binned) and its problems.** Binned ECE and binned reliability diagrams are discontinuous: they "can jump drastically" under infinitesimal changes of the predictor. SmoothECE (RBF kernel smoothing with a principled bandwidth) is consistent, and its smoothed reliability diagram shows bootstrap bands and a prediction density. A Python package (`relplot`) implements it. — Błasiok J, Nakkiran P. Smooth ECE: Principled Reliability Diagrams via Kernel Smoothing. ICLR 2024. arXiv:2309.12236 [abstract fetched via search] — [arXiv](https://arxiv.org/abs/2309.12236); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06cf4bae7ccb6ea37b968a394edc2e33-Abstract-Conference.html)
- **Brier and log loss.** Both "assess calibration, discrimination, and data randomness together". A lower score does not guarantee better calibration. — [scikit-learn user guide, Probability calibration](https://scikit-learn.org/stable/modules/calibration.html) [fetched]. The scaled Brier score is 1 − Brier/Brier_max, where Brier_max = p̄(1 − p̄) is the Brier score of predicting the prevalence. With ~2% hourly prevalence, the raw Brier is tiny (≤ 0.02) and uninformative unless scaled. Cited from prior knowledge: Steyerberg EW et al. Assessing the performance of prediction models: a framework for traditional and novel measures. *Epidemiology* 2010;21(1):128–138. doi:10.1097/EDE.0b013e3181c30fb2 [not fetched]
- **Tutorial on calibration measures and models.** Covers calibration plots, intercept and slope, and recalibration models (Platt, isotonic and others) for clinical models. — Huang Y, Li W, Macheret F, Gabriel RA, Ohno-Machado L. A tutorial on calibration measurements and calibration models for clinical prediction models. *JAMIA* 2020;27(4):621–633. doi:10.1093/jamia/ocz228 [not fetched]
- **TRIPOD+AI (27 items).** These items were fetched from the full text: [PMC11019967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/). Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* 2024;385:e078378. doi:10.1136/bmj-2023-078378. It supersedes TRIPOD 2015.
  - 12d: "Describe if and how any heterogeneity in estimates of model parameter values and model performance" was handled.
  - 12e: "Specify all measures and plots used (and their rationale) to evaluate model performance (eg, discrimination, calibration, clinical utility)".
  - 12f: "Describe any model updating (eg, recalibration) arising from the model evaluation".
  - 12g: how predictions were calculated for evaluation.
  - 14: approaches to model fairness.
  - 15: "Provide details and rationale for any classification and how the thresholds were identified".
  - 23a: "Report model performance estimates with confidence intervals, including for any key subgroups".
  - 23b: "If examined, report results of any heterogeneity in model performance across clusters".
  - 24: "Report the results from any model updating, including the updated model and subsequent performance".
  - Glossary: calibration "is best assessed graphically" with estimated values on x and observed on y with a smoothed flexible curve. Evaluation includes "model calibration (eg, calibration plot, calibration slope)" and "clinical utility (eg, decision curve analysis)".

### Inferences
- A minimum set that meets TRIPOD+AI 12e/23a/23b for each setup (A→B, B→A, mix→A, mix→B): a loess calibration curve with a rug or histogram of predictions, calibration-in-the-large, calibration slope, ICI/E50/E90, scaled Brier, and patient-bootstrap CIs, reported per setup and never pooled (matches the project's "never merge" rule).
- Prefer loess or SmoothECE curves to 10-bin reliability diagrams. With 2% prevalence, almost all hours sit in the lowest bin, so equal-width bins are nearly empty at high risk. If bins are used, use quantile bins.

### Gaps
- I could not open the full text of Van Calster 2019 (BMC/Springer and PMC blocked automated fetches). The "≥200 events and ≥200 non-events" rule and its exact wording are unverified here.
- I found no source giving accepted ICI thresholds. Austin & Steyerberg explicitly say there is none.

## 2. Recalibration methods; leakage-free fitting; which label to calibrate to; regression score → probability

### Takeaway
Use Platt/logistic recalibration (2 parameters, monotone, rank-preserving, so it leaves AUROC and the alarm set unchanged once the threshold is mapped) as the default. Use isotonic only with large calibration sets (more than about 1000 samples, and in practice many events). Beta calibration is a 3-parameter middle ground. The calibrator must be fitted on out-of-fold predictions of the training side only, exactly like the threshold. A raw regression score can be turned into a probability by fitting logistic regression of a binary label on the score.

### Cited Findings
- **Platt (sigmoid) scaling** fits p(y=1|f) = 1/(1+exp(Af+B)) by maximum likelihood. It is most effective for small samples or under-confident models, but assumes a sigmoid-shaped distortion and symmetric calibration error, "which can fail on highly imbalanced problems". **Isotonic** fits a non-decreasing step function and can fix any monotone distortion, but overfits more on small data. It "performs as well as or better than sigmoid when there are enough samples (greater than ~1000)". Isotonic introduces ties, which can change ROC-AUC; sigmoid is strictly monotone and preserves rankings. — [scikit-learn, Probability calibration](https://scikit-learn.org/stable/modules/calibration.html) [fetched]
- **Leakage-safe mechanics in sklearn.**
  - `CalibratedClassifierCV(ensemble=False)` fits one calibrator on `cross_val_predict` out-of-fold predictions and then refits the base model on all data.
  - `ensemble=True` fits k (model, calibrator) pairs and averages them.
  - A pre-fitted model is wrapped with `FrozenEstimator`, and the user "must ensure the classifier's training data is disjoint from the calibration data". Every class must appear in every fold.
  - `CalibratedClassifierCV` targets classifiers; regressors are not covered.
  - Source: [scikit-learn, Probability calibration](https://scikit-learn.org/stable/modules/calibration.html) [fetched]
- **Original methods** [not fetched]:
  - Platt J. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: *Advances in Large Margin Classifiers*, MIT Press, 1999.
  - Zadrozny B, Elkan C. Transforming classifier scores into accurate multiclass probability estimates. KDD 2002. doi:10.1145/775047.775151.
  - Niculescu-Mizil A, Caruana R. Predicting good probabilities with supervised learning. ICML 2005. doi:10.1145/1102351.1102430. Its finding: boosted trees produce distorted, sigmoid-shaped probabilities that Platt or isotonic fixes.
- **Beta calibration** [not fetched]: Kull M, Silva Filho T, Flach P. Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers. AISTATS 2017, PMLR 54:623–631. It fits logit(p) = a·ln(s) − b·ln(1−s) + c on scores s ∈ (0,1), so it includes the identity map, which Platt on raw scores does not. It needs inputs in (0,1), so it does not apply directly to an unbounded U1 − U0 score; a first squashing step would be needed.

### Inferences (applied to our model; opinion)
- **Our score is already in utility units.** The model regresses U1 − U0, which is the expected gain of alarming over not alarming in that hour. If the regression were *calibrated in the regression sense* (E[U1 − U0 | ŝ] = ŝ), the utility-optimal rule would be "alarm iff ŝ > 0". The official utility is a sum of per-hour points, normalised by dataset constants, so the gain is additive across hours. Two consequences follow:
  1. A first, label-free calibration check needs no probability at all: plot the binned or loess mean of realised `utility_diff` (with the target weight) against the predicted score, over out-of-fold rows. Slope 1 and intercept 0 mean calibrated.
  2. The distance of the tuned threshold from 0 is itself a symptom of calibration-in-the-large error of the utility regression. It is worth reporting next to the threshold.

  This is my derivation, not a published result. It assumes the hours' utilities are additive and that the threshold is a single global cut.
- **Probability for clinicians.** To show a risk (%) per hour, fit a logistic recalibration `logit P(y=1) = a + b·ŝ` on out-of-fold training-side scores of the same setup, never on the eval side. Store (a, b) in the run folder next to the frozen threshold. The map is monotone, so the alarm set is identical: alarm ⇔ ŝ > thr ⇔ p > σ(a + b·thr). Utility and lead time do not change; only the displayed number does. Isotonic is also feasible, given ~10^5–10^6 OOF hours and a few thousand septic patients, but it creates ties and plateaus that look odd on an hourly trajectory. Platt plus a loess check is simpler.
- **Which label to calibrate to.** Choose one and state it, because it defines what the probability means:
  - (a) `SepsisLabel` at hour t, i.e. P(onset within the next 6 h or already within 6 h before onset). This is the hourly label the dataset provides, already shifted; never shift it again.
  - (b) "Onset in (t, t+h]" for a clinically chosen h (e.g. 6 or 12 h). This requires t_sepsis = first label-1 row + 6, and hours after onset excluded or treated as already positive.

  (a) is the simplest and consistent with the B1 logistic baseline. (b) is closer to what a clinician asks ("will this patient become septic in the next h hours?"). Either way it is a label, built from the full record, so it belongs in `labels/`, never in `features/`. Hours with dt > 3 for septic patients (target weight 0) should be excluded from the calibration fit for consistency with the scorer.
- **The fit unit must match the threshold's.** Fit the calibrator per setup: A→B on A-dev OOF; B→A on B-dev OOF; mix per outer fold on the inner OOF. That gives four calibrators, mirroring the four thresholds.

### Gaps
- I found no published work on calibrating a model trained on the PhysioNet 2019 utility difference (U1 − U0) into probabilities. The approach above is reasoning, not evidence.
- Beta calibration and the Niculescu-Mizil & Caruana results were not re-checked this session.

## 3. External validation and dataset shift: intercept update vs full refit; calibration drift

### Takeaway
When a model moves to a new hospital, the commonest failure is calibration-in-the-large: a different base rate and a different ordering intensity. The standard updating ladder is (1) recalibration in the large (intercept only), (2) logistic recalibration (intercept + slope), (3) revision or refit. A closed testing procedure picks the smallest adequate step and avoids overfitting. Calibration also drifts over time and should be monitored.

### Cited Findings
- **Updating ladder and closed testing.** Updating can stay with the original model, re-estimate only the intercept, re-estimate intercept and slope, or revise all coefficients. The closed testing procedure tests these in sequence while keeping the type I error about at nominal level. In the worked example, revising all coefficients was "significant" against the original model but overfit (calibration slope at internal validation 0.86). Closed testing chose recalibration in the large, without overfitting. — Vergouwe Y, Nieboer D, Oostenbrink R, Debray TPA, Murray GD, Kattan MW, Koffijberg H, Moons KGM, Steyerberg EW. A closed testing procedure to select an appropriate method for updating prediction models. *Stat Med* 2017;36(28):4529–4539. doi:10.1002/sim.7179 [abstract via search] — [UTwente PDF](https://ris.utwente.nl/ws/files/19211184/Vergouwe_et_al_2017_Statistics_in_Medicine.pdf); [EUR](https://repub.eur.nl/pub/96684)
- **Updating methods compared** [not fetched]: Janssen KJM, Moons KGM, Kalkman CJ, Grobbee DE, Vergouwe Y. Updating methods improved the performance of a clinical prediction model in new patients. *J Clin Epidemiol* 2008;61(1):76–86. doi:10.1016/j.jclinepi.2007.04.018. Simple recalibration methods often suffice in a new setting; revision needs more data.
- **Interpreting external validation** [not fetched]: Debray TPA, Vergouwe Y, Koffijberg H, Nieboer D, Steyerberg EW, Moons KGM. A new framework to enhance the interpretation of external validation studies of clinical prediction models. *J Clin Epidemiol* 2015;68(3):279–289. doi:10.1016/j.jclinepi.2014.06.018. It separates reproducibility (similar case-mix) from transportability (different case-mix) by measuring how related the development and validation samples are, e.g. with a membership model that predicts which dataset a patient comes from.
- **Calibration drift** [not fetched]: Davis SE, Lasko TA, Chen G, Siew ED, Matheny ME. Calibration drift in regression and machine learning models for acute kidney injury. *JAMIA* 2017;24(6):1052–1061. doi:10.1093/jamia/ocx030. Calibration of hospital models degraded over time, at different rates by method, so monitoring and periodic updating are needed.
- **Real-world sepsis example** [not fetched]: Wong A, Otles E, Donnelly JP, et al. External validation of a widely implemented proprietary sepsis prediction model in hospitalized patients. *JAMA Intern Med* 2021;181(8):1065–1070. doi:10.1001/jamainternmed.2021.2626. It reported much lower discrimination than the developer claimed, and many alerts.
- **Our data** [not fetched]: Reyna MA, Josef CS, Jeter R, et al. Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019. *Crit Care Med* 2020;48(2):210–217. doi:10.1097/CCM.0000000000004145. It defines the utility function and the hospitals A, B and hidden C. Entries scored much lower on the hidden third hospital, which shows cross-site shift.

### Inferences (opinion)
- **A→B and B→A are exactly the external-validation setting.** Report calibration-in-the-large and slope *before* any update, because these numbers show transportability. Hospitals A and B differ in septic prevalence and in lab-ordering intensity, so expect intercept shifts.
- **Updates in the deployment sense need data from the target hospital**, and in A→B that is the eval side. Any intercept update fitted on B-dev therefore breaks the project's rule that every statistic is fitted on the training side.
- The honest options are:
  - (i) report uncorrected calibration for A→B and B→A, and treat the intercept shift as the finding;
  - (ii) as a clearly labelled *analysis-only* "what if a site recalibrated with local data" experiment, fit the intercept on a patient-level split of the eval side (e.g. half of B-dev) and evaluate on the other half. It never enters the LOG or a keep decision.
- **Mix is closer to internal validation.** Mix→A vs mix→B intercepts show whether one pooled calibrator suits both sites. If they differ, that is heterogeneity across clusters under TRIPOD+AI 23b.
- **The tuned threshold faces the same transport problem.** The A-tuned threshold applied to B is an implicit "no update" choice. This fits the project's pessimistic-number framing.

### Gaps
- Janssen 2008, Debray 2015, Davis 2017, Wong 2021 and Reyna 2020 were not re-fetched; check page numbers and DOIs before citing.
- I did not find a study that compared intercept-only vs full refit specifically for hourly ICU sepsis models across PhysioNet hospitals.

## 4. Clustered, time-series data: patient-level vs hour-level calibration; patient bootstrap

### Takeaway
Hourly predictions are clustered within patients. Point estimates of hour-level calibration are fine, but CIs must resample patients, not hours. Report hour-level calibration (what the model outputs) together with a patient-level view (e.g. maximum risk over the stay vs patient-level sepsis). The two answer different questions.

### Cited Findings
- TRIPOD+AI asks for CIs on performance (23a) and for heterogeneity across clusters (12d, 23b), and points to TRIPOD-Cluster for clustered data. — [Collins et al. 2024, PMC11019967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/) [fetched]
- Austin & Steyerberg recommend checking calibration within risk strata, since a method can be calibrated in one range and not another. — [PMC6771733](https://pmc.ncbi.nlm.nih.gov/articles/PMC6771733/) [fetched]
- SmoothECE diagrams include bootstrap uncertainty bands. — [Błasiok & Nakkiran 2024](https://arxiv.org/abs/2309.12236) [search abstract]
- [not fetched] Debray TPA, Collins GS, Riley RD, et al. Transparent reporting of multivariable prediction models developed or validated using clustered data: TRIPOD-Cluster checklist. *BMJ* 2023;380:e071018. doi:10.1136/bmj-2022-071018. Here "clusters" means centres or datasets, i.e. our hospitals, not repeated hours.

### Inferences (opinion)
- **CIs.** Use a patient-cluster bootstrap: resample patient ids with replacement within each eval set, keep all their hours, and recompute curve, intercept, slope and ICI. 1000–2000 replicates. Stratify by septic status so each replicate keeps the septic share. This matches the project's existing patient-bootstrap CIs in the VoI screen (`sepsis.eval.rate`).
- **The calibration fit can use all hours** (the point estimate is unbiased under clustering). Only the standard errors are wrong if hours are treated as independent.
- **Patient-level calibration.** Compare max over stay (or the score at a fixed ICULOS horizon) with patient-level `septic`. Note that a probability calibrated per hour is not calibrated as the max over hours, because the max is biased upward by the number of hours. Report patient-level discrimination and lead time (already in `scores.json`) rather than calibrating a max.
- **Stratify the calibration curves** by ICULOS band (e.g. 0–12, 12–48, >48 h). ICULOS is the strongest predictor and its distribution differs by hospital. This also shows the late-stay over-alarming typical of these models.

### Gaps
- I found no primary source that specifically handles calibration of repeated hourly predictions (landmarking style) in sepsis. The recommendations above are standard cluster-bootstrap practice applied by analogy.

## 5. Does calibration matter with a fixed tuned threshold? Net benefit and DCA; calibration of VoI / uplift estimates

### Takeaway
For a single fixed decision threshold tuned on out-of-fold data, only the *ranking around the threshold* matters for the decision. Calibration is not needed for the alarm itself, but it matters for (a) displaying risk to clinicians, (b) transporting the threshold to a new hospital or prevalence, (c) decision curves across thresholds, and (d) any downstream quantity compared on an absolute scale. In our system that includes VoI_P compared with λ × cost_P and across panels. Miscalibration always lowers net benefit at a fixed threshold, and overfitting, which makes predictions too extreme, is the harmful kind.

### Cited Findings
- **Miscalibration lowers net benefit.** In simulations of over- and underestimation and of over- and underfitting, "miscalibration always reduced Net Benefit". "Underfitting never resulted in a harmful model". The impact of miscalibration decreased as discrimination increased. Net benefit was less sensitive to miscalibration at thresholds near the event rate. — Van Calster B, Vickers AJ. Calibration of risk prediction models: impact on decision-analytic performance. *Med Decis Making* 2015;35(2):162–169. doi:10.1177/0272989X14547233 [abstract via search] — [Lirias preprint](https://lirias.kuleuven.be/bitstream/123456789/461010/2/Calibration%20and%20decision%20curve%20analysis%20230714%20Submitted%20to%20MDM.pdf); [RePEc](https://ideas.repec.org/a/sae/medema/v35y2015i2p162-169.html)
- **Moderate calibration guarantees non-harmful decisions.** — [Van Calster et al. 2016](https://lirias.kuleuven.be/retrieve/577522) [abstract via search]
- **Decision curve analysis** [not fetched]: Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Med Decis Making* 2006;26(6):565–574. doi:10.1177/0272989X06295361. Net benefit = TP/N − FP/N × p_t/(1 − p_t), where the threshold probability p_t encodes the harm:benefit ratio of acting. The model is compared with "treat all" and "treat none" over a range of p_t. Net benefit at a probability threshold assumes the predicted probabilities are calibrated.
- **DCA reporting guidance** [not fetched]: Vickers AJ, van Calster B, Steyerberg EW. A simple, step-by-step guide to interpreting decision curve analysis. *Diagn Progn Res* 2019;3:18. doi:10.1186/s41512-019-0064-7.
- **Calibration of treatment-effect (uplift) predictions.** Formal approaches to HTE calibration had been "limited to the calibration slope". Xu & Yadlowsky define ℓp-ECE for treatment effects, estimated with AIPW (doubly robust) scores and a histogram estimator. It builds on RATE (Yadlowsky et al.), the basis of our TOC/AUTOC screen. Code: github.com/CrystalXuR/ECETH. — Xu Y, Yadlowsky S. Calibration Error for Heterogeneous Treatment Effects. AISTATS 2022, PMLR 151:9280–9303. arXiv:2203.13364 [abstract via search] — [PMLR](https://proceedings.mlr.press/v151/xu22c.html); [arXiv](https://arxiv.org/abs/2203.13364)

### Inferences (opinion)
- **Risk model.** The official utility *is* a decision-analytic net-benefit-like measure with fixed, asymmetric hourly rewards. Our threshold tuning on OOF scores is therefore already the decision-analytic step, and it makes the alarm rule invariant to monotone miscalibration *within a setup*. Calibration matters when the threshold is transported (A→B, B→A), and the regression-calibration check in section 2 (threshold far from 0) shows how much the score scale shifts.
- **A standard DCA** (net benefit vs probability threshold, after logistic recalibration to `SepsisLabel`) is a useful *clinical* complement to the utility. It shows the range of harm:benefit trade-offs over which the model beats "alarm all" and "alarm none", which the single utility number hides. Compute it per setup with patient-bootstrap bands. It is evaluation-only and reads labels.
- **VoI model: where calibration directly changes decisions.** VoI_P is in utility points, and:
  1. The VoI policy compares VoI_P with a *fixed* λ × cost_P, an absolute-scale comparison. VoI that is miscalibrated in the large shifts how much is ordered.
  2. It takes the argmax across panels, a cross-panel comparison. If one panel's VoI is inflated relative to another's, the argmax is biased even when each panel's ranking (TOC) is good.

  REDUCE with a λ quantile (`drop_share`) is invariant to a *common* monotone distortion, because the quantile adapts. It is not invariant to *panel-specific* scale errors, because the quantile is taken over all panels' VoI_P / cost_P pooled.
- **Recommended VoI calibration checks**, all out-of-fold on the training side, using the hard `gain_h12` as the true value as in the VoI screen:
  - (a) per panel, a loess or binned curve of mean realised gain vs predicted VoI_P, with slope and intercept (regress gain on VoI_P), patient-bootstrap CIs;
  - (b) per panel, calibration of the hurdle's P(available) part (a true probability, so standard reliability metrics apply);
  - (c) a cross-panel check: within quantile bins of predicted VoI pooled over panels, is the realised gain similar across panels?

  The realised gain is observed directly (both arms are simulated from the record), so it is not a counterfactual. AIPW machinery (Xu & Yadlowsky) is therefore not needed for our *simulated* VoI targets, but it would be needed if VoI were ever estimated from observational ordering decisions.
- **If VoI_P is miscalibrated**, a monotone per-panel recalibration (Platt-like linear `gain ≈ a_P + b_P·VoI_P`, or isotonic) can be fitted on the out-of-fold training-side rows and frozen, exactly as λ is. This is a candidate change for `compare-runs`, not a default.

### Gaps
- Vickers & Elkin 2006 and the 2019 DCA guide were not re-fetched this session.
- I found no published work on calibrating value-of-information estimates for lab ordering specifically. The VoI recommendations are an analogy to HTE/uplift calibration.

## 6. Python tooling

### Takeaway
sklearn provides Platt, isotonic and temperature scaling, and a binned `calibration_curve`. It does not calibrate regressors. `relplot` gives SmoothECE and smoothed reliability diagrams. Loess, ICI and intercept/slope take a few lines with `statsmodels`.

### Cited Findings
- **scikit-learn (stable docs, 1.x).** `CalibratedClassifierCV` with `method="sigmoid"|"isotonic"|"temperature"`; `ensemble=True/False`; `FrozenEstimator` for pre-fitted models; `CalibrationDisplay.from_estimator` / `calibration_curve` for binned reliability diagrams (mean predicted probability vs fraction of positives per bin); `IsotonicRegression` as the underlying calibrator. — [scikit-learn, Probability calibration](https://scikit-learn.org/stable/modules/calibration.html) [fetched]
- `relplot` (Python) implements SmoothECE and smoothed reliability diagrams with bootstrap bands and prediction density. — [Błasiok & Nakkiran, arXiv:2309.12236](https://arxiv.org/abs/2309.12236) [search abstract]. The package name came from the user's prompt and is not confirmed in the snippets; check the paper's code link.
- Austin & Steyerberg provide R code (loess) for ICI/E50/E90/Emax in their appendix. — [PMC6771733](https://pmc.ncbi.nlm.nih.gov/articles/PMC6771733/) [fetched]
- R reference implementation of flexible calibration curves with intercept, slope and ICI (useful to cross-check a Python port): CRAN package `CalibrationCurves` (Van Calster group). — [CRAN vignette](https://cran.r-project.org/web/packages/CalibrationCurves/vignettes/CalibrationCurves.html) [search result only]
- `ECETH` (R/Python, GitHub) for treatment-effect calibration error. — [PMLR Xu & Yadlowsky](https://proceedings.mlr.press/v151/xu22c.html) [search abstract]

### Inferences (opinion): minimal implementation for this repo
- **Scorer-free, pure functions** in `sepsis.eval` (a new `calibration.py`):
  - `calibration_in_the_large(y, p)`: logistic GLM `y ~ 1` with offset logit(p), via `statsmodels.GLM(..., offset=)`.
  - `calibration_slope(y, p)`: `y ~ logit(p)`.
  - `loess_curve(y, p, frac)`: `statsmodels.nonparametric.lowess`.
  - `ici_e50_e90(y, p)`.
  - `scaled_brier(y, p)`.
  - `patient_bootstrap(fn, df, n, seed)`.
  - For the utility regression, `regression_calibration(utility_diff, score, weight)`: weighted binned means and a weighted OLS slope and intercept.
- **The recalibration map** (a, b per setup) is fitted where the threshold is fitted (OOF training side) and saved next to `threshold` in the run folder. Constants such as the loess `frac`, the bootstrap count and the ICULOS strata go in `configs/eval.yaml`, never as literals.
- `CalibratedClassifierCV` does not fit our setup. The model is a regressor, and our OOF predictions already exist. Fit `LogisticRegression` (very large C, i.e. effectively unpenalised) or `IsotonicRegression` directly on the stored OOF scores.

### Gaps
- I did not check which scikit-learn version introduced `FrozenEstimator` and `method="temperature"`. The fetched page does not say; the version is likely 1.6+, which is unverified.
