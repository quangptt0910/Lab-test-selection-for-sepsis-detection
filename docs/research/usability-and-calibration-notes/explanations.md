# Explainability for an hourly sepsis risk alarm and a VoI lab-ordering recommendation

Scope: how to explain (a) the LightGBM U1-U0 risk score / alarm and (b) the per-panel VoI order/keep vs wait/drop recommendation; evidence on whether explanations help clinicians; how explanation quality is evaluated; practical artifacts for this project.

Source status legend: [fetched] = page read in this session; [search] = from search-result abstracts/metadata only; [known] = standard citation given from prior knowledge, not re-opened this session (verify before quoting numbers).

## Q1. Local explanations of the risk score: TreeSHAP, per-hour top features, temporal and counterfactual explanations

### Takeaway
TreeSHAP gives exact, additive per-hour attributions for LightGBM at polynomial cost and was built and first showcased on clinical early-warning problems (Prescience, hypoxaemia); for our regressor it explains the raw score in U1-U0 units, not a probability, so explanations must be framed relative to the frozen threshold. Temporal context (trajectory, "what changed since last hour") is what ICU clinicians ask for, and counterfactuals are a natural fit for "what would flip the alarm".

### Cited Findings
- Lundberg et al., "Explainable machine-learning predictions for the prevention of hypoxaemia during surgery", Nature Biomedical Engineering 2(10):749-760, 2018, DOI 10.1038/s41551-018-0304-0. Prescience predicts hypoxaemia risk and explains the contributing risk factors in real time during anaesthesia, trained on minute-by-minute EMR data from >50,000 surgeries [search] — [DOI](https://doi.org/10.1038/s41551-018-0304-0); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC6467492)
- Prescience reported benefit: the summary estimates anaesthesiologists' anticipation of hypoxaemia events would rise from 15% to 30% with the system [search, catalogue abstract] — [British Library record](https://eld.bl.uk/catalog/100084892542_0x000001). The UW press release's "2.4 million more cases per year" is a press estimate, not a peer-reviewed result — [UW News](https://www.washington.edu/news/2018/10/10/prescience)
- Lundberg et al., "From local explanations to global understanding with explainable AI for trees", Nature Machine Intelligence 2:56-67, 2020, DOI 10.1038/s42256-019-0138-9: (1) polynomial-time algorithm for exact game-theoretic (Shapley) explanations of tree ensembles, (2) SHAP interaction values for local interaction effects, (3) global tools built by aggregating many local explanations (summary/dependence plots), "retaining local faithfulness"; applied to three medical problems; implemented as TreeExplainer and partly built into XGBoost, LightGBM and CatBoost [search] — [Nature MI](https://doi.org/10.1038/s42256-019-0138-9); [arXiv 1905.04610](https://arxiv.org/abs/1905.04610); [PubMed](https://pubmed.ncbi.nlm.nih.gov/32607472/)
- SHAP TreeExplainer docs [fetched]: `feature_perturbation="tree_path_dependent"` needs no background data and uses training counts per leaf; `"interventional"` needs a background set (docs suggest 100-1000 samples, runtime linear in its size) and treats feature dependence "following causal inference rules"; `model_output="raw"` explains the trees' native output and "for regression models raw is the standard output"; `probability`/`log_loss` outputs only with interventional; `check_additivity` verifies that SHAP values sum to the model output (margin only) — [shap.TreeExplainer docs](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)
- LightGBM itself exposes TreeSHAP contributions via `predict(..., pred_contrib=True)` (per-feature contributions plus expected value) [known] — [LightGBM Booster.predict docs](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Booster.html)
- Tonekaboni et al. (ICU/ED clinicians) say they want *temporal* explanations: the patient trajectory or change in state behind a prediction, especially in the ICU; and "the variables that have derived the decision of the model" [fetched] — [arXiv 1905.05134](https://arxiv.org/abs/1905.05134); [PMLR v106](https://proceedings.mlr.press/v106/tonekaboni19a.html)
- TimeSHAP (Bento et al., KDD 2021): KernelSHAP extension for sequence models giving event-(timestep), feature- and cell-level attributions; cell-level needs pruning/grouping because cells grow as events x features [search] — [arXiv 2012.00073](https://arxiv.org/abs/2012.00073); [code](https://github.com/feedzai/timeshap)
- DeltaSHAP (arXiv 2507.02342) targets online clinical monitoring: explaining *changes* in prediction between consecutive time points, with deletion-AUC faithfulness metrics on MIMIC-III decompensation [search, preprint] — [arXiv 2507.02342](https://arxiv.org/html/2507.02342v2)
- Counterfactual explanations: Wachter, Mittelstadt & Russell, "Counterfactual explanations without opening the black box", Harvard JOLT 31(2), 2018: the smallest change to inputs that changes the decision [known] — [arXiv 1711.00399](https://arxiv.org/abs/1711.00399)
- Shapley-attribution caveats: Kumar et al., "Problems with Shapley-value-based explanations as feature importance measures", ICML 2020 (PMLR 119): Shapley attributions are not causal, depend on the chosen value function / background, and do not tell users how to act [known] — [PMLR](https://proceedings.mlr.press/v119/kumar20e.html)

### Inferences
- For our B2 regressor, SHAP on `raw` output sums to the predicted U1-U0 score: base value + contributions = score. A clinician-facing card should show the score's position vs the frozen threshold ("score 0.12 above threshold") and which contributions pushed it over, not a probability. Do not call SHAP values "% risk".
- Because forward-filling makes stale labs look current, show each lab feature with its `hours_since_<panel>` next to it; a high SHAP on a 20-hour-old lactate is a different message than on a fresh one.
- ICULOS is the strongest single predictor (CONTEXT.md); expect it near the top of many explanations. It is faithful but not actionable; consider showing it separately ("time in ICU") from physiological drivers.
- Cheap temporal explanation for a tree model: SHAP delta between hour t-1 and hour t (which features moved the score this hour), and a sparkline of the score with the threshold line. This answers the "why now" question without TimeSHAP (which is for RNNs).
- Counterfactual for the alarm: since the alarm is `score > threshold`, a "what would need to change to clear/raise the alarm" can be computed by perturbing one feature at a time over clinically plausible ranges (`configs/cleaning.yaml`). Restrict to actionable/observable features and say it is a model sensitivity, not a treatment effect.
- tree_path_dependent vs interventional matters with correlated vitals (HR, shock index, MAP/SBP/DBP; PartialSOFA and its components): attributions can split differently. Pick one, state it, and use the training-side background for interventional (hard rule: statistics from the training side only).

### Gaps
- Exact AUROC/performance numbers and the clinician-study protocol of Prescience were not read from full text this session.
- No peer-reviewed study found that evaluates SHAP explanations specifically for a PhysioNet 2019 / sepsis LightGBM alarm with clinicians.

## Q2. Explaining a test recommendation (VoI / active feature acquisition)

### Takeaway
There is little published work on explaining lab-ordering or active-feature-acquisition recommendations to clinicians; the closest is ExOSITO (CHIL 2025), which uses clinical rules as side information to make ICU blood-test recommendations interpretable. A VoI recommendation decomposes naturally into its own model parts (availability, expected gain, price lambda, which alarm decision it could flip), and guideline rules supply natural-language reasons; that design is our inference, not an evaluated method.

### Cited Findings
- Ji, Kajdacsy-Balla Amaral, Goldenberg & Krishnan, "ExOSITO: Explainable Off-Policy Learning with Side Information for Intensive Care Unit Blood Test Orders", CHIL 2025, PMLR 287:337-368: off-policy (causal bandit) learning with privileged information to recommend a minimal set of ICU labs; reward combines information added, compliance with clinically approved rule-based minimum expectations, and cost; reported to reduce cost without omitting vital orders vs physician policy; authors frame it as an interpretable clinician-facing tool [search] — [PMLR](https://proceedings.mlr.press/v287/ji25a.html); [arXiv 2504.17277](https://arxiv.org/abs/2504.17277)
- ExOSITO notes an earlier Ji et al. (2024) study found no significant differences across learned lab-ordering policies, attributed to the logging policy and to mortality as sole reward [search] — [arXiv 2504.17277](https://arxiv.org/abs/2504.17277)
- AFA survey (2025): AFA is an agent that sequentially decides which feature values to acquire per instance and when to stop, trading accuracy against acquisition cost [search] — [arXiv 2502.11067](https://arxiv.org/pdf/2502.11067)
- ICML 2025 "Active feature acquisition via explainability-driven ranking": per-instance feature-importance (explanation) rankings used to order acquisitions; reported to beat prior AFA under a fixed budget [search] — [ICML 2025 poster](https://icml.cc/virtual/2025/poster/45710)
- Clinicians in Tonekaboni et al. want outputs that are *actionable* and align with "expectations and clinical presentation", and want an uncertainty/certainty score as a complement (possibly as a reporting threshold), while flagging "alarm or click fatigue" [fetched] — [arXiv 1905.05134](https://arxiv.org/html/1905.05134v2)
- Sivaraman et al. (CHI 2023): for an RL sepsis treatment recommender, an "Alternative Treatments" view (ranked action values, colour-coded by how often clinicians historically chose each) was one of the tested formats; clinicians often "negotiated" (accepted the type but not the dose/timing) [fetched] — [arXiv 2302.00096](https://arxiv.org/abs/2302.00096)

### Inferences
- A VoI explanation card for "order LACTATE now" can be built entirely from quantities we already compute (ADR-0010/0011), each faithful by construction:
  1. Availability: P(available | x) ("a lactate is likely to exist/return").
  2. Expected gain: E[gain_h12 | available, x] in utility points, and its sign parts (expected benefit from catching an alarm vs expected cost from a false alarm, `sign_split`).
  3. Price: lambda x cost_P and the margin VoI_P - lambda x cost_P; the runner-up panel and its margin (the "alternative actions" view Sivaraman et al. tested).
  4. Decision at stake: current score vs threshold distance ("score is 0.05 below threshold; a lactate value in the high range would cross it"), i.e. which alarm decision it could flip. This is a what-if on the *risk* model: re-score the current feature row with lactate set to low/median/high training-side quantiles.
  5. Reason link: matching SSC rules (FORCE/PRIOR) shown with their provenance (`guideline_statement` vs `project_assumption`).
- For "this draw can be skipped" (REDUCE drop): show that the risk score is far from the threshold, so no plausible value of that panel flips the alarm in the next 12 h, plus `hours_since_<panel>` and the last value. State that the drop is about *alarm utility only*, not other clinical uses of the test (a gap the guideline layer should flag).
- SHAP on the VoI regressor/classifier explains why the model *predicts* high VoI (e.g., "score near threshold, lactate 14 h old"), which is useful for debugging but is a second-order explanation; for clinicians the decomposition above is more direct.
- Uncertainty: the VoI screen already produces patient-bootstrap CIs per panel (TOC/AUTOC); a card can carry the panel's verdict (`learnable` / `underpowered` / `no_value`) as a reliability badge rather than a per-patient CI.

### Gaps
- No peer-reviewed user study found that evaluates clinician-facing explanations of lab-test or AFA recommendations specifically (searched once; the closest are technical AFA papers and ExOSITO).
- No study found that tests "expected change in risk if X is measured" displays with clinicians.

## Q3. Evidence on whether explanations help clinicians (and automation bias)

### Takeaway
Randomized and controlled evidence says explanations modestly help when the model is right, do not protect against a wrong/biased model, raise perceived usefulness and confidence more than they change decisions, and do not by themselves reduce overreliance. Expert opinion (Ghassemi et al.) argues validation, not post-hoc explanation, should carry the trust burden.

### Cited Findings
- Jabbour et al., "Measuring the Impact of AI in the Diagnosis of Hospitalized Patients: A Randomized Clinical Vignette Survey Study", JAMA 330(23):2275-2284, 2023 (NCT06098950); 457 hospitalist physicians/NPs/PAs, 13 US states; pneumonia/heart failure/COPD vignettes; explanations = Grad-CAM heatmaps [fetched]. Baseline accuracy 73.0% (95% CI 68.3-77.8). Standard model: +2.9 pp (0.5-5.2) without explanation, +4.4 pp (2.0-6.9) with. Systematically biased model: -11.3 pp (-15.5 to -7.2) without, -9.1 pp (-13.2 to -4.9) with; explanation vs no explanation under bias +2.3 pp (-2.7 to 7.2; P=.37), not significant. Conclusion: "AI model explanations did not help clinicians recognize systematically biased AI models." (Evidence) — [PMC10731487](https://pmc.ncbi.nlm.nih.gov/articles/PMC10731487)
- Tonekaboni, Joshi, McCradden & Goldenberg, "What Clinicians Want: Contextualizing Explainable Machine Learning for Clinical End Use", MLHC 2019, PMLR 106:359-380: interviews with 10 clinicians (6 ICU, 4 ED) at SickKids Toronto. Wanted: patient- and population-level feature importance; temporal trajectories; certainty scores; models mirroring evidence-based reasoning. Similar-patient (instance) examples seen as less useful under ICU/ED time pressure. (Qualitative evidence, small n) [fetched] — [arXiv 1905.05134v2](https://arxiv.org/html/1905.05134v2); [PMLR](https://proceedings.mlr.press/v106/tonekaboni19a.html)
- Ghassemi, Oakden-Rayner & Beam, "The false hope of current approaches to explainable artificial intelligence in health care", Lancet Digital Health 3(11):e745-e750, 2021, DOI 10.1016/S2589-7500(21)00208-9. Viewpoint: current post-hoc XAI is unlikely to deliver trust/transparency/bias detection for individual patient decisions; recommends rigorous internal and external validation and warns against mandating explainability for deployment. (Opinion) [search] — [DOI](https://doi.org/10.1016/S2589-7500(21)00208-9); [DOAJ](https://doaj.org/article/355ffa5c85d544cda02dc0e2d717f714)
- Sivaraman, Bukowski, Levin, Kahn & Perer, "Ignore, Trust, or Negotiate: Understanding Clinician Acceptance of AI-Based Treatment Recommendations in Health Care", CHI 2023: 24 ICU clinicians, 4 MIMIC-IV sepsis cases, RL "Sepsis-AI" (AI Clinician replication) for fluids/vasopressors; conditions No AI, Text Only, SHAP Feature Explanation, Alternative Treatments (fixed order). SHAP explanation rated more useful than text only (delta 0.83, p=0.018) and raised confidence more (delta 1.08, p<0.001), but concordance with AI was ~42% in every condition (33% base rate) with no significant effect of visualization; 12/24 "negotiated" partial acceptance; authors argue binary concordance is not a reliable measure of influence. (Evidence, small n, fixed order) [fetched] — [arXiv 2302.00096](https://arxiv.org/abs/2302.00096)
- npj Digital Medicine 6:206 (2023), DOI 10.1038/s41746-023-00955-z (Nagendran et al., AI Clinician sepsis dosing; author list not verified this session): 86 ICU doctors (31 senior, 42 intermediate, 13 junior); arms included peer-clinician doses, AI suggestions and simple XAI. Abstract: "impact of simple XAI was low in this setting" and casts "doubt on the utility of self-reports as a valid metric for assessing XAI in clinical experts". (Evidence) [search] — [npj Digital Medicine](https://www.nature.com/articles/s41746-023-00955-z)
- Nagendran, Festor, Komorowski, Gordon & Faisal, "Eye tracking insights into physician behaviour with safe and unsafe explainable AI recommendations", npj Digital Medicine 7:202 (2024): 19 ICU physicians in a simulation suite, safe vs unsafe AI suggestions with XAI, eye-tracking as objective measure [search] — [Imperial record](https://spiral.imperial.ac.uk/entities/publication/1d36e008-6740-49b0-96f1-1d713720167c)
- Buçinca, Malaya & Gajos, "To Trust or to Think: Cognitive Forcing Functions Can Reduce Overreliance on AI in AI-assisted Decision-making", PACM HCI 5(CSCW1), 2021, DOI 10.1145/3449287: 199 MTurk participants (non-clinical task); simple explanations did not reduce overreliance; cognitive forcing (e.g., decide before seeing the AI, on-demand AI) reduced but did not eliminate overreliance, and the most effective designs got the worst subjective ratings. (Evidence, lay users) [search] — [paper page](https://www.eecs.harvard.edu/~kgajos/papers/2021/bucinca2021trust.shtml); [arXiv 2102.09692](https://arxiv.org/abs/2102.09692)
- A JMIR preprint (not peer reviewed) comparing two explainable sepsis-risk interfaces with 17 clinicians (within-subject) reported automation bias in both (4/17 and 5/17), with the exploratory interface reducing appropriate skepticism among less-experienced clinicians while raising confidence without improving accuracy [search, preprint] — [JMIR preprint 104490](https://preprints.jmir.org/preprint/104490)

### Inferences
- Explanations should be designed to expose model error (e.g., "this alarm is driven mostly by ICULOS and a 20-hour-old lab") rather than to persuade; Jabbour shows clinicians do not reliably detect bias from explanations, so our own pre-deployment checks (A->B/B->A transfer, leakage review) matter more than the card.
- Measure influence beyond accept/reject (Sivaraman): for labs, record whether a user would order, defer, or order a different panel.
- Self-rated usefulness is a weak outcome (npj DM 2023; Sivaraman): if any user evaluation is run, include a behavioural measure.

### Gaps
- Full text of the 2023 npj DM paper (effect sizes, author list) could not be fetched (paywall redirect).
- No RCT found on explanations for sepsis *alarms* (as opposed to treatment recommendations) in ICU clinicians.

## Q4. How explanation quality is evaluated (offline and with users)

### Takeaway
Use a three-level framing (functional/proxy metrics without humans, simple human tasks, application-grounded with clinicians). Offline: faithfulness via deletion/insertion curves (AOPC), stability/robustness (Lipschitz-type bounds, rank agreement under small input or seed changes), sanity checks (randomized model should change the explanation). With clinicians: Tonekaboni's domain-appropriate representation, potential actionability and consistency; behavioural rather than self-report outcomes.

### Cited Findings
- Doshi-Velez & Kim, "Towards a rigorous science of interpretable machine learning" (2017): application-grounded (real task, domain experts), human-grounded (simplified tasks, lay users), functionally-grounded (proxy metrics, no humans) evaluation [known] — [arXiv 1702.08608](https://arxiv.org/abs/1702.08608)
- Tonekaboni et al. propose three clinical evaluation criteria: domain-appropriate representation (fits the task, no redundant/obscuring information), potential actionability (informs follow-up care; parsimonious, timely), consistency (explanations change when predictions change and are invariant to irrelevant design variations) [fetched] — [arXiv 1905.05134v2](https://arxiv.org/html/1905.05134v2)
- Adebayo et al., "Sanity checks for saliency maps", NeurIPS 2018: some attribution methods are nearly unchanged when model weights are randomized, so visual plausibility is not faithfulness [known] — [arXiv 1810.03292](https://arxiv.org/abs/1810.03292)
- Faithfulness via AOPC (area over the perturbation curve) and stability via estimated Lipschitz constant used for intraoperative time-series explanations [search] — [arXiv 2210.04417](https://arxiv.org/pdf/2210.04417); deletion-AUC of most/least important features on MIMIC-III decompensation in DeltaSHAP [search, preprint] — [arXiv 2507.02342](https://arxiv.org/html/2507.02342v2)
- OpenXAI: open benchmark reporting faithfulness (incl. ground-truth) and stability metrics across attribution methods (non-clinical) [search] — [arXiv 2206.11104](https://arxiv.org/abs/2206.11104)
- A 2026 reproducibility study of interpreting time-series deep clinical models reports several attribution approaches too unreliable to trust [search, preprint] — [arXiv 2603.24828](https://arxiv.org/pdf/2603.24828)
- Behavioural evaluation designs from the clinical literature: randomized vignettes with deliberately biased models (Jabbour, [PMC10731487](https://pmc.ncbi.nlm.nih.gov/articles/PMC10731487)); within-subject conditions with think-aloud and partial-acceptance coding (Sivaraman, [arXiv 2302.00096](https://arxiv.org/abs/2302.00096)); eye-tracking under safe vs unsafe suggestions (Nagendran 2024, [Imperial record](https://spiral.imperial.ac.uk/entities/publication/1d36e008-6740-49b0-96f1-1d713720167c))

### Inferences
- TreeSHAP is exact for the model given its value function, so "faithfulness" checks for us are mostly about the *display* (top-k truncation, grouping by panel) and the background choice: e.g., deletion test = replace top-k features of an alarm hour with training-side background values and report how often the alarm clears vs random-k.
- Stability checks that fit the project: (a) rank agreement (Kendall/Jaccard of top-5) of SHAP for the same patient-hour across seed repeats; (b) agreement of global importance between A->B and B->A models (hospital-specific drivers are a transfer warning); (c) hour-to-hour consistency: explanation change should track score change (Tonekaboni's consistency).
- Sanity check: SHAP of a model trained on shuffled labels should look different; a label-leaking feature would surface as dominant SHAP and is a cheap leakage alarm.
- For VoI cards: the decomposition is faithful by construction; evaluate its *calibration*: within bins of predicted VoI, mean realized hard gain_h12 (the VoI screen's TOC already does this ranking-wise).

### Gaps
- No agreed standard metric set for clinical time-series explanation quality; sources disagree on which faithfulness perturbation is appropriate (search finding, not resolved).

## Q5. Practical recommendations for a student project (artifacts and evaluation)

### Takeaway
Produce (1) global importance and dependence plots per setup, (2) per-alarm explanation cards (top SHAP drivers + last-hour change + data freshness + threshold distance), (3) per-recommendation VoI cards (availability x gain vs lambda, what-if flip, guideline reason, reliability badge), and evaluate offline (additivity, deletion, stability across seeds/hospitals) plus, if feasible, a small simulated or think-aloud review. These are inferences assembled from the evidence above; none is a validated clinical standard.

### Cited Findings
- Global understanding from aggregated local SHAP (summary, dependence, interaction plots) is the intended use of TreeExplainer — [Lundberg et al. 2020](https://doi.org/10.1038/s42256-019-0138-9)
- Clinicians prioritize feature importance, temporal change, certainty and actionability, and dislike alarm/click fatigue — [Tonekaboni et al. 2019](https://arxiv.org/html/1905.05134v2)
- Explanations can raise confidence without changing (or improving) decisions, and do not catch biased models — [Sivaraman et al. 2023](https://arxiv.org/abs/2302.00096); [Jabbour et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10731487)
- Validation should carry the trust burden (opinion) — [Ghassemi et al. 2021](https://doi.org/10.1016/S2589-7500(21)00208-9)
- Rule-based side information can make lab-ordering recommendations interpretable — [ExOSITO, CHIL 2025](https://proceedings.mlr.press/v287/ji25a.html)
- Interpretable-by-design argument (opinion): prefer inherently interpretable models for high-stakes decisions over post-hoc explanation of black boxes — Rudin, Nature Machine Intelligence 1:206-215, 2019 [known] — [DOI 10.1038/s42256-019-0048-x](https://doi.org/10.1038/s42256-019-0048-x)

### Inferences (concrete plan)
- Risk artifacts:
  - Global: SHAP summary per setup (A->B, B->A, mix fold models) on eval-side rows; dependence plots for top 5 features; compare A vs B models.
  - Per alarm card (first alarm per septic patient and a sample of false alarms): score vs threshold, top 5 positive/negative SHAP contributions grouped as vitals / labs (with `hours_since`) / clinical scores / ICULOS, SHAP delta vs previous hour, 24 h score sparkline.
  - Leakage hygiene: compute SHAP on the same feature rows the model saw (built from the view); never on full-record features. Background (if interventional) from the training side only.
- VoI artifacts: card per recommendation/drop with availability, expected gain (sign parts), lambda x cost, margin, runner-up panel, what-if flip (risk re-scored at low/median/high training-side values of the panel's labs), matching SSC rule text and provenance, and the panel's screen verdict.
- Offline evaluation: additivity check; deletion test on alarm hours; top-k stability across seed repeats and between hospitals; shuffled-label sanity check; VoI calibration by bin.
- Optional human evaluation (small): 10-20 replayed cases, with/without card, include a few cases from a deliberately degraded model (Jabbour design) to test whether the card exposes errors; record decisions (order/wait/other panel) not just ratings; report as exploratory.
- Pitfalls to state in the report: SHAP is associational, not causal (no "lower lactate will reduce risk"); correlated features split credit; ICULOS dominance; forward-filled stale values; score is not a probability; explanation can increase overreliance; VoI covers alarm utility only, not other reasons to order a test.

### Gaps
- No source found giving a validated template for an "explanation card" for ICU lab recommendations; the card design above is unvalidated.
- No evidence found on how SSC-rule-based reasons combined with ML attributions affect clinician decisions.
