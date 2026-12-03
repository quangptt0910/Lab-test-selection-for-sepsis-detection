# Lab-ordering and active-feature-acquisition methods for the VoI policy

**Question.** Which published methods for learning test ordering from retrospective ICU records could beat the current VoI model? The current model is P(available) × E[gain_h12]. Its target is sparse, its screens are weak, and its replays lose to AS_RECORDED. The method has to cope with three constraints:
- training data are clinician-chosen measurements, so missing-not-at-random (MNAR);
- the reward is sparse;
- ADR-0002 allows no ordering-pattern features.

**Not repeated here.** `voi-gain-target-alternatives.md` already covers soft gain, sign-split hurdles, the KG/EVSI closed form, Chang et al. 2019, Cheng et al. 2019 (rewards only), AFABench and A2MT.

Labels: **E** = a source states or measures it; **I** = my inference for this project; **G** = guess.

## 1. Lab-reduction work: start from the clinician's order and learn what to omit

**Cismondi et al. 2013** ([IJMI 82:345](https://read.qxmd.com/read/23273628/reducing-unnecessary-lab-testing-in-the-icu-with-artificial-intelligence); abstract only, the [MIT PDF](https://lcp.mit.edu/pdf/CismondiIJMI13.pdf) returned 404)
- **What it does.** Fuzzy models label each *recorded* test as informative or not ("information gain"). Inputs: monitor trends, infusions, transfusions and the previous value of the same lab.
- **Data.** 746 GI-bleed ICU patients, 8 labs.
- **Results (E).** Accuracy above 80% for all 8 labs, and an average reduction of 50% in tests.

**Xu et al. 2019** ([JAMA Netw Open](https://pmc.ncbi.nlm.nih.gov/articles/PMC6739729/); summary only)
- **What it does.** Predicts whether an ordered lab will come back *normal*.
- **Data.** 191,506 inpatients at 3 centres.
- **Results (E).** AUROC ≥ 0.90 for 12 stand-alone tests, e.g. troponin I 0.92, creatinine 0.96, BUN 0.95, haemoglobin 0.94.

**Yu, Li, Bernstam & Jiang 2020** ([IJMI 144:104282](https://www.x-mol.com/paper/1308482940555202560); abstract only)
- **What it does.** A multi-task deep model that recommends which ICU labs to omit, predicts their values and normality, and accounts for the long-term information lost by omitting a lab.
- **Results (E).** Reported as AUC and as accuracy against the share of tests reduced. I could not read the numbers.
- I found no paper titled "Reinforcement learning for lab test ordering" by Yu et al. 2020. The 2020 Yu paper on this topic is this supervised one. The RL papers are Cheng et al. 2019 and Chang et al. 2019.

**Shared design (E).** All three solve a different problem from ours: *given that a clinician ordered this test, was it needed?* The candidate set is the recorded orders, so the "unavailable" case never arises. The target is dense, because every recorded order gets a label (normal or not, changed or not).

**How it maps onto the pipeline (I).**
- **The problem it fixes.** Our VoI policy proposes panels freely, and 52–73% of its orders are unavailable. The reduction framing makes AS_RECORDED the proposal and learns a KEEP/OMIT gate on each recorded panel draw, using gain_h12 or a denser proxy (§4) where `available` = 1 by construction. That removes the P(available) factor, which mostly models clinician behaviour, and the replay could only lose utility through omissions.
- **What to build.**
  - A `ReductionPolicy` that wraps the AS_RECORDED binding.
  - A gate trained on the existing VoI targets, restricted to decision rows where the panel was recorded at t.
  - A λ sweep traced on utility against labs/pt-day, starting from AS_RECORDED's point (0.309–0.426 at 9–14 labs/pt-day).
- **Rules it strains.** The policy reads the record's ordering, which ADR-0009 allows only for AS_RECORDED. It needs an ADR amendment. ADR-0002 is not breached, because the gate's *features* still come from the view only; the ordering is the action set, not an input.
- **Cost.** About 1–2 days plus replays.
- **Clinical framing.** "Order review" is a realistic deployment (G).

## 2. RL-based active feature acquisition (AFA)

**Shim, Hwang & Yang 2018** ([NeurIPS](https://papers.nips.cc/paper_files/paper/2018/file/e5841df2166dd424a57127423d276bbe-Paper.pdf); details from the [arXiv version](https://ar5iv.arxiv.org/html/1709.05964))
- **What it does.** A DQN trained jointly with the classifier.
  - State: the set of observed (index, value) pairs.
  - Actions: acquire a feature, or stop.
  - Reward: −cost per acquisition, and −classifier loss at stop.
- **Results (E), PhysioNet 2012, last time step, 33 features, about 8k patients.** With fewer than 10 features acquired on average:
  - mortality AUC 0.81, against 0.816 using all features;
  - cardiac condition 0.87, against 0.919.
- **Limitation.** It is static, with one snapshot per patient, and it has no MNAR treatment: a missing value is simply never acquirable.

**Li & Oliva 2021, GSMRL** ([PMLR v139](https://proceedings.mlr.press/v139/li21p.html), [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.02433))
- **What it does.** A generative surrogate model of p(x_u, y | x_o) gives the agent two things:
  - an *intermediate reward* r = H(y|x_o) − γH(y|x_o, x_i), which is potential-based shaping and so leaves the optimal policy unchanged;
  - auxiliary inputs: the current prediction, imputations with their uncertainty, and each candidate's expected information gain.
- **Why it is relevant (E).** It was built explicitly for "sparse rewards" and a large action space.
- **Results (E).** On MNIST, normalised reward 0.80 against 0.73 for JAFA and 0.61 for EDDI.
- **Medical data (E).** PhysioNet 2012 mortality is used, with instances more than 80% missing removed. The surrogate appears to be trained by masking observed entries (I), which ignores MNAR.

**Kachuee et al. 2019, Opportunistic Learning** ([ICLR](https://ar5iv.labs.arxiv.org/html/1901.00243))
- **What it does.** The reward of acquiring feature j is ‖Cert(x) − Cert(x ∪ x_j)‖ / c_j, where Cert is the MC-dropout mean softmax. A Q-network learns the expected value of this reward.
- **Data (E).** MNIST, Yahoo LTR and NHANES diabetes (92k samples, 45 features, expert costs). Results are given in figures only.

**EDDI (Ma et al. 2019)** ([arXiv](https://arxiv.org/abs/1809.11142); abstract only)
- A Partial VAE trained on incomplete data scores each candidate by its expected information gain about the target.

**Mapping (I).**
- **Full RL is a poor bet here.** AFABench and A2MT (already noted) found RL unstable and myopic information-gain methods competitive.
- **The transferable piece is GSMRL/Kachuee's *dense, ex-ante* reward,** the expected change in the model's belief, used as the **VoI target** in place of the realised utility (§4).

## 3. Off-policy evaluation with logged clinician decisions

**Cheng et al. 2019** ([ar5iv](https://ar5iv.labs.arxiv.org/html/1808.04679))
- **Setup (E).** MIMIC-III, 6,060 stays, 4 labs (WBC, lactate, creatinine, BUN).
  - Learner: multi-objective fitted-Q with extra-trees.
  - Evaluation: per-step weighted importance sampling against clinicians.
- **Results (E).**
  - WBC orders fall 44%, lactate orders 27%.
  - Information gain per order roughly doubles (e.g. lactate 0.19 → 0.38).
  - Orders come earlier before treatment onset.
- **Caveat.** The values come from a Gaussian-process forecast, not observed labs.

**von Kleist et al.** ([arXiv 2312.01530](https://arxiv.org/html/2312.01530v4); read through about 200k of 260k characters)
- **Framework (E).** It names the evaluation problem AFAPE and separates two assumptions:
  - NUC: past acquisitions depended only on observed data;
  - NDE: acquiring a lab does not change its value.
- **Which methods are valid (E).**
  - Under NUC: offline RL methods (IPW, DM, DR).
  - Under NDE: missing-data methods.
  - Under both: *semi-offline RL*. The agent acts in a simulator built from the retrospective data, but cannot acquire values that were never measured. This needs weaker positivity.
- **Biased evaluations (E).** "Blocking" unavailable acquisitions and mean imputation are biased.
- **Results (E), synthetic data only.**
  - Semi-offline IPW and DRL are accurate and more data-efficient.
  - The advantage shrinks for data-hungry agents.
  - The authors recommend a sensitivity analysis across several views.

**Gottesman et al. 2019** ([Nat Med](https://finale.seas.harvard.edu/sites/scholar.harvard.edu/files/finale/files/guidelines_for_reinforcement_learning_in_healthcare.pdf); abstract and caption only)
- Warns that importance-sampling variance and a small effective sample size make OPE on ICU sepsis data unreliable.

**Mapping (I).**
- **Our replay is von Kleist's semi-offline simulator with blocking.** Unavailable requests reveal nothing. Replay utility is therefore an unbiased estimate of deployed utility only if a policy's unavailable requests would also have come back uninformative. Under MNAR this is false: clinicians skip labs they expect to be normal.
- **So replay penalises any policy that orders differently from clinicians, and favours AS_RECORDED by construction.** This may explain part of the VoI-vs-AS_RECORDED gap (G).
- **Cheapest step.** Report utility restricted to policies whose orders are a *subset* of recorded draws. For that class, semi-offline IPW is exact and blocking is unbiased (E: a reweighted trajectory can evaluate any target that acquires the same or fewer features). This is one more argument for the reduction framing of §1.
- **Not worth building.** Full IPW/DR OPE needs a clinician-propensity model per panel. It would only serve as a sensitivity analysis, about 2–3 days, low priority.

## 4. Denser proxy targets: belief change instead of realised utility

| Proxy | Source (E) | Fit here (I) |
|---|---|---|
| Expected entropy reduction of y | GSMRL; EDDI | Needs a calibrated p(sepsis); the B2 score is U1−U0, not a probability |
| Expected change in MC-dropout certainty | Kachuee 2019 | LightGBM analogue: spread across fold refits |
| Deviation of the lab forecast from its last value | Cheng 2019 | Ignores the risk model; a cheap auxiliary signal |
| "Result will be normal / unchanged" | Xu 2019, Cismondi 2013 | Dense, available on every recorded draw; ignores the alarm |
| Expected alarm flip under a predictive distribution of the lab | KG (already noted) + a GSMRL-style surrogate | Most aligned with utility |

**Recommended version (I): model-based VoI.**
1. Per panel, fit a value forecaster q_P(lab | view at t) on the training side. Quantile LightGBM is enough. Train it on rows where P was recorded within its look-back window.
2. Draw K samples, insert each into the view, and score them with the frozen risk model.
3. The VoI target becomes E_k[Σ_s d̂_s·(alarm_k − alarm_without)]. Here d̂ is either the realised U1−U0 or the model's own score (direct-method style).

**Why it helps (I).**
- Every decision row gets a dense, non-zero target, whether or not P was available.
- The P(available) factor disappears.
- The VoI no longer depends on which outcome actually happened.

**Caveats.**
- **MNAR risk.** The forecaster learns p(value | view, *clinician ordered*). Under NUC with respect to the view, this equals p(value | view). Clinicians who order on bedside cues the data do not hold break that equality (von Kleist's NUC; I).
- **ADR-0002.** The forecaster's inputs must be view features only. "Was it recorded" is a training-row filter, never a feature.
- **Cost (I).** About 3–4 days: 7 forecasters, a sampling step in `build_voi`, one rebuild and a screen. Sampling multiplies target-build time by K.

## Ranked ideas

1. **Reduction framing.** Gate AS_RECORDED's draws with a KEEP/OMIT VoI. E (Cismondi, Xu, Yu) + I. About 2 days plus an ADR-0009 amendment.
2. **Model-based dense VoI.** A forecaster samples the lab, which is pushed through the frozen risk model. E (GSMRL, EDDI, Kachuee rewards) + I. About 3–4 days.
3. **Report the subset-of-recorded evaluation.** It states openly that replay is semi-offline with blocking. E (von Kleist) + I. About 0.5 day.
4. **"Normal / unchanged" auxiliary target.** E (Xu, Cismondi). About 1 day.
5. **IPW/DR OPE sensitivity analysis.** E (von Kleist; Cheng; Gottesman). About 2–3 days.
6. **RL AFA (Shim, GSMRL agent, FQI).** E on PhysioNet 2012 snapshots only. Over a week, unstable. Not recommended.
