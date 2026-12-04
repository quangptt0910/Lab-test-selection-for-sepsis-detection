# The ML-CDS usability paper and the course evaluation form

Source abbreviations used below:
- **[Paper]**: Nguyen OT, Wiegmann DA, et al. "Development and usability testing of a machine learning clinical decision support tool for suggesting etiologies and treatment of clinical deterioration." *J Crit Care* 2026;97:155748, doi:10.1016/j.jcrc.2026.155748 (HHS author manuscript, PMC). Local copy: `E:/Quang/Semester7/AI2/Project/Development and usability testing ... clinical deterioration.pdf`. Page numbers ("p. N") are the manuscript's own page numbers (pp. 1-22). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- **[Form]**: the course peer evaluation form, `E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx` (identical text in `evaluation_form.ods`), two sheets. Student/group names in its rows are deliberately left out of these notes.
- **[eCARTv5]**: Churpek MM et al., "Multicenter Development and Prospective Validation of eCARTv5", *Crit Care Explor* 2025;7(4):e1232 (paper ref [18]). — [PMC11949291](https://pmc.ncbi.nlm.nih.gov/articles/PMC11949291/)
- **[Pulick]**: Pulick E et al., "Treatment Recommendations for Clinical Deterioration on the Wards: Development and Validation of Machine Learning Models", *JMIR AI* 2026;5:e81642 (paper ref [19]). — [JMIR AI](https://ai.jmir.org/2026/1/e81642)

## Q1. Study design: who, where, which tasks, and how

### Takeaway
The study used sequential exploratory mixed methods: three rounds of Zoom focus groups (26 clinicians, two academic health systems) gave design requirements. A within-subjects, non-randomised usability test followed (23 clinicians, one site) in a non-production Epic "playground" EHR, using 10 synthetic, ChatGPT-assisted patient cases: 5 shown with the ML-CDS interface and 5 matched cases without it, with a washout of at least 2 days. There was no think-aloud protocol and no live patients; the authors list both as limitations.

### Cited Findings
**Overall design**
- The design was a sequential exploratory mixed-methods approach: a qualitative phase (focus groups for requirements), a second qualitative phase (feedback on initial and revised prototypes), then a quantitative usability test comparing the final prototype to the native EHR without the tool. IRB approved (#2023-1220, #23-1734), with informed consent at each phase (p. 3). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Two interfaces were designed, one for predicted etiologies and one for recommended treatments (p. 3). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Phase 1: focus groups (pp. 4, 7, 19)**
- The study took a qualitative descriptive approach under the pragmatic paradigm, aiming at actionable recommendations (p. 4). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- There were three rounds of semi-structured focus groups, each with its own guide (Supplementary File 1):
  - Round 1: current workflows for finding the etiology of deterioration, what ML-CDS alerts should display, and first thoughts on using them.
  - Round 2: perceptions of the prototype built from round 1.
  - Round 3: re-examined the iterated prototype with the round-2 questions (p. 4).

  — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Sessions ran on secure Zoom, with the prototype screen-shared in rounds 2-3 for real-time feedback. The moderator was a doctoral student trained in human factors engineering and clinical informatics, with no prior relationship to participants (p. 4). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Recruits were attending physicians, physician trainees, advanced practice providers, bedside nurses and rapid response nurses from two Midwestern US academic health systems, contacted through listservs and clinical leaders. Attending earlier rounds was not required. Participants received a $25 gift card per round (p. 4). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Focus-group sample: 26 distinct participants (p. 7). By role (multiple roles allowed): 11 bedside nurses (42.3%), 7 RRT nurses (26.9%), 8 physician trainees (30.8%), 5 attendings (19.2%), 0 APPs. 76.9% were female. Site split 11/15 (Table 1, p. 19). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Analysis was deductive thematic analysis coded against the **"five rights of CDS"** framework (right information, format, person, channel, time). Two coders worked independently and resolved disagreements by consensus, in NVivo 14 (p. 4). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Phase 2: usability test (pp. 4-7, 8, 19, 22)**
- Outcomes followed the ISO 9241-11 usability framework: effectiveness, efficiency and satisfaction. The test was a within-subjects, pre-implementation design. No single outcome was primary (pp. 4-6). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- All participants came from one site, because the test EHR was reachable only from the development site. Pay was $20 for session 1 and $80 for session 2. Focus-group attendance was not required (p. 5). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- The research team wrote 10 synthetic cases (notes, medication lists, vitals flowsheets) simulating active deterioration over up to 72 h. ChatGPT expanded the narratives (assessments, documentation, lab trends, care progression), and the team then reviewed every case for clinical accuracy. No case was based on a real patient (p. 5; the AI-use declaration is on p. 1). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Each interface had 5 cases: 2 sepsis, 1 arrhythmia, 1 hypoxemia and 1 CHF with volume overload. Cases in a pair differed only in name, sex and age (within 2 years). Case order within an interface was fixed. One attending physician piloted the procedure and was excluded from the data (p. 5). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Each participant had two sessions, one interface each. Session order followed scheduling availability, not randomisation: 13 started with the control interface and 10 with the experimental one. The washout was at least 2 days. Sessions were in person in a computer lab, or over Zoom with remote EHR access (pp. 5, 8). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Moderators guided the workflow and did troubleshooting, with no further prompts. Before the experimental session, participants watched a 4.5-minute training video that walked through each part of the ML-CDS interface (pp. 5-6). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Per case, participants reviewed the patient in the EHR, then answered a REDCap survey before moving on (p. 6). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Usability sample: 23 completed both interfaces; 2 more were excluded for completing only one. By role: 12 bedside nurses (52.2%), 5 physician trainees (21.7%), 6 attendings (26.1%), 0 RRT nurses. 82.6% were female. One physician and one nurse had also been in the focus groups (pp. 7-8; Table 1, p. 19). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- **Think-aloud was not used.** The authors say future work should use "think-aloud protocols or other solicitation methods" to learn whether participants chose a diagnosis by genuine reasoning or by picking from the ranked list for convenience (p. 12). There were no post-test interviews; qualitative input came from free-text survey comments (p. 6). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Analysis was in R 4.3.2 and was done by team members not involved in developing the model. The outcome assessor was not masked to interface condition. Clinical team members supplied the answer key of correct diagnoses and treatments after data collection. Missing data were handled by available-case analysis (p. 7). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

### Inferences
- The protocol needs no live deployment: synthetic cases, a sandbox EHR, matched case pairs and a within-subjects with/without comparison. A student team could copy it at small scale, for example 5-10 classmates or clinicians on replayed PhysioNet patients shown with and without the risk score or lab-order panel.

### Gaps
- Supplementary Files 1-3 (focus-group guides, final interface screenshots, order-sensitivity analysis) are only on PubMed Central and were not in the local PDF (p. 13), so the exact interface layout and focus-group questions are not in these notes.

## Q2. Instruments and scores reached

### Takeaway
The study did **not** use SUS. Satisfaction was measured with PSSUQ v3 (16 items, lower is better), workload with NASA-TLX (four subscales, out of 7), and effectiveness with diagnostic and treatment accuracy against an answer key plus a nurse Likert comfort item. Time on case came from REDCap timestamps. No formal trust or acceptance scale was used. Paired Wilcoxon signed-rank tests found the ML-CDS interface better on diagnostic accuracy, NASA-TLX and PSSUQ (all p < 0.05). Time and treatment accuracy did not differ.

### Cited Findings
**Instruments and how they were used (p. 6)**
- **Effectiveness:**
  - Every participant picked the best primary diagnosis from an alphabetical multiple-choice list.
  - Physicians and APPs also picked up to two stabilising treatments from an alphabetical list.
  - Nurses rated comfort raising concerns about the patient's deterioration risk on a 1-5 Likert item.

  — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- **Efficiency:** time per case was proxied by REDCap question timestamps. Workload was measured with NASA-TLX, using only the relevant domains; Table 3 lists mental demand, temporal demand, effort and frustration, scored out of 7, higher meaning more workload. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- **Satisfaction:** PSSUQ version 3 (16 items, with system usefulness, interface quality and information quality subscales; higher means lower satisfaction), plus free-text comments analysed by inductive thematic analysis. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- **Statistics:** all comparisons used paired Wilcoxon signed-rank tests at p < 0.05, with no multiple-comparison adjustment (justified as multiple predefined domains). A sensitivity analysis checked interface order (p. 7). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Results, Table 3 (p. 22; text pp. 8-9)**

All figures are mean (SD), control vs experimental, with the paired difference and 95% CI.

| Outcome | Control | Experimental | Difference (95% CI) | p |
|---|---|---|---|---|
| Diagnostic accuracy | 0.76 (0.19) | 0.91 (0.13) | +0.15 (0.05 to 0.25) | 0.019 |
| Treatment accuracy (physicians only, n=11) | 0.84 (0.17) | 0.91 (0.13) | +0.09 (−0.07 to 0.25) | 0.285 |
| Nurse comfort raising concerns (n=12) | 2.92 (0.67) | 3.08 (0.67) | +0.17 (−0.54 to 0.87) | 0.608 |
| NASA-TLX composite (/7) | 4.08 (1.16) | 3.27 (1.07) | −0.83 (−1.31 to −0.35) | 0.003 |
| TLX mental demand | 4.13 | 3.61 | | 0.117 |
| TLX temporal demand | 3.48 | 3.17 | | 0.337 |
| TLX effort | 4.26 | 3.30 | −0.96 | 0.007 |
| TLX frustration | 4.23 | 3.00 | −1.32 | < 0.001 |
| Time per case, min (n=13) | 3.32 | 3.41 | +0.05 (−0.96 to 0.87) | 0.839 |
| PSSUQ composite | 3.40 (0.84) | 2.63 (0.98) | −0.77 (−1.26 to −0.29) | 0.005 |
| PSSUQ system usefulness | 3.49 | 2.51 | −0.97 | 0.010 |
| PSSUQ interface quality | 3.77 | 2.54 | −1.23 | 0.002 |
| PSSUQ information quality | 3.75 | 2.80 | −0.95 | 0.007 |

— [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Footnotes and caveats on Table 3**
- The text on p. 9 gives time per case as "3.41 vs. 3.32" (control vs experimental), which is the reverse of Table 3. The text also writes some CIs in reversed order (e.g. "−0.35 - −1.31"). Treat Table 3 as authoritative. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Some clinicians picked the wrong diagnosis but the right treatment, because treatment pathways overlap; for example, vasoactive agents fit sepsis, CHF and arrhythmia (pp. 9, 11). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Time data were lost for 10 participants because the survey recorded page-level instead of item-level timestamps (p. 7). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- The sensitivity analysis found order effects. Starting with the control interface was associated with larger improvements in treatment accuracy, overall workload and time. It did not change diagnostic accuracy, nurse comfort or satisfaction (p. 9). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

### Inferences
- If a course demo or user test needs a usability number, the paper supports PSSUQ v3 and NASA-TLX for clinical decision support. SUS is a common shorter alternative, but this paper gives no SUS benchmark to compare against.
- The effectiveness measure, accuracy against a fixed answer key on scripted cases, is the part that best matches an offline replay. In replay, the answer key is the label: alarm utility, lead time, and whether the requested panel was the one with value.

### Gaps
- The paper reports no trust, acceptance or automation-reliance scale and no inter-rater kappa for the qualitative coding (consensus only). SUS was not used.

## Q3. How model output and explanations were presented, and what clinicians said

### Takeaway
The tool showed ranked etiology suggestions and recommended treatments inside the EHR, with "the most influential contributors" behind each suggestion. The paper does not say whether these were SHAP values or another method. Clinicians wanted that rationale, a statement of how missing or bad EHR data were handled, one consolidated screen, simple graphs with a one-line takeaway, and suggestions rather than mandates. They worried about automation bias in trainees.

### Cited Findings
**What the model and interface did**
- The underlying supervised model, previously developed and validated in multicenter studies (refs [16-19]), uses routine EHR data to flag high-risk patients and generate patient-specific diagnostic recommendations. Treatment recommendations come from historical data on "what treatments have typically been ordered for a given set of patient characteristics" (p. 3). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- The experimental interface showed a **ranked list** of diagnoses: participants "could have selected a diagnosis from the displayed ranked list" (p. 12). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Right information: three themes (p. 7; Table 2, p. 20)**
1. Rationale helps clinicians appraise suggestions, and they "responded favorably to viewing the most influential contributors underlying each suggestion."
   - Views were mixed on how many suggestions to show and whether to show weights.
   - Some wanted weighted or top suggestions to focus attention.
   - Others felt they already consider the top diagnoses, so lower-ranked ones would help more with differentials. These clinicians said that showing the weights "would not be helpful."
2. Clinicians wanted assurance about how the tool handles key missing EHR data.
3. They valued having information consolidated in one place instead of searching for it manually.

   — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- An illustrative physician quote (Table 2, p. 20): the tool should "show how it got there", saying for example "based on these data points this is possible, something to consider". The physician noted the risk of misleading output for outlier patients, such as chronic COPD with baseline SpO2 around 85. A nurse said she would still want to "have supporting evidence first" before going to the doctor. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Right format (pp. 7-8)**
- Clinicians liked graphs that show patterns such as stable vs worsening, but warned that dense graphs add cognitive burden. They asked for simpler graphs plus "one-liner" summaries. One physician wanted "a Clippy" that says, e.g., "you gave your heart failure patient Lasix 80 three hours ago and they haven't peed" (Table 2, p. 20). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Interruptive alerts were supported for flagging possible deterioration but **not to direct or mandate treatment**. Clinicians preferred treatments framed as suggestions or "cognitive cues". A nurse quote endorses alerts like "these are signs of sepsis and there's no IV antibiotics ordered, do you want to notify the doctor?" (p. 8; Table 2). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Right person (p. 8)**
- Participants raised automation bias in less experienced staff: trainees should build their own reasoning first, though they also need exposure to the tools. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Physicians hesitated to let other roles see the tool, because they would then have to explain each disagreement with it. Some supported nurse access for advocacy. RRT nurses were lukewarm about having access themselves. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Right channel and right time (p. 8)**
- Clinicians wanted the tool embedded in role-specific care pathways (fewer clicks), but also visible in more than one place so that other roles can see it. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- No excerpts mapped to **right time**; the authors call the best display cadence (on admission, daily, other) an open question (pp. 8, 12). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Free-text comments from the usability test (p. 9)**
- Praise centred on consolidation. Concerns were automation bias, missing EHR data degrading recommendations, and inputs the model does not use (imaging, exam findings). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Discussion (p. 10)**
- Clinicians want visual indicators that draw attention first to the EHR variables with the most impact on the recommendation, plus short text summarising key takeaways. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- The authors cite proposals for additional indicators of model issues, fairness, **uncertainty** and missing data (refs [64-70], incl. conformal prediction and trust-calibration work). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Clinicians should be told that AI errors are possible and what kinds of errors they are. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**The parent risk model's explanations**
- eCARTv5 reports only global split-gain feature importance. Its top features are maximum respiratory rate over 24 h, delivered FiO2, minimum SBP over 24 h, and heart rate. SHAP is not mentioned. The authors write that "explainable machine learning approaches are needed" to show which variables drive an individual patient's risk. — [eCARTv5](https://pmc.ncbi.nlm.nih.gov/articles/PMC11949291/)

### Inferences
- For this project, the same rights map onto the components:
  - **Risk display:** a per-patient top-k contributor list (e.g. LightGBM `pred_contrib`/TreeSHAP on the U1 − U0 score) with a one-line summary.
  - **Missingness:** an explicit "labs not yet revealed / hours_since_<panel>" indicator, which answers the paper's missing-data request directly.
  - **Lab-order recommendation:** phrased as a suggestion with its VoI rationale ("ordering CHEM most likely changes the alarm"), never a mandate.
  - **Guideline layer:** FORCE/BLOCK rules shown with their source statement, which is the "show how it got there" request.
- "Right time" is the one domain where this project has a natural answer: the hourly cadence plus a cooldown. The paper leaves cadence open.

### Gaps
- The local PDF does not say which explanation method produced the "most influential contributors" (SHAP or otherwise) or how they were shown. The screenshots are in Supplementary File 2, which was not available.

## Q4. Model performance and calibration reported

### Takeaway
The usability paper reports **no** model discrimination or calibration metrics. It defers to earlier papers (refs [16-19], p. 3). The parent eCARTv5 risk score reports AUROC 0.828 prospectively and calibration by observed vs expected rates: intercept 0.36, slope 1.07, under-prediction at high scores. The treatment-recommendation models report per-intervention AUCs from 0.660 to 0.866.

### Cited Findings
- The model's "development and predictive performance have been reported elsewhere" (p. 3). The usability paper has no AUROC, calibration, threshold or alert-rate analysis. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- **eCARTv5 discrimination:** gradient-boosted trees for ICU transfer or death within 24 h on medical-surgical wards. Retrospective AUROC 0.834 (95% CI 0.834-0.835). Prospective AUROC 0.828 (0.827-0.829) over 205,946 admissions, against NEWS 0.767 and MEWS 0.709. — [eCARTv5](https://pmc.ncbi.nlm.nih.gov/articles/PMC11949291/)
- **eCARTv5 calibration:** assessed prospectively by comparing observed with expected deterioration rates across score values. Agreement was close at lower scores, with under-prediction at higher scores. Calibration intercept 0.36, slope 1.07. No Brier score was reported. — [eCARTv5](https://pmc.ncbi.nlm.nih.gov/articles/PMC11949291/)
- **eCARTv5 thresholds:** fixed on a 0-100 scale, moderate ≥ 93 and high ≥ 97. Retrospective sensitivity / PPV was 51.8% / 9.0% at the moderate threshold and 38.6% / 14.2% at the high one. — [eCARTv5](https://pmc.ncbi.nlm.nih.gov/articles/PMC11949291/)
- **Treatment models [Pulick]:** these predict the need for 10 common deterioration interventions among 2,480 eCART-flagged high-risk encounters, with chart-review labels. Model types were elastic net, GBM, LSTM and stacking. Mean AUC ranged from 0.660 (anticoagulants) to 0.866 (antiarrhythmics). Stacking usually matched or beat the best single model. — [JMIR AI](https://ai.jmir.org/2026/1/e81642)

### Inferences
- A course audience or clinician will meet the score before any explanation. eCART shows it as a 0-100 scaled score with fixed thresholds and reports observed-vs-expected calibration across score values. This project's score is an uncalibrated utility regression with a tuned threshold, so the equivalent options are:
  - (a) report a reliability curve of observed event rate (e.g. septic within the dt window) per score bin, fitted on the training side; or
  - (b) map the score to a probability with an in-fold isotonic or Platt calibrator for display only, leaving the frozen alarm threshold unchanged.
- The eCARTv5 threshold reporting (sensitivity and PPV at fixed operating points) is a template for reporting the alarm alongside utility. Comparable alarm-burden figures here are lead time and false alarms per patient-day.

### Gaps
- I did not verify [Pulick]'s calibration reporting; only the abstract-level results were checked.

## Q5. Lessons, limitations and design recommendations for an offline-replay sepsis and lab-ordering recommender

### Takeaway
Transferable lessons:
- Show the rationale and the data-quality (missingness) status next to every output.
- Frame actions as suggestions.
- Consolidate onto one screen.
- Evaluate with a with/without within-subjects comparison on scripted or replayed cases, scored against an answer key.

The paper's own limitations (scripted tasks, no patient outcomes, non-randomised order, no think-aloud, ranked list that may be copied) are the same ones an offline replay has. They should be stated as such.

### Cited Findings
**Limitations the authors list (p. 12)**
- Scripted tasks "may not fully reflect elements of naturalistic decision-making". — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Results come from one EHR vendor and academic centres. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Missing timestamps shrank the efficiency sample. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Carry-over and order effects cannot be excluded. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Right time was not explored. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Participants might have picked from the ranked list out of convenience; think-aloud is needed to tell. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- No real patient outcomes were measured. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- The next step would be testing in real clinical environments (user-task-system-environment) (p. 12). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Why time did not improve (p. 11)**
- Clinicians spent time verifying recommendations. Verification builds trust (refs [65, 74]), and it may fall as experience grows. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Treatment vs diagnosis (p. 11)**
- Treatment accuracy did not improve, possibly because of a ceiling effect, treatments shared across diagnoses, or clinicians being more open to help with sensemaking (etiology) than with actions (treatment). The authors suggest test cases with non-overlapping management pathways. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Implementation recommendations (pp. 10-11)**
- Improve EHR data quality and study missing-data handling, including the missing-at-random assumption. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Reduce over-reliance through how the tool is framed (anchoring, confirmation and default biases). — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- Tailor implementation by role: nurses use it for escalation conversations; physicians use it as support, not directives. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)
- The nurse escalation outcome did not improve, which points to team-communication barriers beyond the tool. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

**Highlights box (p. 18)**
- Clinicians needed the rationale and the sensitivity to data quality; consolidation and visualisation help; care-pathway integration may increase uptake; the experimental interface may improve usability. — [Paper](https://doi.org/10.1016/j.jcrc.2026.155748)

### Inferences
These are inferences for the project, not claims from the paper.
- **Offline analogue of the effectiveness test.** Replay with and without the component, scored against the label:
  - risk model vs B0 rules: utility, lead time, false alarms per patient-day;
  - VoI/REDUCE vs AS_RECORDED and RANDOM_DROP: labs per patient-day at equal utility.

  This already exists in the project's replay design and is the counterpart of "diagnostic accuracy with vs without the tool".
- **Small human study, if a few classmates or clinicians are available.**
  - Use 5 + 5 replayed PhysioNet patients, matched by outcome (as the paper matched diagnoses), shown as a timeline with and without the risk score, top contributors and lab suggestion.
  - Each participant answers "septic soon? which panel next?" and fills in PSSUQ (or SUS) and NASA-TLX.
  - Use a washout or alternate the order, and analyse with paired Wilcoxon.
  - Using real de-identified PhysioNet records avoids the paper's synthetic-case step.
- **Explanation design.**
  - Per-alarm top contributors with a one-liner; a missing or stale lab indicator (hours_since_<panel>).
  - The lab suggestion phrased as "consider ordering X (expected to change the alarm decision)" with WAIT shown explicitly.
  - Guideline rules shown with their SSC provenance.
  - No mandated actions, which matches the paper's "suggest, not direct" finding.
- **Calibration display.** The paper's call for uncertainty indicators (refs [64-70]) plus eCARTv5's observed-vs-expected practice suggest showing a calibrated-risk view or a reliability plot. The raw utility score should not be presented as a probability.
- **Limitations to state openly.** Offline replay cannot measure workload, trust, automation bias or verification time, and it assumes clinicians act on alarms. These are exactly the dimensions the paper measured with humans.

### Gaps
- The paper offers nothing on lab-ordering recommendations specifically, or on hourly alert cadence, which it explicitly left open.

## Q6. What the course evaluation form asks for

### Takeaway
The form is a **peer evaluation sheet** that students fill in about other groups at the laboratory meeting. It scores five criteria on 1-5 (Idea & Innovation, **Usability**, Scalability, Technical Quality, Practical Value), takes two free-text comments (Strongest Aspect, What Could Be Improved?) and averages the scores. It says nothing explicit about calibration, explanation or formal evaluation metrics. "Usability" means an intuitive, user-friendly **application**, so a demo-able app or interface is implied.

### Cited Findings
**Sheet 1 (the scoring grid)**
- Title (merged A1:H1): "You are evaluating the other groups from your laboratory meeting." — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)
- Header row: Group (names) | Idea and Innovation (1-5) | Usability (1-5) | Scalability (1-5) | Technical Quality (1-5) | Practical Value (1-5) | Strongest Aspect (yours own description) | What Could Be Improved? (yours own description) | Average Score. — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)
- The rows below hold two group-name entries (omitted here) and empty score cells. — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)

**Sheet 2 (criterion definitions, verbatim)**
- "Project / Group Name – name of the group or project being evaluated." — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)
- "Idea & Innovation – does the application bring something new and interesting?" — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)
- "Usability – is the application intuitive and user-friendly?" — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)
- "Scalability – can the solution be scaled to more users, institutions, or data?" — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)
- "Technical Quality – does the application work correctly? Was the AI model implemented properly?" — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)
- "Practical Value – is the application useful in real-world settings?" — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)
- "Strongest Aspect – open comment on the project's main strength." "What Could Be Improved? – open comment for suggestions." — [Form](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.xlsx)
- The `.ods` version has the same text. — [Form (ods)](file:///E:/Quang/Semester7/AI2/Project/evaluation_form.ods)

**Other local material**
- `propcessing.md` covers preprocessing and features of the top PhysioNet 2019 entries. Its relevant evaluation point is that all four top entries failed on unseen hospital C (utility −0.123, −0.042, −0.146, −0.048), and it recommends per-hospital reporting. It has nothing on usability or calibration. — [propcessing.md](file:///E:/Quang/Semester7/AI2/Project/propcessing.md)
- The `reference/` folder holds:
  - PhysioNet 2019 top-entry papers and code zips (#1 Signature, #2 Sepsyd, #3 Separatrix, SailOcean, a multi-feature XGBoost paper);
  - a 2025 review, "Machine Learning and Deep Learning Models for Early Sepsis";
  - a 2026 paper, "Explainable deep learning for early sepsis detection from ICU time-series data using XAI techniques", the only file whose title suggests explanation content;
  - `evaluation-2019-master/` (the official scorer) one level up.

  — [reference/](file:///E:/Quang/Semester7/AI2/Project/reference/)

### Inferences
How each criterion maps to this project:
- **Usability:** the paper's lessons apply directly. A single consolidated screen per patient-hour, showing the risk trend, the alarm, the top contributors, the revealed vs hidden labs and the suggested panel or WAIT, is what makes it "intuitive and user-friendly". The project has no app today; one is needed for this criterion to be scored at all.
- **Technical quality:** "the AI model implemented properly" is where the leakage-free replay, the patient split, the official scorer and the threshold tuned on the training side belong.
- **Scalability:** the A→B and B→A transfer results answer "more institutions".
- **Practical value:** labs per patient-day saved at equal utility, plus lead time.
- Calibration and explanation are not demanded by the form. They are the most credible way to earn Usability and Practical Value points, because the paper shows clinicians ask for rationale and data-quality transparency first.

### Gaps
- Sheet 2 has no weighting rubric or descriptors for score levels (what a 3 vs a 5 means), and there is no instructor-side grading rubric among the local files. If the course has separate grading criteria beyond this peer form, they were not found.
