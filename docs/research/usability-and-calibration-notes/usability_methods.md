# Usability and human-factors evaluation of ML clinical decision support (sepsis early warning, lab-ordering recommenders)

Notes conventions: **[E]** = evidence from a primary study or official document retrieved in this session; **[O]** = opinion, recommendation, or author interpretation; **[BK]** = standard reference cited from background knowledge, *not re-verified in this session* (check the DOI before quoting numbers). Research date: 2026-12-04.

## 1. Standard usability methods, instruments and sample sizes

### Takeaway
Formative evaluation of CDS uses inspection methods (heuristic evaluation, cognitive walkthrough) plus user testing on simulated cases (think-aloud), followed by short standardized questionnaires (SUS; sometimes NASA-TLX, UTAUT/TAM, trust-in-automation). Five users per round is a heuristic for finding most problems in a homogeneous user group, but it is contested; about 10 is safer, and regulatory summative testing uses about 15 per user group.

### Cited Findings
- **Medical heuristics [E].** Zhang, Johnson, Patel, Paige & Kubose (2003) adapted Nielsen's heuristic evaluation for medical devices (Nielsen's 10 heuristics extended to 14, per later papers that cite it), applied it to two infusion pumps, and found 192 violations / 89 usability problems (pump 1) and 121 / 52 (pump 2). They call it "useful, efficient, and low-cost" for patient-safety assessment. J Biomed Inform 2003;36(1-2):23-30, doi:10.1016/S1532-0464(03)00060-1 — [PubMed 14552844](https://pubmed.ncbi.nlm.nih.gov/14552844/); 10→14 extension described in [Thieme ACI 2019](https://www.thieme-connect.com/products/ejournals/html/10.1055/s-0039-1681073?lang=en). The 14 heuristic names were not retrieved; [BK] they are: consistency/standards, visibility of system state, match between system and world, minimalist, minimize memory load, informative feedback, flexibility/efficiency, good error messages, prevent errors, clear closure, reversible actions, use users' language, users in control, help and documentation.
- **Heuristic evaluation applied to a sepsis alert [E].** A usability inspection of a sepsis alert system found violations across most of the 14 (Zhang) usability principles — [PubMed 29724447](https://pubmed.ncbi.nlm.nih.gov/29724447). Details beyond the abstract were not retrieved.
- **Think-aloud + SUS for a sepsis CDS [E].** A pediatric-ICU computerized septic-shock protocol was refined through think-aloud sessions with PICU clinicians and nurse informaticists before go-live, and scored SUS = 82 after implementation, although clinicians rated the EHR in general unfavourably — [PMC6896506](https://pmc.ncbi.nlm.nih.gov/articles/PMC6896506).
- **Sepsis alert display prototypes [E].** Clinicians compared sepsis-alert display designs (alert criteria, signal words, vital-sign priority, layout) — [PMC6080211](https://pmc.ncbi.nlm.nih.gov/articles/PMC6080211); a companion study covers qSOFA/PIRO-based alert prototypes — [PMC6851411](https://pmc.ncbi.nlm.nih.gov/articles/PMC6851411). A mixed-methods health-IT usability paper (Schubel et al., "Everything but the Kitchen Sink") tested sepsis CDS alerts with eye tracking and think-aloud — [record](https://katalog.lib.cas.cz/KNAV/EdsRecord/edo,ejs51603898). The AMA reports a sepsis-alert prototype test with 100 physicians and 100 nurses (preference, performance, usability, eye tracking) — [AMA](https://www.ama-assn.org/practice-management/digital-health/5-keys-creating-better-ehr-alert) (secondary source).
- **UTAUT used for a sepsis best-practice advisory [E, thesis-level].** A thesis on a sepsis BPA MVP combined user interviews, moderated usability testing and a UTAUT survey — [core.ac.uk](https://core.ac.uk/download/428287138.pdf).
- **SUS benchmark [E].** The 50th-percentile SUS score is 68 (Sauro/MeasuringU); about 70+ is "acceptable", under 50 "unacceptable" (Bangor et al.) — [MeasuringU](https://measuringu.com/?p=495). Sauro & Lewis's curved grading scale puts 68 at the centre of a "C" — [UXPA J](https://uxpajournal.org/?p=4081). Adjective cut-offs differ between secondary sources (for example "Good" ≈ 71 vs 63-72), so cite Bangor, Kortum & Miller 2009 (J Usability Stud 4(3):114-123) directly [BK].
- **SUS scoring [BK].** Brooke (1996), 10 items on a 1-5 scale: odd items contribute (score − 1), even items (5 − score); sum × 2.5 → 0-100. Not a percentage.
- **Sample size [E].** Virzi (1992): about 80% of usability problems were found with 4-5 subjects — [Hum Factors 34(4), doi:10.1177/001872089203400407](https://journals.sagepub.com/doi/10.1177/001872089203400407). Nielsen (2000), "Why you only need to test with 5 users" (Alertbox). Faulkner (2003): over 60 participants, random groups of 5 found 85% of problems on average, but the worst group found only 55% — [doi:10.3758/BF03195514](https://doi.org/10.3758%2fBF03195514). A review argues 10±2 users are needed for 80% discovery — [Borsci et al.](https://ris.utwente.nl/ws/files/40144022/a29_borsci.pdf).
- **NASA-TLX [BK].** Hart & Staveland 1988: six subscales (mental, physical and temporal demand, performance, effort, frustration), 0-100; the "raw TLX" (unweighted mean) is common. No sepsis-CDS study using NASA-TLX was found in this session.
- **Trust/acceptance scales [BK].** Jian, Bisantz & Drury 2000, "Foundations for an empirically determined scale of trust in automated systems", Int J Cogn Ergon 4(1):53-71 (12 items). TAM (Davis 1989, MIS Q 13(3):319); UTAUT (Venkatesh et al. 2003, MIS Q 27(3):425). None was re-verified here.

### Inferences
- For CDS, a common combination is heuristic evaluation (Nielsen/Zhang) by 3-5 evaluators, then think-aloud on simulated vignettes with 5-10 users, then SUS (plus optionally a trust scale and NASA-TLX). The sepsis studies above follow this pattern.
- A SUS from 5-8 peers can only be reported descriptively (median, range) against the 68 benchmark. It is not an inferential result.

### Gaps
- The full text of the Zhang heuristic list and of the sepsis heuristic-evaluation paper (PMID 29724447) was not retrieved.
- No published sepsis-CDS study using NASA-TLX was found. The Jian trust scale and the TAM/UTAUT references were not re-verified.

## 2. Reporting and stage guidelines (DECIDE-AI, TRIPOD+AI, CONSORT-AI/SPIRIT-AI, FDA / IEC 62366)

### Takeaway
DECIDE-AI is the guideline that fits early, small-scale clinical evaluation of AI CDS, and it has explicit human-factors items. TRIPOD+AI covers model development and validation reporting. CONSORT-AI/SPIRIT-AI cover RCTs. FDA guidance and IEC 62366-1 set the usability-engineering process (formative → summative) for regulated devices. A student project can use DECIDE-AI's human-factors items as a checklist without claiming compliance.

### Cited Findings
- **DECIDE-AI [E].** Vasey B et al. "Reporting guideline for the early stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI." BMJ 2022;377:e070904 (also Nat Med 2022;28:924-933) — [BMJ](https://www.bmj.com/content/377/bmj-2022-070904); [PubMed 35585198](https://pubmed.ncbi.nlm.nih.gov/35585198/); [PMC9116198](https://pmc.ncbi.nlm.nih.gov/articles/PMC9116198). 27 items: 17 AI-specific (28 subitems) and 10 generic. Human factors appear as Methods item 7 and Results items 14a-b, according to the E&E supplement table of contents — [UCL supplement](https://discovery.ucl.ac.uk/10152188/3/Supplementary_appendix_1_clean.pdf). The authors note that few clinical AI studies report human-factors evaluation [O].
- **CONSORT-AI [E].** Liu X et al. 2020 (BMJ 370:m3164; Lancet Digit Health 2:e537-48; Nat Med). It adds 14 items, including a description of the human-AI interaction, instructions and skills required, setting, handling of inputs/outputs, and analysis of error cases. It was developed through a Delphi process (103 stakeholders), a consensus meeting (31) and a pilot (34) — [PMC7490784](https://pmc.ncbi.nlm.nih.gov/articles/PMC7490784); [BMJ PDF](https://www.bmj.com/content/370/bmj.m3164.full.pdf). SPIRIT-AI is the protocol counterpart (same group, 2020) [BK].
- **TRIPOD+AI [BK].** Collins GS et al. "TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods." BMJ 2024;385:e078378. 27-item checklist (development and/or evaluation). Not retrieved in this session.
- **FDA human factors guidance [E].** "Applying Human Factors and Usability Engineering to Medical Devices", final, February 2016, nonbinding; supersedes the 2000 use-safety guidance — [FDA page](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/applying-human-factors-and-usability-engineering-medical-devices); [HHS PDF](https://www.hhs.gov/guidance/sites/default/files/hhs-guidance-documents/FDA/Applying-Human-Factors-and-Usability-Engineering-to-Medical-Devices---Guidance-for-Industry-and-Food-and-Drug-Administration-Staff.pdf). FDA recognizes ANSI/AAMI/IEC 62366-1:2015 for the usability-engineering process. The "≥15 participants per distinct user group" for summative validation comes from a secondary source — [CASRAI](https://casrai.org/guides/fda-human-factors-guidance). [BK] It matches section 8.1.2 of the 2016 guidance, but this was not verified here because the FDA PDF returned 404. A companion "Content of Human Factors Information in Medical Device Marketing Submissions" exists; sources conflict on whether it is still a draft (Dec 2022) or final.
- **FDA CDS software guidance [E].** Final in September 2022; revised in January 2026, which supersedes it. Criterion 4 of non-device CDS requires that the clinician can *independently review the basis* of the recommendation. Time-critical alarms and alerts are listed as device examples, and the 2026 revision moves time-criticality and automation bias into the criterion-4 assessment — [FDA CDS FAQ](https://www.fda.gov/medical-devices/software-medical-device-samd/clinical-decision-support-software-frequently-asked-questions-faqs); [FDA CDS page](https://www.fda.gov/medical-devices/software-medical-device-samd/your-clinical-decision-support-software-it-medical-device); [DLA Piper summary 2026](https://www.dlapiper.com/en-am/insights/publications/2026/01/fda-updates-its-clinical-decision-support-and-general-wellness-guidances-key-points) (secondary).

### Inferences
- An hourly ICU sepsis alarm is time-critical, so under FDA logic it would most likely be a device. This is a design argument for showing the basis of each alarm and lab recommendation (top features, recent values, rule provenance from the guideline layer) [O].
- For a replay-only student project, the honest frame is "pre-clinical, formative usability evaluation, reported against DECIDE-AI human-factors items and TRIPOD+AI for the model". This is not a DECIDE-AI study, because DECIDE-AI assumes live clinical use [O].

### Gaps
- The exact wording of DECIDE-AI items 7 and 14a-b, the TRIPOD+AI items, and the FDA 15-user paragraph was not retrieved verbatim.

## 3. Operational "usability" proxies measurable offline in replay

### Takeaway
Alert burden (alerts per patient or per patient-day, share of patients alerted), PPV / number needed to evaluate (NNE), repeat alerts on the same patient, lead time and missed cases are the measurable offline proxies for alert fatigue and acceptance. The strongest evidence links *repeat* alerts and low PPV to rejection, more than raw workload.

### Cited Findings
- **Epic Sepsis Model burden [E].** Wong A et al. JAMA Intern Med 2021;181(8):1065-1070, doi:10.1001/jamainternmed.2021.2626 — [PMC8218233](https://pmc.ncbi.nlm.nih.gov/articles/PMC8218233). At threshold ≥6 it alerted on 6,971 of 38,455 hospitalizations (18%); sensitivity 33%, specificity 83%, PPV 12%. NNE was 8 when counting the first crossing per hospitalization, but **109** when every crossing is re-evaluated at a 4 h horizon. 67% of sepsis cases were never alerted, though 60% of those still got timely antibiotics. The authors warn of "a large burden of alert fatigue" [O].
- **Repeat alerts drive fatigue [E].** Ancker JS et al. BMC Med Inform Decis Mak 2017;17:36, doi:10.1186/s12911-017-0430-8 — [BMC PDF](https://bmcmedinformdecismak.biomedcentral.com/track/pdf/10.1186/s12911-017-0430-8); [AHRQ PSNet](https://psnet.ahrq.gov/issue/effects-workload-work-complexity-and-repeated-alerts-alert-fatigue-clinical-decision-support). 112 primary-care clinicians, 2010-2013. Each additional reminder per encounter cut acceptance by 30%. Repeats within a patient (about ¼ of drug alerts, ⅓ of reminders) predicted lower acceptance; workload per se did not. The authors recommend reducing within-patient repeats [O].
- **Acted-on rates [E, cited by Henry et al.].** Prior literature reports that only 6-45% of alerts are acted on — cited in [Henry et al. 2022, PMC9304371](https://pmc.ncbi.nlm.nih.gov/articles/PMC9304371).
- **Alert evaluation and timeliness as adoption metrics [E].** TREWS: 89% of alerts were evaluated by a physician or advanced practitioner; when an alert was confirmed within 3 h, median time to first antibiotic order fell by 1.85 h (95% CI 1.66-2.00) — Henry KE et al. Nat Med 2022;28:1447-1454, doi:10.1038/s41591-022-01895-z — [Nature](https://www.nature.com/articles/s41591-022-01895-z). Adams R et al. Nat Med 2022;28:1455-1460, doi:10.1038/s41591-022-01894-0: 590,736 monitored patients, 6,877 septic patients alerted before antibiotics; 61% confirmed within 3 h; adjusted in-hospital mortality was 3.3 percentage points lower in absolute terms (18.7% relative) — [Nature](https://www.nature.com/articles/s41591-022-01894-0) (mortality figures via secondary coverage; observational, not randomized).
- **Lab-alert burden vs extra tests trade-off [E].** Baron JM et al. JAMIA Open 2021;4(1):ooab006, doi:10.1093/jamiaopen/ooab006 — [PMC7935497](https://pmc.ncbi.nlm.nih.gov/articles/PMC7935497). There were 60,399 duplicate-lab alerts in 8 months across 8 hospitals, with compliance of 66.9% inpatient/ED vs 12.7% outpatient. An ML model of compliance (AUROC 0.82) estimated that >1,900 alerts could be averted at a cost of <200 extra duplicate tests. This is an offline, replay-style analysis of alert burden vs test burden.

### Inferences
- The project's replay already reports alerts per non-septic patient-day, lead time and labs per patient-day (CONTEXT.md). Additions that would map onto the literature: **PPV per alarm episode and NNE** (patients alarmed ÷ septic patients detected), with Wong's distinction between first-crossing and every-crossing NNE; **share of patients ever alarmed** (comparable to Wong's 18%); **re-alarm rate per patient** (Ancker's repeat effect); **requests per patient-day split by status**, where `unavailable` and `nothing_new` requests are wasted burden [O].
- Override and acceptance rates cannot be measured without users. In replay they can only be *simulated* (for example, assume a fixed share of alarms is evaluated), and that must be labelled as an assumption [O].

### Gaps
- No study found that sets a quantitative threshold (for example "acceptable alerts per patient-day") linked to acceptance. Thresholds are local and opinion-based.

## 4. Lessons from deployed sepsis tools (ESM, TREWS, Sepsis Watch)

### Takeaway
Adoption came from precision (few, non-repetitive alerts), verifiable alerts tied to bedside findings, clinician control (confirm, dismiss, pause), local validation, endorsement, and a dedicated human workflow (Sepsis Watch's rapid-response nurses). Rejection risk came from poor external performance and high alert volume (ESM), plus unverifiable early predictions.

### Cited Findings
- **ESM [E].** Hospitalization-level AUROC 0.63 vs the 0.76-0.83 Epic reported; the gap is attributed partly to how sepsis onset was timed (clinician-intervention-based) — [PMC8218233](https://pmc.ncbi.nlm.nih.gov/articles/PMC8218233); [Michigan Medicine](https://ihpi.umich.edu/news/popular-sepsis-prediction-tool-less-accurate-claimed). Editorial: "The Epic Sepsis Model Falls Short — The Importance of External Validation" — [PubMed 34152360](https://pubmed.ncbi.nlm.nih.gov/34152360/).
- **TREWS clinician interviews [E].** Henry KE, Kornfield R, Sridharan A, et al., Saria S. "Human-machine teaming is key to AI adoption: clinicians' experiences with a deployed machine learning system." npj Digit Med 2022;5:97, doi:10.1038/s41746-022-00597-7 — [PMC9304371](https://pmc.ncbi.nlm.nih.gov/articles/PMC9304371). Semi-structured interviews with 20 clinicians (13 physicians, 7 nurses) at a 285-bed community hospital, to thematic saturation, with grounded-theory coding. Findings:
  - All participants preferred TREWS over the old rule-based alert, which they saw as low-precision and repetitive.
  - Understanding the model's per-patient calculation was *not* a primary barrier.
  - Clinicians used it as a "second pair of eyes" and for "cognitive unloading" while keeping final responsibility.
  - Trust came from experience, endorsement by colleagues and leaders, learning about the validation populations, education, the ability to customize the interface and alert sensitivity, and channels for feedback.
  - Design: a starred list of top contributing features, without numeric rankings; confirm/dismiss/pause actions; alerts delayed until an organ-dysfunction sign was present so clinicians could verify them at the bedside. Earlier, unverifiable alerts were expected to risk rejection [O, participants'].
  - Concerns: over-reliance and deskilling, and overtreatment.
  - Limitation: single site, small sample.
- **Sepsis Watch [E].** Sendak MP et al. "Real-World Integration of a Sepsis Deep Learning Technology Into Routine Clinical Care: Implementation Study." JMIR Med Inform 2020;8(7):e15182 — [JMIR PDF](https://medinform.jmir.org/2020/7/e15182/PDF). Elish & Watkins, "Repairing Innovation: A Study of Integrating AI in Clinical Care" (Data & Society 2020) — [Data & Society](https://datasociety.net/library/repairing-innovation). Integrating the tool disrupted existing social structures, and rapid-response nurses did largely invisible "repair work", including managing friction with physicians, to make it function — [SSRC summary](https://just-tech.ssrc.org/?p=2887); [Berkeley AFOG](https://sites.ischool.berkeley.edu/afog/2020/06/17/madeleine-clare-elish) (secondary summaries; full texts not retrieved).

### Inferences
- For this project's UI: show *why* (top features plus recent revealed values), show *what can be checked at the bedside* (PartialSOFA components, shock index), suppress repeat alarms for a patient already alarmed, give confirm/dismiss/snooze, and show the model's validation setup (A→B, B→A) as "where it was validated". Each item maps to a TREWS or Ancker finding [O].
- The ESM lesson supports the project's cross-hospital setups. A→B and B→A numbers are the ones to show users as the expected performance [O].

### Gaps
- Sendak 2020 and the Elish report were read only through abstracts and summaries. The exact implementation metrics (for example, how many alerts reached the RRT) were not extracted.

## 5. Usability of lab-ordering and test-recommendation CDS

### Takeaway
Evidence is thinner than for sepsis alerts. The main ML order-recommender usability study (OrderRex) used a randomized simulated-case design with physicians in a mock EHR, which is a template a student project can scale down. Lab-stewardship CDS is usually interruptive duplicate-test alerts, with burden measured by alert compliance.

### Cited Findings
- **OrderRex [E].** Kumar A, et al., Chen JH. "OrderRex clinical user testing: a randomized trial of recommender system decision support on simulated cases." JAMIA 2020, doi:10.1093/jamia/ocaa190 — [PMC7727352](https://pmc.ncbi.nlm.nih.gov/articles/PMC7727352); [medRxiv preprint](https://www.medrxiv.org/content/10.1101/2020.02.24.20025890v1.full). 43 physicians, 5 simulated cases in a simulated order-entry interface; 3 of 5 cases randomly assigned to the recommender. Appropriateness scores were similar (mean difference −0.11, 95% CI −0.41 to 0.20). Suggestions were used in 98% of available cases, and about 95% agreed it would be useful. In the preprint, the recommender arm placed *more* orders (17.3 vs 15.7; IRR 1.09, 95% CI 1.01-1.17). The authors argue that simulated-EMR user testing can assess usability and acceptance before deployment [O]. An earlier study of the same recommender with 34 physicians (Chiang, Kumar et al., AMIA Jt Summits 2020) reported better recall and precision than manual search; Chen et al., "Usability of an Automated Recommender System for Clinical Order Entry" (AMIA 2016), is the earlier usability work (citation via the preprint's references).
- **Duplicate-lab alerts [E].** Baron et al. 2021 (section 3): interruptive soft-stop alerts showed the prior result's value and date, with options to discontinue or bypass. Burden was evaluated by compliance and by alerts averted vs extra tests — [PMC7935497](https://pmc.ncbi.nlm.nih.gov/articles/PMC7935497).

### Inferences
- OrderRex's finding that recommenders can *increase* orders matters for this project's lab-panel policy, whose goal is fewer draws. Reporting labs per patient-day next to utility, and against AS_RECORDED and RANDOM_DROP, is the offline analogue [O].
- Showing the last revealed value and its age (`hours_since_<panel>`) mirrors the duplicate-alert display, which shows the prior result's value and date [O].

### Gaps
- No usability study of an ML recommender that tells ICU clinicians *which lab panel to order next* (or WAIT) was found. Formal usability instruments (SUS etc.) were not reported in OrderRex's abstract; full methods not checked.

## 6. Feasible plan for a student project without live deployment

### Takeaway
A credible plan is (1) a clickable mock-up of the hourly patient view driven by replay output, (2) heuristic evaluation by 3-5 evaluators using the Zhang/Nielsen heuristics with severity ratings, (3) a small think-aloud study on 3-5 replayed vignettes with 5-8 participants, followed by SUS (plus an optional trust scale and raw NASA-TLX), and (4) offline burden metrics from replay. Report it as formative and pre-clinical, with DECIDE-AI human-factors items as the structure.

### Cited Findings
- Simulated-case testing before deployment is an accepted method for CDS usability and acceptance [O] — [OrderRex, PMC7727352](https://pmc.ncbi.nlm.nih.gov/articles/PMC7727352).
- Heuristic evaluation is low-cost and efficient for safety-relevant usability problems [O, authors] — [Zhang 2003](https://pubmed.ncbi.nlm.nih.gov/14552844/).
- 5 users find roughly 80-85% of problems on average, but with large variance (55% in the worst group); 10±2 is more robust — [Virzi 1992](https://journals.sagepub.com/doi/10.1177/001872089203400407); [Faulkner 2003](https://doi.org/10.3758%2fBF03195514); [Borsci](https://ris.utwente.nl/ws/files/40144022/a29_borsci.pdf).
- A SUS of 68 is average; about 70 or above is acceptable — [MeasuringU](https://measuringu.com/?p=495).
- Features that mattered to clinicians: top-feature list, bedside-verifiable triggers, confirm/dismiss/pause, no repeats — [Henry 2022 npj](https://pmc.ncbi.nlm.nih.gov/articles/PMC9304371); [Ancker 2017](https://bmcmedinformdecismak.biomedcentral.com/track/pdf/10.1186/s12911-017-0430-8).

### Inferences (proposed plan, opinion)
1. **Mock-up.** One screen per patient-hour showing: vitals trend; revealed labs with value and age; risk score and its trend vs the frozen threshold; alarm state with confirm/dismiss/snooze; recommended panel or WAIT with the reason (VoI vs cost, plus any guideline FORCE/BLOCK/PRIOR rule and its provenance); top contributing features; a "validated on" note (A→B / B→A performance). Drive it from replay run folders so the numbers are real. The view must not show labels.
2. **Vignettes.** 3-5 replayed patients: a septic patient alarmed early, a septic patient missed, a non-septic false alarm, and a patient where WAIT is recommended. Use hidden-label ground truth to score whether participants' decisions match.
3. **Heuristic evaluation.** 3-5 evaluators (classmates trained on the 14 heuristics), with Nielsen 0-4 severity ratings; merge the problem lists.
4. **Think-aloud.** 5-8 participants, clinicians if any are reachable, otherwise medical or nursing students or peers, stated as a limitation. Tasks: "decide whether to escalate", "decide whether to order the suggested panel", "explain why the system alarmed". Measures: task success, time, errors and misinterpretations, then post-session SUS, raw NASA-TLX, and the Jian trust items. Report descriptively.
5. **Offline burden from replay**, per setup (A→B, B→A, mix→A, mix→B), never merged:
   - alarms per non-septic patient-day and share of patients ever alarmed;
   - PPV per alarm episode and NNE, both first-crossing and every-crossing;
   - re-alarm rate;
   - lead time and missed share;
   - labs per patient-day and unavailable/nothing_new shares, vs AS_RECORDED and RANDOM_DROP.
6. **Reporting.** Map to DECIDE-AI items 7 and 14 (human factors) and to TRIPOD+AI for the model. State explicitly that there was no live use, no workflow integration, and that participants were non-representative.

### Gaps
- Whether ethics or IRB review is needed for peer think-aloud sessions depends on the institution. Not researched.
- No validated, CDS-specific short trust or explanation-satisfaction instrument was verified in this session.
