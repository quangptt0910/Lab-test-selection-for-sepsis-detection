# SSC lactate statements for the M9-1 never-skip rules

Question: exact wording of the lactate statements behind the two LACTATE never-skip rules in
`docs/plans/m9-1-lab-skip.md` (Tier 1 item 4). Checked 2026-12-06.

| # | Statement | Verbatim quote | Source | Strength / quality | URL |
|---|---|---|---|---|---|
| A | Measure lactate when sepsis is suspected | "For adults suspected of having sepsis, we suggest measuring blood lactate." | SSC 2021 (Evans et al.), Recommendation 3 | Weak recommendation, low-quality evidence | https://doi.org/10.1007/s00134-021-06506-y (PMC8486643) |
| B | Lactate-guided resuscitation | "For adults with sepsis or septic shock, we suggest guiding resuscitation to decrease serum lactate in patients with elevated lactate level, over not using serum lactate." | SSC 2021, Recommendation 7 | Weak recommendation, low-quality evidence | same |
| C | Hour-1 bundle element | "Measure lactate level. Remeasure if initial lactate is >2 mmol/L." (Fig. 1); Table 1: "Measure lactate level. Re-measure if initial lactate is > 2 mmol/L" | Levy, Evans, Rhodes 2018, Crit Care Med 46(6):997–1000, Fig. 1 and Table 1 | Table 1: "Weak recommendation, low quality of evidence" | https://doi.org/10.1097/CCM.0000000000003119 (also Intensive Care Med, 10.1007/s00134-018-5085-0) |
| D | Remeasure timing | "If initial lactate is elevated (> 2mmol/L), it should be remeasured within 2–4 h to guide resuscitation to normalize lactate in patients with elevated lactate levels as a marker of tissue hypoperfusion (24)." | Levy et al. 2018, text section "Measure Lactate Level", p. 998 | Narrative text. The 2–4 h appears only here, not in Fig. 1 or Table 1 | same |
| E | SSC 2026: measure | "For adults with possible, probable, or definite sepsis or septic shock, we "suggest" measuring blood lactate." | SSC 2026 (Prescott, Antonelli, Alhazzani et al.), Crit Care Med 2026, published 2026-03-23 | Conditional, low certainty | https://doi.org/10.1097/CCM.0000000000007075 ; SCCM summary page |
| F | SSC 2026: serial lactate | "For adults with sepsis and elevated lactate or septic shock, we "suggest" using serial lactate measurements to guide resuscitation." Remark: "Fluid administration should be individualized after initial fluid bolus and monitoring of lactate decrement, rather than continuing fluids until lactate normalization is achieved." | SSC 2026 | Conditional, low certainty | same |

Sources read: the SSC 2021 full text (PMC, first 100k characters, which include Recs 3 and 7), the Levy 2018 CCM PDF (all 4 pages, via a university mirror of the publisher PDF), and the SCCM 2026 guideline page.
Not read: the 2026 full text (LWW paywall, HTTP 402), so the 2026 statement numbers are **unknown** because the SCCM page does not number them. The Springer page for Levy 2018 needed a login, so I read the CCM copy.

## Fit to the rules (inference)
- **Rule (i), LACTATE within 3 h after the alarm first turns on.** The guideline text is A, or E for 2026, backed by C ("Measure lactate level"). The guideline gives the trigger ("suspected"/"possible" sepsis) but no time window except the bundle's "hour-1" from time zero, which is triage, not an alarm. Two parts are a **project interpretation**: treating the first alarm as "suspected sepsis", and the 3 h window. Use `provenance: project_assumption` for both, and cite A/E as `guideline_statement`.
- **Rule (ii), LACTATE within 2–4 h after a lactate > 2 mmol/L.** The 2–4 h and the > 2 mmol/L come from D, the 2018 bundle paper's narrative text. Neither appears in a graded recommendation. The graded elements are C (threshold, no timing) and B/F (serial or guided, with no threshold and no timing). So the threshold is `guideline_statement` from C, and the 2–4 h is better tagged `guideline_remark` or `external_spec` (2018 bundle text).
- **2026 change (evidence):** no bundle statement and no 2–4 h. "Guide to decrease lactate" became "serial lactate measurements to guide resuscitation", and the remark warns against chasing normalization. The project names SSC 2026, so rule (ii)'s timing rests only on the 2018 bundle.
