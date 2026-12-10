# Clinical workflow: what the system shows the doctor

Scope: how the parts that exist after M8 and M9-1 combine at the bedside, and how sure each part is. It is a design for the showcase or demo owner, not a deployed system. Numbers and their sources are in `docs/report/final-report.md`; the M9-1 handoff is `docs/experiments/m9-1-freeze.md`.

## 1. The hourly loop
```
every hour, per patient
  1. new vitals + any lab results that came back (labs as the clinicians ordered them)
  2. risk model b2-001 scores the hour                       [validated on test, M8-1]
  3. alarm  = score > frozen threshold                         [validated on test, M8-1]
     alert  = at least 3 of the last 5 hours alarmed           [secondary operating point, M8-2]
  4. alarm or alert -> alarm card                              [built, dev offline checks, M8-2]
  5. the doctor decides the next step and which labs to order
  6. optional, experimental: on a lab order -> BAND hint       [dev only; not confirmed on test, M9-2]
```

## 2. What the doctor sees
**Risk, always visible (one line per patient).**
- Display probability (the Platt-mapped score, ADR-0013) and its trend over the last 6 hours.
- Alarm state. The raw score and threshold are kept for audit, not shown.
- The 3-of-5 persistence alert is the interruptive signal; the plain alarm is a passive flag. This lowers repeated alarms (burden in `docs/experiments/m8-2-calibration-usability.md`).

**Interpretation, on alarm or on request.**
- The top 5 drivers of the score (TreeSHAP), with each lab's value and age, and the drivers that changed since the previous hour (alarm card, `sepsis.explain.cards`).
- Lab context: each panel's latest value and age, and the drop what-if ("without the CHEM drawn 3 h ago the alert would be off") (lab card).
- Bedside scores, each marked *partial* with its missing inputs: PartialSOFA and its 24-hour change, partial qSOFA, partial NEWS2. They are computed as model features already; showing them on the card is not built. They are context, never a replacement for the alarm: on test the model beats the SIRS + PartialSOFA rule by +0.24 to +0.36 utility.

**Lab orders, led by the doctor.**
- Default (what M8-1 validated): labs as ordered. The system suggests no lab and blocks none.
- Guideline reminders from the drafted rules in `src/sepsis/guideline/rules/never_skip.yaml`, shown as reminders (e.g. "alert on: lactate within 3 h, SSC hour-1 bundle"). Drafts, not validated.
- Optional BAND hint, labelled experimental: when risk is far *below* the alert line at the time of an order, "this order is unlikely to change the sepsis alert". Never above the line, never "skip". Showing only the low side is close to BAND_LOW, which was not kept; the label must say so (`m9-1-lab-skip.md`, `m9-1-freeze.md` §5).
- No "order X next" suggestion: the VoI policy did not beat the clinicians' ordering (M6), and EDC was screened only (M9-1 §8).

## 3. How sure each part is
| Part | Evidence |
|---|---|
| Risk score and alarm | Test, all 4 setups (M8-1) |
| Display probability and calibration | Test (M8-1) and dev (M8-2) |
| Alarm burden, 3-of-5 alert | Dev (M8-2) |
| Drivers and lab card | Built, dev offline checks (M8-2) |
| Partial bedside scores on the card | Computed, not displayed |
| Guideline reminders | Drafted rules, not validated |
| BAND hint | 3 of 4 on dev, 1 of 4 on test (M9-2): not confirmed; research feature only |
| Next-lab suggestion | None: VoI policy failed (M6), EDC screened only (M9-1) |

## 4. Before any real use
- **The threshold does not transfer between hospitals** (B→A over-alarms). A new site needs its own threshold, tuned on its own retrospective data, then a silent-mode period where alarms are logged but not shown.
- Lab hints need the never-skip rules enforced and checked against their sources, and the critical cut-offs verified.
- The display wording ("partial", "unlikely to change the sepsis alert") is part of the safety case, not decoration.
