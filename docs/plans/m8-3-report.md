# Plan: M8-3 final report, slide outline and reproducibility check (issue #67)

Owner's decisions (2026-12-06):
- **Report:** Markdown in the repo, `docs/report/final-report.md`, using the committed figures.
- **Slides:** an outline only, `docs/report/slides-outline.md`. The team builds the deck.
- **Guideline layer (M7):** not built. The adherence column is dropped, and M7 is stated under limitations and future work.

## 1. Report (`docs/report/final-report.md`)
Every number traces to a LOG row (id in brackets) or to a committed experiment report that cites its run. Test numbers come only from `docs/experiments/m8-1-final-evaluation.md`; dev numbers are labelled dev.

1. **Abstract:** the problem, the three-part design, and the test headline with CIs.
2. **Problem and data:** the PhysioNet/CinC 2019 data, hospitals A and B, the shifted label, utility, and that the hidden hospital C is not available.
3. **Protocol:**
   - the per-hospital 80/20 split and the three setups;
   - training-side-only fitting;
   - the test part locked until one tagged run;
   - the crash rule;
   - ADR references (0002, 0004, 0007, 0008).
4. **Risk model:**
   - the B0–B3 ladder and the rank-1 recipe;
   - what was kept or dropped and why (M3-3, M4-1 signatures, seed repeats, keep rule);
   - the ordering diagnostic and why there are no missingness or count features (ADR-0002).
5. **Lab ordering (replay):**
   - the baseline policies (M5-2);
   - the VoI model and policy (M6-2);
   - reduction (M6-3);
   - the utility plane;
   - the M6 check (not met), stated honestly.
6. **Final evaluation (test):**
   - the policy × {utility, AUROC, labs per patient-day} table (B2/AS_RECORDED, NONE, B0, NEWS), adherence dropped;
   - the forest plot, the paired B2 − B0 and the seed spread;
   - the drop from mix to cross-hospital.
7. **Calibration, burden and explanations:**
   - from M8-1 test: calibration and burden;
   - from M8-2 dev: the alarm and lab cards, and the offline checks.
8. **Comparison:** the gap to rank 1 (challenge utility on hidden C, not comparable), and SepsisAI (Gupta et al. 2024), with why their numbers are not comparable.
9. **Limitations:**
   - no hospital C;
   - partial NEWS2 and B0;
   - no target-hospital recalibration;
   - no usability test with people (#98 F);
   - no guideline layer (M7);
   - REDUCE dev-only;
   - B→A over-alarms;
   - the ordering signal through `hours_since_<panel>`.
10. **Reproducibility:** the commands from the README and the tag `final-eval-v1`.
11. **References.**

The optional count-feature comparison (#67 task 3) is the M3-3 ordering diagnostic already on dev. It is cited, not rerun.

## 2. Slide outline (`docs/report/slides-outline.md`)
About 12–15 slides: per slide a title, 2–4 bullets, the figure file to use and speaker notes, with the same numbers as the report.

## 3. Fresh-clone check
- Clone the repo at `final-eval-v1` into the scratchpad, then run `uv sync` and the fast check, following the README.
- The data is not in git, so a data-dependent rerun is out of scope. The report states which commands need `data/training_set{A,B}`.
- Check that `git ls-files` holds no data or artifacts (only `data/splits/split.csv`).
- Fix the README where it is wrong or stale (a docs-only change).

## Order
1. Draft the report and outline (writer agent, from the experiment reports and LOG).
2. pantry checks that every number traces to a LOG row or report; the fresh-clone check runs in parallel.
3. Fixes; then a commit after the owner's yes.
