# Sepsis decision support (PhysioNet/CinC 2019)

Hourly ICU decision-support prototype: a risk model and an action model (which lab panel to order next, or WAIT), validated by replaying patient records with labs hidden until requested. A guideline layer (Surviving Sepsis Campaign rules) was planned (M7) but is not built. See `CONTEXT.md` for the vocabulary and `docs/` for decisions and workflow.

Results: the final report is `docs/report/final-report.md`; the one-time test evaluation is `docs/experiments/m8-1-final-evaluation.md` (tag `final-eval-v1`).

<img width="1500" height="580" alt="demo-ward" src="https://github.com/user-attachments/assets/4b914fda-e401-4c5d-bff8-812049a0a378" />



## Overview
- **Risk model (B2):** LightGBM trained on the utility gain of an alarm (U1 − U0, the 2019 rank-1 recipe). Features at hour t use only rows ≤ t and only the labs revealed so far: `ICULOS`, raw vitals and labs (forward-filled), PartialSOFA and its 24 h change, shock index, BUN/creatinine, rolling vital min/max, `hours_since_<panel>`. An alarm fires when the score is above a threshold tuned on out-of-fold predictions with the official scorer, then frozen.
- **Replay:** every patient is re-run hour by hour (view → features → risk → alarm → lab policy → reveal). Labs are grouped into 7 panels (LACTATE, ABG, CHEM, CBC, LFT, COAG, TROPONIN, `configs/panels.yaml`) and stay hidden until requested.
- **Lab policies:** a value-of-information (VoI) policy that orders the panel with the largest expected utility gain, and reduction policies that keep or skip each clinician draw (REDUCE, BAND, STABLE), always compared with random skipping at equal lab use.
- **Evaluation:** split by patient; each hospital 80% dev / 20% test. Three setups: A → B, B → A and mix (nested 5-fold CV), never merged. Utility comes only from the official scorer in `third_party/`.

### Main results (locked test parts, normalized utility)

| Model | A → B | B → A | mix → A | mix → B |
|---|---|---|---|---|
| **B2 LightGBM, labs as recorded** | **0.347** | **0.300** | **0.414** | **0.383** |
| B2, no labs at all | 0.301 | 0.154 | 0.347 | 0.284 |
| B0 SIRS + PartialSOFA rule | 0.030 | 0.064 | 0.055 | 0.030 |
| Partial NEWS2 | 0.004 | 0.044 | 0.070 | 0.059 |

B2 beats the rules by +0.24 to +0.36 utility (paired 95% CIs far from 0; mean AUROC 0.81). Labs are worth 0.05–0.15 utility. No learned lab policy clearly beat the clinicians' own ordering at equal lab use: BAND beat random skipping in 3 of 4 setups on dev but only 1 of 4 on test, so the final system keeps labs as recorded. Details and CIs: `docs/report/final-report.md`.

## Quick start
```bash
git clone https://github.com/quangptt0910/Lab-test-selection-for-sepsis-detection.git
cd Lab-test-selection-for-sepsis-detection
uv sync --extra demo                                          # install (see Install)
# download the data into data/ (see Data), then:
uv run python -m sepsis.data.build_cache                      # parquet cache, a few minutes
uv run python -m sepsis.data.make_split                       # check the committed split
uv run python -m sepsis.eval.run_experiment configs/b2_lightgbm.yaml   # risk model b2-001, all setups
uv run python -m sepsis.labels.build_voi configs/voi.yaml               # VoI targets (for the demo's suggestions)
uv run python -m sepsis.labels.build_voi_features configs/voi.yaml      # VoI model inputs
uv run python -m sepsis.demo.export configs/demo.yaml                   # precomputed replays -> data/demo/
uv run --extra demo python -m sepsis.demo.app data/demo/b2-001-B_to_A  # http://localhost:8080
```
The demo app reads only the exported folder (no model, no record). Use the play button or slider to move through ICU hours, the Model / Doctors toggle to switch whose lab orders are replayed, and click a bed for the patient screen. Research prototype on recorded data, not for clinical use.

## Requirements
- Python 3.11 or newer (3.13 works)
- Dependencies are declared in `pyproject.toml`:
  - runtime: numpy, pandas, pyarrow, lightgbm, scikit-learn, scipy, pyyaml, statsmodels, joblib
  - dev: pytest, ruff, matplotlib (figures)
  - optional `signatures`: iisignature (only for the B3 baseline; needs a C++ compiler on Windows)
  - optional `demo`: nicegui (only for the bedside demo app)

## Install

### Option A: uv (recommended)
```bash
uv sync                      # add --extra signatures for signature features
```
This creates `.venv/`. In VS Code, run **Python: Select Interpreter** and pick `.venv\Scripts\python.exe`.

### Option B: your own env (conda or venv)
```bash
conda create -n sepsis python=3.13 -y
conda activate sepsis
pip install -e .             # installs the sepsis package and runtime dependencies
pip install pytest ruff matplotlib   # dev tools and figures
```
`pip install -e .` is required: the code lives in `src/sepsis`, so `import sepsis` fails without it.

## Data
Download the PhysioNet/CinC Challenge 2019 training sets A and B (open access, about 40k `.psv` files) from https://physionet.org/content/challenge-2019/1.0.0/, for example:
```bash
wget -r -N -c -np https://physionet.org/files/challenge-2019/1.0.0/
```
Place the files here (they are never committed):
```
data/training_setA/training_setA/p*.psv
data/training_setB/training_setB/p*.psv
```
These folders are read-only. Each hospital is split once into a dev part (80%) and a test part (20%). Models are compared in three setups (A → B, B → A and a mix of both) on dev data, and the test parts are used only for the final evaluation. See `docs/adr/0004-cross-hospital-evaluation-setup.md`.

## Run
With uv, prefix each command with `uv run`. Always use `-m`, not the file path (running `src/sepsis/data/inspect.py` directly lets its name shadow the stdlib `inspect`).

1. Build the parquet cache, one file per hospital. Reading about 40k files takes several minutes; afterwards the cache loads in seconds.
   ```bash
   python -m sepsis.data.build_cache            # both hospitals; --hospital A for one
   ```
2. Check the split. The split file `data/splits/split.csv` is committed, and its fingerprint is saved as `split.fingerprint` in `configs/protocol.yaml`; every loader checks the file against it.
   ```bash
   python -m sepsis.data.make_split
   ```
   - File present: it only checks the file against the fingerprint and never rewrites it.
   - File missing: it rebuilds the split from the cache and writes it only if the result matches the fingerprint. If it doesn't match (for example, different pandas or scikit-learn versions), nothing is written; get the file from the repository instead.
   - No fingerprint yet (first run of the project only): it creates the split and prints the fingerprint to save.
3. Inspect the dev patients (hours per patient, % septic, % missing per column):
   ```bash
   python -m sepsis.data.inspect                # both hospitals
   python -m sepsis.data.inspect --hospital A   # one hospital
   ```
4. Check data quality (dev patients only). This writes the findings table, with counts only, to `docs/eda/data_quality.md`:
   ```bash
   python -m sepsis.data.quality
   ```
   Limits, decisions and reasons are in `configs/cleaning.yaml`; `sepsis.data.clean.clean(df, config)` applies them.
5. Explore both hospitals (dev patients only, after cleaning). This writes figures to `docs/eda/figures/` and tables to the generated part of `docs/eda/README.md`; the hand-written findings below it are kept:
   ```bash
   python -m sepsis.eda.run
   ```
   Settings are in `configs/eda.yaml`. It takes about 20 seconds.

Paths are in `configs/data.yaml`, split settings in `configs/protocol.yaml`, cleaning rules in `configs/cleaning.yaml`. Code gets patient-hours through `sepsis.data.splits.load_project_split()` and `load_patient_hours(hospitals, patient_ids)`. The second checks every requested patient against the verified split file, refuses test patients, reads only those patients from the cache and fails if any are missing from it.

6. Replay the baseline policies (NONE, ALL, AS_RECORDED) on a finished B2 run. `configs/replay_b2.yaml` names the source run (it must exist under `experiments/runs/`) and a new run id per policy. The CLI refits the source run's models, replays every dev patient with labs hidden until requested, scores each policy with the official scorer and appends one LOG row each, with labs per patient-day filled in. It refuses to log anything unless ALL reproduces the source run and AS_RECORDED equals ALL (ADR-0009). It takes about an hour.
   ```bash
   python -m sepsis.replay.run_policies configs/replay_b2.yaml
   ```
7. Build the VoI training targets (M6-1). `configs/voi.yaml` names the source run, the horizons, the decision-row spacing and the panel costs. The CLI refits the source run's inner (out-of-fold) models, checks them against the run, and for every decision row and panel compares the alarm with and without that panel's request (ADR-0010). It writes one parquet per setup under `data/cache/voi/<key>/` and prints a summary; no LOG row.
   ```bash
   python -m sepsis.labels.build_voi configs/voi.yaml
   ```
8. Build the VoI model inputs and replay the VoI policy (M6-2). The first command builds, for every decision row of step 7 and every panel, the feature row of that panel's "without" view at the decision row (cached next to the targets; no LOG row). The second fits one availability model and one gain model per panel on each setup's training side (mix: per outer fold), replays the VoI policy at the lambda in `configs/replay_voi.yaml`, scores it and appends one LOG row (ADR-0011). Settings of the models and the policy are in `configs/voi_policy.yaml`.
   ```bash
   python -m sepsis.labels.build_voi_features configs/voi.yaml
   python -m sepsis.replay.run_policies configs/replay_voi.yaml
   ```

The steps below came later. Every command that trains, replays or scores reads `data/training_set{A,B}` (through the cache of step 1), so none of them runs from a fresh clone without the data. Each run writes `experiments/runs/<id>/` (gitignored) and, unless noted, appends one row to `experiments/LOG.md`.

9. Run a risk-model experiment (B0–B3) under all three setups on dev (ADR-0008). The `run-experiment` skill wraps it:
   ```bash
   python -m sepsis.eval.run_experiment configs/b2_lightgbm.yaml
   ```
10. Keep or drop a change over seed repeats (reads run folders; no LOG row):
    ```bash
    python -m sepsis.eval.compare --reference b2-001 b2-011 b2-012 --candidate b3-001 b3-011 b3-012
    ```
11. Screen the VoI models without replay (TOC/AUTOC with CIs; no LOG row):
    ```bash
    python -m sepsis.replay.voi_screen configs/voi_screen.yaml
    ```
12. Reduction policies (M6-3, ADR-0012): build the draw targets and inputs once, then replay REDUCE and RANDOM_DROP per config (`replay_red_001` … `replay_red_005`):
    ```bash
    python -m sepsis.labels.build_voi configs/voi_draws.yaml
    python -m sepsis.labels.build_voi_features configs/voi_draws.yaml
    python -m sepsis.replay.run_policies configs/replay_red_001.yaml
    ```
13. Draw the utility plane from LOG rows (no LOG row):
    ```bash
    python -m sepsis.eval.plane configs/plane_m6.yaml
    ```
14. Calibration, alarm burden and explanations on dev (M8-2; no LOG row). The first prints the 3-of-5 alert operating point of finished runs and writes nothing:
    ```bash
    python -m sepsis.eval.operating_points b2-001
    python -m sepsis.eval.m82 configs/m82_dev.yaml
    ```
15. Final evaluation on the test parts (M8-1, done once). It refuses to run unless `HEAD` carries the tag in `configs/final_eval.yaml` and the tree is clean (`experiments/LOG.md` excepted). `--runs` resumes named runs after a crash. Then the NONE replay on test and the analysis (`experiments/runs/final-report/`, no LOG row):
    ```bash
    python -m sepsis.eval.final_eval configs/final_eval.yaml        # [--runs final-news ...]
    python -m sepsis.replay.run_policies configs/replay_final_none.yaml
    python -m sepsis.eval.final_report configs/final_eval.yaml
    ```
    On Windows set `PYTHONIOENCODING=utf-8` first: the console's cp1252 code page cannot print "→".
16. Bedside demo (presentation only, no LOG row). The export refits b2-001's B → A model, replays a few dev patients under the VoI policy and the doctors' orders, and writes `data/demo/<name>/` (gitignored); it needs the VoI targets and inputs of steps 7–8. The app (NiceGUI) reads only that folder:
    ```bash
    python -m sepsis.demo.export configs/demo.yaml
    uv sync --extra demo
    uv run --extra demo python -m sepsis.demo.app data/demo/b2-001-B_to_A   # http://localhost:8080
    ```

<img width="1500" height="1620" alt="demo-patient" src="https://github.com/user-attachments/assets/d04fc866-3730-40ef-aa08-dea320d7fe45" />


## Test and lint
Run these after every change:
```bash
ruff check src tests
ruff format --check src tests
pytest -q -m "not slow"
```
`make check` runs the same three steps, but needs `make` (not installed by default on Windows). `make test` runs the full suite, including `slow` tests that need real data. With uv, prefix each command with `uv run`.

In VS Code, add to `.vscode/settings.json` to use the Testing panel:
```json
{
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["-m", "not slow", "tests"]
}
```

## Issues and project board
Work is tracked in GitHub Issues. The plan lives in `scripts/create_github_issues.py`, which syncs the issues, labels, milestones and the "Sepsis ML Project" board. It needs the GitHub CLI (`gh auth login`, then `gh auth refresh -s project`):
```bash
python scripts/create_github_issues.py --dry-run   # preview
python scripts/create_github_issues.py             # apply
```

## Rules
Read the hard rules in `CLAUDE.md` before changing features, labels or evaluation (no leakage across hours or patients, official scorer only, never commit data).
