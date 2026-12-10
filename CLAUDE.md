# Sepsis decision support (PhysioNet/CinC 2019)

Hourly ICU decision-support prototype with three parts:
- a **risk model** (will this patient become septic soon?)
- an **action model** (which lab panel to order next, or WAIT)
- a **guideline layer** (Surviving Sepsis Campaign 2026 rules, compiled offline into YAML)

It is validated by **replaying** patient records with labs hidden until the system requests them.

Domain vocabulary: @CONTEXT.md · Decisions: `docs/adr/` · How we work: `docs/WORKFLOW.md`

## Commands
- Setup: `uv sync` (`--extra signatures` only adds `iisignature` for an optional cross-check test)
- Fast check, run after every change: `make check` (ruff + `pytest -m "not slow"`). Without `make` (Windows):
  `uv run ruff check src tests; uv run ruff format --check src tests; uv run pytest -q -m "not slow"`
- Full tests: `make test`
- Official score: `uv run python third_party/evaluate_sepsis_score.py <labels_dir> <pred_dir> <out.psv>`. Utility is the 5th value.
- Experiments: use the `run-experiment` skill, not ad-hoc scripts. It calls
  `uv run python -m sepsis.eval.run_experiment configs/<name>.yaml` (ADR-0008).
- Replay the baseline policies on a finished run: `uv run python -m sepsis.replay.run_policies configs/replay_b2.yaml` (M5 check built in; ADR-0009).
- Build the VoI training targets: `uv run python -m sepsis.labels.build_voi configs/voi.yaml` (out-of-fold, training side only; ADR-0010).
- VoI policy: `uv run python -m sepsis.labels.build_voi_features configs/voi.yaml` (model inputs), then `uv run python -m sepsis.replay.run_policies configs/replay_voi.yaml` (fits per fold, replays, logs; ADR-0011).
- Screen the VoI models without replay: `uv run python -m sepsis.replay.voi_screen configs/voi_screen.yaml` (TOC/AUTOC with patient-bootstrap CIs, cross-panel check; no LOG row).
- Bedside demo (presentation only, no LOG row): `uv run python -m sepsis.demo.export configs/demo.yaml` (precomputed replays into `data/demo/<name>/`), then `uv sync --extra demo` and `uv run --extra demo python -m sepsis.demo.app data/demo/<name>` (http://localhost:8080; reads only that folder).
- Keep or drop a change: the `compare-runs` skill (`uv run python -m sepsis.eval.compare --reference <ids> --candidate <ids>`), over seed repeats. Numbers in experiment reports come from its output.

## Layout
`src/sepsis/` holds `data/` (load .psv, splits), `features/` (builder, vitals, labs, clinical, signatures), `labels/` (utility targets), `risk/`, `action/`, `guideline/` (engine + `rules/*.yaml`), `replay/`, `eval/`.
Other top-level folders: `configs/`, `experiments/` (`LOG.md`, and gitignored `runs/<id>/` per run), `tests/`. The raw data in `data/training_setA/` and `data/training_setB/` is read-only.

## Hard rules (breaking any one invalidates a result)
- IMPORTANT: features at hour t may use only rows ≤ t **and** only labs the replay has revealed. Code in `features/` and `action/` must never read the full record.
- Split by patient, never by row (ADR-0004). Each hospital is split once into dev (80%) and test (20%),
  stratified by septic, from `configs/protocol.yaml`; experiments load the stored split, never re-split.
  Every experiment runs three setups on dev: A→B (train A-dev, evaluate B-dev), B→A, and mix (nested
  5-fold CV on A-dev + B-dev, reported for A and B patients separately). Tuning uses patient CV inside
  the training side. Log A→B, B→A, mix→A and mix→B; never merge them.
  A-test and B-test are touched only by the final evaluation.
- Fit every statistic (fill means, scalers, alarm threshold) on the training side only, never on the
  hospital or patients being evaluated.
- `SepsisLabel` is already shifted 6 h early, so t_sepsis = first label-1 row + 6. Never shift again.
- Utility comes only from the official scorer in `third_party/`, unmodified. Tune the alarm threshold on validation, then freeze it for all replay comparisons.
- No lab measurement-count or missing/present-pattern features, because they encode ordering behaviour (ADR-0002). Use `hours_since_<panel>` instead. Vitals are exempt.
- Never commit data, patient files or model artifacts. The one exception is the split file
  `data/splits/split.csv` (patient ids, hospital, septic, split, fold; no patient-hours), committed so everyone
  uses the same split (ADR-0004).

## Modelling defaults (rank #1 recipe, ADR-0001)
- Forward-fill within patient. Leave NaN before the first value; LightGBM handles it.
- Features: `ICULOS`, raw values, PartialSOFA and its 24 h change, shock index (HR/SBP), BUN/Creatinine, rolling max/min of vitals, `hours_since_<panel>`. Signatures are optional (B3).
- Target: regress U1 − U0 from the official utility. Alarm when the prediction exceeds the tuned threshold.
- Baselines: B0 rules → B1 logistic → B2 LightGBM → B3 B2 + signatures. Keep B3 only if it improves mix without hurting A→B or B→A.
- Details and formulas live in the `rank1-features` skill.

## Code style
- Python, type hints on public functions, pandas
- Feature, label and guideline-rule functions are pure. I/O stays at the edges (CLI modules).
- Windows, thresholds and costs go in `configs/*.yaml`, never as literals in code.
- Tests use small hand-built patient tables, never real patient files. Only `@pytest.mark.slow`
  tests may read the real data (e.g. patient counts), and they skip when it is missing.

## Workflow
- Any change touching more than one file starts in plan mode. Deterministic code (features, labels, rules, replay masking) is test-first.
- After implementing: run `make check`, then have the `leakage-reviewer` subagent review the diff.
- Roles: the main session is head chef; `cook` builds, `taster` + `leakage-reviewer` review, `forager` researches, `pantry` checks what exists and evaluates (`docs/WORKFLOW.md`, Kitchen roles).
- When you claim a metric or a passing test, show the command and its output.
- Every experiment appends one row to `experiments/LOG.md`. Never edit past rows.
- When compacting, preserve: modified files, current experiment id, latest metrics, open leakage concerns.

## Git
- IMPORTANT: ask the user and wait for a yes before every `git add`, `git commit` and `git push`. A yes covers only the step it was given for.
- No `Co-Authored-By` or other Claude attribution lines in commit messages or PR descriptions.
