"""Replay the baseline policies under every setup of a finished run and log them (M5-2).

    uv run python -m sepsis.replay.run_policies configs/replay_b2.yaml [--allow-dirty]

The config names a finished source run (`experiments/runs/<source_run>/`) and a new run id per
policy. Each setup's models are refitted once (`replay_models`, checked against the source run) and
shared by all policies. Every replay is scored with the official scorer and written to
`experiments/runs/<id>.partial/`.

Then the M5 check, which is hard: ALL must reproduce the source run's scored predictions and
utilities exactly, NONE must request nothing, and AS_RECORDED must predict exactly like ALL. If
anything fails, the CLI exits non-zero, the folders stay `.partial` and no LOG row is written.
Otherwise the folders are renamed and one LOG row per policy is appended (ADR-0008, ADR-0009).

The VoI policy (M6-2, ADR-0011) needs a `voi` block: the VoI target config, the VoI policy config
and either `lambda` or `lambda_quantile` (M6-3: λ per fit = that quantile, over the fit's training
decision rows, of the best out-of-fold VoI per cost). Its models are fitted per setup and mix fold
on that fit's training side only (the cached targets and feature rows); the learnability check and
λ of every fit go to `voi_check.json`.

The reduction policies (M6-3, ADR-0012) keep or drop the clinicians' draws: KEEP_ALL, RANDOM_DROP
and REDUCE. RANDOM_DROP and REDUCE need a `reduce` block: the draw-target config
(`decisions: draws`), the VoI policy config, the `drop_share` q and a `seed` (the models' seed and
the random drops'). The block is always checked whole, but its two configs are read only when
REDUCE is replayed: RANDOM_DROP uses only `drop_share` and `seed`. REDUCE fits per setup and mix
fold like VOI, with λ per fit the q-quantile of the out-of-fold VoI per cost over the fit's
training draws (unclipped), recorded in `voi_check.json` with the share of training draws the
strict rule drops at λ. KEEP_ALL is part of the hard check: it must predict exactly like the
source run and every one of its requests must reveal something. And for all three, every revealed
value must be a requested draw at its own row (`draw_reveal_check`): a dropped draw stays hidden.

BAND_SKIP (M9-1, ADR-0014) needs a `band` block with its `drop_share` q and an optional `side`
(`both`, the default, or `low`). At a draw row it keeps every drawn panel iff
|score - threshold| <= δ (`low`: iff threshold - score <= δ, so only draws clearly below the
threshold are skipped), with the fit's frozen threshold; δ per fit is the (1 - q)-quantile of
that distance over the fit's training draw rows (a draw of any panel in the cleaned record,
clipped at 0), from the source run's stored out-of-fold scores (mix: that outer fold's rows
only). `band_check.json` records δ and the training skip share per fit and the realised share of
skipped draw rows per scored part. Every reduction run's `scores.json` also carries the skip
safety (`sepsis.replay.clinical.skip_safety`: critical results missed, guideline-protected skips).

STABLE and STABLE_BAND (M9-1 Tier 2, ADR-0014) need a `stable` block: the draw-target config
(`targets_config`, decisions: draws; its feature rows are the model inputs) and the skip share
`drop_share` q. Per fit, per panel a LightGBM classifier of the stability target
(`sepsis.labels.stability`, a label) on the fit's training draws (mix: the rows of outer fold k),
models from the `model` block of `configs/stability.yaml`; one cut per fit across panels from the
out-of-fold P(stable) over the stored folds, so at most a share q of the training draws is skipped
(`sepsis.replay.stability_fit`). STABLE skips each drawn panel iff P(stable) > cut; STABLE_BAND
skips it only if that holds AND its row is outside BAND_SKIP's band (the `band` block, `side`
included). `stability_check.json` records per fit the cut, the training skip share and the
out-of-fold measures, and per scored part and panel the eval-side measures (the eval patients'
as-recorded draws) and the replay ones (P(stable) against stability with respect to the value the
replay showed: the train/apply mismatch), with the realised skip shares. The fitted models are
saved as `<setup>/stability_<PANEL>.joblib` (mix: `mix/fold<k>/...`), sha256 in `meta.json`.

The final flag (M8-1, `final_eval: true`): the one other entry point that unlocks the test parts
(with `sepsis.eval.final_eval`). Allowed only for NONE, with `final-` ids, on a final source run
(its meta.json says eval `test`, its id starts with `final-`) made under a tag HEAD still carries,
on a clean tree with every config and source file tracked (`--allow-dirty` does not apply). The
source run's models are refit on dev exactly as the final run fitted them (`final_plans`, checked
against its stored test predictions); test patients are loaded only to be replayed and scored.
A final source run is never replayed without the flag.

The M9-2 addendum (`docs/plans/m9-2-band-test-addendum.md`): a second, pre-registered use of the
test parts (ADR-0004) for the action layer. A final replay that sets `addendum: m9-2` and names
that plan (`addendum_plan`) may run KEEP_ALL, BAND_SKIP and RANDOM_DROP (and nothing else), still
with `final-` ids on a final source run, a clean tree and every config and source file tracked.
Each addendum pins its runs (`ADDENDA`: the seven ids, each with its config file, policy and
exact settings blocks, and the source run); anything else is refused. Instead of HEAD carrying
the source run's tag, the tag must be an ancestor of HEAD and the plan file tracked and unchanged
in the working tree. Unknown addenda are refused; an existing run folder is never overwritten.
A final BAND replay carries the frozen δ of A_to_B and B_to_A (`band.frozen_delta`, r-band-002's
`band_check.json`); a δ computed from the final source run's training-side out-of-fold scores
that differs from it by more than `ATOL` stops the run. Mix δ is recorded only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sepsis.action.baselines import AllPolicy, NonePolicy
from sepsis.action.policy import Policy
from sepsis.action.voi import VoiPolicy
from sepsis.config import EVAL_CONFIG, load_yaml
from sepsis.data.clean import clean
from sepsis.data.splits import load_patient_hours, load_project_split
from sepsis.eval import run_experiment
from sepsis.eval.final_eval import (
    EVAL_PART,
    ID_PREFIX,
    TagCheck,
    UntrackedCheck,
    final_plans,
    head_tags,
    refuse_partial,
    untracked_files,
    with_test,
)
from sepsis.eval.model_files import sha256_file
from sepsis.eval.refit import load_run
from sepsis.eval.run_experiment import (
    LOG_PATH,
    RUNS_DIR,
    GitCheck,
    RunRefusedError,
    append_log_row,
    git_state,
    logged_ids,
)
from sepsis.eval.runner import PARTIAL_NOTE, RESULT_NAMES, _cell
from sepsis.eval.scorer import scorer_sha256
from sepsis.eval.tables import KEYS
from sepsis.labels.build_voi_features import VoiInputs, load_voi_inputs
from sepsis.labels.stability import load_stability_tolerances, stable_draws
from sepsis.labels.voi import load_voi_config
from sepsis.replay.baselines import AsRecordedPolicy, drawn_panels
from sepsis.replay.clinical import load_skip_safety
from sepsis.replay.engine import ReplayResult, replay_codes
from sepsis.replay.models import ReplayModel, replay_models, replay_setup, score_replay
from sepsis.replay.reduce import (
    BAND_SIDES,
    BandSkipPolicy,
    KeepAllPolicy,
    RandomDropPolicy,
    ReducePolicy,
    StableBandPolicy,
    StablePolicy,
)
from sepsis.replay.reveal import REVEALED
from sepsis.replay.stability_fit import (
    PanelStability,
    StabilityModelConfig,
    cut_for_skip_share,
    fit_stability_models,
    load_stability_model_config,
    measures_by_panel,
    oof_p_stable,
    replay_stable,
    stability_rows,
    stable_train_skip_share,
)
from sepsis.replay.voi_fit import (
    VoiPolicyConfig,
    band_train_skip_share,
    band_training_distances,
    delta_for_skip_share,
    fit_voi_models,
    lambda_for_drop_share,
    lambda_from_quantile,
    learnability,
    load_voi_policy_config,
    oof_voi,
    train_drop_share,
    training_rows,
)

# Policy name -> factory taking the panels config.
POLICIES: dict[str, Callable[[Mapping[str, Any]], Policy]] = {
    "NONE": lambda panels: NonePolicy(),
    "ALL": lambda panels: AllPolicy(),
    "AS_RECORDED": lambda panels: AsRecordedPolicy(panels),
    "KEEP_ALL": lambda panels: KeepAllPolicy(panels),
}
CONFIG_KEYS = {"source_run", "policies", "note"}
FINAL_KEY = "final_eval"  # optional: replay a final source run on the test parts (M8-1)
FINAL_POLICIES = ("NONE",)
ADDENDUM_KEY, ADDENDUM_PLAN_KEY = "addendum", "addendum_plan"  # optional, together, final only
VOI = "VOI"  # fitted per setup and fold, so not a POLICIES factory
VOI_KEYS = {"targets_config", "policy_config"}  # plus exactly one of LAMBDA_KEYS
LAMBDA_KEYS = ("lambda", "lambda_quantile")
REDUCE, RANDOM_DROP = "REDUCE", "RANDOM_DROP"  # need the `reduce` block (ADR-0012)
REDUCE_KEYS = {"targets_config", "policy_config", "drop_share", "seed"}
BAND = "BAND_SKIP"  # needs the `band` block (M9-1, ADR-0014)
BAND_KEYS = {"drop_share"}  # required; `side` and `frozen_delta` are optional
FROZEN_DELTA_KEY = "frozen_delta"  # setup -> δ that a final BAND fit must reproduce (M9-2)
# Policies that reveal with a look-back of 1 row (`lookback_rows`, ADR-0012): every reveal must be
# a requested draw at its own row (`draw_reveal_check`), and their scores carry the skip safety.
STABLE, STABLE_BAND = "STABLE", "STABLE_BAND"  # need the `stable` block (M9-1 Tier 2)
STABLE_KEYS = {"targets_config", "drop_share"}
STABILITY_CONFIG = Path("configs/stability.yaml")  # `stable` tolerances and the `model` block
ONE_ROW = ("KEEP_ALL", RANDOM_DROP, REDUCE, BAND, STABLE, STABLE_BAND)
SCORE_KEYS = ("A_to_B", "B_to_A", "mix_A", "mix_B")  # the LOG's four results, in order
ATOL = 1e-9
CROSS_SETUPS = ("A_to_B", "B_to_A")  # the setups whose final δ must equal the frozen one


@dataclasses.dataclass(frozen=True)
class AddendumRun:
    """One pre-registered run of an addendum: its policy, its committed config and that config's
    settings blocks (`band`, `reduce`, ...; none for KEEP_ALL), exactly."""

    policy: str
    config: str
    blocks: Mapping[str, Mapping[str, Any]]


@dataclasses.dataclass(frozen=True)
class Addendum:
    """A pre-registered second use of the test parts (ADR-0004): its committed plan, the final
    source run it replays and its runs (id -> `AddendumRun`), nothing else."""

    plan: str
    source_run: str
    runs: Mapping[str, AddendumRun]

    @property
    def policies(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(run.policy for run in self.runs.values()))


SETTINGS_BLOCKS = ("voi", "reduce", "band", "stable")


def _m92_random(config: str, drop_share: float, seed: int) -> AddendumRun:
    """RANDOM_DROP's `reduce` block as on dev (`configs/replay_red_00N.yaml`)."""
    block = {
        "targets_config": "configs/voi_draws.yaml",
        "policy_config": "configs/voi_policy_006.yaml",
        "drop_share": drop_share,
        "seed": seed,
    }
    return AddendumRun(RANDOM_DROP, config, {"reduce": block})


# M9-2 (docs/plans/m9-2-band-test-addendum.md): the frozen settings, copied from the plan, the dev
# runs r-keep-001, r-band-002 (its band_check.json δ) and r-rnd-001..005. Pinned here so a config
# edited after the plan's commit cannot replay anything else.
ADDENDA = {
    "m9-2": Addendum(
        plan="docs/plans/m9-2-band-test-addendum.md",
        source_run="final-b2-s0",
        runs={
            "final-r-keep": AddendumRun("KEEP_ALL", "configs/replay_final_keep.yaml", {}),
            "final-r-band": AddendumRun(
                BAND,
                "configs/replay_final_band.yaml",
                {
                    "band": {
                        "drop_share": 0.5,
                        "side": "both",
                        FROZEN_DELTA_KEY: {
                            "A_to_B": 0.04088062621393141,
                            "B_to_A": 0.05432448608517594,
                        },
                    }
                },
            ),
            "final-r-rnd-s0": _m92_random("configs/replay_final_rnd_s0.yaml", 0.5, 0),
            "final-r-rnd-s1": _m92_random("configs/replay_final_rnd_s1.yaml", 0.5, 1),
            "final-r-rnd-s2": _m92_random("configs/replay_final_rnd_s2.yaml", 0.5, 2),
            "final-r-rnd-025": _m92_random("configs/replay_final_rnd_025.yaml", 0.25, 0),
            "final-r-rnd-075": _m92_random("configs/replay_final_rnd_075.yaml", 0.75, 0),
        },
    ),
}
AncestorCheck = Callable[[str], bool]  # is the tag an ancestor of HEAD?
UnchangedCheck = Callable[[Path], bool]  # tracked, and unchanged in the working tree?


def tag_is_ancestor(tag: str) -> bool:
    """`git merge-base --is-ancestor <tag> HEAD`: False for a tag that is not, or not known."""
    out = subprocess.run(
        ["git", "merge-base", "--is-ancestor", tag, "HEAD"], capture_output=True, text=True
    )
    return out.returncode == 0


def file_unchanged(path: Path) -> bool:
    """The file is tracked by git and unchanged in the working tree (no staged or unstaged change
    against HEAD). Its history is in git; this checks only that the file read now is the
    committed one."""
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", str(path)], capture_output=True, text=True
    )
    if tracked.returncode != 0:
        return False
    diff = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", str(path)], capture_output=True, text=True
    )
    return diff.returncode == 0


def load_replay_config(path: Path) -> dict[str, Any]:
    """The replay config, checked: `source_run`, `policies` (name -> new id), `note`, and the
    `voi` block exactly when the VOI policy is replayed."""
    return check_replay_config(load_yaml(path), path)


def check_replay_config(cfg: Any, path: Path) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: the replay config must be a mapping")
    names = set(cfg.get("policies") or {})
    voi = VOI in names
    reduce = bool({REDUCE, RANDOM_DROP} & names)
    band = bool({BAND, STABLE_BAND} & names)
    stable = bool({STABLE, STABLE_BAND} & names)
    wanted = CONFIG_KEYS | ({"voi"} if voi else set()) | ({"reduce"} if reduce else set())
    wanted |= {"band"} if band else set()
    wanted |= {"stable"} if stable else set()
    wanted |= {FINAL_KEY} & set(cfg)
    if FINAL_KEY in cfg and not isinstance(cfg[FINAL_KEY], bool):
        raise ValueError(f"{path}: {FINAL_KEY} must be true or false")
    addendum = {ADDENDUM_KEY, ADDENDUM_PLAN_KEY} & set(cfg)
    if addendum:
        if addendum != {ADDENDUM_KEY, ADDENDUM_PLAN_KEY} or cfg.get(FINAL_KEY) is not True:
            raise ValueError(
                f"{path}: {ADDENDUM_KEY} and {ADDENDUM_PLAN_KEY} come together, and only with "
                f"{FINAL_KEY}: true"
            )
        if not all(isinstance(cfg[k], str) and cfg[k] for k in addendum):
            raise ValueError(f"{path}: {ADDENDUM_KEY} and {ADDENDUM_PLAN_KEY} must be strings")
        wanted |= addendum
    if set(cfg) != wanted:
        raise ValueError(
            f"{path}: the replay config needs exactly the keys {sorted(wanted)} "
            "(the voi block only with the VOI policy, the reduce block only with REDUCE or "
            "RANDOM_DROP, the band block only with BAND_SKIP or STABLE_BAND, the stable block "
            "only with STABLE or STABLE_BAND)"
        )
    if reduce:
        _check_reduce_block(cfg["reduce"], path)
    if band:
        _check_band_block(cfg["band"], path)
    if stable:
        _check_stable_block(cfg["stable"], path)
    if voi:
        block = cfg["voi"]
        if not isinstance(block, dict) or not VOI_KEYS <= set(block):
            raise ValueError(f"{path}: voi needs the keys {sorted(VOI_KEYS)}")
        priced = [k for k in LAMBDA_KEYS if k in block]
        if set(block) - VOI_KEYS - set(LAMBDA_KEYS) or len(priced) != 1:
            raise ValueError(
                f"{path}: voi needs {sorted(VOI_KEYS)} and exactly one of lambda and "
                f"lambda_quantile, got {sorted(block)}"
            )
        if "lambda" in block:
            lam = block["lambda"]
            if isinstance(lam, bool) or not isinstance(lam, int | float) or lam < 0:
                raise ValueError(f"{path}: voi.lambda must be a number >= 0, got {lam!r}")
        else:
            q = block["lambda_quantile"]
            if isinstance(q, bool) or not isinstance(q, int | float) or not 0 < q < 1:
                raise ValueError(f"{path}: voi.lambda_quantile must be in (0, 1), got {q!r}")
    policies = cfg["policies"]
    if not isinstance(policies, dict) or not policies:
        raise ValueError(f"{path}: `policies` maps policy names to new run ids")
    ids = [str(i) for i in policies.values()]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: every policy needs its own run id")
    cfg["note"] = cfg["note"] or ""
    return cfg


def _check_reduce_block(block: Any, path: Path) -> None:
    if not isinstance(block, dict) or set(block) != REDUCE_KEYS:
        raise ValueError(f"{path}: reduce needs exactly the keys {sorted(REDUCE_KEYS)}")
    q, seed = block["drop_share"], block["seed"]
    if isinstance(q, bool) or not isinstance(q, int | float) or not 0 < q < 1:
        raise ValueError(f"{path}: reduce.drop_share must be in (0, 1), got {q!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"{path}: reduce.seed must be a non-negative integer, got {seed!r}")


def _check_band_block(block: Any, path: Path) -> None:
    optional = {"side", FROZEN_DELTA_KEY}
    if not isinstance(block, dict) or not BAND_KEYS <= set(block) <= BAND_KEYS | optional:
        raise ValueError(
            f"{path}: band needs the keys {sorted(BAND_KEYS)} and optionally {sorted(optional)}"
        )
    if FROZEN_DELTA_KEY in block:
        frozen = block[FROZEN_DELTA_KEY]
        if (
            not isinstance(frozen, dict)
            or not frozen
            or not set(frozen) <= set(CROSS_SETUPS)
            or any(isinstance(v, bool) or not isinstance(v, int | float) for v in frozen.values())
            or any(v < 0 for v in frozen.values())
        ):
            raise ValueError(
                f"{path}: band.{FROZEN_DELTA_KEY} maps setups of {list(CROSS_SETUPS)} to a δ >= 0"
            )
    q = block["drop_share"]
    if isinstance(q, bool) or not isinstance(q, int | float) or not 0 < q < 1:
        raise ValueError(f"{path}: band.drop_share must be in (0, 1), got {q!r}")
    if block.get("side", "both") not in BAND_SIDES:
        raise ValueError(f"{path}: band.side must be one of {BAND_SIDES}, got {block['side']!r}")


def _check_stable_block(block: Any, path: Path) -> None:
    if not isinstance(block, dict) or set(block) != STABLE_KEYS:
        raise ValueError(f"{path}: stable needs exactly the keys {sorted(STABLE_KEYS)}")
    if not isinstance(block["targets_config"], str):
        raise ValueError(f"{path}: stable.targets_config must be a path")
    q = block["drop_share"]
    if isinstance(q, bool) or not isinstance(q, int | float) or not 0 < q < 1:
        raise ValueError(f"{path}: stable.drop_share must be in (0, 1), got {q!r}")


def band_side(block: Mapping[str, Any]) -> str:
    """The side of a checked `band` block: `both` unless it names `low`."""
    return str(block.get("side", "both"))


def reduce_models_config(block: Mapping[str, Any]) -> VoiPolicyConfig:
    """The VoI models of the reduction policy: the `reduce` block's policy config, with the
    block's `seed` as the models' seed (the seed repeats of ADR-0012)."""
    cfg = load_voi_policy_config(load_yaml(Path(block["policy_config"])))
    return dataclasses.replace(cfg, seed=int(block["seed"]))


def _same_predictions(mine: pd.DataFrame, reference: pd.DataFrame) -> str | None:
    """None if both tables have the same rows, scores (within ATOL) and alarms; else why not."""
    a = mine.sort_values(KEYS).reset_index(drop=True)
    b = reference.sort_values(KEYS).reset_index(drop=True)
    if not a[KEYS].astype(str).equals(b[KEYS].astype(str)):
        return "other (patient_id, hour) rows"
    if not np.allclose(a["score"].to_numpy(float), b["score"].to_numpy(float), rtol=0, atol=ATOL):
        return "other scores"
    if not np.array_equal(a["alarm"].to_numpy(int), b["alarm"].to_numpy(int)):
        return "other alarms"
    return None


def m5_check(
    results: Mapping[str, Mapping[str, ReplayResult]],
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    source_dir: Path,
) -> list[str]:
    """The M5 check (ADR-0009 amendment); an empty list means it passed.

    `results[policy][setup]` and `scores[policy][key]` come from this CLI.
    """
    failures = []
    source_scores = json.loads((source_dir / "scores.json").read_text(encoding="utf-8"))

    def scored(setup: str) -> pd.DataFrame:
        stored = pd.read_parquet(source_dir / setup / "predictions.parquet")
        return stored[stored["kind"] == "scored"]

    if "ALL" in results:
        for setup, result in results["ALL"].items():
            why = _same_predictions(result.predictions, scored(setup))
            if why:
                failures.append(f"ALL {setup}: {why} than the source run's scored predictions")
        for key, value in scores["ALL"].items():
            expected = source_scores[key]["utility"]
            if value["utility"] != expected:
                failures.append(f"ALL {key}: utility {value['utility']} != source {expected}")
    if "NONE" in results:
        for setup, result in results["NONE"].items():
            if len(result.requests):
                failures.append(f"NONE {setup}: {len(result.requests)} requests, expected 0")
    if "AS_RECORDED" in results:
        for setup, result in results["AS_RECORDED"].items():
            why = _same_predictions(result.predictions, results["ALL"][setup].predictions)
            if why:
                failures.append(f"AS_RECORDED {setup}: {why} than ALL")
            wasted = int((result.requests["status"] != REVEALED).sum())
            if wasted:
                failures.append(
                    f"AS_RECORDED {setup}: {wasted} requests revealed nothing (expected 0)"
                )
    if "KEEP_ALL" in results:  # ADR-0012: keeping every draw is the clinicians' view exactly
        for setup, result in results["KEEP_ALL"].items():
            why = _same_predictions(result.predictions, scored(setup))
            if why:
                failures.append(f"KEEP_ALL {setup}: {why} than the source run's scored predictions")
            wasted = int((result.requests["status"] != REVEALED).sum())
            if wasted:
                failures.append(
                    f"KEEP_ALL {setup}: {wasted} requests revealed nothing (expected 0)"
                )
    return failures


def one_row_violations(result: ReplayResult, panels_config: Mapping[str, Any]) -> int:
    """Revealed lab values of a one-row-look-back replay that are not a requested draw at its own
    row: a value of panel P recorded at row r must be revealed at r + delay, and P must have been
    requested at r. So a dropped draw is never revealed, not even by a later request."""
    delay = int(panels_config["reveal_delay_rows"])
    reveal = result.reveal_rows
    asked = set(
        zip(
            result.requests["patient_id"],
            result.requests["hour"].astype(int),
            result.requests["panel"],
            strict=True,
        )
    )
    bad = 0
    for panel, spec in panels_config["panels"].items():
        for lab in (lab for lab in spec["labs"] if lab in reveal.columns):
            shown = reveal[lab].notna().to_numpy()
            rows = reveal.loc[shown, ["patient_id", "hour", lab]]
            off = rows[lab].to_numpy(dtype=float) != rows["hour"].to_numpy() + delay
            unasked = [
                (pid, int(hour), panel) not in asked
                for pid, hour in zip(rows["patient_id"], rows["hour"], strict=True)
            ]
            bad += int((off | np.array(unasked, dtype=bool)).sum())
    return bad


def draw_reveal_check(
    results: Mapping[str, Mapping[str, ReplayResult]], panels_config: Mapping[str, Any]
) -> list[str]:
    """The hard check of the one-row-look-back policies (ADR-0012); an empty list means it passed:
    every value they revealed is a draw they requested, revealed at its row + delay."""
    failures = []
    for name in ONE_ROW:
        for setup, result in results.get(name, {}).items():
            bad = one_row_violations(result, panels_config)
            if bad:
                failures.append(
                    f"{name} {setup}: {bad} revealed values are not a requested draw at its own "
                    "row (a dropped draw was revealed)"
                )
    return failures


def _fmt(value: float | None, spec: str) -> str:
    return "—" if value is None else format(value, spec)


def replay_log_row(
    run_id: str,
    *,
    date: str,
    sha: str,
    config_path: str,
    scores: Mapping[str, Mapping[str, Any]],
    note: str,
    source_run: str,
    eval_part: str = "dev",
) -> str:
    """One `experiments/LOG.md` row for one policy's replay (the header in that file). `eval_part`
    is `test` for the final flag only."""
    found = [scores.get(key) for key in SCORE_KEYS]
    utilities = [_fmt(None if v is None else v["utility"], ".3f") for v in found]
    run = [v for v in found if v is not None]
    auroc = f"{np.mean([v['auroc'] for v in run]):.3f}"
    partial = len(run) < len(found)
    if partial:
        auroc += f" ({len(run)} of {len(found)})"
    burden = f"{np.mean([v['labs_per_patient_day'] for v in run]):.1f}"
    per_setup = ", ".join(
        f"{name} {_fmt(None if v is None else v['labs_per_patient_day'], '.1f')}"
        for name, v in zip(RESULT_NAMES, found, strict=True)
    )
    unavailable = ", ".join(
        f"{name} {_fmt(None if v is None else v['unavailable_rate'], '.3f')}"
        for name, v in zip(RESULT_NAMES, found, strict=True)
    )
    parts = [note] if note else []
    parts += [PARTIAL_NOTE] if partial else []
    parts += [
        f"source {source_run}",
        f"labs/pt-day {per_setup}",
        f"unavailable rate {unavailable}",
    ]
    cells = [run_id, date, sha, config_path, eval_part, *utilities, auroc, burden, "; ".join(parts)]
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")


def voi_policy_factory(
    inputs: VoiInputs,
    cfg: VoiPolicyConfig,
    *,
    costs: Mapping[str, float],
    lam: float | None = None,
    lambda_quantile: float | None = None,
    panels: Mapping[str, Any],
    folds: pd.Series,
    checks: list[dict[str, Any]],
) -> Callable[[ReplayModel], VoiPolicy]:
    """For each fold model of a setup: fit the VoI models on that fit's training rows (never its
    scored patients), record the learnability check and λ, and return a fresh VoI policy.

    Exactly one of `lam` (fixed) and `lambda_quantile` q: then λ of each fit is the q-quantile of
    the best out-of-fold VoI per cost over that fit's training decision rows (ADR-0011
    amendment), so it is frozen on the training side. The out-of-fold VoI is computed once and
    used for both the learnability check and λ."""
    if (lam is None) == (lambda_quantile is None):
        raise ValueError("give exactly one of lam and lambda_quantile")

    def build(item: ReplayModel) -> VoiPolicy:
        rows = training_rows(
            inputs.targets[item.setup],
            inputs.features,
            outer_fold=item.outer_fold,
            scored=item.scored_ids,
        )
        print(
            f"[replay] {item.setup} outer {item.outer_fold}: fitting VoI models on "
            f"{rows['patient_id'].nunique()} patients ...",
            flush=True,
        )
        voi = oof_voi(rows, folds, inputs.feature_columns, cfg)
        report = learnability(rows, folds, inputs.feature_columns, cfg, voi=voi)
        raw = (
            float(lam)
            if lambda_quantile is None
            else lambda_from_quantile(rows, voi, costs, lambda_quantile)
        )
        price = max(raw, 0.0)  # a negative price would pay for orders (sign-split VoI can be < 0)
        print(f"[replay] {item.setup} outer {item.outer_fold}: lambda {price:.6g}", flush=True)
        for row in report.to_dict("records"):
            checks.append(
                {
                    "setup": item.setup,
                    "outer_fold": item.outer_fold,
                    "lambda": price,
                    "lambda_raw": raw,
                    **row,
                }
            )
        return VoiPolicy(
            fit_voi_models(rows, inputs.feature_columns, cfg),
            costs=costs,
            lam=price,
            cooldown_rows=cfg.cooldown_rows,
            panels_config=panels,
            feature_columns=inputs.feature_columns,
        )

    return build


def reduce_policy_factory(
    inputs: VoiInputs,
    cfg: VoiPolicyConfig,
    *,
    costs: Mapping[str, float],
    drop_share: float,
    panels: Mapping[str, Any],
    folds: pd.Series,
    checks: list[dict[str, Any]],
) -> Callable[[ReplayModel], ReducePolicy]:
    """For each fold model of a setup: fit the VoI models on that fit's training draws (never its
    scored patients), set λ to the `drop_share` quantile of their out-of-fold VoI per cost
    (`lambda_for_drop_share`, unclipped), record the learnability check, λ and the share of
    training draws the strict rule drops at λ (`train_drop_share`; above q with ties), and return
    a fresh reduction policy (ADR-0012). The out-of-fold VoI is computed once and used for all."""

    def build(item: ReplayModel) -> ReducePolicy:
        rows = training_rows(
            inputs.targets[item.setup],
            inputs.features,
            outer_fold=item.outer_fold,
            scored=item.scored_ids,
        )
        print(
            f"[replay] {item.setup} outer {item.outer_fold}: fitting reduction models on "
            f"{rows['patient_id'].nunique()} patients ...",
            flush=True,
        )
        voi = oof_voi(rows, folds, inputs.feature_columns, cfg)
        report = learnability(rows, folds, inputs.feature_columns, cfg, voi=voi)
        lam = lambda_for_drop_share(rows, voi, costs, drop_share)
        dropped = train_drop_share(rows, voi, costs, lam)  # ties at λ drop too (strict keep)
        print(
            f"[replay] {item.setup} outer {item.outer_fold}: lambda {lam:.6g}, "
            f"training drop share {dropped:.3f} (q {drop_share})",
            flush=True,
        )
        for row in report.to_dict("records"):
            checks.append(
                {
                    "setup": item.setup,
                    "outer_fold": item.outer_fold,
                    "drop_share": drop_share,
                    "lambda": lam,  # never clipped (ADR-0012)
                    "train_drop_share": dropped,
                    **row,
                }
            )
        return ReducePolicy(
            fit_voi_models(rows, inputs.feature_columns, cfg),
            lam=lam,
            costs=costs,
            feature_columns=inputs.feature_columns,
            panels_config=panels,
        )

    return build


def band_policy_factory(
    source_dir: Path,
    setup: str,
    draw_rows: Collection[tuple[str, int]],
    drop_share: float,
    panels: Mapping[str, Any],
    checks: list[dict[str, Any]],
    side: str = "both",
    frozen_delta: float | None = None,
) -> Callable[[ReplayModel], BandSkipPolicy]:
    """BAND_SKIP per fit (M9-1, ADR-0014): δ from the fit's training side only. With
    `frozen_delta` (a final BAND replay, M9-2) a δ that differs from it by more than `ATOL` is
    refused (`RunRefusedError`) before the fit replays anything.

    The distances (`side`, `band_distance`) of the out-of-fold score from the fit's frozen
    threshold at the fit's training draw
    rows, from the source run's stored `<setup>/predictions.parquet` (`kind == 'oof'`; mix: the
    rows of the fit's outer fold, its inner CV over that fold's training side), as the threshold
    itself was tuned. `draw_rows` may hold every dev patient's draw rows; only the fit's
    `trained_ids` are read. δ, the training skip share and the counts go to `checks`."""
    stored = pd.read_parquet(Path(source_dir) / setup / "predictions.parquet")

    def build(item: ReplayModel) -> BandSkipPolicy:
        trained = set(item.trained_ids)
        mine = {key for key in draw_rows if key[0] in trained}
        distances = band_training_distances(
            stored,
            mine,
            item.threshold,
            outer_fold=item.outer_fold,
            trained_ids=trained,
            side=side,
        )
        delta = delta_for_skip_share(distances, drop_share)
        if frozen_delta is not None and not abs(delta - frozen_delta) <= ATOL:
            raise RunRefusedError(
                f"{item.setup}: band delta {delta!r} differs from the frozen delta "
                f"{frozen_delta!r} by more than {ATOL}"
            )
        skip = band_train_skip_share(distances, delta)
        print(
            f"[replay] {item.setup} outer {item.outer_fold}: band delta {delta:.6g} ({side}), "
            f"training skip share {skip:.3f}",
            flush=True,
        )
        checks.append(
            {
                "setup": item.setup,
                "outer_fold": item.outer_fold,
                "threshold": item.threshold,
                "drop_share": drop_share,
                "side": side,
                "delta": delta,
                "train_draw_rows": len(distances),
                "train_skip_share": skip,
                **({"frozen_delta": frozen_delta} if frozen_delta is not None else {}),
            }
        )
        return BandSkipPolicy(item.threshold, delta, panels, side=side)

    return build


def band_check(
    fits: list[dict[str, Any]], scores: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """`band_check.json`: δ per fit and the realised skip shares on the eval side per scored part
    (draw rows with no panel requested, and single draws), from the run's scores."""
    return {
        "fits": fits,
        "eval_skip_share": {k: v.get("skipped_draw_row_share") for k, v in scores.items()},
        "eval_skipped_draw_share": {k: v.get("skipped_draw_share") for k, v in scores.items()},
    }


def stable_policy_factory(
    inputs: VoiInputs,
    stable: pd.DataFrame,
    cfg: StabilityModelConfig,
    *,
    drop_share: float,
    panels: Mapping[str, Any],
    folds: pd.Series,
    fits: list[dict[str, Any]],
    band: Callable[[ReplayModel], BandSkipPolicy] | None = None,
) -> Callable[[ReplayModel], StablePolicy]:
    """STABLE per fit (M9-1 Tier 2, ADR-0014), or STABLE_BAND with `band` (a BAND_SKIP factory).

    For each fold model of a setup: the fit's training draws (`training_rows`: the setup's draw
    targets, mix only outer fold k's, never a scored patient) with their stability target
    (`stable`, every dev draw; a label), the out-of-fold P(stable) over the stored `folds`, one
    cut at the `drop_share` q across panels (`cut_for_skip_share`), the per-panel classifiers
    fitted on all the fit's training draws, and the eval-side P(stable) at the scored patients'
    as-recorded draws (evaluation only). Each fit's record goes to `fits`; `_eval`, `_models` and
    `_policy` are for the stability check and the saved models, never written as such."""

    def build(item: ReplayModel) -> StablePolicy:
        rows = training_rows(
            inputs.targets[item.setup],
            inputs.features,
            outer_fold=item.outer_fold,
            scored=item.scored_ids,
        )
        strangers = sorted(set(rows["patient_id"]) - set(item.trained_ids))
        if item.trained_ids and strangers:
            raise ValueError(
                f"training draws of patients the fit never trained on: {strangers[:3]}"
            )
        rows = stability_rows(rows, stable)
        print(
            f"[replay] {item.setup} outer {item.outer_fold}: fitting stability models on "
            f"{rows['patient_id'].nunique()} patients ...",
            flush=True,
        )
        p = oof_p_stable(rows, folds, inputs.feature_columns, cfg)
        cut = cut_for_skip_share(p, drop_share)
        skipped = stable_train_skip_share(p, cut)
        models = fit_stability_models(rows, inputs.feature_columns, cfg)
        print(
            f"[replay] {item.setup} outer {item.outer_fold}: cut {cut:.6g}, "
            f"training skip share {skipped:.3f} (q {drop_share})",
            flush=True,
        )
        scored = inputs.features[inputs.features["patient_id"].isin(set(item.scored_ids))]
        on_eval = scored.merge(stable, on=["patient_id", "t", "panel"], how="inner")
        p_eval = np.full(len(on_eval), np.nan)
        for panel, model in models.items():
            mask = (on_eval["panel"] == panel).to_numpy()
            if mask.any():
                p_eval[mask] = model.p_stable(on_eval.loc[mask, inputs.feature_columns])
        if band is None:
            policy = StablePolicy(
                models, cut=cut, feature_columns=inputs.feature_columns, panels_config=panels
            )
        else:
            banded = band(item)
            policy = StableBandPolicy(
                models,
                cut=cut,
                feature_columns=inputs.feature_columns,
                threshold=banded.threshold,
                delta=banded.delta,
                panels_config=panels,
                side=banded.side,
            )
        fits.append(
            {
                "setup": item.setup,
                "outer_fold": item.outer_fold,
                "drop_share": drop_share,
                "cut": cut,
                "train_draws": len(rows),
                "train_skip_share": skipped,
                "train_oof": measures_by_panel(rows.assign(p_stable=p), cfg.ici_lowess),
                "_eval": on_eval[["patient_id", "t", "panel", "stable"]].assign(p_stable=p_eval),
                "_models": models,
                "_policy": policy,
                "_real_of": replay_codes(item.scored_ids),
            }
        )
        return policy

    return build


def _part_of(setup: str, patients: pd.Series, hospital: pd.Series) -> pd.Series:
    """The `scores.json` part of each row: the setup, or `mix_<hospital>` (ADR-0004)."""
    if setup != "mix":
        return pd.Series(setup, index=patients.index)
    return "mix_" + patients.map(hospital).astype(str)


def stability_check(
    fits: list[dict[str, Any]],
    replay: Mapping[str, pd.DataFrame],
    scores: Mapping[str, Mapping[str, Any]],
    hospital: pd.Series,
    lowess_settings: Mapping[str, Any],
) -> dict[str, Any]:
    """`stability_check.json`: per fit the cut, training skip share and out-of-fold measures;
    per scored part and panel the eval-side measures (as-recorded draws of the scored patients)
    and the replay measures (the policy's P(stable) against stability with respect to the value
    the replay showed, `stable_replay`, next to the target's share, `stable_target`: the
    train/apply mismatch), and the realised skip shares of the replay. Reported whatever the
    replay shows. `replay`: setup -> `patient_id, hour, panel, p_stable, stable_replay,
    stable_target`; `hospital`: patient_id -> A or B."""
    out: dict[str, Any] = {
        "fits": [{k: v for k, v in f.items() if not k.startswith("_")} for f in fits],
        "eval": {},
        "replay": {},
    }
    evals = [f["_eval"].assign(_setup=f["setup"]) for f in fits if "_eval" in f]
    if evals:
        table = pd.concat(evals, ignore_index=True)
        parts = pd.concat(
            [
                _part_of(setup, group["patient_id"], hospital)
                for setup, group in table.groupby("_setup", sort=False)
            ]
        )
        table = table.assign(_part=parts.reindex(table.index))
        for part, group in table.groupby("_part", sort=True):
            out["eval"][str(part)] = measures_by_panel(group, lowess_settings)
    for setup, table in replay.items():
        table = table.assign(_part=_part_of(setup, table["patient_id"], hospital))
        for part, group in table.groupby("_part", sort=True):
            measured = measures_by_panel(
                group.assign(stable=group["stable_replay"]), lowess_settings
            )
            for panel, values in measured.items():
                mine = group.loc[group["panel"] == panel, "stable_target"]
                found = mine.dropna()  # None, never NaN, in the JSON when no target was found
                values["target_stable_share"] = float(found.mean()) if len(found) else None
            out["replay"][str(part)] = measured
    out["replay_skip_share"] = {k: v.get("skipped_draw_share") for k, v in scores.items()}
    out["replay_skip_row_share"] = {k: v.get("skipped_draw_row_share") for k, v in scores.items()}
    return out


def replay_stability(
    fits: list[dict[str, Any]],
    results: Mapping[str, ReplayResult],
    hours: pd.DataFrame,
    stable: pd.DataFrame,
    settings: Any,
    tol: Any,
) -> dict[str, pd.DataFrame]:
    """Per setup, every P(stable) the fits' policies computed in the replay, with the draw's
    stability against the value the replay showed and the target's (evaluation only: reads the
    cleaned record)."""
    out = {}
    for setup, result in results.items():
        # the policy logs per-replay codes (restarting at p000000 in every fold's replay): map
        # each fit's codes back to real ids before the fits are put together
        decided = [
            pd.DataFrame(
                f["_policy"].decided, columns=["patient_id", "hour", "panel", "p_stable"]
            ).assign(patient_id=lambda d, f=f: d["patient_id"].map(f["_real_of"]))
            for f in fits
            if f["setup"] == setup
        ]
        table = pd.concat(decided, ignore_index=True) if decided else pd.DataFrame()
        if table.empty:
            continue
        patients = set(table["patient_id"])
        record = clean(hours[hours["patient_id"].isin(patients)], settings.cleaning)
        table = table.astype({"hour": int})
        shown = replay_stable(table, result.requests, record, settings.panels, tol)
        target = table.merge(
            stable.rename(columns={"t": "hour"}), on=["patient_id", "hour", "panel"], how="left"
        )["stable"]
        out[setup] = table.assign(
            stable_replay=shown, stable_target=target.astype(float).to_numpy()
        )
    return out


def save_stability_models(fits: list[dict[str, Any]], folder: Path) -> dict[str, str]:
    """Write each fit's models as `<setup>/stability_<PANEL>.joblib` (mix:
    `mix/fold<k>/stability_<PANEL>.joblib`) under `folder`; returns relative path -> sha256."""
    saved = {}
    for fit in fits:
        sub = Path(fit["setup"])
        if fit["outer_fold"] is not None:
            sub = sub / f"fold{int(fit['outer_fold'])}"
        (folder / sub).mkdir(parents=True, exist_ok=True)
        models: Mapping[str, PanelStability] = fit["_models"]
        for panel, model in models.items():
            name = (sub / f"stability_{panel}.joblib").as_posix()
            joblib.dump(model, folder / name)
            saved[name] = sha256_file(folder / name)
    return saved


def check_final_replay(
    cfg: Mapping[str, Any],
    source_dir: Path,
    config_path: Path,
    *,
    dirty: bool,
    tag_check: TagCheck,
    untracked_check: UntrackedCheck,
    ancestor_check: AncestorCheck = tag_is_ancestor,
    unchanged_check: UnchangedCheck = file_unchanged,
) -> str | None:
    """Refuse a replay that must not touch the test parts. Returns the source run's tag for a
    final replay, None for a dev replay (whose source must not be a final run). A final replay
    with an addendum follows `check_addendum` instead of the NONE-only rule."""
    meta_path = source_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    final_source = meta.get("eval") == EVAL_PART
    if not cfg.get(FINAL_KEY):
        if final_source:
            raise RunRefusedError(
                f"{source_dir.name} is a final run; replaying it needs {FINAL_KEY}: true"
            )
        return None
    if not (final_source and source_dir.name.startswith(ID_PREFIX)):
        raise RunRefusedError(
            f"{FINAL_KEY} needs a final source run (eval {EVAL_PART!r}, id {ID_PREFIX}...); "
            f"{source_dir.name} is not one"
        )
    if ADDENDUM_KEY in cfg:
        return check_addendum(
            cfg,
            str(meta.get("tag")),
            config_path,
            dirty=dirty,
            untracked_check=untracked_check,
            ancestor_check=ancestor_check,
            unchanged_check=unchanged_check,
        )
    others = sorted(set(cfg["policies"]) - set(FINAL_POLICIES))
    if others:
        raise RunRefusedError(f"a final replay runs only {list(FINAL_POLICIES)}, not {others}")
    bad_ids = sorted(str(i) for i in cfg["policies"].values() if not str(i).startswith(ID_PREFIX))
    if bad_ids:
        raise RunRefusedError(f"final replay ids must start with {ID_PREFIX!r}: {bad_ids}")
    if dirty:
        raise RunRefusedError("the git tree is dirty; a final replay runs on a clean tree")
    tag = str(meta.get("tag"))
    if tag not in tag_check():
        raise RunRefusedError(f"HEAD does not carry the source run's tag {tag!r}")
    untracked = untracked_check([config_path])
    if untracked:
        raise RunRefusedError(
            f"untracked files {untracked}: every config and source file must be in the tagged "
            "commit"
        )
    return tag


def check_addendum(
    cfg: Mapping[str, Any],
    tag: str,
    config_path: Path,
    *,
    dirty: bool,
    untracked_check: UntrackedCheck,
    ancestor_check: AncestorCheck,
    unchanged_check: UnchangedCheck,
) -> str:
    """The rule of a pre-registered addendum (`ADDENDA`) on a final source run with tag `tag`:
    its plan and policies only, `final-` ids, only its pinned runs with their pinned config files
    and settings (`check_pinned_runs`), a clean tree, the tag an ancestor of HEAD, the plan
    tracked and unchanged in the working tree, every config and source file tracked; a BAND replay
    carries the frozen δ of every cross-hospital setup. Returns the tag."""
    name = cfg[ADDENDUM_KEY]
    if name not in ADDENDA:
        raise RunRefusedError(f"unknown addendum {name!r}; known: {sorted(ADDENDA)}")
    addendum = ADDENDA[name]
    if Path(cfg[ADDENDUM_PLAN_KEY]).as_posix() != addendum.plan:
        raise RunRefusedError(
            f"addendum {name!r} is pre-registered by {addendum.plan}, not {cfg[ADDENDUM_PLAN_KEY]}"
        )
    others = sorted(set(cfg["policies"]) - set(addendum.policies))
    if others:
        raise RunRefusedError(
            f"addendum {name!r} replays only {list(addendum.policies)}, not {others}"
        )
    bad_ids = sorted(str(i) for i in cfg["policies"].values() if not str(i).startswith(ID_PREFIX))
    if bad_ids:
        raise RunRefusedError(f"final replay ids must start with {ID_PREFIX!r}: {bad_ids}")
    check_pinned_runs(cfg, addendum, name, config_path)
    if BAND in cfg["policies"]:
        frozen = cfg["band"].get(FROZEN_DELTA_KEY) or {}
        if set(frozen) != set(CROSS_SETUPS):
            raise RunRefusedError(
                f"a final BAND replay needs band.{FROZEN_DELTA_KEY} for {list(CROSS_SETUPS)}"
            )
    if dirty:
        raise RunRefusedError("the git tree is dirty; a final replay runs on a clean tree")
    if not ancestor_check(tag):
        raise RunRefusedError(f"the source run's tag {tag!r} is not an ancestor of HEAD")
    if not unchanged_check(Path(addendum.plan)):
        raise RunRefusedError(
            f"the addendum plan {addendum.plan} must be tracked and unchanged in the working tree"
        )
    untracked = untracked_check([config_path])
    if untracked:
        raise RunRefusedError(
            f"untracked files {untracked}: every config and source file must be committed"
        )
    return tag


def check_pinned_runs(
    cfg: Mapping[str, Any], addendum: Addendum, name: str, config_path: Path
) -> None:
    """Refuse an addendum replay that is not exactly its pinned runs: every run id pinned, under
    its pinned policy, read from its pinned config file, with exactly its pinned settings blocks,
    on the pinned source run."""
    if str(cfg["source_run"]) != addendum.source_run:
        raise RunRefusedError(
            f"addendum {name!r} replays {addendum.source_run}, not {cfg['source_run']}"
        )
    for policy, run_id in cfg["policies"].items():
        pinned = addendum.runs.get(str(run_id))
        if pinned is None or pinned.policy != policy:
            raise RunRefusedError(
                f"{policy}: {run_id} is not a pinned run of addendum {name!r} "
                f"({ {i: r.policy for i, r in addendum.runs.items()} })"
            )
        if Path(config_path).resolve() != Path(pinned.config).resolve():
            raise RunRefusedError(f"{run_id} is pinned to {pinned.config}, not {config_path}")
        settings = {k: cfg[k] for k in SETTINGS_BLOCKS if k in cfg}
        if settings != pinned.blocks:
            raise RunRefusedError(
                f"{run_id}: settings {settings} differ from the pinned {dict(pinned.blocks)}"
            )


def load_final_replay_data(
    source_cfg: Mapping[str, Any],
) -> tuple[run_experiment.DevData, dict[str, list[Any]]]:
    """The final replay's data: the dev tables (training side, dev only) plus the test patients'
    tables and hours, unlocked here, and the final plans per setup (refit on dev, scored on
    test). Raises if a plan would refit on a non-dev patient."""
    split = load_project_split(part="all", final_eval=True)
    test_ids = split.loc[split["split"] == "test", "patient_id"]
    test_hours = load_patient_hours(["A", "B"], test_ids, final_eval=True)
    test_hours = test_hours.sort_values(KEYS, kind="stable").reset_index(drop=True)
    dev = run_experiment.load_dev_tables(source_cfg)
    tables, _ = with_test(dev, test_hours)
    combined = run_experiment.DevData(
        tables=tables,
        hours=pd.concat([dev.hours, test_hours], ignore_index=True),
        split=split,
        cache=dev.cache,
        cache_dir=dev.cache_dir,
        settings=dev.settings,
    )
    dev_ids = set(split.loc[split["split"] == "dev", "patient_id"])
    plans = {}
    for setup in source_cfg["split"]["setups"]:
        plans[setup] = final_plans(split, setup)
        if any(not set(p.refit) <= dev_ids for p in plans[setup]):
            raise ValueError(f"{setup}: a final replay model would be fitted outside the dev part")
    return combined, plans


def main(
    argv: list[str] | None = None,
    *,
    root: Path = Path("."),
    git_check: GitCheck = git_state,
    tag_check: TagCheck = head_tags,
    untracked_check: UntrackedCheck = untracked_files,
    ancestor_check: AncestorCheck = tag_is_ancestor,
    unchanged_check: UnchangedCheck = file_unchanged,
) -> int:
    """Replay, score, check and log. The keyword arguments exist for tests only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (-dirty)")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    root = Path(root)

    # 1. Refuse runs that must not start, before any computation.
    cfg = load_replay_config(args.config)
    known = sorted({*POLICIES, VOI, REDUCE, RANDOM_DROP, BAND, STABLE, STABLE_BAND})
    unknown = sorted(set(cfg["policies"]) - set(known))
    if unknown:
        raise RunRefusedError(f"unknown policies {unknown}; known: {known}")
    voi_cfg = None
    if VOI in cfg["policies"]:
        voi_cfg = load_voi_policy_config(load_yaml(Path(cfg["voi"]["policy_config"])))
        costs = load_voi_config(load_yaml(Path(cfg["voi"]["targets_config"]))).costs
    reduce_cfg = None
    if REDUCE in cfg["policies"]:  # RANDOM_DROP alone needs only drop_share and seed
        draws = load_voi_config(load_yaml(Path(cfg["reduce"]["targets_config"])))
        if draws.decisions != "draws":
            raise RunRefusedError(
                f"{cfg['reduce']['targets_config']}: the reduction policies need draw targets "
                "(decisions: draws)"
            )
        reduce_cfg = reduce_models_config(cfg["reduce"])
    stable_names = [name for name in (STABLE, STABLE_BAND) if name in cfg["policies"]]
    if stable_names:
        stable_targets = load_voi_config(load_yaml(Path(cfg["stable"]["targets_config"])))
        if stable_targets.decisions != "draws":
            raise RunRefusedError(
                f"{cfg['stable']['targets_config']}: the stability models need draw targets "
                "(decisions: draws)"
            )
        stability_raw = load_yaml(STABILITY_CONFIG)
        tolerances = load_stability_tolerances(stability_raw["stable"])
        stability_cfg = load_stability_model_config(stability_raw["model"])
    if "AS_RECORDED" in cfg["policies"] and "ALL" not in cfg["policies"]:
        raise RunRefusedError("the M5 check compares AS_RECORDED with ALL; run both")
    log_path = root / LOG_PATH
    ids = {name: str(run_id) for name, run_id in cfg["policies"].items()}
    logged = sorted(set(ids.values()) & logged_ids(log_path))
    if logged:
        raise RunRefusedError(f"ids {logged} are already in {log_path}; never reuse an id")
    for run_id in ids.values():
        if (root / RUNS_DIR / run_id).exists():
            raise RunRefusedError(f"{root / RUNS_DIR / run_id} exists; never overwritten")
        if cfg.get(FINAL_KEY):
            refuse_partial(root / RUNS_DIR / run_id)
    source_dir = root / RUNS_DIR / str(cfg["source_run"])
    if not source_dir.is_dir():
        raise RunRefusedError(f"source run {source_dir} not found")
    if str(cfg["source_run"]) not in logged_ids(log_path):
        raise RunRefusedError(f"source run {cfg['source_run']!r} is not in {log_path}")
    sha, dirty = git_check()
    tag = check_final_replay(
        cfg,
        source_dir,
        Path(args.config),
        dirty=dirty,
        tag_check=tag_check,
        untracked_check=untracked_check,
        ancestor_check=ancestor_check,
        unchanged_check=unchanged_check,
    )
    final = tag is not None
    if dirty and not args.allow_dirty:
        raise RunRefusedError("the git tree is dirty; commit first or pass --allow-dirty")
    sha = f"{sha}-dirty" if dirty else sha

    # 2. Dev patients (plus the test parts for a final replay) and the source run's models,
    #    refitted once per setup.
    source_cfg, _ = load_run(source_dir)
    if final:
        dev, final_plans_by_setup = load_final_replay_data(source_cfg)
    else:
        dev = run_experiment.load_dev_tables(source_cfg)
    panels = dev.settings.panels
    voi_inputs = reduce_inputs = None
    voi_checks: list[dict[str, Any]] = []
    reduce_checks: list[dict[str, Any]] = []
    # per policy, so BAND and STABLE_BAND in one config never mix their fits
    band_checks: dict[str, list[dict[str, Any]]] = {BAND: [], STABLE_BAND: []}
    stable_fits: dict[str, list[dict[str, Any]]] = {name: [] for name in stable_names}
    draw_rows: set[tuple[str, int]] = set()
    if {BAND, STABLE_BAND} & set(cfg["policies"]):  # every dev draw row; each fit reads its own
        draw_rows = set(drawn_panels(clean(dev.hours, dev.settings.cleaning), panels))
    stable_inputs = stable_table = None
    if stable_names:  # the target of every dev draw (a label); each fit reads its training side's
        stable_inputs = load_voi_inputs(Path(cfg["stable"]["targets_config"]), source_dir, dev)
        stable_table = stable_draws(clean(dev.hours, dev.settings.cleaning), panels, tolerances)
    if voi_cfg is not None:
        voi_inputs = load_voi_inputs(Path(cfg["voi"]["targets_config"]), source_dir, dev)
    if REDUCE in cfg["policies"]:
        reduce_inputs = load_voi_inputs(Path(cfg["reduce"]["targets_config"]), source_dir, dev)
    results: dict[str, dict[str, ReplayResult]] = {name: {} for name in ids}
    seconds: dict[str, float] = dict.fromkeys(ids, 0.0)
    for setup in source_cfg["split"]["setups"]:
        print(f"[replay] {setup}: refitting the source run's models ...", flush=True)
        models = replay_models(
            source_dir, setup, dev=dev, plans=final_plans_by_setup[setup] if final else None
        )
        for name in ids:
            print(f"[replay] {setup}: {name} ...", flush=True)
            t0 = time.perf_counter()
            if name == VOI:
                assert voi_cfg is not None and voi_inputs is not None
                policy: Any = voi_policy_factory(
                    voi_inputs,
                    voi_cfg,
                    costs=costs,
                    lam=cfg["voi"].get("lambda"),
                    lambda_quantile=cfg["voi"].get("lambda_quantile"),
                    panels=panels,
                    folds=dev.split.set_index("patient_id")["fold"],
                    checks=voi_checks,
                )
            elif name == REDUCE:
                assert reduce_cfg is not None and reduce_inputs is not None
                policy = reduce_policy_factory(
                    reduce_inputs,
                    reduce_cfg,
                    costs=draws.costs,
                    drop_share=float(cfg["reduce"]["drop_share"]),
                    panels=panels,
                    folds=dev.split.set_index("patient_id")["fold"],
                    checks=reduce_checks,
                )
            elif name == RANDOM_DROP:
                block = cfg["reduce"]
                policy = RandomDropPolicy(float(block["drop_share"]), int(block["seed"]), panels)
            elif name == BAND:
                frozen = cfg["band"].get(FROZEN_DELTA_KEY, {}).get(setup)
                policy = band_policy_factory(
                    source_dir,
                    setup,
                    draw_rows,
                    float(cfg["band"]["drop_share"]),
                    panels,
                    band_checks[BAND],
                    side=band_side(cfg["band"]),
                    frozen_delta=None if frozen is None else float(frozen),
                )
            elif name in (STABLE, STABLE_BAND):
                assert stable_inputs is not None and stable_table is not None
                band_factory = None
                if name == STABLE_BAND:
                    band_factory = band_policy_factory(
                        source_dir,
                        setup,
                        draw_rows,
                        float(cfg["band"]["drop_share"]),
                        panels,
                        band_checks[STABLE_BAND],
                        side=band_side(cfg["band"]),
                    )
                policy = stable_policy_factory(
                    stable_inputs,
                    stable_table,
                    stability_cfg,
                    drop_share=float(cfg["stable"]["drop_share"]),
                    panels=panels,
                    folds=dev.split.set_index("patient_id")["fold"],
                    fits=stable_fits[name],
                    band=band_factory,
                )
            else:
                policy = POLICIES[name](panels)
            results[name][setup] = replay_setup(source_dir, setup, policy, dev=dev, models=models)
            seconds[name] += time.perf_counter() - t0

    # 3. Score and write each policy's run folder as <id>.partial.
    safety = load_skip_safety() if set(ids) & set(ONE_ROW) else None
    scores = {
        name: {
            key: value
            for s, r in by_setup.items()
            for key, value in score_replay(r, s, dev, safety if name in ONE_ROW else None).items()
        }
        for name, by_setup in results.items()
    }
    eval_config = load_yaml(EVAL_CONFIG)
    today = date.today().isoformat()
    partials = {}
    for name, run_id in ids.items():
        partial = root / RUNS_DIR / f"{run_id}.partial"
        if partial.exists():
            shutil.rmtree(partial)  # left by a crashed or refused run of the same id
        partial.mkdir(parents=True)
        (partial / "config.yaml").write_text(
            Path(args.config).read_text(encoding="utf-8"), encoding="utf-8"
        )
        for setup, result in results[name].items():
            (partial / setup).mkdir()
            result.predictions.to_parquet(partial / setup / "predictions.parquet", index=False)
            result.requests.to_parquet(partial / setup / "requests.parquet", index=False)
        _write_json(partial / "scores.json", scores[name])
        if name == VOI:
            _write_json(partial / "voi_check.json", voi_checks)
        if name == REDUCE:
            _write_json(partial / "voi_check.json", reduce_checks)
        if name in (BAND, STABLE_BAND):
            _write_json(partial / "band_check.json", band_check(band_checks[name], scores[name]))
        stability_models: dict[str, str] = {}
        if name in stable_fits:
            fits = stable_fits[name]
            replayed = replay_stability(
                fits, results[name], dev.hours, stable_table, dev.settings, tolerances
            )
            hospital = dev.split.set_index("patient_id")["hospital"]
            _write_json(
                partial / "stability_check.json",
                stability_check(fits, replayed, scores[name], hospital, stability_cfg.ici_lowess),
            )
            stability_models = save_stability_models(fits, partial)
        _write_json(
            partial / "meta.json",
            {
                "id": run_id,
                "policy": name,
                "source_run": cfg["source_run"],
                "eval": EVAL_PART if final else "dev",
                **({"tag": tag} if final else {}),
                **{k: cfg[k] for k in (ADDENDUM_KEY, ADDENDUM_PLAN_KEY) if k in cfg},
                "sha": sha,
                "dirty": dirty,
                "date": today,
                "command": " ".join([Path(sys.argv[0]).name, *(argv or sys.argv[1:])]),
                "scorer_sha256": scorer_sha256(Path(eval_config["scorer"]["path"])),
                "versions": run_experiment.versions(),
                "replay_seconds": round(seconds[name], 1),
                **({"voi": dict(cfg["voi"])} if name == VOI else {}),
                **({"reduce": dict(cfg["reduce"])} if name in (REDUCE, RANDOM_DROP) else {}),
                **({"band": dict(cfg["band"])} if name in (BAND, STABLE_BAND) else {}),
                **({"stable": dict(cfg["stable"])} if name in stable_fits else {}),
                **({"stability_models": stability_models} if name in stable_fits else {}),
                "wall_seconds": round(time.perf_counter() - started, 1),
            },
        )
        partials[name] = partial
    print(json.dumps(scores, indent=1))
    stable_rows = [
        {k: v for k, v in f.items() if not k.startswith("_") and k != "train_oof"}
        for fits in stable_fits.values()
        for f in fits
    ]
    for checks in (voi_checks, reduce_checks, *band_checks.values(), stable_rows):
        if checks:
            print(pd.DataFrame(checks).to_string(index=False))

    # 4. The hard M5 check and the draw-reveal check (ADR-0012): on failure, no LOG row and the
    #    folders stay .partial.
    failures = m5_check(results, scores, source_dir) + draw_reveal_check(results, panels)
    if failures:
        for failure in failures:
            print(f"M5 check failed: {failure}", file=sys.stderr)
        return 1

    # 5. Finished folders, then one LOG row each.
    rows = {
        name: replay_log_row(
            run_id,
            date=today,
            sha=sha,
            config_path=Path(args.config).as_posix(),
            scores=scores[name],
            note=cfg["note"],
            source_run=str(cfg["source_run"]),
            eval_part=EVAL_PART if final else "dev",
        )
        for name, run_id in ids.items()
    }
    for name, run_id in ids.items():
        partials[name].rename(root / RUNS_DIR / run_id)
    pending = dict(ids)
    try:
        for name in ids:
            append_log_row(log_path, rows[name])
            pending.pop(name)
            print(rows[name])
    except BaseException:
        for run_id in pending.values():  # an id is in the LOG only when its folder is complete
            (root / RUNS_DIR / run_id).rename(root / RUNS_DIR / f"{run_id}.partial")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
