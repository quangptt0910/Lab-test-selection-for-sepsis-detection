"""STABLE and STABLE_BAND in the replay CLI (M9-1 Tier 2, ADR-0014): the `stable` block, the
per-fit factory, the stability check and the configs. Hand-built tables only; the end-to-end test
runs on the toy project of the runner tests (no real patient data) and is slow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_run_policies import _item, _log, _run, _runs, _source
from test_runner import shared, toy  # noqa: F401  (pytest fixtures)

import sepsis.replay.run_policies as cli
from sepsis.config import load_yaml
from sepsis.data.panels import PANEL_NAMES, PANELS_CONFIG
from sepsis.eval.run_experiment import logged_ids
from sepsis.replay.reduce import BandSkipPolicy, StableBandPolicy, StablePolicy
from sepsis.replay.stability_fit import load_stability_model_config

PANELS = load_yaml(PANELS_CONFIG)
MODEL_CFG = load_stability_model_config(load_yaml(Path("configs/stability.yaml"))["model"])


def _config(policies: dict | None = None, **blocks) -> dict:
    return {
        "source_run": "b2-001",
        "policies": policies or {"STABLE": "r-stab-t"},
        "stable": {"targets_config": "configs/voi_draws.yaml", "drop_share": 0.5},
        "note": "",
        **blocks,
    }


# --- The config -----------------------------------------------------------------------------------


def test_a_stable_config_is_accepted() -> None:
    cfg = cli.check_replay_config(_config(), Path("x.yaml"))
    assert cfg["stable"]["drop_share"] == 0.5


@pytest.mark.parametrize("q", [0, 1, 0.0, 1.0, -0.1, 1.5, True, "0.5", None])
def test_a_stable_share_outside_zero_to_one_is_refused(q) -> None:
    body = _config()
    body["stable"]["drop_share"] = q
    with pytest.raises(ValueError, match="stable.drop_share"):
        cli.check_replay_config(body, Path("x.yaml"))


def test_the_stable_block_comes_exactly_with_stable_or_stable_band() -> None:
    with pytest.raises(ValueError, match="stable"):  # a stable block without its policy
        cli.check_replay_config(_config({"KEEP_ALL": "r-k"}), Path("x.yaml"))
    body = _config()
    del body["stable"]
    with pytest.raises(ValueError, match="stable"):  # STABLE without its block
        cli.check_replay_config(body, Path("x.yaml"))
    body = _config()
    body["stable"]["seed"] = 3  # an unknown key
    with pytest.raises(ValueError, match="stable"):
        cli.check_replay_config(body, Path("x.yaml"))


def test_stable_band_needs_both_the_stable_and_the_band_block() -> None:
    ids = {"STABLE_BAND": "r-sb-t"}
    band = {"drop_share": 0.5, "side": "low"}
    assert cli.check_replay_config(_config(ids, band=band), Path("x.yaml"))
    with pytest.raises(ValueError, match="band"):
        cli.check_replay_config(_config(ids), Path("x.yaml"))
    with pytest.raises(ValueError, match="band.side"):
        cli.check_replay_config(_config(ids, band={"drop_share": 0.5, "side": "up"}), Path("x"))
    with pytest.raises(ValueError, match="band"):  # STABLE alone takes no band block
        cli.check_replay_config(_config(band=band), Path("x.yaml"))


@pytest.mark.parametrize(
    ("name", "q", "run_id"),
    [("025", 0.25, "r-stab-001"), ("050", 0.5, "r-stab-002"), ("075", 0.75, "r-stab-003")],
)
def test_the_three_stable_configs_load(name, q, run_id) -> None:
    cfg = cli.load_replay_config(Path(f"configs/replay_stable_{name}.yaml"))
    assert cfg["policies"] == {"STABLE": run_id} and cfg["source_run"] == "b2-001"
    assert cfg["stable"] == {"targets_config": "configs/voi_draws.yaml", "drop_share": q}
    assert set(cfg) == {"source_run", "policies", "stable", "note"}


def test_the_stable_band_config_loads_with_the_low_band() -> None:
    cfg = cli.load_replay_config(Path("configs/replay_stable_band_050.yaml"))
    assert cfg["policies"] == {"STABLE_BAND": "r-stab-004"} and cfg["source_run"] == "b2-001"
    assert cfg["stable"] == {"targets_config": "configs/voi_draws.yaml", "drop_share": 0.5}
    assert cfg["band"] == {"drop_share": 0.5, "side": "low"}


def test_the_stable_policies_are_one_row_reduction_policies() -> None:
    assert {"STABLE", "STABLE_BAND"} <= set(cli.ONE_ROW)


# --- The per-fit factory --------------------------------------------------------------------------


def _inputs(setup: str, patients: list[str], outer: list[int | None]):
    from sepsis.labels.build_voi_features import VoiInputs

    targets = pd.DataFrame(
        [
            {"setup": setup, "outer_fold": k, "patient_id": pid, "t": t, "panel": panel}
            for k in outer
            for pid in patients
            for t in (1, 3)
            for panel in PANEL_NAMES
        ]
    )
    targets["outer_fold"] = targets["outer_fold"].astype("Int64")
    everyone = [*patients, "B_9"]  # B_9: an eval patient, with feature rows but no target
    features = pd.DataFrame(
        [
            {"patient_id": pid, "t": t, "panel": panel, "f": float(i)}
            for i, pid in enumerate(everyone)
            for t in (1, 3)
            for panel in PANEL_NAMES
        ]
    )
    return VoiInputs({setup: targets}, features, ["f"], Path("."), Path("."))


def _stable_table(inputs) -> pd.DataFrame:
    keys = inputs.features[["patient_id", "t", "panel"]]
    return keys.assign(stable=keys["t"] == 3)


def _stub_oof(monkeypatch, p_of_row) -> list[pd.DataFrame]:
    seen: list[pd.DataFrame] = []

    def oof(rows, folds, columns, cfg):
        seen.append(rows.copy())
        return rows.apply(p_of_row, axis=1).to_numpy(dtype=float)

    monkeypatch.setattr(cli, "oof_p_stable", oof)
    return seen


def test_the_stable_factory_sets_one_cut_per_fit_and_skips_at_most_q(monkeypatch) -> None:
    # 2 patients x 2 rows x 7 panels = 28 training draws; out-of-fold P(stable) 0.9 at t = 3 (14
    # draws), 0.2 at t = 1 (14). q 0.25: the smallest p with >= 75% at or below it is 0.9, so
    # nothing is above it: skip share 0 <= q (ties keep).
    _stub_oof(monkeypatch, lambda r: 0.9 if r["t"] == 3 else 0.2)
    inputs = _inputs("A_to_B", ["A_1", "A_2"], [None])
    fits: list[dict] = []
    build = cli.stable_policy_factory(
        inputs,
        _stable_table(inputs),
        MODEL_CFG,
        drop_share=0.25,
        panels=PANELS,
        folds=pd.Series({"A_1": 0, "A_2": 1}),
        fits=fits,
    )
    policy = build(_item("A_to_B", None, ("B_9",)))
    assert isinstance(policy, StablePolicy) and not isinstance(policy, StableBandPolicy)
    assert policy.cut == pytest.approx(0.9)
    assert fits[0]["cut"] == pytest.approx(0.9) and fits[0]["train_skip_share"] == 0.0
    assert fits[0]["train_draws"] == 28 and fits[0]["drop_share"] == 0.25
    # q 0.5: the 0.5 inverted-cdf quantile is 0.2; the 14 at 0.9 are skipped: share 0.5.
    build = cli.stable_policy_factory(
        inputs,
        _stable_table(inputs),
        MODEL_CFG,
        drop_share=0.5,
        panels=PANELS,
        folds=pd.Series({"A_1": 0, "A_2": 1}),
        fits=fits,
    )
    assert build(_item("A_to_B", None, ("B_9",))).cut == pytest.approx(0.2)
    assert fits[1]["train_skip_share"] == pytest.approx(0.5)


def test_the_stable_factory_fits_mix_fold_k_on_its_own_rows_only(monkeypatch) -> None:
    seen = _stub_oof(monkeypatch, lambda r: 0.5)
    from sepsis.labels.build_voi_features import VoiInputs

    mine = _inputs("mix", ["A_1", "B_2"], [0])
    # fold 1's rows (patient A_3) must never reach fold 0's fit
    other = _inputs("mix", ["A_3"], [1])
    inputs = VoiInputs(
        {"mix": pd.concat([mine.targets["mix"], other.targets["mix"]], ignore_index=True)},
        pd.concat(
            [mine.features, other.features[other.features["patient_id"] == "A_3"]],
            ignore_index=True,
        ),
        ["f"],
        Path("."),
        Path("."),
    )
    build = cli.stable_policy_factory(
        inputs,
        _stable_table(inputs),
        MODEL_CFG,
        drop_share=0.5,
        panels=PANELS,
        folds=pd.Series({"A_1": 0, "B_2": 1, "A_3": 2}),
        fits=[],
    )
    build(_item("mix", 0, ("B_9",)))
    assert set(seen[0]["patient_id"]) == {"A_1", "B_2"}


def test_the_stable_factory_never_trains_on_the_patients_it_replays(monkeypatch) -> None:
    seen = _stub_oof(monkeypatch, lambda r: 0.5)
    inputs = _inputs("A_to_B", ["A_1", "B_9"], [None])
    build = cli.stable_policy_factory(
        inputs,
        _stable_table(inputs),
        MODEL_CFG,
        drop_share=0.5,
        panels=PANELS,
        folds=pd.Series({"A_1": 0, "B_9": 1}),
        fits=[],
    )
    with pytest.raises(ValueError, match="scored patients"):
        build(_item("A_to_B", None, ("B_9",)))
    assert not seen


def test_the_stable_factory_measures_the_eval_side_on_its_scored_patients(monkeypatch) -> None:
    _stub_oof(monkeypatch, lambda r: 0.5)
    inputs = _inputs("A_to_B", ["A_1", "A_2"], [None])
    fits: list[dict] = []
    build = cli.stable_policy_factory(
        inputs,
        _stable_table(inputs),
        MODEL_CFG,
        drop_share=0.5,
        panels=PANELS,
        folds=pd.Series({"A_1": 0, "A_2": 1}),
        fits=fits,
    )
    build(_item("A_to_B", None, ("B_9",)))
    fit = fits[0]
    assert set(fit["train_oof"]) == set(PANEL_NAMES)
    assert fit["train_oof"]["CBC"]["draws"] == 4 and fit["train_oof"]["CBC"]["base_rate"] == 0.5
    eval_table = fit["_eval"]
    assert set(eval_table["patient_id"]) == {"B_9"} and len(eval_table) == 2 * len(PANEL_NAMES)
    assert set(fit["_models"]) == set(PANEL_NAMES)


def test_the_stable_band_factory_takes_its_band_from_the_band_factory(monkeypatch) -> None:
    _stub_oof(monkeypatch, lambda r: 0.5)
    inputs = _inputs("A_to_B", ["A_1", "A_2"], [None])

    def band(item):
        return BandSkipPolicy(item.threshold, 0.3, PANELS, side="low")

    build = cli.stable_policy_factory(
        inputs,
        _stable_table(inputs),
        MODEL_CFG,
        drop_share=0.5,
        panels=PANELS,
        folds=pd.Series({"A_1": 0, "A_2": 1}),
        fits=[],
        band=band,
    )
    policy = build(_item("A_to_B", None, ("B_9",)))
    assert isinstance(policy, StableBandPolicy)
    assert policy.band.delta == 0.3 and policy.band.side == "low"


# --- The stability check --------------------------------------------------------------------------


def test_the_stability_check_reports_fits_eval_and_replay_parts_per_panel() -> None:
    fits = [
        {
            "setup": "A_to_B",
            "outer_fold": None,
            "cut": 0.5,
            "train_skip_share": 0.4,
            "train_oof": {},
            "_eval": pd.DataFrame(
                {
                    "patient_id": ["B_1", "B_1"],
                    "t": [1, 3],
                    "panel": ["CBC", "CBC"],
                    "stable": [False, True],
                    "p_stable": [0.2, 0.8],
                }
            ),
            "_models": {},
        }
    ]
    replay = {
        "A_to_B": pd.DataFrame(
            {
                "patient_id": ["B_1", "B_1"],
                "hour": [1, 3],
                "panel": ["CBC", "CBC"],
                "p_stable": [0.2, 0.8],
                "stable_replay": [False, False],
                "stable_target": [False, True],
            }
        )
    }
    scores = {"A_to_B": {"skipped_draw_share": 0.3, "skipped_draw_row_share": 0.25}}
    lowess = MODEL_CFG.ici_lowess
    check = cli.stability_check(fits, replay, scores, pd.Series({"B_1": "B"}), lowess)
    assert check["fits"] == [
        {
            "setup": "A_to_B",
            "outer_fold": None,
            "cut": 0.5,
            "train_skip_share": 0.4,
            "train_oof": {},
        }
    ]
    cbc = check["eval"]["A_to_B"]["CBC"]
    assert cbc["draws"] == 2 and cbc["base_rate"] == 0.5 and cbc["auroc"] == 1.0
    assert cbc["brier"] == pytest.approx((0.2**2 + 0.2**2) / 2)
    rep = check["replay"]["A_to_B"]["CBC"]
    assert rep["draws"] == 2 and rep["base_rate"] == 0.0  # against the shown value
    assert rep["target_stable_share"] == 0.5  # against the previous recorded value
    assert check["replay_skip_share"] == {"A_to_B": 0.3}
    assert check["replay_skip_row_share"] == {"A_to_B": 0.25}


def test_the_stability_check_splits_mix_by_hospital() -> None:
    table = pd.DataFrame(
        {
            "patient_id": ["A_1", "B_2"],
            "t": [1, 1],
            "panel": ["CBC", "CBC"],
            "stable": [True, False],
            "p_stable": [0.7, 0.4],
        }
    )
    fits = [{"setup": "mix", "outer_fold": 0, "_eval": table, "_models": {}}]
    hospital = pd.Series({"A_1": "A", "B_2": "B"})
    check = cli.stability_check(fits, {}, {}, hospital, MODEL_CFG.ici_lowess)
    assert set(check["eval"]) == {"mix_A", "mix_B"}
    assert check["eval"]["mix_A"]["CBC"]["base_rate"] == 1.0
    assert check["eval"]["mix_B"]["CBC"]["base_rate"] == 0.0


def test_the_stable_configs_name_no_voi_or_reduce_parts() -> None:
    for name in ("025", "050", "075"):
        body = yaml.safe_load(
            Path(f"configs/replay_stable_{name}.yaml").read_text(encoding="utf-8")
        )
        assert set(body) == {"source_run", "policies", "stable", "note"}


# --- End to end on the toy project (no real patient data) -----------------------------------------


@pytest.mark.slow
def test_stable_and_stable_band_replay_log_and_save_their_models(toy, monkeypatch) -> None:  # noqa: F811
    from test_run_policies import CLEAN

    import sepsis.labels.build_voi as targets_cli
    import sepsis.labels.build_voi_features as features_cli

    source = _source(toy, ["A_to_B", "mix"])
    targets = toy["root"] / "voi_draws.yaml"
    body = yaml.safe_load(Path("configs/voi_draws.yaml").read_text(encoding="utf-8"))
    targets.write_text(yaml.safe_dump(body | {"source_run": source, "chunk_patients": 7}))
    for module in (targets_cli, features_cli):
        assert module.main([str(targets)], root=toy["root"], git_check=CLEAN) == 0
    small = {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 2}
    monkeypatch.setattr(
        cli,
        "load_stability_model_config",
        lambda raw: MODEL_CFG.__class__(small, MODEL_CFG.seed, MODEL_CFG.ici_lowess),
    )
    path = toy["root"] / "replay_stab.yaml"
    ids = {"STABLE": "r-stab-t", "STABLE_BAND": "r-sb-t"}
    body = {
        "source_run": source,
        "policies": ids,
        "stable": {"targets_config": str(targets), "drop_share": 0.5},
        "band": {"drop_share": 0.5, "side": "low"},
        "note": "",
    }
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    assert _run(toy, path) == 0
    assert set(ids.values()) <= logged_ids(_log(toy))
    for run_id in ids.values():
        folder = _runs(toy) / run_id
        check = json.loads((folder / "stability_check.json").read_text(encoding="utf-8"))
        assert {(f["setup"], f["outer_fold"]) for f in check["fits"]} >= {("A_to_B", None)}
        assert all(0 <= f["train_skip_share"] <= 0.5 for f in check["fits"])
        assert set(check["eval"]) == {"A_to_B", "mix_A", "mix_B"}
        # the policies log per-replay codes; mapped back to real ids, every part is measured
        # and the target is found for the replayed draws (all NaN if the codes leaked through)
        assert set(check["replay"]) == {"A_to_B", "mix_A", "mix_B"}
        shares = [
            v["target_stable_share"] for part in check["replay"].values() for v in part.values()
        ]
        assert any(x is not None and np.isfinite(x) for x in shares)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        saved = meta["stability_models"]
        assert "A_to_B/stability_CBC.joblib" in saved
        assert "mix/fold0/stability_CBC.joblib" in saved
        for name, digest in saved.items():
            assert (folder / name).exists() and len(digest) == 64
    assert (_runs(toy) / "r-sb-t" / "band_check.json").exists()
    assert np.isfinite(
        json.loads((_runs(toy) / "r-stab-t" / "stability_check.json").read_text())["fits"][0]["cut"]
    )
