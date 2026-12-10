"""STABLE and STABLE_BAND (M9-1 Tier 2, ADR-0014): skip a draw the model calls stable.

STABLE skips each drawn panel P on its own iff P_P(stable | x_t) > cut (strict, ties kept), x_t the
Step's feature row. STABLE_BAND skips it only if it is that stable AND its row is outside the band
of BAND_SKIP. Both see the draws only through `bind` (panel sets, never values). Hand-built steps.
"""

import numpy as np
import pandas as pd
import pytest
from test_replay_band import IDS, _scored
from test_replay_engine import PANELS
from test_replay_reduce import _draws, _step

from sepsis.action.policy import Step
from sepsis.data.columns import LABS
from sepsis.data.panels import PANEL_NAMES
from sepsis.replay.reduce import (
    REDUCTION_POLICIES,
    BandSkipPolicy,
    StableBandPolicy,
    StablePolicy,
)

COLUMNS = ["s_" + p for p in PANEL_NAMES]


class FixedStability:
    """Stub panel model: P(stable) is a fixed feature column."""

    def __init__(self, column: str) -> None:
        self.column = column

    def p_stable(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.column].to_numpy(dtype=float)


MODELS = {p: FixedStability("s_" + p) for p in PANEL_NAMES}


def _features(n: int, **per_panel: list[float]) -> dict[str, list[float]]:
    return {c: per_panel.get(c[2:], [0.0] * n) for c in COLUMNS}


def _stable(cut: float = 0.5) -> StablePolicy:
    return StablePolicy(MODELS, cut=cut, feature_columns=COLUMNS, panels_config=PANELS)


def test_stable_skips_each_drawn_panel_whose_p_stable_is_above_the_cut() -> None:
    policy = _stable(0.5)
    policy.bind(_draws({(pid, 3): ["Lactate", "WBC"] for pid in IDS[:3]}))
    # p000000: LACTATE 0.9 (skip), CBC 0.1 (keep); p000001: both 0.5 (ties kept);
    # p000002: both above (all skipped, so not in the answer).
    feats = _features(3, LACTATE=[0.9, 0.5, 0.8], CBC=[0.1, 0.5, 0.7])
    step = _step(3, IDS[:3], feats)
    assert policy.decide(step) == {
        "p000000": frozenset({"CBC"}),
        "p000001": frozenset({"LACTATE", "CBC"}),
    }


def test_stable_decides_only_at_draw_rows_and_only_drawn_panels() -> None:
    policy = _stable(0.5)
    policy.bind(_draws({("p000000", 3): ["Creatinine"]}))
    feats = _features(1, CHEM=[0.1], LACTATE=[0.0])
    assert policy.decide(_step(2, ["p000000"], feats)) == {}
    assert policy.decide(_step(3, ["p000000"], feats)) == {"p000000": frozenset({"CHEM"})}


def test_a_nan_p_stable_keeps_the_draw() -> None:
    # Skip only on a positive verdict: NaN > cut is False.
    policy = _stable(0.5)
    policy.bind(_draws({("p000000", 1): ["Lactate"]}))
    step = _step(1, ["p000000"], _features(1, LACTATE=[float("nan")]))
    assert policy.decide(step) == {"p000000": frozenset({"LACTATE"})}


def test_stable_needs_a_model_per_panel() -> None:
    with pytest.raises(ValueError, match="panels"):
        StablePolicy({"CBC": MODELS["CBC"]}, cut=0.5, feature_columns=COLUMNS, panels_config=PANELS)


def _band(cut: float, threshold: float, delta: float, side: str = "both") -> StableBandPolicy:
    return StableBandPolicy(
        MODELS,
        cut=cut,
        feature_columns=COLUMNS,
        threshold=threshold,
        delta=delta,
        panels_config=PANELS,
        side=side,
    )


def test_stable_band_skips_only_a_stable_draw_outside_the_band() -> None:
    policy = _band(cut=0.5, threshold=0.5, delta=0.25)
    policy.bind(_draws({(pid, 4): ["Lactate", "WBC"] for pid in IDS[:4]}))
    # LACTATE stable (0.9) everywhere, CBC never (0.1). Scores: 0.6 inside, 2.0 outside,
    # 0.75 on the edge (kept), -1.0 outside. Outside rows skip LACTATE only.
    feats = _features(4, LACTATE=[0.9] * 4, CBC=[0.1] * 4)
    step = _scored(_step(4, IDS[:4], feats), [0.6, 2.0, 0.75, -1.0])
    both = frozenset({"LACTATE", "CBC"})
    assert policy.decide(step) == {
        "p000000": both,
        "p000001": frozenset({"CBC"}),
        "p000002": both,
        "p000003": frozenset({"CBC"}),
    }


def test_the_low_stable_band_never_skips_above_the_threshold() -> None:
    policy = _band(cut=0.5, threshold=0.5, delta=0.25, side="low")
    policy.bind(_draws({(pid, 4): ["Lactate"] for pid in IDS[:3]}))
    # threshold - score: -1.5 (high risk, kept), 0.2 (inside), 1.5 (low risk, skipped).
    step = _scored(_step(4, IDS[:3], _features(3, LACTATE=[0.9] * 3)), [2.0, 0.3, -1.0])
    lac = frozenset({"LACTATE"})
    assert policy.decide(step) == {"p000000": lac, "p000001": lac}


def test_stable_band_is_exactly_stable_and_band_both_skipping() -> None:
    # Over random steps: skipped by STABLE_BAND == skipped by STABLE and by BAND_SKIP.
    draws = _draws({(pid, t): ["Lactate", "WBC", "Creatinine"] for pid in IDS for t in (1, 3, 6)})
    rng = np.random.default_rng(3)
    for side in ("both", "low"):
        combo, stable = _band(0.4, 0.5, 0.3, side), _stable(0.4)
        band = BandSkipPolicy(0.5, 0.3, PANELS, side=side)
        for policy in (combo, stable, band):
            policy.bind(draws)
        for t in range(8):
            feats = {c: list(rng.uniform(0, 1, len(IDS))) for c in COLUMNS}
            step = _scored(_step(t, IDS, feats), list(rng.normal(0.5, 0.5, len(IDS))))
            drawn = {pid: frozenset({"LACTATE", "CBC", "CHEM"}) for pid in IDS}
            if t not in (1, 3, 6):
                assert combo.decide(step) == {}
                continue
            kept_s, kept_b = stable.decide(step), band.decide(step)
            for pid in IDS:
                skip_s = drawn[pid] - kept_s.get(pid, frozenset())
                skip_b = drawn[pid] - kept_b.get(pid, frozenset())
                expected = drawn[pid] - (skip_s & skip_b)
                assert combo.decide(step).get(pid, frozenset()) == expected


def _permuted(draws: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = draws.copy()
    for lab in LABS:
        present = out[lab].notna().to_numpy()
        out.loc[present, lab] = rng.permutation(rng.normal(0.0, 50.0, present.sum()))
    assert (out[LABS].notna() == draws[LABS].notna()).all().all()
    return out


@pytest.mark.parametrize("kind", ["stable", "stable_band"])
def test_decisions_do_not_change_when_the_bound_values_are_permuted(kind) -> None:
    # Only the panel sets of the draws may matter, never their values (ADR-0012, ADR-0014).
    draws = _draws({(pid, t): ["Lactate", "WBC", "Creatinine"] for pid in IDS for t in (2, 5)})
    make = (lambda: _stable(0.5)) if kind == "stable" else (lambda: _band(0.5, 0.5, 0.3, "low"))
    a, b = make(), make()
    a.bind(draws)
    b.bind(_permuted(draws, 1))
    rng = np.random.default_rng(2)
    for t in range(8):
        feats = {c: list(rng.uniform(0, 1, len(IDS))) for c in COLUMNS}
        step = _scored(_step(t, IDS, feats), [0.1, 0.4, 0.5, 0.9, 2.0])
        assert a.decide(step) == b.decide(step)


def test_both_policies_are_one_row_reduction_policies() -> None:
    assert {"STABLE", "STABLE_BAND"} <= set(REDUCTION_POLICIES)
    assert _stable().lookback_rows == 1
    assert _band(0.5, 0.5, 0.1).lookback_rows == 1


def test_stable_band_refuses_a_bad_band() -> None:
    with pytest.raises(ValueError, match="side"):
        _band(0.5, 0.5, 0.1, side="high")
    with pytest.raises(ValueError, match="delta"):
        _band(0.5, 0.5, -0.1)


def test_a_nan_score_at_a_stable_band_draw_is_refused() -> None:
    policy = _band(0.5, 0.5, 0.1)
    policy.bind(_draws({("p000000", 1): ["Lactate"]}))
    step = _step(1, ["p000000"], _features(1, LACTATE=[0.9]))
    step = Step(
        1, step.view, step.features, pd.Series([np.nan], index=step.scores.index), step.alarms
    )
    with pytest.raises(ValueError, match="score"):
        policy.decide(step)


def test_stable_logs_every_p_stable_it_computed() -> None:
    policy = _stable(0.5)
    policy.bind(_draws({("p000000", 2): ["Lactate", "WBC"], ("p000001", 2): ["WBC"]}))
    policy.decide(_step(1, ["p000000", "p000001"], _features(2, CBC=[0.3, 0.6])))
    assert policy.decided == []  # no draw at row 1
    feats = _features(2, LACTATE=[0.9, 0.0], CBC=[0.3, 0.6])
    policy.decide(_step(2, ["p000000", "p000001"], feats))
    assert sorted(policy.decided) == [
        ("p000000", 2, "CBC", 0.3),
        ("p000000", 2, "LACTATE", 0.9),
        ("p000001", 2, "CBC", 0.6),
    ]
