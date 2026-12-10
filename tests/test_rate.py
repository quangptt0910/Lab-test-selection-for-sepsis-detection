"""Rank-weighted checks of a predicted value (TOC curve, AUTOC; Yadlowsky et al., RATE) and the
patient bootstrap of the VoI screen. Hand-worked examples only."""

import numpy as np
import pytest

from sepsis.eval.rate import autoc, normal_ci, patient_bootstrap, tied_share, toc

# Ranked by pred: rows 0 (3), 3 (1), 2 (0), 1 (0). Mean of all = 1.
TRUE = np.array([3.0, 0.0, 0.0, 1.0])
PRED = np.array([0.9, 0.1, 0.5, 0.7])


def test_toc_is_the_top_share_mean_minus_the_mean() -> None:
    # q = 0.25 -> top 1 (3); q = 0.5 -> top 2 (mean 2); q = 1 -> everything (0).
    assert toc(TRUE, PRED, [0.25, 0.5, 1.0]) == pytest.approx([2.0, 1.0, 0.0])


def test_toc_keeps_at_least_one_row_with_the_learnability_rounding() -> None:
    # round(0.1 * 4) = 0 -> at least 1 row; round(0.6 * 4) = round(2.4) = 2.
    assert toc(TRUE, PRED, [0.1, 0.6]) == pytest.approx([2.0, 1.0])


def test_autoc_averages_the_toc_over_every_depth() -> None:
    # Top-k means 3, 2, 4/3, 1, minus 1: (2 + 1 + 1/3 + 0) / 4.
    assert autoc(TRUE, PRED) == pytest.approx(10 / 12)


def test_autoc_sign_follows_the_ranking() -> None:
    true = np.array([0.0, 0.0, 1.0, 5.0])
    assert autoc(true, true) > 0
    assert autoc(true, -true) < 0


def test_tied_rows_share_their_mean_whatever_their_order() -> None:
    # Equal predictions carry no ranking: the top 1 of two tied rows is worth their mean.
    assert toc(np.array([1.0, 0.0]), np.array([0.5, 0.5]), [0.5]) == pytest.approx([0.0])
    assert toc(np.array([0.0, 1.0]), np.array([0.5, 0.5]), [0.5]) == pytest.approx([0.0])
    # Rows 0 (3), then {1, 2} tied (each counts as their mean 0.5): top means 3, 1.75, 4/3.
    true, pred = np.array([3.0, 1.0, 0.0]), np.array([0.9, 0.1, 0.1])
    assert autoc(true, pred) == pytest.approx(((3 - 4 / 3) + (1.75 - 4 / 3) + 0) / 3)
    assert tied_share(pred) == pytest.approx(2 / 3)


def test_bootstrap_resamples_whole_patients() -> None:
    groups = np.array(["a", "a", "a", "b"])
    sizes = []
    patient_bootstrap(groups, lambda index: sizes.append(len(index)) or 0.0, reps=50, rng=0)
    # Two draws of {a: 3 rows, b: 1 row}: 6 (aa), 4 (ab/ba) or 2 (bb) rows.
    assert set(sizes) <= {2, 4, 6}
    assert len(set(sizes)) > 1


def test_bootstrap_draws_rows_of_the_drawn_patients_only() -> None:
    groups = np.array(["a", "a", "b"])
    seen = []
    patient_bootstrap(groups, lambda index: seen.append(sorted(index)) or 0.0, reps=30, rng=1)
    allowed = ([0, 0, 1, 1], [0, 1, 2], [2, 2])
    assert all(s in [sorted(a) for a in allowed] for s in seen)


def test_bootstrap_is_seeded() -> None:
    groups = np.array(["a", "b", "c", "d"])
    true = np.array([1.0, 2.0, 3.0, 4.0])

    def stat(index: np.ndarray) -> float:
        return float(true[index].mean())

    first = patient_bootstrap(groups, stat, reps=20, rng=7)
    assert first.shape == (20,)
    assert np.array_equal(first, patient_bootstrap(groups, stat, reps=20, rng=7))


def test_normal_ci_uses_the_normal_quantile() -> None:
    low, high = normal_ci(1.0, 0.5, 0.95)
    assert low == pytest.approx(1.0 - 1.959964 * 0.5, abs=1e-6)
    assert high == pytest.approx(1.0 + 1.959964 * 0.5, abs=1e-6)
