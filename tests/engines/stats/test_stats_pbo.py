# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Probability of backtest overfitting: hand example, brute-force CSCV, invariances."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest
from scipy.stats import rankdata

from quantlab.engines.stats.pbo import probability_of_backtest_overfitting as pbo
from quantlab.engines.stats.types import StatsInputError


def _brute_force(x: np.ndarray, n_splits: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """CSCV exactly as described in Bailey et al. (2017), with explicit row sets."""
    t, n = x.shape
    rows = t // n_splits
    x = x[t - rows * n_splits :]
    blocks = [np.arange(s * rows, (s + 1) * rows) for s in range(n_splits)]
    logits, is_best, oos_best = [], [], []
    for combo in combinations(range(n_splits), n_splits // 2):
        train = np.concatenate([blocks[s] for s in combo])
        test = np.concatenate([blocks[s] for s in range(n_splits) if s not in combo])
        r = x[train].mean(axis=0) / x[train].std(axis=0, ddof=1)
        r_bar = x[test].mean(axis=0) / x[test].std(axis=0, ddof=1)
        best = int(np.argmax(r))
        w = rankdata(r_bar)[best] / (n + 1)
        logits.append(math.log(w / (1 - w)))
        is_best.append(r[best])
        oos_best.append(r_bar[best])
    lam = np.array(logits)
    return float(np.mean(lam < 0)), lam, np.array(is_best), np.array(oos_best)


def test_hand_computed_two_blocks_two_strategies() -> None:
    # metric = mean, S = 2 (blocks of two rows), N = 2.
    #        A    B
    # blk 0: 1    0      block means: A = 2,  B = 1
    #        3    2
    # blk 1: -1   1      block means: A = -2, B = 2
    #        -3   3
    # Train on block 0: A wins (2 > 1); out of sample A = -2 < B = 2, rank 1 of 2,
    #   w = 1/3, logit = ln(1/2).
    # Train on block 1: B wins (2 > -2); out of sample B = 1 < A = 2, rank 1 of 2,
    #   logit = ln(1/2).
    # Both logits negative -> PBO = 1. OOS performance of the winners: (-2, 1) -> half
    # are losses. The winners' in-sample performance is 2 both times, so no slope.
    x = np.array([[1.0, 0.0], [3.0, 2.0], [-1.0, 1.0], [-3.0, 3.0]])
    res = pbo(x, n_splits=2, metric="mean")
    assert res.pbo == 1.0
    np.testing.assert_allclose(res.logits, [math.log(0.5)] * 2)
    np.testing.assert_allclose(res.is_performance, [2.0, 2.0])
    np.testing.assert_allclose(res.oos_performance, [-2.0, 1.0])
    assert res.prob_oos_loss == 0.5
    assert res.n_combinations == 2
    assert math.isnan(res.degradation_slope)
    assert (res.n_splits, res.n_strategies) == (2, 2)


@pytest.mark.parametrize(("t", "n", "s"), [(120, 7, 6), (203, 10, 8), (64, 3, 4)])
def test_matches_brute_force_cscv(t: int, n: int, s: int) -> None:
    rng = np.random.default_rng(t + n)
    x = rng.standard_normal((t, n)) * rng.uniform(0.5, 2, n) + rng.uniform(-0.1, 0.1, n)
    res = pbo(x, n_splits=s)
    ref_pbo, ref_logits, ref_is, ref_oos = _brute_force(x, s)
    assert res.n_combinations == math.comb(s, s // 2) == len(res.logits)
    np.testing.assert_allclose(res.logits, ref_logits, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.is_performance, ref_is, rtol=1e-9)
    np.testing.assert_allclose(res.oos_performance, ref_oos, rtol=1e-9)
    assert res.pbo == ref_pbo
    slope, intercept = np.polyfit(ref_is, ref_oos, 1)
    assert res.degradation_slope == pytest.approx(slope, rel=1e-8)
    assert res.degradation_intercept == pytest.approx(intercept, rel=1e-8, abs=1e-10)
    assert res.prob_oos_loss == float(np.mean(ref_oos < 0))


def test_default_is_sixteen_splits() -> None:
    x = np.random.default_rng(1).standard_normal((320, 5))
    res = pbo(x)
    assert res.n_splits == 16
    assert res.n_combinations == 12870  # C(16, 8)


def test_rows_that_do_not_fill_the_blocks_are_dropped_from_the_start() -> None:
    x = np.random.default_rng(2).standard_normal((103, 6))
    np.testing.assert_array_equal(pbo(x, n_splits=4).logits, pbo(x[3:], n_splits=4).logits)


def test_dominant_strategy_is_never_overfit() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal((240, 9))
    x[:, 4] += 3.0  # wins in and out of sample in every split
    res = pbo(x, n_splits=8)
    assert res.pbo == 0.0
    np.testing.assert_allclose(res.logits, math.log(9 / 1))  # rank 9 of 9: w = 9/10
    assert res.prob_oos_loss == 0.0


def test_in_sample_winner_that_reverses_is_always_overfit() -> None:
    # Strategy 0 is strongly positive in odd blocks and strongly negative in even ones,
    # balanced so that any half containing more good blocks than bad makes it the winner
    # and the complement makes it the loser; ties (equal counts) favour neither.
    rng = np.random.default_rng(4)
    x = rng.standard_normal((80, 4)) * 0.1
    x[:20, 0] += 5.0
    x[20:40, 0] -= 5.0
    x[40:60, 1] += 5.0
    x[60:, 1] -= 5.0
    res = pbo(x, n_splits=4, metric="mean")
    # 6 combinations. Whenever a strategy wins in sample thanks to its good block, its bad
    # block is out of sample, where it ranks last.
    assert res.pbo > 0.6
    assert res.degradation_slope < 0


def test_permutation_and_scale_invariance() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((160, 8)) + rng.uniform(-0.1, 0.1, 8)
    base = pbo(x, n_splits=8)
    perm = rng.permutation(8)
    permuted = pbo(x[:, perm], n_splits=8)
    assert permuted.pbo == base.pbo
    np.testing.assert_allclose(permuted.logits, base.logits, rtol=1e-12)
    # Sharpe is scale-free: rescaling each strategy separately changes nothing.
    scaled = pbo(x * rng.uniform(0.1, 50, 8), n_splits=8)
    assert scaled.pbo == base.pbo
    np.testing.assert_allclose(scaled.logits, base.logits, rtol=1e-12)
    np.testing.assert_allclose(scaled.is_performance, base.is_performance, rtol=1e-9)
    # The mean metric is not scale-free: the same rescaling does change the selection.
    assert not np.array_equal(
        pbo(x * np.linspace(0.1, 50, 8), n_splits=8, metric="mean").logits,
        pbo(x, n_splits=8, metric="mean").logits,
    )


def test_input_errors() -> None:
    x = np.random.default_rng(6).standard_normal((64, 4))
    with pytest.raises(StatsInputError, match="even"):
        pbo(x, n_splits=5)
    with pytest.raises(StatsInputError, match="even"):
        pbo(x, n_splits=0)
    with pytest.raises(StatsInputError, match="at least 2 strategies"):
        pbo(x[:, 0], n_splits=4)
    with pytest.raises(StatsInputError, match="at least 32 rows"):
        pbo(x[:31], n_splits=16)
    with pytest.raises(StatsInputError, match="NaN"):
        pbo(np.where(x > 2.5, np.nan, x), n_splits=4)
    with pytest.raises(StatsInputError, match="constant"):
        pbo(np.column_stack([x, np.zeros(64)]), n_splits=4)
    with pytest.raises(StatsInputError, match="metric"):
        pbo(x, n_splits=4, metric="sortino")  # type: ignore[arg-type]
    flat_half = x.copy()
    flat_half[:32, 1] = 0.0  # a strategy that did not trade in the first half
    with pytest.raises(StatsInputError, match="zero variance"):
        pbo(flat_half, n_splits=2)
