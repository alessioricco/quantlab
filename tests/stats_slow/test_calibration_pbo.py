# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Probability of backtest overfitting under noise and with a genuine edge (slow)."""

from __future__ import annotations

import math

import numpy as np

from quantlab.engines.stats.pbo import probability_of_backtest_overfitting


def _mean_pbo(edge: float, seed: int, n_rep: int = 300) -> tuple[float, float, float]:
    """Mean PBO, its standard error and the mean probability of OOS loss over n_rep
    datasets of 20 strategies x 480 periods; strategy 0 has per-period Sharpe `edge`."""
    rng = np.random.default_rng(seed)
    values = np.empty(n_rep)
    loss = np.empty(n_rep)
    for i in range(n_rep):
        x = rng.standard_normal((480, 20))
        x[:, 0] += edge
        res = probability_of_backtest_overfitting(x, n_splits=8)
        values[i] = res.pbo
        loss[i] = res.prob_oos_loss
    return float(values.mean()), float(values.std(ddof=1)) / math.sqrt(n_rep), float(loss.mean())


def test_pbo_is_one_half_for_pure_noise() -> None:
    # With IID noise the in-sample winner's out-of-sample rank is uniform on 1..N, so
    # (N even) it is below the median with probability exactly 1/2, and its
    # out-of-sample Sharpe ratio is negative half of the time.
    mean, se, loss = _mean_pbo(0.0, 501)
    assert abs(mean - 0.5) <= 4 * se
    assert se < 0.02  # the test has teeth
    assert abs(loss - 0.5) <= 0.06


def test_pbo_is_small_with_one_genuine_edge_and_falls_as_the_edge_grows() -> None:
    # Per-period Sharpe 0.2 over 240 in-sample periods is a t-statistic of about 3.1:
    # the real strategy usually wins in sample and stays near the top out of sample.
    weak, _, _ = _mean_pbo(0.1, 502, n_rep=150)
    strong, _, loss = _mean_pbo(0.2, 503, n_rep=150)
    very_strong, _, _ = _mean_pbo(0.4, 504, n_rep=150)
    assert strong < 0.1
    # Out-of-sample loss happens almost only when a noise strategy won in sample (then
    # with probability 1/2): P(loss) is about half the share of such splits.
    assert loss < strong + 0.05
    assert very_strong < 0.005
    assert very_strong < strong < weak < 0.5
