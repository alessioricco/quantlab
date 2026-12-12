# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Probability of backtest overfitting by combinatorially symmetric cross-validation.

Source: Bailey, D. H., Borwein, J. M., López de Prado, M. and Zhu, Q. J. (2017), "The
probability of backtest overfitting", Journal of Computational Finance 20(4), 39-69.

CSCV, as described in the paper:

1. ``M`` is the ``[T, N]`` matrix of per-period performance of ``N`` strategy
   configurations.
2. Partition the rows into ``S`` (even) disjoint, contiguous blocks of equal length.
3. For each of the ``C(S, S/2)`` ways to choose ``S/2`` blocks as the in-sample set ``J``
   (the remaining blocks, in original order, are the out-of-sample set):
   a. compute the performance ``R_n`` of every strategy on ``J`` and ``Rbar_n`` on the
      complement;
   b. take ``n* = argmax_n R_n``;
   c. compute the relative out-of-sample rank ``w = rank(Rbar_{n*}) / (N + 1)`` in
      ``(0, 1)`` (rank 1 = worst) and the logit ``lambda = log(w / (1 - w))``.
4. ``PBO`` is the share of combinations with ``lambda < 0``: the in-sample winner is
   below the out-of-sample median.

Also reported, following the paper's overfit statistics: the slope and intercept of the regression of
``Rbar_{n*}`` on ``R_{n*}`` across combinations (performance degradation) and the share
of combinations where ``Rbar_{n*} < 0`` (probability of out-of-sample loss).

Conventions and limitations
---------------------------
- If ``T`` is not a multiple of ``S`` the earliest ``T mod S`` rows are dropped.
- Ties: the in-sample winner is the first maximiser; out-of-sample ranks use average
  ranks. With an odd ``N`` a winner exactly at the median has ``lambda = 0`` and is not
  counted as overfit (the paper's strict inequality).
- The Sharpe ratio of a set of blocks is ``mean / std(ddof=1)`` of the pooled rows; a
  strategy with zero variance on any half raises :class:`StatsInputError`.
- PBO measures how unreliable *selection* among these ``N`` configurations is. Under
  pure noise it is about 1/2, not 1. A low PBO does not show the winner has an edge
  (identical strategies cannot be ranked and would mislead), and configurations tried
  but left out of ``M`` bias it downwards. Blocks are contiguous but serial dependence
  across block boundaries is ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantlab.engines.stats.hac import as_2d
from quantlab.engines.stats.types import StatsInputError

FloatArray = NDArray[np.float64]
PBOMetric = Literal["sharpe", "mean"]


@dataclass(frozen=True)
class PBOResult:
    """CSCV outcome. Arrays have one entry per train/test combination."""

    pbo: float
    logits: FloatArray
    n_combinations: int
    degradation_slope: float
    degradation_intercept: float
    prob_oos_loss: float
    is_performance: FloatArray
    oos_performance: FloatArray
    n_splits: int
    n_strategies: int


def _performance(
    count: float, total: FloatArray, total_sq: FloatArray, metric: PBOMetric
) -> FloatArray:
    mean = total / count
    if metric == "mean":
        return mean
    var = (total_sq - count * mean**2) / (count - 1.0)
    scale = total_sq / count
    if np.any(var <= 1e-14 * np.maximum(scale, np.finfo(np.float64).tiny)):
        raise StatsInputError("a strategy has zero variance on a train or test half")
    return mean / np.sqrt(var)


def probability_of_backtest_overfitting(
    returns_tk: ArrayLike, *, n_splits: int = 16, metric: PBOMetric = "sharpe"
) -> PBOResult:
    """Probability of backtest overfitting (CSCV) for ``[T, N]`` strategy returns.

    ``n_splits`` is ``S`` (even, at least 2; each block needs at least 2 rows);
    ``metric`` is the performance statistic ("sharpe" per period, or "mean"). Needs at
    least 2 strategies. See the module docstring for the algorithm and what the number
    does and does not mean.
    """
    if metric not in ("sharpe", "mean"):
        raise StatsInputError(f"unknown metric {metric!r}")
    if isinstance(n_splits, bool) or int(n_splits) != n_splits or n_splits < 2 or n_splits % 2:
        raise StatsInputError("n_splits must be an even integer >= 2")
    x = as_2d(returns_tk, min_obs=2 * n_splits, name="returns_tk")
    t, n = x.shape
    if n < 2:
        raise StatsInputError("need at least 2 strategies")
    rows = t // n_splits
    x = x[t - rows * n_splits :]
    blocks = x.reshape(n_splits, rows, n)
    block_sum = blocks.sum(axis=1)
    block_sq = (blocks**2).sum(axis=1)

    combos = list(combinations(range(n_splits), n_splits // 2))
    n_comb = len(combos)
    sel = np.zeros((n_comb, n_splits), dtype=np.float64)
    for c, combo in enumerate(combos):
        sel[c, list(combo)] = 1.0
    half = float(rows * (n_splits // 2))
    perf_is = _performance(half, sel @ block_sum, sel @ block_sq, metric)
    perf_oos = _performance(half, (1.0 - sel) @ block_sum, (1.0 - sel) @ block_sq, metric)

    best = np.argmax(perf_is, axis=1)
    take = np.arange(n_comb)
    is_best = perf_is[take, best]
    oos_best = perf_oos[take, best]
    below = (perf_oos < oos_best[:, None]).sum(axis=1)
    ties = (perf_oos == oos_best[:, None]).sum(axis=1)
    rank = below + (ties + 1) / 2.0
    w = rank / (n + 1.0)
    logits = np.log(w / (1.0 - w))

    if n_comb >= 2 and float(np.ptp(is_best)) > 0.0:
        centred = is_best - is_best.mean()
        slope = float(centred @ (oos_best - oos_best.mean()) / (centred @ centred))
        intercept = float(oos_best.mean() - slope * is_best.mean())
    else:
        slope, intercept = math.nan, math.nan
    return PBOResult(
        pbo=float(np.mean(logits < 0.0)),
        logits=logits,
        n_combinations=n_comb,
        degradation_slope=slope,
        degradation_intercept=intercept,
        prob_oos_loss=float(np.mean(oos_best < 0.0)),
        is_performance=is_best,
        oos_performance=oos_best,
        n_splits=n_splits,
        n_strategies=n,
    )
