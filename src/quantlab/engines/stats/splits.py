# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Train/test index splitters for time-ordered data.

Sources
-------
- Walk-forward (rolling/expanding origin) evaluation: Tashman, L. J. (2000),
  "Out-of-sample tests of forecasting accuracy: an analysis and review", International
  Journal of Forecasting 16(4), 437-450.
- Purged k-fold with embargo: López de Prado, M. (2018), "Advances in Financial Machine
  Learning", Wiley, chapter 7 (purging and embargo).
- Combinatorial purged cross-validation: same book, chapter 12.

Label convention
----------------
Observation ``i`` (a row index in time order) carries a label that is determined by data
in the closed index interval ``[i, i + label_horizon]`` (for example a
``label_horizon``-period forward return). ``label_horizon = 0`` means the label uses only
period ``i``.

Purging and embargo
-------------------
For a contiguous test block ``[a, b)`` the labels of the test observations span
``[a, b - 1 + label_horizon]``. A training observation ``i`` is purged when its label
interval overlaps that span:

- before the block: ``i + label_horizon >= a``, that is ``i`` in ``[a - h, a)``;
- after the block: ``i <= b - 1 + label_horizon``, that is ``i`` in ``[b, b + h)``.

The embargo then removes a further ``embargo`` observations immediately after the purged
region, ``[b + h, b + h + embargo)``, to guard against serial dependence that the label
windows do not capture (as in the book, the embargo is applied only after test blocks).

All functions return a list of ``(train_idx, test_idx)`` pairs of sorted ``int64``
arrays. A fold whose training set would be empty raises :class:`StatsInputError`.

Limitations: indices are positions, so rows must be equally informative time steps in
order; with irregular timestamps or labels of varying horizon, pass the largest horizon.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from quantlab.engines.stats.types import StatsInputError

IntArray = NDArray[np.int64]
Split = tuple[IntArray, IntArray]


def _check_int(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise StatsInputError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def walk_forward_splits(
    n: int,
    *,
    min_train: int,
    test_size: int,
    step: int | None = None,
    gap: int = 0,
    window: Literal["expanding", "rolling"] = "expanding",
    max_train: int | None = None,
) -> list[Split]:
    """Walk-forward splits over ``range(n)``.

    Fold ``j`` tests ``[s_j, s_j + test_size)`` with ``s_j = min_train + gap + j * step``
    (``step`` defaults to ``test_size``, giving non-overlapping test windows). Training
    data end ``gap`` observations before the test window: ``[.., s_j - gap)``. Set
    ``gap`` to the forecast/label horizon so that no training label overlaps the test
    window. ``"expanding"`` trains on everything from index 0; ``"rolling"`` trains on
    the last ``max_train`` observations (default ``min_train``). Only complete test
    windows are produced; trailing observations that do not fill one are unused.
    """
    n = _check_int(n, "n", 1)
    min_train = _check_int(min_train, "min_train", 1)
    test_size = _check_int(test_size, "test_size", 1)
    gap = _check_int(gap, "gap", 0)
    step = test_size if step is None else _check_int(step, "step", 1)
    if window not in ("expanding", "rolling"):
        raise StatsInputError(f"window must be 'expanding' or 'rolling', got {window!r}")
    if window == "expanding" and max_train is not None:
        raise StatsInputError("max_train applies only to window='rolling'")
    width = min_train
    if max_train is not None:
        width = _check_int(max_train, "max_train", min_train)
    splits: list[Split] = []
    start = min_train + gap
    while start + test_size <= n:
        train_end = start - gap
        train_start = 0 if window == "expanding" else max(0, train_end - width)
        splits.append(
            (
                np.arange(train_start, train_end, dtype=np.int64),
                np.arange(start, start + test_size, dtype=np.int64),
            )
        )
        start += step
    if not splits:
        raise StatsInputError(
            f"n={n} is too short for min_train={min_train}, gap={gap}, test_size={test_size}"
        )
    return splits


def _purged_train(
    n: int, blocks: list[tuple[int, int]], label_horizon: int, embargo: int
) -> IntArray:
    """Training indices after removing test blocks, purged and embargoed neighbours."""
    keep = np.ones(n, dtype=np.bool_)
    for a, b in blocks:
        lo = max(0, a - label_horizon)
        hi = min(n, b + label_horizon + embargo)
        keep[lo:hi] = False
    train = np.flatnonzero(keep).astype(np.int64)
    if train.shape[0] == 0:
        raise StatsInputError("purging and embargo leave no training observations in a fold")
    return train


def _group_bounds(n: int, n_groups: int) -> list[tuple[int, int]]:
    """Contiguous groups of near-equal size (the first ``n % n_groups`` get one extra)."""
    base, extra = divmod(n, n_groups)
    bounds: list[tuple[int, int]] = []
    start = 0
    for g in range(n_groups):
        stop = start + base + (1 if g < extra else 0)
        bounds.append((start, stop))
        start = stop
    return bounds


def purged_kfold(n: int, *, n_splits: int, label_horizon: int, embargo: int = 0) -> list[Split]:
    """Purged k-fold cross-validation with embargo (López de Prado 2018, ch. 7).

    ``range(n)`` is cut into ``n_splits`` contiguous test blocks without shuffling. For
    each, the training set is every other observation except those purged or embargoed
    as described in the module docstring.
    """
    n = _check_int(n, "n", 2)
    n_splits = _check_int(n_splits, "n_splits", 2)
    label_horizon = _check_int(label_horizon, "label_horizon", 0)
    embargo = _check_int(embargo, "embargo", 0)
    if n_splits > n:
        raise StatsInputError("n_splits cannot exceed n")
    splits: list[Split] = []
    for a, b in _group_bounds(n, n_splits):
        train = _purged_train(n, [(a, b)], label_horizon, embargo)
        splits.append((train, np.arange(a, b, dtype=np.int64)))
    return splits


def n_backtest_paths(n_groups: int, n_test_groups: int) -> int:
    """Number of backtest paths from CPCV: ``k/N * C(N, k) = C(N - 1, k - 1)``."""
    n_groups = _check_int(n_groups, "n_groups", 2)
    n_test_groups = _check_int(n_test_groups, "n_test_groups", 1)
    if n_test_groups >= n_groups:
        raise StatsInputError("n_test_groups must be smaller than n_groups")
    return math.comb(n_groups - 1, n_test_groups - 1)


def combinatorial_purged_cv(
    n: int, *, n_groups: int, n_test_groups: int, label_horizon: int, embargo: int = 0
) -> list[Split]:
    """Combinatorial purged cross-validation (López de Prado 2018, ch. 12).

    ``range(n)`` is cut into ``n_groups`` contiguous groups. Every combination of
    ``n_test_groups`` groups is a test set (``C(n_groups, n_test_groups)`` splits, in
    lexicographic order of group indices); the training set is the rest, purged and
    embargoed around every contiguous run of test groups. Each group is a test group in
    ``C(n_groups - 1, n_test_groups - 1)`` splits, which is the number of complete
    backtest paths that can be assembled (:func:`n_backtest_paths`).
    """
    n = _check_int(n, "n", 2)
    n_groups = _check_int(n_groups, "n_groups", 2)
    n_test_groups = _check_int(n_test_groups, "n_test_groups", 1)
    label_horizon = _check_int(label_horizon, "label_horizon", 0)
    embargo = _check_int(embargo, "embargo", 0)
    if n_test_groups >= n_groups:
        raise StatsInputError("n_test_groups must be smaller than n_groups")
    if n_groups > n:
        raise StatsInputError("n_groups cannot exceed n")
    bounds = _group_bounds(n, n_groups)
    splits: list[Split] = []
    for combo in combinations(range(n_groups), n_test_groups):
        # Merge adjacent test groups so that purging applies at the edges of each run.
        runs: list[tuple[int, int]] = []
        for g in combo:
            a, b = bounds[g]
            if runs and runs[-1][1] == a:
                runs[-1] = (runs[-1][0], b)
            else:
                runs.append((a, b))
        train = _purged_train(n, runs, label_horizon, embargo)
        test = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in runs])
        splits.append((train, test))
    return splits
