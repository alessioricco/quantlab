# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Splitters: explicit small examples and brute-force purge/embargo definitions."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest

from quantlab.engines.stats import splits as sp
from quantlab.engines.stats.types import StatsInputError


def _expected_train(n: int, test: np.ndarray, horizon: int, embargo: int) -> list[int]:
    """Definition, observation by observation.

    Label of i spans [i, i + horizon]. i is purged if its label window intersects the
    label window of any test observation j: i <= j + horizon and j <= i + horizon.
    After each contiguous test run ending at e (inclusive), the embargo removes the
    ``embargo`` observations that follow the purged ones: (e + horizon, e + horizon +
    embargo].
    """
    test_set = set(test.tolist())
    run_ends = [j for j in test_set if j + 1 not in test_set]
    out = []
    for i in range(n):
        if i in test_set:
            continue
        if any(i <= j + horizon and j <= i + horizon for j in test_set):
            continue
        if any(e + horizon < i <= e + horizon + embargo for e in run_ends):
            continue
        out.append(i)
    return out


# ------------------------------------------------------------------------------ walk-forward


def test_walk_forward_expanding_explicit_example() -> None:
    # n = 10, min_train = 4, gap = 1, test_size = 2: tests start at 5 and 7; 9 is unused.
    splits = sp.walk_forward_splits(10, min_train=4, test_size=2, gap=1)
    assert [(tr.tolist(), te.tolist()) for tr, te in splits] == [
        ([0, 1, 2, 3], [5, 6]),
        ([0, 1, 2, 3, 4, 5], [7, 8]),
    ]
    assert all(tr.dtype == np.int64 and te.dtype == np.int64 for tr, te in splits)


def test_walk_forward_rolling_explicit_example() -> None:
    splits = sp.walk_forward_splits(10, min_train=3, test_size=2, gap=1, window="rolling")
    assert [(tr.tolist(), te.tolist()) for tr, te in splits] == [
        ([0, 1, 2], [4, 5]),
        ([2, 3, 4], [6, 7]),
        ([4, 5, 6], [8, 9]),
    ]
    wide = sp.walk_forward_splits(
        12, min_train=3, test_size=3, window="rolling", max_train=5, step=3
    )
    assert [(tr.tolist(), te.tolist()) for tr, te in wide] == [
        ([0, 1, 2], [3, 4, 5]),
        ([1, 2, 3, 4, 5], [6, 7, 8]),
        ([4, 5, 6, 7, 8], [9, 10, 11]),
    ]


def test_walk_forward_step_one_gives_overlapping_test_windows() -> None:
    splits = sp.walk_forward_splits(8, min_train=4, test_size=2, step=1)
    assert [te.tolist() for _, te in splits] == [[4, 5], [5, 6], [6, 7]]


@pytest.mark.parametrize("window", ["expanding", "rolling"])
@pytest.mark.parametrize("gap", [0, 1, 5])
def test_walk_forward_properties(window: str, gap: int) -> None:
    n, min_train, test_size = 103, 20, 7
    splits = sp.walk_forward_splits(
        n, min_train=min_train, test_size=test_size, gap=gap, window=window
    )  # type: ignore[arg-type]
    assert len(splits) == (n - min_train - gap) // test_size
    previous_end = -1
    for train, test in splits:
        assert not set(train) & set(test)
        assert len(test) == test_size
        assert np.all(np.diff(train) == 1)
        assert np.all(np.diff(test) == 1)
        # Training ends exactly `gap` observations before the test window: with a label
        # horizon equal to the gap no training label reaches into the test window.
        assert test[0] - train[-1] - 1 == gap
        assert train[-1] + gap < test[0]
        assert len(train) >= min_train
        if window == "rolling":
            assert len(train) == min_train
        else:
            assert train[0] == 0
        assert test[0] > previous_end  # default step: test windows do not overlap
        previous_end = test[-1]
        assert test[-1] < n


def test_walk_forward_errors() -> None:
    with pytest.raises(StatsInputError, match="too short"):
        sp.walk_forward_splits(10, min_train=8, test_size=2, gap=1)
    with pytest.raises(StatsInputError, match="min_train"):
        sp.walk_forward_splits(10, min_train=0, test_size=2)
    with pytest.raises(StatsInputError, match="gap"):
        sp.walk_forward_splits(10, min_train=4, test_size=2, gap=-1)
    with pytest.raises(StatsInputError, match="window"):
        sp.walk_forward_splits(10, min_train=4, test_size=2, window="sliding")  # type: ignore[arg-type]
    with pytest.raises(StatsInputError, match="max_train"):
        sp.walk_forward_splits(10, min_train=4, test_size=2, max_train=6)
    with pytest.raises(StatsInputError, match="max_train"):
        sp.walk_forward_splits(10, min_train=4, test_size=2, window="rolling", max_train=3)
    with pytest.raises(StatsInputError, match="step"):
        sp.walk_forward_splits(10, min_train=4, test_size=2, step=0)


# ------------------------------------------------------------------------------ purged k-fold


def test_purged_kfold_explicit_example_with_known_horizon() -> None:
    # n = 20, 4 folds of 5; label of i uses [i, i + 2]; embargo 1.
    # Fold 1 tests [5, 9]; test labels span [5, 11].
    #   Before: 3 (label [3,5]) and 4 (label [4,6]) overlap; 2 (label [2,4]) does not.
    #   After: 10 and 11 start inside [5, 11]; 12 is the embargoed observation.
    splits = sp.purged_kfold(20, n_splits=4, label_horizon=2, embargo=1)
    assert len(splits) == 4
    train, test = splits[1]
    assert test.tolist() == [5, 6, 7, 8, 9]
    assert train.tolist() == [0, 1, 2, 13, 14, 15, 16, 17, 18, 19]
    # First fold: nothing before it. Last fold: nothing after it.
    assert splits[0][0].tolist() == list(range(8, 20))
    assert splits[3][0].tolist() == list(range(0, 13))
    # Without embargo, observation 12 comes back.
    assert sp.purged_kfold(20, n_splits=4, label_horizon=2)[1][0].tolist() == [
        0,
        1,
        2,
        *range(12, 20),
    ]


@pytest.mark.parametrize(
    ("n", "k", "horizon", "embargo"),
    [(50, 5, 0, 0), (50, 5, 3, 0), (53, 4, 1, 2), (97, 6, 5, 3), (30, 3, 0, 4), (40, 10, 2, 1)],
)
def test_purged_kfold_removes_exactly_the_overlapping_labels(
    n: int, k: int, horizon: int, embargo: int
) -> None:
    splits = sp.purged_kfold(n, n_splits=k, label_horizon=horizon, embargo=embargo)
    assert len(splits) == k
    # Test blocks partition range(n) into contiguous, near-equal folds.
    np.testing.assert_array_equal(np.concatenate([te for _, te in splits]), np.arange(n))
    sizes = [len(te) for _, te in splits]
    assert max(sizes) - min(sizes) <= 1
    for train, test in splits:
        assert not set(train) & set(test)
        assert train.tolist() == _expected_train(n, test, horizon, embargo)
        # No surviving training label window touches any test label window.
        lo, hi = test[0], test[-1] + horizon
        assert not np.any((train + horizon >= lo) & (train <= hi))
        if horizon == 0 and embargo == 0:
            assert len(train) + len(test) == n


def test_purged_kfold_errors() -> None:
    with pytest.raises(StatsInputError, match="n_splits"):
        sp.purged_kfold(10, n_splits=1, label_horizon=0)
    with pytest.raises(StatsInputError, match="exceed"):
        sp.purged_kfold(5, n_splits=6, label_horizon=0)
    with pytest.raises(StatsInputError, match="label_horizon"):
        sp.purged_kfold(10, n_splits=2, label_horizon=-1)
    with pytest.raises(StatsInputError, match="embargo"):
        sp.purged_kfold(10, n_splits=2, label_horizon=0, embargo=-1)
    with pytest.raises(StatsInputError, match="no training"):
        sp.purged_kfold(10, n_splits=2, label_horizon=5)  # purge swallows the other fold


# --------------------------------------------------------------------------------------- CPCV


def test_number_of_backtest_paths() -> None:
    # López de Prado's example: N = 6 groups, k = 2 test groups -> 15 splits, 5 paths.
    assert sp.n_backtest_paths(6, 2) == 5
    assert sp.n_backtest_paths(10, 2) == 9
    assert sp.n_backtest_paths(6, 1) == 1  # ordinary k-fold gives one path
    for n_groups in range(2, 9):
        for k in range(1, n_groups):
            assert sp.n_backtest_paths(n_groups, k) * n_groups == k * math.comb(n_groups, k)
    with pytest.raises(StatsInputError):
        sp.n_backtest_paths(4, 4)
    with pytest.raises(StatsInputError):
        sp.n_backtest_paths(4, 0)


@pytest.mark.parametrize(
    ("n", "n_groups", "k", "horizon", "embargo"),
    [(60, 6, 2, 0, 0), (60, 6, 2, 2, 1), (61, 5, 3, 1, 0), (80, 8, 2, 3, 2), (48, 6, 4, 1, 1)],
)
def test_cpcv_split_count_paths_and_purging(
    n: int, n_groups: int, k: int, horizon: int, embargo: int
) -> None:
    splits = sp.combinatorial_purged_cv(
        n, n_groups=n_groups, n_test_groups=k, label_horizon=horizon, embargo=embargo
    )
    assert len(splits) == math.comb(n_groups, k)
    groups = [te for _, te in sp.purged_kfold(n, n_splits=n_groups, label_horizon=0)]
    expected_tests = [
        np.concatenate([groups[g] for g in combo]) for combo in combinations(range(n_groups), k)
    ]
    appearances = np.zeros(n, dtype=int)
    for (train, test), expected_test in zip(splits, expected_tests, strict=True):
        np.testing.assert_array_equal(test, expected_test)
        assert not set(train) & set(test)
        assert train.tolist() == _expected_train(n, test, horizon, embargo)
        appearances[test] += 1
    # Every observation is tested in C(N-1, k-1) splits: that many full backtest paths.
    assert np.all(appearances == sp.n_backtest_paths(n_groups, k))


def test_cpcv_with_one_test_group_is_purged_kfold() -> None:
    a = sp.combinatorial_purged_cv(47, n_groups=5, n_test_groups=1, label_horizon=2, embargo=1)
    b = sp.purged_kfold(47, n_splits=5, label_horizon=2, embargo=1)
    for (tr_a, te_a), (tr_b, te_b) in zip(a, b, strict=True):
        np.testing.assert_array_equal(tr_a, tr_b)
        np.testing.assert_array_equal(te_a, te_b)


def test_cpcv_explicit_example() -> None:
    # n = 12, 4 groups of 3, test groups (0, 2): test = [0,1,2] + [6,7,8]; horizon 1.
    # Purged: 3 (after group 0), 5 (before group 2), 9 (after group 2). Train = [4, 10, 11].
    splits = sp.combinatorial_purged_cv(12, n_groups=4, n_test_groups=2, label_horizon=1)
    train, test = splits[1]  # combinations in lexicographic order: (0,1), (0,2), ...
    assert test.tolist() == [0, 1, 2, 6, 7, 8]
    assert train.tolist() == [4, 10, 11]
    # Adjacent test groups (0, 1) are purged only at the outer edge.
    train01, test01 = splits[0]
    assert test01.tolist() == [0, 1, 2, 3, 4, 5]
    assert train01.tolist() == [7, 8, 9, 10, 11]


def test_cpcv_errors() -> None:
    with pytest.raises(StatsInputError, match="smaller"):
        sp.combinatorial_purged_cv(20, n_groups=4, n_test_groups=4, label_horizon=0)
    with pytest.raises(StatsInputError, match="exceed"):
        sp.combinatorial_purged_cv(3, n_groups=4, n_test_groups=2, label_horizon=0)
    with pytest.raises(StatsInputError, match="no training"):
        sp.combinatorial_purged_cv(12, n_groups=4, n_test_groups=2, label_horizon=3)
