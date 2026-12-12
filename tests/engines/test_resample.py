# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from quantlab.engines.stats.resample import stationary_bootstrap_indices
from quantlab.engines.stats.types import StatsInputError


def test_indices_shape_range_and_determinism() -> None:
    a = stationary_bootstrap_indices(50, 5.0, 20, np.random.default_rng(1))
    b = stationary_bootstrap_indices(50, 5.0, 20, np.random.default_rng(1))
    assert a.shape == (20, 50)
    assert a.min() >= 0
    assert a.max() < 50
    assert np.array_equal(a, b)


def test_blocks_are_consecutive_with_wraparound_and_mean_length() -> None:
    n, block = 400, 8.0
    idx = stationary_bootstrap_indices(n, block, 500, np.random.default_rng(2))
    step = (idx[:, 1:] - idx[:, :-1]) % n
    continued = step == 1
    # A fraction 1 - 1/block of transitions continue a block (plus 1/n chance by luck).
    expected = (1 - 1 / block) + (1 / block) * (1 / n)
    assert abs(continued.mean() - expected) < 0.005


def test_block_one_is_iid_uniform() -> None:
    idx = stationary_bootstrap_indices(10, 1.0, 20000, np.random.default_rng(3))
    freq = np.bincount(idx.ravel(), minlength=10) / idx.size
    assert np.allclose(freq, 0.1, atol=0.005)


@pytest.mark.parametrize(
    ("n", "block", "n_boot"), [(0, 2.0, 1), (5, 0.5, 1), (5, 2.0, 0), (5, np.nan, 1)]
)
def test_bad_inputs_raise(n: int, block: float, n_boot: int) -> None:
    with pytest.raises(StatsInputError):
        stationary_bootstrap_indices(n, block, n_boot, np.random.default_rng(0))
