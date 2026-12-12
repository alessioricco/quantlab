# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Calibration, coverage and power of the studentised stationary bootstrap (slow)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps
from stats_sim import ar1, assert_rate, garch, rejection_rate

from quantlab.engines.stats import bootstrap as bs

N_REP = 1000
N_BOOT = 399  # (399 + 1) * 0.025 = 10: the interval's order statistics are exact
ALPHA = 0.05


def _data(name: str, rng: np.random.Generator) -> np.ndarray:
    if name == "iid_normal":
        return ar1((N_REP, 200), 0.0, rng)
    if name == "ar1_0.3":
        return ar1((N_REP, 500), 0.3, rng)
    if name == "iid_student_t5":
        return ar1((N_REP, 500), 0.0, rng, df=5)
    if name == "garch":
        return garch((N_REP, 500), rng)
    raise AssertionError(name)


@pytest.mark.parametrize(
    ("name", "seed"),
    [("iid_normal", 201), ("ar1_0.3", 202), ("iid_student_t5", 203), ("garch", 204)],
)
def test_mean_test_size_and_interval_coverage(name: str, seed: int) -> None:
    # True mean 0. One-sided test of H0: mean <= 0 at 5%, and the 95% bootstrap-t
    # interval, with the automatic block length.
    data = _data(name, np.random.default_rng(seed))
    results = [bs.mean_test(x, n_boot=N_BOOT, seed=seed * 10_000 + i) for i, x in enumerate(data)]
    size = rejection_rate([r.p_value for r in results], ALPHA)
    coverage = float(np.mean([r.ci_low <= 0.0 <= r.ci_high for r in results]))
    assert_rate(size, ALPHA, N_REP, f"{name} size")
    assert_rate(coverage, 0.95, N_REP, f"{name} coverage")


def test_paired_difference_size_with_correlated_dependent_series() -> None:
    # Two AR(1) series sharing a common component, equal means: H0 is true.
    rng = np.random.default_rng(205)
    common = ar1((N_REP, 300), 0.3, rng)
    a = common + 0.5 * ar1((N_REP, 300), 0.3, rng) + 0.1
    b = common + 0.5 * ar1((N_REP, 300), 0.0, rng) + 0.1
    p = [
        bs.paired_difference_test(
            a[i], b[i], alternative="two-sided", n_boot=N_BOOT, seed=2_050_000 + i
        ).p_value
        for i in range(N_REP)
    ]
    assert_rate(rejection_rate(p, ALPHA), ALPHA, N_REP, "paired difference size")


@pytest.mark.parametrize(
    ("name", "seed"),
    [("iid_normal", 211), ("ar1_0.3", 212), ("iid_student_t5", 213), ("garch", 214)],
)
def test_sharpe_interval_coverage(name: str, seed: int) -> None:
    # Unit-variance noise plus a mean of 0.1: the true per-period Sharpe ratio is 0.1.
    data = _data(name, np.random.default_rng(seed)) + 0.1
    results = [bs.sharpe_ci(x, n_boot=N_BOOT, seed=seed * 10_000 + i) for i, x in enumerate(data)]
    coverage = float(np.mean([r.ci_low <= 0.1 <= r.ci_high for r in results]))
    assert_rate(coverage, 0.95, N_REP, f"{name} Sharpe coverage")


@pytest.mark.parametrize(("name", "seed"), [("ar1_0.3", 221), ("garch", 222)])
def test_sharpe_test_size_at_zero_sharpe(name: str, seed: int) -> None:
    data = _data(name, np.random.default_rng(seed))
    p = [bs.sharpe_ci(x, n_boot=N_BOOT, seed=seed * 10_000 + i).p_value for i, x in enumerate(data)]
    assert_rate(rejection_rate(p, ALPHA), ALPHA, N_REP, f"{name} Sharpe test size")


def test_mean_test_power_rises_with_effect_and_sample_size() -> None:
    # IID N(delta, 1). The bootstrap-t test should have about the power of the z-test,
    # Phi(delta sqrt(n) - z_0.95).
    n_rep = 500
    rng = np.random.default_rng(231)
    powers: dict[tuple[int, float], float] = {}
    for n in (100, 400):
        noise = ar1((n_rep, n), 0.0, rng)
        for delta in (0.075, 0.15):
            p = [
                bs.mean_test(x + delta, n_boot=199, seed=2_310_000 + i).p_value
                for i, x in enumerate(noise)
            ]
            powers[n, delta] = rejection_rate(p, ALPHA)
            expected = float(sps.norm.sf(sps.norm.ppf(1 - ALPHA) - delta * math.sqrt(n)))
            assert_rate(powers[n, delta], expected, n_rep, f"power n={n} delta={delta}")
    assert powers[100, 0.075] < powers[100, 0.15] < powers[400, 0.15]
    assert powers[100, 0.075] < powers[400, 0.075] < powers[400, 0.15]
