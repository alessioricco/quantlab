# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Calibration and power of the Newey-West mean test (slow)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps
from stats_sim import ar1, assert_rate, garch, rejection_rate

from quantlab.engines.stats import hac

N_REP = 2000
ALPHA = 0.05


def _sizes(data: np.ndarray, lags: int | None = None) -> tuple[float, float]:
    two = [hac.mean_test(x, lags=lags).p_value for x in data]
    one = [hac.mean_test(x, lags=lags, alternative="greater").p_value for x in data]
    return rejection_rate(two, ALPHA), rejection_rate(one, ALPHA)


@pytest.mark.parametrize(
    ("name", "seed"),
    [("iid_normal", 101), ("iid_student_t5", 102), ("garch", 103)],
)
def test_size_is_nominal_without_serial_correlation(name: str, seed: int) -> None:
    # Serially uncorrelated data, with and without fat tails and volatility clustering.
    rng = np.random.default_rng(seed)
    if name == "iid_normal":
        data = ar1((N_REP, 500), 0.0, rng)
    elif name == "iid_student_t5":
        data = ar1((N_REP, 500), 0.0, rng, df=5)
    else:
        data = garch((N_REP, 1000), rng)
    two, one = _sizes(data)
    assert_rate(two, ALPHA, N_REP, f"{name} two-sided")
    assert_rate(one, ALPHA, N_REP, f"{name} one-sided")


def test_size_is_nominal_under_ar1_with_an_adequate_bandwidth() -> None:
    # AR(1), phi = 0.3. Theory: the Bartlett estimate has relative bias
    # -(2 / (L+1)) sum_j j phi^j / (1 + 2 sum_j phi^j); with L = 20 that is -3%, i.e. a
    # standard error 1.6% too small, and with n = 4000 the estimate is precise. The test
    # should then be within tolerance of nominal.
    data = ar1((N_REP, 4000), 0.3, np.random.default_rng(104))
    two, one = _sizes(data, lags=20)
    assert_rate(two, ALPHA, N_REP, "AR(1) L=20 two-sided")
    assert_rate(one, ALPHA, N_REP, "AR(1) L=20 one-sided")


def test_default_bandwidth_over_rejects_under_ar1_as_theory_predicts() -> None:
    # Documented limitation (module docstring), pinned here rather than hidden: with the
    # rule-of-thumb lag the Bartlett sum is biased down under positive autocorrelation.
    # Population values for AR(1), phi = 0.3, n = 500 (L = 5):
    #   true LRV / variance      = (1 + phi) / (1 - phi)              = 1.857
    #   Bartlett-weighted target = 1 + 2 sum_{j<=5} (1 - j/6) phi^j   = 1.653
    # so the standard error is too small by sqrt(1.653 / 1.857) = 0.943 and a nominal 5%
    # two-sided test has size 2 * (1 - Phi(1.96 * 0.943)) = 6.4% before estimation noise.
    phi, n = 0.3, 500
    lags = hac.auto_lags(n)
    assert lags == 5
    target = 1 + 2 * sum((1 - j / (lags + 1)) * phi**j for j in range(1, lags + 1))
    ratio = math.sqrt(target / ((1 + phi) / (1 - phi)))
    predicted = 2 * float(sps.norm.sf(sps.norm.ppf(1 - ALPHA / 2) * ratio))
    assert predicted == pytest.approx(0.064, abs=0.002)
    data = ar1((N_REP, n), phi, np.random.default_rng(105))
    two, _ = _sizes(data)
    assert two > ALPHA
    assert_rate(two, predicted, N_REP, "AR(1) default lags, predicted distorted size")


def test_power_rises_with_effect_and_sample_size_and_matches_normal_theory() -> None:
    # IID N(delta, 1): the one-sided z-test has power Phi(delta sqrt(n) - z_0.95).
    rng = np.random.default_rng(106)
    powers: dict[tuple[int, float], float] = {}
    for n in (400, 1600):
        noise = ar1((N_REP, n), 0.0, rng)
        for delta in (0.025, 0.05, 0.1):
            p = [hac.mean_test(x + delta, alternative="greater").p_value for x in noise]
            powers[n, delta] = rejection_rate(p, ALPHA)
            expected = float(sps.norm.sf(sps.norm.ppf(1 - ALPHA) - delta * math.sqrt(n)))
            assert_rate(powers[n, delta], expected, N_REP, f"power n={n} delta={delta}")
    for n in (400, 1600):
        assert powers[n, 0.025] < powers[n, 0.05] < powers[n, 0.1]
    for delta in (0.025, 0.05, 0.1):
        assert powers[400, delta] < powers[1600, delta]
