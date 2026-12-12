# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Sharpe-ratio inference: worked examples, matrix-form recomputation, invariances."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps

from quantlab.engines.stats import hac, sharpe
from quantlab.engines.stats.types import StatsInputError


def _returns(n: int, seed: int, *, mean: float = 0.05, phi: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_t(6, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x + mean


def _bartlett_cov(m: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West long-run covariance matrix of the columns of m (explicit loops)."""
    n = m.shape[0]
    d = m - m.mean(axis=0)
    psi = d.T @ d / n
    for j in range(1, lags + 1):
        g = d[j:].T @ d[:-j] / n
        psi += (1 - j / (lags + 1)) * (g + g.T)
    return psi


# ----------------------------------------------------------------------------- point estimate


def test_sharpe_ratio_hand_computed() -> None:
    # x = [1, 3, -1, 2, 0] %: mean 1%; deviations [0, 2, -2, 1, -1] %;
    # sum of squares 10 %^2; variance (ddof=1) 2.5 %^2; std = 1.5811388 %;
    # SR = 1 / 1.5811388 = 0.6324555; annualised with 252 periods: * sqrt(252).
    x = np.array([0.01, 0.03, -0.01, 0.02, 0.00])
    assert sharpe.sharpe_ratio(x) == pytest.approx(1 / math.sqrt(2.5), rel=1e-12)
    assert sharpe.sharpe_ratio(x, 252) == pytest.approx(math.sqrt(252 / 2.5), rel=1e-12)
    assert sharpe.sharpe_ratio(1000 * x) == pytest.approx(sharpe.sharpe_ratio(x), rel=1e-12)
    assert sharpe.sharpe_ratio(-x) == pytest.approx(-sharpe.sharpe_ratio(x), rel=1e-12)


# ----------------------------------------------------------------------------- standard errors


def test_lo_iid_standard_error_hand_computed() -> None:
    # Same series: SR^2 = 0.4, so SE = sqrt((1 + 0.4/2) / 5) = sqrt(0.24) = 0.4898979.
    x = np.array([0.01, 0.03, -0.01, 0.02, 0.00])
    assert sharpe.sharpe_se(x, method="lo_iid") == pytest.approx(math.sqrt(0.24), rel=1e-12)


def test_opdyke_standard_error_matches_formula_with_scipy_moments() -> None:
    x = _returns(800, 1, mean=0.2)
    sr = x.mean() / x.std(ddof=1)
    g3 = float(sps.skew(x))
    g4 = float(sps.kurtosis(x, fisher=False))
    expected = math.sqrt((1 + sr**2 / 2 - g3 * sr + (g4 - 3) / 4 * sr**2) / 800)
    assert sharpe.sharpe_se(x, method="opdyke") == pytest.approx(expected, rel=1e-12)


def test_opdyke_reduces_to_lo_for_normal_moments() -> None:
    # Skewness 0 and kurtosis 3 make the two formulas coincide; a large normal sample
    # has moments close to that.
    x = np.random.default_rng(2).standard_normal(200_000) + 0.3
    assert sharpe.sharpe_se(x, method="opdyke") == pytest.approx(
        sharpe.sharpe_se(x, method="lo_iid"), rel=5e-3
    )


@pytest.mark.parametrize("lags", [0, 3, 8])
def test_lo_hac_matches_gmm_delta_method_in_matrix_form(lags: int) -> None:
    # Lo (2002): moments (mu, sigma^2); gradient of mu/sigma is (1/sigma, -mu/(2 sigma^3));
    # V = grad' Psi grad with Psi the long-run covariance of (r - mu, (r - mu)^2 - sigma^2).
    x = _returns(400, 3, mean=0.1, phi=0.3)
    mu, s2 = x.mean(), x.var()
    psi = _bartlett_cov(np.column_stack([x - mu, (x - mu) ** 2]), lags)
    grad = np.array([1 / math.sqrt(s2), -mu / (2 * s2**1.5)])
    expected = math.sqrt(grad @ psi @ grad / 400)
    assert sharpe.sharpe_se(x, method="lo_hac", lags=lags) == pytest.approx(expected, rel=1e-10)


def test_lo_hac_without_lags_is_the_opdyke_variance() -> None:
    # With no autocovariance terms the GMM variance is 1 - g3 SR + (g4 - 1)/4 SR^2,
    # identical to Mertens/Opdyke up to ddof conventions (O(1/n)).
    x = _returns(5000, 4, mean=0.15)
    assert sharpe.sharpe_se(x, method="lo_hac", lags=0) == pytest.approx(
        sharpe.sharpe_se(x, method="opdyke"), rel=1e-3
    )
    assert sharpe.sharpe_se(x, method="lo_hac") == pytest.approx(
        sharpe.sharpe_se(x, method="lo_hac", lags=hac.auto_lags(5000)), rel=1e-12
    )


@pytest.mark.parametrize("method", ["opdyke", "lo_iid", "lo_hac"])
def test_standard_errors_are_scale_invariant(method: str) -> None:
    x = _returns(300, 5)
    assert sharpe.sharpe_se(250.0 * x, method=method) == pytest.approx(  # type: ignore[arg-type]
        sharpe.sharpe_se(x, method=method),  # type: ignore[arg-type]
        rel=1e-10,
    )


# ------------------------------------------------------------------------------------- tests


def test_sharpe_test_statistic_p_value_and_interval() -> None:
    x = _returns(500, 6, mean=0.1)
    sr = sharpe.sharpe_ratio(x)
    se = sharpe.sharpe_se(x, method="opdyke")
    res = sharpe.sharpe_test(x, benchmark=0.02)
    assert res.estimate == pytest.approx(sr)
    assert res.statistic == pytest.approx((sr - 0.02) / se)
    assert res.p_value == pytest.approx(float(sps.norm.sf(res.statistic)))
    assert (res.ci_low, res.ci_high) == pytest.approx((sr - 1.959964 * se, sr + 1.959964 * se))
    assert res.alternative == "greater"
    two = sharpe.sharpe_test(x, benchmark=0.02, alternative="two-sided")
    less = sharpe.sharpe_test(x, benchmark=0.02, alternative="less")
    assert res.p_value + less.p_value == pytest.approx(1.0)
    assert two.p_value == pytest.approx(2 * min(res.p_value, less.p_value))
    scaled = sharpe.sharpe_test(40.0 * x, benchmark=0.02)
    assert scaled.p_value == pytest.approx(res.p_value, rel=1e-9)
    assert sharpe.sharpe_test(x, method="lo_hac", lags=5).details["se"] == pytest.approx(
        sharpe.sharpe_se(x, method="lo_hac", lags=5)
    )


@pytest.mark.parametrize("lags", [0, 4])
def test_sharpe_difference_matches_ledoit_wolf_matrix_form(lags: int) -> None:
    # Ledoit and Wolf (2008), HAC inference: v = (mu_a, mu_b, g_a, g_b), g = E[r^2];
    # grad = (g_a / (g_a - mu_a^2)^1.5, -g_b / (g_b - mu_b^2)^1.5,
    #         -mu_a / (2 (g_a - mu_a^2)^1.5), mu_b / (2 (g_b - mu_b^2)^1.5));
    # se = sqrt(grad' Psi grad / T), Psi = long-run covariance of (r_a, r_b, r_a^2, r_b^2).
    # No published numerical example was available to reproduce; this is an independent
    # recomputation in the paper's matrix form (the implementation uses the equivalent
    # scalar influence-function series).
    a = _returns(350, 7, mean=0.10, phi=0.2)
    b = 0.5 * a + _returns(350, 8, mean=0.02)
    n = 350
    mu_a, mu_b, g_a, g_b = a.mean(), b.mean(), np.mean(a**2), np.mean(b**2)
    psi = _bartlett_cov(np.column_stack([a, b, a**2, b**2]), lags)
    grad = np.array(
        [
            g_a / (g_a - mu_a**2) ** 1.5,
            -g_b / (g_b - mu_b**2) ** 1.5,
            -0.5 * mu_a / (g_a - mu_a**2) ** 1.5,
            0.5 * mu_b / (g_b - mu_b**2) ** 1.5,
        ]
    )
    se = math.sqrt(grad @ psi @ grad / n)
    diff = mu_a / a.std() - mu_b / b.std()
    res = sharpe.sharpe_difference_test(a, b, lags=lags)
    assert res.estimate == pytest.approx(diff, rel=1e-12)
    assert res.details["se"] == pytest.approx(se, rel=1e-9)
    assert res.statistic == pytest.approx(diff / se, rel=1e-9)
    assert res.p_value == pytest.approx(2 * float(sps.norm.sf(abs(diff / se))), rel=1e-8)


def test_sharpe_difference_symmetry_and_scale_invariance() -> None:
    a = _returns(400, 9, mean=0.12)
    b = 0.3 * a + _returns(400, 10, mean=0.0)
    ab = sharpe.sharpe_difference_test(a, b)
    ba = sharpe.sharpe_difference_test(b, a)
    assert ba.estimate == pytest.approx(-ab.estimate, rel=1e-12)
    assert ba.p_value == pytest.approx(ab.p_value, rel=1e-10)
    scaled = sharpe.sharpe_difference_test(7.0 * a, 0.01 * b)
    assert scaled.estimate == pytest.approx(ab.estimate, rel=1e-10)
    assert scaled.p_value == pytest.approx(ab.p_value, rel=1e-8)
    assert ab.details["lags"] == hac.auto_lags(400)
    one_sided = sharpe.sharpe_difference_test(a, b, alternative="greater")
    assert one_sided.p_value == pytest.approx(float(sps.norm.sf(ab.statistic)))


def test_sharpe_difference_of_a_leveraged_copy_is_undefined() -> None:
    # b = 2a has exactly the same Sharpe ratio; the difference is identically zero with
    # zero variance, so there is nothing to test.
    a = _returns(200, 11)
    with pytest.raises(StatsInputError):
        sharpe.sharpe_difference_test(a, 2.0 * a)


# --------------------------------------------------------------------- Lo time aggregation


def test_lo_aggregation_factor_hand_computed_and_limits() -> None:
    x = _returns(3000, 12, mean=0.05, phi=0.4)
    sr = sharpe.sharpe_ratio(x)
    assert sharpe.annualised_sharpe_lo(x, 1) == pytest.approx(sr, rel=1e-12)
    # q = 3: eta = 3 / sqrt(3 + 2 (2 rho_1 + rho_2)), sample autocorrelations rho_k.
    d = x - x.mean()
    rho1 = (d[1:] @ d[:-1]) / (d @ d)
    rho2 = (d[2:] @ d[:-2]) / (d @ d)
    expected = 3 / math.sqrt(3 + 2 * (2 * rho1 + rho2)) * sr
    assert sharpe.annualised_sharpe_lo(x, 3) == pytest.approx(expected, rel=1e-12)
    # Positive autocorrelation: aggregated Sharpe is below the sqrt(q) rule.
    assert sharpe.annualised_sharpe_lo(x, 12) < math.sqrt(12) * sr
    # AR(1), phi = 0.4, q = 12: eta = 12 / sqrt(12 + 2 sum_{k=1..11} (12 - k) 0.4^k).
    pop = 12 / math.sqrt(12 + 2 * sum((12 - k) * 0.4**k for k in range(1, 12)))
    long = _returns(200_000, 19, mean=0.05, phi=0.4)
    assert sharpe.annualised_sharpe_lo(long, 12) / sharpe.sharpe_ratio(long) == pytest.approx(
        pop, rel=0.02
    )
    white = np.random.default_rng(13).standard_normal(50_000) + 0.1
    assert sharpe.annualised_sharpe_lo(white, 12) == pytest.approx(
        math.sqrt(12) * sharpe.sharpe_ratio(white), rel=0.02
    )


# ------------------------------------------------------------------------------- PSR and DSR


def test_deflated_sharpe_worked_example_from_bailey_lopez_de_prado_2014() -> None:
    # The paper's numerical example: best of N = 100 trials has annualised SR 2.5 on
    # T = 1250 daily observations (250 per year), variance of trial Sharpe ratios 0.5
    # (annualised), skewness -3, kurtosis 10. The paper reports SR_0 = 0.1132 (daily)
    # and DSR = 0.9004. Arithmetic, verified here independently of the implementation:
    #   sr_std = sqrt(0.5 / 250) = 0.0447214
    #   Phi^-1(1 - 1/100) = 2.326348;  Phi^-1(1 - 1/(100 e)) = 2.680206 (approx.)
    #   SR_0 = 0.0447214 * (0.4227843 * 2.326348 + 0.5772157 * 2.680...) = 0.11317
    #   SR = 2.5 / sqrt(250) = 0.1581139
    #   z = (0.1581139 - 0.11317) * sqrt(1249) / sqrt(1 + 3 * 0.1581139 + (9/4) * 0.025)
    #     = 0.044942 * 35.3412 / 1.237170 = 1.2838
    #   DSR = Phi(1.2838) = 0.9004
    sr_std = math.sqrt(0.5 / 250)
    sr0 = sharpe.expected_max_sharpe(100, sr_std)
    by_hand = sr_std * (
        (1 - 0.5772156649) * sps.norm.ppf(1 - 1 / 100)
        + 0.5772156649 * sps.norm.ppf(1 - 1 / (100 * math.e))
    )
    assert sr0 == pytest.approx(by_hand, rel=1e-9)
    assert sr0 == pytest.approx(0.1132, abs=5e-5)
    sr = 2.5 / math.sqrt(250)
    z = (sr - sr0) * math.sqrt(1249) / math.sqrt(1 + 3 * sr + 2.25 * sr**2)
    dsr = sharpe.psr_from_moments(sr, sr0, 1250, -3.0, 10.0)
    assert dsr == pytest.approx(float(sps.norm.cdf(z)), rel=1e-12)
    assert dsr == pytest.approx(0.9004, abs=5e-5)


def test_expected_max_sharpe_against_simulated_maximum_of_normals() -> None:
    # Brute force: the mean of the maximum of N independent N(0, s^2) draws. The paper's
    # formula is an extreme-value approximation, accurate to about 1% for N >= 100.
    rng = np.random.default_rng(14)
    for n_trials in (100, 1000):
        simulated = float(rng.standard_normal((20_000, n_trials)).max(axis=1).mean()) * 0.05
        assert sharpe.expected_max_sharpe(n_trials, 0.05) == pytest.approx(simulated, rel=0.015)
    assert sharpe.expected_max_sharpe(1, 0.05) == 0.0
    values = [sharpe.expected_max_sharpe(n, 0.05) for n in (2, 5, 10, 50, 200.5, 1000)]
    assert values == sorted(values)
    assert values[0] > 0
    assert sharpe.expected_max_sharpe(100, 0.0) == 0.0
    assert sharpe.expected_max_sharpe(100, 0.1) == pytest.approx(
        2 * sharpe.expected_max_sharpe(100, 0.05)
    )


def test_probabilistic_sharpe_ratio_from_data_uses_sample_moments() -> None:
    x = _returns(600, 15, mean=0.08)
    sr = x.mean() / x.std(ddof=1)
    g3, g4 = float(sps.skew(x)), float(sps.kurtosis(x, fisher=False))
    z = (sr - 0.01) * math.sqrt(599) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    assert sharpe.probabilistic_sharpe_ratio(x, 0.01) == pytest.approx(
        float(sps.norm.cdf(z)), rel=1e-10
    )
    assert sharpe.probabilistic_sharpe_ratio(x, sr) == pytest.approx(0.5)
    assert sharpe.probabilistic_sharpe_ratio(5.0 * x, 0.01) == pytest.approx(
        sharpe.probabilistic_sharpe_ratio(x, 0.01), rel=1e-9
    )
    # PSR against zero is one minus the one-sided p-value of an Opdyke-type z-test
    # (which uses T rather than T - 1): close, not identical.
    assert 1 - sharpe.probabilistic_sharpe_ratio(x) == pytest.approx(
        sharpe.sharpe_test(x).p_value, abs=2e-3
    )


def test_deflated_sharpe_ratio_properties() -> None:
    x = _returns(750, 16, mean=0.12)
    psr0 = sharpe.probabilistic_sharpe_ratio(x)
    assert sharpe.deflated_sharpe_ratio(x, n_trials=1, sr_std=0.05) == pytest.approx(psr0)
    values = [sharpe.deflated_sharpe_ratio(x, n_trials=n, sr_std=0.05) for n in (2, 10, 100, 1000)]
    assert values == sorted(values, reverse=True)
    assert values[0] < psr0
    assert sharpe.deflated_sharpe_ratio(x, n_trials=50, sr_std=0.08) < sharpe.deflated_sharpe_ratio(
        x, n_trials=50, sr_std=0.04
    )
    trials = np.random.default_rng(17).normal(0.0, 0.04, 30)
    assert sharpe.deflated_sharpe_from_trials(x, trials) == pytest.approx(
        sharpe.deflated_sharpe_ratio(x, n_trials=30, sr_std=float(trials.std(ddof=1)))
    )


# -------------------------------------------------------------------------------- edge cases


def test_input_errors() -> None:
    good = _returns(100, 18)
    for fn in (
        sharpe.sharpe_ratio,
        sharpe.sharpe_se,
        sharpe.sharpe_test,
        sharpe.probabilistic_sharpe_ratio,
        lambda v: sharpe.deflated_sharpe_ratio(v, n_trials=10, sr_std=0.1),
        lambda v: sharpe.sharpe_difference_test(v, good),
        lambda v: sharpe.annualised_sharpe_lo(v, 2),
    ):
        with pytest.raises(StatsInputError, match="constant"):
            fn(np.full(100, 0.01))
        with pytest.raises(StatsInputError, match="NaN"):
            fn(np.where(np.arange(100) == 5, np.nan, good))
        with pytest.raises(StatsInputError, match="at least"):
            fn(good[:1])
    with pytest.raises(StatsInputError, match="same length"):
        sharpe.sharpe_difference_test(good, good[:-1] * 2)
    with pytest.raises(StatsInputError, match="method"):
        sharpe.sharpe_se(good, method="magic")  # type: ignore[arg-type]
    with pytest.raises(StatsInputError, match="periods_per_year"):
        sharpe.sharpe_ratio(good, -1.0)
    with pytest.raises(StatsInputError, match="n_trials"):
        sharpe.expected_max_sharpe(0, 0.1)
    with pytest.raises(StatsInputError, match="sr_std"):
        sharpe.expected_max_sharpe(10, -0.1)
    with pytest.raises(StatsInputError, match="q must"):
        sharpe.annualised_sharpe_lo(good, 100)
    with pytest.raises(StatsInputError, match="at least 2 trials"):
        sharpe.deflated_sharpe_from_trials(good, [0.1])
    with pytest.raises(StatsInputError, match="NaN"):
        sharpe.deflated_sharpe_from_trials(good, [0.1, float("nan")])
    with pytest.raises(StatsInputError, match="inconsistent"):
        sharpe.psr_from_moments(1.0, 0.0, 100, 5.0, 3.0)  # 1 - 5 + 0.5 < 0
