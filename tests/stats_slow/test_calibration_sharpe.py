# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Calibration and power of Sharpe-ratio tests, the Ledoit-Wolf comparison and PSR (slow)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps
from stats_sim import ar1, assert_rate, garch, rejection_rate

from quantlab.engines.stats import sharpe

N_REP = 2000
ALPHA = 0.05


def _size_and_coverage(
    data: np.ndarray, true_sr: float, method: str, lags: int | None = None
) -> tuple[float, float]:
    results = [
        sharpe.sharpe_test(x, benchmark=true_sr, method=method, alternative="two-sided", lags=lags)  # type: ignore[arg-type]
        for x in data
    ]
    size = rejection_rate([r.p_value for r in results], ALPHA)
    coverage = float(np.mean([r.ci_low <= true_sr <= r.ci_high for r in results]))
    return size, coverage


def _skewed(rng: np.random.Generator, n: int, sr: float) -> np.ndarray:
    """IID returns sr - (E - 1), E ~ Exp(1): mean sr, variance 1, skewness -2, kurtosis 9."""
    return sr - (rng.exponential(size=(N_REP, n)) - 1.0)


# ------------------------------------------------------------------------- single Sharpe ratio


@pytest.mark.parametrize("method", ["lo_iid", "opdyke", "lo_hac"])
def test_all_methods_are_calibrated_for_iid_normal_returns(method: str) -> None:
    data = ar1((N_REP, 1000), 0.0, np.random.default_rng(301)) + 0.1
    size, coverage = _size_and_coverage(data, 0.1, method)
    assert_rate(size, ALPHA, N_REP, f"{method} size")
    assert_rate(coverage, 0.95, N_REP, f"{method} coverage")


@pytest.mark.parametrize("method", ["opdyke", "lo_hac"])
def test_non_normal_methods_are_calibrated_for_skewed_fat_tailed_iid_returns(method: str) -> None:
    data = _skewed(np.random.default_rng(302), 1000, 0.3)
    size, coverage = _size_and_coverage(data, 0.3, method)
    assert_rate(size, ALPHA, N_REP, f"{method} size")
    assert_rate(coverage, 0.95, N_REP, f"{method} coverage")


def test_lo_iid_over_rejects_for_skewed_returns_as_theory_predicts() -> None:
    # Documented limitation of the normal-IID formula. With skewness -2, kurtosis 9 and
    # SR = 0.3 the true asymptotic variance factor (Mertens) is
    #   1 + SR^2/2 - g3 SR + (g4 - 3)/4 SR^2 = 1 + 0.045 + 0.6 + 0.135 = 1.78
    # against Lo's 1 + SR^2/2 = 1.045: the standard error is too small by
    # sqrt(1.045 / 1.78) = 0.766 and the 5% two-sided test has size
    # 2 (1 - Phi(1.96 * 0.766)) = 13.3%.
    ratio = math.sqrt(1.045 / 1.78)
    predicted = 2 * float(sps.norm.sf(sps.norm.ppf(0.975) * ratio))
    assert predicted == pytest.approx(0.133, abs=0.002)
    data = _skewed(np.random.default_rng(302), 1000, 0.3)
    size, _ = _size_and_coverage(data, 0.3, "lo_iid")
    assert_rate(size, predicted, N_REP, "lo_iid size under skewness")


def test_lo_hac_is_calibrated_under_ar1_and_iid_methods_are_not() -> None:
    # AR(1), phi = 0.3, SR = 0.1, n = 4000, Bartlett lag 20 (see the HAC calibration
    # tests for why this bandwidth and sample size).
    data = ar1((N_REP, 4000), 0.3, np.random.default_rng(303)) + 0.1
    size, coverage = _size_and_coverage(data, 0.1, "lo_hac", lags=20)
    assert_rate(size, ALPHA, N_REP, "lo_hac size under AR(1)")
    assert_rate(coverage, 0.95, N_REP, "lo_hac coverage under AR(1)")
    # Documented limitation of the IID formulas: serial correlation inflates the variance
    # of the mean by (1 + phi) / (1 - phi) = 1.857 (the SR^2 terms are negligible at
    # SR = 0.1), so the IID standard error is too small by 1 / sqrt(1.857) = 0.734 and
    # the size is 2 (1 - Phi(1.96 * 0.734)) = 15.0%.
    predicted = 2 * float(sps.norm.sf(sps.norm.ppf(0.975) / math.sqrt(1.3 / 0.7)))
    assert predicted == pytest.approx(0.150, abs=0.002)
    size_iid, _ = _size_and_coverage(data, 0.1, "opdyke")
    assert_rate(size_iid, predicted, N_REP, "opdyke size under AR(1)")


@pytest.mark.parametrize("method", ["opdyke", "lo_hac"])
def test_calibrated_under_garch_volatility_clustering(method: str) -> None:
    # Serially uncorrelated returns with GARCH(1,1) variance. At SR = 0.1 the Sharpe
    # variance is dominated by the mean, whose variance volatility clustering does not
    # change, so both methods should hold their size.
    data = garch((N_REP, 2000), np.random.default_rng(304)) + 0.1
    size, _ = _size_and_coverage(data, 0.1, method)
    assert_rate(size, ALPHA, N_REP, f"{method} size under GARCH")


def test_one_sided_test_and_psr_agree_and_are_calibrated_at_the_benchmark() -> None:
    data = ar1((N_REP, 500), 0.0, np.random.default_rng(305), df=6) + 0.05
    p = [sharpe.sharpe_test(x, benchmark=0.05).p_value for x in data]
    psr = np.array([sharpe.probabilistic_sharpe_ratio(x, 0.05) for x in data])
    assert_rate(rejection_rate(p, ALPHA), ALPHA, N_REP, "one-sided Sharpe test size")
    assert_rate(float(np.mean(psr > 0.95)), ALPHA, N_REP, "PSR > 0.95 rate at the benchmark")


def test_power_rises_with_sharpe_and_sample_size_and_matches_normal_theory() -> None:
    # IID normal: se = sqrt((1 + SR^2/2) / n); power of the one-sided 5% test is
    # Phi(SR / se - z_0.95).
    rng = np.random.default_rng(306)
    powers: dict[tuple[int, float], float] = {}
    for n in (250, 1000):
        noise = ar1((N_REP, n), 0.0, rng)
        for sr in (0.05, 0.1, 0.15):
            p = [sharpe.sharpe_test(x + sr).p_value for x in noise]
            powers[n, sr] = rejection_rate(p, ALPHA)
            se = math.sqrt((1 + sr**2 / 2) / n)
            expected = float(sps.norm.sf(sps.norm.ppf(0.95) - sr / se))
            assert_rate(powers[n, sr], expected, N_REP, f"power n={n} SR={sr}")
    for n in (250, 1000):
        assert powers[n, 0.05] < powers[n, 0.1] < powers[n, 0.15]
    for sr in (0.05, 0.1, 0.15):
        assert powers[250, sr] < powers[1000, sr]


# ------------------------------------------------------------------- difference of two Sharpes


def _pair(
    kind: str, n: int, rng: np.random.Generator, *, sr_a: float = 0.1, sr_b: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Two strategies with correlation 0.5, Sharpe ratios sr_a and sr_b, and volatilities
    1 and 2 (so equal Sharpe ratios do not mean equal means)."""
    shape = (N_REP, 2, n)
    if kind == "normal":
        z = ar1(shape, 0.0, rng)
    elif kind == "student_t6":
        z = ar1(shape, 0.0, rng, df=6)
    elif kind == "ar1":
        z = ar1(shape, 0.3, rng)
    elif kind == "garch":
        z = garch(shape, rng)
    else:
        raise AssertionError(kind)
    a = z[:, 0]
    b = 0.5 * z[:, 0] + math.sqrt(0.75) * z[:, 1]
    return sr_a + a, 2.0 * (sr_b + b)


@pytest.mark.parametrize(
    ("kind", "n", "lags", "seed"),
    [
        ("normal", 500, None, 311),
        ("student_t6", 1000, None, 312),
        ("garch", 2000, None, 313),
        ("ar1", 4000, 20, 314),
    ],
)
def test_ledoit_wolf_difference_test_size(kind: str, n: int, lags: int | None, seed: int) -> None:
    a, b = _pair(kind, n, np.random.default_rng(seed))
    results = [sharpe.sharpe_difference_test(a[i], b[i], lags=lags) for i in range(N_REP)]
    assert_rate(rejection_rate([r.p_value for r in results], ALPHA), ALPHA, N_REP, f"{kind} size")
    coverage = float(np.mean([r.ci_low <= 0.0 <= r.ci_high for r in results]))
    assert_rate(coverage, 0.95, N_REP, f"{kind} coverage")


def test_ledoit_wolf_power_rises_with_gap_and_sample_size_and_matches_theory() -> None:
    # IID bivariate normal, correlation rho = 0.5. Asymptotic variance of the difference
    # of two Sharpe ratios (Jobson and Korkie 1981 as corrected by Memmel 2003,
    # "Performance hypothesis testing with the Sharpe ratio", Finance Letters 1, 21-23):
    #   T Var = 2 - 2 rho + (SR_a^2 + SR_b^2 - 2 SR_a SR_b rho^2) / 2.
    # Two-sided power: Phi(d/se - z) + Phi(-d/se - z), z = 1.96.
    rng = np.random.default_rng(315)
    rho = 0.5
    powers: dict[tuple[int, float], float] = {}
    for n in (500, 2000):
        for sr_a in (0.15, 0.2):
            a, b = _pair("normal", n, rng, sr_a=sr_a, sr_b=0.1)
            p = [sharpe.sharpe_difference_test(a[i], b[i]).p_value for i in range(N_REP)]
            powers[n, sr_a] = rejection_rate(p, ALPHA)
            var = 2 - 2 * rho + (sr_a**2 + 0.1**2 - 2 * sr_a * 0.1 * rho**2) / 2
            shift = (sr_a - 0.1) / math.sqrt(var / n)
            z = float(sps.norm.ppf(0.975))
            expected = float(sps.norm.sf(z - shift) + sps.norm.cdf(-z - shift))
            assert_rate(powers[n, sr_a], expected, N_REP, f"power n={n} SR_a={sr_a}")
    assert powers[500, 0.15] < powers[500, 0.2] < powers[2000, 0.2]
    assert powers[500, 0.15] < powers[2000, 0.15] < powers[2000, 0.2]
