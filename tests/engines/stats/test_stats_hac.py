# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Newey-West HAC: hand-computed values, statsmodels reference, edge cases."""

from __future__ import annotations

import math

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from quantlab.engines.stats import hac
from quantlab.engines.stats.types import StatsInputError


def _ar1(n: int, phi: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def test_auto_lags_rule_of_thumb() -> None:
    # floor(4 * (n/100)^(2/9)): n=100 -> 4; n=1000 -> floor(4 * 1.668) = 6;
    # n=250 -> floor(4 * 1.2258) = 4; capped at n - 1 for tiny samples.
    assert hac.auto_lags(100) == 4
    assert hac.auto_lags(1000) == 6
    assert hac.auto_lags(250) == 4
    assert hac.auto_lags(3) == 1
    with pytest.raises(StatsInputError):
        hac.auto_lags(1)


def test_long_run_variance_hand_computed() -> None:
    # x = [1, 3, 2, 6, 3], mean 3, d = [-2, 0, -1, 3, 0], n = 5.
    # g0 = (4 + 0 + 1 + 9 + 0) / 5 = 2.8
    # g1 = (0*-2 + -1*0 + 3*-1 + 0*3) / 5 = -0.6
    # g2 = (-1*-2 + 3*0 + 0*-1) / 5 = 0.4
    # L = 2: weights 1 - 1/3 = 2/3 and 1 - 2/3 = 1/3
    # LRV = 2.8 + 2 * (2/3 * -0.6 + 1/3 * 0.4) = 2.8 - 0.8 + 0.8/3 = 2.266666...
    x = [1.0, 3.0, 2.0, 6.0, 3.0]
    assert hac.long_run_variance(x, lags=0) == pytest.approx(2.8, abs=1e-14)
    assert hac.long_run_variance(x, lags=2) == pytest.approx(2.8 - 0.8 + 0.8 / 3, abs=1e-14)
    # L = 1: weight 1/2 -> 2.8 + 2 * 0.5 * -0.6 = 2.2
    assert hac.long_run_variance(x, lags=1) == pytest.approx(2.2, abs=1e-14)


def test_long_run_variance_recovers_ar1_population_value() -> None:
    # AR(1) with unit innovations: LRV = 1 / (1 - phi)^2 = 4 for phi = 0.5. With n = 200k
    # and L = 60 the Bartlett bias is about 2 phi / ((1 - phi^2) (L + 1)) = 2%.
    x = _ar1(200_000, 0.5, 5)
    assert hac.long_run_variance(x, lags=60) == pytest.approx(4.0, rel=0.06)


@pytest.mark.parametrize("lags", [0, 1, 4, 12])
def test_mean_test_matches_statsmodels_constant_regression(lags: int) -> None:
    x = _ar1(300, 0.4, 1) + 0.1
    ref = sm.OLS(x, np.ones_like(x)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False}
    )
    res = hac.mean_test(x, lags=lags)
    assert res.estimate == pytest.approx(float(ref.params[0]), abs=1e-12)
    assert res.details["se"] == pytest.approx(float(ref.bse[0]), rel=1e-10)
    assert res.statistic == pytest.approx(float(ref.tvalues[0]), rel=1e-10)
    assert res.p_value == pytest.approx(float(ref.pvalues[0]), rel=1e-8)
    lo, hi = ref.conf_int(alpha=0.05)[0]
    assert (res.ci_low, res.ci_high) == pytest.approx((lo, hi), rel=1e-8)
    assert res.n_obs == 300
    assert res.details["lags"] == lags


def test_mean_test_alternatives_and_null() -> None:
    x = _ar1(200, 0.2, 2) + 0.15
    two = hac.mean_test(x)
    greater = hac.mean_test(x, alternative="greater")
    less = hac.mean_test(x, alternative="less")
    assert two.details["lags"] == hac.auto_lags(200)
    assert greater.p_value + less.p_value == pytest.approx(1.0, abs=1e-12)
    assert two.p_value == pytest.approx(2 * min(greater.p_value, less.p_value), rel=1e-12)
    assert greater.p_value == pytest.approx(float(sps.norm.sf(two.statistic)), rel=1e-12)
    shifted = hac.mean_test(x, null=float(np.mean(x)))
    assert shifted.statistic == pytest.approx(0.0, abs=1e-12)
    assert shifted.p_value == pytest.approx(1.0, abs=1e-12)
    wide = hac.mean_test(x, confidence=0.99)
    assert wide.ci_low < two.ci_low < two.estimate < two.ci_high < wide.ci_high


def test_mean_test_statistic_is_scale_invariant() -> None:
    x = _ar1(150, 0.3, 3) + 0.05
    a = hac.mean_test(x, null=0.02)
    b = hac.mean_test(1000.0 * x, null=20.0)
    assert b.statistic == pytest.approx(a.statistic, rel=1e-10)
    assert b.p_value == pytest.approx(a.p_value, rel=1e-10)


@pytest.mark.parametrize("lags", [0, 3, 7])
def test_hac_ols_matches_statsmodels(lags: int) -> None:
    rng = np.random.default_rng(4)
    n = 250
    X = rng.standard_normal((n, 3))
    X[:, 1] += 0.5 * X[:, 0]
    y = 0.3 + X @ np.array([0.5, -0.2, 0.0]) + _ar1(n, 0.5, 6) * (1 + 0.5 * np.abs(X[:, 0]))
    ref = sm.OLS(y, sm.add_constant(X)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False}
    )
    res = hac.hac_ols(y, X, lags=lags)
    np.testing.assert_allclose(res.params, ref.params, rtol=0, atol=1e-10)
    np.testing.assert_allclose(res.se, ref.bse, rtol=1e-8)
    np.testing.assert_allclose(res.tvalues, ref.tvalues, rtol=1e-8)
    np.testing.assert_allclose(res.pvalues, ref.pvalues, rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(res.resid, ref.resid, atol=1e-10)
    assert res.r2 == pytest.approx(float(ref.rsquared), abs=1e-10)
    assert (res.nobs, res.lags) == (n, lags)


def test_hac_ols_small_sample_correction_is_not_applied() -> None:
    # statsmodels' use_correction=True scales the covariance by n / (n - k); we do not.
    rng = np.random.default_rng(8)
    n = 60
    x = rng.standard_normal(n)
    y = 1.0 + 0.5 * x + rng.standard_normal(n)
    corrected = sm.OLS(y, sm.add_constant(x)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 2, "use_correction": True}
    )
    res = hac.hac_ols(y, x, lags=2)
    np.testing.assert_allclose(res.se * math.sqrt(n / (n - 2)), corrected.bse, rtol=1e-8)


def test_hac_ols_without_constant_and_1d_regressor() -> None:
    rng = np.random.default_rng(9)
    x = rng.standard_normal(120)
    y = 0.7 * x + rng.standard_normal(120)
    ref = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
    res = hac.hac_ols(y, x, lags=4, add_constant=False)
    assert res.params.shape == (1,)
    np.testing.assert_allclose(res.se, ref.bse, rtol=1e-8)
    assert res.r2 == pytest.approx(float(ref.rsquared), abs=1e-10)  # uncentred


def test_hac_ols_default_lags() -> None:
    rng = np.random.default_rng(10)
    x = rng.standard_normal(500)
    y = x + rng.standard_normal(500)
    assert hac.hac_ols(y, x).lags == hac.auto_lags(500)


def test_input_errors() -> None:
    good = _ar1(50, 0.1, 7)
    with pytest.raises(StatsInputError, match="constant"):
        hac.mean_test(np.full(50, 0.01))
    with pytest.raises(StatsInputError, match="NaN"):
        hac.mean_test(np.r_[good, np.nan])
    with pytest.raises(StatsInputError, match="NaN"):
        hac.long_run_variance(np.r_[good, np.inf])
    with pytest.raises(StatsInputError, match="at least"):
        hac.mean_test([0.1, 0.2])
    with pytest.raises(StatsInputError, match="one-dimensional"):
        hac.mean_test(good.reshape(10, 5))
    with pytest.raises(StatsInputError, match="lags"):
        hac.mean_test(good, lags=50)
    with pytest.raises(StatsInputError, match="lags"):
        hac.long_run_variance(good, lags=-1)
    with pytest.raises(StatsInputError, match="alternative"):
        hac.mean_test(good, alternative="bigger")  # type: ignore[arg-type]
    with pytest.raises(StatsInputError, match="confidence"):
        hac.mean_test(good, confidence=1.0)


def test_hac_ols_input_errors() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal(40)
    y = rng.standard_normal(40)
    with pytest.raises(StatsInputError, match="collinear"):
        hac.hac_ols(y, np.column_stack([x, 2 * x]))
    with pytest.raises(StatsInputError, match="collinear"):
        hac.hac_ols(y, np.ones(40))  # constant regressor next to the intercept
    with pytest.raises(StatsInputError, match="rows"):
        hac.hac_ols(y, x[:-1])
    with pytest.raises(StatsInputError, match="NaN"):
        hac.hac_ols(y, np.where(np.arange(40) == 3, np.nan, x))
    with pytest.raises(StatsInputError, match="perfect fit"):
        hac.hac_ols(1.0 + 2.0 * x, x)
    with pytest.raises(StatsInputError, match="more observations"):
        hac.hac_ols(y[:3], rng.standard_normal((3, 3)))
