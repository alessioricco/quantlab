# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Sharpe-ratio inference: standard errors, tests, comparison, PSR and deflated SR.

All Sharpe ratios here are per period (mean / standard deviation with ``ddof=1``)
unless a ``periods_per_year`` argument says otherwise.

Sources
-------
- Lo, A. W. (2002), "The Statistics of Sharpe Ratios", Financial Analysts Journal
  58(4), 36-52. IID standard error ``sqrt((1 + SR^2/2) / T)``; the GMM /
  delta-method standard error with a Newey-West long-run covariance for serially
  correlated returns (method ``"lo_hac"``); and the time-aggregation
  factor ``eta(q) = q / sqrt(q + 2 sum_{k=1..q-1} (q - k) rho_k)``.
- Mertens, E. (2002), "Comments on variance of the IID estimator in Lo (2002)", working
  paper; Opdyke, J. D. (2007), "Comparing Sharpe ratios: So where are the p-values?",
  Journal of Asset Management 8(5), 308-336. Non-normal standard error
  ``sqrt((1 + SR^2/2 - g3 SR + (g4 - 3) SR^2 / 4) / T)`` with skewness ``g3`` and
  (non-excess) kurtosis ``g4`` (method ``"opdyke"``).
- Ledoit, O. and Wolf, M. (2008), "Robust performance hypothesis testing with the Sharpe
  ratio", Journal of Empirical Finance 15(5), 850-859. HAC delta-method test of
  ``SR_a = SR_b`` (their HAC inference section): with ``v = (mu_a, mu_b, g_a, g_b)``,
  ``g = E[r^2]``, the difference is ``f(v) = mu_a / sqrt(g_a - mu_a^2) - mu_b /
  sqrt(g_b - mu_b^2)`` and ``se = sqrt(grad' Psi grad / T)`` with ``Psi`` the long-run
  covariance of ``(r_a, r_b, r_a^2, r_b^2)``.
- Bailey, D. H. and López de Prado, M. (2012), "The Sharpe Ratio Efficient Frontier",
  Journal of Risk 15(2), 3-44: probabilistic Sharpe ratio
  ``PSR(SR*) = Phi((SR - SR*) sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1) SR^2 / 4))``.
- Bailey, D. H. and López de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting
  for Selection Bias, Backtest Overfitting, and Non-Normality", Journal of Portfolio
  Management 40(5), 94-107: ``DSR = PSR(SR_0)`` with
  ``SR_0 = sqrt(V) ((1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)))``, ``V`` the
  cross-trial variance of Sharpe ratios, ``N`` the number of independent trials and
  ``gamma`` the Euler-Mascheroni constant.

Deviations and limitations
--------------------------
- Ledoit and Wolf estimate ``Psi`` with a prewhitened Parzen/QS kernel and Andrews'
  automatic bandwidth. This module uses the Bartlett kernel with the Newey-West lag rule
  from :mod:`quantlab.engines.stats.hac`. The delta-method quadratic form is computed as
  the scalar long-run variance of the influence-function series, which is algebraically
  identical to ``grad' Psi grad`` for a Bartlett ``Psi``.
- Ledoit and Wolf report that HAC inference for Sharpe ratios is liberal (over-rejects)
  in small samples with fat tails or strong dependence and recommend a studentised
  time-series bootstrap. Their bootstrap test of the difference is not implemented here;
  :func:`quantlab.engines.stats.bootstrap.sharpe_ci` is the studentised bootstrap for a
  single Sharpe ratio.
- ``"lo_iid"`` assumes IID normal returns and ``"opdyke"`` assumes IID returns with
  finite fourth moment (its variance estimate is consistent only with a finite eighth
  moment); neither accounts for serial correlation or volatility clustering. ``"lo_hac"``
  does, asymptotically, and shares the finite-sample size distortion of kernel HAC.
- PSR and DSR are based on the IID non-normal standard error. The deflated Sharpe ratio
  additionally relies on an extreme-value approximation for the expected maximum of
  ``N`` independent normal Sharpe estimates; with correlated trials use an effective
  number of trials. It is a probability-like score, not a p-value from a resampling
  test.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats as sps

from quantlab.engines.stats.hac import (
    as_1d,
    auto_lags,
    check_alternative,
    check_confidence,
    long_run_variance,
    normal_p_value,
)
from quantlab.engines.stats.types import Alternative, StatsInputError, TestResult

FloatArray = NDArray[np.float64]
SharpeSEMethod = Literal["opdyke", "lo_iid", "lo_hac"]

EULER_MASCHERONI = 0.5772156649015329

_MIN_OBS = 4


def sharpe_ratio(x: ArrayLike, periods_per_year: float = 1.0) -> float:
    """Sharpe ratio ``sqrt(periods_per_year) * mean / std(ddof=1)`` of excess returns."""
    if not math.isfinite(periods_per_year) or periods_per_year <= 0.0:
        raise StatsInputError("periods_per_year must be positive")
    arr = as_1d(x, min_obs=2)
    return float(arr.mean() / arr.std(ddof=1)) * math.sqrt(periods_per_year)


def _skew_kurt(arr: FloatArray) -> tuple[float, float]:
    """Moment estimators of skewness and (non-excess) kurtosis, divisor ``n``."""
    d = arr - arr.mean()
    m2 = float(np.mean(d**2))
    return float(np.mean(d**3)) / m2**1.5, float(np.mean(d**4)) / m2**2


def _sharpe_influence(arr: FloatArray) -> FloatArray:
    """Influence-function series of the Sharpe ratio (delta method on mean, variance)."""
    d = arr - arr.mean()
    s2 = float(np.mean(d**2))
    s = math.sqrt(s2)
    sr = float(arr.mean()) / s
    return d / s - sr * (d**2 - s2) / (2.0 * s2)


def sharpe_se(x: ArrayLike, *, method: SharpeSEMethod = "opdyke", lags: int | None = None) -> float:
    """Standard error of the per-period Sharpe ratio.

    ``"lo_iid"``: Lo (2002) under IID normal returns. ``"opdyke"``: Mertens/Opdyke,
    IID with skewness and kurtosis. ``"lo_hac"``: Lo's GMM standard error with a
    Newey-West long-run variance (``lags=None`` uses the rule of thumb); ``lags`` is
    ignored by the other methods.
    """
    arr = as_1d(x, min_obs=_MIN_OBS)
    n = arr.shape[0]
    sr = float(arr.mean() / arr.std(ddof=1))
    if method == "lo_iid":
        return math.sqrt((1.0 + 0.5 * sr**2) / n)
    if method == "opdyke":
        skew, kurt = _skew_kurt(arr)
        var = (1.0 + 0.5 * sr**2 - skew * sr + (kurt - 3.0) / 4.0 * sr**2) / n
        if not var > 0.0:
            raise StatsInputError("non-positive Sharpe variance estimate")
        return math.sqrt(var)
    if method == "lo_hac":
        n_lags = auto_lags(n) if lags is None else lags
        return math.sqrt(long_run_variance(_sharpe_influence(arr), n_lags) / n)
    raise StatsInputError(f"unknown method {method!r}")


def sharpe_test(
    x: ArrayLike,
    *,
    benchmark: float = 0.0,
    method: SharpeSEMethod = "opdyke",
    alternative: Alternative = "greater",
    confidence: float = 0.95,
    lags: int | None = None,
) -> TestResult:
    """z-test of the per-period Sharpe ratio against ``benchmark``.

    Null hypothesis: ``SR = benchmark`` (boundary of ``SR <= benchmark`` for "greater").
    ``statistic = (SR_hat - benchmark) / se`` with ``se`` from :func:`sharpe_se`; the
    p-value is its standard-normal tail probability in the direction of ``alternative``.
    The interval is two-sided normal. See the module docstring for what each ``method``
    assumes.
    """
    check_alternative(alternative)
    check_confidence(confidence)
    arr = as_1d(x, min_obs=_MIN_OBS)
    sr = float(arr.mean() / arr.std(ddof=1))
    se = sharpe_se(arr, method=method, lags=lags)
    z = (sr - benchmark) / se
    half = float(sps.norm.ppf(0.5 + confidence / 2.0)) * se
    return TestResult(
        method=f"sharpe_z_{method}",
        estimate=sr,
        statistic=z,
        p_value=normal_p_value(z, alternative),
        ci_low=sr - half,
        ci_high=sr + half,
        confidence=confidence,
        alternative=alternative,
        n_obs=arr.shape[0],
        details={"se": se, "benchmark": float(benchmark)},
    )


def sharpe_difference_test(
    a: ArrayLike,
    b: ArrayLike,
    *,
    lags: int | None = None,
    alternative: Alternative = "two-sided",
    confidence: float = 0.95,
) -> TestResult:
    """Ledoit-Wolf (2008) HAC test that two strategies have the same Sharpe ratio.

    ``a`` and ``b`` are aligned per-period excess returns. Null hypothesis:
    ``SR_a = SR_b``. ``estimate`` is ``SR_a - SR_b`` (variances with divisor ``T``, as in
    the paper), ``statistic`` is the estimate over its HAC delta-method standard error,
    and the p-value is the standard-normal tail probability. Bartlett kernel; see the
    module docstring for the deviation from the paper's kernel and for the known
    small-sample over-rejection.
    """
    check_alternative(alternative)
    check_confidence(confidence)
    av = as_1d(a, min_obs=_MIN_OBS, name="a")
    bv = as_1d(b, min_obs=_MIN_OBS, name="b")
    if av.shape != bv.shape:
        raise StatsInputError("a and b must have the same length")
    n = av.shape[0]
    mu_a, mu_b = float(av.mean()), float(bv.mean())
    g_a, g_b = float(np.mean(av**2)), float(np.mean(bv**2))
    va, vb = g_a - mu_a**2, g_b - mu_b**2
    diff = mu_a / math.sqrt(va) - mu_b / math.sqrt(vb)
    grad = (
        g_a / va**1.5,
        -g_b / vb**1.5,
        -0.5 * mu_a / va**1.5,
        0.5 * mu_b / vb**1.5,
    )
    # grad' (y_t - v_hat): scalar influence series whose long-run variance is grad' Psi grad.
    infl = (
        grad[0] * (av - mu_a)
        + grad[1] * (bv - mu_b)
        + grad[2] * (av**2 - g_a)
        + grad[3] * (bv**2 - g_b)
    )
    n_lags = auto_lags(n) if lags is None else lags
    se = math.sqrt(long_run_variance(infl, n_lags) / n)
    z = diff / se
    half = float(sps.norm.ppf(0.5 + confidence / 2.0)) * se
    return TestResult(
        method="sharpe_difference_ledoit_wolf_hac",
        estimate=diff,
        statistic=z,
        p_value=normal_p_value(z, alternative),
        ci_low=diff - half,
        ci_high=diff + half,
        confidence=confidence,
        alternative=alternative,
        n_obs=n,
        details={"se": se, "lags": float(n_lags)},
    )


def annualised_sharpe_lo(x: ArrayLike, q: int) -> float:
    """Sharpe ratio of ``q``-period returns implied by per-period data (Lo 2002).

    ``SR(q) = eta(q) * SR`` with ``eta(q) = q / sqrt(q + 2 sum_{k=1..q-1} (q-k) rho_k)``
    and ``rho_k`` the sample autocorrelations. With no autocorrelation this is the usual
    ``sqrt(q) * SR``; positive autocorrelation lowers it. Requires ``q < n``.
    """
    arr = as_1d(x, min_obs=_MIN_OBS)
    n = arr.shape[0]
    if isinstance(q, bool) or int(q) != q or q < 1 or q >= n:
        raise StatsInputError("q must be an integer with 1 <= q < n")
    d = arr - arr.mean()
    g0 = float(d @ d)
    denom = float(q)
    for k in range(1, q):
        denom += 2.0 * (q - k) * float(d[k:] @ d[: n - k]) / g0
    if not denom > 0.0:
        raise StatsInputError("estimated variance of aggregated returns is not positive")
    return q / math.sqrt(denom) * float(arr.mean() / arr.std(ddof=1))


def psr_from_moments(sr: float, sr_benchmark: float, n_obs: int, skew: float, kurt: float) -> float:
    """Probabilistic Sharpe ratio from summary moments (Bailey and López de Prado 2012).

    ``sr`` and ``sr_benchmark`` are per period; ``kurt`` is non-excess (3 for a normal).
    """
    if n_obs < 2:
        raise StatsInputError("need at least 2 observations")
    var = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if not (math.isfinite(var) and var > 0.0):
        raise StatsInputError("non-positive Sharpe variance term; moments are inconsistent")
    return float(sps.norm.cdf((sr - sr_benchmark) * math.sqrt(n_obs - 1.0) / math.sqrt(var)))


def probabilistic_sharpe_ratio(x: ArrayLike, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe ratio of ``x`` against a per-period benchmark Sharpe ratio.

    The approximate probability (IID, normal sampling distribution of the estimator)
    that the true Sharpe ratio exceeds ``sr_benchmark``; ``1 - PSR`` is the one-sided
    p-value of H0: ``SR <= sr_benchmark``. Does not account for serial correlation.
    """
    arr = as_1d(x, min_obs=_MIN_OBS)
    skew, kurt = _skew_kurt(arr)
    sr = float(arr.mean() / arr.std(ddof=1))
    return psr_from_moments(sr, sr_benchmark, arr.shape[0], skew, kurt)


def expected_max_sharpe(n_trials: float, sr_std: float) -> float:
    """Approximate expected maximum Sharpe ratio among ``n_trials`` skill-less trials.

    Bailey and López de Prado (2014), the expression for ``SR_0``:
    ``sr_std * ((1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e)))``. ``sr_std`` is the
    cross-trial standard deviation of Sharpe ratios, in the same units as the result.
    ``n_trials`` may be fractional (an effective number of trials). For ``N = 1`` the
    result is 0 (no selection).
    """
    if not math.isfinite(n_trials) or n_trials < 1.0:
        raise StatsInputError("n_trials must be >= 1")
    if not math.isfinite(sr_std) or sr_std < 0.0:
        raise StatsInputError("sr_std must be non-negative")
    if n_trials == 1.0:
        return 0.0
    g = EULER_MASCHERONI
    return sr_std * (
        (1.0 - g) * float(sps.norm.ppf(1.0 - 1.0 / n_trials))
        + g * float(sps.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    )


def deflated_sharpe_ratio(x: ArrayLike, *, n_trials: float, sr_std: float) -> float:
    """Deflated Sharpe ratio of the selected strategy's returns ``x``.

    ``PSR`` against ``expected_max_sharpe(n_trials, sr_std)``, where ``sr_std`` is the
    cross-trial standard deviation of per-period Sharpe ratios. Null hypothesis: the
    selected strategy has zero true Sharpe ratio and was the best of ``n_trials``
    independent skill-less trials; values above 0.95 reject it at the 5% level (the
    approximation is conservative in the simulations in the test suite).
    """
    return probabilistic_sharpe_ratio(x, expected_max_sharpe(n_trials, sr_std))


def deflated_sharpe_from_trials(x: ArrayLike, trial_sharpes: ArrayLike) -> float:
    """Deflated Sharpe ratio using every trial's per-period Sharpe ratio.

    ``n_trials = len(trial_sharpes)`` and ``sr_std`` is their sample standard deviation
    (``ddof=1``). The trials must include the selected one and every discarded one;
    leaving trials out overstates the result.
    """
    trials = np.asarray(trial_sharpes, dtype=np.float64)
    if trials.ndim != 1 or trials.shape[0] < 2:
        raise StatsInputError("trial_sharpes must be a 1-D array of at least 2 trials")
    if not np.all(np.isfinite(trials)):
        raise StatsInputError("trial_sharpes contains NaN or infinite values")
    return deflated_sharpe_ratio(
        x, n_trials=float(trials.shape[0]), sr_std=float(trials.std(ddof=1))
    )
