# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Stationary-bootstrap inference: block-length selection, tests and intervals.

Sources
-------
- Politis, D. N. and Romano, J. P. (1994), "The Stationary Bootstrap", Journal of the
  American Statistical Association 89(428), 1303-1313. Resampling scheme (see
  :mod:`quantlab.engines.stats.resample`) and the closed form for the bootstrap variance
  of the sample mean used here for studentisation:
  ``n Var*(mean*) = C(0) + 2 sum_{i=1..n-1} (1 - i/n) (1 - p)^i C(i)`` with ``C(i)`` the
  circular autocovariance and ``p = 1/block``.
- Politis, D. N. and White, H. (2004), "Automatic Block-Length Selection for the
  Dependent Bootstrap", Econometric Reviews 23(1), 53-70; with Patton, A., Politis,
  D. N. and White, H. (2009), "Correction to 'Automatic Block-Length Selection for the
  Dependent Bootstrap'", Econometric Reviews 28(4), 372-375. The optimal expected block
  length for the stationary bootstrap is ``(2 G^2 / D_SB)^(1/3) n^(1/3)`` with
  ``D_SB = 2 g(0)^2`` (the corrected constant), ``G`` and ``g(0)`` estimated with the
  flat-top lag window. Tuning constants (``K_n = max(5, log10 n)``, band
  ``2 sqrt(log10(n)/n)``, ``M = 2 m_hat``, upper bound ``ceil(min(3 sqrt(n), n/3))``)
  follow Patton's reference code as implemented in ``arch.bootstrap.optimal_block_length``,
  which this module reproduces (tests compare to 1e-9).
- Studentised (bootstrap-t) tests and intervals: Hall, P. (1992), "The Bootstrap and
  Edgeworth Expansion", Springer; for dependent data Götze, F. and Künsch, H. R. (1996),
  "Second-order correctness of the blockwise bootstrap for stationary observations",
  Annals of Statistics 24(5), 1914-1933. The Sharpe-ratio studentisation by the delta
  method follows Ledoit, O. and Wolf, M. (2008), "Robust performance hypothesis testing
  with the Sharpe ratio", Journal of Empirical Finance 15(5), 850-859, adapted from their
  circular block bootstrap to the stationary bootstrap.

What the tests compute
----------------------
Let ``theta_hat`` be the statistic, ``se`` its standard error from the stationary
bootstrap variance formula above (delta method for the Sharpe ratio), and
``t = (theta_hat - null) / se``. Each resample gives ``t*_b = (theta*_b - theta_hat) /
se*_b``, with ``se*_b`` computed from the resample by the same formula. The p-value is
``(1 + #{t*_b >= t}) / (n_boot + 1)`` for "greater" (mirror image for "less";
``|t*_b| >= |t|`` for "two-sided"). The ``+1`` terms make the p-value valid and never
exactly zero. Confidence intervals are bootstrap-t: ``[theta_hat - q_hi se, theta_hat -
q_lo se]`` with ``q`` the ``k``-th smallest and ``k``-th largest ``t*``,
``k = floor((n_boot + 1) (1 - confidence) / 2)``; they are always two-sided and
equal-tailed at level ``confidence`` whatever the alternative.

Known limitations
-----------------
- Validity is asymptotic and requires weak dependence and enough finite moments (four
  for the mean of squared-type statistics such as the Sharpe ratio). Very heavy tails
  or near-unit-root dependence break it.
- The automatic block length is tuned for the sample mean. It is used unchanged for the
  Sharpe ratio.
- The automatic block length is itself an estimate and is erratic in short samples: for
  white noise with n = 50 it can come out anywhere from 1 to the upper bound of 17.
  Finite blocks understate long-run variance under positive autocorrelation, so the
  tests remain mildly liberal there (in the calibration suite, AR(1) with phi = 0.3 and
  n = 500 gives sizes of 4-6% at a nominal 5%; stronger dependence is worse).
- A series so short or so discrete that some resample is constant cannot be studentised;
  the functions raise :class:`StatsInputError` rather than drop those resamples.
- Memory is ``O(n_boot * n)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantlab.engines.stats.hac import as_1d, as_2d, check_alternative, check_confidence
from quantlab.engines.stats.resample import stationary_bootstrap_indices
from quantlab.engines.stats.types import Alternative, StatsInputError, TestResult

FloatArray = NDArray[np.float64]

_MIN_OBS_BLOCK = 11


def _optimal_blocks(x: FloatArray) -> FloatArray:
    """Politis-White stationary-bootstrap block length for each column of ``[T, K]``."""
    n, k = x.shape
    eps = x - x.mean(axis=0)
    b_max = math.ceil(min(3.0 * math.sqrt(n), n / 3.0))
    kn = max(5, int(math.log10(n)))
    m_max = math.ceil(math.sqrt(n)) + kn
    band = 2.0 * math.sqrt(math.log10(n) / n)

    acv = np.zeros((m_max + 1, k))
    abs_acorr = np.zeros((m_max + 1, k))
    for i in range(m_max + 1):
        head = eps[i + 1 :]
        tail = eps[: n - (i + 1)]
        v1 = np.einsum("tk,tk->k", head, head)
        v2 = np.einsum("tk,tk->k", tail, tail)
        cross = np.einsum("tk,tk->k", eps[i:], eps[: n - i])
        acv[i] = cross / n
        with np.errstate(divide="ignore", invalid="ignore"):
            abs_acorr[i] = np.abs(cross) / np.sqrt(v1 * v2)

    # m_hat: first lag from which K_n consecutive autocorrelations are inside the band.
    m_hat = np.full(k, -1, dtype=np.int64)
    for i in range(kn, m_max + 1):
        inside = np.all(abs_acorr[i - kn : i] < band, axis=0)
        m_hat = np.where((m_hat < 0) & inside, i - kn, m_hat)
    m = np.where(m_hat >= 0, np.minimum(2 * np.maximum(m_hat, 1), m_max), m_max)

    lag = np.arange(1, m_max + 1, dtype=np.float64)[:, None]
    ratio = lag / m[None, :]
    lam = np.where(ratio <= 0.5, 1.0, 2.0 * (1.0 - ratio))
    lam = np.where(ratio <= 1.0, lam, 0.0)
    g = np.sum(2.0 * lam * lag * acv[1:], axis=0)
    lr = acv[0] + np.sum(2.0 * lam * acv[1:], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (2.0 * g**2 / (2.0 * lr**2)) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    b = np.where(np.isfinite(b), b, float(b_max))
    return np.clip(b, 1.0, float(b_max))


def optimal_block_length(x: ArrayLike) -> float:
    """Automatic expected block length for the stationary bootstrap of the mean of ``x``.

    Politis and White (2004) with the Patton, Politis and White (2009) correction.
    Equals ``arch.bootstrap.optimal_block_length(x)["stationary"]`` except that the
    result is floored at 1 (a block length below one observation is not usable).
    Needs at least 11 observations.
    """
    arr = as_1d(x, min_obs=_MIN_OBS_BLOCK)
    return float(_optimal_blocks(arr.reshape(-1, 1))[0])


def resolve_block(x: FloatArray, block: float | None) -> float:
    """Return ``block`` if given, else the automatic length for ``x`` (``[T]`` or ``[T, K]``).

    For a matrix the automatic choice is the arithmetic mean of the per-column optimal
    lengths: rows must be resampled jointly with one block length to preserve
    cross-sectional dependence, and the mean is a simple compromise, not an optimality
    result. Pass ``block`` explicitly to override.
    """
    if block is not None:
        if not math.isfinite(block) or block < 1.0:
            raise StatsInputError("block must be a finite number >= 1")
        return float(block)
    mat = x.reshape(-1, 1) if x.ndim == 1 else x
    if mat.shape[0] < _MIN_OBS_BLOCK:
        raise StatsInputError(
            f"automatic block length needs at least {_MIN_OBS_BLOCK} observations"
        )
    return float(np.mean(_optimal_blocks(mat)))


def stationary_bootstrap_lrv(x: FloatArray, block: float) -> FloatArray:
    """Exact stationary-bootstrap variance of ``sqrt(n) * mean*`` for each row of ``x``.

    ``x`` is ``[..., n]``; the result has shape ``x.shape[:-1]``. Politis and Romano
    (1994): ``C(0) + 2 sum_{i=1..n-1} (1 - i/n) (1 - 1/block)^i C(i)`` with
    circular autocovariances ``C(i)``, computed from one FFT per row. Equivalently, in
    ordinary autocovariances ``R(i)``, the weights are
    ``(1 - i/n) r^i + (i/n) r^(n-i)`` (the form in which Hansen 2005 writes omega_k^2). ``block == 1``
    gives the variance with divisor ``n``.
    """
    n = x.shape[-1]
    d = x - x.mean(axis=-1, keepdims=True)
    spec = np.abs(np.fft.rfft(d, axis=-1)) ** 2
    # Symmetric lag weights w_i = a_i + a_{n-i}, a_i = (1 - i/n) r^i, w_0 = 1, so that the
    # variance is sum_i w_i C(i). By Parseval this equals a weighted sum of the
    # periodogram, which avoids the inverse transform.
    i = np.arange(n, dtype=np.float64)
    r = 1.0 - 1.0 / block
    w = (1.0 - i / n) * r**i + (i / n) * r ** (n - i)
    w[0] = 1.0
    kernel = np.fft.rfft(w).real
    mult = np.full(kernel.shape[0], 2.0)
    mult[0] = 1.0
    if n % 2 == 0:
        mult[-1] = 1.0
    return np.maximum(spec @ (mult * kernel) / (n * n), 0.0)


def _check_n_boot(n_boot: int) -> None:
    if isinstance(n_boot, bool) or int(n_boot) != n_boot or n_boot < 1:
        raise StatsInputError("n_boot must be a positive integer")


def bootstrap_statistic(
    x: ArrayLike,
    stat_fn: Callable[[FloatArray], float],
    *,
    n_boot: int = 2000,
    block: float | None = None,
    seed: int,
) -> tuple[float, FloatArray]:
    """Stationary-bootstrap distribution of an arbitrary statistic.

    ``x`` is ``[T]`` or ``[T, K]`` (rows are resampled jointly). Returns
    ``(stat_fn(x), draws)`` where ``draws[b] = stat_fn(x[idx_b])``. ``block=None`` uses
    :func:`resolve_block`. No hypothesis test is implied; non-finite values returned by
    ``stat_fn`` raise :class:`StatsInputError`.
    """
    _check_n_boot(n_boot)
    arr = np.asarray(x, dtype=np.float64)
    arr = as_1d(arr, min_obs=2) if arr.ndim == 1 else as_2d(arr, min_obs=2, allow_constant=True)
    b = resolve_block(arr, block)
    idx = stationary_bootstrap_indices(arr.shape[0], b, n_boot, np.random.default_rng(seed))
    theta = float(stat_fn(arr))
    draws = np.empty(n_boot, dtype=np.float64)
    for j in range(n_boot):
        draws[j] = float(stat_fn(arr[idx[j]]))
    if not math.isfinite(theta) or not np.all(np.isfinite(draws)):
        raise StatsInputError("stat_fn returned a non-finite value on the data or a resample")
    return theta, draws


def _bootstrap_t(
    t_obs: float, t_star: FloatArray, alternative: Alternative, confidence: float
) -> tuple[float, float, float]:
    """P-value and the two ``t*`` quantiles for the bootstrap-t interval."""
    n_boot = t_star.shape[0]
    if alternative == "greater":
        count = int(np.sum(t_star >= t_obs))
    elif alternative == "less":
        count = int(np.sum(t_star <= t_obs))
    else:
        count = int(np.sum(np.abs(t_star) >= abs(t_obs)))
    p = (1.0 + count) / (n_boot + 1.0)
    # Order statistics k = floor((B+1) a) and B + 1 - k: with these the equal-tailed
    # interval has exact nominal coverage for a pivotal statistic when (B+1) a is an
    # integer, and errs on the wide side otherwise (Hall 1992).
    a = (1.0 - confidence) / 2.0
    k = math.floor((n_boot + 1) * a + 1e-9)
    if k < 1:
        raise StatsInputError(
            f"n_boot={n_boot} is too small for a {confidence:.4g} interval; "
            f"need n_boot >= {math.ceil(1.0 / a) - 1}"
        )
    ordered = np.sort(t_star)
    return p, float(ordered[k - 1]), float(ordered[n_boot - k])


def mean_test(
    x: ArrayLike,
    *,
    null: float = 0.0,
    alternative: Alternative = "greater",
    n_boot: int = 2000,
    block: float | None = None,
    confidence: float = 0.95,
    seed: int,
) -> TestResult:
    """Studentised stationary-bootstrap test of the mean.

    Null hypothesis: ``E[x] = null`` (boundary of ``E[x] <= null`` for "greater").
    ``statistic`` is ``t = (mean - null) / se`` with ``se`` from
    :func:`stationary_bootstrap_lrv`. The p-value is the share of resamples (with the
    ``+1`` correction) whose recentred, re-studentised statistic
    ``(mean* - mean) / se*`` is at least as extreme as ``t``; see the module docstring.
    The interval is the two-sided bootstrap-t interval.
    """
    check_alternative(alternative)
    check_confidence(confidence)
    _check_n_boot(n_boot)
    arr = as_1d(x, min_obs=_MIN_OBS_BLOCK if block is None else 4)
    n = arr.shape[0]
    b = resolve_block(arr, block)
    idx = stationary_bootstrap_indices(n, b, n_boot, np.random.default_rng(seed))
    mean = float(arr.mean())
    se = math.sqrt(float(stationary_bootstrap_lrv(arr, b)) / n)
    xb = arr[idx]
    se_b = np.sqrt(stationary_bootstrap_lrv(xb, b) / n)
    if se <= 0.0 or np.any(se_b <= 0.0):
        raise StatsInputError(
            "a bootstrap resample is constant; the series is too short or too discrete "
            "for a studentised bootstrap"
        )
    t_obs = (mean - null) / se
    t_star = (xb.mean(axis=1) - mean) / se_b
    p, q_lo, q_hi = _bootstrap_t(t_obs, t_star, alternative, confidence)
    return TestResult(
        method="stationary_bootstrap_t_mean",
        estimate=mean,
        statistic=t_obs,
        p_value=p,
        ci_low=mean - q_hi * se,
        ci_high=mean - q_lo * se,
        confidence=confidence,
        alternative=alternative,
        n_obs=n,
        details={"block": b, "n_boot": float(n_boot), "se": se},
    )


def paired_difference_test(
    a: ArrayLike,
    b: ArrayLike,
    *,
    null: float = 0.0,
    alternative: Alternative = "greater",
    n_boot: int = 2000,
    block: float | None = None,
    confidence: float = 0.95,
    seed: int,
) -> TestResult:
    """Studentised stationary-bootstrap test of ``E[a - b] = null``.

    ``a`` and ``b`` are aligned per-period series. Pairs are resampled jointly; because
    the mean difference of a jointly resampled pair equals the mean of the resampled
    difference series, this is :func:`mean_test` applied to ``a - b`` (the automatic
    block length is chosen on the difference series).
    """
    av = as_1d(a, min_obs=4, name="a", allow_constant=True)
    bv = as_1d(b, min_obs=4, name="b", allow_constant=True)
    if av.shape != bv.shape:
        raise StatsInputError("a and b must have the same length")
    res = mean_test(
        av - bv,
        null=null,
        alternative=alternative,
        n_boot=n_boot,
        block=block,
        confidence=confidence,
        seed=seed,
    )
    return TestResult(
        method="stationary_bootstrap_t_paired_difference",
        estimate=res.estimate,
        statistic=res.statistic,
        p_value=res.p_value,
        ci_low=res.ci_low,
        ci_high=res.ci_high,
        confidence=res.confidence,
        alternative=res.alternative,
        n_obs=res.n_obs,
        details=res.details,
    )


def sharpe_and_se(x: FloatArray, block: float) -> tuple[FloatArray, FloatArray]:
    """Per-period Sharpe ratio (ddof=1) and delta-method SE for each row of ``[..., n]``.

    With ``d = x - mean`` and ``s`` the standard deviation, the influence function of
    the Sharpe ratio is ``y_t = d_t / s - SR (d_t^2 - mean(d^2)) / (2 s^2)`` and
    ``se = sqrt(LRV(y) / n)`` with the stationary-bootstrap kernel of mean block
    ``block``. Rows with zero variance give ``nan``.
    """
    n = x.shape[-1]
    mu = x.mean(axis=-1, keepdims=True)
    d = x - mu
    s = np.sqrt((d**2).sum(axis=-1, keepdims=True) / (n - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = mu / s
        y = d / s - sr * (d**2 - (d**2).mean(axis=-1, keepdims=True)) / (2.0 * s**2)
        se = np.sqrt(stationary_bootstrap_lrv(y, block) / n)
    return sr[..., 0], se


def sharpe_ci(
    x: ArrayLike,
    *,
    periods_per_year: float = 1.0,
    n_boot: int = 2000,
    block: float | None = None,
    confidence: float = 0.95,
    seed: int,
) -> TestResult:
    """Studentised stationary-bootstrap interval and one-sided test for the Sharpe ratio.

    ``estimate`` and the interval are ``sqrt(periods_per_year) * mean / std(ddof=1)``.
    Null hypothesis: the Sharpe ratio is ``<= 0``; ``statistic`` is ``SR / se`` and the
    p-value is ``(1 + #{(SR* - SR)/se* >= SR/se}) / (n_boot + 1)`` (alternative
    "greater"). The interval is two-sided bootstrap-t at level ``confidence``.

    Annualisation by ``sqrt(periods_per_year)`` is a unit change only; it does not
    correct for serial correlation (see Lo 2002 and
    :func:`quantlab.engines.stats.sharpe.annualised_sharpe_lo`).
    """
    check_confidence(confidence)
    _check_n_boot(n_boot)
    if not math.isfinite(periods_per_year) or periods_per_year <= 0.0:
        raise StatsInputError("periods_per_year must be positive")
    arr = as_1d(x, min_obs=_MIN_OBS_BLOCK if block is None else 4)
    n = arr.shape[0]
    b = resolve_block(arr, block)
    idx = stationary_bootstrap_indices(n, b, n_boot, np.random.default_rng(seed))
    sr_arr, se_arr = sharpe_and_se(arr, b)
    sr, se = float(sr_arr), float(se_arr)
    sr_b, se_b = sharpe_and_se(arr[idx], b)
    if not (math.isfinite(se) and se > 0.0) or not np.all(np.isfinite(se_b) & (se_b > 0.0)):
        raise StatsInputError(
            "a bootstrap resample has zero variance; the series is too short or too "
            "discrete for a studentised bootstrap of the Sharpe ratio"
        )
    t_obs = sr / se
    t_star = (sr_b - sr) / se_b
    p, q_lo, q_hi = _bootstrap_t(t_obs, t_star, "greater", confidence)
    scale = math.sqrt(periods_per_year)
    return TestResult(
        method="stationary_bootstrap_t_sharpe",
        estimate=sr * scale,
        statistic=t_obs,
        p_value=p,
        ci_low=(sr - q_hi * se) * scale,
        ci_high=(sr - q_lo * se) * scale,
        confidence=confidence,
        alternative="greater",
        n_obs=n,
        details={
            "block": b,
            "n_boot": float(n_boot),
            "se": se * scale,
            "periods_per_year": float(periods_per_year),
        },
    )
