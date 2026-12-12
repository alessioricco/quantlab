# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Heteroskedasticity- and autocorrelation-consistent (HAC) inference, Bartlett kernel.

Sources
-------
- Newey, W. K. and West, K. D. (1987), "A Simple, Positive Semi-Definite,
  Heteroskedasticity and Autocorrelation Consistent Covariance Matrix", Econometrica
  55(3), 703-708. The long-run covariance is estimated as
  ``S = G_0 + sum_{j=1..L} (1 - j/(L+1)) (G_j + G_j')`` with ``G_j`` the lag-``j`` sample
  autocovariance (divisor ``n``) of the moment series. The Bartlett weights make ``S``
  positive semi-definite.
- Newey, W. K. and West, K. D. (1994), "Automatic Lag Selection in Covariance Matrix
  Estimation", Review of Economic Studies 61(4), 631-653. The default truncation lag is
  the widely used rule of thumb ``L = floor(4 (n/100)^(2/9))`` associated with that paper
  (it is the rate of their plug-in rule with a fixed constant, not their data-driven
  procedure).

Conventions
-----------
- No small-sample degrees-of-freedom correction is applied: the covariance of OLS
  coefficients is ``(X'X)^-1 [n S] (X'X)^-1`` with ``S`` as above. This equals
  ``statsmodels.OLS(...).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction":
  False})`` (verified to 1e-8 in the tests).
- Reference distribution is the standard normal (as statsmodels does for HAC fits).

Known limitations
-----------------
Kernel HAC tests over-reject in finite samples when serial correlation is positive: the
truncated Bartlett sum is biased towards zero and the variance estimate is itself noisy.
With AR(1) data, phi = 0.3 and the default lag rule, the bias of the Bartlett sum alone
understates the standard error by about 5% at n = 1000, which turns a nominal 5%
two-sided test into roughly a 6% one; the distortion is larger for stronger dependence
and shorter samples and shrinks only slowly with n. Use the studentised stationary
bootstrap in :mod:`quantlab.engines.stats.bootstrap` when this matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats as sps

from quantlab.engines.stats.types import Alternative, StatsInputError, TestResult

FloatArray = NDArray[np.float64]

_ALTERNATIVES = ("two-sided", "greater", "less")


def as_1d(
    x: ArrayLike, *, min_obs: int, name: str = "x", allow_constant: bool = False
) -> FloatArray:
    """Validate a 1-D finite float series; raise :class:`StatsInputError` otherwise."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise StatsInputError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.shape[0] < min_obs:
        raise StatsInputError(f"{name} needs at least {min_obs} observations, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise StatsInputError(f"{name} contains NaN or infinite values")
    if not allow_constant and is_constant(arr):
        raise StatsInputError(f"{name} is constant; the statistic is undefined")
    return arr


def as_2d(
    x: ArrayLike, *, min_obs: int, name: str = "x", allow_constant: bool = False
) -> FloatArray:
    """Validate a ``[T, K]`` finite float matrix (1-D input becomes one column)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise StatsInputError(f"{name} must be [T, K] with K >= 1, got shape {arr.shape}")
    if arr.shape[0] < min_obs:
        raise StatsInputError(f"{name} needs at least {min_obs} rows, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise StatsInputError(f"{name} contains NaN or infinite values")
    if not allow_constant:
        for k in range(arr.shape[1]):
            if is_constant(arr[:, k]):
                raise StatsInputError(f"column {k} of {name} is constant")
    return arr


def is_constant(x: FloatArray) -> bool:
    """True if ``x`` is constant up to floating-point rounding."""
    scale = float(np.max(np.abs(x))) if x.size else 0.0
    return float(np.ptp(x)) <= 8.0 * np.finfo(np.float64).eps * scale


def check_alternative(alternative: str) -> None:
    if alternative not in _ALTERNATIVES:
        raise StatsInputError(f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}")


def check_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise StatsInputError("confidence must be strictly between 0 and 1")


def normal_p_value(z: float, alternative: Alternative) -> float:
    """P-value of a z statistic against the standard normal."""
    check_alternative(alternative)
    if alternative == "greater":
        return float(sps.norm.sf(z))
    if alternative == "less":
        return float(sps.norm.cdf(z))
    return float(2.0 * sps.norm.sf(abs(z)))


def auto_lags(n: int) -> int:
    """Rule-of-thumb Newey-West truncation lag ``floor(4 (n/100)^(2/9))``, capped at n-1."""
    if n < 2:
        raise StatsInputError("need at least 2 observations to choose a lag")
    return min(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)), n - 1)


def _resolve_lags(lags: int | None, n: int) -> int:
    if lags is None:
        return auto_lags(n)
    if isinstance(lags, bool) or int(lags) != lags or lags < 0 or lags >= n:
        raise StatsInputError(f"lags must be an integer in [0, n-1]; got {lags!r} with n={n}")
    return int(lags)


def long_run_variance(x: ArrayLike, lags: int | None = None) -> float:
    """Newey-West estimate of the long-run variance of ``x``.

    This is the asymptotic variance of ``sqrt(n) * mean(x)``:
    ``g_0 + 2 sum_{j=1..L} (1 - j/(L+1)) g_j`` with ``g_j`` the lag-``j`` autocovariance
    of the demeaned series (divisor ``n``). ``lags=0`` gives the ordinary variance with
    divisor ``n``. ``lags=None`` uses :func:`auto_lags`.
    """
    arr = as_1d(x, min_obs=2)
    n = arr.shape[0]
    n_lags = _resolve_lags(lags, n)
    d = arr - arr.mean()
    lrv = float(d @ d) / n
    for j in range(1, n_lags + 1):
        lrv += 2.0 * (1.0 - j / (n_lags + 1.0)) * float(d[j:] @ d[: n - j]) / n
    if not lrv > 0.0:
        raise StatsInputError("long-run variance estimate is not positive")
    return lrv


def mean_test(
    x: ArrayLike,
    *,
    null: float = 0.0,
    lags: int | None = None,
    alternative: Alternative = "two-sided",
    confidence: float = 0.95,
) -> TestResult:
    """z-test of the mean with a Newey-West standard error.

    Null hypothesis: ``E[x] = null`` (for one-sided alternatives, the boundary of
    ``E[x] <= null`` or ``E[x] >= null``). The statistic is
    ``(mean - null) / sqrt(LRV / n)`` and the p-value is the probability, under the
    standard normal, of a statistic at least as extreme in the direction of
    ``alternative``. The confidence interval is always the two-sided equal-tailed normal
    interval at level ``confidence``, whatever the alternative.

    Limitations: asymptotic; over-rejects under positive serial correlation in finite
    samples (see the module docstring).
    """
    check_alternative(alternative)
    check_confidence(confidence)
    arr = as_1d(x, min_obs=3)
    n = arr.shape[0]
    n_lags = _resolve_lags(lags, n)
    lrv = long_run_variance(arr, n_lags)
    se = math.sqrt(lrv / n)
    mean = float(arr.mean())
    z = (mean - null) / se
    half = float(sps.norm.ppf(0.5 + confidence / 2.0)) * se
    return TestResult(
        method="hac_mean_newey_west",
        estimate=mean,
        statistic=z,
        p_value=normal_p_value(z, alternative),
        ci_low=mean - half,
        ci_high=mean + half,
        confidence=confidence,
        alternative=alternative,
        n_obs=n,
        details={"lags": float(n_lags), "se": se, "long_run_variance": lrv},
    )


@dataclass(frozen=True)
class OLSResult:
    """OLS coefficients with Newey-West standard errors.

    ``params[0]`` is the intercept when ``add_constant`` was true. ``pvalues`` are
    two-sided against the standard normal. ``r2`` is centred when a constant was added
    and uncentred otherwise.
    """

    params: FloatArray
    se: FloatArray
    tvalues: FloatArray
    pvalues: FloatArray
    nobs: int
    lags: int
    r2: float
    resid: FloatArray


def hac_ols(
    y: ArrayLike, X: ArrayLike, *, lags: int | None = None, add_constant: bool = True
) -> OLSResult:
    """OLS of ``y`` on ``X`` with Newey-West (Bartlett) coefficient covariance.

    ``X`` is ``[n]`` or ``[n, k]``. Each coefficient's null hypothesis is that it equals
    zero; p-values are two-sided normal. No degrees-of-freedom correction (see module
    docstring for the statsmodels equivalent).
    """
    yv = as_1d(y, min_obs=3, name="y", allow_constant=True)
    xm = np.asarray(X, dtype=np.float64)
    if xm.ndim == 1:
        xm = xm.reshape(-1, 1)
    if xm.ndim != 2 or xm.shape[0] != yv.shape[0]:
        raise StatsInputError("X must be [n] or [n, k] with the same number of rows as y")
    if not np.all(np.isfinite(xm)):
        raise StatsInputError("X contains NaN or infinite values")
    n = yv.shape[0]
    if add_constant:
        xm = np.column_stack([np.ones(n), xm])
    k = xm.shape[1]
    if n <= k:
        raise StatsInputError(f"need more observations ({n}) than regressors ({k})")
    if np.linalg.matrix_rank(xm) < k:
        raise StatsInputError("regressors are collinear (or constant alongside the intercept)")
    n_lags = _resolve_lags(lags, n)

    xtx_inv = np.linalg.inv(xm.T @ xm)
    params = xtx_inv @ (xm.T @ yv)
    resid = yv - xm @ params
    if float(np.max(np.abs(resid))) <= 1e-10 * max(1.0, float(np.max(np.abs(yv)))):
        raise StatsInputError("perfect fit: residuals are zero, standard errors undefined")
    scores = xm * resid[:, None]
    s = scores.T @ scores
    for j in range(1, n_lags + 1):
        g = scores[j:].T @ scores[: n - j]
        s += (1.0 - j / (n_lags + 1.0)) * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.diag(cov))
    tvalues = params / se
    pvalues = 2.0 * sps.norm.sf(np.abs(tvalues))
    ss_res = float(resid @ resid)
    ss_tot = float(((yv - yv.mean()) ** 2).sum()) if add_constant else float(yv @ yv)
    if ss_tot <= 0.0:
        raise StatsInputError("y has no variation")
    return OLSResult(
        params=params,
        se=se,
        tvalues=tvalues,
        pvalues=np.asarray(pvalues, dtype=np.float64),
        nobs=n,
        lags=n_lags,
        r2=1.0 - ss_res / ss_tot,
        resid=resid,
    )
