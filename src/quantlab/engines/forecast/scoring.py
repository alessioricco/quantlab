# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Proper scoring rules for point, quantile, interval, distributional and probability forecasts.

Every rule returns the **per-observation loss array, negatively oriented (lower is
better)**, so that comparison tests (``quantlab.engines.stats.forecast_tests``) can be run
on loss differentials. ``mean_score`` reduces a loss array to its average.

A scoring rule is *proper* when the expected loss is minimised by reporting the true
distribution (or the true functional: mean for squared error, median for absolute error,
tau-quantile for pinball loss, event probability for Brier score and log loss). Accuracy
of a direction forecast is not proper and is deliberately absent.

Sources
-------
- Gneiting, T. and Raftery, A. E. (2007), "Strictly Proper Scoring Rules, Prediction, and
  Estimation", Journal of the American Statistical Association 102(477), 359-378:
  logarithmic score, CRPS (closed form for the normal, eq. 21, and the kernel/energy
  representation CRPS(F, y) = E|X - y| - 0.5 E|X - X'|, eq. 20), the interval score
  (eq. 43), and the quantile (pinball) score.
- Patton, A. J. (2011), "Volatility forecast comparison using imperfect volatility
  proxies", Journal of Econometrics 160(1), 246-256: squared error and QLIKE are the
  members of the robust family whose ranking of volatility forecasts is unaffected by
  noise in a conditionally unbiased volatility proxy.
- Brier, G. W. (1950), "Verification of forecasts expressed in terms of probability",
  Monthly Weather Review 78(1), 1-3.
- Ferro, C. A. T. (2014), "Fair scores for ensemble forecasts", Quarterly Journal of the
  Royal Meteorological Society 140(683), 1917-1923: the fair (unbiased) ensemble CRPS.
- Campbell, J. Y. and Thompson, S. B. (2008), "Predicting Excess Stock Returns Out of
  Sample: Can Anything Beat the Historical Average?", Review of Financial Studies 21(4),
  1509-1531: out-of-sample R-squared.

All functions raise ``StatsInputError`` for empty, non-finite, or shape-mismatched inputs
and for parameters outside their domain; none returns NaN silently.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special

from quantlab.engines.stats.types import StatsInputError

FloatArray = NDArray[np.float64]

_SQRT_PI = float(np.sqrt(np.pi))
_LOG_SQRT_2PI = float(0.5 * np.log(2.0 * np.pi))


def as_1d(name: str, x: ArrayLike) -> FloatArray:
    """Return ``x`` as a finite, non-empty 1-D float64 array or raise ``StatsInputError``."""
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise StatsInputError(f"{name} is not numeric") from exc
    if arr.ndim != 1:
        raise StatsInputError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise StatsInputError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise StatsInputError(f"{name} contains NaN or infinite values")
    return arr


def like(name: str, x: ArrayLike, ref: FloatArray) -> FloatArray:
    """Return ``x`` as a finite array shaped like ``ref``; a scalar is broadcast."""
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise StatsInputError(f"{name} is not numeric") from exc
    if arr.ndim == 0:
        arr = np.full(ref.shape, float(arr), dtype=np.float64)
    if arr.shape != ref.shape:
        raise StatsInputError(f"{name} has shape {arr.shape}, expected {ref.shape}")
    if not np.all(np.isfinite(arr)):
        raise StatsInputError(f"{name} contains NaN or infinite values")
    return arr


def as_binary(name: str, x: ArrayLike) -> FloatArray:
    """Return ``x`` as a 1-D float array of zeros and ones or raise."""
    arr = as_1d(name, x)
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise StatsInputError(f"{name} must contain only 0 and 1")
    return arr


def as_probability(name: str, x: ArrayLike, ref: FloatArray) -> FloatArray:
    """Return ``x`` as an array of probabilities in [0, 1] shaped like ``ref`` or raise."""
    arr = like(name, x, ref)
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise StatsInputError(f"{name} must lie in [0, 1]")
    return arr


def mean_score(losses: ArrayLike) -> float:
    """Average of a per-observation loss array (lower is better)."""
    return float(np.mean(as_1d("losses", losses)))


# --------------------------------------------------------------------------- point forecasts


def squared_error(y: ArrayLike, f: ArrayLike) -> FloatArray:
    """Per-observation squared error ``(y - f)**2``. Consistent for the mean."""
    ya = as_1d("y", y)
    return (ya - like("f", f, ya)) ** 2


def absolute_error(y: ArrayLike, f: ArrayLike) -> FloatArray:
    """Per-observation absolute error ``|y - f|``. Consistent for the median."""
    ya = as_1d("y", y)
    return np.abs(ya - like("f", f, ya))


def qlike(realised_var: ArrayLike, forecast_var: ArrayLike) -> FloatArray:
    """QLIKE loss for variance forecasts, ``L = y/h - log(y/h) - 1`` (Patton 2011).

    ``y`` is the realised-variance proxy and ``h`` the variance forecast, both in variance
    units (not volatility). The loss is zero when ``h == y``, positive otherwise, and
    penalises under-prediction of variance more than over-prediction. It is the b = -2
    member of Patton's (2011, Proposition 4) robust family: the expected-loss ranking of
    two forecasts is the same whether the latent variance or a conditionally unbiased
    noisy proxy is used.

    Raises ``StatsInputError`` unless every forecast and every proxy is strictly positive
    (a zero proxy makes the logarithm infinite; floor or drop such observations upstream
    and record that you did).
    """
    ya = as_1d("realised_var", realised_var)
    ha = like("forecast_var", forecast_var, ya)
    if np.any(ha <= 0.0):
        raise StatsInputError("forecast_var must be strictly positive")
    if np.any(ya <= 0.0):
        raise StatsInputError("realised_var must be strictly positive")
    ratio = ya / ha
    return ratio - np.log(ratio) - 1.0


def oos_r2(y: ArrayLike, f: ArrayLike, benchmark_f: ArrayLike) -> float:
    """Out-of-sample R-squared of Campbell and Thompson (2008).

    ``R2_OS = 1 - sum((y - f)**2) / sum((y - benchmark_f)**2)``. Positive means the
    forecast has lower mean squared error than the benchmark over the evaluation sample;
    it is unbounded below. Campbell and Thompson use the historical (expanding-window)
    mean as the benchmark; the caller supplies it, and it must have been computed without
    look-ahead. This is a descriptive statistic: significance comes from
    ``clark_west`` (nested models) or ``diebold_mariano``.

    Raises ``StatsInputError`` when the benchmark has zero squared error.
    """
    ya = as_1d("y", y)
    sse = float(np.sum((ya - like("f", f, ya)) ** 2))
    sse_bench = float(np.sum((ya - like("benchmark_f", benchmark_f, ya)) ** 2))
    if sse_bench <= 0.0:
        raise StatsInputError("benchmark has zero squared error; R2_OS is undefined")
    return 1.0 - sse / sse_bench


# ----------------------------------------------------------------- quantiles and intervals


def pinball_loss(y: ArrayLike, q_forecast: ArrayLike, tau: float) -> FloatArray:
    """Pinball (quantile) loss ``(1{y < q} - tau) * (q - y)`` for the ``tau``-quantile.

    Equals ``tau * (y - q)`` when ``y >= q`` and ``(1 - tau) * (q - y)`` otherwise.
    Consistent for the ``tau``-quantile; ``tau`` must lie strictly between 0 and 1.
    """
    if not (0.0 < tau < 1.0):
        raise StatsInputError("tau must lie strictly between 0 and 1")
    ya = as_1d("y", y)
    diff = ya - like("q_forecast", q_forecast, ya)
    return np.where(diff >= 0.0, tau * diff, (tau - 1.0) * diff)


def interval_score(y: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float) -> FloatArray:
    """Interval score of Gneiting and Raftery (2007, eq. 43) for a central interval.

    ``S = (u - l) + (2/alpha) (l - y) 1{y < l} + (2/alpha) (y - u) 1{y > u}`` for a central
    ``(1 - alpha)`` prediction interval ``[l, u]`` (``l`` and ``u`` are the ``alpha/2`` and
    ``1 - alpha/2`` quantile forecasts). Width is rewarded, misses are penalised in
    proportion to the distance.
    """
    if not (0.0 < alpha < 1.0):
        raise StatsInputError("alpha must lie strictly between 0 and 1")
    ya = as_1d("y", y)
    lo = like("lower", lower, ya)
    hi = like("upper", upper, ya)
    if np.any(lo > hi):
        raise StatsInputError("lower must not exceed upper")
    below = np.maximum(lo - ya, 0.0)
    above = np.maximum(ya - hi, 0.0)
    return (hi - lo) + (2.0 / alpha) * (below + above)


# ------------------------------------------------------------------ distributional forecasts


def _sigma(sigma: ArrayLike, ref: FloatArray) -> FloatArray:
    sa = like("sigma", sigma, ref)
    if np.any(sa <= 0.0):
        raise StatsInputError("sigma must be strictly positive")
    return sa


def log_score_normal(y: ArrayLike, mu: ArrayLike, sigma: ArrayLike) -> FloatArray:
    """Negative log predictive density of a normal forecast ``N(mu, sigma**2)``.

    ``L = 0.5 log(2 pi) + log(sigma) + (y - mu)**2 / (2 sigma**2)``. Strictly proper and
    local; it is unbounded above, so a single observation far in the tail of an
    over-confident forecast can dominate the average.
    """
    ya = as_1d("y", y)
    ma = like("mu", mu, ya)
    sa = _sigma(sigma, ya)
    z = (ya - ma) / sa
    return _LOG_SQRT_2PI + np.log(sa) + 0.5 * z**2


def crps_normal(y: ArrayLike, mu: ArrayLike, sigma: ArrayLike) -> FloatArray:
    """Closed-form CRPS of a normal forecast (Gneiting and Raftery 2007, eq. 21).

    ``CRPS = sigma * [ z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ]`` with
    ``z = (y - mu) / sigma``. In the units of ``y``; lower is better.
    """
    ya = as_1d("y", y)
    ma = like("mu", mu, ya)
    sa = _sigma(sigma, ya)
    z = (ya - ma) / sa
    pdf = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    cdf = special.ndtr(z)
    return sa * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / _SQRT_PI)


def crps_ensemble(y: ArrayLike, samples: ArrayLike, *, fair: bool = False) -> FloatArray:
    """CRPS of an ensemble (sample) forecast in the energy form.

    ``samples`` has shape ``[T, M]``: ``M`` draws from the predictive distribution for
    each of ``T`` targets. With ``fair=False`` (default) the result is the CRPS of the
    ensemble's empirical distribution function,

        ``mean_i |x_i - y| - (1 / (2 M**2)) sum_i sum_j |x_i - x_j|``,

    which is exact for that step-function forecast but, as an estimate of the CRPS of the
    distribution the members were drawn from, is biased upwards by
    ``E|X - X'| / (2 M)``: small ensembles look worse than large ones. With ``fair=True``
    the divisor is ``2 M (M - 1)`` (Ferro 2014), which is unbiased for the CRPS of the
    underlying distribution and should be used when comparing ensembles of different
    sizes; it requires ``M >= 2``. For ``M == 1`` the default reduces to absolute error.
    """
    ya = as_1d("y", y)
    try:
        xs = np.asarray(samples, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise StatsInputError("samples is not numeric") from exc
    if xs.ndim != 2 or xs.shape[0] != ya.shape[0] or xs.shape[1] < 1:
        raise StatsInputError(f"samples must have shape [{ya.shape[0]}, M], got {xs.shape}")
    if not np.all(np.isfinite(xs)):
        raise StatsInputError("samples contains NaN or infinite values")
    m = xs.shape[1]
    if fair and m < 2:
        raise StatsInputError("the fair ensemble CRPS needs at least two members")
    term1 = np.mean(np.abs(xs - ya[:, None]), axis=1)
    # sum_i sum_j |x_i - x_j| = 2 * sum_k (2k - M - 1) x_(k), k = 1..M over sorted members.
    weights = 2.0 * np.arange(1, m + 1, dtype=np.float64) - m - 1.0
    pair_sum = 2.0 * (np.sort(xs, axis=1) @ weights)
    divisor = 2.0 * m * (m - 1) if fair else 2.0 * m * m
    return term1 - pair_sum / divisor


# -------------------------------------------------------------------- probability forecasts


def brier_score(outcome01: ArrayLike, prob: ArrayLike) -> FloatArray:
    """Per-observation Brier score ``(prob - outcome)**2`` for a binary event.

    This is the half-Brier convention in [0, 1] (as in scikit-learn), not Brier's original
    two-category sum, which is twice as large.
    """
    oa = as_binary("outcome01", outcome01)
    return (as_probability("prob", prob, oa) - oa) ** 2


def log_loss(outcome01: ArrayLike, prob: ArrayLike, eps: float = 1e-12) -> FloatArray:
    """Per-observation log loss ``-[o log p + (1 - o) log(1 - p)]`` for a binary event.

    Probabilities are clipped to ``[eps, 1 - eps]`` so that a forecast of exactly 0 or 1
    that turns out wrong costs ``-log(eps)`` instead of infinity. The clipping is a
    departure from the strictly proper rule and matters only for such forecasts; ``eps``
    must lie in ``(0, 0.5)``.
    """
    if not (0.0 < eps < 0.5):
        raise StatsInputError("eps must lie in (0, 0.5)")
    oa = as_binary("outcome01", outcome01)
    pa = np.clip(as_probability("prob", prob, oa), eps, 1.0 - eps)
    return -(oa * np.log(pa) + (1.0 - oa) * np.log1p(-pa))


def quantile_score(y: ArrayLike, quantiles: ArrayLike, levels: ArrayLike) -> FloatArray:
    """Quantile score of a set of quantile forecasts: twice the mean pinball loss over
    the levels, per observation. ``quantiles`` is ``[n, Q]`` (row ``i`` the forecast
    quantiles of ``y[i]`` at ``levels``).

    Proper for the set of quantiles (Gneiting and Raftery 2007, section 6). Over an even
    grid of levels it approximates the CRPS, which is the integral of twice the pinball
    loss over all levels: Laio, F. and Tamea, S. (2007), "Verification tools for
    probabilistic forecasts of continuous hydrological variables", Hydrology and Earth
    System Sciences 11(4), 1267-1277, eq. 6. A test checks the approximation against
    the closed-form normal CRPS (``crps_normal``)."""
    ya = as_1d("y", y)
    lv = as_1d("levels", levels)
    if bool(np.any((lv <= 0.0) | (lv >= 1.0))):
        raise StatsInputError("levels must lie strictly between 0 and 1")
    try:
        qa = np.asarray(quantiles, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise StatsInputError("quantiles is not numeric") from exc
    if qa.shape != (ya.shape[0], lv.shape[0]):
        raise StatsInputError(
            f"quantiles must have shape ({ya.shape[0]}, {lv.shape[0]}), got {qa.shape}"
        )
    if not bool(np.all(np.isfinite(qa))):
        raise StatsInputError("quantiles contains NaN or infinite values")
    diff = ya[:, None] - qa
    loss = np.maximum(lv * diff, (lv - 1.0) * diff)
    return np.asarray(2.0 * loss.mean(axis=1), dtype=np.float64)


def cell_losses(
    score: str, y: ArrayLike, f: ArrayLike, *, levels: ArrayLike | None = None
) -> FloatArray:
    """Per-observation loss under a scoring rule named as in a forecast spec
    (``quantile_score`` needs the ``levels``; ``f`` is then ``[n, Q]``)."""
    if score == "quantile_score":
        if levels is None:
            raise StatsInputError("quantile_score needs the quantile levels")
        return quantile_score(y, f, levels)
    if score == "mse":
        return squared_error(y, f)
    if score == "mae":
        return absolute_error(y, f)
    if score == "qlike":
        return qlike(y, f)
    if score == "brier":
        return brier_score(y, f)
    if score == "log_loss":
        return log_loss(y, f)
    raise StatsInputError(f"unknown scoring rule '{score}'")
