# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Tests of equal predictive accuracy on per-observation loss arrays.

Sign convention used throughout this module
-------------------------------------------
Losses are negatively oriented (**lower is better**). The loss differential is
``d_t = loss_a[t] - loss_b[t]``, so a **negative** estimate means forecast **A is better**
and a positive estimate means B is better. Swapping the arguments flips the sign of the
estimate and of the statistic.

Sources
-------
- Diebold, F. X. and Mariano, R. S. (1995), "Comparing Predictive Accuracy", Journal of
  Business & Economic Statistics 13(3), 253-263.
- Harvey, D., Leybourne, S. and Newbold, P. (1997), "Testing the equality of prediction
  mean squared errors", International Journal of Forecasting 13(2), 281-291: the
  small-sample correction factor and Student-t(n-1) reference for the DM statistic.
- Clark, T. E. and West, K. D. (2007), "Approximately normal tests for equal predictive
  accuracy in nested models", Journal of Econometrics 138(1), 291-311.
- Giacomini, R. and White, H. (2006), "Tests of Conditional Predictive Ability",
  Econometrica 74(6), 1545-1578.
- Hansen, P. R., Lunde, A. and Nason, J. M. (2011), "The Model Confidence Set",
  Econometrica 79(2), 453-497.
- Newey, W. K. and West, K. D. (1987), "A Simple, Positive Semi-Definite,
  Heteroskedasticity and Autocorrelation Consistent Covariance Matrix", Econometrica
  55(3), 703-708: the Bartlett-kernel long-run variance used as fallback and in
  Clark-West for multi-step horizons.

What these tests do not do: they take the loss series as given. They do not correct for
the number of forecasting models tried before these were selected (that is the job of
the trial ledger and the multiple-testing layer), and a p-value from one of them on a
model picked as the best of many is biased towards rejection.

All functions raise ``StatsInputError`` on too-short, constant, non-finite or
shape-mismatched inputs instead of returning NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from quantlab.engines.stats.resample import stationary_bootstrap_indices
from quantlab.engines.stats.types import Alternative, StatsInputError, TestResult

FloatArray = NDArray[np.float64]
MCSStatistic = Literal["range", "max"]

_NAN = float("nan")


# ------------------------------------------------------------------------------- helpers


def _as_1d(name: str, x: ArrayLike) -> FloatArray:
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise StatsInputError(f"{name} is not numeric") from exc
    if arr.ndim != 1:
        raise StatsInputError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise StatsInputError(f"{name} contains NaN or infinite values")
    return arr


def _same_length(ref: FloatArray, **others: FloatArray) -> None:
    for name, arr in others.items():
        if arr.shape != ref.shape:
            raise StatsInputError(f"{name} has shape {arr.shape}, expected {ref.shape}")


def _check_horizon(horizon: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise StatsInputError("horizon must be a positive integer")


def _is_constant(x: FloatArray) -> bool:
    scale = float(np.max(np.abs(x)))
    return float(np.ptp(x)) <= 1e-12 * scale


def _autocovariances(x: FloatArray, max_lag: int) -> FloatArray:
    """Autocovariances 0..max_lag of a series already centred, with divisor n."""
    n = x.shape[0]
    out = np.empty(max_lag + 1, dtype=np.float64)
    for k in range(max_lag + 1):
        out[k] = float(x[k:] @ x[: n - k]) / n
    return out


def _bartlett_lrv(x: FloatArray, bandwidth: float) -> float:
    """Newey-West long-run variance of a centred series.

    Weights ``1 - k / bandwidth`` for lags ``1 <= k < bandwidth``; non-negative by
    construction. ``bandwidth <= 1`` gives the plain variance.
    """
    max_lag = min(int(np.ceil(bandwidth)) - 1, x.shape[0] - 1)
    if max_lag < 1:
        return float(x @ x) / x.shape[0]
    gamma = _autocovariances(x, max_lag)
    k = np.arange(1, max_lag + 1, dtype=np.float64)
    return float(gamma[0] + 2.0 * np.sum((1.0 - k / bandwidth) * gamma[1:]))


def _tail_p(statistic: float, alternative: Alternative, dist: Any) -> float:
    if alternative == "two-sided":
        return float(2.0 * dist.sf(abs(statistic)))
    if alternative == "greater":
        return float(dist.sf(statistic))
    if alternative == "less":
        return float(dist.cdf(statistic))
    raise StatsInputError(f"unknown alternative {alternative!r}")


def _interval(
    estimate: float, se: float, alternative: Alternative, confidence: float, dist: Any
) -> tuple[float, float]:
    if alternative == "two-sided":
        crit = float(dist.ppf(0.5 + confidence / 2.0))
        return estimate - crit * se, estimate + crit * se
    crit = float(dist.ppf(confidence))
    if alternative == "greater":
        return estimate - crit * se, float("inf")
    return float("-inf"), estimate + crit * se


# ------------------------------------------------------------------------ Diebold-Mariano


def diebold_mariano(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    *,
    horizon: int = 1,
    alternative: Alternative = "two-sided",
    hln_correction: bool = True,
    confidence: float = 0.95,
) -> TestResult:
    """Diebold-Mariano test of equal unconditional predictive accuracy.

    **Sign convention: ``estimate = mean(loss_a - loss_b)``. Negative means A is better
    (lower average loss); positive means B is better.** ``alternative="less"`` is therefore
    the one-sided test that A is better, ``"greater"`` that B is better.

    Null hypothesis: ``E[loss_a[t] - loss_b[t]] = 0``. The p-value is the probability,
    under the null, of a statistic at least as extreme (in the direction of
    ``alternative``) as the one observed.

    Method. With ``d_t`` the loss differential, ``n`` observations and forecast horizon
    ``h``, the long-run variance is estimated as in Diebold-Mariano (1995) and Harvey,
    Leybourne and Newbold (1997) with a **rectangular kernel over ``h - 1``
    autocovariances** (optimal h-step forecast errors are at most MA(h-1)):

        ``V = (gamma_0 + 2 * sum_{k=1}^{h-1} gamma_k) / n``,
        ``gamma_k = (1/n) sum_t (d_t - dbar)(d_{t+k} - dbar)``,
        ``DM = dbar / sqrt(V)``.

    With ``hln_correction=True`` (default) the statistic is multiplied by
    ``sqrt((n + 1 - 2h + h(h - 1)/n) / n)`` and referred to Student-t with ``n - 1`` degrees
    of freedom (HLN 1997, eqs. 8-9). With ``hln_correction=False`` the uncorrected DM
    statistic is referred to the standard normal.

    The rectangular kernel can give a non-positive variance in finite samples. In that
    case the Bartlett (Newey-West) kernel with weights ``1 - k/h`` over the same lags is
    used instead, and ``details["bartlett_fallback"]`` is 1.0. The fallback variance is
    biased downward relative to the truncated one, so treat such results with caution.

    ``ci_low``/``ci_high`` bound ``E[d]`` at level ``confidence`` using the same standard
    error and reference distribution as the test (one-sided alternatives give a
    one-sided bound).

    Limitations:

    - Assumes the loss differential is covariance stationary with autocorrelation only up
      to lag ``h - 1``. If ``horizon`` understates the overlap the test over-rejects.
    - **Not valid for nested models** estimated on expanding windows: under the null the
      differential degenerates and the test is badly undersized with low power (use
      ``clark_west``). It is valid for model-free forecasts or (Giacomini-White
      asymptotics) for forecasts from rolling windows of fixed length.
    - For ``h > 1`` and small ``n`` the HLN-corrected test still over-rejects somewhat
      (documented in HLN 1997, Table 1, and visible in this project's calibration tests).
    - Requires ``n >= max(3, 2 * horizon)``.
    """
    _check_horizon(horizon)
    if not (0.0 < confidence < 1.0):
        raise StatsInputError("confidence must lie strictly between 0 and 1")
    la = _as_1d("loss_a", loss_a)
    lb = _as_1d("loss_b", loss_b)
    _same_length(la, loss_b=lb)
    n = la.shape[0]
    if n < max(3, 2 * horizon):
        raise StatsInputError(f"need at least {max(3, 2 * horizon)} observations, got {n}")
    d = la - lb
    if _is_constant(d):
        raise StatsInputError("the loss differential is constant; its variance is zero")
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma = _autocovariances(dc, horizon - 1)
    lrv = float(gamma[0] + 2.0 * np.sum(gamma[1:]))
    fallback = 0.0
    if lrv <= 0.0:
        lrv = _bartlett_lrv(dc, float(horizon))
        fallback = 1.0
        if lrv <= 0.0:
            raise StatsInputError("long-run variance estimate is not positive")
    se = float(np.sqrt(lrv / n))
    dist: Any
    if hln_correction:
        factor = float(np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n))
        se = se / factor
        dist = stats.t(df=n - 1)
    else:
        factor = 1.0
        dist = stats.norm
    statistic = d_bar / se
    lo, hi = _interval(d_bar, se, alternative, confidence, dist)
    return TestResult(
        method="Diebold-Mariano (HLN corrected)" if hln_correction else "Diebold-Mariano",
        estimate=d_bar,
        statistic=statistic,
        p_value=_tail_p(statistic, alternative, dist),
        ci_low=lo,
        ci_high=hi,
        confidence=confidence,
        alternative=alternative,
        n_obs=n,
        details={
            "horizon": float(horizon),
            "long_run_variance": lrv,
            "std_error": se,
            "hln_factor": factor,
            "bartlett_fallback": fallback,
        },
    )


# ----------------------------------------------------------------------------- Clark-West


def clark_west(
    y: ArrayLike,
    f_small: ArrayLike,
    f_large: ArrayLike,
    *,
    horizon: int = 1,
    confidence: float = 0.95,
) -> TestResult:
    """Clark-West (2007) MSPE-adjusted test for nested forecasting models.

    ``f_small`` are forecasts from the parsimonious (null) model and ``f_large`` from the
    larger model that nests it.

    Null hypothesis: the two models have equal population mean squared prediction error
    (the extra parameters of the larger model are zero). Alternative (one-sided): the
    **larger model has lower MSPE**. Under the null the larger model's sample MSPE is
    inflated by the noise of estimating parameters whose true value is zero; the test
    removes that term:

        ``f_t = (y_t - f_small_t)**2 - [(y_t - f_large_t)**2 - (f_small_t - f_large_t)**2]``

    (Clark and West 2007, eq. 2.1). ``estimate = mean(f_t)`` is the adjusted MSPE
    difference, **positive when the larger model is better** (note: this is the
    small-minus-large orientation of the paper, not the A-minus-B loss orientation of
    ``diebold_mariano``). The statistic is the t-ratio of ``f_t`` regressed on a constant;
    the p-value is the upper-tail standard normal probability (the paper's critical
    values 1.282 and 1.645 for 10% and 5%).

    Standard error: for ``horizon == 1`` the ordinary least-squares one,
    ``sqrt(s**2 / n)`` with ``s**2`` the sample variance (divisor ``n - 1``). For
    ``horizon > 1`` a Newey-West (Bartlett) long-run variance with bandwidth
    ``1.5 * horizon`` (weights ``1 - k / (1.5 h)`` for ``k < 1.5 h``), the choice Clark and
    West use in their simulations; ``details["hac_bandwidth"]`` records it.

    ``ci_low`` is the one-sided lower confidence bound for the adjusted difference;
    ``ci_high`` is ``+inf``.

    Limitations:

    - The statistic is only *approximately* normal. Clark and West show that with normal
      critical values the test is typically somewhat **undersized** (actual size roughly
      0.05-0.10 at nominal 0.10, and 0.01-0.05 at nominal 0.05), more so with recursive
      (expanding) than rolling estimation. Rejections are therefore conservative; a
      failure to reject is weak evidence.
    - Only meaningful for nested models with the larger model's forecasts produced by
      least squares on rolling or expanding windows. For non-nested models use
      ``diebold_mariano``.
    - A rejection says the extra regressors have predictive content in population. It
      does not say the larger model's forecasts had lower realised MSPE: with noisy
      estimates they may not (check ``oos_r2``).
    - Requires ``n >= max(3, 2 * horizon)``.
    """
    _check_horizon(horizon)
    if not (0.0 < confidence < 1.0):
        raise StatsInputError("confidence must lie strictly between 0 and 1")
    ya = _as_1d("y", y)
    fs = _as_1d("f_small", f_small)
    fl = _as_1d("f_large", f_large)
    _same_length(ya, f_small=fs, f_large=fl)
    n = ya.shape[0]
    if n < max(3, 2 * horizon):
        raise StatsInputError(f"need at least {max(3, 2 * horizon)} observations, got {n}")
    mspe_small = (ya - fs) ** 2
    mspe_large = (ya - fl) ** 2
    adj = (fs - fl) ** 2
    out = clark_west_from_differential(
        mspe_small - (mspe_large - adj), horizon=horizon, confidence=confidence
    )
    details = {
        **out.details,
        "mspe_small": float(np.mean(mspe_small)),
        "mspe_large": float(np.mean(mspe_large)),
        "adjustment": float(np.mean(adj)),
    }
    return replace(out, details=details)


def clark_west_from_differential(
    f: ArrayLike, *, horizon: int = 1, confidence: float = 0.95
) -> TestResult:
    """Clark-West test given the MSPE-adjusted differential series itself.

    ``f_t = (y - f_small)^2 - [(y - f_large)^2 - (f_small - f_large)^2]`` (Clark and West
    2007, eq. 2.1), already computed by the caller: for example averaged across the
    instruments of a panel in each period. Same statistic, reference distribution and
    limitations as :func:`clark_west`, which calls this.
    """
    _check_horizon(horizon)
    if not (0.0 < confidence < 1.0):
        raise StatsInputError("confidence must lie strictly between 0 and 1")
    f = _as_1d("f", f)
    n = f.shape[0]
    if n < max(3, 2 * horizon):
        raise StatsInputError(f"need at least {max(3, 2 * horizon)} observations, got {n}")
    if _is_constant(f):
        raise StatsInputError("the adjusted loss differential is constant (identical forecasts?)")
    f_bar = float(np.mean(f))
    fc = f - f_bar
    if horizon == 1:
        bandwidth = 1.0
        variance = float(fc @ fc) / (n - 1)
    else:
        bandwidth = 1.5 * horizon
        variance = _bartlett_lrv(fc, bandwidth)
    if variance <= 0.0:
        raise StatsInputError("variance estimate is not positive")
    se = float(np.sqrt(variance / n))
    statistic = f_bar / se
    lo, hi = _interval(f_bar, se, "greater", confidence, stats.norm)
    return TestResult(
        method="Clark-West MSPE-adjusted",
        estimate=f_bar,
        statistic=statistic,
        p_value=float(stats.norm.sf(statistic)),
        ci_low=lo,
        ci_high=hi,
        confidence=confidence,
        alternative="greater",
        n_obs=n,
        details={"horizon": float(horizon), "hac_bandwidth": bandwidth, "std_error": se},
    )


# ------------------------------------------------------------------------ Giacomini-White


def giacomini_white(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    *,
    instruments: ArrayLike | None = None,
    horizon: int = 1,
) -> TestResult:
    """Giacomini-White (2006) test of equal conditional predictive ability.

    Null hypothesis: ``E[d_{t+h} | F_t] = 0`` for the loss differential
    ``d = loss_a - loss_b``, i.e. nothing known at the forecast origin predicts which
    forecast will have the lower loss. This is stronger than the Diebold-Mariano null
    (zero unconditional mean): rejection can come from a non-zero average differential
    *or* from predictability of the differential. The test is implemented through the
    moment condition ``E[h_t d_{t+h}] = 0`` for a ``q``-vector of instruments ("test
    function") ``h_t`` known at the forecast origin.

    Statistic (GW 2006, Theorems 1 and 3): with ``Z_t = h_t d_{t+h}`` and ``Zbar`` its
    sample mean,

        ``T = n * Zbar' Omega^{-1} Zbar  ~  chi-square(q)`` under the null,

    where for ``horizon == 1`` ``Omega = (1/n) sum Z_t Z_t'`` (uncentred; ``T`` then equals
    ``n R^2`` with ``R^2`` the uncentred R-squared from regressing a constant on ``Z_t``),
    and for ``horizon > 1`` ``Omega`` adds the uncentred autocovariances of ``Z`` up to lag
    ``h - 1`` with unit weights (rectangular kernel; GW require weights tending to one).
    If that matrix is not positive definite the Bartlett weights ``1 - j/h`` are used and
    ``details["bartlett_fallback"]`` is 1.0. The p-value is the upper-tail chi-square(q)
    probability.

    Arguments. ``loss_a[t]`` and ``loss_b[t]`` are losses for the same target ``t``.
    ``instruments``, if given, is an ``[n, q]`` array whose row ``t`` is the instrument
    vector **known at the origin of the forecast for target ``t``** (``horizon`` periods
    before the target is realised); the caller is responsible for that timing, and an
    instrument that uses later information invalidates the test. Include a column of ones
    to keep the unconditional component. With ``instruments=None`` the default
    ``h = (1, d_{t-h})`` is used: a constant and the most recent loss differential known
    at the origin; the first ``horizon`` observations are dropped, so
    ``n_obs = len(loss_a) - horizon``.

    ``estimate`` is the mean loss differential over the observations used (negative: A
    better on average). The test is a joint Wald test and has no direction and no
    confidence interval: ``ci_low`` and ``ci_high`` are NaN by design. ``details``
    carries ``dof`` and, per instrument ``i``, ``zbar_i``.

    Limitations:

    - The asymptotics require forecasts from a **rolling window of fixed length** (or a
      fixed estimation sample); they do not cover expanding-window estimation, where the
      result is a heuristic only.
    - A rejection does not say which forecast is better; GW suggest regressing the
      differential on the instruments and using the fitted value as a decision rule.
    - The result depends on the chosen instruments; trying several instrument sets is
      multiple testing.
    - Over-rejects in small samples when ``q`` or ``horizon`` is large relative to ``n``.
    """
    _check_horizon(horizon)
    la = _as_1d("loss_a", loss_a)
    lb = _as_1d("loss_b", loss_b)
    _same_length(la, loss_b=lb)
    d = la - lb
    if instruments is None:
        if d.shape[0] <= horizon:
            raise StatsInputError("series too short for the default lagged instrument")
        lagged = d[:-horizon]
        d = d[horizon:]
        h = np.column_stack([np.ones_like(d), lagged])
    else:
        try:
            h = np.asarray(instruments, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise StatsInputError("instruments is not numeric") from exc
        if h.ndim == 1:
            h = h[:, None]
        if h.ndim != 2 or h.shape[0] != d.shape[0] or h.shape[1] < 1:
            raise StatsInputError(f"instruments must have shape [{d.shape[0]}, q], got {h.shape}")
        if not np.all(np.isfinite(h)):
            raise StatsInputError("instruments contains NaN or infinite values")
    n, q = h.shape
    if n < max(10, 2 * horizon, 5 * q):
        raise StatsInputError(
            f"need at least {max(10, 2 * horizon, 5 * q)} usable observations, got {n}"
        )
    if _is_constant(d):
        raise StatsInputError("the loss differential is constant; the test is undefined")
    z = h * d[:, None]
    z_bar = z.mean(axis=0)

    def omega_hat(bartlett: bool) -> FloatArray:
        om = z.T @ z / n
        for j in range(1, horizon):
            gamma_j = z[j:].T @ z[:-j] / n
            w = 1.0 - j / horizon if bartlett else 1.0
            om = om + w * (gamma_j + gamma_j.T)
        return om

    def is_pd(mat: FloatArray) -> bool:
        eig = np.linalg.eigvalsh(mat)
        return bool(eig[0] > 1e-12 * max(float(eig[-1]), 0.0)) and bool(eig[-1] > 0.0)

    omega = omega_hat(bartlett=False)
    fallback = 0.0
    if not is_pd(omega):
        if horizon > 1:
            omega = omega_hat(bartlett=True)
            fallback = 1.0
        if not is_pd(omega):
            raise StatsInputError(
                "covariance of instruments x loss differential is singular "
                "(collinear or constant-zero instruments?)"
            )
    statistic = float(n * z_bar @ np.linalg.solve(omega, z_bar))
    details: dict[str, float] = {
        "horizon": float(horizon),
        "dof": float(q),
        "bartlett_fallback": fallback,
    }
    for i in range(q):
        details[f"zbar_{i}"] = float(z_bar[i])
    return TestResult(
        method="Giacomini-White conditional predictive ability",
        estimate=float(np.mean(d)),
        statistic=statistic,
        p_value=float(stats.chi2.sf(statistic, q)),
        ci_low=_NAN,
        ci_high=_NAN,
        confidence=0.95,
        alternative="two-sided",
        n_obs=n,
        details=details,
    )


# -------------------------------------------------------------------- Model confidence set


@dataclass(frozen=True)
class MCSResult:
    """Outcome of the model confidence set procedure.

    ``included`` are the column indices (sorted) whose MCS p-value is at least ``alpha``.
    ``p_values[i]`` is the MCS p-value of model ``i`` (original column order).
    ``elimination_order`` lists all column indices in the order the procedure removed
    them (worst first); its last entry is the final survivor, whose p-value is 1.
    """

    included: tuple[int, ...]
    p_values: FloatArray
    elimination_order: tuple[int, ...]
    alpha: float
    statistic: MCSStatistic
    block: float
    n_boot: int
    n_obs: int
    seed: int


def _mcs_from_indices(
    losses: FloatArray, indices: NDArray[np.int64], statistic: MCSStatistic
) -> tuple[FloatArray, list[int]]:
    """MCS p-values and elimination order given bootstrap row indices ``[n_boot, T]``."""
    t, m = losses.shape
    n_boot = indices.shape[0]
    mean = losses.mean(axis=0)
    # Bootstrap means via resampling counts: mean*_b = counts_b @ losses / T.
    flat = (indices + (np.arange(n_boot, dtype=np.int64) * t)[:, None]).ravel()
    counts = np.bincount(flat, minlength=n_boot * t).reshape(n_boot, t).astype(np.float64)
    xi = counts @ losses / t - mean  # centred bootstrap means, [n_boot, M]

    active = list(range(m))
    order: list[int] = []
    step_p: list[float] = []
    if statistic == "range":
        boot_diff = xi[:, :, None] - xi[:, None, :]  # [n_boot, M, M], centred
        var = np.mean(boot_diff**2, axis=0)
        off_diag = ~np.eye(m, dtype=bool)
        if np.any(var[off_diag] <= 0.0):
            raise StatsInputError("a pair of models has zero bootstrap variance of d_ij")
        sd = np.sqrt(np.where(off_diag, var, 1.0))
        t_obs = (mean[:, None] - mean[None, :]) / sd
        t_boot = boot_diff / sd
        while len(active) > 1:
            sub = np.asarray(active)
            t_sub = t_obs[np.ix_(sub, sub)]
            stat = float(np.max(t_sub))
            boot_stat = np.max(t_boot[:, sub[:, None], sub[None, :]], axis=(1, 2))
            step_p.append(float(np.mean(boot_stat >= stat)))
            worst = int(np.argmax(np.max(t_sub, axis=1)))
            order.append(active.pop(worst))
    elif statistic == "max":
        while len(active) > 1:
            sub = np.asarray(active)
            dev = xi[:, sub] - xi[:, sub].mean(axis=1, keepdims=True)
            var = np.mean(dev**2, axis=0)
            if np.any(var <= 0.0):
                raise StatsInputError("a model has zero bootstrap variance of d_i.")
            sd = np.sqrt(var)
            t_sub = (mean[sub] - mean[sub].mean()) / sd
            stat = float(np.max(t_sub))
            boot_stat = np.max(dev / sd, axis=1)
            step_p.append(float(np.mean(boot_stat >= stat)))
            worst = int(np.argmax(t_sub))
            order.append(active.pop(worst))
    else:
        raise StatsInputError(f"unknown statistic {statistic!r}; use 'range' or 'max'")
    order.append(active[0])
    p_values = np.ones(m, dtype=np.float64)
    running = 0.0
    for model, p in zip(order[:-1], step_p, strict=True):
        running = max(running, p)
        p_values[model] = running
    return p_values, order


def model_confidence_set(
    losses: ArrayLike,
    *,
    alpha: float = 0.10,
    n_boot: int = 1000,
    block: float | None = None,
    statistic: MCSStatistic = "range",
    seed: int,
) -> MCSResult:
    """Model confidence set of Hansen, Lunde and Nason (2011).

    ``losses`` is ``[T, M]``: per-observation losses (lower is better) of ``M`` forecasts
    on the same ``T`` targets. The MCS is a subset of models that contains the best model
    (lowest expected loss) with probability at least ``1 - alpha`` asymptotically; if
    several models are equally best, it contains all of them with that probability. It is
    the analogue of a confidence interval: a large set means the data cannot separate
    the models, not that they are all good.

    Procedure (HLN 2011, sections 2-3). Starting from all models, repeat: test the null
    of equal expected loss among the models still in the set; if the test does not
    reject, stop; otherwise remove the worst model. Two statistics are offered:

    - ``"range"`` (``T_R``): ``max_{i,j} |t_ij|`` with ``t_ij = dbar_ij / sqrt(var(dbar_ij))``
      the standardised mean loss difference of each pair; the model removed is
      ``argmax_i max_j t_ij``.
    - ``"max"`` (``T_max``): ``max_i t_i.`` with ``t_i. = dbar_i. / sqrt(var(dbar_i.))`` and
      ``dbar_i.`` model ``i``'s mean loss minus the average over models in the set; the
      model removed is ``argmax_i t_i.``.

    Variances and the null distribution of each statistic come from one set of
    ``n_boot`` stationary-bootstrap resamples (Politis and Romano 1994) of the rows,
    reused at every step, with the bootstrap means recentred at the sample means. The
    p-value of each step is the fraction of bootstrap statistics at least as large as the
    observed one. **The MCS p-value of a model is the largest step p-value up to and
    including the step at which it was removed** (the survivor has p-value 1); a model is
    in the set when its MCS p-value is ``>= alpha``. A model with a small MCS p-value is
    unlikely to be among the best.

    ``block`` is the expected block length of the stationary bootstrap. If ``None`` it is
    ``max(2, round(T ** (1/3)))``, a simple rate-based default; for strongly serially
    dependent losses (multi-step overlapping forecasts) pass a larger value, at least the
    forecast horizon. The result records the value used. Results are deterministic given
    ``seed``.

    Limitations:

    - The coverage guarantee is asymptotic; with short samples or too small a block for
      the dependence in the losses the set can be too small (over-elimination). The
      block bootstrap's variance estimate is also biased downward by O(block / T), which
      makes the procedure mildly liberal when several models are exactly tied: in this
      project's simulations with five tied models and i.i.d. Gaussian losses the full set
      survived in about 86-87% of samples at T = 250 and 88% at T = 1000 with the default
      block, against a nominal 90% (89-90% with ``block=1``). With a unique best model
      its coverage was well above nominal.
    - ``T_max`` compares each model with the average of the set, so it eliminates more
      slowly than ``T_R`` when one model is good and many are similarly bad.
    - The MCS orders models by *unconditional* expected loss on this sample; it does not
      account for models tried and discarded before the comparison.
    - Bootstrap p-values have Monte-Carlo resolution ``1 / n_boot``.
    - Models whose loss series are identical (or differ by a constant) give zero variance
      and raise ``StatsInputError``.
    - Requires ``T >= 10``, ``M >= 2`` and ``n_boot >= 100``.
    """
    try:
        arr = np.asarray(losses, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise StatsInputError("losses is not numeric") from exc
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise StatsInputError("losses must have shape [T, M] with M >= 2")
    if not np.all(np.isfinite(arr)):
        raise StatsInputError("losses contains NaN or infinite values")
    t, m = arr.shape
    if t < 10:
        raise StatsInputError(f"need at least 10 observations, got {t}")
    if not (0.0 < alpha < 1.0):
        raise StatsInputError("alpha must lie strictly between 0 and 1")
    if n_boot < 100:
        raise StatsInputError("n_boot must be at least 100")
    if statistic not in ("range", "max"):
        raise StatsInputError(f"unknown statistic {statistic!r}; use 'range' or 'max'")
    block_used = float(max(2, round(t ** (1.0 / 3.0)))) if block is None else float(block)
    if not np.isfinite(block_used) or block_used < 1.0 or block_used > t:
        raise StatsInputError("block must lie between 1 and T")
    for i in range(m):
        for j in range(i + 1, m):
            if _is_constant(arr[:, i] - arr[:, j]):
                raise StatsInputError(
                    f"models {i} and {j} have a constant loss differential (duplicate?)"
                )
    rng = np.random.default_rng(seed)
    indices = stationary_bootstrap_indices(t, block_used, n_boot, rng)
    p_values, order = _mcs_from_indices(arr, indices, statistic)
    included = tuple(int(i) for i in np.flatnonzero(p_values >= alpha))
    return MCSResult(
        included=included,
        p_values=p_values,
        elimination_order=tuple(order),
        alpha=alpha,
        statistic=statistic,
        block=block_used,
        n_boot=n_boot,
        n_obs=t,
        seed=seed,
    )
