# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Parametric Monte Carlo: fit a return process, simulate forward paths, summarise
outcomes (terminal return, maximum drawdown, time under water).

Processes and sources:

* **i.i.d. normal** and **i.i.d. Student-t** (location-scale). Fitted by maximum
  likelihood: sample mean and standard deviation (``ddof=1``) for the normal,
  ``scipy.stats.t.fit`` for the t.
* **GARCH(1,1)** with constant mean and normal innovations. Bollerslev, T. (1986),
  "Generalized Autoregressive Conditional Heteroskedasticity", Journal of Econometrics
  31(3), 307-327. ``h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}``. Estimated by
  quasi-maximum likelihood with the ``arch`` package (on returns in percent, converted
  back); **simulated here**, from the fitted parameters, not by ``arch``. Moments used
  by the tests: unconditional variance ``omega / (1 - alpha - beta)``; and, since
  ``e_t^2`` follows an ARMA(1,1) with AR coefficient ``alpha + beta`` and MA coefficient
  ``-beta``, the autocorrelations of squared innovations are
  ``rho_1 = alpha (1 - alpha beta - beta^2) / (1 - 2 alpha beta - beta^2)`` and
  ``rho_k = rho_1 (alpha + beta)^(k-1)`` (the ARMA(1,1) autocorrelation function; they
  exist when the fourth moment is finite, ``3 alpha^2 + 2 alpha beta + beta^2 < 1``).
* **Two-state Markov regime switching** in mean and variance. Hamilton, J. D. (1989), "A
  New Approach to the Economic Analysis of Nonstationary Time Series and the Business
  Cycle", Econometrica 57(2), 357-384. Stationary state probabilities
  ``pi_0 = (1 - p_11) / (2 - p_00 - p_11)``; the marginal distribution is a two-component
  normal mixture, so ``mean = sum pi_s mu_s`` and
  ``variance = sum pi_s (sigma_s^2 + mu_s^2) - mean^2``. Fitting uses
  ``statsmodels.tsa.regime_switching.MarkovRegression`` (``k_regimes=2``, constant
  trend, switching variance) on returns in percent. Its likelihood is multi-modal; the
  fit is deterministic (default start values) but a local optimum is possible, so check
  the fitted parameters before relying on them.

Returns are simple per-bar returns; a simulated return below -100% is treated as ruin
(clipped to -1). Path ``i`` draws from the ``i``-th child stream of the run seed, and
every outcome of a path is computed from that path alone, so results do not depend on
the order or grouping in which paths are computed.

The fit functions take a bare return series, so they cannot tell real data from
synthetic. The caller must say (``synthetic=``); fitting real data requires a recorded
trial ticket, like every other model fit on real data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats as sps

from quantlab.domain.errors import LedgerError, SpecError
from quantlab.domain.simulation import (
    Garch11Process,
    IIDNormalProcess,
    MonteCarloSpec,
    ProcessKind,
    RegimeSwitchingProcess,
    StudentTProcess,
)
from quantlab.domain.specs import UNRECORDED, TrialTicket
from quantlab.engines.simulate.result import (
    SimulationResult,
    build_result,
    path_seeds,
    resolve_paths,
)

FloatArray = NDArray[np.float64]
Process = IIDNormalProcess | StudentTProcess | Garch11Process | RegimeSwitchingProcess
_MIN_OBS_FIT = {"iid_normal": 2, "student_t": 20, "garch11": 100, "regime_switching": 100}
_PERCENT = 100.0


# --- theoretical moments --------------------------------------------------------------


def regime_stationary_probabilities(process: RegimeSwitchingProcess) -> tuple[float, float]:
    p00, p11 = process.p_stay
    pi0 = (1.0 - p11) / (2.0 - p00 - p11)
    return pi0, 1.0 - pi0


def process_mean(process: Process) -> float:
    """Unconditional per-bar mean of the process."""
    if isinstance(process, IIDNormalProcess):
        return process.mean
    if isinstance(process, StudentTProcess):
        return process.loc
    if isinstance(process, Garch11Process):
        return process.mu
    pi0, pi1 = regime_stationary_probabilities(process)
    return pi0 * process.means[0] + pi1 * process.means[1]


def process_variance(process: Process) -> float:
    """Unconditional per-bar variance of the process."""
    if isinstance(process, IIDNormalProcess):
        return process.std**2
    if isinstance(process, StudentTProcess):
        return process.scale**2 * process.df / (process.df - 2.0)
    if isinstance(process, Garch11Process):
        return process.omega / (1.0 - process.alpha - process.beta)
    pi0, pi1 = regime_stationary_probabilities(process)
    second = pi0 * (process.stds[0] ** 2 + process.means[0] ** 2) + pi1 * (
        process.stds[1] ** 2 + process.means[1] ** 2
    )
    return second - process_mean(process) ** 2


def garch_squared_acf(process: Garch11Process, lag: int) -> float:
    """Autocorrelation at ``lag`` of the squared innovations of a GARCH(1,1) process
    (formula in the module docstring). Raises if the fourth moment is not finite."""
    a, b = process.alpha, process.beta
    if lag < 1:
        raise SpecError("lag must be >= 1")
    if 3.0 * a * a + 2.0 * a * b + b * b >= 1.0:
        raise SpecError("squared-return autocorrelations need 3a^2 + 2ab + b^2 < 1")
    rho1 = a * (1.0 - a * b - b * b) / (1.0 - 2.0 * a * b - b * b)
    return rho1 * (a + b) ** (lag - 1)


# --- fitting --------------------------------------------------------------------------


def _clean(returns: ArrayLike, kind: str) -> FloatArray:
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 1:
        raise SpecError("returns must be a 1-D series")
    if not np.all(np.isfinite(x)):
        raise SpecError("returns contain NaN or infinite values")
    if x.shape[0] < _MIN_OBS_FIT[kind]:
        raise SpecError(f"fitting '{kind}' needs at least {_MIN_OBS_FIT[kind]} observations")
    if float(np.ptp(x)) == 0.0:
        raise SpecError("returns are constant; nothing to fit")
    return x


def _fit_garch(x: FloatArray, condition_on_last: bool) -> Garch11Process:
    from arch import arch_model

    model = arch_model(
        _PERCENT * x, mean="constant", vol="garch", p=1, q=1, dist="normal", rescale=False
    )
    res: Any = model.fit(disp="off", show_warning=False)
    params: Any = res.params
    alpha, beta = float(params["alpha[1]"]), float(params["beta[1]"])
    if alpha + beta >= 1.0:
        raise SpecError(
            f"fitted GARCH(1,1) is not covariance stationary (alpha + beta = {alpha + beta:.4f}); "
            "it has no unconditional variance to simulate around"
        )
    initial: float | None = None
    if condition_on_last:
        forecast: Any = res.forecast(horizon=1)
        initial = float(forecast.variance.iloc[-1, 0]) / _PERCENT**2
    return Garch11Process(
        mu=float(params["mu"]) / _PERCENT,
        omega=float(params["omega"]) / _PERCENT**2,
        alpha=alpha,
        beta=beta,
        initial_variance=initial,
    )


def _fit_regimes(x: FloatArray) -> RegimeSwitchingProcess:
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    model: Any = MarkovRegression(_PERCENT * x, k_regimes=2, trend="c", switching_variance=True)
    res: Any = model.fit()
    params = dict(zip(model.param_names, np.asarray(res.params, dtype=np.float64), strict=True))
    p00, p11 = float(params["p[0->0]"]), 1.0 - float(params["p[1->0]"])
    return RegimeSwitchingProcess(
        means=(float(params["const[0]"]) / _PERCENT, float(params["const[1]"]) / _PERCENT),
        stds=(
            math.sqrt(float(params["sigma2[0]"])) / _PERCENT,
            math.sqrt(float(params["sigma2[1]"])) / _PERCENT,
        ),
        p_stay=(p00, p11),
    )


def fit_process(
    returns: ArrayLike,
    kind: ProcessKind,
    *,
    synthetic: bool,
    ticket: TrialTicket = UNRECORDED,
    condition_on_last: bool = False,
) -> Process:
    """Fit the named process to a per-bar return series and return its specification.

    ``synthetic`` states whether the series comes from synthetic data; a real series
    needs a recorded trial ticket (raises :class:`LedgerError` otherwise). For
    ``garch11``, ``condition_on_last=True`` sets the starting variance of simulated paths
    to the model's one-step-ahead forecast at the end of the sample ("from here"),
    instead of starting from the stationary distribution.
    """
    if not synthetic and not ticket.recorded:
        raise LedgerError(
            "refusing to fit a process to real data without a trial-ledger entry; "
            "use quantlab.research to run experiments"
        )
    if kind not in _MIN_OBS_FIT:
        raise SpecError(f"unknown process '{kind}'; available: {sorted(_MIN_OBS_FIT)}")
    x = _clean(returns, kind)
    if kind == "iid_normal":
        return IIDNormalProcess(mean=float(x.mean()), std=float(x.std(ddof=1)))
    if kind == "student_t":
        df, loc, scale = (float(v) for v in sps.t.fit(x))
        if df <= 2.0:
            raise SpecError(
                f"fitted Student-t has df = {df:.2f} <= 2: infinite variance, not simulated"
            )
        return StudentTProcess(loc=loc, scale=scale, df=df)
    if kind == "garch11":
        return _fit_garch(x, condition_on_last)
    return _fit_regimes(x)


# --- simulation -----------------------------------------------------------------------


def simulate_paths(
    process: Process,
    *,
    horizon: int,
    n_paths: int,
    seed: int,
    paths: Sequence[int] | None = None,
) -> FloatArray:
    """Simulated per-bar returns, ``[len(paths), horizon]`` (all paths by default).

    ``paths`` may be any subset of ``range(n_paths)`` in any order; row ``k`` is path
    ``paths[k]`` and is bit-identical however the paths are split.
    """
    if horizon < 1:
        raise SpecError("horizon must be positive")
    seeds = path_seeds(seed, n_paths)
    ids = resolve_paths(n_paths, paths)
    rngs = [np.random.default_rng(seeds[i]) for i in ids]
    if isinstance(process, IIDNormalProcess):
        z = np.stack([rng.standard_normal(horizon) for rng in rngs])
        return process.mean + process.std * z
    if isinstance(process, StudentTProcess):
        z = np.stack([rng.standard_t(process.df, horizon) for rng in rngs])
        return process.loc + process.scale * z
    if isinstance(process, Garch11Process):
        return _simulate_garch(process, rngs, horizon)
    return _simulate_regimes(process, rngs, horizon)


def _simulate_garch(
    process: Garch11Process, rngs: list[np.random.Generator], horizon: int
) -> FloatArray:
    burn = 0 if process.initial_variance is not None else process.burn_in
    z = np.stack([rng.standard_normal(burn + horizon) for rng in rngs])
    h = np.full(len(rngs), process.initial_variance or process_variance(process))
    out = np.empty((len(rngs), horizon))
    for t in range(burn + horizon):
        e = np.sqrt(h) * z[:, t]
        if t >= burn:
            out[:, t - burn] = process.mu + e
        h = process.omega + process.alpha * e * e + process.beta * h
    return out


def _simulate_regimes(
    process: RegimeSwitchingProcess, rngs: list[np.random.Generator], horizon: int
) -> FloatArray:
    z = np.stack([rng.standard_normal(horizon) for rng in rngs])
    u = np.stack([rng.random(horizon) for rng in rngs])
    pi0, _ = regime_stationary_probabilities(process)
    means, stds, stay = (np.asarray(v) for v in (process.means, process.stds, process.p_stay))
    state = (u[:, 0] >= pi0).astype(np.int64)
    out = np.empty((len(rngs), horizon))
    for t in range(horizon):
        if t > 0:
            state = np.where(u[:, t] < stay[state], state, 1 - state)
        out[:, t] = means[state] + stds[state] * z[:, t]
    return out


def path_outcomes(returns: FloatArray) -> dict[str, FloatArray]:
    """Outcomes of each path of a ``[P, H]`` array of per-bar simple returns.

    * ``terminal_return``: compounded return over the horizon;
    * ``max_drawdown``: largest peak-to-trough loss, as a positive fraction (the starting
      value counts as the first peak), as in ``backtest.metrics.max_drawdown``;
    * ``max_time_under_water``: longest run of bars below the running peak;
    * ``frac_time_under_water``: share of bars below the running peak.
    """
    r = np.maximum(np.asarray(returns, dtype=np.float64), -1.0)
    if r.ndim != 2 or r.shape[1] < 1:
        raise SpecError("returns must be a [paths, horizon] array")
    curve = np.cumprod(1.0 + r, axis=1)
    peak = np.maximum.accumulate(np.maximum(curve, 1.0), axis=1)
    under = (1.0 - curve / peak) > 1e-15
    longest = np.zeros(r.shape[0])
    run = np.zeros(r.shape[0])
    for t in range(r.shape[1]):
        run = np.where(under[:, t], run + 1.0, 0.0)
        longest = np.maximum(longest, run)
    return {
        "terminal_return": curve[:, -1] - 1.0,
        "max_drawdown": (1.0 - curve / peak).max(axis=1),
        "max_time_under_water": longest,
        "frac_time_under_water": under.sum(axis=1) / r.shape[1],
    }


def monte_carlo(spec: MonteCarloSpec) -> SimulationResult:
    """Simulate ``spec.n_paths`` paths of ``spec.process`` and summarise their outcomes
    with Monte Carlo standard errors. ``extras`` holds the process's unconditional
    per-bar mean and variance and the horizon in years."""
    returns = simulate_paths(
        spec.process, horizon=spec.horizon, n_paths=spec.n_paths, seed=spec.seed
    )
    return build_result(
        spec.kind,
        seed=spec.seed,
        draws=path_outcomes(returns),
        quantiles=spec.quantiles,
        extras={
            "horizon": float(spec.horizon),
            "horizon_years": spec.horizon / spec.periods_per_year,
            "process_mean": process_mean(spec.process),
            "process_variance": process_variance(spec.process),
        },
        labels=[
            f"parametric Monte Carlo from a {spec.process.kind} process: outcomes are only "
            "as good as that model of returns",
            "Monte Carlo standard errors measure simulation noise only, not model error",
        ],
    )
