# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The overfitting demonstration: how good does the best of N strategies look when
nothing is real, and where does an actual result fall in that distribution?

Sources.

* Bailey, D. H. and López de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting
  for Selection Bias, Backtest Overfitting, and Non-Normality", Journal of Portfolio
  Management 40(5), 94-107: the approximate expected maximum of ``N`` independent
  skill-less Sharpe ratios (``quantlab.engines.stats.sharpe.expected_max_sharpe``).
* White, H. (2000), "A Reality Check for Data Snooping", Econometrica 68(5), 1097-1126:
  building the null distribution of the best of many strategies by a joint stationary
  bootstrap of their demeaned returns.

**Simulated null** (:func:`simulate_max_sharpe_null`). Each path draws ``N`` Gaussian
return series of length ``T`` with zero mean, unit variance and common pairwise
correlation ``rho`` (``x_k = sqrt(rho) f + sqrt(1 - rho) e_k``), computes each series'
annualised Sharpe ratio (sample mean over sample standard deviation, ``ddof=1``, times
``sqrt(periods_per_year)``) and keeps the maximum.

The analytical benchmark is ``expected_max_sharpe(N, s * sqrt(1 - rho))`` where ``s`` is
the standard deviation of one estimated annualised Sharpe ratio under the null. For
Gaussian returns ``sqrt(T)`` times the per-bar Sharpe estimate is Student-t with
``T - 1`` degrees of freedom, whose variance is ``(T - 1) / (T - 3)``, so
``s = sqrt(periods_per_year * (T - 1) / (T * (T - 3)))`` exactly. The factor
``sqrt(1 - rho)`` follows from ``max_k x_k = sqrt(rho) f + sqrt(1 - rho) max_k e_k`` with
``E[f] = 0``: correlated trials are fewer effective trials, and the expected maximum
falls. Two approximations remain and are visible in the tests: the Bailey-López de Prado
expression overstates the exact expected maximum of ``N`` normals by about 2% at
``N = 10`` and under 1% at ``N = 100``; and with correlation the Sharpe ratios are only
approximately a common factor plus independent noise (sample standard deviations
differ).

**Null from actual trials** (:func:`max_sharpe_null_from_trials`), for a ``[T, K]``
matrix of the returns of the K strategies actually tried. Two constructions:

* ``"bootstrap"`` (default): subtract each strategy's mean, then resample whole rows
  with the stationary bootstrap. Keeps the correlation between trials, each trial's
  volatility, skewness and fat tails, and serial dependence up to the block length;
  imposes only "every true mean is zero". This is White's construction and makes the
  fewest assumptions, so it is the default.
* ``"sign_flip"``: multiply each row (date) by an independent random sign, the same sign
  for every strategy. Keeps the correlation between trials and the exact magnitudes of
  returns date by date (so volatility clustering stays in place), with no block length
  to choose; but it is valid only if returns are symmetric about zero under the null
  and it destroys serial correlation in the sign of returns. A strategy with negative
  skew (many small gains, rare large losses) violates the symmetry.

Neither construction runs a strategy or reads market data: the inputs are return series
of trials that were already executed and ledgered. The trial matrix must hold every
variant tried, not only the survivors, or the null understates the selection.

The p-value is one-sided, ``(1 + #{null max >= observed}) / (paths + 1)``, reported with
its Monte Carlo standard error.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantlab.domain.errors import SpecError
from quantlab.domain.simulation import DEFAULT_QUANTILES, OverfittingSpec, SimulationSpec
from quantlab.engines.simulate.result import (
    SimulationResult,
    build_result,
    path_seeds,
    resolve_paths,
    simulated_p_value,
)
from quantlab.engines.stats.bootstrap import resolve_block
from quantlab.engines.stats.resample import stationary_bootstrap_indices
from quantlab.engines.stats.sharpe import expected_max_sharpe

FloatArray = NDArray[np.float64]
NullMethod = Literal["bootstrap", "sign_flip"]
_LABEL = "null distribution: every strategy has zero true mean; only selection is at work"


def _max_sharpe(x: FloatArray, periods_per_year: float) -> float:
    """Largest annualised Sharpe ratio among the columns of ``[T, K]`` returns."""
    sd = x.std(axis=0, ddof=1)
    if bool((sd <= 0).any()):
        raise SpecError("a trial has constant returns; its Sharpe ratio is undefined")
    return float((x.mean(axis=0) / sd).max() * math.sqrt(periods_per_year))


def null_sharpe_std(n_obs: int, periods_per_year: float) -> float:
    """Exact standard deviation of the annualised Sharpe ratio estimate of ``n_obs``
    i.i.d. normal returns with zero mean (derivation in the module docstring)."""
    if n_obs < 4:
        raise SpecError("the variance of the Sharpe estimate needs at least 4 observations")
    return math.sqrt(periods_per_year * (n_obs - 1.0) / (n_obs * (n_obs - 3.0)))


def analytical_expected_max(spec: OverfittingSpec) -> float:
    """Bailey-López de Prado expected maximum annualised Sharpe ratio for the spec,
    with the equicorrelation factor ``sqrt(1 - rho)``."""
    s = null_sharpe_std(spec.n_obs, spec.periods_per_year)
    return expected_max_sharpe(float(spec.n_trials), s * math.sqrt(1.0 - spec.avg_correlation))


def max_sharpe_draws(spec: OverfittingSpec, paths: Sequence[int] | None = None) -> FloatArray:
    """The best annualised Sharpe ratio on each requested path (all by default).

    Entry ``k`` belongs to path ``paths[k]`` and is bit-identical however the paths are
    ordered or split: each path is simulated and reduced on its own.
    """
    seeds = path_seeds(spec.seed, spec.n_paths)
    ids = resolve_paths(spec.n_paths, paths)
    rho = spec.avg_correlation
    out = np.empty(len(ids))
    for k, i in enumerate(ids):
        rng = np.random.default_rng(seeds[i])
        x = rng.standard_normal((spec.n_obs, spec.n_trials))
        if rho > 0.0:
            common = rng.standard_normal((spec.n_obs, 1))
            x = math.sqrt(rho) * common + math.sqrt(1.0 - rho) * x
        out[k] = _max_sharpe(x, spec.periods_per_year)
    return out


def _with_observed(
    extras: dict[str, float], draws: FloatArray, observed_sharpe: float | None
) -> dict[str, float]:
    if observed_sharpe is None:
        return extras
    if not math.isfinite(observed_sharpe):
        raise SpecError("observed_sharpe must be finite")
    p, se = simulated_p_value(draws, observed_sharpe)
    extras.update(
        observed_sharpe=float(observed_sharpe),
        observed_percentile=float((draws < observed_sharpe).mean()),
        p_value=p,
        p_value_mcse=se,
    )
    return extras


def simulate_max_sharpe_null(
    spec: OverfittingSpec, *, observed_sharpe: float | None = None
) -> SimulationResult:
    """Distribution of the best in-sample annualised Sharpe ratio among ``spec.n_trials``
    skill-less strategies, with Monte Carlo standard errors.

    ``extras`` holds the analytical expectation (``analytical_expected_max``), the
    standard deviation of a single Sharpe estimate (``sharpe_std``) and, when
    ``observed_sharpe`` (annualised) is given, its percentile in the null distribution
    and the simulated p-value with its Monte Carlo standard error.
    """
    draws = max_sharpe_draws(spec)
    extras = {
        "n_trials": float(spec.n_trials),
        "n_obs": float(spec.n_obs),
        "periods_per_year": spec.periods_per_year,
        "avg_correlation": spec.avg_correlation,
        "sharpe_std": null_sharpe_std(spec.n_obs, spec.periods_per_year),
        "analytical_expected_max": analytical_expected_max(spec),
    }
    return build_result(
        spec.kind,
        seed=spec.seed,
        draws={"max_sharpe": draws},
        quantiles=spec.quantiles,
        extras=_with_observed(extras, draws, observed_sharpe),
        labels=[_LABEL, "Gaussian equicorrelated strategies"],
    )


def trial_null_draws(
    trial_returns: ArrayLike,
    *,
    periods_per_year: float,
    n_paths: int,
    seed: int,
    method: NullMethod = "bootstrap",
    block: float | None = None,
    paths: Sequence[int] | None = None,
) -> FloatArray:
    """Best annualised Sharpe ratio on each requested null path built from actual trial
    returns (see :func:`max_sharpe_null_from_trials`). For ``"bootstrap"`` pass the
    block length explicitly when splitting paths, or every call recomputes it."""
    x = _trials(trial_returns)
    if method not in ("bootstrap", "sign_flip"):
        raise SpecError(f"unknown null method '{method}'")
    t = x.shape[0]
    seeds = path_seeds(seed, n_paths)
    ids = resolve_paths(n_paths, paths)
    out = np.empty(len(ids))
    centred = x - x.mean(axis=0)
    used = resolve_block(centred, block) if method == "bootstrap" else 1.0
    for k, i in enumerate(ids):
        rng = np.random.default_rng(seeds[i])
        if method == "bootstrap":
            sample = centred[stationary_bootstrap_indices(t, used, 1, rng)[0]]
        else:
            sample = x * (2.0 * rng.integers(0, 2, size=(t, 1)) - 1.0)
        out[k] = _max_sharpe(sample, periods_per_year)
    return out


def _trials(trial_returns: ArrayLike) -> FloatArray:
    x = np.asarray(trial_returns, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 1:
        raise SpecError("trial_returns must be a [T, K] array")
    if x.shape[0] < 11:
        raise SpecError("trial_returns needs at least 11 observations")
    if not np.all(np.isfinite(x)):
        raise SpecError("trial_returns contains NaN or infinite values")
    if bool((np.ptp(x, axis=0) == 0).any()):
        raise SpecError("a trial has constant returns; its Sharpe ratio is undefined")
    return x


def max_sharpe_null_from_trials(
    trial_returns: ArrayLike,
    *,
    periods_per_year: float,
    n_paths: int,
    seed: int,
    method: NullMethod = "bootstrap",
    block: float | None = None,
    observed_sharpe: float | None = None,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> SimulationResult:
    """Null distribution of the best annualised Sharpe ratio among the K strategies
    actually tried, built from their ``[T, K]`` returns, and the place of the observed
    best in it.

    ``method="bootstrap"`` (default) demeans each strategy and resamples rows with the
    stationary bootstrap (``block`` automatic when ``None``: the mean of the per-strategy
    Politis-White lengths); ``method="sign_flip"`` flips the sign of whole rows. The
    module docstring says what each preserves and assumes. ``observed_sharpe`` defaults
    to the best annualised Sharpe ratio in ``trial_returns``.
    """
    check = SimulationSpec(n_paths=n_paths, seed=seed, quantiles=tuple(quantiles))
    if not math.isfinite(periods_per_year) or periods_per_year <= 0:
        raise SpecError("periods_per_year must be positive")
    x = _trials(trial_returns)
    used = resolve_block(x - x.mean(axis=0), block) if method == "bootstrap" else 1.0
    draws = trial_null_draws(
        x,
        periods_per_year=periods_per_year,
        n_paths=check.n_paths,
        seed=check.seed,
        method=method,
        block=used if method == "bootstrap" else None,
    )
    sharpes = x.mean(axis=0) / x.std(axis=0, ddof=1) * math.sqrt(periods_per_year)
    observed = float(sharpes.max()) if observed_sharpe is None else observed_sharpe
    extras = {
        "n_trials": float(x.shape[1]),
        "n_obs": float(x.shape[0]),
        "periods_per_year": float(periods_per_year),
        "best_trial_sharpe": float(sharpes.max()),
    }
    if method == "bootstrap":
        extras["block"] = used
    if x.shape[1] >= 2:
        extras["analytical_expected_max"] = expected_max_sharpe(
            float(x.shape[1]), float(sharpes.std(ddof=1))
        )
    return build_result(
        f"overfitting_null_{method}",
        seed=check.seed,
        draws={"max_sharpe": draws},
        quantiles=check.quantiles,
        extras=_with_observed(extras, draws, observed),
        labels=[
            _LABEL,
            "demeaned stationary bootstrap of the trial returns (White 2000)"
            if method == "bootstrap"
            else "row sign-flips of the trial returns (assumes symmetric returns)",
        ],
    )
