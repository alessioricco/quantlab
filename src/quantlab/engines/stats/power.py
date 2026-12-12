# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Power and minimum detectable effect, analytically and by simulation.

Sources
-------
- Analytic normal-approximation power and minimum detectable effect: Cohen, J. (1988),
  "Statistical Power Analysis for the Behavioral Sciences", 2nd ed., Lawrence Erlbaum;
  Bloom, H. S. (1995), "Minimum Detectable Effects: A Simple Way to Report the
  Statistical Power of Experimental Designs", Evaluation Review 19(5), 547-556. For a
  one-sided level-``alpha`` z-test with standard error ``se``, power against effect
  ``d`` is ``Phi(d/se - z_{1-alpha})``, so the smallest effect with the target power is
  ``(z_{1-alpha} + z_{power}) * se``; the two-sided version replaces ``alpha`` with
  ``alpha/2`` (ignoring the negligible probability of rejecting in the wrong tail).
- Simulation-based power is plain Monte Carlo: the rejection rate over ``n_sim``
  simulated datasets, with binomial standard error ``sqrt(p (1 - p) / n_sim)``.

Limitations: simulated power is only as good as ``simulate_fn`` (dependence, tails and
costs must resemble the real data). The search for the minimum detectable effect
assumes power is non-decreasing in the effect along the supplied grid, and reports a
grid point, not an interpolated value.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
from scipy import stats as sps

from quantlab.engines.stats.hac import check_alternative
from quantlab.engines.stats.types import Alternative, StatsInputError

SimulateFn = Callable[[float, np.random.Generator], Any]
TestFn = Callable[[Any], float]


def _check_alpha_power(alpha: float, power: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise StatsInputError("alpha must be strictly between 0 and 1")
    if not 0.0 < power < 1.0:
        raise StatsInputError("power must be strictly between 0 and 1")


def analytic_mde(
    se: float, *, alpha: float, power: float = 0.8, alternative: Alternative = "greater"
) -> float:
    """Minimum detectable effect of a z-test: ``(z_{1-alpha} + z_{power}) * se``.

    ``se`` is the standard error of the estimate at the planned sample size. For
    "two-sided" ``alpha/2`` is used. The result is a magnitude: for "less" the detectable
    effect is minus the returned value.
    """
    check_alternative(alternative)
    _check_alpha_power(alpha, power)
    if not (math.isfinite(se) and se > 0.0):
        raise StatsInputError("se must be positive and finite")
    tail = alpha / 2.0 if alternative == "two-sided" else alpha
    return float((sps.norm.ppf(1.0 - tail) + sps.norm.ppf(power)) * se)


def analytic_power(
    effect: float, se: float, *, alpha: float, alternative: Alternative = "greater"
) -> float:
    """Normal-approximation power of a level-``alpha`` z-test against ``effect``.

    For "two-sided" both rejection tails are included.
    """
    check_alternative(alternative)
    _check_alpha_power(alpha, 0.5)
    if not (math.isfinite(se) and se > 0.0):
        raise StatsInputError("se must be positive and finite")
    shift = effect / se
    if alternative == "greater":
        return float(sps.norm.sf(sps.norm.ppf(1.0 - alpha) - shift))
    if alternative == "less":
        return float(sps.norm.cdf(sps.norm.ppf(alpha) - shift))
    z = float(sps.norm.ppf(1.0 - alpha / 2.0))
    return float(sps.norm.sf(z - shift) + sps.norm.cdf(-z - shift))


def _effect_rng(seed: int, effect: float) -> np.random.Generator:
    """Independent, reproducible stream for one (seed, effect) pair.

    Keyed on the bit pattern of the effect, so the simulated power at an effect does not
    depend on which other effects are evaluated, or in what order.
    """
    bits = int(np.float64(effect).view(np.uint64))
    return np.random.default_rng(np.random.SeedSequence([seed, bits & 0xFFFFFFFF, bits >> 32]))


def _rejection_rate(
    test_fn: TestFn,
    simulate_fn: SimulateFn,
    effect: float,
    alpha: float,
    n_sim: int,
    seed: int,
) -> float:
    rng = _effect_rng(seed, effect)
    rejections = 0
    for _ in range(n_sim):
        p = float(test_fn(simulate_fn(effect, rng)))
        if not 0.0 <= p <= 1.0:
            raise StatsInputError(f"test_fn returned an invalid p-value: {p!r}")
        rejections += p < alpha
    return rejections / n_sim


def _check_sim_args(effects: Sequence[float], alpha: float, n_sim: int, seed: int) -> list[float]:
    _check_alpha_power(alpha, 0.5)
    if isinstance(n_sim, bool) or int(n_sim) != n_sim or n_sim < 1:
        raise StatsInputError("n_sim must be a positive integer")
    if isinstance(seed, bool) or int(seed) != seed or seed < 0:
        raise StatsInputError("seed must be a non-negative integer")
    out = [float(e) for e in effects]
    if not out or not all(math.isfinite(e) for e in out):
        raise StatsInputError("effects must be a non-empty sequence of finite numbers")
    if len(set(out)) != len(out):
        raise StatsInputError("effects must be distinct")
    return out


def power_by_simulation(
    test_fn: TestFn,
    simulate_fn: SimulateFn,
    *,
    effects: Sequence[float],
    alpha: float,
    n_sim: int,
    seed: int,
) -> dict[float, float]:
    """Monte-Carlo rejection rate of a test at each effect size.

    ``simulate_fn(effect, rng)`` returns one dataset with the effect planted;
    ``test_fn(data)`` returns a p-value; a rejection is ``p < alpha``. Returns
    ``{effect: rejection rate}``. An effect of zero (the null) gives the test's size.
    The Monte-Carlo standard error of each rate ``r`` is ``sqrt(r (1 - r) / n_sim)``.
    """
    grid = _check_sim_args(effects, alpha, n_sim, seed)
    return {e: _rejection_rate(test_fn, simulate_fn, e, alpha, n_sim, seed) for e in grid}


@dataclass(frozen=True)
class MDEResult:
    """Minimum detectable effect found on a grid.

    ``effect`` is the smallest grid effect whose simulated power reached ``target_power``
    (``None`` if even the largest did not: the test is under-powered over the whole
    grid). ``power`` and ``mc_se`` are the simulated power and its Monte-Carlo standard
    error at that effect (at the largest grid effect when ``effect`` is ``None``).
    ``evaluated`` maps every effect that was simulated to its power.
    """

    effect: float | None
    power: float
    mc_se: float
    target_power: float
    alpha: float
    n_sim: int
    evaluated: dict[float, float] = field(default_factory=dict)


def minimum_detectable_effect(
    test_fn: TestFn,
    simulate_fn: SimulateFn,
    *,
    effects: Sequence[float],
    alpha: float,
    power: float = 0.8,
    n_sim: int,
    seed: int,
) -> MDEResult:
    """Smallest effect on a grid that the test detects with the target power.

    ``effects`` must be strictly increasing. Power is assumed non-decreasing along the
    grid, so a bisection evaluates only about ``log2(len(effects))`` grid points. Each
    effect uses the same random stream as :func:`power_by_simulation` with the same
    ``seed``, so the two agree exactly. A simulated power within about two
    ``mc_se`` of the target is not distinguishable from it; increase ``n_sim`` if that
    matters.
    """
    grid = _check_sim_args(effects, alpha, n_sim, seed)
    _check_alpha_power(alpha, power)
    if any(b <= a for a, b in pairwise(grid)):
        raise StatsInputError("effects must be strictly increasing")
    evaluated: dict[float, float] = {}

    def rate(i: int) -> float:
        if grid[i] not in evaluated:
            evaluated[grid[i]] = _rejection_rate(test_fn, simulate_fn, grid[i], alpha, n_sim, seed)
        return evaluated[grid[i]]

    def result(i: int, found: bool) -> MDEResult:
        r = rate(i)
        return MDEResult(
            effect=grid[i] if found else None,
            power=r,
            mc_se=math.sqrt(r * (1.0 - r) / n_sim),
            target_power=power,
            alpha=alpha,
            n_sim=n_sim,
            evaluated=dict(sorted(evaluated.items())),
        )

    hi = len(grid) - 1
    if rate(hi) < power:
        return result(hi, False)
    lo = 0
    # Invariant: power(grid[hi]) >= target; every index below lo is below target.
    while lo < hi:
        mid = (lo + hi) // 2
        if rate(mid) >= power:
            hi = mid
        else:
            lo = mid + 1
    return result(hi, True)
