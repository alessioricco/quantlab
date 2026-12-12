# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Common result type of the simulation lab, and Monte Carlo standard errors.

Every simulator returns a :class:`SimulationResult`: the per-path draws of each outcome,
and for each outcome its mean, standard deviation and quantiles together with the Monte
Carlo standard error (MCSE) of every reported mean and quantile, so that simulation noise
can be told from signal (docs/05-engines.md). MCSEs describe the error from using a
finite number of paths only; they say nothing about whether the simulated world resembles
the real one.

Standard errors used:

* mean of ``n`` independent draws: ``s / sqrt(n)`` with ``s`` the sample standard
  deviation (``ddof=1``);
* quantile ``q``: the distribution-free order-statistic method of Woodruff (1952),
  "Confidence Intervals for Medians and Other Position Measures", Journal of the American
  Statistical Association 47(260), 635-646. The empirical distribution function at the
  true quantile has standard error ``d = sqrt(q (1 - q) / n)``; mapping ``q -/+ d`` back
  through the sample quantile function gives a one-standard-error band whose half-width
  is the standard error: ``(Q(q + d) - Q(q - d)) / 2``. No density estimate is needed.
  It is unreliable when ``q -/+ d`` leaves ``(0, 1)`` (too few paths for that tail); the
  levels are then clipped and the width rescaled.
* a proportion ``p`` (simulated p-value): ``sqrt(p (1 - p) / n)``.

Independent streams: path ``i`` of a run with seed ``s`` always uses the ``i``-th child
of ``numpy.random.SeedSequence(s)`` (decision D12), so a path's draws do not depend on
how many paths are requested, on the order they are computed in, or on how they are
split into chunks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from quantlab.domain.errors import SpecError
from quantlab.domain.simulation import DEFAULT_QUANTILES

FloatArray = NDArray[np.float64]


def path_seeds(seed: int, n_paths: int) -> list[np.random.SeedSequence]:
    """One independent seed sequence per path, derived from the run seed."""
    if seed < 0:
        raise SpecError("seed must be a non-negative integer")
    if n_paths < 1:
        raise SpecError("n_paths must be positive")
    return np.random.SeedSequence(seed).spawn(n_paths)


def resolve_paths(n_paths: int, paths: Sequence[int] | None) -> list[int]:
    """The path ids to compute: all of them in order, or the requested subset/order."""
    if paths is None:
        return list(range(n_paths))
    ids = [int(i) for i in paths]
    if any(i < 0 or i >= n_paths for i in ids):
        raise SpecError(f"path ids must lie in [0, {n_paths})")
    if len(set(ids)) != len(ids):
        raise SpecError("path ids must be distinct")
    return ids


def mean_se(x: FloatArray) -> float:
    """Monte Carlo standard error of the mean of independent draws."""
    n = x.shape[0]
    if n < 2:
        raise SpecError("a standard error needs at least 2 draws")
    return float(x.std(ddof=1) / math.sqrt(n))


def quantile_se(x: FloatArray, q: float) -> float:
    """Monte Carlo standard error of the sample ``q``-quantile (Woodruff 1952)."""
    n = x.shape[0]
    if n < 2:
        raise SpecError("a standard error needs at least 2 draws")
    if not 0.0 < q < 1.0:
        raise SpecError("quantile level must lie strictly between 0 and 1")
    d = math.sqrt(q * (1.0 - q) / n)
    lo, hi = max(q - d, 0.0), min(q + d, 1.0)
    width = float(np.quantile(x, hi) - np.quantile(x, lo))
    return width * d / (hi - lo)


def proportion_se(p: float, n: int) -> float:
    """Monte Carlo standard error of a proportion estimated from ``n`` independent draws."""
    if n < 1:
        raise SpecError("a standard error needs at least 1 draw")
    return math.sqrt(max(p * (1.0 - p), 0.0) / n)


def quantile_key(q: float) -> str:
    """``0.05 -> 'q05'``, ``0.5 -> 'q50'``, ``0.975 -> 'q97.5'``."""
    text = f"{100.0 * q:g}"
    return "q" + (text if "." in text else text.zfill(2))


@dataclass(frozen=True)
class MetricDistribution:
    """Distribution of one outcome across paths, with Monte Carlo standard errors."""

    name: str
    n: int
    mean: float
    mean_se: float
    std: float
    quantiles: dict[float, float]
    quantile_se: dict[float, float]

    def as_dict(self) -> dict[str, float]:
        out = {
            f"{self.name}_mean": self.mean,
            f"{self.name}_mean_mcse": self.mean_se,
            f"{self.name}_std": self.std,
        }
        for q, v in self.quantiles.items():
            out[f"{self.name}_{quantile_key(q)}"] = v
            out[f"{self.name}_{quantile_key(q)}_mcse"] = self.quantile_se[q]
        return out


def describe(
    name: str, draws: FloatArray, quantiles: Sequence[float] = DEFAULT_QUANTILES
) -> MetricDistribution:
    """Summarise independent draws of one outcome. Non-finite draws are an error, not
    silently dropped."""
    x = np.asarray(draws, dtype=np.float64)
    if x.ndim != 1 or x.shape[0] < 2:
        raise SpecError(f"'{name}': need a 1-D array of at least 2 draws")
    if not np.all(np.isfinite(x)):
        raise SpecError(f"'{name}': {int((~np.isfinite(x)).sum())} non-finite draws")
    return MetricDistribution(
        name=name,
        n=int(x.shape[0]),
        mean=float(x.mean()),
        mean_se=mean_se(x),
        std=float(x.std(ddof=1)),
        quantiles={float(q): float(np.quantile(x, q)) for q in quantiles},
        quantile_se={float(q): quantile_se(x, q) for q in quantiles},
    )


@dataclass(frozen=True)
class SimulationResult:
    """Outcome of one simulation run.

    ``draws[name][i]`` is the outcome of path ``i``. ``extras`` carries scalar facts about
    the run (block length used, analytical benchmarks, a simulated p-value and its MCSE).
    """

    kind: str
    seed: int
    n_paths: int
    draws: dict[str, FloatArray]
    metrics: dict[str, MetricDistribution]
    extras: dict[str, float] = field(default_factory=dict)
    labels: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        """Flat dict of floats: seed, path count, every mean/std/quantile with its MCSE,
        and the extras."""
        out: dict[str, float] = {"seed": float(self.seed), "n_paths": float(self.n_paths)}
        for dist in self.metrics.values():
            out.update(dist.as_dict())
        out.update(self.extras)
        return out


def build_result(
    kind: str,
    *,
    seed: int,
    draws: dict[str, FloatArray],
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    extras: dict[str, float] | None = None,
    labels: list[str] | None = None,
) -> SimulationResult:
    sizes = {v.shape[0] for v in draws.values()}
    if len(sizes) != 1:
        raise SpecError("every outcome must have one draw per path")
    frozen: dict[str, FloatArray] = {}
    for name, values in draws.items():
        arr = np.array(values, dtype=np.float64)
        arr.setflags(write=False)
        frozen[name] = arr
    return SimulationResult(
        kind=kind,
        seed=seed,
        n_paths=sizes.pop(),
        draws=frozen,
        metrics={name: describe(name, v, quantiles) for name, v in frozen.items()},
        extras=dict(extras or {}),
        labels=list(labels or []),
    )


def simulated_p_value(null_draws: FloatArray, observed: float) -> tuple[float, float]:
    """One-sided p-value of ``observed`` against simulated null draws, and its MCSE.

    ``p = (1 + #{draw >= observed}) / (n + 1)``, which counts the observed value as one
    of the null outcomes and therefore can never be zero (Davison and Hinkley 1997,
    "Bootstrap Methods and their Application", chapter 4). The standard error is the
    binomial one of the raw proportion ``#{draw >= observed} / n``.
    """
    n = int(null_draws.shape[0])
    k = int((null_draws >= observed).sum())
    return (k + 1) / (n + 1), proportion_se(k / n, n)
