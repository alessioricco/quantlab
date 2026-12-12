# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Data generators and tolerances shared by the slow statistical calibration tests.

Every generator takes an explicit ``numpy.random.Generator``; the tests seed them with
fixed integers so that each calibration result is reproducible. Tolerances are four
binomial standard errors, as prescribed in docs/09-testing.md.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

BURN = 200


def ar1(
    shape: tuple[int, ...], phi: float, rng: np.random.Generator, *, df: float | None = None
) -> np.ndarray:
    """Stationary AR(1) paths along the last axis with unit marginal variance.

    Innovations are standard normal, or Student-t with ``df`` degrees of freedom scaled
    to unit variance. ``phi = 0`` gives IID draws.
    """
    full = (*shape[:-1], shape[-1] + BURN)
    if df is None:
        e = rng.standard_normal(full)
    else:
        e = rng.standard_t(df, full) / math.sqrt(df / (df - 2.0))
    x = lfilter([1.0], [1.0, -phi], e, axis=-1)[..., BURN:]
    return np.asarray(x) * math.sqrt(1.0 - phi**2)


def garch(
    shape: tuple[int, ...], rng: np.random.Generator, *, alpha: float = 0.1, beta: float = 0.85
) -> np.ndarray:
    """GARCH(1,1) paths along the last axis: zero mean, unit unconditional variance,
    serially uncorrelated but with volatility clustering and fat tails."""
    full = (*shape[:-1], shape[-1] + BURN)
    z = rng.standard_normal(full)
    x = np.empty(full)
    h = np.ones(full[:-1])
    omega = 1.0 - alpha - beta
    for t in range(full[-1]):
        x[..., t] = np.sqrt(h) * z[..., t]
        h = omega + alpha * x[..., t] ** 2 + beta * h
    return x[..., BURN:]


def tolerance(p: float, n: int, n_se: float = 4.0) -> float:
    """``n_se`` binomial standard errors of a rate with true value ``p`` over ``n`` trials."""
    return n_se * math.sqrt(p * (1.0 - p) / n)


def rejection_rate(p_values: list[float] | np.ndarray, alpha: float = 0.05) -> float:
    return float(np.mean(np.asarray(p_values) < alpha))


def assert_rate(rate: float, expected: float, n: int, what: str) -> None:
    """Assert an empirical rate is within four binomial standard errors of ``expected``."""
    tol = tolerance(expected, n)
    assert abs(rate - expected) <= tol, (
        f"{what}: rate {rate:.4f}, expected {expected:.4f} +/- {tol:.4f}"
    )
