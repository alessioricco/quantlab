# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Performance metrics for a return series. Simple returns; annualisation by the
dataset's periods per year, which is restated in every result."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def max_drawdown(returns: FloatArray) -> tuple[float, int]:
    """Largest peak-to-trough loss of the compounded curve (as a positive fraction) and
    the longest time under water in bars."""
    if returns.size == 0:
        return 0.0, 0
    curve = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(np.concatenate([[1.0], curve]))[1:]
    dd = 1.0 - curve / peak
    under = dd > 1e-15
    longest = run = 0
    for flag in under:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return float(dd.max()), int(longest)


def summarise(returns: FloatArray, periods_per_year: float) -> dict[str, float]:
    """Summary statistics of a per-period simple return series.

    Sharpe and Sortino use a zero risk-free rate (returns are assumed to be in excess of
    cash or self-financing); standard deviations use ``ddof=1``.
    """
    r = np.asarray(returns, dtype=np.float64)
    n = r.size
    out: dict[str, float] = {"n_periods": float(n), "periods_per_year": float(periods_per_year)}
    if n < 2:
        return out
    mean, sd = float(r.mean()), float(r.std(ddof=1))
    downside = np.sqrt(float(np.mean(np.minimum(r, 0.0) ** 2)))
    mdd, under = max_drawdown(r)
    total = float(np.prod(1.0 + r))
    out.update(
        ann_return=mean * periods_per_year,
        cagr=(total ** (periods_per_year / n) - 1.0) if total > 0 else -1.0,
        ann_volatility=sd * np.sqrt(periods_per_year),
        sharpe=(mean / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0,
        sortino=(mean / downside * np.sqrt(periods_per_year)) if downside > 0 else 0.0,
        max_drawdown=mdd,
        max_drawdown_duration=float(under),
        hit_rate=float((r > 0).mean()),
        total_return=total - 1.0,
    )
    if sd > 0:
        z = (r - mean) / r.std(ddof=0)
        out["skewness"] = float((z**3).mean())
        out["excess_kurtosis"] = float((z**4).mean() - 3.0)
    return out
