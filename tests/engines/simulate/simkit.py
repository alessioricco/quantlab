# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Panels and specs shared by the simulation-lab tests."""

from __future__ import annotations

import numpy as np

from quantlab.data.pit import Panel, synthetic_panel
from quantlab.domain.specs import (
    BacktestSpec,
    CostSpec,
    ExecutionSpec,
    Period,
    PortfolioSpec,
    SignalSpec,
)

PERIOD = Period(start="2000-01-01", end="2001-01-01")  # unused by in-memory panels


def feature_spec(
    *,
    lag_bars: int = 1,
    costs: CostSpec | None = None,
    capital: float = 1_000_000.0,
    participation_cap: float | None = None,
) -> BacktestSpec:
    """Long-short, weights proportional to the feature ``s``."""
    return BacktestSpec(
        dataset="memory",
        period=PERIOD,
        signal=SignalSpec(name="feature", params={"name": "s"}, transform="zscore"),
        portfolio=PortfolioSpec(rule="signal_proportional"),
        execution=ExecutionSpec(lag_bars=lag_bars, participation_cap=participation_cap),
        costs=costs or CostSpec(commission_bps=0.0, half_spread_bps=0.0),
        capital=capital,
    )


def equal_weight_spec(costs: CostSpec | None = None) -> BacktestSpec:
    """Fully invested, equal-weighted, rebalanced every bar."""
    return BacktestSpec(
        dataset="memory",
        period=PERIOD,
        signal=SignalSpec(name="constant"),
        portfolio=PortfolioSpec(rule="signal_proportional"),
        costs=costs or CostSpec(commission_bps=0.0, half_spread_bps=0.0),
    )


def signal_panel(
    *,
    n_days: int = 400,
    n_assets: int = 8,
    ic: float,
    seed: int,
    phi: float = 0.8,
    vol: float = 0.01,
    volume: float = 1e6,
) -> Panel:
    """A panel with a persistent feature ``s`` (AR(1), coefficient ``phi``, unit variance)
    whose value at bar t predicts the return of bar t+1 with correlation ``ic``.
    ``ic = 0`` gives i.i.d. returns and an unrelated feature."""
    rng = np.random.default_rng(seed)
    s = np.empty((n_days, n_assets))
    s[0] = rng.standard_normal(n_assets)
    for t in range(1, n_days):
        s[t] = phi * s[t - 1] + np.sqrt(1 - phi**2) * rng.standard_normal(n_assets)
    ret = vol * np.sqrt(1 - ic**2) * rng.standard_normal((n_days, n_assets))
    ret[1:] += vol * ic * s[:-1]
    return synthetic_panel(ret, features={"s": s}, volume=np.full((n_days, n_assets), volume))


def factor_panel(*, n_days: int, n_assets: int, seed: int) -> Panel:
    """One common factor with different loadings: a non-trivial correlation matrix."""
    rng = np.random.default_rng(seed)
    loadings = np.linspace(0.2, 1.2, n_assets)
    factor = rng.standard_normal((n_days, 1))
    ret = 0.01 * (factor * loadings + rng.standard_normal((n_days, n_assets)))
    ret += np.linspace(-0.0005, 0.001, n_assets)
    return synthetic_panel(ret)
