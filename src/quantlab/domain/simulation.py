# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Declarative specifications for the simulation lab (docs/05-engines.md, "Simulation
engine").

Like experiment specs these are documents: validated, hashable, storable. Path counts and
seeds are explicit inputs of every simulation (decision D12); nothing here draws a random
number or reads data.
"""

from __future__ import annotations

import itertools
import math
from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from quantlab.domain.specs import Spec
from quantlab.domain.timeutil import ensure_utc, parse_utc

DEFAULT_QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
Positive = Annotated[float, Field(gt=0)]


class SimulationSpec(Spec):
    """Fields every simulation shares: how many paths, which seed, which quantiles."""

    n_paths: int = Field(ge=2)
    seed: int = Field(ge=0)
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES

    @field_validator("quantiles")
    @classmethod
    def _quantiles(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if not v:
            raise ValueError("at least one quantile is required")
        if any(not (0.0 < q < 1.0) for q in v):
            raise ValueError("quantiles must lie strictly between 0 and 1")
        if any(b <= a for a, b in itertools.pairwise(v)):
            raise ValueError("quantiles must be strictly increasing")
        return v


class BootstrapSpec(SimulationSpec):
    """Stationary block bootstrap of a panel's rows. ``block`` is the expected block
    length in bars; ``None`` selects it automatically from the data."""

    kind: Literal["bootstrap_histories"] = "bootstrap_histories"
    block: float | None = Field(default=None, ge=1)

    @field_validator("block")
    @classmethod
    def _finite(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("block must be finite")
        return v


# --- return processes -----------------------------------------------------------------


class IIDNormalProcess(Spec):
    """Independent normal returns with the given per-period mean and standard deviation."""

    kind: Literal["iid_normal"] = "iid_normal"
    mean: float
    std: Positive


class StudentTProcess(Spec):
    """Independent location-scale Student-t returns: ``loc + scale * t_df``. ``df > 2`` so
    the variance, ``scale^2 * df / (df - 2)``, exists."""

    kind: Literal["student_t"] = "student_t"
    loc: float
    scale: Positive
    df: float = Field(gt=2)


class Garch11Process(Spec):
    """GARCH(1,1) with a constant mean and normal innovations (Bollerslev 1986):
    ``r_t = mu + e_t``, ``e_t = sqrt(h_t) z_t``, ``h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}``.

    ``alpha + beta < 1`` (covariance stationarity) is required. With
    ``initial_variance=None`` paths start from the stationary distribution (approximated
    by ``burn_in`` discarded steps from the unconditional variance); otherwise ``h_1`` is
    set to ``initial_variance`` for every path, which simulates forward from a known
    current state.
    """

    kind: Literal["garch11"] = "garch11"
    mu: float
    omega: Positive
    alpha: float = Field(ge=0)
    beta: float = Field(ge=0)
    initial_variance: float | None = Field(default=None, gt=0)
    burn_in: int = Field(default=500, ge=0)

    @model_validator(mode="after")
    def _stationary(self) -> Garch11Process:
        if self.alpha + self.beta >= 1.0:
            raise ValueError("GARCH(1,1) needs alpha + beta < 1 (covariance stationarity)")
        return self


class RegimeSwitchingProcess(Spec):
    """Two-state Markov switching mean and variance (Hamilton 1989): in state ``s`` the
    return is ``N(means[s], stds[s]^2)``; the state stays with probability ``p_stay[s]``.
    Paths start from the chain's stationary distribution."""

    kind: Literal["regime_switching"] = "regime_switching"
    means: tuple[float, float]
    stds: tuple[Positive, Positive]
    p_stay: tuple[float, float]

    @field_validator("p_stay")
    @classmethod
    def _probabilities(cls, v: tuple[float, float]) -> tuple[float, float]:
        if any(not (0.0 < p < 1.0) for p in v):
            raise ValueError("p_stay probabilities must lie strictly between 0 and 1")
        return v


ProcessSpec = Annotated[
    IIDNormalProcess | StudentTProcess | Garch11Process | RegimeSwitchingProcess,
    Field(discriminator="kind"),
]
ProcessKind = Literal["iid_normal", "student_t", "garch11", "regime_switching"]


class MonteCarloSpec(SimulationSpec):
    """Simulate ``n_paths`` forward paths of ``horizon`` bars from ``process``."""

    kind: Literal["monte_carlo"] = "monte_carlo"
    process: ProcessSpec
    horizon: int = Field(ge=2)
    periods_per_year: Positive = 252.0


# --- scenarios ------------------------------------------------------------------------


class WindowSpec(Spec):
    """A stretch of a panel's history.

    Two integers are row indices of the panel, half-open ``[start, end)``. Two datetimes
    (or ISO strings) select bars whose event time lies in the inclusive range
    ``[start, end]``, like :class:`~quantlab.domain.specs.Period`.
    """

    start: int | datetime
    end: int | datetime

    @field_validator("start", "end", mode="before")
    @classmethod
    def _utc(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("window bounds must be integers or datetimes")
        if isinstance(v, str):
            return parse_utc(v)
        if isinstance(v, datetime):
            return ensure_utc(v)
        return v

    @model_validator(mode="after")
    def _ordered(self) -> WindowSpec:
        s, e = self.start, self.end
        if isinstance(s, int) and isinstance(e, int):
            if s < 0 or e <= s:
                raise ValueError("index window needs 0 <= start < end")
        elif isinstance(s, datetime) and isinstance(e, datetime):
            if e < s:
                raise ValueError("window end is before its start")
        else:
            raise ValueError("window start and end must both be indices or both be datetimes")
        return self


class LevelShock(Spec):
    """Add ``shift`` (a per-bar simple return, e.g. -0.01) to every return in the window."""

    kind: Literal["level"] = "level"
    shift: float
    window: WindowSpec | None = None  # None = the whole panel
    instruments: tuple[str, ...] | None = None  # None = every instrument


class VolatilityShock(Spec):
    """Multiply each instrument's deviations from its own window mean by ``multiplier``."""

    kind: Literal["volatility"] = "volatility"
    multiplier: Positive
    window: WindowSpec | None = None
    instruments: tuple[str, ...] | None = None


class CorrelationShock(Spec):
    """Blend each instrument's return with the cross-sectional mean by ``weight`` and
    rescale so that its mean and variance over the window are unchanged."""

    kind: Literal["correlation"] = "correlation"
    weight: float = Field(ge=0, le=1)
    window: WindowSpec | None = None


class LiquidityShock(Spec):
    """Multiply traded (dollar) volume in the window by ``volume_multiplier``."""

    kind: Literal["liquidity"] = "liquidity"
    volume_multiplier: Positive
    window: WindowSpec | None = None


class CostShock(Spec):
    """Multiply every cost parameter of the strategy by ``multiplier`` (spread stress)."""

    kind: Literal["cost"] = "cost"
    multiplier: float = Field(ge=0)


Shock = Annotated[
    LevelShock | VolatilityShock | CorrelationShock | LiquidityShock | CostShock,
    Field(discriminator="kind"),
]


class ScenarioSpec(Spec):
    """Shocks applied in the order listed, then (optionally) a replay window: the
    backtest is run on that stretch of the (shocked) history alone."""

    kind: Literal["scenario"] = "scenario"
    name: str = Field(min_length=1)
    shocks: tuple[Shock, ...] = ()
    replay: WindowSpec | None = None

    @model_validator(mode="after")
    def _something(self) -> ScenarioSpec:
        if not self.shocks and self.replay is None:
            raise ValueError("a scenario needs at least one shock or a replay window")
        return self


# --- sweeps and the overfitting demonstration -----------------------------------------


def _increasing(v: tuple[float, ...], what: str) -> tuple[float, ...]:
    if not v:
        raise ValueError(f"{what} must not be empty")
    if any(not math.isfinite(x) for x in v):
        raise ValueError(f"{what} must be finite")
    if any(b <= a for a, b in itertools.pairwise(v)):
        raise ValueError(f"{what} must be strictly increasing")
    return v


class SweepSpec(Spec):
    """Grid of cost multiples (applied to every cost parameter of the strategy) and
    capital levels. ``capitals=None`` uses the strategy spec's own capital."""

    kind: Literal["cost_capacity_sweep"] = "cost_capacity_sweep"
    cost_multiples: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0)
    capitals: tuple[float, ...] | None = None

    @field_validator("cost_multiples")
    @classmethod
    def _multiples(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if any(x < 0 for x in v):
            raise ValueError("cost multiples must be non-negative")
        return _increasing(v, "cost_multiples")

    @field_validator("capitals")
    @classmethod
    def _capitals(cls, v: tuple[float, ...] | None) -> tuple[float, ...] | None:
        if v is None:
            return v
        if any(x <= 0 for x in v):
            raise ValueError("capitals must be positive")
        return _increasing(v, "capitals")


class OverfittingSpec(SimulationSpec):
    """The best of ``n_trials`` skill-less strategies, each observed for ``n_obs`` bars.

    Strategies are Gaussian with zero true mean and a common pairwise correlation
    ``avg_correlation`` (0 = independent trials)."""

    kind: Literal["overfitting_null"] = "overfitting_null"
    n_trials: int = Field(ge=1)
    n_obs: int = Field(ge=4)
    periods_per_year: Positive = 252.0
    avg_correlation: float = Field(default=0.0, ge=0, lt=1)
