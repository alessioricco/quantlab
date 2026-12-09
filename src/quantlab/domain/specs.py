"""Declarative experiment specifications (decision D2).

An experiment is a document, not code: easy to validate, diff, hash, store and re-run.
``content_hash(spec)`` identifies it; the trial ledger counts distinct hashes per family.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from quantlab.domain.hashing import content_hash
from quantlab.domain.timeutil import ensure_utc, parse_utc

ParamValue = float | int | str | bool
NonNeg = Annotated[float, Field(ge=0)]


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Period(_Spec):
    """Inclusive ``[start, end]`` in UTC. Bare dates are taken as midnight UTC."""

    start: datetime
    end: datetime

    @field_validator("start", "end", mode="before")
    @classmethod
    def _utc(cls, v: object) -> object:
        if isinstance(v, str):
            return parse_utc(v)
        if isinstance(v, datetime):
            return ensure_utc(v)
        return v

    @model_validator(mode="after")
    def _ordered(self) -> Period:
        if self.end <= self.start:
            raise ValueError("period end must be after its start")
        return self


class UniverseSpec(_Spec):
    """Which instruments are eligible at each decision time (evaluated point-in-time)."""

    instruments: tuple[str, ...] | None = None  # None = every instrument in the dataset
    universe_id: str | None = None  # point-in-time membership table
    min_price: float | None = Field(default=None, gt=0)  # on raw (unadjusted) close
    top_n_dollar_volume: int | None = Field(default=None, ge=1)
    liquidity_lookback: int = Field(default=60, ge=1)


class SignalSpec(_Spec):
    name: str
    params: dict[str, ParamValue] = Field(default_factory=dict)
    transform: Literal["none", "rank", "zscore"] = "none"


class PortfolioSpec(_Spec):
    """Turn scores into target weights (fractions of net asset value)."""

    rule: Literal[
        "long_short_quantile", "long_only_quantile", "rank_weighted", "signal_proportional", "sign"
    ]
    quantile: float = Field(default=0.2, gt=0, le=0.5)
    gross_exposure: float = Field(default=1.0, gt=0)
    max_weight: float | None = Field(default=None, gt=0)
    vol_scale_lookback: int | None = Field(default=None, ge=2)


class ExecutionSpec(_Spec):
    """When and how target weights become positions.

    ``lag_bars=1`` (default): a decision made after the close of bar t is executed at the
    close of bar t+1. ``lag_bars=0`` executes at the same close the signal used; results
    are then labelled optimistic.
    """

    lag_bars: int = Field(default=1, ge=0, le=5)
    decision_delay_minutes: int = Field(default=60, ge=0)
    participation_cap: float | None = Field(default=None, gt=0, le=1)
    carry_unfilled: bool = True
    adv_lookback: int = Field(default=20, ge=1)


class CostSpec(_Spec):
    """Trading and holding costs. Mandatory in every strategy spec; all-zero costs are
    allowed but the result is then labelled gross and cannot support a verdict."""

    commission_bps: NonNeg
    half_spread_bps: NonNeg
    impact_coeff: NonNeg = 0.0  # square-root impact: coeff * daily_vol * sqrt(trade / ADV)
    impact_vol_lookback: int = Field(default=20, ge=2)
    borrow_bps_annual: NonNeg = 0.0
    financing_bps_annual: NonNeg = 0.0

    @property
    def is_zero(self) -> bool:
        return (
            self.commission_bps == 0
            and self.half_spread_bps == 0
            and self.impact_coeff == 0
            and self.borrow_bps_annual == 0
            and self.financing_bps_annual == 0
        )

    def scaled(self, multiple: float) -> CostSpec:
        """All cost parameters multiplied by ``multiple`` (for cost stress)."""
        if multiple < 0:
            raise ValueError("cost multiple must be non-negative")
        return CostSpec(
            commission_bps=self.commission_bps * multiple,
            half_spread_bps=self.half_spread_bps * multiple,
            impact_coeff=self.impact_coeff * multiple,
            impact_vol_lookback=self.impact_vol_lookback,
            borrow_bps_annual=self.borrow_bps_annual * multiple,
            financing_bps_annual=self.financing_bps_annual * multiple,
        )


class BacktestSpec(_Spec):
    kind: Literal["backtest"] = "backtest"
    dataset: str
    snapshot: str | None = None  # resolved to the latest snapshot when the trial is recorded
    period: Period
    universe: UniverseSpec = Field(default_factory=UniverseSpec)
    signal: SignalSpec
    portfolio: PortfolioSpec
    rebalance_every: int = Field(default=1, ge=1)
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec)
    costs: CostSpec
    capital: float = Field(default=1_000_000.0, gt=0)
    exclude_flagged: bool = False
    seed: int = 0

    def spec_hash(self) -> str:
        return content_hash(self)

    def with_period(self, period: Period) -> BacktestSpec:
        return self.model_copy(update={"period": period})


class TrialTicket(_Spec):
    """Proof that an execution is recorded in the trial ledger.

    Engines refuse to run on real (non-synthetic) data without a ticket whose
    ``trial_id`` is set. Only ``quantlab.research`` issues such tickets, after writing the
    ``started`` ledger row.
    """

    trial_id: int | None = None
    spec_hash: str | None = None

    @property
    def recorded(self) -> bool:
        return self.trial_id is not None


UNRECORDED = TrialTicket()
