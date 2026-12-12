# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Factor attribution of a strategy's net returns (docs/05-engines.md, "attribution
against available factor returns (alpha and betas with HAC errors)").

Supplementary only: the result is stored with the evaluation and shown in reports, and
never enters the verdict.

Regression
----------
The strategy's net return per factor period is regressed on the requested factor
returns with an intercept, by OLS with Newey-West (Bartlett) standard errors
(``quantlab.engines.stats.hac.hac_ols``; Newey and West 1987, lag rule of Newey and West
1994). Net returns are not reduced by the risk-free rate: the engine's returns are
already in excess of cash (``engines/backtest/metrics.py``), and the published market
factor ``MKT_RF`` is an excess return, so the intercept is Jensen's alpha for a
self-financing position. The alpha is annualised with the factor dataset's periods per
year.

Aligning dates
--------------
A strategy bar covers the interval ending at its event time ``E``; it is assigned to the
UTC date of ``E`` minus one microsecond (a daily bar of a 24-hour venue ending at
00:00 UTC belongs to the day before; a US daily bar ending at 21:00 UTC to its own day).
A factor observation is dated by its event time's UTC date. The strategy's return for
factor date ``D`` compounds every strategy bar assigned to a date after the previous
factor date and up to ``D``. So the weekend returns of a venue that trades every day go
into Monday's period, and daily bars go into a monthly factor's month, instead of being
dropped. The intervals agree to within the hours between the venues' closes; the label
says so.

Strategy bars after the last factor date visible (see below) or before the first are
left out; the coverage is reported. A factor date in the span that receives no strategy
bar is left out too, and if that happens for more than ``MAX_EMPTY_SHARE`` of them the
factor data is finer than the strategy's bars and no regression is reported.

What may be read
----------------
Factor data are read through the point-in-time API in exploration scope, as known at an
instant just before the factor dataset's own holdout boundary. Its lockbox is respected
like any other dataset's; a factor dataset's holdout range is never read, so attribution
over recent dates may be cut short, which the coverage shows. Holdout evaluations carry
no attribution for the same reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from quantlab.data.pit import Clock, macro_asof
from quantlab.domain.errors import QuantlabError
from quantlab.domain.hypothesis import AttributionSpec
from quantlab.engines.stats import hac
from quantlab.engines.stats.types import StatsInputError
from quantlab.research.context import ResearchContext

FloatArray = NDArray[np.float64]

MIN_PERIODS = 60
MAX_EMPTY_SHARE = 0.10
ALIGNMENT_LABEL = (
    "factor attribution: strategy bars are matched to factor dates by the UTC date of "
    "their end and compounded between factor dates; intervals agree to within the hours "
    "between the venues' closes. Supplementary, not used for the verdict."
)


@dataclass
class Attribution:
    """The regression and how it was obtained. ``problem`` is set, and the estimates are
    empty, when no regression could be reported."""

    dataset: str
    snapshot: str
    factors: tuple[str, ...]
    read_as_of: str
    n_periods: int = 0
    strategy_bars_used: int = 0
    strategy_bars_total: int = 0
    first_date: str | None = None
    last_date: str | None = None
    periods_per_year: float = float("nan")
    hac_lags: int = 0
    alpha_ann: float = float("nan")
    alpha_t_hac: float = float("nan")
    alpha_p_hac: float = float("nan")
    betas: dict[str, float] = field(default_factory=dict)
    beta_t_hac: dict[str, float] = field(default_factory=dict)
    r2: float = float("nan")
    empty_factor_periods: int = 0
    problem: str | None = None
    labels: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        if self.strategy_bars_total == 0:
            return 0.0
        return self.strategy_bars_used / self.strategy_bars_total

    def as_dict(self) -> dict[str, Any]:
        def num(x: float) -> float | None:
            return float(x) if np.isfinite(x) else None

        return {
            "dataset": self.dataset,
            "snapshot": self.snapshot,
            "factors": list(self.factors),
            "read_as_of": self.read_as_of,
            "n_periods": self.n_periods,
            "strategy_bars_used": self.strategy_bars_used,
            "strategy_bars_total": self.strategy_bars_total,
            "coverage": self.coverage,
            "first_date": self.first_date,
            "last_date": self.last_date,
            "periods_per_year": num(self.periods_per_year),
            "hac_lags": self.hac_lags,
            "alpha_ann": num(self.alpha_ann),
            "alpha_t_hac": num(self.alpha_t_hac),
            "alpha_p_hac": num(self.alpha_p_hac),
            "betas": {k: float(v) for k, v in self.betas.items()},
            "beta_t_hac": {k: float(v) for k, v in self.beta_t_hac.items()},
            "r2": num(self.r2),
            "empty_factor_periods": self.empty_factor_periods,
            "problem": self.problem,
            "labels": list(self.labels),
        }


def bar_dates(times_us: NDArray[np.int64]) -> NDArray[np.int64]:
    """UTC date of each bar's end minus one microsecond, as days since 1970-01-01."""
    return (np.asarray(times_us, dtype=np.int64) - 1) // 86_400_000_000


def align(
    bar_times_us: NDArray[np.int64],
    net: FloatArray,
    factor_days: NDArray[np.int64],
) -> tuple[NDArray[np.int64], FloatArray, NDArray[np.bool_], int]:
    """Compound strategy returns into factor periods (module docstring).

    ``factor_days`` are strictly increasing days since 1970-01-01. Returns the factor
    positions that received at least one bar, the compounded strategy return of each,
    the mask of bars used, and the number of factor periods inside the span that
    received none.
    """
    days = bar_dates(bar_times_us)
    r = np.asarray(net, dtype=np.float64)
    if factor_days.size == 0 or days.size == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(days.size, np.bool_), 0
    # Period k collects bars with factor_days[k-1] < day <= factor_days[k].
    k = np.searchsorted(factor_days, days, side="left")
    used = (k < factor_days.size) & (days >= factor_days[0]) & np.isfinite(r)
    growth = np.ones(factor_days.size)
    count = np.zeros(factor_days.size, dtype=np.int64)
    np.multiply.at(growth, k[used], 1.0 + r[used])
    np.add.at(count, k[used], 1)
    have = count > 0
    if not bool(have.any()):
        return np.zeros(0, np.int64), np.zeros(0), used, 0
    lo, hi = int(np.flatnonzero(have)[0]), int(np.flatnonzero(have)[-1])
    empty = int((~have[lo : hi + 1]).sum())
    pos = np.flatnonzero(have).astype(np.int64)
    return pos, growth[pos] - 1.0, used, empty


def _day(d: int) -> str:
    return (date(1970, 1, 1) + timedelta(days=int(d))).isoformat()


def factor_attribution(
    ctx: ResearchContext,
    spec: AttributionSpec,
    bar_times_us: NDArray[np.int64],
    net: FloatArray,
) -> Attribution:
    """Regress ``net`` (one return per strategy bar ending at ``bar_times_us``) on the
    factors ``spec`` names. Never raises for a data problem: it is reported instead."""
    store = ctx.store
    try:
        snapshot = spec.snapshot or store.latest_snapshot(spec.dataset)
        edge = store.holdout_start(spec.dataset) - timedelta(microseconds=1)
        card = store.card(spec.dataset, snapshot)
    except (QuantlabError, KeyError) as exc:
        return Attribution(
            spec.dataset,
            spec.snapshot or "",
            spec.factors,
            "",
            strategy_bars_total=int(np.asarray(net).size),
            problem=f"factor dataset '{spec.dataset}' is not available: {exc}",
        )
    out = Attribution(
        spec.dataset,
        snapshot,
        spec.factors,
        edge.astimezone(UTC).isoformat(),
        strategy_bars_total=int(np.asarray(net).size),
        periods_per_year=float(card.periods_per_year),
        labels=[ALIGNMENT_LABEL],
    )
    if card.knowledge_time_assumed:
        out.labels.append(
            f"factor dataset '{spec.dataset}': knowledge times are assumed and the values are "
            "the current vintage (see its data card)"
        )
    frame = macro_asof(store, spec.dataset, Clock(edge), series=spec.factors, snapshot=snapshot)
    missing = sorted(set(spec.factors) - set(frame["series_id"].unique().to_list()))
    if missing:
        out.problem = f"factor dataset '{spec.dataset}' has no series {missing} before its holdout"
        return out
    wide = (
        frame.with_columns((pl.col("event_time").dt.epoch("us") // 86_400_000_000).alias("day"))
        .pivot(on="series_id", index="day", values="value")
        .sort("day")
        .drop_nulls(subset=list(spec.factors))
    )
    factor_days = wide["day"].to_numpy().astype(np.int64)
    x_all = wide.select(list(spec.factors)).to_numpy().astype(np.float64)
    pos, y, used, empty = align(np.asarray(bar_times_us), np.asarray(net), factor_days)
    out.strategy_bars_used = int(used.sum())
    out.empty_factor_periods = empty
    out.n_periods = int(pos.size)
    if pos.size:
        out.first_date = _day(int(factor_days[pos[0]]))
        out.last_date = _day(int(factor_days[pos[-1]]))
    if pos.size and empty > MAX_EMPTY_SHARE * (pos.size + empty):
        out.problem = (
            f"{empty} of {pos.size + empty} factor periods in the span have no strategy bar: "
            "the factor data are finer than the strategy's bars"
        )
        return out
    if pos.size < MIN_PERIODS:
        out.problem = (
            f"only {pos.size} factor periods overlap the strategy's returns (at least "
            f"{MIN_PERIODS} are needed); the factor data visible before their holdout end "
            f"{_day(int(factor_days[-1])) if factor_days.size else 'nowhere'}"
        )
        return out
    try:
        ols = hac.hac_ols(y, x_all[pos])
    except StatsInputError as exc:
        out.problem = f"the regression could not be computed ({exc})"
        return out
    out.hac_lags = int(ols.lags)
    out.alpha_ann = float(ols.params[0]) * out.periods_per_year
    out.alpha_t_hac = float(ols.tvalues[0])
    out.alpha_p_hac = float(ols.pvalues[0])
    out.betas = {f: float(b) for f, b in zip(spec.factors, ols.params[1:], strict=True)}
    out.beta_t_hac = {f: float(t) for f, t in zip(spec.factors, ols.tvalues[1:], strict=True)}
    out.r2 = float(ols.r2)
    if out.coverage < 0.9:
        out.labels.append(
            f"factor attribution covers {out.coverage:.0%} of the strategy's bars "
            f"({out.first_date} to {out.last_date})"
        )
    return out
