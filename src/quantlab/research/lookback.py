# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The newest live forecast whose outcome is known, next to what happened: the daily
digest's "how past forecasts did" (docs/adr/0010-live-forecasts.md).

A reading of :func:`quantlab.research.live.track_record`, which decides what has matured
and scores it; nothing is fitted or chosen here, and no trial is spent. The tally counts
only forecasts whose outcomes do not overlap, so a week of daily 7-day forecasts is not
read as seven results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quantlab.research.context import ResearchContext
from quantlab.research.live import list_live, track_record

RANGE = "0.8"  # the middle 80%, the range the desk's answers quote
_LOW, _HIGH = "0.1", "0.9"


@dataclass(frozen=True)
class PastForecast:
    """One matured forecast. Range forecasts fill the prices and ``inside``; volatility
    forecasts the two annualised volatilities."""

    live_id: int
    made_from: str  # date of the last observation it was made from
    outcome_on: str  # date of the bar that completed its horizon
    low: float | None = None
    high: float | None = None
    outcome_price: float | None = None
    inside: bool | None = None
    forecast_volatility: float | None = None
    realised_volatility: float | None = None


@dataclass(frozen=True)
class LookBack:
    kind: str  # "quantile" or "volatility"
    latest: PastForecast | None  # None: no forecast has matured yet
    first_due: str | None = None  # about when the next outcome will be known
    n: int = 0  # matured forecasts whose outcomes do not overlap
    n_inside: int = 0  # range forecasts: how many of them held the outcome


def look_back(ctx: ResearchContext, hypothesis_id: str, instrument: str, model: str) -> LookBack:
    """The newest matured forecast ``model`` made for ``instrument`` under a hypothesis."""
    rec = track_record(ctx, hypothesis_id, model=model)
    kind = str(rec["kind"])
    entry: dict[str, Any] = rec["models"].get(model) or {"forecasts": [], "next_maturity": None}
    matured = [f for f in entry["forecasts"] if f["matured"] and f["instrument"] == instrument]
    due = entry["next_maturity"]
    if not matured:
        return LookBack(kind=kind, latest=None, first_due=due)
    f = max(matured, key=lambda x: x["last_observation"])
    independent = [x for x in matured if x["independent"]]
    dates = {
        "live_id": f["live_id"],
        "made_from": f["last_observation"],
        "outcome_on": f["outcome_on"],
    }
    if kind == "volatility":
        latest = PastForecast(
            **dates,
            forecast_volatility=f["forecast_volatility"],
            realised_volatility=f["realised_volatility"],
        )
        return LookBack(kind=kind, latest=latest, first_due=due, n=len(independent))
    (row,) = [r for r in list_live(ctx, hypothesis_id) if r["live_id"] == f["live_id"]]
    made = row["forecast"][instrument]
    close = float(made["last_close"])
    latest = PastForecast(
        **dates,
        low=float(made["price_quantiles"][_LOW]),
        high=float(made["price_quantiles"][_HIGH]),
        outcome_price=close * (1.0 + f["outcome"]),
        inside=f["inside"][RANGE],
    )
    return LookBack(
        kind=kind,
        latest=latest,
        first_due=due,
        n=len(independent),
        n_inside=sum(bool(x["inside"][RANGE]) for x in independent),
    )


__all__ = ["LookBack", "PastForecast", "look_back"]
