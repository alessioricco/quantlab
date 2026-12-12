# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Cost and capacity sweeps: a strategy's net performance over a grid of cost multiples
and capital levels.

Each cell re-runs the same backtest spec with every cost parameter multiplied by the
cost multiple (``CostSpec.scaled``) and with the given starting capital. Capital changes
the result only through market impact and the participation cap; with neither in the
spec the capital axis is flat, and the result says so.

**Break-even cost multiple**, per capital level: the multiple at which the annualised
net return (arithmetic mean per bar times periods per year) reaches zero, found by
linear interpolation between the two adjacent grid points where it changes sign from
positive to non-positive. It is reported only when the crossing lies inside the grid;
otherwise the status says on which side it lies. Interpolation is exact for proportional
costs when positions do not respond to costs, and an approximation otherwise (impact
costs are concave in trade size and the book shrinks as costs are paid).

The sweep runs the panel it is given through ``run_backtest``, so real data needs a
recorded trial ticket. A sweep is a set of planned robustness runs of one spec; how they
are entered in the ledger is the research layer's decision (ADR 0003).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from quantlab.data.pit import Panel
from quantlab.domain.simulation import SweepSpec
from quantlab.domain.specs import UNRECORDED, BacktestSpec, TrialTicket
from quantlab.engines.backtest.engine import run_backtest

BreakEvenStatus = Literal["crossed", "above_grid", "not_profitable"]
_COLUMNS = (
    "net_sharpe",
    "net_ann_return",
    "net_total_return",
    "net_max_drawdown",
    "gross_ann_return",
    "cost_total_ann",
    "turnover_ann",
    "unfilled_ann",
)


@dataclass(frozen=True)
class BreakEven:
    """Where net return reaches zero along the cost axis, for one capital level.

    ``status``: ``"crossed"`` (``cost_multiple`` is the interpolated crossing),
    ``"above_grid"`` (still profitable at the largest multiple tested; ``cost_multiple``
    is ``None``), or ``"not_profitable"`` (net return is not positive even at the
    smallest multiple tested; ``cost_multiple`` is ``None``).
    """

    capital: float
    status: BreakEvenStatus
    cost_multiple: float | None


@dataclass(frozen=True)
class SweepResult:
    """One row per (capital, cost multiple) cell, in grid order, and the break-evens."""

    spec_hash: str
    table: list[dict[str, float]]
    break_even: list[BreakEven]
    labels: list[str] = field(default_factory=list)

    def column(self, name: str, *, capital: float | None = None) -> list[float]:
        """One table column, optionally for a single capital level, in grid order."""
        return [row[name] for row in self.table if capital is None or row["capital"] == capital]


def break_even_multiple(
    multiples: tuple[float, ...], net_returns: list[float]
) -> tuple[BreakEvenStatus, float | None]:
    """First crossing of zero from above along an increasing grid of cost multiples."""
    if net_returns[0] <= 0.0:
        return "not_profitable", None
    for k in range(1, len(multiples)):
        hi, lo = net_returns[k - 1], net_returns[k]
        if lo <= 0.0:
            return "crossed", multiples[k - 1] + (multiples[k] - multiples[k - 1]) * hi / (hi - lo)
    return "above_grid", None


def cost_capacity_sweep(
    panel: Panel,
    spec: BacktestSpec,
    sweep: SweepSpec | None = None,
    *,
    ticket: TrialTicket = UNRECORDED,
) -> SweepResult:
    """Net Sharpe, net return and costs of ``spec`` over the sweep's grid, with the
    break-even cost multiple at each capital level.

    Raises :class:`LedgerError` (from the backtest engine) if ``panel`` holds real data
    and ``ticket`` is not a recorded trial.
    """
    grid = sweep or SweepSpec()
    capitals = grid.capitals or (spec.capital,)
    table: list[dict[str, float]] = []
    break_even: list[BreakEven] = []
    for capital in capitals:
        net: list[float] = []
        for multiple in grid.cost_multiples:
            cell = spec.model_copy(
                update={"capital": float(capital), "costs": spec.costs.scaled(multiple)}
            )
            summary = run_backtest(panel, cell, ticket=ticket).summary()
            row = {"capital": float(capital), "cost_multiple": float(multiple)}
            row.update({name: summary[name] for name in _COLUMNS})
            if "capacity_estimate" in summary:
                row["capacity_estimate"] = summary["capacity_estimate"]
            table.append(row)
            net.append(summary["net_ann_return"])
        status, multiple_at_zero = break_even_multiple(grid.cost_multiples, net)
        break_even.append(BreakEven(float(capital), status, multiple_at_zero))
    labels: list[str] = []
    if spec.costs.is_zero:
        labels.append("the spec has zero costs: every cost multiple gives the same result")
    if spec.costs.impact_coeff == 0 and spec.execution.participation_cap is None:
        labels.append("no market impact or participation cap in the spec: capital has no effect")
    return SweepResult(
        spec_hash=spec.spec_hash(), table=table, break_even=break_even, labels=labels
    )
