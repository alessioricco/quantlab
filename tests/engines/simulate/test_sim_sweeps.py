# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Cost and capacity sweeps."""

from __future__ import annotations

import itertools
from dataclasses import replace

import pytest
from pydantic import ValidationError
from simkit import feature_spec, signal_panel

from quantlab.domain.errors import LedgerError
from quantlab.domain.simulation import SweepSpec
from quantlab.domain.specs import CostSpec, TrialTicket
from quantlab.engines.backtest.engine import run_backtest
from quantlab.engines.simulate import sweeps as sw

PROPORTIONAL = CostSpec(commission_bps=1.0, half_spread_bps=3.0)
WITH_IMPACT = CostSpec(commission_bps=1.0, half_spread_bps=3.0, impact_coeff=0.5)


def test_break_even_interpolation_hand_checked() -> None:
    # Net return 0.10, 0.04, -0.02 at multiples 0, 1, 2: the sign changes between 1 and 2;
    # linear interpolation gives 1 + (2 - 1) * 0.04 / (0.04 + 0.02) = 1.6667.
    status, m = sw.break_even_multiple((0.0, 1.0, 2.0), [0.10, 0.04, -0.02])
    assert status == "crossed"
    assert m == pytest.approx(1 + 0.04 / 0.06)
    assert sw.break_even_multiple((0.0, 1.0), [0.10, 0.04]) == ("above_grid", None)
    assert sw.break_even_multiple((0.0, 1.0), [-0.01, -0.04]) == ("not_profitable", None)
    assert sw.break_even_multiple((1.0, 3.0), [0.02, 0.0]) == ("crossed", 3.0)


def test_cost_sweep_is_monotone_and_finds_the_break_even() -> None:
    panel = signal_panel(n_days=300, ic=0.08, seed=5)
    spec = feature_spec(lag_bars=0, costs=PROPORTIONAL)
    grid = SweepSpec(cost_multiples=(0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0))
    res = sw.cost_capacity_sweep(panel, spec, grid)
    assert len(res.table) == 7
    assert res.column("cost_multiple") == list(grid.cost_multiples)
    final = res.column("net_total_return")
    costs = res.column("cost_total_ann")
    assert all(b < a for a, b in itertools.pairwise(final))  # more cost, less money
    assert all(b > a for a, b in itertools.pairwise(costs))
    sharpe = res.column("net_sharpe")
    assert all(b < a for a, b in itertools.pairwise(sharpe))
    # Multiple 0 is the gross result; multiple 1 is the spec as written.
    assert res.table[0]["net_ann_return"] == pytest.approx(res.table[0]["gross_ann_return"])
    assert res.table[2]["net_sharpe"] == run_backtest(panel, spec).summary()["net_sharpe"]
    assert res.spec_hash == spec.spec_hash()

    (be,) = res.break_even
    assert be.status == "crossed"
    assert be.capital == spec.capital
    assert be.cost_multiple is not None
    # Re-running at the interpolated multiple gives a net return of about zero (costs
    # are proportional, so interpolation is nearly exact): within 2% of the gross return.
    at = run_backtest(
        panel, spec.model_copy(update={"costs": spec.costs.scaled(be.cost_multiple)})
    ).summary()
    assert abs(at["net_ann_return"]) < 0.02 * at["gross_ann_return"]
    assert any("capital has no effect" in label for label in res.labels)


def test_capacity_axis_matters_only_with_impact() -> None:
    panel = signal_panel(n_days=250, ic=0.08, seed=6, volume=1e5)  # $10m a day per asset
    grid = SweepSpec(cost_multiples=(0.0, 1.0, 3.0), capitals=(1e6, 1e8, 1e10))
    res = sw.cost_capacity_sweep(panel, feature_spec(lag_bars=0, costs=WITH_IMPACT), grid)
    assert len(res.table) == 9
    assert [b.capital for b in res.break_even] == [1e6, 1e8, 1e10]
    at_cost = [res.column("net_ann_return", capital=c)[1] for c in grid.capitals or ()]
    assert at_cost[0] > at_cost[1] > at_cost[2]  # impact grows with size
    gross = [res.column("net_ann_return", capital=c)[0] for c in grid.capitals or ()]
    assert gross[0] == pytest.approx(gross[2], rel=1e-9)  # free trading: size is irrelevant
    # Break-even cost multiple falls as capital rises (or leaves the grid at the top).
    small, _, large = res.break_even
    assert large.status in ("crossed", "not_profitable")
    if small.status == "crossed" and large.status == "crossed":
        assert small.cost_multiple is not None
        assert large.cost_multiple is not None
        assert large.cost_multiple < small.cost_multiple
    assert "capacity_estimate" in res.table[1]
    assert not res.labels

    flat = sw.cost_capacity_sweep(
        panel, feature_spec(lag_bars=0, costs=PROPORTIONAL), SweepSpec(capitals=(1e6, 1e9))
    )
    assert flat.column("net_sharpe", capital=1e6) == pytest.approx(
        flat.column("net_sharpe", capital=1e9), rel=1e-9
    )


def test_defaults_and_zero_cost_label() -> None:
    panel = signal_panel(n_days=100, ic=0.0, seed=7)
    res = sw.cost_capacity_sweep(panel, feature_spec())
    assert res.column("cost_multiple") == [0.0, 0.5, 1.0, 2.0, 4.0]
    assert len(set(res.column("net_total_return"))) == 1
    assert any("zero costs" in label for label in res.labels)


def test_real_panel_needs_a_recorded_ticket() -> None:
    real = replace(signal_panel(n_days=100, ic=0.0, seed=7), synthetic=False)
    spec = feature_spec(costs=PROPORTIONAL)
    with pytest.raises(LedgerError):
        sw.cost_capacity_sweep(real, spec)
    res = sw.cost_capacity_sweep(real, spec, ticket=TrialTicket(trial_id=4))
    assert len(res.table) == 5


def test_spec_validation() -> None:
    with pytest.raises(ValidationError):
        SweepSpec(cost_multiples=())
    with pytest.raises(ValidationError):
        SweepSpec(cost_multiples=(1.0, 0.5))
    with pytest.raises(ValidationError):
        SweepSpec(cost_multiples=(-1.0, 0.5))
    with pytest.raises(ValidationError):
        SweepSpec(capitals=(0.0, 1.0))
    with pytest.raises(ValidationError):
        SweepSpec(capitals=(2.0, 1.0))
    with pytest.raises(ValidationError):
        SweepSpec(cost_multiples=(1.0, float("inf")))
