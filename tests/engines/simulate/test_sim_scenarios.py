# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Scenario and stress: each transformation does what it says; replay; the ledger."""

from __future__ import annotations

import itertools
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
from pydantic import ValidationError
from simkit import equal_weight_spec, factor_panel, feature_spec, signal_panel

from quantlab.data.pit import synthetic_panel
from quantlab.domain.errors import LedgerError, SpecError
from quantlab.domain.simulation import (
    CorrelationShock,
    CostShock,
    LevelShock,
    LiquidityShock,
    ScenarioSpec,
    VolatilityShock,
    WindowSpec,
)
from quantlab.domain.specs import CostSpec, TrialTicket
from quantlab.engines.backtest.engine import run_backtest
from quantlab.engines.simulate import scenarios as sc
from quantlab.engines.simulate.panels import resolve_window

COSTLY = CostSpec(commission_bps=1.0, half_spread_bps=4.0, impact_coeff=0.5)


def test_level_shock_hand_checked() -> None:
    ret = np.array([[0.01, 0.02], [0.03, np.nan], [-0.01, 0.00], [0.02, 0.01]])
    out = sc.apply_level_shock(ret, -0.05, 1, 3)
    # Rows 1 and 2 move by -0.05; the missing return stays missing; rows 0 and 3 untouched.
    expected = np.array([[0.01, 0.02], [-0.02, np.nan], [-0.06, -0.05], [0.02, 0.01]])
    np.testing.assert_allclose(out, expected, atol=1e-15)
    only_second = sc.apply_level_shock(ret, 0.1, 0, 4, np.array([1]))
    np.testing.assert_array_equal(only_second[:, 0], ret[:, 0])
    np.testing.assert_allclose(only_second[[0, 2, 3], 1], [0.12, 0.10, 0.11])
    assert ret[2, 0] == -0.01  # the input is not modified


def test_volatility_shock_hand_checked() -> None:
    # Column 0 in the window (rows 0..3): 1, 3, 5, 7 (%). Mean 4. Doubling deviations:
    # 4 + 2 * (-3, -1, 1, 3) = -2, 2, 6, 10. Mean still 4; sd doubles (2.236 -> 4.472).
    ret = np.array([[0.01, 0.0], [0.03, 0.0], [0.05, 0.0], [0.07, 0.0], [0.09, 0.5]])
    out = sc.apply_volatility_shock(ret, 2.0, 0, 4, np.array([0]))
    np.testing.assert_allclose(out[:, 0], [-0.02, 0.02, 0.06, 0.10, 0.09], atol=1e-15)
    np.testing.assert_array_equal(out[:, 1], ret[:, 1])
    assert out[:4, 0].std() == pytest.approx(2 * ret[:4, 0].std())


def test_correlation_shock_hand_checked() -> None:
    # Two uncorrelated assets with mean 0 and variance 1:
    #   a = ( 1, -1,  1, -1),  b = ( 1,  1, -1, -1);  corr(a, b) = (1 - 1 - 1 + 1)/4 = 0.
    # Cross-sectional mean c = (1, 0, 0, -1). With weight 0.5:
    #   blend_a = 0.5 a + 0.5 c = ( 1, -0.5,  0.5, -1),  variance (1 + .25 + .25 + 1)/4 = 0.625
    #   blend_b = 0.5 b + 0.5 c = ( 1,  0.5, -0.5, -1),  variance 0.625
    #   cov(blend_a, blend_b) = (1 - 0.25 - 0.25 + 1)/4 = 0.375  ->  corr = 0.375/0.625 = 0.6
    # Rescaling by 1/sqrt(0.625) = 1.264911 restores variance 1 and keeps corr 0.6.
    ret = np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
    out = sc.apply_correlation_shock(ret, 0.5, 0, 4)
    k = 1 / np.sqrt(0.625)
    np.testing.assert_allclose(out[:, 0], [k, -0.5 * k, 0.5 * k, -k], atol=1e-12)
    np.testing.assert_allclose(out[:, 1], [k, 0.5 * k, -0.5 * k, -k], atol=1e-12)
    np.testing.assert_allclose(out.mean(axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out.var(axis=0), [1.0, 1.0], atol=1e-12)
    assert np.corrcoef(out.T)[0, 1] == pytest.approx(0.6)


def test_correlation_shock_raises_correlation_and_keeps_each_assets_moments() -> None:
    panel = factor_panel(n_days=500, n_assets=6, seed=3)
    ret = np.array(panel.raw("ret"))
    ret[150, 2] = np.nan  # a missing bar must stay missing and not disturb the others

    def avg_corr(window: np.ndarray) -> float:
        c = np.corrcoef(np.delete(window, 50, axis=0).T)  # drop the bar with the gap
        return float(c[np.triu_indices(6, 1)].mean())

    levels = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        out = sc.apply_correlation_shock(ret, w, 100, 400)
        np.testing.assert_array_equal(out[:100], ret[:100])
        np.testing.assert_array_equal(out[400:], ret[400:])
        assert np.isnan(out[150, 2])
        np.testing.assert_allclose(
            np.nanmean(out[100:400], axis=0), np.nanmean(ret[100:400], axis=0), atol=1e-15
        )
        np.testing.assert_allclose(
            np.nanvar(out[100:400], axis=0), np.nanvar(ret[100:400], axis=0), rtol=1e-10
        )
        levels.append(avg_corr(out[100:400]))
    unchanged = sc.apply_correlation_shock(ret, 0.0, 0, 500)
    np.testing.assert_allclose(unchanged, ret, atol=1e-15, equal_nan=True)  # weight 0
    assert 0.2 < levels[0] < 0.4  # the source's average pairwise correlation
    assert all(b > a for a, b in itertools.pairwise(levels))
    assert levels[-1] > 0.999  # weight 1: every asset is the common series, rescaled
    with pytest.raises(SpecError, match="two instruments"):
        sc.apply_correlation_shock(ret[:, :1], 0.5, 0, 10)
    with pytest.raises(SpecError):
        sc.apply_correlation_shock(ret, 1.5, 0, 10)
    with pytest.raises(SpecError, match="constant"):
        # Two mirror-image assets: the cross-sectional mean is constant, so at weight 1
        # nothing is left to rescale.
        sc.apply_correlation_shock(np.array([[1.0, -1.0], [-1.0, 1.0], [2.0, -2.0]]), 1.0, 0, 3)


def test_level_shock_through_a_backtest_shifts_returns_by_the_stated_amount() -> None:
    # Equal-weight, fully invested, no costs: once positions are on (bar 2 with the
    # default one-bar lag) the portfolio return of a bar is the average asset return, so
    # -1% on every asset for bars 10..19 lowers 10 of the 120 bar returns by exactly 1%.
    # Mean per-bar return falls by 0.01 * 10 / 120; annualised (252): -0.21.
    panel = factor_panel(n_days=120, n_assets=5, seed=1)
    res = sc.run_scenario(
        panel,
        equal_weight_spec(),
        ScenarioSpec(
            name="ten bad days",
            shocks=(LevelShock(shift=-0.01, window=WindowSpec(start=10, end=20)),),
        ),
    )
    assert res.delta()["net_ann_return"] == pytest.approx(-0.01 * 10 / 120 * 252, abs=1e-9)
    assert res.window_before is None
    assert res.n_bars_before == res.n_bars_after == 120
    assert res.before == run_backtest(panel, equal_weight_spec()).summary()
    assert any("what-if" in label for label in res.labels)


def test_volatility_shock_through_a_backtest_scales_volatility() -> None:
    panel = factor_panel(n_days=300, n_assets=5, seed=2)
    res = sc.run_scenario(
        panel,
        equal_weight_spec(),
        ScenarioSpec(name="x", shocks=(VolatilityShock(multiplier=3.0),)),
    )
    # Deviations of every asset from its mean triple; so do the portfolio's, apart from
    # the first two bars where the book is still empty.
    assert res.after["net_ann_volatility"] == pytest.approx(
        3 * res.before["net_ann_volatility"], rel=0.02
    )
    assert res.after["net_ann_return"] == pytest.approx(res.before["net_ann_return"], abs=0.02)


def test_correlation_shock_through_a_backtest_removes_diversification() -> None:
    # Independent assets with equal volatility: an equal-weight book of 10 has 1/sqrt(10)
    # of one asset's volatility. With all correlations pushed to one it has all of it.
    rng = np.random.default_rng(5)
    panel = synthetic_panel(0.01 * rng.standard_normal((600, 10)))
    res = sc.run_scenario(
        panel, equal_weight_spec(), ScenarioSpec(name="x", shocks=(CorrelationShock(weight=1.0),))
    )
    assert res.before["net_ann_volatility"] == pytest.approx(0.01 * np.sqrt(252 / 10), rel=0.1)
    assert res.after["net_ann_volatility"] == pytest.approx(0.01 * np.sqrt(252), rel=0.1)


def test_cost_and_liquidity_shocks() -> None:
    panel = signal_panel(n_days=200, ic=0.1, seed=3, volume=1e5)
    spec = feature_spec(costs=COSTLY, capital=1e7)
    free = sc.run_scenario(panel, spec, ScenarioSpec(name="x", shocks=(CostShock(multiplier=0.0),)))
    assert free.after["cost_total_ann"] == 0.0
    assert free.after["net_ann_return"] == pytest.approx(free.after["gross_ann_return"])
    assert free.before["cost_total_ann"] > 0
    double = sc.run_scenario(
        panel, spec, ScenarioSpec(name="x", shocks=(CostShock(multiplier=2.0),))
    )
    assert double.after["net_total_return"] < double.before["net_total_return"]
    assert double.after["cost_spread_ann"] == pytest.approx(
        2 * double.before["cost_spread_ann"], rel=0.05
    )
    # Square-root impact: a quarter of the volume doubles the impact cost of a given trade
    # (sqrt(1/0.25) = 2). Trades shrink a little as the book pays more, hence the tolerance.
    dry = sc.run_scenario(
        panel, spec, ScenarioSpec(name="x", shocks=(LiquidityShock(volume_multiplier=0.25),))
    )
    assert dry.after["cost_impact_ann"] == pytest.approx(
        2 * dry.before["cost_impact_ann"], rel=0.05
    )
    assert dry.after["cost_spread_ann"] == pytest.approx(dry.before["cost_spread_ann"], rel=0.05)
    assert dry.after["net_total_return"] < dry.before["net_total_return"]


def test_replay_runs_the_window_alone() -> None:
    panel = factor_panel(n_days=200, n_assets=4, seed=4)
    spec = equal_weight_spec()
    by_index = sc.run_scenario(
        panel, spec, ScenarioSpec(name="episode", replay=WindowSpec(start=50, end=90))
    )
    assert by_index.n_bars_after == 40
    assert by_index.n_bars_before == 200
    assert by_index.window_before is None  # no shocks: nothing to separate
    # The same run by hand: the window preceded by the warm-up the spec needs.
    from quantlab.engines.backtest.engine import required_lookback

    lo = 50 - required_lookback(spec)
    manual = run_backtest(
        synthetic_panel(panel.raw("ret")[lo:90], first_index=50 - lo), spec
    ).summary()
    assert by_index.after == manual
    # Dates select the same bars: event times of rows 50 and 89, inclusive.
    by_date = sc.run_scenario(
        panel,
        spec,
        ScenarioSpec(
            name="episode", replay=WindowSpec(start=panel.time_at(50), end=panel.time_at(89))
        ),
    )
    assert by_date.after == by_index.after
    assert resolve_window(
        panel,
        WindowSpec(
            start=panel.time_at(50) - timedelta(hours=1), end=panel.time_at(89) + timedelta(hours=1)
        ),
    ) == (50, 90)
    # A window at the very start of the panel has no warm-up and still runs.
    early = sc.run_scenario(panel, spec, ScenarioSpec(name="e", replay=WindowSpec(start=0, end=30)))
    assert early.n_bars_after == 30


def test_replay_with_shocks_reports_the_unshocked_window_too() -> None:
    panel = factor_panel(n_days=200, n_assets=4, seed=4)
    res = sc.run_scenario(
        panel,
        equal_weight_spec(),
        ScenarioSpec(
            name="crash replay",
            shocks=(LevelShock(shift=-0.02, window=WindowSpec(start=60, end=65)),),
            replay=WindowSpec(start=50, end=90),
        ),
    )
    assert res.window_before is not None
    # 5 of the 40 replayed bars lose a further 2%: mean per-bar return falls by 0.0025.
    diff = res.after["net_ann_return"] - res.window_before["net_ann_return"]
    assert diff == pytest.approx(-0.02 * 5 / 40 * 252, abs=1e-9)
    assert len(res.labels) == 3


def test_shocks_apply_in_order_and_instruments_are_selectable() -> None:
    panel = factor_panel(n_days=60, n_assets=3, seed=6)
    spec = equal_weight_spec()
    scenario = ScenarioSpec(
        name="x",
        shocks=(
            LevelShock(shift=0.01, instruments=("A0001",)),
            VolatilityShock(multiplier=2.0, instruments=("A0001",)),
        ),
    )
    ret, volume, out_spec = sc.shocked_inputs(panel, spec, scenario)
    src = panel.raw("ret")
    np.testing.assert_array_equal(ret[:, [0, 2]], src[:, [0, 2]])
    assert ret[:, 1].mean() == pytest.approx(src[:, 1].mean() + 0.01)
    assert ret[:, 1].std() == pytest.approx(2 * src[:, 1].std())
    assert out_spec == spec
    np.testing.assert_array_equal(volume, panel.raw("close") * panel.raw("volume"))
    with pytest.raises(SpecError, match="not in the panel"):
        sc.shocked_inputs(
            panel,
            spec,
            ScenarioSpec(name="x", shocks=(LevelShock(shift=0.1, instruments=("ZZ",)),)),
        )


def test_real_panel_needs_a_recorded_ticket() -> None:
    real = replace(factor_panel(n_days=80, n_assets=3, seed=1), synthetic=False)
    scenario = ScenarioSpec(name="x", shocks=(CostShock(multiplier=2.0),))
    with pytest.raises(LedgerError):
        sc.run_scenario(real, equal_weight_spec(), scenario)
    res = sc.run_scenario(real, equal_weight_spec(), scenario, ticket=TrialTicket(trial_id=9))
    assert res.name == "x"


def test_spec_and_window_validation() -> None:
    panel = factor_panel(n_days=80, n_assets=3, seed=1)
    with pytest.raises(ValidationError, match="at least one shock"):
        ScenarioSpec(name="empty")
    with pytest.raises(ValidationError):
        ScenarioSpec(name="", shocks=(CostShock(multiplier=1.0),))
    with pytest.raises(ValidationError):
        WindowSpec(start=5, end=5)
    with pytest.raises(ValidationError):
        WindowSpec(start=-1, end=5)
    with pytest.raises(ValidationError, match="both"):
        WindowSpec(start=3, end="2000-02-01")
    with pytest.raises(ValidationError):
        WindowSpec(start="2000-03-01", end="2000-02-01")
    with pytest.raises(ValidationError):
        CorrelationShock(weight=1.2)
    with pytest.raises(ValidationError):
        VolatilityShock(multiplier=0.0)
    with pytest.raises(ValidationError):
        CostShock(multiplier=-1.0)
    with pytest.raises(ValidationError):
        ScenarioSpec(name="x", shocks=({"kind": "meteor", "size": 3},))  # type: ignore[arg-type]
    # A bare date string is taken as UTC, like Period.
    w = WindowSpec(start="2000-01-10", end="2000-01-20")
    # Bars close at 21:00 UTC; the range is midnight 10 Jan to midnight 20 Jan inclusive,
    # so it holds the bars of 10..19 January: rows 9..18.
    assert resolve_window(panel, w) == (9, 19)
    with pytest.raises(SpecError, match="selects no bars"):
        resolve_window(panel, WindowSpec(start=70, end=90))
    with pytest.raises(SpecError, match="selects no bars"):
        resolve_window(panel, WindowSpec(start="1999-01-01", end="1999-02-01"))
    with pytest.raises(SpecError, match="at least 2 bars"):
        sc.run_scenario(
            panel, equal_weight_spec(), ScenarioSpec(name="x", replay=WindowSpec(start=5, end=6))
        )
    with pytest.raises(SpecError, match="dataset"):
        sc.run_scenario(
            panel,
            equal_weight_spec().model_copy(update={"dataset": "other"}),
            ScenarioSpec(name="x", shocks=(CostShock(multiplier=1.0),)),
        )
    # A scenario round-trips through JSON (shocks are a discriminated union).
    spec = ScenarioSpec(
        name="x",
        shocks=(LevelShock(shift=-0.1), LiquidityShock(volume_multiplier=0.5)),
        replay=WindowSpec(start=1, end=9),
    )
    assert ScenarioSpec.model_validate_json(spec.model_dump_json()) == spec
