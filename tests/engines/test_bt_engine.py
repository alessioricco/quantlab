# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Backtest engine: known answers, timing, costs, missing data, the ledger rule."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from toydata import day, make_bars, make_card

from quantlab.data import schemas
from quantlab.data.pit import AccessScope, synthetic_panel
from quantlab.data.store import DataStore
from quantlab.data.synthetic import worlds
from quantlab.domain.errors import LedgerError, SpecError
from quantlab.domain.specs import (
    BacktestSpec,
    CostSpec,
    ExecutionSpec,
    PortfolioSpec,
    SignalSpec,
    TrialTicket,
    UniverseSpec,
)
from quantlab.engines.backtest.engine import (
    capacity_estimate,
    load_panel_for,
    required_lookback,
    run_backtest,
)
from quantlab.engines.backtest.metrics import max_drawdown, summarise

ZERO = CostSpec(commission_bps=0, half_spread_bps=0)
WIDE = {"start": "1990-01-01", "end": "2090-01-01"}


class Unrestricted(AccessScope):
    name = "test-unrestricted"

    def authorise(self, dataset: str, holdout_start: datetime, end: datetime) -> None:
        return None


ALL = Unrestricted()


def spec_for(dataset: str = "memory", **kw: object) -> BacktestSpec:
    base: dict[str, object] = {
        "dataset": dataset,
        "period": WIDE,
        "signal": SignalSpec(name="feature", params={"name": "s"}),
        "portfolio": PortfolioSpec(rule="signal_proportional"),
        "costs": ZERO,
        "capital": 1000.0,
    }
    base.update(kw)
    return BacktestSpec(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- known answer


def _toy_store(tmp_path: Path) -> DataStore:
    store = DataStore(tmp_path / "data")
    closes: dict[str, list[float | None]] = {
        "A": [100.0, 110.0, 121.0, 121.0, 133.1],
        "B": [100.0, 100.0, 100.0, 105.0, 105.0],
        "C": [100.0, 90.0, 99.0, 99.0, 89.1],
    }
    scores = {
        "A": [1.0, 1.0, 1.0, 1.0, 1.0],
        "B": [0.0, 1.0, 1.0, 1.0, 1.0],
        "C": [-1.0, -2.0, -2.0, -2.0, -2.0],
    }
    feats = pl.DataFrame(
        [
            {
                "instrument_id": k,
                "event_time": day(i),
                "item": "s",
                "value": v,
                "knowledge_time": day(i),
            }
            for k, vals in scores.items()
            for i, v in enumerate(vals)
        ],
        schema=schemas.FEATURES,
    )
    store.write_snapshot(make_card(), {"bars": make_bars(closes), "features": feats}, adapter="t")
    return store


def test_three_assets_five_days_worked_by_hand(tmp_path: Path) -> None:
    """Capital 1000, commission 10 bps of traded value, decisions executed one bar later.

    Weights are score / sum|score|: day 0 -> (0.5, 0, -0.5); day 1 on -> (0.25, 0.25, -0.5).

    day 0  no position. nav 1000.
    day 1  still no position (the day-0 decision trades at this close): buy 500 A, sell 500 C.
           traded 1000 -> commission 1.00.                                   nav  999.0000
    day 2  A +10%, C +10%: pnl = 500*0.10 - 500*0.10 = 0. positions (550, 0, -550).
           target (0.25, 0.25, -0.5) * 999 = (249.75, 249.75, -499.5);
           trades (-300.25, +249.75, +50.5): traded 600.5 -> commission 0.6005. nav  998.3995
    day 3  B +5%: pnl = 249.75*0.05 = 12.4875; nav before trading 1010.8870.
           positions (249.75, 262.2375, -499.5); target (252.72175, 252.72175, -505.4435);
           trades (2.97175, -9.51575, -5.9435): traded 18.431 -> 0.018431.   nav 1010.868569
    day 4  A +10%, C -10%: pnl = 25.272175 + 50.54435 = 75.816525.
    """
    store = _toy_store(tmp_path)
    spec = spec_for(
        "toy",
        costs=CostSpec(commission_bps=10, half_spread_bps=0),
        period={"start": day(0), "end": day(4)},
    )
    res = run_backtest(load_panel_for(store, spec, ALL), spec, keep_weights=True)

    assert res.nav[:4] == pytest.approx([1000.0, 999.0, 998.3995, 1010.868569])
    assert res.pnl == pytest.approx([0.0, 0.0, 0.0, 12.4875, 75.816525])
    assert res.costs["commission"][:4] == pytest.approx([0.0, 1.0, 0.6005, 0.018431])
    assert res.turnover[:3] == pytest.approx([0.0, 1.0, 600.5 / 999.0])
    assert res.gross == pytest.approx([0.0, 0.0, 0.0, 12.4875 / 998.3995, 75.816525 / 1010.868569])
    assert res.net[1] == pytest.approx(-0.001)
    assert res.weights is not None
    assert res.weights[0].tolist() == [0.0, 0.0, 0.0]  # nothing held during day 0 -> day 1
    assert res.weights[1] == pytest.approx(np.array([500.0, 0.0, -500.0]) / 999.0)
    assert res.weights[2] == pytest.approx(np.array([249.75, 249.75, -499.5]) / 998.3995)
    assert res.gross_exposure[1] == pytest.approx(1000.0 / 999.0)
    assert res.n_positions.tolist() == [0.0, 2.0, 3.0, 3.0, 3.0]
    # The accounting identity, every bar.
    prev = np.concatenate([[1000.0], res.nav[:-1]])
    assert res.nav == pytest.approx(prev + res.pnl - res.total_costs, abs=1e-9)
    assert res.labels == ["scope: test-unrestricted"]


def test_signal_at_close_t_cannot_affect_the_position_held_from_t_to_t_plus_1(
    tmp_path: Path,
) -> None:
    store = _toy_store(tmp_path)
    spec = spec_for("toy", period={"start": day(0), "end": day(4)})
    res = run_backtest(load_panel_for(store, spec, ALL), spec, keep_weights=True)
    assert res.weights is not None
    # The score for B switches on at day 1; B is first held at the close of day 2.
    assert res.weights[1, 1] == 0.0
    assert res.weights[2, 1] > 0.0
    # Same-close execution is available but labelled.
    opt = spec.model_copy(update={"execution": ExecutionSpec(lag_bars=0)})
    res0 = run_backtest(load_panel_for(store, opt, ALL), opt, keep_weights=True)
    assert res0.weights is not None
    assert res0.weights[1, 1] > 0.0
    assert any("OPTIMISTIC" in label for label in res0.labels)
    assert any("GROSS" in label for label in res0.labels)


# --------------------------------------------------------------------------- cost components


def _one_trade_panel() -> tuple[object, np.ndarray]:
    """Two assets, flat prices; the score turns on at bar 25 so one trade happens at bar 26."""
    t = 40
    rng = np.random.default_rng(0)
    ret = np.zeros((t, 2))
    ret[1:25, 0] = rng.choice([-0.01, 0.01], size=24)  # gives asset 0 a known volatility
    s = np.zeros((t, 2))
    s[25:, 0] = 1.0
    return synthetic_panel(ret, features={"s": s}, volume=np.full((t, 2), 1e4)), ret


def test_spread_and_commission_are_proportional_to_traded_value() -> None:
    panel, _ = _one_trade_panel()
    spec = spec_for(costs=CostSpec(commission_bps=3, half_spread_bps=7))
    res = run_backtest(panel, spec)  # type: ignore[arg-type]
    assert res.costs["commission"][26] == pytest.approx(1000.0 * 3e-4)
    assert res.costs["spread"][26] == pytest.approx(1000.0 * 7e-4)
    # Afterwards prices are flat; the only further trading is the tiny sale that funds the
    # costs just paid (the target is 100% of a nav that is now 999).
    assert res.turnover[27] == pytest.approx(1.0 / 999.0, rel=1e-3)
    assert res.costs["commission"].sum() == pytest.approx(0.3, rel=2e-3)
    assert res.nav[-1] == pytest.approx(999.0, abs=2e-3)


def test_square_root_impact_matches_the_formula() -> None:
    panel, ret = _one_trade_panel()
    spec = spec_for(
        costs=CostSpec(
            commission_bps=0, half_spread_bps=0, impact_coeff=0.5, impact_vol_lookback=20
        )
    )
    res = run_backtest(panel, spec)  # type: ignore[arg-type]
    # Inputs at the trade bar (26) use the 20 bars strictly before it.
    sigma = ret[6:26, 0].std(ddof=0)
    close = 100.0 * np.cumprod(1 + ret[:, 0])
    adv = (close[6:26] * 1e4).mean()
    expect = 0.5 * sigma * np.sqrt(1000.0 / adv) * 1000.0
    assert res.costs["impact"][26] == pytest.approx(expect)
    # Quadrupling capital doubles the impact rate (square-root law).
    res4 = run_backtest(panel, spec.model_copy(update={"capital": 4000.0}))  # type: ignore[arg-type]
    assert res4.costs["impact"][26] / 4000.0 == pytest.approx(2 * expect / 1000.0)


def test_borrow_and_financing_accrue_on_short_value_and_leverage() -> None:
    t = 30
    s = np.zeros((t, 2))
    s[:, 0], s[:, 1] = 1.0, -1.0
    panel = synthetic_panel(np.zeros((t, 2)), features={"s": s}, periods_per_year=250.0)
    costs = CostSpec(
        commission_bps=0, half_spread_bps=0, borrow_bps_annual=500, financing_bps_annual=250
    )
    spec = spec_for(
        costs=costs, portfolio=PortfolioSpec(rule="signal_proportional", gross_exposure=3.0)
    )
    res = run_backtest(panel, spec)  # type: ignore[arg-type]
    # Bar 2 carries +1500 / -1500 on nav 1000 through the bar.
    assert res.costs["borrow"][2] == pytest.approx(1500.0 * 0.05 / 250.0)
    assert res.costs["financing"][2] == pytest.approx((1500.0 - 1000.0) * 0.025 / 250.0)
    assert res.costs["borrow"][:2].tolist() == [0.0, 0.0]


def test_participation_cap_fills_partially_and_carries_or_drops_the_rest() -> None:
    t = 12
    s = np.ones((t, 1))
    panel = synthetic_panel(
        np.zeros((t, 1)), features={"s": s}, volume=np.full((t, 1), 20.0)
    )  # ADV = 2000
    ex = ExecutionSpec(participation_cap=0.1)  # at most 200 a bar
    spec = spec_for(execution=ex, rebalance_every=100)
    res = run_backtest(panel, spec, keep_weights=True)  # type: ignore[arg-type]
    assert res.weights is not None
    assert res.weights[:7, 0] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0])
    assert res.unfilled[1] == pytest.approx(0.8)
    dropped = spec.model_copy(
        update={"execution": ExecutionSpec(participation_cap=0.1, carry_unfilled=False)}
    )
    res = run_backtest(panel, dropped, keep_weights=True)  # type: ignore[arg-type]
    assert res.weights is not None
    assert res.weights[:4, 0] == pytest.approx([0.0, 0.2, 0.2, 0.2])


def test_capacity_estimate_follows_the_square_root_law() -> None:
    world = worlds.planted_signal_world(seed=1, n_assets=30, n_days=600, ic=0.05)
    panel = synthetic_panel(world.arrays["ret"], features={"s": world.arrays["signal"]})
    spec = spec_for(
        portfolio=PortfolioSpec(rule="long_short_quantile"),
        costs=CostSpec(commission_bps=0, half_spread_bps=0.5, impact_coeff=0.1),
        capital=1e6,
    )
    res = run_backtest(panel, spec)
    cap = capacity_estimate(res)
    assert cap is not None
    assert res.summary()["capacity_estimate"] == cap
    # At the estimated capacity, impact should cost about half the net-of-other-costs return
    # (to first order: the estimate ignores that capital compounds differently along the way).
    at_cap = run_backtest(panel, spec.model_copy(update={"capital": cap}))
    nav_prev = np.concatenate([[cap], at_cap.nav[:-1]])
    impact_rate = (at_cap.costs["impact"] / nav_prev).mean()
    assert impact_rate == pytest.approx(0.5 * (at_cap.net.mean() + impact_rate), rel=0.10)
    assert (
        capacity_estimate(
            run_backtest(panel, spec_for(portfolio=PortfolioSpec(rule="long_short_quantile")))
        )
        is None
    )


# --------------------------------------------------------------------------- missing data, universes


def test_position_without_a_price_is_carried_and_not_traded(tmp_path: Path) -> None:
    store = DataStore(tmp_path / "data")
    closes: dict[str, list[float | None]] = {
        "A": [10.0, 10.0, 10.0, None, None, 12.0, 12.0],
        "B": [5.0] * 7,
    }
    feats = pl.DataFrame(
        [
            {
                "instrument_id": "A",
                "event_time": day(i),
                "item": "s",
                "value": 1.0 if i < 2 else 0.0,
                "knowledge_time": day(i),
            }
            for i in range(7)
        ],
        schema=schemas.FEATURES,
    )
    store.write_snapshot(make_card(), {"bars": make_bars(closes), "features": feats}, adapter="t")
    spec = spec_for("toy", period={"start": day(0), "end": day(6)})
    res = run_backtest(load_panel_for(store, spec, ALL), spec, keep_weights=True)
    assert res.weights is not None
    # Bought at day 1. The exit decided at day 2 is due at day 3, but there is no price on
    # days 3-4: the position is carried, flagged, and the order is not filled then.
    assert res.weights[1:5, 0] == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert res.carried.tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    assert res.pnl[5] == pytest.approx(200.0)  # the whole 10 -> 12 move accrues when it prints
    assert res.turnover[3] == 0.0
    assert res.summary()["carried_position_bars"] == 2.0


def test_universe_filters_are_applied_point_in_time() -> None:
    t = 80
    rng = np.random.default_rng(2)
    ret = rng.normal(0, 0.01, size=(t, 4))
    ret[:, 3] = -0.03  # asset 3 decays below the price floor
    volume = np.tile(np.array([1e6, 5e5, 1e3, 1e6]), (t, 1))
    panel = synthetic_panel(ret, features={"s": np.ones((t, 4))}, volume=volume)
    spec = spec_for(
        universe=UniverseSpec(min_price=20.0, top_n_dollar_volume=2, liquidity_lookback=10)
    )
    res = run_backtest(panel, spec, keep_weights=True)
    assert res.weights is not None
    last = res.weights[-1]
    assert last[2] == 0.0  # illiquid
    assert last[3] == 0.0  # below the price floor, and no longer among the two most liquid
    assert last[0] > 0
    assert last[1] > 0
    assert (
        res.weights[5, 3] > 0
    )  # early on asset 3 was eligible: the filter is not applied with hindsight


def test_naive_universe_shows_survivorship_bias_and_point_in_time_universe_does_not(
    tmp_path: Path,
) -> None:
    """Equal-weight buy-and-hold. True expected return of every asset is zero."""
    store = DataStore(tmp_path / "data")
    kw = {"seed": 21, "n_assets": 300, "n_days": 700, "vol": 0.03}
    worlds.survivorship_world(**kw).write(store)  # type: ignore[arg-type]
    worlds.survivorship_world(survivors_only=True, **kw).write(store)  # type: ignore[arg-type]

    def equal_weight(dataset: str, universe: UniverseSpec) -> np.ndarray:
        spec = spec_for(
            dataset, signal=SignalSpec(name="constant"), universe=universe, rebalance_every=5
        )
        return run_backtest(load_panel_for(store, spec, ALL), spec).gross

    honest = equal_weight("syn_survivorship", UniverseSpec(universe_id="listed"))
    naive = equal_weight("syn_survivors_only", UniverseSpec())
    se = 0.03 / np.sqrt(300) / np.sqrt(700)  # standard error of the mean daily portfolio return
    assert abs(honest.mean()) < 4 * 2 * se  # consistent with zero (fewer names late on -> wider)
    assert naive.mean() > 4 * se  # clearly positive: pure selection
    gap_ann = (naive.mean() - honest.mean()) * 252
    assert 0.05 < gap_ann < 0.60  # rough size: tens of percent a year at this volatility


def test_delisted_holding_settles_into_cash_at_the_delisting_value(tmp_path: Path) -> None:
    store = DataStore(tmp_path / "data")
    closes: dict[str, list[float | None]] = {
        "A": [10.0, 10.0, 10.0, None, None, None],
        "B": [5.0] * 6,
    }
    ca = pl.DataFrame(
        [
            {
                "instrument_id": "A",
                "ex_date": day(3),
                "kind": "delisting",
                "value": 0.4,
                "knowledge_time": day(3),
            }
        ],
        schema=schemas.CORPORATE_ACTIONS,
    )
    feats = pl.DataFrame(
        [
            {
                "instrument_id": "A",
                "event_time": day(0),
                "item": "s",
                "value": 1.0,
                "knowledge_time": day(0),
            }
        ],
        schema=schemas.FEATURES,
    )
    store.write_snapshot(
        make_card(),
        {"bars": make_bars(closes), "corporate_actions": ca, "features": feats},
        adapter="t",
    )
    spec = spec_for("toy", period={"start": day(0), "end": day(5)})
    res = run_backtest(load_panel_for(store, spec, ALL), spec, keep_weights=True)
    assert res.weights is not None
    assert res.pnl[3] == pytest.approx(-600.0)
    assert res.nav[3:].tolist() == pytest.approx([400.0, 400.0, 400.0])
    assert res.weights[3:, 0].tolist() == [0.0, 0.0, 0.0]
    assert res.carried.sum() == 0.0


# --------------------------------------------------------------------------- look-ahead


def test_leak_canary_earns_nothing_through_the_pit_layer_and_would_fire_if_it_were_broken(
    tmp_path: Path,
) -> None:
    world = worlds.leaky_world(seed=9, n_assets=30, n_days=500)
    honest = DataStore(tmp_path / "honest")
    world.write(honest)
    # A deliberately broken copy: the leak is stamped knowable at its event time.
    broken = DataStore(tmp_path / "broken")
    feats = world.tables["features"].with_columns(knowledge_time=pl.col("event_time"))
    broken.write_snapshot(world.card, {**world.tables, "features": feats}, adapter="t")

    spec = spec_for(
        "syn_leaky",
        signal=SignalSpec(name="feature", params={"name": "leak"}),
        portfolio=PortfolioSpec(rule="long_short_quantile"),
        execution=ExecutionSpec(lag_bars=0),
    )
    ok = run_backtest(load_panel_for(honest, spec, ALL), spec)
    bad = run_backtest(load_panel_for(broken, spec, ALL), spec)
    assert abs(summarise(ok.gross, 252)["sharpe"]) < 2.0  # indistinguishable from noise
    assert summarise(bad.gross, 252)["sharpe"] > 15.0  # the canary: a leak is unmistakable
    # With the default one-bar lag even the honest data's "already known" value is stale.
    lagged = spec.model_copy(update={"execution": ExecutionSpec()})
    assert (
        abs(
            summarise(run_backtest(load_panel_for(honest, lagged, ALL), lagged).gross, 252)[
                "sharpe"
            ]
        )
        < 2.0
    )


SIGNAL_CASES = [
    SignalSpec(name="momentum", params={"lookback": 20, "skip": 2}),
    SignalSpec(name="reversal", params={"lookback": 3}, transform="rank"),
    SignalSpec(name="ma_ratio", params={"fast": 5, "slow": 20}, transform="zscore"),
    SignalSpec(name="low_volatility", params={"lookback": 15}),
    SignalSpec(name="feature", params={"name": "signal"}),
    SignalSpec(name="constant"),
]


@pytest.mark.parametrize("signal", SIGNAL_CASES, ids=lambda s: s.name)
def test_perturbing_later_data_never_changes_earlier_backtest_output(
    tmp_path: Path, signal: SignalSpec
) -> None:
    world = worlds.planted_signal_world(seed=4, n_assets=8, n_days=140)
    base_store, pert_store = DataStore(tmp_path / "a"), DataStore(tmp_path / "b")
    world.write(base_store)
    spec = spec_for(
        "syn_planted",
        signal=signal,
        portfolio=PortfolioSpec(rule="long_short_quantile", quantile=0.25, vol_scale_lookback=10),
        costs=CostSpec(commission_bps=1, half_spread_bps=2, impact_coeff=0.1),
        universe=UniverseSpec(top_n_dollar_volume=6, liquidity_lookback=10),
        rebalance_every=2,
    )
    base_panel = load_panel_for(base_store, spec, ALL)
    t_cut = 90
    cut = datetime.fromtimestamp(
        int(base_panel.times[t_cut]) / 1e6, tz=UTC
    )  # bars after T are altered
    rng = np.random.default_rng(1)
    tables = {}
    for name, df in world.tables.items():
        noise = pl.Series(rng.uniform(0.7, 1.3, df.height))
        late = pl.col("event_time") > cut
        cols = ["open", "high", "low", "close", "volume"] if name == "bars" else ["value"]
        df = (
            df.with_columns(noise.alias("_n"))
            .with_columns(
                [
                    pl.when(late).then(pl.col(c) * pl.col("_n")).otherwise(pl.col(c)).alias(c)
                    for c in cols
                ]
            )
            .drop("_n")
        )
        if name == "bars":
            df = df.with_columns(
                high=pl.max_horizontal("open", "high", "low", "close"),
                low=pl.min_horizontal("open", "high", "low", "close"),
            )
        tables[name] = df
    pert_store.write_snapshot(world.card, tables, adapter="t")
    a = run_backtest(base_panel, spec, keep_weights=True)
    b = run_backtest(load_panel_for(pert_store, spec, ALL), spec, keep_weights=True)
    k = t_cut + 1
    assert a.weights is not None
    assert b.weights is not None
    assert a.turnover[:k].sum() > 0  # the strategy actually traded
    for name in ("gross", "net", "nav", "pnl", "turnover", "gross_exposure"):
        assert np.array_equal(getattr(a, name)[:k], getattr(b, name)[:k]), name
    assert np.array_equal(a.weights[:k], b.weights[:k])
    assert not np.array_equal(a.net[k:], b.net[k:])  # and the perturbation did change the future


# --------------------------------------------------------------------------- rules and reproducibility


def test_real_data_cannot_run_without_a_ledger_ticket(tmp_path: Path) -> None:
    store = DataStore(tmp_path / "data")
    store.write_snapshot(
        make_card(synthetic=False), {"bars": make_bars({"A": [1.0, 2.0, 3.0, 4.0]})}, adapter="t"
    )
    spec = spec_for(
        "toy", signal=SignalSpec(name="constant"), period={"start": day(0), "end": day(3)}
    )
    panel = load_panel_for(store, spec, ALL)
    with pytest.raises(LedgerError, match="trial-ledger"):
        run_backtest(panel, spec)
    res = run_backtest(panel, spec, ticket=TrialTicket(trial_id=1, spec_hash=spec.spec_hash()))
    assert not res.synthetic


def test_spec_and_panel_must_match_and_specs_validate() -> None:
    panel = synthetic_panel(np.zeros((5, 2)))
    with pytest.raises(SpecError, match="panel is for dataset"):
        run_backtest(panel, spec_for("other", signal=SignalSpec(name="constant")))
    with pytest.raises(ValueError):
        CostSpec(commission_bps=-1, half_spread_bps=0)
    with pytest.raises(ValueError):
        spec_for(period={"start": "2020-01-02", "end": "2020-01-01"})
    with pytest.raises(ValueError):
        BacktestSpec.model_validate({**spec_for().model_dump(), "surprise": 1})
    with pytest.raises(ValueError):
        ZERO.scaled(-1)


def test_runs_are_reproducible_and_spec_hash_is_stable() -> None:
    world = worlds.planted_signal_world(seed=5, n_assets=10, n_days=200)
    panel = synthetic_panel(world.arrays["ret"], features={"s": world.arrays["signal"]})
    spec = spec_for(
        portfolio=PortfolioSpec(rule="rank_weighted"),
        costs=CostSpec(commission_bps=1, half_spread_bps=1, impact_coeff=0.1),
    )
    a, b = run_backtest(panel, spec), run_backtest(panel, spec)
    assert np.array_equal(a.net, b.net)
    assert a.summary() == b.summary()
    again = BacktestSpec.model_validate_json(spec.model_dump_json())
    assert again.spec_hash() == spec.spec_hash() == a.spec_hash
    assert spec.model_copy(update={"seed": 1}).spec_hash() != spec.spec_hash()
    assert required_lookback(spec) == 21


def test_ruin_stops_the_run_instead_of_trading_on_negative_capital() -> None:
    ret = np.zeros((10, 1))
    ret[4, 0] = 1.5
    panel = synthetic_panel(ret, features={"s": -np.ones((10, 1))})
    res = run_backtest(
        panel, spec_for(portfolio=PortfolioSpec(rule="signal_proportional", gross_exposure=1.0))
    )
    assert res.nav[4] == pytest.approx(-500.0)
    assert res.nav[5:].tolist() == [0.0] * 5
    assert res.turnover[5:].sum() == 0.0


def test_metrics_known_answers() -> None:
    r = np.array([0.10, -0.50, 0.20, 0.10])
    mdd, duration = max_drawdown(r)
    assert mdd == pytest.approx(0.5)
    assert duration == 3  # still under water at the end
    s = summarise(r, 4.0)
    assert s["ann_return"] == pytest.approx(r.mean() * 4)
    assert s["ann_volatility"] == pytest.approx(r.std(ddof=1) * 2)
    assert s["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * 2)
    assert s["sortino"] == pytest.approx(r.mean() / np.sqrt((0.25) / 4) * 2)
    assert s["hit_rate"] == 0.75
    assert s["total_return"] == pytest.approx(1.1 * 0.5 * 1.2 * 1.1 - 1)
    assert s["cagr"] == pytest.approx(1.1 * 0.5 * 1.2 * 1.1 - 1)
    assert summarise(np.array([0.01]), 252)["n_periods"] == 1.0
    assert summarise(np.zeros(5), 252)["sharpe"] == 0.0
    assert max_drawdown(np.array([])) == (0.0, 0)
