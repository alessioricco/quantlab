# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Property-based invariants of the backtest engine (docs/09-testing.md)."""

from __future__ import annotations

import time

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from quantlab.data.pit import synthetic_panel
from quantlab.domain.specs import BacktestSpec, CostSpec, ExecutionSpec, PortfolioSpec, SignalSpec
from quantlab.engines.backtest.engine import run_backtest

RULES = [
    "long_short_quantile",
    "long_only_quantile",
    "rank_weighted",
    "signal_proportional",
    "sign",
    "long_flat",
]


@st.composite
def cases(
    draw: st.DrawFn, *, complete: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """``complete=True`` draws panels with no missing bars. A position carried through a
    bar without a price cannot be resized, so its weight depends on the capital path;
    the exact linearity properties below therefore hold only on complete panels."""
    t = draw(st.integers(8, 40))
    n = draw(st.integers(2, 6))
    seed = draw(st.integers(0, 2**31 - 1))
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0, 0.02, size=(t, n))
    if not complete and draw(st.booleans()):  # sprinkle missing bars
        ret[rng.random((t, n)) < 0.1] = np.nan
    score = rng.standard_normal((t, n))
    volume = np.exp(rng.normal(8.0, 1.0, size=(t, n)))
    opts = {
        "rule": draw(st.sampled_from(RULES)),
        "gross": draw(st.floats(0.2, 3.0)),
        "rebalance_every": draw(st.integers(1, 4)),
        "lag": draw(st.integers(0, 2)),
        "cap": draw(st.one_of(st.none(), st.floats(0.01, 1.0))),
        "costs": CostSpec(
            commission_bps=draw(st.floats(0, 20)),
            half_spread_bps=draw(st.floats(0, 20)),
            impact_coeff=draw(st.floats(0, 1)),
            impact_vol_lookback=5,
            borrow_bps_annual=draw(st.floats(0, 500)),
            financing_bps_annual=draw(st.floats(0, 500)),
        ),
    }
    return ret, score, volume, opts


def make_spec(opts: dict, **over: object) -> BacktestSpec:
    base: dict[str, object] = {
        "dataset": "memory",
        "period": {"start": "1990-01-01", "end": "2090-01-01"},
        "signal": SignalSpec(name="feature", params={"name": "s"}),
        "portfolio": PortfolioSpec(rule=opts["rule"], gross_exposure=opts["gross"]),
        "rebalance_every": opts["rebalance_every"],
        "execution": ExecutionSpec(
            lag_bars=opts["lag"], participation_cap=opts["cap"], adv_lookback=5
        ),
        "costs": opts["costs"],
        "capital": 1e5,
    }
    base.update(over)
    return BacktestSpec(**base)  # type: ignore[arg-type]


ZERO = CostSpec(commission_bps=0, half_spread_bps=0)
FAST = settings(max_examples=60, deadline=None)


@FAST
@given(cases())
def test_accounting_identity_holds_every_period(case: tuple) -> None:
    ret, score, volume, opts = case
    res = run_backtest(synthetic_panel(ret, features={"s": score}, volume=volume), make_spec(opts))
    alive = np.concatenate([[True], res.nav[:-1] > 0])
    prev = np.concatenate([[res.capital], res.nav[:-1]])
    lhs, rhs = res.nav[alive], (prev + res.pnl - res.total_costs)[alive]
    np.testing.assert_allclose(lhs, rhs, rtol=0, atol=1e-6 * res.capital)
    for series in res.costs.values():
        assert (series >= 0).all()
    assert (res.turnover >= 0).all()


@FAST
@given(cases())
def test_zero_signal_means_no_positions_trades_costs_or_return(case: tuple) -> None:
    ret, score, volume, opts = case
    panel = synthetic_panel(ret, features={"s": np.zeros_like(score)}, volume=volume)
    res = run_backtest(panel, make_spec({**opts, "rule": "signal_proportional"}))
    assert not res.gross.any()
    assert not res.net.any()
    assert not res.turnover.any()
    assert not res.total_costs.any()
    assert (res.nav == res.capital).all()


@FAST
@given(cases(complete=True), st.floats(0.25, 4.0))
def test_scaling_weights_scales_gross_returns_before_costs(case: tuple, k: float) -> None:
    ret, score, volume, opts = case
    panel = synthetic_panel(ret, features={"s": score}, volume=volume)
    o = {**opts, "cap": None, "rebalance_every": 1}
    a = run_backtest(panel, make_spec(o, costs=ZERO))
    b = run_backtest(panel, make_spec({**o, "gross": opts["gross"] * k}, costs=ZERO))
    alive = np.concatenate([[True], (a.nav[:-1] > 0) & (b.nav[:-1] > 0)]).cumprod().astype(bool)
    np.testing.assert_allclose(b.gross[alive], k * a.gross[alive], rtol=1e-9, atol=1e-12)


@FAST
@given(cases(complete=True))
def test_reversing_a_long_short_signal_reverses_gross_returns(case: tuple) -> None:
    ret, score, volume, opts = case
    o = {**opts, "rule": "rank_weighted", "cap": None, "rebalance_every": 1}
    a = run_backtest(
        synthetic_panel(ret, features={"s": score}, volume=volume), make_spec(o, costs=ZERO)
    )
    b = run_backtest(
        synthetic_panel(ret, features={"s": -score}, volume=volume), make_spec(o, costs=ZERO)
    )
    alive = np.concatenate([[True], (a.nav[:-1] > 0) & (b.nav[:-1] > 0)]).cumprod().astype(bool)
    np.testing.assert_allclose(b.gross[alive], -a.gross[alive], rtol=1e-9, atol=1e-12)


@FAST
@given(cases())
def test_net_never_exceeds_gross_and_costs_never_help(case: tuple) -> None:
    ret, score, volume, opts = case
    panel = synthetic_panel(ret, features={"s": score}, volume=volume)
    res = run_backtest(panel, make_spec(opts))
    assert (res.net <= res.gross + 1e-12).all()
    # Raising any single cost parameter never leaves you with more money at the end.
    # (Per-period net returns are not individually ordered: trades are sized on capital
    # before costs, so after paying costs the book is very slightly more levered.)
    c = opts["costs"]
    if (res.nav <= 0).any():
        return
    for bump, step in (
        ("commission_bps", 10.0),
        ("half_spread_bps", 10.0),
        ("impact_coeff", 0.5),
        ("borrow_bps_annual", 100.0),
        ("financing_bps_annual", 100.0),
    ):
        dearer = c.model_copy(update={bump: getattr(c, bump) + step})
        worse = run_backtest(panel, make_spec(opts, costs=dearer))
        if (worse.nav > 0).all():
            assert worse.nav[-1] <= res.nav[-1] + 1e-9 * res.capital, bump


@FAST
@given(cases())
def test_repeated_runs_are_bit_identical(case: tuple) -> None:
    ret, score, volume, opts = case
    panel = synthetic_panel(ret, features={"s": score}, volume=volume)
    a, b = (
        run_backtest(panel, make_spec(opts), keep_weights=True),
        run_backtest(panel, make_spec(opts), keep_weights=True),
    )
    for name in ("gross", "net", "nav", "turnover"):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert a.weights is not None
    assert b.weights is not None
    assert np.array_equal(a.weights, b.weights)


def test_performance_target_thousand_names_twenty_five_years() -> None:
    """docs/05-engines.md: a daily cross-sectional backtest over 1,000 instruments and 25
    years completes in seconds to a few tens of seconds on a laptop."""
    rng = np.random.default_rng(0)
    ret = rng.normal(0.0003, 0.02, size=(6300, 1000))
    panel = synthetic_panel(ret, first_index=274)
    spec = BacktestSpec(
        dataset="memory",
        period={"start": "1990-01-01", "end": "2090-01-01"},  # type: ignore[arg-type]
        signal=SignalSpec(name="momentum", params={"lookback": 252, "skip": 21}),
        portfolio=PortfolioSpec(rule="long_short_quantile", quantile=0.1),
        rebalance_every=21,
        costs=CostSpec(commission_bps=1, half_spread_bps=5, impact_coeff=0.1),
        capital=1e8,
    )
    start = time.perf_counter()
    res = run_backtest(panel, spec)
    elapsed = time.perf_counter() - start
    assert res.net.shape == (6300 - 274,)
    assert res.turnover.sum() > 0
    assert elapsed < 30.0, f"backtest took {elapsed:.1f}s"
    print(f"1000x6300 momentum backtest: {elapsed:.2f}s")
