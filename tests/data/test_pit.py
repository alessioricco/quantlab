# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Point-in-time API: visibility, look-ahead perturbation, revisions, adjustment, lockbox."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from toydata import day, make_bars, make_card

from quantlab.data import schemas
from quantlab.data.pit import EXPLORATION, AccessScope, Clock, Panel, load_panel, macro_asof
from quantlab.data.store import DataStore
from quantlab.data.synthetic.worlds import (
    leaky_world,
    planted_signal_world,
    revised_macro_world,
    survivorship_world,
)
from quantlab.domain.errors import LockboxViolation, SpecError
from quantlab.domain.timeutil import from_us

FAR = datetime(2100, 1, 1, tzinfo=UTC)


class _Everything(AccessScope):
    """Test-only scope so data-layer tests can read whole synthetic datasets."""

    name = "test-unrestricted"

    def authorise(self, dataset: str, holdout_start: datetime, end: datetime) -> None:
        return None


ALL = _Everything()


def _full(store: DataStore, dataset: str, **kw: object) -> Panel:
    return load_panel(store, dataset, start=day(-10_000), end=FAR, scope=ALL, **kw)  # type: ignore[arg-type]


def test_clock_rejects_naive_time() -> None:
    with pytest.raises(ValueError):
        Clock(datetime(2020, 1, 1))  # noqa: DTZ001


def test_bar_visibility_follows_knowledge_time(store: DataStore) -> None:
    store.write_snapshot(
        make_card(), {"bars": make_bars({"A": [10.0, 11.0, 12.0]}, margin_minutes=15)}, adapter="t"
    )
    # Decision one hour after the close: the bar (known 15 minutes after) is visible.
    p = _full(store, "toy")
    assert p.view(1).window("close", 2)[:, 0].tolist() == [10.0, 11.0]
    assert p.view(1).clock.now == day(1) + timedelta(hours=1)
    # Decision exactly at the close: today's bar is not knowable yet.
    p0 = _full(store, "toy", decision_delay=timedelta(0))
    w = p0.view(1).window("close", 2)[:, 0]
    assert w[0] == 10.0
    assert np.isnan(w[1])
    assert np.isnan(p0.view(1).returns(1)[0, 0])
    assert p0.view(2).window("close", 3)[:2, 0].tolist() == [10.0, 11.0]


def test_views_are_read_only_and_bounded(store: DataStore) -> None:
    store.write_snapshot(make_card(), {"bars": make_bars({"A": [10.0, 11.0, 12.0]})}, adapter="t")
    p = _full(store, "toy")
    w = p.view(1).window("close", 10)
    assert w.shape == (2, 1)  # never more rows than have happened
    with pytest.raises(ValueError):
        w[0, 0] = 99.0
    with pytest.raises(ValueError):
        p.raw("close")[0, 0] = 99.0
    with pytest.raises(IndexError):
        p.view(3)
    with pytest.raises(SpecError, match="not in the panel"):
        p.view(0).window("nope", 1)
    with pytest.raises(ValueError):
        p.view(0).window("close", 0)
    assert not hasattr(p.view(0), "panel")


def test_returns_and_missing_bars(store: DataStore) -> None:
    store.write_snapshot(
        make_card(),
        {"bars": make_bars({"A": [10.0, 11.0, 12.1, 12.1], "B": [5.0, None, None, 6.0]})},
        adapter="t",
    )
    p = _full(store, "toy")
    ret = p.raw("ret")
    assert np.isnan(ret[0]).all()
    assert ret[1, 0] == pytest.approx(0.1)
    assert ret[2, 0] == pytest.approx(0.1)
    # B has no bar on days 1-2: no return then, and the whole move accrues when it prints again.
    assert np.isnan(ret[1:3, 1]).all()
    assert ret[3, 1] == pytest.approx(0.2)
    assert np.isnan(p.raw("close")[1, 1])  # never forward-filled


def _split_dividend_store(store: DataStore) -> None:
    # A: 2-for-1 split effective day 2 (100 -> 50), then a 1.0 dividend on day 4.
    bars = make_bars({"A": [100.0, 100.0, 50.0, 55.0, 54.0, 54.0]})
    ca = pl.DataFrame(
        [
            {
                "instrument_id": "A",
                "ex_date": day(2),
                "kind": "split",
                "value": 2.0,
                "knowledge_time": day(1),
            },
            {
                "instrument_id": "A",
                "ex_date": day(4),
                "kind": "dividend",
                "value": 1.0,
                "knowledge_time": day(3),
            },
        ],
        schema=schemas.CORPORATE_ACTIONS,
    )
    store.write_snapshot(make_card(), {"bars": bars, "corporate_actions": ca}, adapter="t")


def test_total_returns_account_for_splits_and_dividends(store: DataStore) -> None:
    _split_dividend_store(store)
    ret = _full(store, "toy").raw("ret")[:, 0]
    assert ret[1] == pytest.approx(0.0)
    assert ret[2] == pytest.approx(50.0 * 2 / 100.0 - 1)  # split day: no economic return
    assert ret[3] == pytest.approx(0.10)
    assert ret[4] == pytest.approx((54.0 + 1.0) / 55.0 - 1)  # dividend counted


def test_adjusted_prices_use_only_actions_up_to_the_clock(store: DataStore) -> None:
    _split_dividend_store(store)
    p = _full(store, "toy")
    # As of day 1 the split has not happened: history is unadjusted.
    assert p.view(1).prices(2)[:, 0].tolist() == [100.0, 100.0]
    # As of day 3 the split is in effect: pre-split prices are halved, later ones untouched.
    assert p.view(3).prices(4)[:, 0] == pytest.approx([50.0, 50.0, 50.0, 55.0])
    # As of day 5 the dividend also scales earlier prices by close/(close+div) = 54/55.
    f = 54.0 / 55.0
    assert p.view(5).prices(6)[:, 0] == pytest.approx(
        [50.0 * f, 50.0 * f, 50.0 * f, 55.0 * f, 54.0, 54.0]
    )
    # Raw prices are always available for filters such as "price above 5".
    assert p.view(5).prices(6, adjust=False)[:, 0].tolist() == [
        100.0,
        100.0,
        50.0,
        55.0,
        54.0,
        54.0,
    ]
    # Returns computed from as-of adjusted prices agree with the stored total returns.
    adj = p.view(5).prices(6)[:, 0]
    assert adj[1:] / adj[:-1] - 1 == pytest.approx(p.raw("ret")[1:, 0])


@pytest.mark.parametrize("seed", [1, 2])
def test_perturbation_of_later_knowledge_never_changes_earlier_views(
    store: DataStore, tmp_path, seed: int
) -> None:
    """Alter every row whose knowledge_time is after T; all views at or before T must be
    bit-identical."""
    world = planted_signal_world(seed=seed, n_assets=6, n_days=120)
    world.write(store)
    base = _full(store, "syn_planted", features=["signal"])
    t_cut = 70
    cut = from_us(int(base.decision_times[t_cut]))
    rng = np.random.default_rng(seed)
    other = DataStore(tmp_path / "perturbed")
    tables = {}
    for name, df in world.tables.items():
        noise = pl.Series(rng.uniform(0.5, 1.5, df.height))
        late = pl.col("knowledge_time") > cut
        cols = ["open", "high", "low", "close", "volume"] if name == "bars" else ["value"]
        tables[name] = (
            df.with_columns(noise.alias("_n"))
            .with_columns(
                [
                    pl.when(late).then(pl.col(c) * pl.col("_n")).otherwise(pl.col(c)).alias(c)
                    for c in cols
                ]
            )
            .drop("_n")
        )
        if name == "bars":  # keep the perturbed bars internally consistent
            tables[name] = tables[name].with_columns(
                high=pl.max_horizontal("open", "high", "low", "close"),
                low=pl.min_horizontal("open", "high", "low", "close"),
            )
    other.write_snapshot(world.card, tables, adapter="t")
    pert = _full(other, "syn_planted", features=["signal"])
    assert not np.array_equal(
        base.raw("close"), pert.raw("close")
    )  # the perturbation did something
    for t in range(t_cut + 1):
        a, b = base.view(t), pert.view(t)
        for name in (
            "open",
            "high",
            "low",
            "close",
            "volume",
            "ret",
            "adj_factor",
            "signal",
            "flagged",
        ):
            assert np.array_equal(a.window(name, 500), b.window(name, 500), equal_nan=True), (
                t,
                name,
            )
        assert np.array_equal(a.prices(500), b.prices(500), equal_nan=True)


def test_leak_feature_is_worthless_through_the_pit_api(store: DataStore) -> None:
    world = leaky_world(seed=3, n_assets=4, n_days=60)
    world.write(store)
    p = _full(store, "syn_leaky", features=["leak"])
    ret = world.arrays["ret"]
    for t in (1, 10, 58):
        seen = p.view(t).latest("leak")
        # What is knowable at t is the leak row for t-1, which encodes the return of day t:
        # already history. It never equals tomorrow's return.
        assert seen == pytest.approx(ret[t])
        assert not np.allclose(seen, ret[t + 1])
    assert np.isnan(p.view(0).latest("leak")).all()


def test_macro_revisions_appear_only_after_their_release(store: DataStore) -> None:
    world = revised_macro_world(seed=4, n_periods=24)
    world.write(store)
    first, revised, ends = world.arrays["first"], world.arrays["revised"], world.arrays["ends"]
    k = 5
    ref = from_us(int(ends[k]))

    def value_at(days_after: int) -> float | None:
        df = macro_asof(store, "syn_macro", Clock(ref + timedelta(days=days_after)), scope=ALL)
        row = df.filter(pl.col("event_time") == ref)
        return None if row.height == 0 else float(row["value"][0])

    assert value_at(29) is None  # not yet published
    assert value_at(30) == pytest.approx(first[k])
    assert value_at(89) == pytest.approx(first[k])
    assert value_at(90) == pytest.approx(revised[k])
    with pytest.raises(LockboxViolation):
        macro_asof(store, "syn_macro", Clock(FAR))


def test_feature_asof_uses_latest_period_and_its_latest_vintage(store: DataStore) -> None:
    bars = make_bars({"A": [1.0] * 12})
    rows = [
        # period 0 published day 2, revised day 6; period 4 published day 8.
        {
            "instrument_id": "A",
            "event_time": day(0),
            "item": "eps",
            "value": 1.0,
            "knowledge_time": day(2),
        },
        {
            "instrument_id": "A",
            "event_time": day(0),
            "item": "eps",
            "value": 1.5,
            "knowledge_time": day(6),
        },
        {
            "instrument_id": "A",
            "event_time": day(4),
            "item": "eps",
            "value": 2.0,
            "knowledge_time": day(8),
        },
        # a late revision of the old period must not displace the newer period
        {
            "instrument_id": "A",
            "event_time": day(0),
            "item": "eps",
            "value": 9.0,
            "knowledge_time": day(10),
        },
    ]
    store.write_snapshot(
        make_card(),
        {"bars": bars, "features": pl.DataFrame(rows, schema=schemas.FEATURES)},
        adapter="t",
    )
    p = _full(store, "toy", features=["eps"])
    seen = [p.view(t).latest("eps")[0] for t in range(12)]
    assert np.isnan(seen[:2]).all()
    assert seen[2:] == [1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0]
    with pytest.raises(SpecError, match="features not in dataset"):
        _full(store, "toy", features=["nope"])


def test_delisting_return_and_point_in_time_universe(store: DataStore) -> None:
    world = survivorship_world(seed=7, n_assets=40, n_days=300, vol=0.05, recovery=0.25)
    world.write(store)
    p = _full(store, "syn_survivorship", universes=["listed"])
    died, death_idx = world.arrays["died"], world.arrays["death_idx"]
    j = int(np.nonzero(died & (death_idx < 250))[0][0])
    d = int(death_idx[j])
    assert np.isfinite(p.raw("close")[d, j])
    assert np.isnan(p.raw("close")[d + 1 :, j]).all()
    assert p.raw("ret")[d + 1, j] == pytest.approx(0.25 - 1.0)
    assert p.raw("delist")[d + 1, j] == 1.0
    assert p.raw("delist")[:, j].sum() == 1.0
    assert p.view(d).members("listed")[j]
    assert not p.view(d + 1).members("listed")[j]
    survivor = int(np.nonzero(~died)[0][0])
    assert p.view(p.n_times - 1).members("listed")[survivor]
    with pytest.raises(SpecError, match="universe 'nope'"):
        _full(store, "syn_survivorship", universes=["nope"])


def test_exploration_scope_cannot_touch_the_holdout(store: DataStore) -> None:
    planted_signal_world(seed=1, n_assets=3, n_days=100).write(store)
    boundary = store.holdout_start("syn_planted")
    before = boundary - timedelta(days=1)
    p = load_panel(store, "syn_planted", start=day(-9000), end=before)
    assert p.scope == "exploration"
    assert from_us(int(p.times[-1])) < boundary
    for end in (boundary, boundary + timedelta(days=5), FAR):
        with pytest.raises(LockboxViolation, match="holdout"):
            load_panel(store, "syn_planted", start=day(-9000), end=end, scope=EXPLORATION)


def test_period_lookback_and_instrument_selection(store: DataStore) -> None:
    store.write_snapshot(
        make_card(),
        {
            "bars": make_bars(
                {"A": [float(i + 1) for i in range(10)], "B": [2.0] * 10, "C": [3.0] * 10}
            )
        },
        adapter="t",
    )
    p = load_panel(
        store, "toy", start=day(4), end=day(7), lookback_bars=2, instruments=["C", "A"], scope=ALL
    )
    assert p.instruments == ("A", "C")
    assert p.n_times == 6
    assert p.first_index == 2
    assert p.time_at(p.first_index) == day(4)
    assert p.raw("close")[:, 0].tolist() == [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert p.raw("ret")[0, 0] == pytest.approx(3.0 / 2.0 - 1)  # computed before slicing
    with pytest.raises(SpecError, match="not in dataset"):
        load_panel(store, "toy", start=day(0), end=day(5), instruments=["Z"], scope=ALL)
    with pytest.raises(SpecError, match="before its start"):
        load_panel(store, "toy", start=day(5), end=day(1), scope=ALL)
    with pytest.raises(SpecError, match="inside the requested period"):
        load_panel(store, "toy", start=day(50), end=day(60), scope=ALL)
    with pytest.raises(SpecError, match="longer than the bar interval"):
        load_panel(
            store, "toy", start=day(0), end=day(5), decision_delay=timedelta(days=2), scope=ALL
        )
