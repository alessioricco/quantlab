# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Which datasets carry the same market, and the earliest holdout among them (ADR 0015).

A holdout protects information about a market, not one dataset's copy of it: BTC on
Binance and BTC on Yahoo or Coinbase tell the same story, and an excess-return index of
^IXIC carries ^IXIC's prices. A new dataset must not reopen a period locked in another.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from toydata import make_card

from quantlab.data import schemas
from quantlab.data.markets import holdout_cap, market_keys
from quantlab.data.store import DataStore

T0 = datetime(2020, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("instrument", "crypto", "keys"),
    [
        ("BTCUSDT", True, {"crypto:BTC"}),
        ("binance:BTCUSDT", True, {"crypto:BTC"}),
        ("BTC-USD", True, {"crypto:BTC"}),
        ("coinbase:BTC-USD", True, {"crypto:BTC"}),
        ("kraken:XBTUSD", True, {"crypto:BTC"}),
        ("binance:BTCUSDC", True, {"crypto:BTC"}),
        ("binance:ETHBTC", True, {"crypto:ETH", "crypto:BTC"}),  # a ratio of two markets
        ("binance:SOLBTC", True, {"crypto:SOL", "crypto:BTC"}),
        ("^IXIC", False, {"sym:^IXIC"}),
        ("yahoo:^IXIC", False, {"sym:^IXIC"}),
        ("yahoo:AAPL", False, {"sym:AAPL"}),
        ("SPY", False, {"sym:SPY"}),
    ],
)
def test_market_keys(instrument: str, crypto: bool, keys: set[str]) -> None:
    assert market_keys(instrument, crypto=crypto) == frozenset(keys)


def _bars(names: list[str], days: int) -> pl.DataFrame:
    rows = [(n, T0 + timedelta(days=i + 1)) for n in names for i in range(days)]
    return pl.DataFrame(
        {
            "instrument_id": [r[0] for r in rows],
            "event_time": [r[1] for r in rows],
            "open": [1.0] * len(rows),
            "high": [1.0] * len(rows),
            "low": [1.0] * len(rows),
            "close": [1.0] * len(rows),
            "volume": [1.0] * len(rows),
            "knowledge_time": [r[1] for r in rows],
        },
        schema=schemas.BARS,
    )


def _real(store: DataStore, dataset: str, names: list[str], days: int, asset: str) -> None:
    card = make_card(dataset, synthetic=False, asset_class=asset)
    store.write_snapshot(card, {"bars": _bars(names, days)}, adapter="t")


def test_the_earliest_boundary_of_the_same_market_wins(store: DataStore) -> None:
    _real(store, "binance_spot_1d", ["BTCUSDT", "ETHUSDT"], 1000, "crypto")  # rule: day 800
    _real(store, "yahoo_crypto_daily", ["BTC-USD"], 500, "crypto")  # rule: day 400
    _real(store, "yahoo_index_daily", ["^IXIC"], 100, "equities/ETFs")
    cap = holdout_cap(store, ["binance:BTCUSDT"], crypto=True, exclude="fd_binance_1d")
    assert cap is not None
    when, why = cap
    assert when == store.holdout_start("yahoo_crypto_daily")
    assert "yahoo_crypto_daily" in why
    assert "BTC-USD" in why
    # ETH alone is locked only in binance_spot_1d.
    eth = holdout_cap(store, ["binance:ETHUSDT"], crypto=True, exclude="fd_binance_1d")
    assert eth is not None
    assert eth[0] == store.holdout_start("binance_spot_1d")


def test_a_derived_dataset_counts_for_its_market(store: DataStore) -> None:
    _real(store, "yahoo_index_daily", ["^IXIC"], 1000, "equities/ETFs")
    _real(store, "nasdaq_excess_daily", ["^IXIC"], 600, "equities/ETFs")  # earlier boundary
    cap = holdout_cap(store, ["yahoo:^IXIC"], crypto=False, exclude="fd_yahoo_1d")
    assert cap is not None
    assert cap[0] == store.holdout_start("nasdaq_excess_daily")


def test_unrelated_synthetic_and_own_datasets_do_not_cap(store: DataStore) -> None:
    store.write_snapshot(make_card("syn"), {"bars": _bars(["BTCUSDT"], 100)}, adapter="t")
    _real(store, "yahoo_index_daily", ["^IXIC"], 100, "equities/ETFs")
    _real(store, "fd_binance_1d", ["binance:BTCUSDT"], 100, "crypto")
    assert holdout_cap(store, ["binance:BTCUSDT"], crypto=True, exclude="fd_binance_1d") is None
    # An equity symbol never matches a crypto base of the same letters.
    _real(store, "yahoo_daily", ["SOL"], 100, "equities/ETFs")
    assert holdout_cap(store, ["binance:SOLUSDT"], crypto=True, exclude="x") is None
