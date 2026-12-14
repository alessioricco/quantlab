# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Vendor adapters, tested offline: mocked HTTP for Binance, synthetic arrays for Yahoo."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
import respx

from quantlab import clock
from quantlab.data.adapters import binance, yahoo
from quantlab.data.pit import AccessScope, load_panel
from quantlab.data.store import DataStore

DAY_MS = 86_400_000
T0 = datetime(2024, 1, 1, tzinfo=UTC)


class Everything(AccessScope):
    def authorise(self, dataset: str, holdout_start: datetime, end: datetime) -> None:
        return None


def _kline(i: int, close: float) -> list:
    open_ms = int(T0.timestamp() * 1000) + i * DAY_MS
    return [
        open_ms,
        f"{close - 1:.2f}",
        f"{close + 2:.2f}",
        f"{close - 2:.2f}",
        f"{close:.2f}",
        "12.5",
        open_ms + DAY_MS - 1,
        "0",
        10,
        "0",
        "0",
        "0",
    ]


@respx.mock
def test_binance_pagination_and_dropping_the_unfinished_bar(
    store: DataStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(binance, "PAGE", 3)
    monkeypatch.setattr(binance.time, "sleep", lambda s: None)
    now = T0 + timedelta(days=4, hours=12)  # bar 4 is still open
    clock.set_clock(lambda: now)
    pages = {
        "BTCUSDT": [_kline(i, 100.0 + i) for i in range(5)],
        "ETHUSDT": [_kline(i, 50.0 + i) for i in range(1, 5)],
    }

    pages["BTCUSDT"][2][6] -= 80_000_000  # an outage: this bar's reported close is hours early

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        rows = [r for r in pages[q["symbol"]] if int(q["startTime"]) <= r[0] <= int(q["endTime"])]
        return httpx.Response(200, json=rows[: int(q["limit"])])

    route = respx.get(f"{binance.BASE_URL}/api/v3/klines").mock(side_effect=handler)
    try:
        m = binance.ingest(
            store,
            symbols=["BTCUSDT", "ETHUSDT"],
            start=T0,
            dataset_id="bn",
            cache_dir=tmp_path / "raw",
        )
    finally:
        clock.set_clock(None)
    assert route.call_count == 4  # two pages per symbol
    assert m.tables["bars"].rows == 4 + 3  # the open bar is dropped for both
    card = store.card("bn")
    assert not card.survivorship_free
    assert card.knowledge_time_assumed
    assert card.periods_per_year == 365.0
    assert "Binance" in card.licence
    assert len(card.limitations()) >= 3
    assert any("1 bars stopped before their scheduled end" in line for line in card.limitations())
    assert list((tmp_path / "raw").glob("klines-1d-*.json"))
    p = load_panel(store, "bn", start=T0, end=T0 + timedelta(days=30), scope=Everything())
    assert p.instruments == ("BTCUSDT", "ETHUSDT")
    assert p.time_at(0) == T0 + timedelta(days=1)  # event time is the bar end
    assert p.raw("close")[:, 0].tolist() == [100.0, 101.0, 102.0, 103.0]
    assert np.isnan(p.raw("close")[0, 1])  # ETH listed a day later
    assert p.view(0).latest("close")[0] == 100.0  # visible at the decision an hour after the close


@respx.mock
def test_binance_http_error_registers_nothing(store: DataStore) -> None:
    respx.get(f"{binance.BASE_URL}/api/v3/klines").mock(return_value=httpx.Response(429))
    with pytest.raises(httpx.HTTPStatusError):
        binance.ingest(store, symbols=["BTCUSDT"], start=T0)
    assert store.list_datasets() == []
    with pytest.raises(ValueError, match="unsupported interval"):
        binance.fetch_klines("BTCUSDT", "7m", T0, T0 + timedelta(days=1), client=httpx.Client())
    with pytest.raises(ValueError, match="no completed bars"):
        binance.klines_to_bars({"X": [_kline(0, 10.0)]}, now=T0)


def _yahoo_history() -> dict[str, np.ndarray]:
    """What Yahoo serves for a stock that traded 100, 100, then split 2-for-1 on day 2
    (50, 55) and paid a 1.00 dividend on day 4: pre-split prices arrive already halved."""
    return {
        "date": np.arange("2024-01-02", "2024-01-08", dtype="datetime64[D]"),
        "open": np.array([50.0, 50.0, 50.0, 55.0, 54.0, 54.0]),
        "high": np.array([50.0, 50.0, 50.0, 55.0, 54.0, 54.0]),
        "low": np.array([50.0, 50.0, 50.0, 55.0, 54.0, 54.0]),
        "close": np.array([50.0, 50.0, 50.0, 55.0, 54.0, 54.0]),
        "volume": np.array([200.0, 200.0, 100.0, 100.0, 100.0, 100.0]),
        "dividend": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        "split": np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0]),
    }


def test_yahoo_split_adjustment_is_undone_and_actions_are_recorded(store: DataStore) -> None:
    tables = yahoo.history_to_tables({"XYZ": _yahoo_history()})
    assert tables["bars"]["close"].to_list() == [
        100.0,
        100.0,
        50.0,
        55.0,
        54.0,
        54.0,
    ]  # what actually traded
    assert tables["bars"]["volume"].to_list() == [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    ca = tables["corporate_actions"].sort("ex_date")
    assert ca["kind"].to_list() == ["split", "dividend"]
    assert ca["value"].to_list() == [2.0, 1.0]
    store.write_snapshot(yahoo.make_card("yh", ["XYZ"]), tables, adapter="t")
    assert store.last_report.counts["splits_not_reconciled"] == 0
    p = load_panel(store, "yh", start=T0, end=T0 + timedelta(days=30), scope=Everything())
    ret = p.raw("ret")[:, 0]
    assert ret[2] == pytest.approx(0.0)  # the split is not a return
    assert ret[4] == pytest.approx((54.0 + 1.0) / 55.0 - 1)  # the dividend is
    assert p.view(1).prices(2)[:, 0].tolist() == [100.0, 100.0]  # no look-ahead in levels
    card = store.card("yh")
    assert not card.survivorship_free
    assert card.knowledge_time_assumed
    assert any("delisted" in line for line in card.limitations())


def test_yahoo_skips_empty_and_bad_rows() -> None:
    h = _yahoo_history()
    h["close"][1] = np.nan
    tables = yahoo.history_to_tables({"XYZ": h, "EMPTY": {k: v[:0] for k, v in h.items()}})
    assert tables["bars"].height == 5
    assert tables["bars"]["instrument_id"].unique().to_list() == ["XYZ"]
    with pytest.raises(ValueError, match="no usable price history"):
        yahoo.history_to_tables({"EMPTY": {k: v[:0] for k, v in h.items()}})


def _crypto_history() -> dict[str, np.ndarray]:
    """What Yahoo serves for BTC-USD: one bar per UTC calendar day, weekends included."""
    n = 4
    px = np.array([100.0, 101.0, 99.0, 103.0])
    return {
        "date": np.arange("2024-01-05", "2024-01-09", dtype="datetime64[D]"),  # Fri..Mon
        "open": px,
        "high": px,
        "low": px,
        "close": px,
        "volume": np.full(n, 10.0),
        "dividend": np.zeros(n),
        "split": np.zeros(n),
    }


def test_yahoo_crypto_bars_end_at_utc_midnight_and_the_open_bar_is_dropped() -> None:
    h = _crypto_history()
    # 2024-01-08 06:00 UTC: the Monday bar is still trading and must not be stored.
    now = datetime(2024, 1, 8, 6, tzinfo=UTC)
    tables = yahoo.history_to_tables({"BTC-USD": h}, crypto=True, now=now)
    bars = tables["bars"]
    assert bars.height == 3
    ends = bars["event_time"].to_list()
    assert ends[0] == datetime(2024, 1, 6, tzinfo=UTC)  # Friday's bar ends at Saturday 00:00
    assert ends[-1] == datetime(2024, 1, 8, tzinfo=UTC)  # Sunday's bar, complete at 'now'
    kt = bars["knowledge_time"].to_list()
    assert all(k - e == yahoo.KNOWLEDGE_MARGIN for k, e in zip(kt, ends, strict=True))
    assert "corporate_actions" not in tables


def test_yahoo_equity_timing_is_unchanged_by_the_crypto_mode() -> None:
    bars = yahoo.history_to_tables({"XYZ": _yahoo_history()})["bars"]
    assert bars["event_time"][0] == datetime(2024, 1, 2, yahoo.CLOSE_HOUR_UTC, tzinfo=UTC)


def test_yahoo_crypto_card_counts_every_calendar_day() -> None:
    card = yahoo.make_card("yahoo_crypto_daily", ["BTC-USD"], crypto=True)
    assert card.asset_class == "crypto"
    assert card.periods_per_year == 365.0
    assert "00:00 UTC" in card.knowledge_time_rule
    assert any("composite" in issue for issue in card.known_issues)
    assert yahoo.make_card("yh", ["SPY"]).periods_per_year == 252.0


def test_yahoo_crypto_ingest_writes_a_crypto_dataset(
    store: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        yahoo, "fetch_histories", lambda tickers, start, end=None: {"BTC-USD": _crypto_history()}
    )
    m = yahoo.ingest(
        store,
        tickers=["BTC-USD"],
        start=datetime(2024, 1, 1, tzinfo=UTC),
        dataset_id="yc",
        crypto=True,
        now=datetime(2024, 1, 9, 1, tzinfo=UTC),
    )
    assert m.tables["bars"].rows == 4
    assert store.card("yc").periods_per_year == 365.0


def test_cli_yahoo_crypto_dataset_and_refresh_keep_the_crypto_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    seen: list[dict[str, object]] = []
    real = yahoo.ingest

    def fake_ingest(store: DataStore, **kw: object) -> object:
        seen.append(kw)
        monkeypatch.setattr(
            yahoo,
            "fetch_histories",
            lambda tickers, start, end=None: {"BTC-USD": _crypto_history()},
        )
        return real(store, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(yahoo, "ingest", fake_ingest)
    runner = CliRunner()
    res = runner.invoke(app, ["data", "yahoo", "--crypto", "--tickers", "BTC-USD"])
    assert res.exit_code == 0, res.output
    assert seen[-1]["dataset_id"] == "yahoo_crypto_daily"
    assert seen[-1]["crypto"] is True
    # A refresh without the flag keeps the dataset's crypto timing.
    res = runner.invoke(app, ["data", "yahoo", "--dataset-id", "yahoo_crypto_daily"])
    assert res.exit_code == 0, res.output
    assert seen[-1]["crypto"] is True
    assert seen[-1]["tickers"] == ["BTC-USD"]
    # A refresh keeps the dataset's own history: it starts where the dataset starts, not
    # at the 2005 default (a 1971 index refreshed from 2005 lost 34 years, 2026-12-14).
    assert seen[0]["start"] == datetime(2005, 1, 1, tzinfo=UTC)  # the default, first time
    assert seen[-1]["start"] == datetime(2024, 1, 5, tzinfo=UTC)  # the stored first bar's day
    # Mixing equity tickers into it is refused.
    res = runner.invoke(
        app, ["data", "yahoo", "--dataset-id", "yahoo_crypto_daily", "--tickers", "SPY"]
    )
    assert res.exit_code != 0
    assert "add --crypto" in res.output
