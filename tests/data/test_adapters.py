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
