# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The FinancialData adapter, tested offline on synthetic warehouses (ADR 0015).

Most tests feed the adapter through a fake warehouse, so they run where FinancialData is
not installed (CI). The tests marked ``needs_fdata`` build a synthetic warehouse folder in
FinancialData's layout and read it through the real ``fdata`` package; they are skipped
when it is not installed. No test touches a real warehouse or the network.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from quantlab.data.adapters import fdata as fd
from quantlab.data.card import DataCard
from quantlab.data.pit import AccessScope, load_panel
from quantlab.data.store import DataStore

T0 = datetime(2024, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
NOW = T0 + timedelta(days=400)

needs_fdata = pytest.mark.skipif(
    not fd.fdata_installed(), reason="FinancialData (extra 'fdata') is not installed"
)


class Everything(AccessScope):
    def authorise(self, dataset: str, holdout_start: datetime, end: datetime) -> None:
        return None


def _bars(
    n: int,
    *,
    start: datetime = T0,
    step: timedelta = DAY,
    open_offset: timedelta = timedelta(0),
    base: float = 100.0,
) -> pl.DataFrame:
    """Bars as FinancialData's ``read_bars`` returns them (here as polars)."""
    opens = [start + open_offset + i * step for i in range(n)]
    closes = [base + i for i in range(n)]
    return pl.DataFrame(
        {
            "open_time": opens,
            "close_time": [t + step for t in opens],
            "open": [c - 0.5 for c in closes],
            "high": [c + 2.0 for c in closes],
            "low": [c - 2.0 for c in closes],
            "close": closes,
            "volume": [10.0] * n,
            "revision": [0] * n,
        },
        schema=fd.FD_SCHEMA,
    )


def _info(
    *, checks: list[dict] | None = None, listed: str = "enabled", sha: str = "c0ffee" * 10 + "abcd"
) -> dict:
    """What fdata.access.series_info returns, reduced to what the adapter reads."""
    return {
        "checks": checks or [],
        "notes": [],
        "status": {"in_datasets_csv": listed, "last_sync": "2026-12-21T05:30", "behind": 0},
        "provenance": {"content_sha256": sha, "fdata_version": "0.0.1"},
    }


class FakeWarehouse:
    """Stands in for :class:`fd.Warehouse`: same interface, no files, no fdata."""

    def __init__(
        self,
        series: dict[str, pl.DataFrame],
        infos: dict[str, dict] | None = None,
        events: dict[str, pl.DataFrame] | None = None,
    ) -> None:
        self.series = series
        self.infos = infos or {}
        self.events = events or {}
        self.reads: list[str] = []

    def read(self, ref: fd.SeriesRef) -> fd.FdSeries:
        self.reads.append(ref.label)
        if ref.label not in self.series:
            raise fd.FdataError(fd.missing_message(ref))
        events = self.events.get(ref.label, pl.DataFrame(schema=fd.EVENTS_SCHEMA))
        return fd.FdSeries(self.series[ref.label], self.infos.get(ref.label, _info()), events)

    def provenance(self) -> dict[str, object]:
        return {"commit": "0123abcd", "dirty": False, "version": "0.0.1"}


# ----------------------------------------------------------------- naming and refusal


def test_series_reference_parses_and_names_its_instrument() -> None:
    ref = fd.SeriesRef.parse("binance:BTCUSDT:1d")
    assert (ref.source, ref.symbol, ref.tf) == ("binance", "BTCUSDT", "1d")
    assert ref.instrument_id == "binance:BTCUSDT"  # the source stays in the instrument
    assert ref.label == "binance:BTCUSDT:1d"
    assert fd.SeriesRef.parse("yahoo:^GSPC:1d").instrument_id == "yahoo:^GSPC"
    assert fd.SeriesRef.parse("yahoo:EURUSD=X:1d").symbol == "EURUSD=X"
    for bad in (
        "binance:BTCUSDT",
        "BTCUSDT",
        "Binance:BTCUSDT:1d",
        "binance::1d",
        "x:Y:1d",
        "binance:BTCUSDT:1d binance:ETHUSDT:1d",  # two series in one argument
    ):
        with pytest.raises(fd.FdataError):
            fd.SeriesRef.parse(bad)


def test_the_same_market_on_two_exchanges_is_two_instruments(store: DataStore) -> None:
    wh = FakeWarehouse({"binance:BTCUSDT:1d": _bars(5), "coinbase:BTC-USD:1d": _bars(5)})
    refs = [fd.SeriesRef.parse("binance:BTCUSDT:1d"), fd.SeriesRef.parse("coinbase:BTC-USD:1d")]
    fd.ingest(store, series=refs, warehouse=wh, dataset_id="fd_btc", now=NOW)
    assert store.instruments("fd_btc") == ["binance:BTCUSDT", "coinbase:BTC-USD"]


def test_a_missing_series_fails_and_says_how_to_get_it(store: DataStore) -> None:
    wh = FakeWarehouse({})
    with pytest.raises(fd.FdataError) as exc:
        fd.ingest(store, series=[fd.SeriesRef.parse("binance:DOGEUSDT:1d")], warehouse=wh, now=NOW)
    assert "ask the owner to add binance:DOGEUSDT:1d to FinancialData's datasets.csv" in str(
        exc.value
    )
    assert store.list_datasets() == []


def test_an_empty_series_is_refused(store: DataStore) -> None:
    wh = FakeWarehouse({"binance:BTCUSDT:1d": _bars(0)})
    with pytest.raises(fd.FdataError, match="no bars"):
        fd.ingest(store, series=[fd.SeriesRef.parse("binance:BTCUSDT:1d")], warehouse=wh, now=NOW)


def test_one_dataset_has_one_timeframe_and_one_kind_of_market(store: DataStore) -> None:
    wh = FakeWarehouse(
        {
            "binance:BTCUSDT:1d": _bars(5),
            "binance:BTCUSDT:1h": _bars(5, step=timedelta(hours=1)),
            "yahoo:^GSPC:1d": _bars(5),
        }
    )
    p = fd.SeriesRef.parse
    with pytest.raises(fd.FdataError, match="one timeframe"):
        fd.ingest(store, series=[p("binance:BTCUSDT:1d"), p("binance:BTCUSDT:1h")], warehouse=wh)
    with pytest.raises(fd.FdataError, match="crypto and Yahoo"):
        fd.ingest(store, series=[p("binance:BTCUSDT:1d"), p("yahoo:^GSPC:1d")], warehouse=wh)
    with pytest.raises(fd.FdataError, match="timeframe"):
        fd.ingest(store, series=[p("yahoo:^GSPC:1h")], warehouse=wh)
    assert wh.reads == []  # refused before reading anything


def test_default_dataset_id_names_source_and_timeframe() -> None:
    p = fd.SeriesRef.parse
    assert fd.default_dataset_id([p("binance:BTCUSDT:1d"), p("binance:ETHUSDT:1d")]) == (
        "fd_binance_1d"
    )
    assert fd.default_dataset_id([p("yahoo:^GSPC:1d")]) == "fd_yahoo_1d"
    with pytest.raises(fd.FdataError, match="--dataset-id"):
        fd.default_dataset_id([p("binance:BTCUSDT:1d"), p("coinbase:BTC-USD:1d")])


def _events(rows: list[tuple[str, datetime, float, float]]) -> pl.DataFrame:
    """FinancialData's events as ``read_events`` gives them: (kind, ex_time, ratio, amount)."""
    nan = float("nan")
    return pl.DataFrame(
        {
            "kind": [r[0] for r in rows],
            "ex_time": [r[1] for r in rows],
            "ratio": [r[2] if r[0] == "split" else nan for r in rows],
            "amount": [r[3] if r[0] == "dividend" else nan for r in rows],
        },
        schema=fd.EVENTS_SCHEMA,
    )


OPEN = timedelta(hours=14, minutes=30)  # a US session's open in UTC (winter)


def test_splits_and_dividends_become_corporate_actions_on_their_ex_date_bar(
    store: DataStore,
) -> None:
    """FinancialData stamps an event at its ex-date session's open, the same instant the
    previous bar closes; the action belongs to the bar that opens then, and is known from
    then on. Values are as paid then (a 4:1 split is 4, a dividend its cash amount)."""
    closes = [100.0, 101.0, 102.0, 25.75, 26.0, 26.5, 27.0]
    bars = _bars(7, open_offset=OPEN).with_columns(
        close=pl.Series(closes),
        open=pl.Series(closes),
        high=pl.Series([c + 1 for c in closes]),
        low=pl.Series([c - 1 for c in closes]),
    )
    split_at, div_at = T0 + 3 * DAY + OPEN, T0 + 5 * DAY + OPEN
    events = _events(
        [
            ("split", split_at, 4.0, 0.0),
            ("dividend", div_at, 0.0, 0.205),
            ("dividend", T0 + 30 * DAY + OPEN, 0.0, 0.21),  # after the last bar
        ]
    )
    wh = FakeWarehouse({"yahoo:AAPL:1d": bars}, events={"yahoo:AAPL:1d": events})
    m = fd.ingest(store, series=[fd.SeriesRef.parse("yahoo:AAPL:1d")], warehouse=wh, now=NOW)
    ca = store._scan("fd_yahoo_1d", None, "corporate_actions").collect().sort("ex_date")
    assert ca["kind"].to_list() == ["split", "dividend"]
    assert ca["value"].to_list() == [4.0, 0.205]
    assert ca["ex_date"].to_list() == [split_at + DAY, div_at + DAY]  # the ex bar's close_time
    assert ca["knowledge_time"].to_list() == [split_at, div_at]  # known from the ex-date on
    assert ca["instrument_id"].unique().to_list() == ["yahoo:AAPL"]
    assert store.last_report.counts["splits_not_reconciled"] == 0
    assert m.source_params["series"][0]["events"] == {"splits": 1, "dividends": 2, "used": 2}
    card = store.card("fd_yahoo_1d")
    assert "corporate actions" in card.adjustment
    assert any("1 events after the last bar" in i for i in card.known_issues)
    p = load_panel(store, "fd_yahoo_1d", start=T0, end=T0 + 20 * DAY, scope=Everything())
    ret = p.raw("ret")[:, 0]
    assert ret[3] == pytest.approx(25.75 * 4 / 102.0 - 1)  # the split is not a crash
    assert ret[5] == pytest.approx((26.5 + 0.205) / 26.0 - 1)  # the dividend is a return


def test_a_series_without_events_has_no_corporate_actions(store: DataStore) -> None:
    wh = FakeWarehouse({"yahoo:^GSPC:1d": _bars(5), "binance:BTCUSDT:1d": _bars(5)})
    fd.ingest(store, series=[fd.SeriesRef.parse("yahoo:^GSPC:1d")], warehouse=wh, now=NOW)
    fd.ingest(store, series=[fd.SeriesRef.parse("binance:BTCUSDT:1d")], warehouse=wh, now=NOW)
    assert not store.has_table("fd_yahoo_1d", None, "corporate_actions")
    assert not store.has_table("fd_binance_1d", None, "corporate_actions")


def test_an_event_not_yet_reached_at_now_is_left_out(store: DataStore) -> None:
    bars = _bars(10, open_offset=OPEN)
    ex = T0 + 4 * DAY + OPEN
    wh = FakeWarehouse(
        {"yahoo:MSFT:1d": bars}, events={"yahoo:MSFT:1d": _events([("dividend", ex, 0, 0.8)])}
    )
    now = T0 + 3 * DAY  # bars up to the third have closed; the dividend's ex-date is later
    fd.ingest(store, series=[fd.SeriesRef.parse("yahoo:MSFT:1d")], warehouse=wh, now=now)
    assert not store.has_table("fd_yahoo_1d", None, "corporate_actions")


# ----------------------------------------------------------------------- timing


def test_event_time_is_the_bar_close_and_knowledge_follows_by_the_declared_margin(
    store: DataStore,
) -> None:
    wh = FakeWarehouse({"binance:BTCUSDT:1d": _bars(10)})
    fd.ingest(store, series=[fd.SeriesRef.parse("binance:BTCUSDT:1d")], warehouse=wh, now=NOW)
    bars = store._scan("fd_binance_1d", None, "bars").collect()
    assert bars["event_time"][0] == T0 + DAY  # FinancialData's close_time
    assert (bars["knowledge_time"] - bars["event_time"]).unique().to_list() == [
        timedelta(minutes=1)
    ]
    assert {"crypto": timedelta(minutes=1), "yahoo": timedelta(minutes=15)} == fd.KNOWLEDGE_MARGIN
    card = store.card("fd_binance_1d")
    assert "close_time" in card.knowledge_time_rule
    assert "one minute" in card.knowledge_time_rule
    assert card.knowledge_time_assumed
    assert card.periods_per_year == 365.0
    assert "binance:BTCUSDT" in card.description  # the mapping is stated


def test_yahoo_bars_keep_financialdatas_conservative_stamp(store: DataStore) -> None:
    """FinancialData stamps a US session's daily bar at the open, and closes it a day
    later: a bar is known 15 minutes after that, never before the real close."""
    session_open = timedelta(hours=14, minutes=30)
    wh = FakeWarehouse({"yahoo:^GSPC:1d": _bars(5, open_offset=session_open)})
    fd.ingest(store, series=[fd.SeriesRef.parse("yahoo:^GSPC:1d")], warehouse=wh, now=NOW)
    bars = store._scan("fd_yahoo_1d", None, "bars").collect()
    assert bars["event_time"][0] == T0 + session_open + DAY
    assert bars["knowledge_time"][0] == T0 + session_open + DAY + timedelta(minutes=15)
    card = store.card("fd_yahoo_1d")
    assert card.periods_per_year == 252.0
    assert "15 minutes" in card.knowledge_time_rule


def test_a_bar_not_closed_at_now_is_dropped(store: DataStore) -> None:
    wh = FakeWarehouse({"binance:BTCUSDT:1d": _bars(10)})
    now = T0 + timedelta(days=7, hours=12)  # bars closing on days 8, 9 and 10 have not closed
    fd.ingest(store, series=[fd.SeriesRef.parse("binance:BTCUSDT:1d")], warehouse=wh, now=now)
    m = store.manifest("fd_binance_1d")
    assert m.tables["bars"].rows == 7
    assert any("3 bars" in i for i in store.card("fd_binance_1d").known_issues)


def test_bars_are_read_through_the_point_in_time_api_without_look_ahead(
    store: DataStore,
) -> None:
    wh = FakeWarehouse({"binance:BTCUSDT:1d": _bars(30)})
    fd.ingest(store, series=[fd.SeriesRef.parse("binance:BTCUSDT:1d")], warehouse=wh, now=NOW)
    p = load_panel(store, "fd_binance_1d", start=T0, end=T0 + 40 * DAY, scope=Everything())
    assert p.instruments == ("binance:BTCUSDT",)
    assert p.time_at(0) == T0 + DAY
    assert p.view(3).latest("close")[0] == 103.0  # the fourth close, nothing later


# ------------------------------------------------------------ inconsistent bars


def test_inconsistent_bars_are_refused_and_listed_unless_excluded(store: DataStore) -> None:
    bad = _bars(6).with_columns(
        high=pl.when(pl.int_range(pl.len()) == 2).then(50.0).otherwise(pl.col("high"))
    )
    wh = FakeWarehouse({"yahoo:EURUSD=X:1d": bad})
    ref = fd.SeriesRef.parse("yahoo:EURUSD=X:1d")
    with pytest.raises(fd.FdataError) as exc:
        fd.ingest(store, series=[ref], warehouse=wh, now=NOW)
    msg = str(exc.value)
    assert "yahoo:EURUSD=X:1d" in msg
    assert "2024-01-04" in msg  # the bar's close_time is listed
    assert "report" in msg  # to the owner, not fixed here
    assert "--exclude-inconsistent" in msg
    fd.ingest(store, series=[ref], warehouse=wh, now=NOW, exclude_inconsistent=True)
    assert store.manifest("fd_yahoo_1d").tables["bars"].rows == 5
    issues = store.card("fd_yahoo_1d").known_issues
    assert any("excluded" in i and "2024-01-04" in i for i in issues)
    # Values are never changed: the remaining bars are exactly FinancialData's.
    got = store._scan("fd_yahoo_1d", None, "bars").collect()
    assert got["high"].to_list() == [h for i, h in enumerate(bad["high"].to_list()) if i != 2]


# ------------------------------------------------------------ provenance, record


def test_manifest_records_what_the_snapshot_was_built_from(store: DataStore) -> None:
    wh = FakeWarehouse(
        {"binance:BTCUSDT:1d": _bars(10), "binance:ETHUSDT:1d": _bars(4, start=T0 + 3 * DAY)}
    )
    refs = [fd.SeriesRef.parse("binance:ETHUSDT:1d"), fd.SeriesRef.parse("binance:BTCUSDT:1d")]
    m = fd.ingest(store, series=refs, warehouse=wh, now=NOW)
    sp = m.source_params
    assert m.adapter == "fdata-v1"
    assert sp["financialdata"] == {"commit": "0123abcd", "dirty": False, "version": "0.0.1"}
    assert [s["series"] for s in sp["series"]] == ["binance:BTCUSDT:1d", "binance:ETHUSDT:1d"]
    btc = sp["series"][0]
    assert btc["instrument_id"] == "binance:BTCUSDT"
    assert btc["bars"] == 10
    assert btc["first_close_time"] == (T0 + DAY).isoformat()
    assert btc["last_close_time"] == (T0 + 10 * DAY).isoformat()
    assert btc["revised_bars"] == 0
    assert btc["content_sha256"] == "c0ffee" * 10 + "abcd"  # FinancialData's, per series
    assert btc["in_datasets_csv"] == "enabled"
    assert sp["knowledge_margin_minutes"] == 1


def test_failed_checks_and_a_disabled_series_reach_the_card(store: DataStore) -> None:
    checks = [
        {"check": "ohlc", "severity": "error", "status": "ok", "count": 0, "detail": ""},
        {"check": "gaps", "severity": "warning", "status": "found", "count": 2,
         "detail": "2 missing days", "examples": ["2024-01-03"]},
        {"check": "staleness", "severity": "warning", "status": "not_run", "count": 0,
         "detail": "weekly bars", "examples": []},
    ]  # fmt: skip
    wh = FakeWarehouse(
        {"binance:BTCUSDT:1d": _bars(5)},
        {"binance:BTCUSDT:1d": _info(checks=checks, listed="disabled")},
    )
    fd.ingest(store, series=[fd.SeriesRef.parse("binance:BTCUSDT:1d")], warehouse=wh, now=NOW)
    issues = store.card("fd_binance_1d").known_issues
    assert any("gaps" in i and "found" in i and "2 missing days" in i for i in issues)
    assert any("staleness" in i and "not_run" in i for i in issues)
    assert not any("'ohlc'" in i for i in issues)
    assert any("disabled in FinancialData's datasets.csv" in i for i in issues)


def test_holdout_is_fixed_on_first_ingest_and_never_moved_by_a_refresh(store: DataStore) -> None:
    ref = fd.SeriesRef.parse("binance:BTCUSDT:1d")
    fd.ingest(store, series=[ref], warehouse=FakeWarehouse({ref.label: _bars(300)}), now=NOW)
    lockbox = (store.root / "fd_binance_1d" / "lockbox.json").read_bytes()
    first = store.latest_snapshot("fd_binance_1d")
    fd.ingest(store, series=[ref], warehouse=FakeWarehouse({ref.label: _bars(390)}), now=NOW)
    assert (store.root / "fd_binance_1d" / "lockbox.json").read_bytes() == lockbox
    assert store.latest_snapshot("fd_binance_1d") != first
    assert first in store.snapshots("fd_binance_1d")  # the old snapshot is kept


def test_the_same_warehouse_content_gives_the_same_snapshot(store: DataStore) -> None:
    ref = fd.SeriesRef.parse("binance:BTCUSDT:1d")
    a = fd.ingest(store, series=[ref], warehouse=FakeWarehouse({ref.label: _bars(50)}), now=NOW)
    b = fd.ingest(store, series=[ref], warehouse=FakeWarehouse({ref.label: _bars(50)}), now=NOW)
    assert a.snapshot_id == b.snapshot_id


def test_recorded_series_are_what_a_refresh_reads_again(store: DataStore) -> None:
    refs = [fd.SeriesRef.parse("binance:BTCUSDT:1d"), fd.SeriesRef.parse("binance:ETHUSDT:1d")]
    wh = FakeWarehouse({r.label: _bars(5) for r in refs})
    fd.ingest(store, series=refs, warehouse=wh, now=NOW)
    assert fd.recorded_series(store, "fd_binance_1d") == refs
    assert fd.recorded_series(store, "nope") == []


def test_existing_datasets_are_left_alone(store: DataStore) -> None:
    """An fdata dataset gets its own id; it never writes into another adapter's dataset."""
    old = _legacy_card()
    ref = fd.SeriesRef.parse("binance:BTCUSDT:1d")
    store.write_snapshot(old, {"bars": _quantlab_bars()}, adapter="binance-klines-v1")
    snapshot = store.latest_snapshot("binance_spot_1d")
    lockbox = (store.root / "binance_spot_1d" / "lockbox.json").read_bytes()
    with pytest.raises(fd.FdataError, match="binance_spot_1d"):
        fd.ingest(
            store,
            series=[ref],
            warehouse=FakeWarehouse({ref.label: _bars(5)}),
            dataset_id="binance_spot_1d",
            now=NOW,
        )
    assert store.snapshots("binance_spot_1d") == [snapshot]
    assert (store.root / "binance_spot_1d" / "lockbox.json").read_bytes() == lockbox


def _legacy_card() -> DataCard:
    """The card of a dataset quantlab's retired Binance downloader built."""
    return DataCard(
        dataset_id="binance_spot_1d",
        description="Binance spot 1d bars for BTCUSDT.",
        source="Binance public market-data API",
        licence="Binance terms",
        asset_class="crypto",
        frequency="1d",
        periods_per_year=365.0,
        knowledge_time_rule="bar close plus one minute",
        knowledge_time_assumed=True,
        survivorship_free=False,
    )


def _quantlab_bars() -> pl.DataFrame:
    from quantlab.data import schemas

    t = [T0 + (i + 1) * DAY for i in range(5)]
    return pl.DataFrame(
        {
            "instrument_id": ["BTCUSDT"] * 5,
            "event_time": t,
            "open": [1.0] * 5,
            "high": [2.0] * 5,
            "low": [0.5] * 5,
            "close": [1.5] * 5,
            "volume": [1.0] * 5,
            "knowledge_time": [x + timedelta(minutes=1) for x in t],
        },
        schema=schemas.BARS,
    )


# --------------------------------------------------------------------------- CLI


@pytest.mark.parametrize("value", ["", "   "])
def test_an_empty_warehouse_setting_means_not_set(
    value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A machine that does not read the warehouse (development on the Mac, with the data
    # on the server) leaves FD_DATA_ROOT= empty; that must not become the current folder.
    from typer.testing import CliRunner

    from quantlab.config import Settings
    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FD_DATA_ROOT", value)
    monkeypatch.chdir(tmp_path)
    assert Settings().fd_data_root is None
    res = CliRunner().invoke(app, ["data", "fdata", "binance:BTCUSDT:1d"])
    assert res.exit_code != 0
    assert "FD_DATA_ROOT is not set" in res.output


def test_cli_ingests_refreshes_and_explains_a_missing_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FD_DATA_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    runner = CliRunner()
    res = runner.invoke(app, ["data", "fdata", "binance:BTCUSDT:1d"])
    assert res.exit_code != 0
    assert "FD_DATA_ROOT" in res.output

    wh = FakeWarehouse({"binance:BTCUSDT:1d": _bars(20), "binance:ETHUSDT:1d": _bars(20)})
    opened: list[Path] = []

    def fake_open(root: Path) -> FakeWarehouse:
        opened.append(root)
        return wh

    monkeypatch.setattr(fd, "open_warehouse", fake_open)
    monkeypatch.setenv("FD_DATA_ROOT", str(tmp_path / "warehouse"))
    res = runner.invoke(app, ["data", "fdata", "binance:BTCUSDT:1d", "binance:ETHUSDT:1d"])
    assert res.exit_code == 0, res.output
    assert "fd_binance_1d" in res.output
    assert "holdout starts" in res.output
    assert opened == [tmp_path / "warehouse"]
    # A refresh without series reads the dataset's recorded series again.
    wh.reads.clear()
    res = runner.invoke(app, ["data", "fdata", "--dataset-id", "fd_binance_1d"])
    assert res.exit_code == 0, res.output
    assert wh.reads == ["binance:BTCUSDT:1d", "binance:ETHUSDT:1d"]
    res = runner.invoke(app, ["data", "fdata", "--dataset-id", "fd_new"])
    assert res.exit_code != 0
    assert "give the series" in res.output
    res = runner.invoke(app, ["data", "fdata", "binance:DOGEUSDT:1d"])
    assert res.exit_code != 0
    assert "datasets.csv" in res.output


# --------------------------------------------- the real fdata on a synthetic warehouse


def _write_series(
    root: Path,
    source: str,
    symbol: str,
    tf: str,
    bars: pl.DataFrame,
    events: pl.DataFrame | None = None,
) -> Path:
    """A series folder in FinancialData's layout, written by the test (never by quantlab)."""
    sdir = root / "series" / f"source={source}" / f"symbol={symbol}" / f"tf={tf}"
    out = (
        bars.with_columns(
            pl.col("open_time", "close_time").dt.cast_time_unit("ns"),
            captured_at=pl.col("close_time").dt.cast_time_unit("ns") + pl.duration(hours=1),
            revision=pl.col("revision").cast(pl.Int32),
        )
        .select(
            "open_time", "close_time", "open", "high", "low", "close", "volume",
            "captured_at", "revision",
        )
    )  # fmt: skip
    for year, part in out.group_by(pl.col("open_time").dt.year()):
        d = sdir / "bars" / f"year={year[0]}"
        d.mkdir(parents=True, exist_ok=True)
        part.sort("open_time").write_parquet(d / "part-0000abcd.parquet")
    if events is not None:  # events.parquet in FinancialData's columns (fdata.events.SCHEMA)
        events.select(
            "kind",
            pl.col("ex_time").dt.cast_time_unit("ns"),
            numerator=pl.col("ratio"),
            denominator=pl.lit(1.0),
            ratio="ratio",
            amount="amount",
            captured_at=pl.col("ex_time").dt.cast_time_unit("ns"),
        ).write_parquet(sdir / "events.parquet")
    (sdir / "state.json").write_text(json.dumps({"symbol": symbol}))
    (sdir / "descriptor.md").write_text(f"# {source} {symbol} {tf}\n\n## Checks\n")
    return sdir


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    } | {str(p.relative_to(root)) + "/": "" for p in root.rglob("*") if p.is_dir()}


@needs_fdata
def test_real_fdata_reads_a_synthetic_warehouse_and_never_writes_in_it(
    tmp_path: Path, store: DataStore
) -> None:
    root = tmp_path / "warehouse"
    _write_series(root, "binance", "BTCUSDT", "1d", _bars(400, start=T0 - 10 * DAY))
    _write_series(root, "yahoo", "^GSPC", "1d", _bars(30, open_offset=timedelta(hours=14.5)))
    split_bars = _bars(6, open_offset=OPEN).with_columns(
        open=pl.Series([100.0, 100, 25, 25, 25, 25]),
        close=pl.Series([100.0, 100, 25, 25, 25, 25]),
        high=pl.Series([101.0, 101, 26, 26, 26, 26]),
        low=pl.Series([99.0, 99, 24, 24, 24, 24]),
    )
    _write_series(
        root,
        "yahoo",
        "AAPL",
        "1d",
        split_bars,
        _events([("split", T0 + 2 * DAY + OPEN, 4.0, 0.0)]),
    )
    before = _tree_digest(root)
    wh = fd.open_warehouse(root)
    assert fd.SeriesRef.parse("binance:BTCUSDT:1d") in wh.available()
    m = fd.ingest(store, series=[fd.SeriesRef.parse("binance:BTCUSDT:1d")], warehouse=wh)
    assert m.tables["bars"].rows == 400
    assert len(m.source_params["series"][0]["content_sha256"]) == 64
    assert set(m.source_params["financialdata"]) == {"commit", "dirty", "version"}
    fd.ingest(store, series=[fd.SeriesRef.parse("yahoo:^GSPC:1d")], warehouse=wh)
    assert not store.has_table("fd_yahoo_1d", None, "corporate_actions")
    fd.ingest(
        store, series=[fd.SeriesRef.parse("yahoo:AAPL:1d")], warehouse=wh, dataset_id="fd_aapl"
    )
    ca = store._scan("fd_aapl", None, "corporate_actions").collect()
    assert ca["value"].to_list() == [4.0]
    assert ca["ex_date"].to_list() == [T0 + 3 * DAY + OPEN]
    assert store.last_report.counts["splits_not_reconciled"] == 0
    with pytest.raises(fd.FdataError, match=r"datasets\.csv"):
        wh.read(fd.SeriesRef.parse("binance:DOGEUSDT:1d"))
    assert _tree_digest(root) == before  # read-only: nothing created, changed or removed


@needs_fdata
def test_real_fdata_bars_match_what_the_fake_warehouse_gives(tmp_path: Path) -> None:
    """The fake used above returns what the real reader returns for the same folder."""
    root = tmp_path / "warehouse"
    bars = _bars(40, start=datetime(2023, 12, 10, tzinfo=UTC))
    _write_series(root, "binance", "BTCUSDT", "1d", bars)
    got = fd.open_warehouse(root).read(fd.SeriesRef.parse("binance:BTCUSDT:1d")).bars
    assert got.schema == fd.FD_SCHEMA
    assert got.equals(bars)


def test_a_new_dataset_does_not_reopen_a_period_locked_for_the_same_market(
    store: DataStore,
) -> None:
    """binance_spot_1d already locks BTC; an fdata BTC dataset starts its holdout no later,
    and says why. ETH, not locked anywhere else, keeps the rule's own boundary."""
    old = _legacy_card()
    t = [T0 + (i + 1) * DAY for i in range(200)]
    old_bars = (
        _quantlab_bars()
        .clear()
        .vstack(
            pl.DataFrame(
                {
                    "instrument_id": ["BTCUSDT"] * 200,
                    "event_time": t,
                    "open": [1.0] * 200,
                    "high": [2.0] * 200,
                    "low": [0.5] * 200,
                    "close": [1.5] * 200,
                    "volume": [1.0] * 200,
                    "knowledge_time": [x + timedelta(minutes=1) for x in t],
                },
                schema=_quantlab_bars().schema,
            )
        )
    )
    store.write_snapshot(old, {"bars": old_bars}, adapter="binance-klines-v1")
    locked = store.holdout_start("binance_spot_1d")
    btc = fd.SeriesRef.parse("binance:BTCUSDT:1d")
    m = fd.ingest(store, series=[btc], warehouse=FakeWarehouse({btc.label: _bars(400)}), now=NOW)
    assert store.holdout_start("fd_binance_1d") == locked  # the rule alone would be later
    assert m.source_params["holdout_cap"]["not_after"] == locked.isoformat()
    assert "binance_spot_1d" in m.source_params["holdout_cap"]["reason"]
    assert any(
        "binance_spot_1d" in i and "holdout" in i for i in store.card("fd_binance_1d").known_issues
    )
    eth = fd.SeriesRef.parse("binance:ETHUSDT:1d")
    m = fd.ingest(
        store,
        series=[eth],
        warehouse=FakeWarehouse({eth.label: _bars(400)}),
        dataset_id="fd_eth",
        now=NOW,
    )
    assert m.source_params["holdout_cap"] is None
    assert store.holdout_start("fd_eth") > locked


def test_an_old_financialdata_checkout_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkout without fdata.access (before FinancialData a7c6b3a) cannot give checks,
    status or a content hash: refused with what to do, not a crash later."""
    (tmp_path / "series").mkdir()
    monkeypatch.setattr(fd, "fdata_installed", lambda: True)
    monkeypatch.setattr(fd, "_capabilities", lambda: None)
    with pytest.raises(fd.FdataError, match="too old"):
        fd.open_warehouse(tmp_path)
    monkeypatch.setattr(fd, "_capabilities", lambda: {"offers": ["bars", "events"]})
    with pytest.raises(fd.FdataError, match="series_info"):
        fd.open_warehouse(tmp_path)
