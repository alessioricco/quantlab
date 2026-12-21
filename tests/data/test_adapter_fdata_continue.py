# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Continuing an existing dataset from FinancialData in its original form (ADR 0015,
option A, owner's decision of 2026-12-21).

Hypotheses are frozen on a dataset by name (``binance_spot_1d``, ``yahoo_index_daily``),
and their live forecasts read its latest snapshot. When quantlab's own downloaders were
retired, those datasets are refreshed from the warehouse instead, keeping their instrument
names and timing rules. Every continuation is checked against the previous snapshot: the
history it already holds must be identical in the warehouse, or nothing is written.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from quantlab.data import schemas
from quantlab.data.adapters import fdata as fd
from quantlab.data.card import DataCard
from quantlab.data.store import DataStore

T0 = datetime(2024, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
NOW = T0 + timedelta(days=400)
OPEN = timedelta(hours=14, minutes=30)


def _fd(n: int, *, offset: timedelta = timedelta(0), base: float = 100.0) -> pl.DataFrame:
    opens = [T0 + offset + i * DAY for i in range(n)]
    closes = [base + i for i in range(n)]
    return pl.DataFrame(
        {
            "open_time": opens,
            "close_time": [t + DAY for t in opens],
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": [10.0] * n,
            "revision": [0] * n,
        },
        schema=fd.FD_SCHEMA,
    )


class Warehouse:
    def __init__(
        self, series: dict[str, pl.DataFrame], events: dict[str, pl.DataFrame] | None = None
    ):
        self.series = series
        self.events = events or {}
        self.listed: dict[str, str] = {}

    def read(self, ref: fd.SeriesRef) -> fd.FdSeries:
        if ref.label not in self.series:
            raise fd.FdataError(fd.missing_message(ref))
        ev = self.events.get(ref.label, pl.DataFrame(schema=fd.EVENTS_SCHEMA))
        info = {
            "checks": [],
            "notes": [],
            "status": {"in_datasets_csv": self.listed.get(ref.label, "enabled")},
            "provenance": {"content_sha256": "ab" * 32},
        }
        return fd.FdSeries(self.series[ref.label], info, ev)

    def provenance(self) -> dict[str, object]:
        return {"commit": "feedbeef", "dirty": False}


def _binance_card(dataset: str = "binance_spot_1d") -> DataCard:
    return DataCard(
        dataset_id=dataset,
        description="Binance spot 1d bars for BTCUSDT, ETHUSDT.",
        source="Binance public market-data API (https://data-api.binance.vision/api/v3/klines)",
        licence="Binance terms",
        asset_class="crypto",
        frequency="1d",
        periods_per_year=365.0,
        knowledge_time_rule="bar close plus one minute",
        knowledge_time_assumed=True,
        survivorship_free=False,
    )


def _old_binance(store: DataStore, n: int, names: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")) -> str:
    """A snapshot as quantlab's retired Binance downloader wrote it."""
    frames = []
    for name in names:
        b = _fd(n)
        frames.append(
            b.select(
                pl.lit(name).alias("instrument_id"),
                pl.col("close_time").alias("event_time"),
                "open",
                "high",
                "low",
                "close",
                "volume",
                (pl.col("close_time") + timedelta(minutes=1)).alias("knowledge_time"),
            )
        )
    store.write_snapshot(
        _binance_card(),
        {"bars": pl.concat(frames).cast(dict(schemas.BARS))},  # pyright: ignore[reportArgumentType]
        adapter="binance-klines-v1",
        source_params={"symbols": list(names), "interval": "1d", "start": T0.isoformat()},
    )
    return store.latest_snapshot("binance_spot_1d")


def _bars(store: DataStore, dataset: str) -> pl.DataFrame:
    return store._scan(dataset, None, "bars").collect().select(list(schemas.BARS))


def test_continuation_keeps_names_timing_history_and_holdout(store: DataStore) -> None:
    prev = _old_binance(store, 300)
    before = _bars(store, "binance_spot_1d")
    lockbox = (store.root / "binance_spot_1d" / "lockbox.json").read_bytes()
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(303), "binance:ETHUSDT:1d": _fd(302)})
    m = fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    after = _bars(store, "binance_spot_1d")
    assert after.height == before.height + 3 + 2
    old_part = after.join(
        before.select("instrument_id", "event_time"), on=["instrument_id", "event_time"]
    )
    assert old_part.sort(["instrument_id", "event_time"]).equals(
        before.sort(["instrument_id", "event_time"])
    )  # history byte for byte
    new = after.filter(pl.col("event_time") > before["event_time"].max())
    assert sorted(new["instrument_id"].unique()) == ["BTCUSDT", "ETHUSDT"]  # old names
    assert (new["knowledge_time"] - new["event_time"]).unique().to_list() == [timedelta(minutes=1)]
    assert (store.root / "binance_spot_1d" / "lockbox.json").read_bytes() == lockbox
    assert m.adapter == "fdata-continue-v1"
    sp = m.source_params
    assert sp["form"] == "binance"
    assert sp["continues"] == {"snapshot": prev, "adapter": "binance-klines-v1"}
    assert sp["financialdata"] == {"commit": "feedbeef", "dirty": False}
    assert sp["new_bars"] == 5
    card = store.card("binance_spot_1d")
    assert "FinancialData" in card.source
    assert any("continued from FinancialData" in i for i in card.known_issues)
    assert prev in store.snapshots("binance_spot_1d")  # the old snapshot is kept
    # A second continuation reads the form from the first one's record.
    wh.series["binance:BTCUSDT:1d"] = _fd(304)
    wh.series["binance:ETHUSDT:1d"] = _fd(304)
    m2 = fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    assert m2.source_params["new_bars"] == 3
    assert m2.source_params["continues"]["adapter"] == "fdata-continue-v1"
    assert (
        sum("continued from FinancialData" in i for i in store.card("binance_spot_1d").known_issues)
        == 1
    )


def test_a_changed_historical_bar_stops_the_continuation(store: DataStore) -> None:
    prev = _old_binance(store, 50)
    changed = _fd(52).with_columns(
        close=pl.when(pl.int_range(pl.len()) == 10).then(999.0).otherwise(pl.col("close"))
    )
    wh = Warehouse({"binance:BTCUSDT:1d": changed, "binance:ETHUSDT:1d": _fd(52)})
    with pytest.raises(fd.FdataError) as exc:
        fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    msg = str(exc.value)
    assert "BTCUSDT" in msg
    assert (T0 + 11 * DAY).isoformat() in msg  # the bar, by its event time
    assert "report" in msg
    assert store.latest_snapshot("binance_spot_1d") == prev  # nothing written


def test_a_missing_historical_bar_stops_the_continuation(store: DataStore) -> None:
    _old_binance(store, 50)
    holed = _fd(52).filter(pl.int_range(pl.len()) != 20)
    wh = Warehouse({"binance:BTCUSDT:1d": holed, "binance:ETHUSDT:1d": _fd(52)})
    with pytest.raises(fd.FdataError, match="missing"):
        fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)


def test_a_warehouse_behind_the_dataset_stops_it(store: DataStore) -> None:
    prev = _old_binance(store, 50)
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(49), "binance:ETHUSDT:1d": _fd(50)})
    with pytest.raises(fd.FdataError, match="behind") as exc:
        fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    assert "fdata sync" in str(exc.value)
    assert store.latest_snapshot("binance_spot_1d") == prev


def test_up_to_date_writes_the_same_snapshot(store: DataStore) -> None:
    prev = _old_binance(store, 50)
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(50), "binance:ETHUSDT:1d": _fd(50)})
    m = fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    assert m.source_params.get("new_bars", 0) == 0 or m.snapshot_id == prev
    assert _bars(store, "binance_spot_1d").height == 100


def test_earlier_warehouse_history_is_not_added(store: DataStore) -> None:
    """History before the dataset's first bar would change what its trials saw."""
    _old_binance(store, 50)
    longer = pl.concat([_fd(5, offset=-5 * DAY, base=90.0), _fd(51)])
    wh = Warehouse({"binance:BTCUSDT:1d": longer, "binance:ETHUSDT:1d": _fd(51)})
    m = fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    b = _bars(store, "binance_spot_1d").filter(pl.col("instrument_id") == "BTCUSDT")
    assert b["event_time"].min() == T0 + DAY
    assert m.source_params["new_bars"] == 2


def test_a_series_missing_from_the_warehouse_says_how_to_get_it(store: DataStore) -> None:
    _old_binance(store, 50)
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(51)})
    with pytest.raises(fd.FdataError, match=r"binance:ETHUSDT:1d to FinancialData's datasets\.csv"):
        fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)


def _old_yahoo_index(store: DataStore, n: int) -> None:
    """A snapshot as quantlab's retired Yahoo downloader wrote it: the session date at
    21:00 UTC, known 15 minutes later."""
    b = _fd(n, offset=OPEN)
    ev = pl.col("open_time").dt.truncate("1d") + timedelta(hours=21)
    bars = b.select(
        pl.lit("^IXIC").alias("instrument_id"),
        ev.alias("event_time"),
        "open",
        "high",
        "low",
        "close",
        "volume",
        (ev + timedelta(minutes=15)).alias("knowledge_time"),
    ).cast(dict(schemas.BARS))  # pyright: ignore[reportArgumentType]
    card = _binance_card("yahoo_index_daily").model_copy(
        update={"asset_class": "equities/ETFs", "periods_per_year": 252.0, "source": "Yahoo"}
    )
    store.write_snapshot(
        card,
        {"bars": bars},
        adapter="yfinance-v1",
        source_params={"tickers": ["^IXIC"], "start": T0.isoformat(), "end": None},
    )


def test_a_yahoo_index_continues_with_its_old_session_stamp(store: DataStore) -> None:
    _old_yahoo_index(store, 40)
    wh = Warehouse({"yahoo:^IXIC:1d": _fd(42, offset=OPEN)})
    m = fd.continue_dataset(store, "yahoo_index_daily", warehouse=wh, now=NOW)
    assert m.source_params["form"] == "yahoo-equity"
    b = _bars(store, "yahoo_index_daily").sort("event_time")
    last = b.tail(1)
    assert last["instrument_id"][0] == "^IXIC"
    assert last["event_time"][0] == T0 + 41 * DAY + timedelta(hours=21)
    assert last["knowledge_time"][0] == T0 + 41 * DAY + timedelta(hours=21, minutes=15)


def test_splits_and_dividends_are_not_continued(store: DataStore) -> None:
    _old_yahoo_index(store, 40)
    events = pl.DataFrame(
        {"kind": ["dividend"], "ex_time": [T0 + 41 * DAY + OPEN], "ratio": [None], "amount": [0.5]},
        schema=fd.EVENTS_SCHEMA,
    )
    wh = Warehouse({"yahoo:^IXIC:1d": _fd(42, offset=OPEN)}, {"yahoo:^IXIC:1d": events})
    with pytest.raises(fd.FdataError, match="splits or dividends"):
        fd.continue_dataset(store, "yahoo_index_daily", warehouse=wh, now=NOW)


def test_only_known_downloader_datasets_can_be_continued(store: DataStore) -> None:
    card = _binance_card("french_like").model_copy(update={"asset_class": "factors"})
    b = (
        _fd(10)
        .select(
            pl.lit("MKT_RF").alias("instrument_id"),
            pl.col("close_time").alias("event_time"),
            "open",
            "high",
            "low",
            "close",
            "volume",
            pl.col("close_time").alias("knowledge_time"),
        )
        .cast(dict(schemas.BARS))
    )  # pyright: ignore[reportArgumentType]
    store.write_snapshot(card, {"bars": b}, adapter="french-factor-prices-v1")
    with pytest.raises(fd.FdataError, match="cannot be continued"):
        fd.continue_dataset(store, "french_like", warehouse=Warehouse({}), now=NOW)
    assert fd.continuable(store, "french_like") is False
    with pytest.raises(fd.FdataError, match="does not exist"):
        fd.continue_dataset(store, "nope", warehouse=Warehouse({}), now=NOW)


def test_cli_refresh_of_an_old_dataset_continues_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from quantlab.config import get_settings
    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FD_DATA_ROOT", str(tmp_path / "warehouse"))
    monkeypatch.chdir(tmp_path)
    store = DataStore(get_settings().data_dir)
    _old_binance(store, 30)
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(31), "binance:ETHUSDT:1d": _fd(31)})
    monkeypatch.setattr(fd, "open_warehouse", lambda root: wh)
    res = CliRunner().invoke(app, ["data", "fdata", "--dataset-id", "binance_spot_1d"])
    assert res.exit_code == 0, res.output
    assert "continued from FinancialData" in res.output
    assert "2 new bars" in res.output


def test_retired_instruments_keep_their_history_and_get_no_new_bars(store: DataStore) -> None:
    """The owner stopped keeping some pairs in FinancialData (BNBUSDT and TRXUSDT, on
    2026-12-21): the dataset keeps their history exactly and continues the rest."""
    _old_binance(store, 50)
    before = _bars(store, "binance_spot_1d")
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(53)})  # ETHUSDT is no longer kept there
    with pytest.raises(fd.FdataError, match="ETHUSDT"):
        fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    m = fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW, retire=["ETHUSDT"])
    after = _bars(store, "binance_spot_1d")
    eth_before = before.filter(pl.col("instrument_id") == "ETHUSDT").sort("event_time")
    eth_after = after.filter(pl.col("instrument_id") == "ETHUSDT").sort("event_time")
    assert eth_after.equals(eth_before)  # unchanged, nothing added
    assert after.filter(pl.col("instrument_id") == "BTCUSDT").height == 53
    assert m.source_params["retired"] == {"ETHUSDT": NOW.date().isoformat()}
    assert m.source_params["new_bars"] == 3
    assert [s["instrument_id"] for s in m.source_params["series"]] == ["binance:BTCUSDT"]
    card = store.card("binance_spot_1d")
    assert any("ETHUSDT" in i and "retired" in i for i in card.known_issues)
    # The routine's refresh, without the option, remembers it.
    wh.series["binance:BTCUSDT:1d"] = _fd(54)
    m2 = fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    assert m2.source_params["retired"] == {"ETHUSDT": NOW.date().isoformat()}
    assert m2.source_params["new_bars"] == 1
    assert (
        sum("retired" in i and "ETHUSDT" in i for i in store.card("binance_spot_1d").known_issues)
        == 1
    )


def test_retiring_is_checked_and_one_way(store: DataStore) -> None:
    _old_binance(store, 50)
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(51), "binance:ETHUSDT:1d": _fd(51)})
    with pytest.raises(fd.FdataError, match="DOGEUSDT"):
        fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW, retire=["DOGEUSDT"])
    with pytest.raises(fd.FdataError, match="every instrument"):
        fd.continue_dataset(
            store, "binance_spot_1d", warehouse=wh, now=NOW, retire=["BTCUSDT", "ETHUSDT"]
        )
    fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW, retire=["ETHUSDT"])
    # A retired pair is never continued again, even when the warehouse has it.
    wh.series["binance:ETHUSDT:1d"] = _fd(60)
    wh.series["binance:BTCUSDT:1d"] = _fd(52)
    fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    eth = _bars(store, "binance_spot_1d").filter(pl.col("instrument_id") == "ETHUSDT")
    assert eth.height == 50


def test_cli_retire_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from quantlab.config import get_settings
    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FD_DATA_ROOT", str(tmp_path / "warehouse"))
    monkeypatch.chdir(tmp_path)
    store = DataStore(get_settings().data_dir)
    _old_binance(store, 30)
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(31)})
    monkeypatch.setattr(fd, "open_warehouse", lambda root: wh)
    runner = CliRunner()
    res = runner.invoke(
        app, ["data", "fdata", "--dataset-id", "binance_spot_1d", "--retire", "ETHUSDT"]
    )
    assert res.exit_code == 0, res.output
    assert "retired: ETHUSDT" in res.output
    res = runner.invoke(app, ["data", "fdata", "binance:BTCUSDT:1d", "--retire", "ETHUSDT"])
    assert res.exit_code != 0
    assert "--retire" in res.output


def test_a_retirement_is_remembered_even_when_nothing_new_is_written(store: DataStore) -> None:
    """Found on turing, 2026-12-21: with no new bars the snapshot's content is unchanged, so
    no snapshot records the choice; the dataset itself must remember it for the routine."""
    _old_binance(store, 50)
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(50)})  # up to date; ETHUSDT gone
    fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW, retire=["ETHUSDT"])
    assert fd.retired_instruments(store, "binance_spot_1d") == {"ETHUSDT": NOW.date().isoformat()}
    wh.series["binance:BTCUSDT:1d"] = _fd(52)
    m = fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)  # no option
    assert m.source_params["retired"] == {"ETHUSDT": NOW.date().isoformat()}
    assert m.source_params["new_bars"] == 2
    assert any("ETHUSDT retired" in i for i in store.card("binance_spot_1d").known_issues)


def test_a_disabled_series_behind_suggests_retiring_it(store: DataStore) -> None:
    _old_binance(store, 50)
    wh = Warehouse({"binance:BTCUSDT:1d": _fd(51), "binance:ETHUSDT:1d": _fd(49)})
    wh.listed["binance:ETHUSDT:1d"] = "disabled"
    with pytest.raises(fd.FdataError) as exc:
        fd.continue_dataset(store, "binance_spot_1d", warehouse=wh, now=NOW)
    msg = str(exc.value)
    assert "ETHUSDT" in msg
    assert "disabled in FinancialData's datasets.csv" in msg
    assert "--retire ETHUSDT" in msg
