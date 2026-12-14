# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Shiller valuation adapter, tested offline on sheet rows in the layout of ``ie_data.xls``
as downloaded on 2026-12-14 (title lines, a header row starting ``Date, P, D, E, CPI``,
dates written as ``YYYY.MM`` numbers so October is ``1871.1``, ``NA`` for not yet
defined, blanks for not yet published, and a note row after the data)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

import httpx
import polars as pl
import pytest
import respx

from quantlab.data import schemas
from quantlab.data.adapters import shiller
from quantlab.data.store import DataStore

HEADER = [
    "Date", "P", "D", "E", "CPI", "Fraction", "Rate GS10", "Price", "Dividend", "Price",
    "Earnings", "Earnings", "CAPE", "", "TR CAPE", "", "Yield",
]  # fmt: skip


def _row(date: object, p: object, d: object, e: object, cpi: object, gs10: object,
         cape: object, tr_cape: object) -> list[object]:  # fmt: skip
    return [date, p, d, e, cpi, 0.0, gs10, 0, 0, 0, 0, 0, cape, "", tr_cape, "", ""]


ROWS: list[Sequence[object]] = [
    [""] * 17,
    ['Stock Market Data Used in "Irrational Exuberance"'] + [""] * 16,
    ["", "S&P", "", "", "Price"] + [""] * 12,
    HEADER,
    _row(1881.09, 6.0, 0.3, 0.5, 9.0, 4.0, "NA", "NA"),
    _row(1881.1, 6.1, 0.3, 0.5, 9.1, 4.1, 20.0, 21.0),
    _row(1881.11, 6.2, 0.3, 0.5, 9.2, 4.2, 20.5, 21.5),
    _row(1881.12, 6.3, 0.3, "", 9.3, 4.3, 21.0, 22.0),
    _row(1882.01, 6.4, "", "", 9.4, 4.4, 21.5, 22.5),
    ["", "Dec price is Dec 3rd close", "", "", "Nov/Dec CPI estimated"] + [""] * 12,
]


def test_parse_reads_named_columns_and_yyyy_mm_dates() -> None:
    months = shiller.parse_rows(ROWS)
    assert [(m.year, m.month) for m in months] == [
        (1881, 9), (1881, 10), (1881, 11), (1881, 12), (1882, 1),
    ]  # fmt: skip
    oct_ = months[1]
    assert oct_.values == {
        "SP_PRICE": 6.1,
        "SP_DIVIDEND": 0.3,
        "SP_EARNINGS": 0.5,
        "CPI": 9.1,
        "GS10": pytest.approx(0.041),  # percent to decimal
        "CAPE": 20.0,
        "TR_CAPE": 21.0,
    }
    # NA (not yet defined) and blank (not yet published) are missing, not zero.
    assert "CAPE" not in months[0].values
    assert "SP_EARNINGS" not in months[3].values
    assert "SP_DIVIDEND" not in months[4].values


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        (ROWS[:3], "no header row"),
        ([HEADER, _row(1881.13, 1, 1, 1, 1, 1, 1, 1)], "month"),
        ([HEADER, _row(1881.01, 1, 1, 1, 1, 1, 1, 1), _row(1881.03, 1, 1, 1, 1, 1, 1, 1)], "consecutive"),
        ([HEADER[:12]], "no column 'CAPE'"),
        ([HEADER], "no data rows"),
    ],
)  # fmt: skip
def test_parse_refuses_malformed_sheets(rows: Sequence[Sequence[object]], match: str) -> None:
    with pytest.raises(shiller.ShillerFormatError, match=match):
        shiller.parse_rows(rows)


def test_event_and_knowledge_time_rule() -> None:
    # A month is dated on its last day at 21:00 UTC and becomes knowable at 00:00 UTC on
    # the first day of the month after month M + lag: lag 6 puts October 1881 at 1 May 1882.
    assert shiller.event_time(1881, 10) == datetime(1881, 10, 31, 21, tzinfo=UTC)
    assert shiller.knowledge_time(1881, 10, lag_months=6) == datetime(1882, 5, 1, tzinfo=UTC)
    assert shiller.knowledge_time(1881, 12, lag_months=0) == datetime(1882, 1, 1, tzinfo=UTC)
    assert shiller.LAG_MONTHS == 6


def test_features_skip_missing_values_and_incomplete_months() -> None:
    months = shiller.parse_rows(ROWS)
    # On 15 January 1882 the January row is a month in progress (a single day's close):
    # it is left out; December is complete.
    feats = shiller.to_features(
        months, instrument="MKT_RF", lag_months=6, now=datetime(1882, 1, 15, tzinfo=UTC)
    )
    assert feats.schema == pl.Schema(schemas.FEATURES)
    assert set(feats["instrument_id"]) == {"MKT_RF"}
    cape = feats.filter(pl.col("item") == "CAPE").sort("event_time")
    assert cape["value"].to_list() == [20.0, 20.5, 21.0]  # September's NA is absent
    assert cape["knowledge_time"].to_list()[0] == datetime(1882, 5, 1, tzinfo=UTC)
    assert (feats["knowledge_time"] > feats["event_time"]).all()
    assert feats.filter(pl.col("event_time") >= datetime(1882, 1, 1, tzinfo=UTC)).is_empty()


def _bars() -> pl.DataFrame:
    days = [datetime(1881, 9, 1, 21, tzinfo=UTC), datetime(1881, 9, 2, 21, tzinfo=UTC)]
    close = pl.Series([100.0, 101.0])
    return pl.DataFrame(
        {
            "instrument_id": ["MKT_RF", "MKT_RF"],
            "event_time": days,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [1e12, 1e12],
            "knowledge_time": [d.replace(hour=22) for d in days],
        },
        schema=schemas.BARS,
    )


@respx.mock
def test_ingest_registers_market_bars_with_valuation_features(
    store: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = respx.get(shiller.FILE_URL).mock(
        return_value=httpx.Response(200, content=shiller.OLE_MAGIC + b"\0" * 100)
    )
    monkeypatch.setattr(shiller, "read_sheet", lambda payload: ROWS)
    with httpx.Client() as client:
        m = shiller.ingest(
            store, client=client, market_bars=_bars(), now=datetime(1882, 1, 15, tzinfo=UTC)
        )
    assert route.called
    assert m.dataset_id == "us_market_valuation_daily"
    assert m.tables["bars"].rows == 2
    assert m.tables["features"].rows > 0
    card = store.card(m.dataset_id)
    text = " ".join(card.known_issues)
    assert card.knowledge_time_assumed
    assert "LOOK-AHEAD IN THE SOURCE" in text
    assert "6 months" in card.knowledge_time_rule


@respx.mock
def test_ingest_refuses_a_file_that_is_not_an_old_excel_workbook(store: DataStore) -> None:
    respx.get(shiller.FILE_URL).mock(return_value=httpx.Response(200, content=b"<html>moved"))
    with httpx.Client() as client, pytest.raises(shiller.ShillerFormatError, match="Excel"):
        shiller.ingest(store, client=client, market_bars=_bars())
    assert store.list_datasets() == []


@respx.mock
def test_download_size_cap(store: DataStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shiller, "MAX_DOWNLOAD_BYTES", 50)
    respx.get(shiller.FILE_URL).mock(
        return_value=httpx.Response(200, content=shiller.OLE_MAGIC + b"\0" * 100)
    )
    with httpx.Client() as client, pytest.raises(shiller.ShillerFormatError, match="larger"):
        shiller.ingest(store, client=client, market_bars=_bars())


@respx.mock
def test_cli_command_ingests_and_states_the_caveats(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    respx.get(shiller.FILE_URL).mock(
        return_value=httpx.Response(200, content=shiller.OLE_MAGIC + b"\0" * 100)
    )
    monkeypatch.setattr(shiller, "read_sheet", lambda payload: ROWS)
    monkeypatch.setattr(shiller, "fetch_market_bars", lambda client: _bars())
    res = CliRunner().invoke(app, ["data", "shiller"])
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "dataset us_market_valuation_daily" in out
    assert "CAPE, TR_CAPE" in out
    assert "caveat:" in out
