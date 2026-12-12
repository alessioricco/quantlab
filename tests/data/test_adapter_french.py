# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Kenneth French factor adapter, tested offline: a tiny zip built in memory in the format
checked against the live site on 2026-12-09, served through mocked HTTP."""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, datetime

import httpx
import polars as pl
import pytest
import respx

from quantlab.data.adapters import french
from quantlab.data.pit import AccessScope, Clock, macro_asof
from quantlab.data.store import DataStore
from quantlab.domain.errors import LockboxViolation

COPYRIGHT = "Copyright 2026 Eugene F. Fama and Kenneth R. French"

FF3_DAILY = "\r\n".join(
    [
        "This file was created by using the 202610 CRSP database.",
        "The Tbill return is the simple daily rate that, over the number of trading days",
        "compounds to 1-month TBill rate.",
        "",
        ",Mkt-RF,SMB,HML,RF",
        "20260102,    0.50,   -0.25,    1.00,    0.02",
        "20260105,   -1.50,    0.10,  -99.99,    0.02",
        "20260106,    0.00,    -999,    0.30,    0.02",
        "20260302,    2.00,    0.40,   -0.60,    0.01",
        "",
        COPYRIGHT,
        "",
    ]
)
FF5_DAILY = "\r\n".join(
    [
        "This file was created by using the 202610 CRSP database.",
        "",
        ",Mkt-RF,SMB,HML,RMW,CMA,RF",
        "20260102,    0.50,   -0.20,    1.00,    0.10,   -0.10,    0.02",
        "20260105,   -1.50,    0.15,    0.70,   -0.30,    0.20,    0.02",
        "20260106,    0.00,    0.05,    0.30,    0.00,    0.05,    0.02",
        "20260302,    2.00,    0.45,   -0.60,    0.25,   -0.15,    0.01",
        "",
        COPYRIGHT,
    ]
)
MOM_DAILY = "\r\n".join(
    [
        "This file was created by using the 202610 CRSP database.  It",
        "contains a momentum factor, constructed from six value-weight portfolios formed",
        "the 70th NYSE percentile.",
        "",
        "Missing data are indicated by -99.99 or -999.",
        "",
        ",Mom",
        "20260102,   0.75",
        "20260105,  -0.40",
        "20260106,   0.20",
        "20260302,  -1.09",
        "",
        COPYRIGHT,
    ]
)
FF3_MONTHLY = "\r\n".join(
    [
        "This file was created using the 202610 CRSP database.",
        "The annual TBill return is compounded from the monthly T-bill rates.",
        "",
        ",Mkt-RF,SMB,HML,RF",
        "202511,   2.89,  -2.42,  -2.75,   0.22",
        "202512,   2.64,  -1.44,   4.13,   0.25",
        "202602,   0.38,  -1.36,   0.05,   0.23",
        "",
        " Annual Factors: January-December ",
        ",Mkt-RF,SMB,HML,RF",
        "  2024,  13.33, -10.30,   9.40,   4.25",
        "  2025,  20.00,  -1.00,   2.00,   4.00",
        "",
        COPYRIGHT,
    ]
)
FF5_MONTHLY = "\r\n".join(
    [
        "This file was created using the 202610 CRSP database.",
        "",
        ",Mkt-RF,SMB,HML,RMW,CMA,RF",
        "202511,   2.89,  -2.00,  -2.75,   0.64,  -1.15,   0.22",
        "202512,   2.64,  -1.00,   4.13,   0.40,  -0.38,   0.25",
        "202602,   0.38,  -1.30,   0.05,  -0.78,   0.15,   0.23",
        "",
        " Annual Factors: January-December ",
        ",Mkt-RF,SMB,HML,RMW,CMA,RF",
        "  2025,  13.33,  -8.95,   9.40, -13.93,  -6.04,   4.25",
        "",
        COPYRIGHT,
    ]
)
MOM_MONTHLY = "\r\n".join(
    [
        "This file was created using the 202610 CRSP database.  It",
        "Missing data are indicated by -99.99 or -999.",
        "",
        ",Mom",
        "202511,   1.00",
        "202512,  -2.00",
        "202602,   3.00",
        "",
        "Annual Factors:",
        "January-December ",
        ",Mom",
        "  2025,  -2.66",
        "",
        COPYRIGHT,
    ]
)
TEXTS = {
    "daily": {"ff3": FF3_DAILY, "ff5": FF5_DAILY, "mom": MOM_DAILY},
    "monthly": {"ff3": FF3_MONTHLY, "ff5": FF5_MONTHLY, "mom": MOM_MONTHLY},
}


class Everything(AccessScope):
    def authorise(self, dataset: str, holdout_start: datetime, end: datetime) -> None:
        return None


def _zip(text: str, name: str = "data.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def _mock(frequency: str, *, broken: str | None = None) -> dict[str, respx.Route]:
    routes = {}
    for key, name in french.FILES[frequency].items():
        response = (
            httpx.Response(503)
            if key == broken
            else httpx.Response(200, content=_zip(TEXTS[frequency][key], name[:-8] + ".csv"))
        )
        routes[key] = respx.get(f"{french.BASE_URL}/{name}").mock(return_value=response)
    return routes


def _all(store: DataStore, dataset: str) -> pl.DataFrame:
    return macro_asof(store, dataset, Clock(datetime(2100, 1, 1, tzinfo=UTC)), scope=Everything())


# ---------------------------------------------------------------------------- parsing


def test_parse_daily_percent_to_decimal_and_missing_codes() -> None:
    parsed = french.parse_factor_file(FF3_DAILY)
    assert parsed.frequency == "daily"
    assert parsed.columns == ("Mkt-RF", "SMB", "HML", "RF")
    assert "202610 CRSP database" in parsed.preamble
    assert parsed.n_missing == 2  # one -99.99 and one -999
    got = {(r.period, r.column): r.value for r in parsed.rows}
    assert got[("20260102", "Mkt-RF")] == pytest.approx(0.005)
    assert got[("20260105", "Mkt-RF")] == pytest.approx(-0.015)
    assert got[("20260302", "HML")] == pytest.approx(-0.006)
    assert got[("20260106", "Mkt-RF")] == 0.0  # a true zero is kept
    assert ("20260105", "HML") not in got  # -99.99
    assert ("20260106", "SMB") not in got  # -999
    assert len(got) == 4 * 4 - 2
    assert french.parse_factor_csv(FF3_DAILY) == list(parsed.rows)


def test_parse_monthly_skips_preamble_annual_section_and_copyright() -> None:
    parsed = french.parse_factor_file(FF3_MONTHLY)
    assert parsed.frequency == "monthly"
    assert sorted({r.period for r in parsed.rows}) == ["202511", "202512", "202602"]
    assert all(len(r.period) == 6 for r in parsed.rows)  # no four-digit annual rows
    values = [r.value for r in parsed.rows]
    assert 0.1333 not in [round(v, 4) for v in values]  # the 2024 annual figure is not read
    assert len(parsed.rows) == 12
    # The momentum file's two-line annual heading is skipped too.
    mom = french.parse_factor_file(MOM_MONTHLY)
    assert [(r.period, r.value) for r in mom.rows] == [
        ("202511", pytest.approx(0.01)),
        ("202512", pytest.approx(-0.02)),
        ("202602", pytest.approx(0.03)),
    ]


def test_parse_accepts_lf_line_ends() -> None:
    assert french.parse_factor_file(FF3_DAILY.replace("\r\n", "\n")) == french.parse_factor_file(
        FF3_DAILY
    )


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("no table here\nat all\n", "no header line"),
        (",A,B\n\nCopyright\n", "no data rows"),
        (",A,B\n20260102, 1.0\n", "1 values, expected 2"),
        (",A,B\n20260102, 1.0, x\n", "column 'B'"),
        (",A,B\n20260102, 1.0, nan\n", "non-finite"),
        (",A,B\n20261302, 1.0, 2.0\n", "not a calendar period"),
        (",A,B\n20260102, 1.0, 2.0\n202602, 1.0, 2.0\n", "different length"),
        (",A,B\n20260105, 1.0, 2.0\n20260102, 1.0, 2.0\n", "not strictly increasing"),
        (",A,A\n20260105, 1.0, 2.0\n", "unusable header"),
    ],
)
def test_parse_refuses_malformed_files(text: str, match: str) -> None:
    with pytest.raises(french.FrenchFormatError, match=match):
        french.parse_factor_file(text)


# ------------------------------------------------------------------------------ times


def test_event_and_knowledge_time_rule() -> None:
    assert french.event_time("20260102") == datetime(2026, 1, 2, 21, tzinfo=UTC)
    assert french.event_time("202602") == datetime(2026, 2, 28, 21, tzinfo=UTC)  # month end
    assert french.event_time("202402") == datetime(2024, 2, 29, 21, tzinfo=UTC)
    assert french.event_time("202512") == datetime(2025, 12, 31, 21, tzinfo=UTC)
    # Month M is knowable from the first instant of month M+3 (the end of month M+2).
    assert french.knowledge_time("20260102") == datetime(2026, 4, 1, tzinfo=UTC)
    assert french.knowledge_time("20260131") == datetime(2026, 4, 1, tzinfo=UTC)
    assert french.knowledge_time("202601") == datetime(2026, 4, 1, tzinfo=UTC)
    assert french.knowledge_time("20261030") == datetime(2027, 1, 1, tzinfo=UTC)  # year wrap
    assert french.knowledge_time("202512") == datetime(2026, 3, 1, tzinfo=UTC)
    assert french.knowledge_time("20260102", lag_months=1) == datetime(2026, 3, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="at least 1"):
        french.knowledge_time("20260102", lag_months=0)


def test_the_rule_never_makes_data_knowable_before_it_was_seen_on_the_site() -> None:
    """On 2026-12-09 the files ended on 2026-10-30. Under the rule, that day is not yet
    knowable on the day it was actually seen (conservative), and November is not either."""
    seen = datetime(2026, 12, 9, tzinfo=UTC)
    assert french.knowledge_time("20261030") > seen
    assert french.knowledge_time("20260930") <= seen


# ----------------------------------------------------------------------------- ingest


@respx.mock
def test_ingest_daily_writes_decimal_macro_series(store: DataStore) -> None:
    routes = _mock("daily")
    with httpx.Client() as client:
        manifest = french.ingest(store, frequency="daily", client=client)
    assert manifest.dataset_id == "french_factors_daily"
    assert all(r.call_count == 1 for r in routes.values())
    assert routes["ff3"].calls.last.request.headers["user-agent"] == "quantlab-research"
    assert store.last_report.ok
    assert set(manifest.tables) == {"macro"}
    df = _all(store, "french_factors_daily")
    assert df.schema == {**french.schemas.MACRO}
    assert set(df["series_id"].unique()) == set(french.SERIES)
    by = {
        (r["series_id"], r["event_time"].date().isoformat()): r["value"]
        for r in df.iter_rows(named=True)
    }
    assert by[("MKT_RF", "2026-01-02")] == pytest.approx(0.005)
    assert by[("SMB", "2026-01-02")] == pytest.approx(-0.0025)  # the 3-factor file's SMB
    assert by[("SMB5", "2026-01-02")] == pytest.approx(-0.0020)  # the 5-factor file's SMB
    assert by[("HML", "2026-01-02")] == pytest.approx(0.01)
    assert by[("RMW", "2026-01-05")] == pytest.approx(-0.003)
    assert by[("CMA", "2026-03-02")] == pytest.approx(-0.0015)
    assert by[("MOM", "2026-03-02")] == pytest.approx(-0.0109)
    assert by[("RF", "2026-01-06")] == pytest.approx(0.0002)
    assert ("HML", "2026-01-05") not in by  # coded missing in the 3-factor file: dropped
    assert ("SMB", "2026-01-06") not in by
    assert df["value"].abs().max() < 0.05  # decimals, not percent
    assert (df["knowledge_time"] > df["event_time"]).all()
    first = df.filter(pl.col("event_time") == datetime(2026, 1, 2, 21, tzinfo=UTC))
    assert set(first["knowledge_time"].to_list()) == {datetime(2026, 4, 1, tzinfo=UTC)}


@respx.mock
def test_ingest_card_states_the_limits(store: DataStore) -> None:
    _mock("daily")
    with httpx.Client() as client:
        french.ingest(store, client=client)
    card = store.card("french_factors_daily")
    assert card.knowledge_time_assumed
    assert card.survivorship_free
    assert card.asset_class == "factor_returns"
    assert card.frequency == "1d"
    assert card.periods_per_year == 252.0
    assert "Copyright Eugene F. Fama and Kenneth R. French" in card.licence
    assert "no licence" in card.licence
    assert "2026-12-09" in card.licence
    assert french.INDEX_URL in card.source
    text = " ".join(card.limitations())
    assert "REVISED, NO VINTAGES" in text
    assert "US factors only" in text
    assert "Knowledge times in 'french_factors_daily' are assumed" in text
    assert "2 cells coded as missing" in text
    assert "202610 CRSP database" in text  # the vintage named by the files themselves
    assert card.coverage["series"] == len(french.SERIES)
    assert store.manifest("french_factors_daily").source_params["lag_months"] == 2


@respx.mock
def test_ingest_monthly(store: DataStore, tmp_path) -> None:  # type: ignore[no-untyped-def]
    _mock("monthly")
    with httpx.Client() as client:
        manifest = french.ingest(
            store, frequency="monthly", client=client, cache_dir=tmp_path / "raw"
        )
    assert manifest.dataset_id == "french_factors_monthly"
    card = store.card("french_factors_monthly")
    assert card.frequency == "1mo"
    assert card.periods_per_year == 12.0
    df = _all(store, "french_factors_monthly")
    assert df.height == 3 * len(french.SERIES)  # three months; the annual rows are not there
    assert sorted({t.date().isoformat() for t in df["event_time"].to_list()}) == [
        "2025-11-30",
        "2025-12-31",
        "2026-02-28",
    ]
    mkt = df.filter(pl.col("series_id") == "MKT_RF").sort("event_time")
    assert mkt["value"].to_list() == pytest.approx([0.0289, 0.0264, 0.0038])
    assert mkt["knowledge_time"].to_list() == [
        datetime(2026, 2, 1, tzinfo=UTC),
        datetime(2026, 3, 1, tzinfo=UTC),
        datetime(2026, 5, 1, tzinfo=UTC),
    ]
    assert sorted(p.name for p in (tmp_path / "raw").iterdir()) == sorted(
        french.FILES["monthly"].values()
    )


@respx.mock
def test_point_in_time_read_hides_what_was_not_yet_knowable(store: DataStore) -> None:
    _mock("daily")
    with httpx.Client() as client:
        french.ingest(store, client=client)
    early = macro_asof(
        store,
        "french_factors_daily",
        Clock(datetime(2026, 3, 31, 23, tzinfo=UTC)),
        scope=Everything(),
    )
    assert early.height == 0  # January is knowable from 1 April
    april = macro_asof(
        store, "french_factors_daily", Clock(datetime(2026, 4, 1, tzinfo=UTC)), scope=Everything()
    )
    assert {t.month for t in april["event_time"].to_list()} == {1}
    # The store sets a holdout boundary for the dataset; exploration cannot read past it.
    boundary = store.holdout_start("french_factors_daily")
    assert datetime(2026, 1, 2, tzinfo=UTC) < boundary <= datetime(2026, 3, 2, 21, tzinfo=UTC)
    with pytest.raises(LockboxViolation):
        macro_asof(store, "french_factors_daily", Clock(datetime(2026, 7, 1, tzinfo=UTC)))


@respx.mock
def test_http_error_registers_nothing(store: DataStore) -> None:
    routes = _mock("daily", broken="ff5")
    with httpx.Client() as client, pytest.raises(httpx.HTTPStatusError):
        french.ingest(store, client=client)
    assert routes["ff3"].call_count == 1
    assert store.list_datasets() == []


@respx.mock
def test_a_frequency_mismatch_or_a_missing_column_registers_nothing(store: DataStore) -> None:
    for key, name in french.FILES["daily"].items():
        respx.get(f"{french.BASE_URL}/{name}").mock(
            return_value=httpx.Response(200, content=_zip(TEXTS["monthly"][key]))
        )
    with httpx.Client() as client, pytest.raises(french.FrenchFormatError, match="monthly data"):
        french.ingest(store, client=client)
    assert store.list_datasets() == []
    parsed = {k: french.parse_factor_file(v) for k, v in TEXTS["daily"].items()}
    parsed["ff5"] = french.parse_factor_file(FF3_DAILY)  # no RMW, CMA
    with pytest.raises(french.FrenchFormatError, match="lacks columns"):
        french.to_macro(parsed, "daily")


# -------------------------------------------------------------------------------- zip


def test_unzip_refuses_anything_but_one_small_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    assert french.unzip_csv(_zip("a,b\r\n")) == "a,b\r\n"
    with pytest.raises(french.FrenchFormatError, match="not a zip"):
        french.unzip_csv(b"<html>maintenance</html>")
    with pytest.raises(french.FrenchFormatError, match=r"one \.csv"):
        french.unzip_csv(_zip("x", "run.sh"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.csv", "1")
        zf.writestr("b.csv", "2")
    with pytest.raises(french.FrenchFormatError, match=r"one \.csv"):
        french.unzip_csv(buf.getvalue())
    monkeypatch.setattr(french, "MAX_CSV_BYTES", 10)
    with pytest.raises(french.FrenchFormatError, match="size cap"):
        french.unzip_csv(_zip("x" * 11))


@respx.mock
def test_download_size_cap(store: DataStore, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock("daily")
    monkeypatch.setattr(french, "MAX_ZIP_BYTES", 50)
    with httpx.Client() as client, pytest.raises(french.FrenchFormatError, match="size cap"):
        french.ingest(store, client=client)
    assert store.list_datasets() == []


@respx.mock
def test_cli_command_ingests_and_states_the_caveats(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    _mock("daily")
    res = CliRunner().invoke(app, ["data", "french"])
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "dataset french_factors_daily" in out
    assert "holdout starts" in out
    assert "caveat:" in out
    assert "REVISED" in out
    bad = CliRunner().invoke(app, ["data", "french", "--frequency", "weekly"])
    assert bad.exit_code != 0


# ------------------------------------------------------------------ factors as prices


def test_factor_prices_compound_the_returns_and_are_known_at_the_close() -> None:
    parsed = {
        "ff3": french.parse_factor_file(FF3_DAILY),
        "ff5": french.parse_factor_file(FF5_DAILY),
        "mom": french.parse_factor_file(MOM_DAILY),
    }
    bars = french.to_bars(parsed, "daily")
    assert set(bars["instrument_id"].unique()) == set(french.PRICE_SERIES)
    mkt = bars.filter(pl.col("instrument_id") == "MKT_RF").sort("event_time")
    # Mkt-RF 0.50%, -1.50%, 0.00%, 2.00% on four days: an index from 100.
    expected = [100.5, 100.5 * 0.985, 100.5 * 0.985, 100.5 * 0.985 * 1.02]
    assert mkt["close"].to_list() == pytest.approx(expected, rel=1e-12)
    assert (mkt["open"] == mkt["close"]).all()
    assert (mkt["low"] == mkt["close"]).all()
    first = mkt.row(0, named=True)
    assert first["event_time"] == datetime(2026, 1, 2, 21, tzinfo=UTC)
    assert first["knowledge_time"] == datetime(2026, 1, 2, 22, tzinfo=UTC)
    # SMB is coded missing on 6 January in the three-factor file: no bar that day, and
    # the index carries on from the last close.
    smb = bars.filter(pl.col("instrument_id") == "SMB").sort("event_time")
    days = [t.date().isoformat() for t in smb["event_time"].to_list()]
    assert "2026-01-06" not in days
    assert smb["close"].to_list()[-1] == pytest.approx(100 * 0.9975 * 1.001 * 1.004, rel=1e-12)
    with pytest.raises(french.FrenchFormatError, match="daily"):
        french.to_bars(parsed, "monthly")


@respx.mock
def test_ingest_with_prices_registers_both_datasets_from_one_download(store: DataStore) -> None:
    routes = _mock("daily")
    with httpx.Client() as client:
        french.ingest(store, frequency="daily", client=client, prices_dataset_id="ff_prices")
    assert all(r.call_count == 1 for r in routes.values())  # one download serves both
    assert store.has_table("ff_prices", None, "bars")
    card = store.card("ff_prices")
    text = " ".join(card.known_issues)
    assert "PAPER PORTFOLIOS" in text
    assert "KNOWLEDGE TIME ASSUMED AT THE CLOSE" in text
    assert card.knowledge_time_assumed
    assert "french_factors_daily" in [p.name for p in store.root.iterdir()]
