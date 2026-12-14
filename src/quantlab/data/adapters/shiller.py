# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""US stock market valuation (CAPE) from Robert Shiller's data, attached to the US market.

Checked against the live site on 2026-12-14
-------------------------------------------
- Page: https://shillerdata.com/ ("US Stock Price, Earnings and Dividends as well as
  Interest Rates and Cyclically Adjusted Price Earnings Ratio (CAPE) since 1871"). The
  older page, http://www.econ.yale.edu/~shiller/data.htm, refused connections that day.
- File: ``ie_data.xls`` (an old binary Excel workbook, sheets ``Disclaimer`` and
  ``Data``), linked from that page on GoDaddy storage (``FILE_URL``). The ``?ver=``
  query changes when the file is replaced; pass another URL to :func:`ingest` if the
  link moves.
- Layout of sheet ``Data``: title lines, then a header row ``Date, P, D, E, CPI,
  Fraction, Rate GS10, ...`` with ``CAPE`` and ``TR CAPE`` further right, then one row
  per month from January 1871. Dates are numbers ``YYYY.MM`` (October is ``1871.1``).
  ``NA`` marks values not yet defined (CAPE needs ten years of earnings, so it starts in
  1881); blanks mark values not yet published (recent earnings and dividends). A note row
  follows the data. On the day it was checked the file was last saved on 4 December 2026,
  ran to December 2026, and noted "Dec price is Dec 3rd close", "Nov/Dec CPI estimated"
  and "Dec GS10 is Dec 3rd value".
- Construction, from the page: prices are "monthly averages of daily closing prices";
  dividends and earnings since 1926 are "computed from the S&P four-quarter totals for the
  quarters since 1926, with linear interpolation to monthly figures" (before 1926, from
  Cowles, interpolated from annual data). The total-return CAPE (since September 2018)
  reinvests dividends and rescales earnings, to correct a bias from buybacks.
- Terms: the page states no licence, copyright notice or citation request, only a
  disclaimer that the user "assumes the entire risk of any use made of the information",
  that the series reflect Shiller's opinion and are not investment advice. The data are
  used locally for research, not redistributed and not committed. Cite Shiller,
  *Irrational Exuberance* (Princeton, 2000, 2005, 2015), "as updated".

Stored form
-----------
One dataset (default ``us_market_valuation_daily``): the US market in excess of the
one-month Treasury bill (``MKT_RF``, built exactly as ``french_factor_prices_daily``
builds it from the Kenneth R. French Data Library) as daily ``bars``, and Shiller's
monthly series as ``features`` of that instrument: ``CAPE``, ``TR_CAPE``, ``GS10`` (the
long rate as a decimal), ``CPI``, ``SP_PRICE``, ``SP_DIVIDEND`` and ``SP_EARNINGS``. The
French market is used for returns because Shiller's file has no short-term rate, and a
timing rule's cash must earn the bill rate; CAPE describes the S&P Composite, a close but
not identical market.

Knowledge time (assumed)
------------------------
A month is dated on its last day at 21:00 UTC. Its values become knowable at 00:00 UTC on
the first day of month M + ``lag_months`` + 1, with ``lag_months = 6`` by default: the
interpolated earnings of a month use the next quarter's total, which S&P publishes
weeks to months after that quarter ends, and recent rows are estimates. Six months
covers both with room to spare; a ten-year earnings average barely moves in six
months, so the delay costs little. Months not complete when the file is read are left
out. The values are today's vintage (no revision history), so this is not
point-in-time data; the card says so.

Nothing downloaded is executed: the workbook is read with ``xlrd`` (data only), its size
is capped, and its header is checked before it is parsed.
"""

from __future__ import annotations

import calendar
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl

from quantlab.clock import utc_now
from quantlab.data import schemas
from quantlab.data.adapters import french
from quantlab.data.card import DataCard
from quantlab.data.store import DataStore, Manifest

PAGE_URL = "https://shillerdata.com/"
FILE_URL = (
    "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/"
    "0d0587e6-7cac-4f90-aca1-314aab25f4ae/ie_data.xls?ver=1796408277969"
)
CHECKED = "2026-12-14"
USER_AGENT = "quantlab-research"
MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # the signature of an old Excel workbook
LAG_MONTHS = 6
EVENT_HOUR_UTC = 21
DATASET_ID = "us_market_valuation_daily"
INSTRUMENT = "MKT_RF"

#: Sheet header -> stored item, and a scale applied to the value.
COLUMNS: dict[str, tuple[str, float]] = {
    "P": ("SP_PRICE", 1.0),
    "D": ("SP_DIVIDEND", 1.0),
    "E": ("SP_EARNINGS", 1.0),
    "CPI": ("CPI", 1.0),
    "Rate GS10": ("GS10", 0.01),
    "CAPE": ("CAPE", 1.0),
    "TR CAPE": ("TR_CAPE", 1.0),
}


class ShillerFormatError(ValueError):
    """The file is not in the layout this adapter was checked against."""


@dataclass(frozen=True)
class Month:
    year: int
    month: int
    values: dict[str, float] = field(default_factory=dict)


def read_sheet(payload: bytes) -> list[Sequence[object]]:
    """The cell values of sheet ``Data``, row by row (needs the ``shiller`` extra)."""
    try:
        import xlrd  # type: ignore[import-untyped]
    except ImportError:  # pragma: no cover - depends on the installed extras
        raise ShillerFormatError(
            "reading Shiller's workbook needs xlrd: uv sync --extra shiller"
        ) from None
    try:
        book = xlrd.open_workbook(file_contents=payload, on_demand=True)
        sheet = book.sheet_by_name("Data")
    except Exception as exc:  # xlrd raises several unrelated types
        raise ShillerFormatError(f"cannot read sheet 'Data': {exc}") from None
    return [sheet.row_values(r) for r in range(sheet.nrows)]


def _date(value: object) -> tuple[int, int] | None:
    """``1871.01`` -> (1871, 1); ``1871.1`` -> (1871, 10). None for a non-date cell."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    text = f"{float(value):.2f}"
    year, month = int(text[:-3]), int(text[-2:])
    if not 1 <= month <= 12:
        raise ShillerFormatError(f"date {value!r} has month {month}")
    return year, month


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None  # "NA", blanks and notes are missing
    return float(value)


def parse_rows(rows: Sequence[Sequence[object]]) -> list[Month]:
    """The monthly rows of sheet ``Data``, values keyed by stored item name."""
    header_at = next(
        (
            i
            for i, r in enumerate(rows)
            if len(r) >= 2 and str(r[0]).strip() == "Date" and str(r[1]).strip() == "P"
        ),
        None,
    )
    if header_at is None:
        raise ShillerFormatError("no header row starting 'Date, P'")
    header = [str(c).strip() for c in rows[header_at]]
    where: dict[str, int] = {}
    for name in COLUMNS:
        if name not in header:
            raise ShillerFormatError(f"no column '{name}' in the header")
        where[name] = header.index(name)
    out: list[Month] = []
    for row in rows[header_at + 1 :]:
        ym = _date(row[0]) if row else None
        if ym is None:
            break  # the note row after the data
        if out and (ym[0] * 12 + ym[1]) != (out[-1].year * 12 + out[-1].month) + 1:
            raise ShillerFormatError(f"months are not consecutive at {ym[0]}-{ym[1]:02d}")
        values: dict[str, float] = {}
        for name, (item, scale) in COLUMNS.items():
            j = where[name]
            v = _number(row[j]) if j < len(row) else None
            if v is not None:
                values[item] = v * scale
        out.append(Month(ym[0], ym[1], values))
    if not out:
        raise ShillerFormatError("no data rows after the header")
    return out


def event_time(year: int, month: int) -> datetime:
    last = calendar.monthrange(year, month)[1]
    return datetime(year, month, last, EVENT_HOUR_UTC, tzinfo=UTC)


def knowledge_time(year: int, month: int, *, lag_months: int = LAG_MONTHS) -> datetime:
    index = year * 12 + (month - 1) + lag_months + 1
    return datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC)


def to_features(
    months: Sequence[Month],
    *,
    instrument: str = INSTRUMENT,
    lag_months: int = LAG_MONTHS,
    now: datetime,
) -> pl.DataFrame:
    """Long ``features`` rows; months not complete at ``now`` are left out."""
    rows: dict[str, list[object]] = {k: [] for k in schemas.FEATURES}
    for m in months:
        ev = event_time(m.year, m.month)
        if ev.replace(hour=23, minute=59) >= now:
            continue
        kt = knowledge_time(m.year, m.month, lag_months=lag_months)
        for item, value in sorted(m.values.items()):
            rows["instrument_id"].append(instrument)
            rows["event_time"].append(ev)
            rows["item"].append(item)
            rows["value"].append(value)
            rows["knowledge_time"].append(kt)
    return pl.DataFrame(rows, schema=schemas.FEATURES).sort(schemas.SORT_KEYS["features"])


def fetch(url: str = FILE_URL, *, client: httpx.Client) -> bytes:
    """Download the workbook (streamed, size-capped) and check its signature."""
    with client.stream("GET", url, headers={"User-Agent": USER_AGENT}) as response:
        response.raise_for_status()
        chunks: list[bytes] = []
        size = 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > MAX_DOWNLOAD_BYTES:
                raise ShillerFormatError("the download is larger than the size cap")
            chunks.append(chunk)
    payload = b"".join(chunks)
    if not payload.startswith(OLE_MAGIC):
        raise ShillerFormatError(
            "the download is not an old Excel workbook (.xls); the link may have moved: "
            f"check {PAGE_URL}"
        )
    return payload


def fetch_market_bars(client: httpx.Client) -> pl.DataFrame:
    """``MKT_RF`` as a daily price index, from the French daily factor files."""
    raw = french.fetch("daily", client=client)
    parsed = {k: french.parse_factor_file(french.unzip_csv(p)) for k, p in raw.items()}
    bars = french.to_bars(parsed, "daily")
    return bars.filter(pl.col("instrument_id") == INSTRUMENT)


def make_card(dataset_id: str, *, lag_months: int, last_month: str) -> DataCard:
    issues = [
        "LOOK-AHEAD IN THE SOURCE: Shiller interpolates quarterly S&P earnings and "
        "dividends to months linearly, so a month's figure uses the next quarter's total, "
        "published weeks to months later; recent months are estimates. The knowledge rule "
        f"delays every value by {lag_months} months to cover this; it is an assumption.",
        "REVISED, NO VINTAGES: every value is the vintage of the download; earlier "
        "versions of the file are not kept by the source.",
        "TWO MARKETS: returns are the French MKT_RF (all CRSP US stocks, value-weighted, in "
        "excess of the one-month bill); CAPE describes the S&P Composite. They move closely "
        "together but are not the same portfolio.",
        "Monthly valuation on daily bars: a feature holds its last knowable monthly value "
        "between updates.",
        "MKT_RF bars carry the caveats of french_factor_prices_daily (a paper portfolio; "
        "known at the close by assumption; revised by CRSP).",
        f"Format checked against the live site on {CHECKED}; file read ran to {last_month}.",
    ]
    return DataCard(
        dataset_id=dataset_id,
        description=(
            "The US stock market in excess of the bill rate (daily, Kenneth R. French Data "
            "Library) with Robert Shiller's monthly valuation series as features: CAPE, "
            "total-return CAPE, the 10-year rate, CPI, and S&P price, dividends and earnings."
        ),
        source=(
            f"Robert J. Shiller, {PAGE_URL} (ie_data.xls), and the Kenneth R. French Data "
            f"Library ({french.INDEX_URL})"
        ),
        licence=(
            "Shiller: no licence or terms stated, a disclaimer only (use at your own risk; "
            "not investment advice); cite Irrational Exuberance, as updated. French: "
            "copyright Fama and French, no licence stated. Used locally for research, not "
            "redistributed and not committed."
        ),
        asset_class="equity_index",
        frequency="1d",
        periods_per_year=252.0,
        knowledge_time_rule=(
            "bars: one hour after the US close (as french_factor_prices_daily); valuation "
            f"features: 00:00 UTC on the first day after {lag_months} months have passed "
            "since the end of their month (assumed)"
        ),
        knowledge_time_assumed=True,
        survivorship_free=True,
        survivorship_note="MKT_RF is built from CRSP, which includes delisted stocks",
        adjustment=(
            "MKT_RF is an index compounded from published excess returns; Shiller's series "
            "as published (GS10 converted from percent to decimal)."
        ),
        known_issues=issues,
    )


def ingest(
    store: DataStore,
    *,
    dataset_id: str = DATASET_ID,
    url: str = FILE_URL,
    lag_months: int = LAG_MONTHS,
    client: httpx.Client | None = None,
    cache_dir: Path | None = None,
    now: datetime | None = None,
    market_bars: pl.DataFrame | None = None,
) -> Manifest:
    """Download Shiller's workbook (and the French market unless ``market_bars`` is
    given), and register one snapshot of market bars with valuation features."""
    now = now or utc_now()
    own = client is None
    client = client or httpx.Client(timeout=60.0, follow_redirects=False)
    try:
        payload = fetch(url, client=client)
        months = parse_rows(read_sheet(payload))
        bars = market_bars if market_bars is not None else fetch_market_bars(client)
    finally:
        if own:
            client.close()
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "ie_data.xls").write_bytes(payload)
    features = to_features(months, lag_months=lag_months, now=now)
    last = months[-1]
    card = make_card(dataset_id, lag_months=lag_months, last_month=f"{last.year}-{last.month:02d}")
    return store.write_snapshot(
        card,
        {"bars": bars, "features": features},
        adapter="shiller-valuation-v1",
        source_params={"url": url, "lag_months": lag_months, "checked": CHECKED},
    )
