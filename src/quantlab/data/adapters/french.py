# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""US research factor returns from the Kenneth R. French Data Library.

Checked against the live site on 2026-12-09
-------------------------------------------
- Index page: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Files (zipped CSV, one ``.csv`` member each), all under
  ``https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/``:

  ====================================== ============================================
  ``F-F_Research_Data_Factors_CSV.zip``            monthly Mkt-RF, SMB, HML, RF (from 192607)
  ``F-F_Research_Data_Factors_daily_CSV.zip``      daily, same columns (from 19260701)
  ``F-F_Research_Data_5_Factors_2x3_CSV.zip``      monthly Mkt-RF, SMB, HML, RMW, CMA, RF (from 196307)
  ``F-F_Research_Data_5_Factors_2x3_daily_CSV.zip`` daily, same columns (from 19630701)
  ``F-F_Momentum_Factor_CSV.zip``                  monthly Mom
  ``F-F_Momentum_Factor_daily_CSV.zip``            daily Mom
  ====================================== ============================================

- Format, as downloaded that day (CRLF line ends, ASCII): a few lines of free text
  ("This file was created using the 202610 CRSP database. ..."), a header line that
  starts with a comma (``,Mkt-RF,SMB,HML,RF``), then one line per period whose first
  field is ``YYYYMMDD`` (daily) or ``YYYYMM`` (monthly) followed by the returns **in
  percent**. Monthly files continue, after a blank line, with a second section headed
  "Annual Factors: January-December" (a new header and rows keyed by a four-digit year),
  which this adapter does not read. Every file ends with a blank line and
  "Copyright 2026 Eugene F. Fama and Kenneth R. French".
- Missing values: the momentum files say "Missing data are indicated by -99.99 or -999."
  The same convention is applied to every file. No missing code occurred in any of the
  six files on the day they were checked.
- The 3-factor and 5-factor files agree exactly on Mkt-RF, HML and RF on every common
  day, and differ on SMB on most days (the 5-factor SMB averages three 2x3 sorts).
  Both are stored: ``SMB`` from the 3-factor file, ``SMB5`` from the 5-factor file.
- Terms: the index page and each file carry "Copyright ... Eugene F. Fama and Kenneth R.
  French". Neither the index page nor the faculty home page states a licence, terms of
  use, a citation requirement or a rule about automated access. The data card records
  exactly that; nothing is redistributed.
- Revisions: the index page says "Historical returns can change, for example, if CRSP
  revises its database", and lists several changes of method (2012 market return, 2015
  shares outstanding and daily methods, 2016 and 2020 book equity, 2018 profitability,
  2021 CRSP-Compustat links, 2025 move to CRSP's new file format). The library keeps no
  vintages: each download is the current vintage of the whole history.
- The files held data to 30 October 2026 on 9 December 2026 (created from the "202610
  CRSP database"), so a month's data was not yet posted nine days into the second month
  after it. The posting date itself is not published.

Re-check the index page before changing anything here.

Stored form
-----------
One ``macro`` table. ``series_id`` is one of ``MKT_RF``, ``SMB``, ``HML``, ``RMW``,
``CMA``, ``MOM``, ``RF`` (and ``SMB5``, see above); ``value`` is a decimal return
(``0.0123`` for 1.23%), i.e. the file's figure divided by 100.

``event_time`` is 21:00 UTC on the observation's date (at or after the New York close
all year, and the convention the other daily datasets use). A monthly observation is
dated on the last calendar day of its month.

Knowledge time (assumed)
------------------------
The source publishes no release times, so a fixed conservative rule is applied and the
dataset is flagged ``knowledge_time_assumed``: an observation in calendar month M
becomes knowable at 00:00 UTC on the first day of month M + ``lag_months`` + 1, with
``lag_months = 2`` by default (the end of the second month after M). Daily and monthly
files are both refreshed about once a month, so the same rule serves both. The rule is
consistent with the one observation available (above) and is otherwise an assumption.

It does **not** make the data point-in-time: the values are today's vintage, including
every later CRSP correction and change of method, stamped as if that vintage had been
known then. A factor regression on them answers "what exposure does this return series
have to the factors as currently defined", not "what would a researcher have measured
at the time".

Nothing downloaded is executed. The zip is opened in memory with the standard library,
exactly one ``.csv`` member is read, and both the download and the unpacked size are
capped.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx
import polars as pl

from quantlab.data import schemas
from quantlab.data.card import DataCard
from quantlab.data.store import DataStore, Manifest
from quantlab.domain.timeutil import to_us

Frequency = Literal["daily", "monthly"]

INDEX_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html"
BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
CHECKED = "2026-12-09"
USER_AGENT = "quantlab-research"
MAX_ZIP_BYTES = 20 * 1024 * 1024
MAX_CSV_BYTES = 50 * 1024 * 1024
LAG_MONTHS = 2
EVENT_HOUR_UTC = 21
MISSING_AT_OR_BELOW = -99.99  # "Missing data are indicated by -99.99 or -999."

FILES: dict[str, dict[str, str]] = {
    "daily": {
        "ff3": "F-F_Research_Data_Factors_daily_CSV.zip",
        "ff5": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
        "mom": "F-F_Momentum_Factor_daily_CSV.zip",
    },
    "monthly": {
        "ff3": "F-F_Research_Data_Factors_CSV.zip",
        "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
        "mom": "F-F_Momentum_Factor_CSV.zip",
    },
}
# Which columns of which file become which series (column names compared upper-cased).
COLUMNS: dict[str, dict[str, str]] = {
    "ff3": {"MKT-RF": "MKT_RF", "SMB": "SMB", "HML": "HML", "RF": "RF"},
    "ff5": {"RMW": "RMW", "CMA": "CMA", "SMB": "SMB5"},
    "mom": {"MOM": "MOM"},
}
SERIES = ("MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF", "SMB5")
_PERIOD_DIGITS = {"daily": 8, "monthly": 6}
_FREQ_CODE = {"daily": "1d", "monthly": "1mo"}
_PERIODS_PER_YEAR = {"daily": 252.0, "monthly": 12.0}


class FrenchFormatError(ValueError):
    """The downloaded file is not in the format this adapter was checked against."""


@dataclass(frozen=True)
class FactorRow:
    """One observation: ``period`` is ``YYYYMMDD`` or ``YYYYMM``, ``column`` the file's
    own column name, ``value`` a decimal return (percent divided by 100)."""

    period: str
    column: str
    value: float


@dataclass(frozen=True)
class ParsedFile:
    frequency: Frequency
    columns: tuple[str, ...]
    rows: tuple[FactorRow, ...]
    n_missing: int  # cells coded as missing and dropped
    preamble: str  # the free text above the header (names the CRSP vintage)


def parse_factor_file(text: str) -> ParsedFile:
    """Parse one file of the library. Pure: no I/O.

    Reads the first table only: from the first header line (a line starting with a
    comma) to the first line that is not a data row. Everything before the header and
    everything after the table (the annual section of monthly files, the copyright
    line) is skipped. Percent becomes decimal; cells at or below -99.99 are missing and
    dropped. A malformed data row raises :class:`FrenchFormatError`; nothing is guessed.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header_at = next((i for i, line in enumerate(lines) if line.lstrip().startswith(",")), None)
    if header_at is None:
        raise FrenchFormatError("no header line (a line starting with a comma) was found")
    columns = tuple(c.strip() for c in lines[header_at].split(",")[1:])
    if not columns or any(not c for c in columns) or len(set(columns)) != len(columns):
        raise FrenchFormatError(f"unusable header line: {lines[header_at]!r}")
    rows: list[FactorRow] = []
    digits: int | None = None
    n_missing = 0
    for line in lines[header_at + 1 :]:
        cells = [c.strip() for c in line.split(",")]
        key = cells[0]
        if not (key.isascii() and key.isdigit() and len(key) in (6, 8)):
            break  # blank line, the annual section, or the copyright notice
        if digits is None:
            digits = len(key)
        elif len(key) != digits:
            raise FrenchFormatError(f"period '{key}' has a different length from the rows above")
        if len(cells) != len(columns) + 1:
            raise FrenchFormatError(
                f"row '{key}' has {len(cells) - 1} values, expected {len(columns)}"
            )
        _period_date(key)  # a real calendar date, or a format error
        for column, cell in zip(columns, cells[1:], strict=True):
            try:
                percent = float(cell)
            except ValueError:
                raise FrenchFormatError(f"row '{key}', column '{column}': {cell!r}") from None
            if percent != percent or percent in (float("inf"), float("-inf")):
                raise FrenchFormatError(f"row '{key}', column '{column}': non-finite value")
            if percent <= MISSING_AT_OR_BELOW:
                n_missing += 1
                continue
            rows.append(FactorRow(key, column, percent / 100.0))
    if digits is None:
        raise FrenchFormatError("the table under the header has no data rows")
    keys = [r.period for r in rows if r.column == rows[0].column]
    if keys != sorted(set(keys)):
        raise FrenchFormatError("periods are not strictly increasing")
    return ParsedFile(
        frequency="daily" if digits == 8 else "monthly",
        columns=columns,
        rows=tuple(rows),
        n_missing=n_missing,
        preamble=" ".join(s.strip() for s in lines[:header_at] if s.strip()),
    )


def parse_factor_csv(text: str) -> list[FactorRow]:
    """The observations of one file (see :func:`parse_factor_file`)."""
    return list(parse_factor_file(text).rows)


def _period_date(period: str) -> date:
    """The observation's date: the day itself, or the last calendar day of the month."""
    try:
        if len(period) == 8:
            return date(int(period[:4]), int(period[4:6]), int(period[6:]))
        year, month = int(period[:4]), int(period[4:6])
        nxt = date(year + month // 12, month % 12 + 1, 1)
        if not 1 <= month <= 12:
            raise ValueError
        return nxt - timedelta(days=1)
    except ValueError:
        raise FrenchFormatError(f"'{period}' is not a calendar period") from None


def event_time(period: str) -> datetime:
    d = _period_date(period)
    return datetime(d.year, d.month, d.day, EVENT_HOUR_UTC, tzinfo=UTC)


def knowledge_time(period: str, *, lag_months: int = LAG_MONTHS) -> datetime:
    """00:00 UTC on the first day of month M + ``lag_months`` + 1, for an observation in
    month M (module docstring: assumed, conservative, not published by the source)."""
    if lag_months < 1:
        raise ValueError("lag_months must be at least 1: the library is never updated sooner")
    d = _period_date(period)
    index = d.year * 12 + (d.month - 1) + lag_months + 1
    return datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC)


def to_macro(
    parsed: dict[str, ParsedFile], frequency: Frequency, *, lag_months: int = LAG_MONTHS
) -> pl.DataFrame:
    """The standard ``macro`` table from the parsed files (keys ``ff3``, ``ff5``, ``mom``)."""
    series: list[str] = []
    event_us: list[int] = []
    know_us: list[int] = []
    values: list[float] = []
    for key, mapping in COLUMNS.items():
        if key not in parsed:
            raise FrenchFormatError(f"file '{key}' is missing")
        file = parsed[key]
        if file.frequency != frequency:
            raise FrenchFormatError(
                f"file '{key}' holds {file.frequency} data, expected {frequency}"
            )
        have = {c.upper() for c in file.columns}
        absent = sorted(set(mapping) - have)
        if absent:
            raise FrenchFormatError(f"file '{key}' lacks columns {absent}; it has {file.columns}")
        times: dict[str, tuple[int, int]] = {}
        for row in file.rows:
            target = mapping.get(row.column.upper())
            if target is None:
                continue
            if row.period not in times:
                times[row.period] = (
                    to_us(event_time(row.period)),
                    to_us(knowledge_time(row.period, lag_months=lag_months)),
                )
            series.append(target)
            event_us.append(times[row.period][0])
            know_us.append(times[row.period][1])
            values.append(row.value)

    def ts(us: list[int]) -> pl.Series:
        return pl.Series(us, dtype=pl.Int64).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")

    return pl.DataFrame(
        {
            "series_id": pl.Series(series, dtype=pl.String),
            "event_time": ts(event_us),
            "value": pl.Series(values, dtype=pl.Float64),
            "knowledge_time": ts(know_us),
        },
        schema=schemas.MACRO,
    ).sort(schemas.SORT_KEYS["macro"])


def unzip_csv(payload: bytes) -> str:
    """The text of the single ``.csv`` member of a zip held in memory."""
    if len(payload) > MAX_ZIP_BYTES:
        raise FrenchFormatError("download exceeds the size cap")
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            members = [i for i in zf.infolist() if not i.is_dir()]
            if len(members) != 1 or not members[0].filename.lower().endswith(".csv"):
                names = [i.filename for i in members]
                raise FrenchFormatError(f"expected one .csv file in the archive, found {names}")
            if members[0].file_size > MAX_CSV_BYTES:
                raise FrenchFormatError("the archived file exceeds the size cap")
            with zf.open(members[0]) as fh:
                raw = fh.read(MAX_CSV_BYTES + 1)
    except zipfile.BadZipFile as exc:
        raise FrenchFormatError(f"not a zip archive: {exc}") from None
    if len(raw) > MAX_CSV_BYTES:
        raise FrenchFormatError("the archived file exceeds the size cap")
    return raw.decode("utf-8", errors="replace")


def fetch(frequency: Frequency = "daily", *, client: httpx.Client) -> dict[str, bytes]:
    """Download the three zip files for a frequency (keys ``ff3``, ``ff5``, ``mom``).

    Plain GETs with an honest User-Agent; the body is streamed and refused beyond
    ``MAX_ZIP_BYTES``. Any HTTP error raises before anything is parsed or stored.
    """
    if frequency not in FILES:
        raise ValueError(f"frequency must be one of {sorted(FILES)}")
    out: dict[str, bytes] = {}
    for key, name in FILES[frequency].items():
        with client.stream(
            "GET", f"{BASE_URL}/{name}", headers={"User-Agent": USER_AGENT}
        ) as response:
            response.raise_for_status()
            chunks: list[bytes] = []
            size = 0
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > MAX_ZIP_BYTES:
                    raise FrenchFormatError(f"{name}: download exceeds the size cap")
                chunks.append(chunk)
        out[key] = b"".join(chunks)
    return out


def make_card(
    dataset_id: str,
    frequency: Frequency,
    *,
    lag_months: int = LAG_MONTHS,
    vintage_notes: tuple[str, ...] = (),
    n_missing: int = 0,
) -> DataCard:
    issues = [
        "REVISED, NO VINTAGES: the library says historical returns can change when CRSP revises "
        "its database, and it has changed its methods several times; only the current vintage "
        "is published. Every value here is the vintage of the download, so regressions on it "
        "use figures that were not all available at the time.",
        "Research factors built after the fact with definitions that are stable in hindsight "
        "(portfolio sorts on size, book-to-market, profitability, investment and prior return); "
        "they are paper portfolios before costs, not investable returns.",
        "US factors only (NYSE, AMEX and NASDAQ stocks in CRSP). They are not a benchmark for "
        "other markets or asset classes.",
        "SMB is the three-factor file's SMB; SMB5 is the five-factor file's (a different "
        "construction). A five-factor regression in the published sense uses SMB5.",
        "RMW and CMA start in July 1963; the other series in July 1926 (MOM a little later).",
        f"Format, URLs and notices checked against the live site on {CHECKED}; single source, "
        "no cross-check.",
    ]
    if frequency == "monthly":
        issues.append("Monthly observations are dated on the last calendar day of the month.")
    if n_missing:
        issues.append(f"{n_missing} cells coded as missing (-99.99 or -999) were dropped.")
    issues.extend(f"Source file note: {note}" for note in vintage_notes)
    return DataCard(
        dataset_id=dataset_id,
        description=(
            f"Fama/French US research factor returns, {frequency}: market excess return, SMB, "
            "HML, RMW, CMA, momentum and the one-month Treasury bill rate, as decimal returns."
        ),
        source=f"Kenneth R. French Data Library ({INDEX_URL}); zipped CSV files under {BASE_URL}/",
        licence=(
            "Copyright Eugene F. Fama and Kenneth R. French (the notice on the index page and in "
            f"each file, read {CHECKED}). The site states no licence, terms of use or rule on "
            "automated access. Downloaded for personal research, cached locally, not "
            "redistributed and not committed."
        ),
        asset_class="factor_returns",
        frequency=_FREQ_CODE[frequency],
        periods_per_year=_PERIODS_PER_YEAR[frequency],
        knowledge_time_rule=(
            f"an observation in month M is treated as knowable from 00:00 UTC on the first day "
            f"of month M+{lag_months + 1} (the end of month M+{lag_months}); the source gives no "
            "release times and no vintages, so this is a fixed conservative lag applied to the "
            "current vintage"
        ),
        knowledge_time_assumed=True,
        survivorship_free=True,
        survivorship_note="built by the source from CRSP, which includes delisted stocks",
        adjustment="Returns as published, converted from percent to decimal; no prices.",
        known_issues=issues,
    )


def ingest(
    store: DataStore,
    *,
    frequency: Frequency = "daily",
    dataset_id: str | None = None,
    lag_months: int = LAG_MONTHS,
    client: httpx.Client | None = None,
    cache_dir: Path | None = None,
    prices_dataset_id: str | None = None,
) -> Manifest:
    """Fetch, parse, validate and register a snapshot of the factor returns.

    With ``prices_dataset_id`` (daily only), the same download also registers the
    factors as price indices under that id (``to_bars``, ``price_card``).

    ``dataset_id`` defaults to ``french_factors_daily`` or ``french_factors_monthly``.
    The holdout boundary is set by the store's policy at first ingest, as for any
    dataset. Raw archives are cached under ``cache_dir`` if given (not committed, not
    redistributed).
    """
    if frequency not in FILES:
        raise ValueError(f"frequency must be one of {sorted(FILES)}")
    dataset_id = dataset_id or f"french_factors_{frequency}"
    own = client is None
    client = client or httpx.Client(timeout=60.0, follow_redirects=False)
    try:
        raw = fetch(frequency, client=client)
    finally:
        if own:
            client.close()
    parsed = {key: parse_factor_file(unzip_csv(payload)) for key, payload in raw.items()}
    macro = to_macro(parsed, frequency, lag_months=lag_months)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for key, payload in raw.items():
            (cache_dir / FILES[frequency][key]).write_bytes(payload)
    notes = tuple(
        f"{FILES[frequency][key]}: {parsed[key].preamble[:200]}" for key in sorted(parsed)
    )
    card = make_card(
        dataset_id,
        frequency,
        lag_months=lag_months,
        vintage_notes=notes,
        n_missing=sum(p.n_missing for p in parsed.values()),
    )
    if prices_dataset_id is not None:
        store.write_snapshot(
            price_card(prices_dataset_id, vintage_notes=notes),
            {"bars": to_bars(parsed, frequency)},
            adapter="french-factor-prices-v1",
            source_params={"from": "daily factor files", "checked": CHECKED},
        )
    return store.write_snapshot(
        card,
        {"macro": macro},
        adapter="french-factors-v1",
        source_params={
            "frequency": frequency,
            "lag_months": lag_months,
            "files": dict(FILES[frequency]),
            "checked": CHECKED,
        },
    )


# ----------------------------------------------------------------- factors as prices

#: Factors offered as tradable price series (SMB5 is left out: one SMB is enough).
PRICE_SERIES = ("MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM")
#: The factors are treated as known at the close plus this margin (see price_card).
PRICE_KNOWLEDGE_MARGIN = timedelta(hours=1)
NOMINAL_VOLUME = 1e12  # no real volume: large enough that liquidity limits never bind


def to_bars(parsed: dict[str, ParsedFile], frequency: Frequency) -> pl.DataFrame:
    """Each factor in ``PRICE_SERIES`` as a price index: 100 compounded by its returns
    (excess or long-short returns, so a holding of it is self-financing). Open, high and
    low equal the close. A missing value leaves a gap (no bar) and the index carries on
    from the last close."""
    if frequency != "daily":
        raise FrenchFormatError("factor price series are built from the daily files only")
    by_series: dict[str, dict[str, float]] = {s: {} for s in PRICE_SERIES}
    for key, mapping in COLUMNS.items():
        for row in parsed[key].rows:
            target = mapping.get(row.column.upper())
            if target in by_series:
                by_series[target][row.period] = row.value
    frames = []
    for series, values in by_series.items():
        periods = sorted(values)
        if not periods:
            raise FrenchFormatError(f"no {series} values in the files")
        ret = pl.Series([values[p] for p in periods], dtype=pl.Float64)
        close = (ret + 1.0).cum_prod() * 100.0
        events = [to_us(event_time(p)) for p in periods]
        known = [to_us(event_time(p) + PRICE_KNOWLEDGE_MARGIN) for p in periods]

        def ts(us: list[int]) -> pl.Series:
            return pl.Series(us, dtype=pl.Int64).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")

        frames.append(
            pl.DataFrame(
                {
                    "instrument_id": [series] * len(periods),
                    "event_time": ts(events),
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": pl.Series([NOMINAL_VOLUME] * len(periods), dtype=pl.Float64),
                    "knowledge_time": ts(known),
                },
                schema=schemas.BARS,
            )
        )
    return pl.concat(frames).sort(schemas.SORT_KEYS["bars"])


def price_card(dataset_id: str, *, vintage_notes: tuple[str, ...] = ()) -> DataCard:
    issues = [
        "PAPER PORTFOLIOS, NOT INSTRUMENTS: each series is a factor's daily return "
        "compounded into an index (MKT_RF is the US market in excess of the one-month "
        "Treasury bill; the others are long-short portfolios). None can be bought as such; "
        "an index fund or futures position only approximates MKT_RF. Costs in a spec are "
        "an assumption about that approximation.",
        "KNOWLEDGE TIME ASSUMED AT THE CLOSE: a value is treated as known one hour after "
        "the US close of its day, as a market index is. The library itself publishes with "
        "a delay of a month or more (the companion factor dataset assumes two), and its "
        "values are today's revision of the history. For MKT_RF the difference from a "
        "real-time market index is small; for the long-short factors it is a stronger "
        "assumption.",
        "REVISED, NO VINTAGES: every value is the vintage of the download (CRSP revisions "
        "and changes of method are applied to the whole history).",
        "No volume or intraday range: open, high and low equal the close; volume is a "
        "nominal constant, so participation caps and impact costs do not bind.",
        "US factors only.",
        f"Format checked against the live site on {CHECKED}; single source, no cross-check.",
    ]
    issues.extend(f"Source file note: {note}" for note in vintage_notes)
    return DataCard(
        dataset_id=dataset_id,
        description=(
            "Fama/French US research factors as daily price indices (MKT_RF, SMB, HML, RMW, "
            "CMA, MOM), for strategies that hold a factor, such as volatility timing of the "
            "market (Moreira and Muir 2017)."
        ),
        source=f"Kenneth R. French Data Library ({INDEX_URL}); zipped CSV files under {BASE_URL}/",
        licence=(
            "Copyright Eugene F. Fama and Kenneth R. French. The site states no licence, terms "
            "of use or rule on automated access. Derived locally for personal research, not "
            "redistributed and not committed."
        ),
        asset_class="factor_portfolios",
        frequency="1d",
        periods_per_year=252.0,
        knowledge_time_rule=(
            "one hour after the US close of the observation's day (assumed: the source "
            "publishes later, but a market index is observable at the close)"
        ),
        knowledge_time_assumed=True,
        survivorship_free=True,
        survivorship_note="built by the source from CRSP, which includes delisted stocks",
        adjustment="Indices compounded from published returns (percent / 100); no prices exist.",
        known_issues=issues,
    )
