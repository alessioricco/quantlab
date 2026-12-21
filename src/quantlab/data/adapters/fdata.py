# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Market bars from FinancialData, the owner's market-data warehouse (ADR 0015).

FinancialData downloads, stores and checks market data; quantlab only reads it. Rules
(``../FinancialData/docs/DATA_ACCESS.md``, checked 2026-12-21): never download market data
here, never write anything under ``$FD_DATA_ROOT``, read through ``fdata.bars.read_bars``,
read what a series says about itself before trusting it, and report data problems to the
owner instead of fixing them. Since FinancialData a7c6b3a (2026-12-21) a series' checks,
notes, status (enabled in ``datasets.csv``, last sync, bars behind) and provenance (content
hash, fdata version, git commit) come from ``fdata.access.series_info``, and
``fdata.access.capabilities`` says what a checkout offers: an older one is refused. This module is the only one in quantlab that imports ``fdata``
(an import-linter contract enforces it), and it imports it lazily, so quantlab runs where
FinancialData is not installed (CI).

FinancialData's bars contract (its ``docs/AGENTS.md`` section 4, checked 2026-12-21):
``open_time``, ``close_time`` (UTC; the bar's end, exclusive: ``open_time`` + one bar),
OHLC as traded (never split- or dividend-adjusted), ``volume``, ``captured_at``,
``revision``; closed bars only; no gaps filled. Daily bars of exchange-traded series are
stamped at the session open, so a US session's ``close_time`` is the next day's open time
(13:30 or 14:30 UTC): later than the real close, conservative for "as of".

Mapping into quantlab's ``bars`` table:

* ``instrument_id`` = ``<source>:<symbol>`` (``binance:BTCUSDT``, ``yahoo:^GSPC``): the
  source stays in the name, because BTC on two exchanges is two instruments.
* ``event_time`` = FinancialData's ``close_time``.
* ``knowledge_time`` = ``close_time`` plus the margin quantlab's own adapters declare:
  one minute for exchange crypto bars (as ``binance``), 15 minutes for Yahoo (as
  ``yahoo``). Never earlier than ``close_time``.
* A bar whose ``close_time`` is after ``now`` is dropped (FinancialData stores only closed
  bars; this is a guard, and the card counts any drop).
* Values are never changed. A bar that quantlab's validation would reject (high below
  max(open, close), low above min(open, close), a non-positive or non-finite price,
  negative volume) stops the ingest with the list, to be reported to the owner; with
  ``exclude_inconsistent`` those bars are left out and listed in the card.

Splits and dividends (``fdata.events.read_events``, FinancialData commit 9f51d2f,
2026-12-21) become quantlab ``corporate_actions``, so prices stay as traded and are adjusted
as of the clock. FinancialData stamps an event's ``ex_time`` at its ex-date session's open,
the same instant the previous daily bar closes; quantlab applies an action to the first bar
with ``event_time >= ex_date``, so ``ex_date`` is the ``close_time`` of the first bar that
*opens* at or after ``ex_time`` (passing ``ex_time`` through would move a Tuesday split onto
Monday's bar). ``knowledge_time`` = ``ex_time``: known from the ex-date on, as FinancialData
says. A split's ``value`` is its ratio (new shares per old), a dividend's its amount as paid
then. Events with no bar opening at or after them, or not reached at ``now``, are left out
and counted in the card.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import polars as pl

from quantlab.clock import utc_now
from quantlab.data import schemas
from quantlab.data.card import DataCard
from quantlab.data.markets import holdout_cap
from quantlab.data.store import DataStore, Manifest
from quantlab.domain.timeutil import ensure_utc

ADAPTER = "fdata-v1"
CRYPTO_SOURCES = ("binance", "bybit", "coinbase", "kraken")
YAHOO = "yahoo"
KNOWLEDGE_MARGIN = {"crypto": timedelta(minutes=1), "yahoo": timedelta(minutes=15)}
_MARGIN_WORDS = {"crypto": "one minute", "yahoo": "15 minutes"}
PERIODS_PER_YEAR = {
    "crypto": {"1h": 365.0 * 24, "4h": 365.0 * 6, "1d": 365.0, "1w": 365.0 / 7},
    "yahoo": {"1d": 252.0, "1w": 52.0},
}
FD_SCHEMA = pl.Schema(
    {
        "open_time": pl.Datetime("us", "UTC"),
        "close_time": pl.Datetime("us", "UTC"),
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "volume": pl.Float64,
        "revision": pl.Int64,
    }
)
EVENTS_SCHEMA = pl.Schema(
    {
        "kind": pl.String,
        "ex_time": pl.Datetime("us", "UTC"),
        "ratio": pl.Float64,
        "amount": pl.Float64,
    }
)
_SOURCE = re.compile(r"^[a-z][a-z0-9_]*$")
_TOL = 1e-9  # the same tolerance as quantlab's validation of high and low


class FdataError(ValueError):
    """A FinancialData series cannot be ingested as asked; the message says why."""


@dataclass(frozen=True, order=True)
class SeriesRef:
    """One FinancialData series: ``SOURCE:SYMBOL:TF``, the symbol as the source writes it."""

    source: str
    symbol: str
    tf: str

    @classmethod
    def parse(cls, text: str) -> SeriesRef:
        parts = text.strip().split(":")
        if len(parts) < 3:
            raise FdataError(f"'{text}' is not SOURCE:SYMBOL:TF, e.g. binance:BTCUSDT:1d")
        source, symbol, tf = parts[0], ":".join(parts[1:-1]), parts[-1]
        if (
            not _SOURCE.match(source)
            or not symbol
            or not tf
            or any(c.isspace() for c in text.strip())
        ):
            raise FdataError(f"'{text}' is not SOURCE:SYMBOL:TF, e.g. binance:BTCUSDT:1d")
        if source not in (*CRYPTO_SOURCES, YAHOO):
            raise FdataError(
                f"unknown FinancialData source '{source}'; sources: "
                + ", ".join((*CRYPTO_SOURCES, YAHOO))
            )
        return cls(source, symbol, tf)

    @property
    def label(self) -> str:
        return f"{self.source}:{self.symbol}:{self.tf}"

    @property
    def instrument_id(self) -> str:
        return f"{self.source}:{self.symbol}"

    @property
    def family(self) -> str:
        return "yahoo" if self.source == YAHOO else "crypto"


@dataclass(frozen=True)
class FdSeries:
    """A series as read: bars in :data:`FD_SCHEMA`, FinancialData's card of it
    (``fdata.access.series_info``: checks, notes, status, provenance), and its splits and
    dividends in :data:`EVENTS_SCHEMA` (empty for crypto)."""

    bars: pl.DataFrame
    info: dict[str, Any]
    events: pl.DataFrame


class WarehouseLike(Protocol):
    def read(self, ref: SeriesRef) -> FdSeries: ...

    def provenance(self) -> dict[str, Any]: ...


def missing_message(ref: SeriesRef) -> str:
    return (
        f"FinancialData has no series {ref.label}; ask the owner to add {ref.label} to "
        "FinancialData's datasets.csv (quantlab never downloads market data itself)"
    )


def fdata_installed() -> bool:
    try:
        import fdata  # noqa: F401  # pyright: ignore[reportUnusedImport, reportMissingImports]
    except ImportError:
        return False
    return True


# What this adapter calls in fdata.access (FinancialData a7c6b3a and later).
NEEDS = ("bars", "events", "series_info", "status", "content_hash")


def _capabilities() -> dict[str, Any] | None:
    """``fdata.access.capabilities()``, or None for a checkout without it."""
    try:
        from fdata.access import capabilities  # pyright: ignore[reportMissingImports]
    except ImportError:
        return None
    return dict(capabilities())


class Warehouse:
    """Read-only access to a FinancialData warehouse through ``fdata``'s API."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        if not (self.root / "series").is_dir():
            raise FdataError(
                f"{self.root} is not a FinancialData warehouse (no series/ folder); "
                "check FD_DATA_ROOT"
            )

    def _dir(self, ref: SeriesRef) -> Path:
        from fdata.store import StoreError, series_dir  # pyright: ignore[reportMissingImports]

        try:
            return series_dir(self.root, ref.source, ref.symbol, ref.tf)
        except (StoreError, ValueError, KeyError) as exc:
            raise FdataError(f"{ref.label}: {exc}") from None

    def available(self) -> list[SeriesRef]:
        from fdata.build import iter_series  # pyright: ignore[reportMissingImports]

        return [SeriesRef(s, sym, tf) for s, sym, tf in iter_series(self.root)]

    def read(self, ref: SeriesRef) -> FdSeries:
        from fdata.access import SeriesNotFound, series_info  # pyright: ignore[reportMissingImports]
        from fdata.bars import read_bars  # pyright: ignore[reportMissingImports]
        from fdata.events import read_events  # pyright: ignore[reportMissingImports]

        sdir = self._dir(ref)
        try:
            info = series_info(ref.source, ref.symbol, ref.tf, root=self.root)
        except SeriesNotFound:
            raise FdataError(missing_message(ref)) from None
        bars = _from_pandas(read_bars(sdir), FD_SCHEMA, ("open_time", "close_time"))
        events = _from_pandas(read_events(sdir), EVENTS_SCHEMA, ("ex_time",))
        return FdSeries(bars, dict(info), events)

    def provenance(self) -> dict[str, Any]:
        caps = _capabilities() or {}
        git = caps.get("git") or {}
        return {
            "commit": git.get("commit"),
            "dirty": git.get("dirty"),
            "version": caps.get("fdata_version"),
        }


def _from_pandas(df: Any, schema: pl.Schema, times: tuple[str, ...]) -> pl.DataFrame:
    """FinancialData's pandas frame (ns times) in quantlab's polars types (us, UTC)."""
    if not len(df):
        return pl.DataFrame(schema=schema)
    out = pl.DataFrame(pl.from_pandas(df[list(schema)]))
    out = out.with_columns(pl.col(*times).dt.cast_time_unit("us").dt.convert_time_zone("UTC"))
    return out.cast(dict(schema))  # pyright: ignore[reportArgumentType]


def open_warehouse(root: Path) -> WarehouseLike:
    """The warehouse at ``root`` (the CLI passes ``FD_DATA_ROOT``); refuses a FinancialData
    checkout that lacks what this adapter reads."""
    if not fdata_installed():
        raise FdataError(
            "FinancialData is not installed: put its checkout at ../FinancialData and run "
            "`uv sync --extra fdata` (plus your other extras)"
        )
    caps = _capabilities()
    if caps is None:
        raise FdataError(
            "the FinancialData checkout is too old (no fdata.access): pull it (a7c6b3a or "
            "later) and run `uv sync --extra fdata`"
        )
    missing = [n for n in NEEDS if n not in caps.get("offers", [])]
    if missing:
        raise FdataError(
            f"the FinancialData checkout does not offer {', '.join(missing)}: pull it and "
            "run `uv sync --extra fdata`"
        )
    return Warehouse(root)


# ------------------------------------------------------------------ checks and status


def info_findings(ref: SeriesRef, info: dict[str, Any]) -> list[str]:
    """FinancialData's own checks that did not come out ``ok``, and a series that is no
    longer synced, as card lines."""
    out: list[str] = []
    for c in info.get("checks", []):
        if c.get("status") == "ok":
            continue
        detail = c.get("detail") or ""
        out.append(
            f"FinancialData check '{c.get('check')}' on {ref.label}: {c.get('status')} "
            f"({c.get('severity')}, count {c.get('count')})" + (f": {detail}" if detail else "")
        )
    listed = (info.get("status") or {}).get("in_datasets_csv")
    if listed and listed != "enabled":
        out.append(
            f"{ref.label} is {listed} in FinancialData's datasets.csv: it is no longer synced, "
            "so it gets no new bars."
        )
    return out


# ------------------------------------------------------------------ conversion


def _inconsistent(bars: pl.DataFrame) -> pl.Expr:
    prices = ["open", "high", "low", "close"]
    return (
        pl.any_horizontal(
            [pl.col(c).is_null() | ~pl.col(c).is_finite() for c in [*prices, "volume"]]
        )
        | pl.any_horizontal([pl.col(c) <= 0 for c in prices])
        | (pl.col("high") < pl.max_horizontal("open", "close") * (1 - _TOL))
        | (pl.col("low") > pl.min_horizontal("open", "close") * (1 + _TOL))
        | (pl.col("volume") < 0)
    )


def _day(t: datetime) -> str:
    return t.isoformat()


def to_bars(
    series: dict[SeriesRef, pl.DataFrame], *, now: datetime, exclude_inconsistent: bool = False
) -> tuple[pl.DataFrame, list[str]]:
    """quantlab bars for the given series, and the notes the card must carry."""
    now = ensure_utc(now)
    notes: list[str] = []
    frames: list[pl.DataFrame] = []
    refused: list[str] = []
    for ref, raw in sorted(series.items()):
        margin = KNOWLEDGE_MARGIN[ref.family]
        b = raw.sort("close_time")
        open_bars = b.filter(pl.col("close_time") > now).height
        if open_bars:
            b = b.filter(pl.col("close_time") <= now)
            notes.append(f"{ref.label}: {open_bars} bars not closed at ingest time were dropped.")
        bad = b.filter(_inconsistent(b))
        if bad.height:
            when = ", ".join(_day(t) for t in bad["close_time"].head(10).to_list())
            more = f" and {bad.height - 10} more" if bad.height > 10 else ""
            line = f"{ref.label}: {bad.height} inconsistent bars (close_time {when}{more})"
            if exclude_inconsistent:
                b = b.filter(~_inconsistent(b))
                notes.append(
                    f"{line} excluded on ingest, values unchanged; reported to the owner as "
                    "FinancialData findings."
                )
            else:
                refused.append(line)
        frames.append(
            b.select(
                pl.lit(ref.instrument_id).alias("instrument_id"),
                pl.col("close_time").alias("event_time"),
                "open",
                "high",
                "low",
                "close",
                "volume",
                (pl.col("close_time") + margin).alias("knowledge_time"),
            )
        )
    if refused:
        raise FdataError(
            "bars that quantlab's validation rejects (high below max(open, close), low above "
            "min(open, close), a non-positive or non-finite price, or negative volume): "
            + "; ".join(refused)
            + ". quantlab does not fix data: report them to the owner (FinancialData records "
            "findings in the series' notes.md), or rerun with --exclude-inconsistent to leave "
            "those bars out, listed in the card."
        )
    out = pl.concat(frames).cast(dict(schemas.BARS))  # pyright: ignore[reportArgumentType]
    return out.select(list(schemas.BARS)).sort(schemas.SORT_KEYS["bars"]), notes


def to_corporate_actions(
    ref: SeriesRef, events: pl.DataFrame, bars: pl.DataFrame, *, now: datetime
) -> tuple[pl.DataFrame, list[str], dict[str, int]]:
    """quantlab corporate actions for one series' events (see the module docstring).

    ``bars`` are the series' FinancialData bars kept in the snapshot (``open_time``,
    ``close_time``). Returns the actions, card notes and counts for the manifest."""
    now = ensure_utc(now)
    ev = events.filter(pl.col("kind").is_in(["split", "dividend"])).sort("ex_time")
    counts = {
        "splits": int((events["kind"] == "split").sum()),
        "dividends": int((events["kind"] == "dividend").sum()),
        "used": 0,
    }
    empty = pl.DataFrame(schema=schemas.CORPORATE_ACTIONS)
    if ev.height == 0 or bars.height == 0:
        return empty, [], counts
    b = bars.sort("open_time")
    opens = b["open_time"].to_numpy()
    first_open = b["open_time"][0]
    ev = ev.filter((pl.col("ex_time") <= now) & (pl.col("ex_time") >= first_open))
    idx = opens.searchsorted(ev["ex_time"].to_numpy(), side="left")
    inside = idx < len(opens)
    notes: list[str] = []
    after = int((~inside).sum())
    if after:
        notes.append(
            f"{ref.label}: {after} events after the last bar (or not yet reached) left out."
        )
    ev = ev.filter(pl.Series(inside))
    ex_date = b["close_time"].gather(idx[inside])
    out = pl.DataFrame(
        {
            "instrument_id": [ref.instrument_id] * ev.height,
            "ex_date": ex_date,
            "kind": ev["kind"],
            "value": [  # a split's ratio (new shares per old), a dividend's amount as paid
                r if k == "split" else a
                for k, r, a in zip(ev["kind"], ev["ratio"], ev["amount"], strict=True)
            ],
            "knowledge_time": ev["ex_time"],
        }
    ).cast(dict(schemas.CORPORATE_ACTIONS))  # pyright: ignore[reportArgumentType]
    counts["used"] = out.height
    return out, notes, counts


# ------------------------------------------------------------------ card, ingest


def check_refs(refs: list[SeriesRef]) -> None:
    if not refs:
        raise FdataError("give at least one series SOURCE:SYMBOL:TF")
    if len(set(refs)) != len(refs):
        raise FdataError("a series is named twice")
    if len({r.tf for r in refs}) > 1:
        raise FdataError("a dataset has one timeframe; ingest each timeframe in its own dataset")
    if len({r.family for r in refs}) > 1:
        raise FdataError(
            "a dataset holds either crypto and Yahoo series, not both (their calendars, "
            "periods per year and knowledge margins differ); use two datasets"
        )
    family, tf = refs[0].family, refs[0].tf
    if tf not in PERIODS_PER_YEAR[family]:
        raise FdataError(
            f"timeframe '{tf}' is not supported for {family} series; use one of "
            + ", ".join(PERIODS_PER_YEAR[family])
        )


def default_dataset_id(refs: list[SeriesRef]) -> str:
    sources = {r.source for r in refs}
    if len(sources) != 1:
        raise FdataError("series from several sources: name the dataset with --dataset-id")
    return f"fd_{refs[0].source}_{refs[0].tf}"


def make_card(dataset_id: str, refs: list[SeriesRef], notes: list[str]) -> DataCard:
    family, tf = refs[0].family, refs[0].tf
    names = ", ".join(r.instrument_id for r in sorted(refs)[:20]) + (
        "..." if len(refs) > 20 else ""
    )
    sources = sorted({r.source for r in refs})
    margin = _MARGIN_WORDS[family]
    issues = [
        "Read from FinancialData, the owner's warehouse; quantlab never downloads these bars. "
        "Data problems are reported to the owner and recorded in FinancialData's notes, "
        "never fixed here.",
        "Only the series requested are included; markets that were delisted are absent.",
    ]
    if family == "crypto":
        issues += [
            "Each source is one venue: prices and volumes are that exchange's, not a "
            "consolidated market.",
            "Volume is in units of the base asset.",
        ]
        if tf == "1d":
            issues.append("Markets trade continuously; a daily bar ends at 00:00 UTC.")
        adjustment = "No corporate actions for spot crypto pairs; prices are as traded."
        asset_class = "crypto"
        rule = f"FinancialData's close_time (the bar's end) plus {margin}"
    else:
        issues += [
            "FinancialData stamps a daily exchange bar at the session open and closes it one "
            "bar later (US stocks: the next day's 13:30 or 14:30 UTC), later than the real "
            "close: conservative, so a signal from today's close is usable from tomorrow's open.",
            "Yahoo is unofficial and revises history without notice.",
        ]
        if any(r.symbol.endswith("=X") for r in refs):
            issues.append(
                "FX trades about 260 days a year; periods_per_year is the equity 252, so "
                "annualised figures for FX are understated by about 1%."
            )
        issues.append(
            "Splits and dividends are FinancialData's (from Yahoo, with Yahoo's split "
            "adjustment of dividends undone); each is known from its ex-date session's open."
        )
        adjustment = (
            "Prices as traded; FinancialData's splits and dividends are stored as corporate "
            "actions and applied as of the clock, never baked in."
        )
        asset_class = "equities/ETFs/indexes/FX"
        rule = f"FinancialData's close_time (one bar after the session open) plus {margin}"
    return DataCard(
        dataset_id=dataset_id,
        description=f"FinancialData {tf} bars from {', '.join(sources)}, instruments named "
        f"<source>:<symbol>: {names}.",
        source="FinancialData warehouse (fdata.bars.read_bars), downloaded by FinancialData "
        f"from {', '.join(sources)}",
        licence="The terms of each source apply as FinancialData records them (several allow "
        "personal use only); never redistributed.",
        asset_class=asset_class,
        frequency=tf,
        periods_per_year=PERIODS_PER_YEAR[family][tf],
        knowledge_time_rule=f"{rule}; the source gives no publication time",
        knowledge_time_assumed=True,
        survivorship_free=False,
        survivorship_note="only the series requested; delisted markets are absent",
        adjustment=adjustment,
        known_issues=[*issues, *notes],
    )


def recorded_series(store: DataStore, dataset_id: str) -> list[SeriesRef]:
    """The series a dataset's latest snapshot was built from (empty if none)."""
    if dataset_id not in store.list_datasets():
        return []
    m = store.manifest(dataset_id)
    if not m.adapter.startswith("fdata"):
        return []
    return [SeriesRef.parse(s["series"]) for s in m.source_params.get("series", [])]


def ingest(
    store: DataStore,
    *,
    series: list[SeriesRef],
    warehouse: WarehouseLike,
    dataset_id: str | None = None,
    now: datetime | None = None,
    exclude_inconsistent: bool = False,
) -> Manifest:
    """Read the series from the warehouse and register an ordinary quantlab snapshot.

    The holdout is fixed by the store on the dataset's first ingest and never moved here.
    A dataset that another adapter built is refused: fdata datasets get their own ids.
    """
    refs = sorted(series)
    check_refs(refs)
    dataset_id = dataset_id or default_dataset_id(refs)
    if dataset_id in store.list_datasets():
        adapter = store.manifest(dataset_id).adapter
        if not adapter.startswith("fdata"):
            raise FdataError(
                f"dataset '{dataset_id}' was built by '{adapter}'; FinancialData data goes in "
                "a dataset of its own (choose another --dataset-id). Existing datasets, "
                "their snapshots and holdouts stay as they are."
            )
    now = ensure_utc(now or utc_now())
    read: dict[SeriesRef, FdSeries] = {r: warehouse.read(r) for r in refs}
    for ref, s in read.items():
        if s.bars.height == 0:
            raise FdataError(
                f"FinancialData's {ref.label} has no bars; ask the owner to sync it "
                "(fdata sync), quantlab never downloads market data itself"
            )
    bars, notes = to_bars(
        {r: s.bars for r, s in read.items()}, now=now, exclude_inconsistent=exclude_inconsistent
    )
    actions: list[pl.DataFrame] = []
    event_counts: dict[SeriesRef, dict[str, int]] = {}
    for ref, s in read.items():
        kept = s.bars.filter(pl.col("close_time") <= now)
        if exclude_inconsistent:
            kept = kept.filter(~_inconsistent(kept))
        ca, ca_notes, event_counts[ref] = to_corporate_actions(ref, s.events, kept, now=now)
        notes += ca_notes
        if ca.height:
            actions.append(ca)
    findings = [line for r, s in read.items() for line in info_findings(r, s.info)]
    cap = holdout_cap(
        store,
        [r.instrument_id for r in refs],
        crypto=refs[0].family == "crypto",
        exclude=dataset_id,
    )
    if cap is not None:
        notes.append(
            f"The holdout starts no later than {cap[0].isoformat()}: {cap[1]}, so this "
            "dataset does not reopen a period locked there (set on the first ingest)."
        )
    card = make_card(dataset_id, refs, [*notes, *findings])
    tables = {"bars": bars}
    if actions:
        tables["corporate_actions"] = pl.concat(actions)
    return store.write_snapshot(
        card,
        tables,
        adapter=ADAPTER,
        holdout_not_after=cap,
        source_params={
            "financialdata": warehouse.provenance(),
            "holdout_cap": None
            if cap is None
            else {"not_after": cap[0].isoformat(), "reason": cap[1]},
            "knowledge_margin_minutes": int(KNOWLEDGE_MARGIN[refs[0].family].total_seconds() // 60),
            "exclude_inconsistent": exclude_inconsistent,
            "series": [_series_params(r, s, event_counts[r]) for r, s in read.items()],
        },
    )


def _series_params(ref: SeriesRef, s: FdSeries, events: dict[str, int]) -> dict[str, Any]:
    b = s.bars
    first: datetime = b["close_time"].min()  # pyright: ignore[reportAssignmentType]
    last: datetime = b["close_time"].max()  # pyright: ignore[reportAssignmentType]
    return {
        "series": ref.label,
        "instrument_id": ref.instrument_id,
        "bars": b.height,
        "first_close_time": first.isoformat(),
        "last_close_time": last.isoformat(),
        "revised_bars": int((b["revision"] > 0).sum()),
        "events": events,
        "content_sha256": (s.info.get("provenance") or {}).get("content_sha256"),
        "in_datasets_csv": (s.info.get("status") or {}).get("in_datasets_csv"),
    }


# ------------------------------------------------- continuing an existing dataset
#
# Option A of ADR 0015 (owner, 2026-12-21): hypotheses are frozen on a dataset by name and
# their live forecasts read its latest snapshot, so the datasets quantlab's retired
# downloaders built are continued from the warehouse in their original form: the same
# instrument names and timing rules. The parity report of 2026-12-21 found the two
# sources identical bar for bar; every continuation repeats that check on the history the
# dataset already holds, and writes nothing if any bar differs, is missing, or the
# warehouse is behind. Existing rows are kept exactly as stored; only later bars are added.

CONTINUE_ADAPTER = "fdata-continue-v1"
# Retired downloader -> its form: how its instruments map to FinancialData series and how
# it timed a bar (the rules of the retired binance.py and yahoo.py).
_FORMS = {"binance-klines-v1": "binance", "yfinance-v1": "yahoo-equity"}
_YAHOO_CLOSE = timedelta(hours=21)  # the retired Yahoo adapter's session stamp (UTC)
_CONT_TOL = 1e-9


def _form(store: DataStore, dataset_id: str) -> tuple[str, str] | None:
    """(form, timeframe) of a dataset that can be continued, else None."""
    m = store.manifest(dataset_id)
    if m.adapter in _FORMS:
        form = _FORMS[m.adapter]
        tf = str(m.source_params.get("interval", "1d")) if form == "binance" else "1d"
        return form, tf
    if m.adapter == CONTINUE_ADAPTER:
        return str(m.source_params["form"]), str(m.source_params["interval"])
    return None


def continuable(store: DataStore, dataset_id: str) -> bool:
    return dataset_id in store.list_datasets() and _form(store, dataset_id) is not None


_RETIRED_FILE = "retired.json"  # beside lockbox.json: a dataset-level record, not a snapshot's


def retired_instruments(store: DataStore, dataset_id: str) -> dict[str, str]:
    """Instruments retired from a continued dataset, with the date: from the dataset's
    ``retired.json`` and its latest snapshot (a retirement with no new bars writes no
    snapshot, since a snapshot is identified by its content)."""
    out: dict[str, str] = {}
    if dataset_id not in store.list_datasets():
        return out
    m = store.manifest(dataset_id)
    if m.adapter == CONTINUE_ADAPTER:
        out.update(m.source_params.get("retired", {}))
    path = store.root / dataset_id / _RETIRED_FILE
    if path.is_file():
        out.update(json.loads(path.read_text()))
    return dict(sorted(out.items()))


def _legacy_ref(form: str, instrument: str, tf: str) -> SeriesRef:
    return SeriesRef("binance" if form == "binance" else YAHOO, instrument, tf)


def _legacy_bars(form: str, instrument: str, raw: pl.DataFrame, now: datetime) -> pl.DataFrame:
    """FinancialData bars in the retired downloader's form (closed bars only)."""
    b = raw.filter(pl.col("close_time") <= now).sort("open_time")
    if form == "binance":
        event = pl.col("close_time")  # the scheduled bar end, as binance.py stamped it
        margin = KNOWLEDGE_MARGIN["crypto"]
    else:
        event = pl.col("open_time").dt.truncate("1d") + _YAHOO_CLOSE  # session date 21:00
        margin = KNOWLEDGE_MARGIN["yahoo"]
    return b.select(
        pl.lit(instrument).alias("instrument_id"),
        event.alias("event_time"),
        "open",
        "high",
        "low",
        "close",
        "volume",
        (event + margin).alias("knowledge_time"),
    ).cast(dict(schemas.BARS))  # pyright: ignore[reportArgumentType]


def _differences(old: pl.DataFrame, new: pl.DataFrame) -> tuple[list[str], list[str]]:
    """(missing, changed): bars of ``old`` absent from ``new``, or with other values."""
    j = old.join(new, on="event_time", how="left", suffix="_new")
    missing = j.filter(pl.col("close_new").is_null())["event_time"].to_list()
    cols = ["open", "high", "low", "close", "volume"]
    off = pl.any_horizontal(
        [
            (pl.col(c) - pl.col(f"{c}_new")).abs()
            > _CONT_TOL * pl.max_horizontal(pl.col(c).abs(), pl.lit(1.0))
            for c in cols
        ]
    ) | (pl.col("knowledge_time") != pl.col("knowledge_time_new"))
    changed = j.filter(pl.col("close_new").is_not_null() & off)
    lines = [
        f"{r['event_time'].isoformat()} (close {r['close']!r} vs {r['close_new']!r})"
        for r in changed.head(10).iter_rows(named=True)
    ]
    if changed.height > 10:
        lines.append(f"and {changed.height - 10} more")
    return [t.isoformat() for t in missing], lines


def continue_dataset(
    store: DataStore,
    dataset_id: str,
    *,
    warehouse: WarehouseLike,
    now: datetime | None = None,
    retire: list[str] | None = None,
) -> Manifest:
    """Add the warehouse's newer bars to a dataset a retired downloader built, in its own
    form, after checking that the history it holds is identical in the warehouse.

    ``retire`` names instruments FinancialData no longer keeps (the owner's choice): their
    stored history is kept exactly and they get no new bars, from now on (the choice is
    recorded in the snapshot and remembered by later continuations; it is one way, since
    bringing one back would leave a gap)."""
    if dataset_id not in store.list_datasets():
        raise FdataError(f"dataset '{dataset_id}' does not exist")
    form_tf = _form(store, dataset_id)
    if form_tf is None:
        raise FdataError(
            f"dataset '{dataset_id}' was built by '{store.manifest(dataset_id).adapter}' and "
            "cannot be continued from FinancialData; only datasets of the retired Binance "
            "and Yahoo downloaders can"
        )
    form, tf = form_tf
    prev = store.latest_snapshot(dataset_id)
    prev_manifest = store.manifest(dataset_id, prev)
    if store.has_table(dataset_id, prev, "corporate_actions"):
        raise FdataError(
            f"dataset '{dataset_id}' has splits or dividends; continuing it is not supported "
            "(the retired Yahoo rule dated them a day before the ex-date, FinancialData from "
            "the ex-date): build a new dataset with `quantlab data fdata` instead"
        )
    now = ensure_utc(now or utc_now())
    old_all = store._scan(dataset_id, prev, "bars").collect().select(list(schemas.BARS))
    names = sorted(old_all["instrument_id"].unique().to_list())
    retired = retired_instruments(store, dataset_id)
    newly: list[str] = []
    for name in retire or []:
        if name not in names:
            raise FdataError(
                f"'{name}' is not an instrument of '{dataset_id}' (it has {', '.join(names)})"
            )
        if name not in retired:
            retired[name] = now.date().isoformat()
            newly.append(name)
    if set(retired) >= set(names):
        raise FdataError(f"that would retire every instrument of '{dataset_id}'")
    kept: list[pl.DataFrame] = []
    params: list[dict[str, Any]] = []
    problems: list[str] = []
    behind: list[str] = []
    new_bars = 0
    for instrument in names:
        if instrument in retired:  # kept exactly as stored, nothing read or added
            kept.append(old_all.filter(pl.col("instrument_id") == instrument))
            continue
        ref = _legacy_ref(form, instrument, tf)
        s = warehouse.read(ref)
        if s.events.height:
            raise FdataError(
                f"{ref.label} has splits or dividends in FinancialData; continuing "
                f"'{dataset_id}' is not supported for them (build a new dataset instead)"
            )
        old = old_all.filter(pl.col("instrument_id") == instrument).sort("event_time")
        first: datetime = old["event_time"].min()  # pyright: ignore[reportAssignmentType]
        last: datetime = old["event_time"].max()  # pyright: ignore[reportAssignmentType]
        new = _legacy_bars(form, instrument, s.bars, now).filter(pl.col("event_time") >= first)
        newest: datetime | None = new["event_time"].max() if new.height else None  # pyright: ignore[reportAssignmentType]
        if newest is None or newest < last:
            ends = newest.isoformat() if newest else "no bars"
            listed = (s.info.get("status") or {}).get("in_datasets_csv")
            why = (
                f"; disabled in FinancialData's datasets.csv: if it is no longer wanted, "
                f"retire it with --retire {instrument}, or ask the owner to enable it"
                if listed == "disabled"
                else ""
            )
            behind.append(f"{ref.symbol} (ends {ends}, dataset {last.isoformat()}{why})")
            continue
        missing, changed = _differences(old, new.filter(pl.col("event_time") <= last))
        if missing:
            problems.append(
                f"{ref.label}: {len(missing)} bars of '{dataset_id}' are missing in the "
                f"warehouse ({', '.join(missing[:10])})"
            )
        if changed:
            problems.append(f"{ref.label}: bars differ from '{dataset_id}': {'; '.join(changed)}")
        later = new.filter(pl.col("event_time") > last)
        new_bars += later.height
        kept += [old, later]
        params.append(_series_params(ref, s, {"splits": 0, "dividends": 0, "used": 0}))
    if behind:
        problems.insert(
            0,
            f"the warehouse is behind '{dataset_id}' for {len(behind)} series: "
            + ", ".join(behind)
            + "; ask the owner to run fdata sync",
        )
    if problems:
        raise FdataError(
            f"'{dataset_id}' was not continued, nothing written: "
            + " | ".join(problems)
            + ". quantlab does not fix data: report differences to the owner."
        )
    card = store.card(dataset_id, prev)
    since = now.date().isoformat()
    source = card.source
    if "FinancialData" not in source:
        source = f"{source}; since {since} continued from the FinancialData warehouse"
    note = (
        "Since its continuation from FinancialData, each refresh is checked identical to the "
        "previous snapshot over the history it holds and only adds later bars, in this "
        "dataset's original form (instrument names, timing); continued from FinancialData "
        f"first on {since}."
    )
    issues = list(card.known_issues)
    if not any("continued from FinancialData" in i for i in issues):
        issues.append(note)
    for name in sorted(retired):
        if any(i.startswith(f"{name} retired on ") for i in issues):
            continue
        last_bar: datetime = old_all.filter(pl.col("instrument_id") == name)["event_time"].max()  # pyright: ignore[reportAssignmentType]
        issues.append(
            f"{name} retired on {retired[name]}: no longer kept in FinancialData (the owner's "
            f"choice); its history is kept unchanged and it has no bars after "
            f"{last_bar.isoformat()}, so results after then leave it out."
        )
    card = card.model_copy(update={"source": source, "known_issues": issues})
    if newly:  # recorded before the snapshot: with no new bars no snapshot is written
        path = store.root / dataset_id / _RETIRED_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(sorted(retired.items()))))
        tmp.replace(path)
    return store.write_snapshot(
        card,
        {"bars": pl.concat(kept)},
        adapter=CONTINUE_ADAPTER,
        source_params={
            "form": form,
            "interval": tf,
            "continues": {"snapshot": prev, "adapter": prev_manifest.adapter},
            "financialdata": warehouse.provenance(),
            "new_bars": new_bars,
            "retired": dict(sorted(retired.items())),
            "series": params,
        },
    )
