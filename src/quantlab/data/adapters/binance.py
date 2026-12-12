# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Binance spot klines through the public market-data endpoint (no API key).

Checked 2026-12-09: ``GET https://data-api.binance.vision/api/v3/klines`` returns up to
1000 rows of ``[openTime, open, high, low, close, volume, closeTime, quoteVolume, trades,
...]`` with times in milliseconds UTC, and includes the still-open current bar, which
this adapter drops. Re-check https://developers.binance.com/docs/binance-spot-api-docs
before changing anything here.

Timing. ``event_time`` is the bar's *scheduled* end (``openTime`` + interval, i.e. the
next bar's open), not the reported ``closeTime``: during exchange outages (for example
8 February 2018) Binance reports bars that stop early, and using their close time would
put them off the session grid. Such truncated bars are kept and counted in the data
card. The exchange publishes a bar the moment it closes; ``knowledge_time`` is set one
minute after the scheduled end as a margin, an assumption recorded in the data card.

Limits stated in the card: only the symbols requested are included, so pairs that were
delisted are absent (not survivorship-free); a pair's history starts at its listing on
this venue; prices are one venue's and may differ from others.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from quantlab.clock import utc_now
from quantlab.data import schemas
from quantlab.data.card import DataCard
from quantlab.data.store import DataStore, Manifest
from quantlab.domain.timeutil import ensure_utc, to_us

BASE_URL = "https://data-api.binance.vision"
PAGE = 1000
KNOWLEDGE_MARGIN = timedelta(minutes=1)
INTERVAL_MS = {"1d": 86_400_000, "4h": 14_400_000, "1h": 3_600_000}
PERIODS_PER_YEAR = {"1d": 365.0, "4h": 365.0 * 6, "1h": 365.0 * 24}


def fetch_klines(
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
    *,
    client: httpx.Client,
    pause: float = 0.25,
) -> list[list[Any]]:
    """All klines with open time in ``[start, end)``, oldest first (paginated)."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"unsupported interval '{interval}'; use one of {sorted(INTERVAL_MS)}")
    cursor = to_us(ensure_utc(start)) // 1000
    stop = to_us(ensure_utc(end)) // 1000
    rows: list[list[Any]] = []
    while cursor < stop:
        resp = client.get(
            f"{BASE_URL}/api/v3/klines",
            params={
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": stop - 1,
                "limit": PAGE,
            },
        )
        resp.raise_for_status()
        page = resp.json()
        if not page:
            break
        rows.extend(page)
        cursor = int(page[-1][0]) + INTERVAL_MS[interval]
        if len(page) < PAGE:
            break
        time.sleep(pause)  # stay well inside the public rate limit
    return rows


def truncated_bars(raw: dict[str, list[list[Any]]], interval: str) -> int:
    """Number of bars whose reported close is earlier than their scheduled end."""
    step = INTERVAL_MS[interval]
    return sum(1 for rows in raw.values() for r in rows if int(r[6]) + 1 < int(r[0]) + step)


def klines_to_bars(
    raw: dict[str, list[list[Any]]], *, now: datetime, interval: str = "1d"
) -> pl.DataFrame:
    """Convert raw klines per symbol into the standard bars table, dropping unfinished bars."""
    now_ms = to_us(ensure_utc(now)) // 1000
    step = INTERVAL_MS[interval]
    margin_us = int(KNOWLEDGE_MARGIN / timedelta(microseconds=1))
    frames = []
    for symbol, rows in sorted(raw.items()):
        done = [r for r in rows if int(r[0]) + step <= now_ms]
        if not done:
            continue
        end_us = [(int(r[0]) + step) * 1000 for r in done]
        frames.append(
            pl.DataFrame(
                {
                    "instrument_id": [symbol] * len(done),
                    "event_time": pl.Series(end_us, dtype=pl.Int64)
                    .cast(pl.Datetime("us"))
                    .dt.replace_time_zone("UTC"),
                    "open": [float(r[1]) for r in done],
                    "high": [float(r[2]) for r in done],
                    "low": [float(r[3]) for r in done],
                    "close": [float(r[4]) for r in done],
                    "volume": [float(r[5]) for r in done],
                    "knowledge_time": pl.Series([t + margin_us for t in end_us], dtype=pl.Int64)
                    .cast(pl.Datetime("us"))
                    .dt.replace_time_zone("UTC"),
                },
                schema=schemas.BARS,
            )
        )
    if not frames:
        raise ValueError("no completed bars returned")
    return (
        pl.concat(frames)
        .unique(subset=["instrument_id", "event_time"], keep="last")
        .sort(["instrument_id", "event_time"])
    )


def make_card(dataset_id: str, symbols: list[str], interval: str) -> DataCard:
    return DataCard(
        dataset_id=dataset_id,
        description=f"Binance spot {interval} bars for {', '.join(sorted(symbols))}.",
        source=f"Binance public market-data API ({BASE_URL}/api/v3/klines)",
        licence="Binance market data, subject to Binance's terms of use; cached locally for personal "
        "research and not redistributed.",
        asset_class="crypto",
        frequency=interval,
        periods_per_year=PERIODS_PER_YEAR[interval],
        knowledge_time_rule="bar close plus one minute (the exchange publishes a bar when it closes)",
        knowledge_time_assumed=True,
        survivorship_free=False,
        survivorship_note="only the requested, currently available pairs; delisted pairs are absent",
        adjustment="No corporate actions for spot crypto pairs; prices are raw.",
        known_issues=[
            "Single venue: prices and volumes are Binance's, not a consolidated market.",
            "Volume is in units of the base asset; early history of a pair can be thin.",
            "Markets trade continuously; a daily 'close' is 00:00 UTC by convention.",
        ],
    )


def ingest(
    store: DataStore,
    *,
    symbols: list[str],
    start: datetime,
    end: datetime | None = None,
    interval: str = "1d",
    dataset_id: str = "binance_spot_1d",
    client: httpx.Client | None = None,
    cache_dir: Path | None = None,
) -> Manifest:
    """Fetch, validate and register a snapshot. Raw responses are cached under
    ``cache_dir`` (not committed, not redistributed)."""
    now = utc_now()
    end = end or now
    own = client is None
    client = client or httpx.Client(timeout=30.0, headers={"User-Agent": "quantlab-research"})
    try:
        raw = {s: fetch_klines(s, interval, start, end, client=client) for s in symbols}
    finally:
        if own:
            client.close()
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        (cache_dir / f"klines-{interval}-{stamp}.json").write_text(json.dumps(raw))
    bars = klines_to_bars(raw, now=now, interval=interval)
    card = make_card(dataset_id, symbols, interval)
    short = truncated_bars(raw, interval)
    if short:
        note = f"{short} bars stopped before their scheduled end (exchange outages); kept on the regular grid."
        card = card.model_copy(update={"known_issues": [*card.known_issues, note]})
    return store.write_snapshot(
        card,
        {"bars": bars},
        adapter="binance-klines-v1",
        source_params={
            "symbols": sorted(symbols),
            "interval": interval,
            "start": start.isoformat(),
            "end": end.isoformat(),
        },
    )
