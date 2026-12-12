# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Yahoo Finance daily bars through the ``yfinance`` library (optional extra ``yahoo``).

Checked 2026-12-09 against yfinance 1.8: ``Ticker.history(auto_adjust=False,
actions=True)`` returns Open/High/Low/Close/Volume with ``Dividends`` and ``Stock
Splits`` columns. Yahoo's prices are already adjusted for splits over the whole history
(a look-ahead in price levels), and dividends are quoted on the same split-adjusted
basis. This adapter undoes that: it multiplies prices and dividends by the product of
all later split ratios to recover what actually traded, and stores splits and dividends
as corporate actions, so the point-in-time API can adjust as of any date.

Important limits, stated in the data card and repeated in reports:

* **Not survivorship-free.** Only tickers that exist today can be requested; companies
  that were delisted, merged or went bankrupt are missing. Cross-sectional equity
  results on this data are biased upward by an unknown amount.
* **Knowledge time is assumed**: session date at 21:00 UTC plus 15 minutes.
* Yahoo's terms restrict redistribution; data is cached locally for personal research.
* Yahoo revises history without notice; snapshots keep what was downloaded.

**Crypto mode** (``crypto=True``, e.g. ``BTC-USD``; checked 2026-12-12 against yfinance
1.8): Yahoo's crypto daily bars are UTC calendar days, weekends included, and the
current day's unfinished bar is served too. In this mode a bar's ``event_time`` is its
end, 00:00 UTC the next day (as for Binance), knowledge comes 15 minutes later, the bar
still trading at ``now`` is dropped, and the card counts 365 periods a year. With the
equity timing (21:00 UTC on the bar's own date) a crypto close would be visible three
hours before the day ends: a look-ahead.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from quantlab.clock import utc_now
from quantlab.data import schemas
from quantlab.data.card import DataCard
from quantlab.data.store import DataStore, Manifest
from quantlab.domain.timeutil import ensure_utc

CLOSE_HOUR_UTC = 21
KNOWLEDGE_MARGIN = timedelta(minutes=15)
_US_DAY = 86_400_000_000


def _ts(us: np.ndarray) -> pl.Series:
    return (
        pl.Series(us.astype(np.int64), dtype=pl.Int64)
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone("UTC")
    )


def history_to_tables(
    histories: dict[str, dict[str, np.ndarray]],
    *,
    crypto: bool = False,
    now: datetime | None = None,
) -> dict[str, pl.DataFrame]:
    """Convert per-ticker arrays into bars and corporate actions.

    With ``crypto`` the bars are UTC days ending at 00:00 UTC next day, and a bar not yet
    finished at ``now`` (default: the current time) is dropped.

    Each history holds equal-length arrays: ``date`` (datetime64[D], the session),
    ``open``, ``high``, ``low``, ``close``, ``volume`` (split-adjusted as Yahoo serves
    them), ``dividend`` (per share, split-adjusted, 0 if none) and ``split`` (new shares
    per old share on the ex-date, 0 if none).
    """
    bars, actions = [], []
    margin = int(KNOWLEDGE_MARGIN / timedelta(microseconds=1))
    for ticker, h in sorted(histories.items()):
        ok = np.isfinite(h["close"]) & (h["close"] > 0) & np.isfinite(h["open"]) & (h["open"] > 0)
        if crypto and len(ok):
            end = np.asarray(h["date"]).astype("datetime64[D]") + np.timedelta64(1, "D")
            cutoff = np.datetime64(ensure_utc(now or utc_now()).replace(tzinfo=None), "us")
            ok &= end.astype("datetime64[us]") <= cutoff
        if not ok.any():
            continue
        d = {k: np.asarray(v)[ok] for k, v in h.items()}
        ratio = np.where(d["split"] > 0, d["split"], 1.0)
        # Product of split ratios strictly after each bar: the factor Yahoo divided prices by.
        later = np.concatenate([np.cumprod(ratio[::-1])[::-1][1:], [1.0]])
        ev = d["date"].astype("datetime64[D]").astype("datetime64[us]").astype(np.int64) + (
            _US_DAY if crypto else CLOSE_HOUR_UTC * 3_600_000_000
        )
        o, hi, lo, c = (d[k] * later for k in ("open", "high", "low", "close"))
        hi = np.maximum.reduce([hi, o, c])  # Yahoo occasionally rounds high/low inside open/close
        lo = np.minimum.reduce([lo, o, c])
        n = len(ev)
        bars.append(
            pl.DataFrame(
                {
                    "instrument_id": [ticker] * n,
                    "event_time": _ts(ev),
                    "open": o,
                    "high": hi,
                    "low": lo,
                    "close": c,
                    "volume": np.nan_to_num(d["volume"], nan=0.0) / later,
                    "knowledge_time": _ts(ev + margin),
                },
                schema=schemas.BARS,
            )
        )
        for kind, mask, value in (
            ("split", d["split"] > 0, d["split"]),
            ("dividend", d["dividend"] > 0, d["dividend"] * later),
        ):
            if mask.any():
                actions.append(
                    pl.DataFrame(
                        {
                            "instrument_id": [ticker] * int(mask.sum()),
                            "ex_date": _ts(ev[mask]),
                            "kind": [kind] * int(mask.sum()),
                            "value": value[mask],
                            "knowledge_time": _ts(
                                ev[mask] - _US_DAY
                            ),  # announced before the ex-date
                        },
                        schema=schemas.CORPORATE_ACTIONS,
                    )
                )
    if not bars:
        raise ValueError("no usable price history returned")
    tables = {"bars": pl.concat(bars)}
    if actions:
        tables["corporate_actions"] = pl.concat(actions)
    return tables


def make_card(dataset_id: str, tickers: list[str], *, crypto: bool = False) -> DataCard:
    if crypto:
        return DataCard(
            dataset_id=dataset_id,
            description=f"Yahoo Finance daily crypto bars (UTC days) for {len(tickers)} pairs: "
            + ", ".join(sorted(tickers)[:20])
            + ("..." if len(tickers) > 20 else "."),
            source="Yahoo Finance via the yfinance library",
            licence="Yahoo Finance terms of service apply (personal use; no redistribution). "
            "Cached locally only.",
            asset_class="crypto",
            frequency="1d",
            periods_per_year=365.0,
            knowledge_time_rule="bar end (00:00 UTC after the bar's UTC day) plus 15 minutes; "
            "the source gives no publication time",
            knowledge_time_assumed=True,
            survivorship_free=False,
            survivorship_note="only pairs listed today can be requested; dead coins are missing",
            adjustment="none (crypto has no splits or dividends)",
            known_issues=[
                "A composite price across exchanges as Yahoo computes it, not one venue's trades; "
                "it differs from an exchange's own bars (Binance) by small amounts.",
                "Volume is an aggregate across venues and is not comparable to one exchange's.",
                "Yahoo revises history without notice; no second source is cross-checked.",
            ],
        )
    return DataCard(
        dataset_id=dataset_id,
        description=f"Yahoo Finance daily bars for {len(tickers)} tickers: {', '.join(sorted(tickers)[:20])}"
        + ("..." if len(tickers) > 20 else "."),
        source="Yahoo Finance via the yfinance library",
        licence="Yahoo Finance terms of service apply (personal use; no redistribution). Cached locally only.",
        asset_class="equities/ETFs",
        frequency="1d",
        periods_per_year=252.0,
        knowledge_time_rule="session date at 21:00 UTC plus 15 minutes; the source gives no publication time",
        knowledge_time_assumed=True,
        survivorship_free=False,
        survivorship_note="only tickers listed today can be requested; delisted companies are missing",
        adjustment="Yahoo's split adjustment is undone on ingest; splits and dividends are stored as "
        "corporate actions and applied as of the clock.",
        known_issues=[
            "Yahoo revises and occasionally corrupts history without notice; no second source is cross-checked.",
            "Dividend knowledge time is assumed to be the day before the ex-date.",
            "Volume is consolidated as reported by Yahoo and can be revised.",
        ],
    )


def fetch_histories(
    tickers: list[str], start: datetime, end: datetime | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """Download daily history with yfinance (network). pandas stays at this boundary."""
    import yfinance as yf  # optional dependency

    out: dict[str, dict[str, np.ndarray]] = {}
    for ticker in tickers:
        df: Any = yf.Ticker(ticker).history(
            start=start.date().isoformat(),
            end=None if end is None else end.date().isoformat(),
            interval="1d",
            auto_adjust=False,
            actions=True,
        )
        if df is None or len(df) == 0:
            continue
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        out[ticker] = {
            "date": idx.values.astype("datetime64[D]"),
            "open": df["Open"].to_numpy(dtype=float),
            "high": df["High"].to_numpy(dtype=float),
            "low": df["Low"].to_numpy(dtype=float),
            "close": df["Close"].to_numpy(dtype=float),
            "volume": df["Volume"].to_numpy(dtype=float),
            "dividend": df["Dividends"].to_numpy(dtype=float)
            if "Dividends" in df
            else np.zeros(len(df)),
            "split": df["Stock Splits"].to_numpy(dtype=float)
            if "Stock Splits" in df
            else np.zeros(len(df)),
        }
    return out


def ingest(
    store: DataStore,
    *,
    tickers: list[str],
    start: datetime,
    end: datetime | None = None,
    dataset_id: str = "yahoo_daily",
    crypto: bool = False,
    now: datetime | None = None,
) -> Manifest:
    """Download and register a snapshot. ``crypto`` selects 24/7 UTC-day timing (see the
    module docstring); ``now`` decides which crypto bar is still open (default: now)."""
    histories = fetch_histories(tickers, start, end)
    missing = sorted(set(tickers) - set(histories))
    card = make_card(dataset_id, sorted(histories), crypto=crypto)
    if missing:
        card = card.model_copy(
            update={
                "known_issues": [*card.known_issues, f"No data returned for: {', '.join(missing)}"]
            }
        )
    return store.write_snapshot(
        card,
        history_to_tables(histories, crypto=crypto, now=now),
        adapter="yfinance-crypto-v1" if crypto else "yfinance-v1",
        source_params={
            "tickers": sorted(tickers),
            "start": start.isoformat(),
            "end": end.isoformat() if end else None,
        },
    )
