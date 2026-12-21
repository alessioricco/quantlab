# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Which datasets carry the same market, for holdout boundaries (ADR 0015).

A holdout protects information about a market, not one dataset's copy of it. BTC on
Binance, on Coinbase and on Yahoo move together; an excess-return index of ^IXIC keeps
^IXIC's name and prices. If a new dataset for a market started its holdout later than an
existing one, the period in between, locked in the old dataset, would become open for
exploration in the new one. :func:`holdout_cap` gives the earliest boundary among the
real datasets that carry the same market, so a new dataset can start no later.

Matching is deliberately literal: a crypto pair is its base asset (and both assets for a
crypto-quoted pair such as ETHBTC); anything else is its symbol. Close substitutes that
are different instruments (the S&P 500 and the French market factor, say) do not match.
"""

from __future__ import annotations

from datetime import datetime

from quantlab.data.store import DataStore

SOURCES = ("binance", "bybit", "coinbase", "kraken", "yahoo")
# Quotes that only price the base: the pair is the base asset's market.
# TUSD is left out: it would read XBTUSD as XB + TUSD.
_CASH_QUOTES = ("FDUSD", "USDT", "USDC", "BUSD", "DAI", "USD", "EUR", "GBP")
# Quotes that are markets themselves: the pair carries both.
_CRYPTO_QUOTES = ("BTC", "ETH", "BNB")
_ALIASES = {"XBT": "BTC", "XXBT": "BTC"}


def _symbol(instrument_id: str) -> str:
    source, sep, rest = instrument_id.partition(":")
    return rest if sep and source in SOURCES else instrument_id


def market_keys(instrument_id: str, *, crypto: bool) -> frozenset[str]:
    """The markets an instrument carries, e.g. ``{"crypto:BTC"}`` or ``{"sym:^IXIC"}``."""
    sym = _symbol(instrument_id).upper()
    if not crypto:
        return frozenset({f"sym:{sym}"})
    flat = sym.replace("-", "").replace("/", "")
    for quote in sorted((*_CASH_QUOTES, *_CRYPTO_QUOTES), key=len, reverse=True):
        if flat.endswith(quote) and len(flat) > len(quote):
            base = flat[: -len(quote)]
            assets = {base, quote} if quote in _CRYPTO_QUOTES else {base}
            return frozenset(f"crypto:{_ALIASES.get(a, a)}" for a in assets)
    return frozenset({f"crypto:{_ALIASES.get(flat, flat)}"})


def holdout_cap(
    store: DataStore, instruments: list[str], *, crypto: bool, exclude: str
) -> tuple[datetime, str] | None:
    """The earliest holdout boundary among real datasets (other than ``exclude``) that
    carry any of these instruments' markets, with a sentence saying where it comes from;
    ``None`` if no other dataset carries them."""
    wanted: set[str] = set()
    for name in instruments:
        wanted |= market_keys(name, crypto=crypto)
    best: tuple[datetime, str, list[str]] | None = None
    for ds in store.list_datasets():
        if ds == exclude:
            continue
        card = store.card(ds)
        if card.synthetic:
            continue
        is_crypto = card.asset_class == "crypto"
        shared = [n for n in store.instruments(ds) if market_keys(n, crypto=is_crypto) & wanted]
        if not shared:
            continue
        start = store.holdout_start(ds)
        if best is None or start < best[0]:
            best = (start, ds, shared)
    if best is None:
        return None
    start, ds, shared = best
    names = ", ".join(shared[:5]) + (f" and {len(shared) - 5} more" if len(shared) > 5 else "")
    return start, f"'{ds}' ({names}) locks the same market from {start.isoformat()}"
