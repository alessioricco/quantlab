# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Small hand-built datasets shared by tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl

from quantlab.data import schemas
from quantlab.data.card import DataCard


def day(i: int) -> datetime:
    """Close of session i (consecutive calendar days from 2020-01-01, 21:00 UTC)."""
    return datetime(2020, 1, 1, 21, tzinfo=UTC) + timedelta(days=i)


def make_card(dataset_id: str = "toy", **kw: object) -> DataCard:
    base: dict[str, object] = {
        "dataset_id": dataset_id,
        "description": "toy",
        "source": "test",
        "licence": "none",
        "asset_class": "test",
        "periods_per_year": 365.0,
        "knowledge_time_rule": "close + 15m",
        "knowledge_time_assumed": False,
        "survivorship_free": True,
        "synthetic": True,
    }
    base.update(kw)
    return DataCard(**base)  # type: ignore[arg-type]


def make_bars(closes: dict[str, list[float | None]], *, margin_minutes: int = 15) -> pl.DataFrame:
    """Bars from per-instrument close lists (None = no bar that day)."""
    rows = []
    for name, series in closes.items():
        prev = None
        for i, c in enumerate(series):
            if c is None:
                continue
            o = prev if prev is not None else c
            rows.append(
                {
                    "instrument_id": name,
                    "event_time": day(i),
                    "open": o,
                    "high": max(o, c),
                    "low": min(o, c),
                    "close": c,
                    "volume": 1000.0,
                    "knowledge_time": day(i) + timedelta(minutes=margin_minutes),
                }
            )
            prev = c
    return pl.DataFrame(rows, schema=schemas.BARS)
