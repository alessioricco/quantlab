# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Vendor contract tests (need network): schema and plausibility, never exact values."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from quantlab.data.adapters import binance, yahoo
from quantlab.data.store import DataStore


def test_binance_recent_daily_bars(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    start = datetime.now(UTC) - timedelta(days=40)
    m = binance.ingest(store, symbols=["BTCUSDT", "ETHUSDT"], start=start, dataset_id="bn_live")
    assert 60 <= m.tables["bars"].rows <= 82
    assert store.last_report.ok


def test_yahoo_recent_daily_bars(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    start = datetime.now(UTC) - timedelta(days=60)
    m = yahoo.ingest(store, tickers=["SPY", "AAPL"], start=start, dataset_id="yh_live")
    assert 50 <= m.tables["bars"].rows <= 90
