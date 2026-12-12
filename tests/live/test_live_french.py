# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Kenneth French Data Library contract test (needs network): schema and plausibility,
never exact values."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from quantlab.data.adapters import french
from quantlab.data.pit import Clock, macro_asof
from quantlab.data.store import DataStore


def test_french_daily_factors(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    manifest = french.ingest(store, frequency="daily", dataset_id="french_live")
    assert store.last_report.ok
    assert manifest.tables["macro"].rows > 150_000
    # Read as late as exploration code may: just before the dataset's holdout range.
    edge = store.holdout_start("french_live") - timedelta(microseconds=1)
    df = macro_asof(store, "french_live", Clock(edge))
    assert set(df["series_id"].unique()) == set(french.SERIES)
    assert df["event_time"].min() < datetime(1927, 1, 1, tzinfo=UTC)  # type: ignore[operator]
    assert df["event_time"].max() > datetime(2020, 1, 1, tzinfo=UTC)  # type: ignore[operator]
    assert df["value"].abs().max() < 0.5  # type: ignore[operator]  # decimal, not percent
    market = df.filter(pl.col("series_id") == "MKT_RF")["value"]
    assert 0.005 < float(market.std()) < 0.02  # type: ignore[arg-type]
    assert float(df.filter(pl.col("series_id") == "RF")["value"].min()) >= -0.001  # type: ignore[arg-type]
    card = store.card("french_live")
    assert card.knowledge_time_assumed
    assert "CRSP database" in " ".join(card.known_issues)
