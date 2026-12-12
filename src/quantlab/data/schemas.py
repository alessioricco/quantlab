# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Dataset table schemas (docs/04-data.md).

Every observation carries two times: ``event_time`` (the period it describes; for a bar,
the bar end) and ``knowledge_time`` (when it became knowable). A dataset is a bundle of
tables; ``bars`` is required for market datasets, the others are optional.
"""

from __future__ import annotations

import polars as pl

TS = pl.Datetime("us", "UTC")

BARS: dict[str, pl.DataType] = {
    "instrument_id": pl.String(),
    "event_time": TS,
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Float64(),
    "knowledge_time": TS,
}

# kind: split (ratio = new shares per old share), dividend (amount per share, cash),
# delisting (ratio = terminal value as a fraction of the last close; 0 = total loss).
CORPORATE_ACTIONS: dict[str, pl.DataType] = {
    "instrument_id": pl.String(),
    "ex_date": TS,
    "kind": pl.String(),
    "value": pl.Float64(),
    "knowledge_time": TS,
}

UNIVERSE_MEMBERSHIP: dict[str, pl.DataType] = {
    "universe_id": pl.String(),
    "instrument_id": pl.String(),
    "start": TS,
    "end": TS,  # null = still a member
    "knowledge_time": TS,
}

# Generic per-instrument point-in-time items: fundamentals, alternative data, model inputs.
FEATURES: dict[str, pl.DataType] = {
    "instrument_id": pl.String(),
    "event_time": TS,
    "item": pl.String(),
    "value": pl.Float64(),
    "knowledge_time": TS,
}

# Macro series and published factor returns. A revision is a new row with the same
# event_time and a later knowledge_time.
MACRO: dict[str, pl.DataType] = {
    "series_id": pl.String(),
    "event_time": TS,
    "value": pl.Float64(),
    "knowledge_time": TS,
}

TABLES: dict[str, dict[str, pl.DataType]] = {
    "bars": BARS,
    "corporate_actions": CORPORATE_ACTIONS,
    "universe_membership": UNIVERSE_MEMBERSHIP,
    "features": FEATURES,
    "macro": MACRO,
}

SORT_KEYS: dict[str, list[str]] = {
    "bars": ["instrument_id", "event_time"],
    "corporate_actions": ["instrument_id", "ex_date", "kind"],
    "universe_membership": ["universe_id", "instrument_id", "start"],
    "features": ["instrument_id", "item", "event_time", "knowledge_time"],
    "macro": ["series_id", "event_time", "knowledge_time"],
}

# Flag columns added to bars on ingest. Flags are data: experiments may exclude them.
BAR_FLAGS = ("flag_suspect_return", "flag_stale")
SCHEMA_VERSION = 1


def empty(table: str) -> pl.DataFrame:
    return pl.DataFrame(schema=TABLES[table])
