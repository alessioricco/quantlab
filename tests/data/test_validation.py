# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Validation rejects each malformed fixture (M1 acceptance)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import polars as pl
import pytest
from toydata import day, make_bars

from quantlab.data import schemas
from quantlab.data.validation import validate_tables

GOOD = make_bars({"A": [10.0, 11.0, 12.0, 11.5], "B": [5.0, 5.1, 5.2, 5.0]})


def _ca(rows: list[tuple[str, int, str, float, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "instrument_id": i,
                "ex_date": day(d),
                "kind": k,
                "value": v,
                "knowledge_time": day(kd),
            }
            for i, d, k, v, kd in rows
        ],
        schema=schemas.CORPORATE_ACTIONS,
    )


def _mem(rows: list[tuple[str, int, int | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "universe_id": "u",
                "instrument_id": i,
                "start": day(s),
                "end": None if e is None else day(e),
                "knowledge_time": day(s),
            }
            for i, s, e in rows
        ],
        schema=schemas.UNIVERSE_MEMBERSHIP,
    )


def test_good_tables_pass() -> None:
    cleaned, report = validate_tables({"bars": GOOD})
    assert report.ok, report.errors
    assert set(schemas.BAR_FLAGS) <= set(cleaned["bars"].columns)
    assert report.counts["missing_bars"] == 0


BAD_BARS: list[tuple[str, Callable[[pl.DataFrame], pl.DataFrame], str]] = [
    (
        "naive timestamps",
        lambda d: d.with_columns(event_time=pl.col("event_time").dt.replace_time_zone(None)),
        "timezone-aware",
    ),
    ("missing column", lambda d: d.drop("volume"), "missing column 'volume'"),
    ("duplicate key", lambda d: pl.concat([d, d.head(1)]), "duplicate"),
    ("high below close", lambda d: d.with_columns(high=pl.col("close") * 0.9), "high < max"),
    ("low above open", lambda d: d.with_columns(low=pl.col("close") * 1.5), "low > min"),
    ("negative volume", lambda d: d.with_columns(volume=pl.lit(-5.0)), "negative volume"),
    (
        "knowledge before event",
        lambda d: d.with_columns(knowledge_time=pl.col("event_time") - timedelta(hours=1)),
        "knowledge_time before",
    ),
    ("non-positive price", lambda d: d.with_columns(low=pl.lit(0.0)), "non-positive"),
    ("nan price", lambda d: d.with_columns(close=pl.lit(float("nan"))), "non-finite"),
    ("empty", lambda d: d.head(0), "empty"),
]


@pytest.mark.parametrize(
    ("mutate", "message"), [(m, msg) for _, m, msg in BAD_BARS], ids=[n for n, _, _ in BAD_BARS]
)
def test_malformed_bars_are_rejected(
    mutate: Callable[[pl.DataFrame], pl.DataFrame], message: str
) -> None:
    _, report = validate_tables({"bars": mutate(GOOD)})
    assert not report.ok
    assert any(message in e for e in report.errors), report.errors


def test_unknown_table_and_missing_main_table_rejected() -> None:
    _, report = validate_tables({"bars": GOOD, "mystery": GOOD})
    assert any("unknown tables" in e for e in report.errors)
    _, report = validate_tables({"features": schemas.empty("features")})
    assert any("needs a 'bars' or a 'macro'" in e for e in report.errors)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("A", 2, "merger", 1.0, 2)], "unknown kind"),
        ([("A", 2, "split", 0.0, 2)], "invalid value"),
        ([("A", 2, "dividend", -1.0, 2)], "invalid value"),
        ([("A", 2, "split", 2.0, 3)], "become known after their ex_date"),
        ([("A", 2, "split", 2.0, 2), ("A", 2, "split", 3.0, 2)], "duplicate"),
    ],
)
def test_malformed_corporate_actions_are_rejected(
    rows: list[tuple[str, int, str, float, int]], message: str
) -> None:
    _, report = validate_tables({"bars": GOOD, "corporate_actions": _ca(rows)})
    assert any(message in e for e in report.errors), report.errors


def test_split_reconciliation_warns_when_price_does_not_jump() -> None:
    bars = make_bars({"A": [100.0, 100.0, 50.0, 51.0]})
    _, ok = validate_tables({"bars": bars, "corporate_actions": _ca([("A", 2, "split", 2.0, 2)])})
    assert ok.ok
    assert ok.counts["splits_not_reconciled"] == 0
    _, off = validate_tables({"bars": bars, "corporate_actions": _ca([("A", 1, "split", 10.0, 1)])})
    assert off.ok  # a warning, not an error
    assert off.counts["splits_not_reconciled"] == 1


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("A", 0, 5), ("A", 3, 8)], "overlapping"),
        ([("A", 4, 2)], "end before they start"),
        ([("A", 0, None), ("A", 3, 5)], "overlapping"),
    ],
)
def test_malformed_membership_is_rejected(
    rows: list[tuple[str, int, int | None]], message: str
) -> None:
    _, report = validate_tables({"bars": GOOD, "universe_membership": _mem(rows)})
    assert any(message in e for e in report.errors), report.errors


def test_malformed_features_are_rejected() -> None:
    f = pl.DataFrame(
        [
            {
                "instrument_id": "A",
                "event_time": day(1),
                "item": "x",
                "value": 1.0,
                "knowledge_time": day(0),
            }
        ],
        schema=schemas.FEATURES,
    )
    _, report = validate_tables({"bars": GOOD, "features": f})
    assert any("knowledge_time before" in e for e in report.errors)
    f = f.with_columns(knowledge_time=pl.col("event_time"), value=pl.lit(float("inf")))
    _, report = validate_tables({"bars": GOOD, "features": pl.concat([f, f])})
    assert any("duplicate" in e for e in report.errors)
    assert any("non-finite" in e for e in report.errors)


def test_flags_mark_suspect_returns_and_stale_runs_without_removing_rows() -> None:
    closes: list[float | None] = [10.0, 10.5, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 31.0]
    cleaned, report = validate_tables({"bars": make_bars({"A": closes})})
    assert report.ok
    bars = cleaned["bars"]
    assert bars.height == len(closes)
    assert bars["flag_suspect_return"].to_list() == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    # Five consecutive unchanged closes are needed before the stale flag is raised.
    assert bars["flag_stale"].to_list() == [False] * 7 + [True, False]
    assert report.counts == {
        "suspect_returns": 1,
        "stale_bars": 1,
        "missing_bars": 0,
        "bars": 9,
        "instruments": 1,
    }


def test_gaps_against_the_dataset_calendar_are_counted() -> None:
    _, report = validate_tables(
        {"bars": make_bars({"A": [1.0, 1.1, 1.2, 1.3], "B": [2.0, None, None, 2.1]})}
    )
    assert report.ok
    assert report.counts["missing_bars"] == 2
