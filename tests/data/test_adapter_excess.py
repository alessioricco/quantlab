# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Excess-return index built from a price dataset and the bill rate: hand-worked values."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest

from quantlab.data import schemas
from quantlab.data.adapters import excess
from quantlab.data.card import DataCard
from quantlab.data.store import DataStore

D = [datetime(2000, 1, d, 21, tzinfo=UTC) for d in (3, 4, 5, 6)]
KT = [d.replace(minute=15) for d in D]


def _bars(closes: list[float], instrument: str = "^IXIC") -> pl.DataFrame:
    c = pl.Series(closes, dtype=pl.Float64)
    return pl.DataFrame(
        {
            "instrument_id": [instrument] * len(closes),
            "event_time": D[: len(closes)],
            "open": c,
            "high": c,
            "low": c,
            "close": c,
            "volume": [0.0] * len(closes),
            "knowledge_time": KT[: len(closes)],
        },
        schema=schemas.BARS,
    )


def _rf(days: list[int], values: list[float]) -> pl.DataFrame:
    ev = [D[i] for i in days]
    return pl.DataFrame(
        {
            "series_id": ["RF"] * len(days),
            "event_time": ev,
            "value": values,
            "knowledge_time": [datetime(2000, 3, 1, tzinfo=UTC)] * len(days),
        },
        schema=schemas.MACRO,
    )


def test_excess_index_by_hand_with_a_missing_bill_date_carried() -> None:
    # Closes 100, 110, 99, 99; bill 0.001, 0.002, (none: carry 0.002), 0.003.
    # Excess: 0, 0.10 - 0.002, -0.10 - 0.002, 0 - 0.003.
    bars, price = excess.build_frames(
        _bars([100.0, 110.0, 99.0, 99.0]), _rf([0, 1, 3], [0.001, 0.002, 0.003]), "^IXIC"
    )
    expect = [100.0, 109.8, 109.8 * 0.898, 109.8 * 0.898 * 0.997]
    assert bars["close"].to_list() == pytest.approx(expect)
    assert bars.schema == pl.Schema(schemas.BARS)
    assert price["value"].to_list() == [100.0, 110.0, 99.0, 99.0]  # the real price level
    assert set(price["item"]) == {"PRICE"}
    # Known when the source bar was known: the bill rate of a day is set in advance.
    assert bars["knowledge_time"].to_list() == KT
    assert price["knowledge_time"].to_list() == KT


def test_the_series_ends_where_the_bill_file_ends() -> None:
    bars, _ = excess.build_frames(
        _bars([100.0, 110.0, 99.0, 99.0]), _rf([0, 1], [0.001, 0.002]), "^IXIC"
    )
    assert bars.height == 2


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(excess.ExcessBuildError, match="fewer than two"):
        excess.build_frames(_bars([100.0]), _rf([0], [0.0]), "^IXIC")
    with pytest.raises(excess.ExcessBuildError, match="empty"):
        excess.build_frames(_bars([100.0, 101.0]), _rf([], []), "^IXIC")


def _card(dataset_id: str) -> DataCard:
    return DataCard(
        dataset_id=dataset_id,
        description="test",
        source="test",
        licence="test licence",
        asset_class="equity_index",
        periods_per_year=252.0,
        knowledge_time_rule="test rule",
        knowledge_time_assumed=True,
        survivorship_free=False,
        known_issues=["source issue"],
    )


def test_build_registers_a_dataset_with_bars_and_price_feature(store: DataStore) -> None:
    store.write_snapshot(_card("idx"), {"bars": _bars([100.0, 110.0, 99.0, 99.0])}, adapter="t")
    store.write_snapshot(
        _card("bill"), {"macro": _rf([0, 1, 3], [0.001, 0.002, 0.003])}, adapter="t"
    )
    m = excess.build(
        store, source="idx", instrument="^IXIC", dataset_id="idx_excess", rf_dataset="bill"
    )
    assert m.tables["bars"].rows == 4
    assert m.tables["features"].rows == 4
    card = store.card("idx_excess")
    issues = " ".join(card.known_issues)
    assert "NO DIVIDENDS" in issues
    assert "From 'idx': source issue" in issues
    with pytest.raises(excess.ExcessBuildError, match="not in dataset"):
        excess.build(store, source="idx", instrument="SPY", dataset_id="x", rf_dataset="bill")


def test_build_refuses_an_instrument_with_corporate_actions(store: DataStore) -> None:
    actions = pl.DataFrame(
        {
            "instrument_id": ["^IXIC"],
            "ex_date": [D[2]],
            "kind": ["dividend"],
            "value": [0.5],
            "knowledge_time": [D[1]],
        },
        schema=schemas.CORPORATE_ACTIONS,
    )
    store.write_snapshot(
        _card("etf"),
        {"bars": _bars([100.0, 110.0, 99.0, 99.0]), "corporate_actions": actions},
        adapter="t",
    )
    store.write_snapshot(
        _card("bill"), {"macro": _rf([0, 1, 3], [0.001, 0.002, 0.003])}, adapter="t"
    )
    with pytest.raises(excess.ExcessBuildError, match="price indices only"):
        excess.build(store, source="etf", instrument="^IXIC", dataset_id="x", rf_dataset="bill")


def test_carry_rate_extends_past_the_bill_file_with_its_last_value() -> None:
    bars, _ = excess.build_frames(
        _bars([100.0, 110.0, 99.0, 99.0]), _rf([0, 1], [0.001, 0.002]), "^IXIC", carry_rate=True
    )
    assert bars.height == 4  # the last bill value, 0.002, stands in for the missing days
    expect = [100.0, 109.8, 109.8 * 0.898, 109.8 * 0.898 * 0.998]
    assert bars["close"].to_list() == pytest.approx(expect)


def test_rebuild_reuses_the_recorded_settings(store: DataStore) -> None:
    store.write_snapshot(_card("idx"), {"bars": _bars([100.0, 110.0, 99.0])}, adapter="t")
    store.write_snapshot(_card("bill"), {"macro": _rf([0, 1], [0.001, 0.002])}, adapter="t")
    first = excess.build(
        store, source="idx", instrument="^IXIC", dataset_id="ix", rf_dataset="bill", carry_rate=True
    )
    assert first.tables["bars"].rows == 3
    assert "ESTIMATED" in " ".join(store.card("ix").known_issues)
    # New source data arrive; a rebuild needs only the dataset's name.
    store.write_snapshot(_card("idx"), {"bars": _bars([100.0, 110.0, 99.0, 99.0])}, adapter="t")
    again = excess.rebuild(store, "ix")
    assert again.tables["bars"].rows == 4
    assert again.source_params["carry_rate"] is True
    with pytest.raises(excess.ExcessBuildError, match="not built by"):
        excess.rebuild(store, "idx")
