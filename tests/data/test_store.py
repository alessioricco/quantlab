# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from toydata import day, make_bars, make_card

from quantlab import clock
from quantlab.data.store import DataStore, default_holdout_start, frame_content_hash
from quantlab.data.synthetic.worlds import iid_world
from quantlab.domain.errors import DataValidationError


def test_snapshot_id_is_stable_for_identical_content(tmp_path: Path) -> None:
    w1, w2 = iid_world(seed=5, n_days=200), iid_world(seed=5, n_days=200)
    clock.set_clock(lambda: datetime(2026, 1, 1, tzinfo=UTC))
    m1 = w1.write(DataStore(tmp_path / "a"))
    clock.set_clock(lambda: datetime(2027, 6, 1, tzinfo=UTC))
    m2 = w2.write(DataStore(tmp_path / "b"))
    clock.set_clock(None)
    assert m1.snapshot_id == m2.snapshot_id
    assert m1.created_at != m2.created_at
    m3 = iid_world(seed=6, n_days=200).write(DataStore(tmp_path / "c"))
    assert m3.snapshot_id != m1.snapshot_id


def test_rewriting_same_content_is_idempotent_and_new_content_adds_snapshot(
    store: DataStore,
) -> None:
    a = iid_world(seed=1, n_days=100).write(store)
    again = iid_world(seed=1, n_days=100).write(store)
    assert again.snapshot_id == a.snapshot_id
    assert again.created_at == a.created_at  # the original manifest is kept
    b = iid_world(seed=2, n_days=100).write(store)
    assert store.snapshots("syn_iid") == sorted([a.snapshot_id, b.snapshot_id])
    assert store.latest_snapshot("syn_iid") == b.snapshot_id
    assert store.manifest("syn_iid", a.snapshot_id).tables["bars"].rows == 100 * 20
    assert store.verify("syn_iid", a.snapshot_id)
    assert store.list_datasets() == ["syn_iid"]


def test_content_hash_ignores_nothing_that_matters() -> None:
    df = make_bars({"A": [1.0, 2.0, 3.0]})
    assert frame_content_hash(df) == frame_content_hash(df.clone())
    changed = df.with_columns(
        close=pl.when(pl.col("close") == 2.0).then(2.0000001).otherwise(pl.col("close"))
    )
    assert frame_content_hash(changed) != frame_content_hash(df)
    later = df.with_columns(knowledge_time=pl.col("knowledge_time") + timedelta(seconds=1))
    assert frame_content_hash(later) != frame_content_hash(df)


def test_verify_detects_tampering(store: DataStore) -> None:
    m = iid_world(seed=1, n_days=50).write(store)
    path = store.root / "syn_iid" / m.snapshot_id / "bars.parquet"
    df = pl.read_parquet(path)
    df.with_columns(close=pl.col("close") * 1.01).write_parquet(path)
    assert not store.verify("syn_iid")


def test_invalid_data_is_not_registered(store: DataStore) -> None:
    bad = make_bars({"A": [1.0, 2.0]}).with_columns(volume=pl.lit(-1.0))
    with pytest.raises(DataValidationError, match="negative volume"):
        store.write_snapshot(make_card(), {"bars": bad}, adapter="test")
    assert store.list_datasets() == []


def test_card_roundtrip_with_coverage_and_validation(store: DataStore) -> None:
    store.write_snapshot(
        make_card(known_issues=["toy data"]),
        {"bars": make_bars({"A": [1.0, 2.0, 3.0]})},
        adapter="t",
    )
    card = store.card("toy")
    assert card.coverage["bars"] == 3
    assert card.validation["errors"] == 0
    assert "toy data" in card.limitations()
    assert "Data card: toy" in card.to_markdown()


def test_default_holdout_policy_takes_the_shorter_of_fraction_and_years() -> None:
    first = datetime(2000, 1, 1, tzinfo=UTC)
    # 10 years of history: 20% = 2 years < 5 years.
    last = datetime(2010, 1, 1, tzinfo=UTC)
    assert (
        default_holdout_start(first, last, fraction=0.2, max_years=5) == last - (last - first) * 0.2
    )
    # 50 years: 20% = 10 years > 5 years, so the cap applies.
    last = datetime(2050, 1, 1, tzinfo=UTC)
    assert default_holdout_start(first, last, fraction=0.2, max_years=5) == last - timedelta(
        days=365.25 * 5
    )


def test_holdout_boundary_is_set_once_and_only_moves_forward(store: DataStore) -> None:
    store.write_snapshot(
        make_card(), {"bars": make_bars({"A": [float(i + 1) for i in range(11)]})}, adapter="t"
    )
    start = store.holdout_start("toy")
    assert start == day(8)  # 20% of a 10-day span
    # More data arriving does not move the boundary by itself.
    store.write_snapshot(
        make_card(), {"bars": make_bars({"A": [float(i + 1) for i in range(21)]})}, adapter="t"
    )
    assert store.holdout_start("toy") == start
    with pytest.raises(ValueError, match="only move forward"):
        store.advance_holdout("toy", day(5))
    assert store.advance_holdout("toy", day(15)) == start
    assert store.holdout_start("toy") == day(15)


def test_a_holdout_cap_only_ever_makes_a_new_boundary_earlier(store: DataStore) -> None:
    """A dataset for a market already locked elsewhere starts its holdout no later than
    that market's earliest boundary (ADR 0015); the cap and its reason are recorded."""
    bars = {"bars": make_bars({"A": [float(i + 1) for i in range(11)]})}
    store.write_snapshot(
        make_card("capped"), bars, adapter="t", holdout_not_after=(day(5), "A locked in other")
    )
    assert store.holdout_start("capped") == day(5)  # the rule alone would give day 8
    doc = json.loads((store.root / "capped" / "lockbox.json").read_text())
    assert doc["capped_by"] == "A locked in other"
    # A cap later than the rule's boundary changes nothing.
    store.write_snapshot(
        make_card("late"), bars, adapter="t", holdout_not_after=(day(9), "later elsewhere")
    )
    assert store.holdout_start("late") == day(8)
    assert "capped_by" not in json.loads((store.root / "late" / "lockbox.json").read_text())


def test_a_cap_never_moves_an_existing_holdout(store: DataStore) -> None:
    bars = {"bars": make_bars({"A": [float(i + 1) for i in range(11)]})}
    store.write_snapshot(make_card(), bars, adapter="t")
    before = (store.root / "toy" / "lockbox.json").read_bytes()
    store.write_snapshot(make_card(), bars, adapter="t", holdout_not_after=(day(2), "x"))
    assert (store.root / "toy" / "lockbox.json").read_bytes() == before


def test_unknown_dataset_and_snapshot_raise(store: DataStore) -> None:
    with pytest.raises(KeyError):
        store.latest_snapshot("nope")
    iid_world(seed=1, n_days=30).write(store)
    with pytest.raises(KeyError):
        store.manifest("syn_iid", "deadbeef")
