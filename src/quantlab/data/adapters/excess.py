# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""An index in excess of the bill rate, built from two datasets already in the store.

Why
---
A timing rule holds cash part of the time. In a price dataset cash earns nothing, which
penalises the rule by about the bill rate times its time in cash (several points a year
in the 1970s and 1980s), and Sharpe ratios of raw returns are not Sharpe ratios. Measured
in excess of the bill, cash earns zero by construction and both legs are compared fairly.

But the rule itself should read the real price (a 200-day average of the price level, not
of an excess-return index, which drifts away from it by the interest earned). So the
derived dataset keeps both: ``bars`` are the excess-return index, and the source's close
is kept as feature ``PRICE`` (``ma_ratio`` with ``field: PRICE`` reads it).

Construction
------------
For instrument ``i`` of the source dataset, with daily closes ``P_t`` and the bill's daily
return ``rf_t`` (series ``RF`` of ``french_factors_daily``, matched by UTC date, the last
known value carried over a date the bill file lacks):
``e_t = P_t / P_{t-1} - 1 - rf_t`` and the index is ``100 * prod(1 + e)``. The series ends
at the last date the bill file covers. Every bar keeps the source bar's knowledge time:
the bill rate of a day is set in advance (a one-month bill's yield is known when it is
bought), so it is treated as known at the close, as ``french_factor_prices_daily`` does
for MKT_RF. Corporate actions are refused (v1 is for price indices such as ^IXIC, which
have none); a price index leaves out dividends, which the card says.

Reads the latest snapshot of each source through the store; nothing is downloaded.
"""

from __future__ import annotations

import polars as pl

from quantlab.data import schemas
from quantlab.data.card import DataCard
from quantlab.data.store import DataStore, Manifest

RF_DATASET = "french_factors_daily"
RF_SERIES = "RF"
ADAPTER = "excess-index-v1"
NOMINAL_VOLUME = 1e12  # an index cannot be traded as such: liquidity limits never bind


class ExcessBuildError(ValueError):
    """The sources cannot give a sound excess-return series."""


def _ts(col: str) -> pl.Expr:
    return pl.col(col).dt.convert_time_zone("UTC").dt.date().alias("_date")


def build_frames(
    bars: pl.DataFrame, rf: pl.DataFrame, instrument: str, *, carry_rate: bool = False
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The excess-return ``bars`` and the ``PRICE`` features of one instrument. With
    ``carry_rate`` the series runs past the bill file's last date, the last bill value
    standing in for the days it does not cover (an estimate)."""
    src = bars.filter(pl.col("instrument_id") == instrument).sort("event_time")
    if src.height < 2:
        raise ExcessBuildError(f"instrument '{instrument}' has fewer than two bars")
    rates = (
        rf.sort(["event_time", "knowledge_time"])
        .group_by("event_time", maintain_order=True)
        .last()
        .with_columns(_ts("event_time"))
        .select("_date", pl.col("value").alias("_rf"))
        .sort("_date")
    )
    if rates.height == 0:
        raise ExcessBuildError("the bill-rate series is empty")
    last_rate = rates["_date"].max()
    joined = (
        src.with_columns(_ts("event_time"))
        .filter(pl.lit(carry_rate) | (pl.col("_date") <= last_rate))
        .sort("_date")
        .join_asof(rates, on="_date", strategy="backward")
    )
    if joined.height < 2 or joined["_rf"].null_count() == joined.height:
        raise ExcessBuildError("the instrument and the bill rate do not overlap")
    if joined["_rf"][1:].null_count():
        # Bars before the first bill observation: leave them out rather than guess.
        joined = joined.filter(pl.col("_rf").is_not_null())
    ret = (pl.col("close") / pl.col("close").shift(1) - 1.0).fill_null(0.0)
    excess = joined.with_columns(
        _e=pl.when(pl.int_range(pl.len()) == 0).then(0.0).otherwise(ret - pl.col("_rf"))
    )
    index = (excess["_e"] + 1.0).cum_prod() * 100.0
    out_bars = pl.DataFrame(
        {
            "instrument_id": excess["instrument_id"],
            "event_time": excess["event_time"],
            "open": index,
            "high": index,
            "low": index,
            "close": index,
            "volume": pl.Series([NOMINAL_VOLUME] * excess.height, dtype=pl.Float64),
            "knowledge_time": excess["knowledge_time"],
        },
        schema=schemas.BARS,
    )
    price = pl.DataFrame(
        {
            "instrument_id": excess["instrument_id"],
            "event_time": excess["event_time"],
            "item": ["PRICE"] * excess.height,
            "value": excess["close"],
            "knowledge_time": excess["knowledge_time"],
        },
        schema=schemas.FEATURES,
    )
    return out_bars, price.sort(schemas.SORT_KEYS["features"])


def build(
    store: DataStore,
    *,
    source: str,
    instrument: str,
    dataset_id: str,
    rf_dataset: str = RF_DATASET,
    rf_series: str = RF_SERIES,
    carry_rate: bool = False,
) -> Manifest:
    """Register ``dataset_id``: ``instrument`` of ``source`` in excess of the bill rate."""
    snap = store.latest_snapshot(source)
    if store.has_table(source, snap, "corporate_actions"):
        actions = (
            store._scan(source, snap, "corporate_actions")
            .filter(pl.col("instrument_id") == instrument)
            .collect()
        )
        if actions.height:
            raise ExcessBuildError(
                f"'{instrument}' has corporate actions (dividends or splits); this builder is "
                "for price indices only"
            )
    bars = store._scan(source, snap, "bars").filter(pl.col("instrument_id") == instrument).collect()
    if bars.height == 0:
        raise ExcessBuildError(f"'{instrument}' is not in dataset '{source}'")
    rf = (
        store._scan(rf_dataset, store.latest_snapshot(rf_dataset), "macro")
        .filter(pl.col("series_id") == rf_series)
        .collect()
    )
    out_bars, price = build_frames(bars, rf, instrument, carry_rate=carry_rate)
    base = store.card(source, snap)
    card = DataCard(
        dataset_id=dataset_id,
        description=(
            f"{instrument} from '{source}' as an index in excess of the one-month bill "
            f"('{rf_series}' of '{rf_dataset}'), with its price level kept as feature PRICE, "
            "for timing rules that hold cash."
        ),
        source=f"derived from '{source}' (snapshot {snap}) and '{rf_dataset}'",
        licence=f"as the sources: {base.licence}",
        asset_class=base.asset_class,
        frequency=base.frequency,
        periods_per_year=base.periods_per_year,
        knowledge_time_rule=(
            f"as '{source}' ({base.knowledge_time_rule}); the bill rate of a day is treated "
            "as known at its close (it is set in advance)"
        ),
        knowledge_time_assumed=True,
        survivorship_free=base.survivorship_free,
        survivorship_note=base.survivorship_note,
        adjustment=(
            "Excess-return index: daily price return minus the bill's daily return, "
            "compounded from 100. Feature PRICE is the source close."
        ),
        known_issues=[
            "PRICE INDEX, NO DIVIDENDS: the returns are price returns, so holding the index "
            "earns less than a total-return investor; this flatters a rule that is out of the "
            "market part of the time by about the dividend yield times its time in cash.",
            (
                f"BILL RATE ESTIMATED after '{rf_dataset}' ends: its last value is carried "
                "forward, so the most recent excess returns use an estimated bill rate (the "
                "price feature is unaffected)."
                if carry_rate
                else f"Ends where '{rf_dataset}' ends; the bill rate is matched by UTC date "
                "and carried over dates it lacks."
            ),
            "No volume: liquidity limits do not bind (an index is not traded as such).",
            *[f"From '{source}': {issue}" for issue in base.known_issues],
        ],
    )
    return store.write_snapshot(
        card,
        {"bars": out_bars, "features": price},
        adapter=ADAPTER,
        source_params={
            "source": source,
            "source_snapshot": snap,
            "instrument": instrument,
            "rf_dataset": rf_dataset,
            "rf_series": rf_series,
            "carry_rate": carry_rate,
        },
    )


def rebuild(store: DataStore, dataset_id: str) -> Manifest:
    """Build ``dataset_id`` again from the latest snapshots of its sources, with the
    settings recorded when it was first built (for a daily refresh)."""
    m = store.manifest(dataset_id)
    if m.adapter != ADAPTER:
        raise ExcessBuildError(f"'{dataset_id}' was not built by quantlab data excess")
    p = m.source_params
    return build(
        store,
        source=str(p["source"]),
        instrument=str(p["instrument"]),
        dataset_id=dataset_id,
        rf_dataset=str(p["rf_dataset"]),
        rf_series=str(p["rf_series"]),
        carry_rate=bool(p.get("carry_rate", False)),
    )
