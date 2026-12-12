# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Validation on ingest (docs/04-data.md). Failures block registration of a snapshot;
flags are recorded as data and never remove observations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from quantlab.data import schemas

SUSPECT_ABS_RETURN = 0.5  # a one-bar move beyond +-50% is flagged for review, not removed
STALE_RUN = 5  # this many consecutive unchanged closes with volume is flagged as stale


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> dict[str, object]:
        return {"errors": len(self.errors), "warnings": len(self.warnings), **self.counts}


def _check_schema(name: str, df: pl.DataFrame, report: ValidationReport) -> bool:
    expected = schemas.TABLES[name]
    ok = True
    for col, dtype in expected.items():
        if col not in df.columns:
            report.errors.append(f"{name}: missing column '{col}'")
            ok = False
        elif df.schema[col] != dtype:
            report.errors.append(
                f"{name}: column '{col}' has type {df.schema[col]}, expected {dtype} "
                "(timestamps must be timezone-aware UTC microseconds)"
            )
            ok = False
    return ok


def _check_knowledge_after_event(
    name: str, df: pl.DataFrame, event_col: str, report: ValidationReport
) -> None:
    bad = df.filter(pl.col("knowledge_time") < pl.col(event_col)).height
    if bad:
        report.errors.append(f"{name}: {bad} rows have knowledge_time before {event_col}")
    nulls = df.filter(pl.col("knowledge_time").is_null() | pl.col(event_col).is_null()).height
    if nulls:
        report.errors.append(f"{name}: {nulls} rows have a null {event_col} or knowledge_time")


def validate_bars(df: pl.DataFrame, report: ValidationReport) -> pl.DataFrame:
    """Validate bars and return them sorted, with flag columns added."""
    if not _check_schema("bars", df, report):
        return df
    df = df.select(list(schemas.BARS)).sort(schemas.SORT_KEYS["bars"])
    if df.height == 0:
        report.errors.append("bars: table is empty")
        return df
    dup = df.height - df.unique(subset=["instrument_id", "event_time"]).height
    if dup:
        report.errors.append(f"bars: {dup} duplicate (instrument_id, event_time) keys")
    _check_knowledge_after_event("bars", df, "event_time", report)

    price_cols = ["open", "high", "low", "close"]
    non_finite = df.filter(
        pl.any_horizontal(
            [pl.col(c).is_null() | ~pl.col(c).is_finite() for c in [*price_cols, "volume"]]
        )
    ).height
    if non_finite:
        report.errors.append(f"bars: {non_finite} rows with null or non-finite prices or volume")
    non_pos = df.filter(pl.any_horizontal([pl.col(c) <= 0 for c in price_cols])).height
    if non_pos:
        report.errors.append(f"bars: {non_pos} rows with non-positive prices")
    tol = 1e-9
    bad_hi = df.filter(pl.col("high") < pl.max_horizontal("open", "close") * (1 - tol)).height
    bad_lo = df.filter(pl.col("low") > pl.min_horizontal("open", "close") * (1 + tol)).height
    if bad_hi:
        report.errors.append(f"bars: {bad_hi} rows where high < max(open, close)")
    if bad_lo:
        report.errors.append(f"bars: {bad_lo} rows where low > min(open, close)")
    neg_vol = df.filter(pl.col("volume") < 0).height
    if neg_vol:
        report.errors.append(f"bars: {neg_vol} rows with negative volume")

    # Flags (never removed): suspect returns and stale closes.
    # Both rules look only backward, so a flag never depends on later data.
    df = df.with_columns(
        _ret=(pl.col("close") / pl.col("close").shift(1).over("instrument_id") - 1)
    )
    unchanged = ((pl.col("_ret") == 0.0) & (pl.col("volume") > 0)).fill_null(False)
    df = df.with_columns(
        flag_suspect_return=(pl.col("_ret").abs() > SUSPECT_ABS_RETURN).fill_null(False),
        _unch=unchanged,
        _run=(~unchanged).cum_sum().over("instrument_id"),
    ).with_columns(
        flag_stale=(pl.col("_unch").cum_sum().over(["instrument_id", "_run"]) >= STALE_RUN),
    )
    report.counts["suspect_returns"] = int(df["flag_suspect_return"].sum())
    report.counts["stale_bars"] = int(df["flag_stale"].sum())

    # Gaps against the dataset's own calendar (union of all session times).
    sessions = df["event_time"].unique().sort()
    spans = df.group_by("instrument_id").agg(
        first=pl.col("event_time").min(), last=pl.col("event_time").max(), n=pl.len()
    )
    s = sessions.to_numpy()
    lo = np.searchsorted(s, spans["first"].to_numpy(), side="left")
    hi = np.searchsorted(s, spans["last"].to_numpy(), side="right")
    expected = int((hi - lo).sum())
    report.counts["missing_bars"] = expected - df.height
    report.counts["bars"] = df.height
    report.counts["instruments"] = spans.height
    return df.drop(["_ret", "_unch", "_run"])


def validate_corporate_actions(
    df: pl.DataFrame, bars: pl.DataFrame | None, report: ValidationReport
) -> pl.DataFrame:
    if not _check_schema("corporate_actions", df, report):
        return df
    df = df.sort(schemas.SORT_KEYS["corporate_actions"])
    _check_knowledge_after_event_ca(df, report)
    bad_kind = df.filter(~pl.col("kind").is_in(["split", "dividend", "delisting"])).height
    if bad_kind:
        report.errors.append(f"corporate_actions: {bad_kind} rows with unknown kind")
    bad_val = df.filter(
        ((pl.col("kind") == "split") & (pl.col("value") <= 0))
        | ((pl.col("kind") == "dividend") & (pl.col("value") < 0))
        | ((pl.col("kind") == "delisting") & (pl.col("value") < 0))
        | pl.col("value").is_null()
    ).height
    if bad_val:
        report.errors.append(f"corporate_actions: {bad_val} rows with invalid value")
    dup = df.height - df.unique(subset=["instrument_id", "ex_date", "kind"]).height
    if dup:
        report.errors.append(
            f"corporate_actions: {dup} duplicate (instrument_id, ex_date, kind) keys"
        )
    if bars is not None and "close" in bars.columns and df.height and report.ok:
        # Splits should coincide with a price jump of roughly 1/ratio on the ex-date.
        b = bars.with_columns(prev=pl.col("close").shift(1).over("instrument_id"))
        j = df.filter(pl.col("kind") == "split").join(
            b.select("instrument_id", "event_time", "close", "prev"),
            left_on=["instrument_id", "ex_date"],
            right_on=["instrument_id", "event_time"],
            how="left",
        )
        unmatched = j.filter(pl.col("close").is_null()).height
        if unmatched:
            report.warnings.append(
                f"corporate_actions: {unmatched} splits have no bar on the ex-date"
            )
        implied = j.filter(pl.col("prev").is_not_null()).with_columns(
            err=((pl.col("close") * pl.col("value") / pl.col("prev")) - 1).abs()
        )
        off = implied.filter(pl.col("err") > 0.5).height
        report.counts["splits_not_reconciled"] = off
        if off:
            report.warnings.append(
                f"corporate_actions: {off} splits do not reconcile with the price jump"
            )
    return df


def _check_knowledge_after_event_ca(df: pl.DataFrame, report: ValidationReport) -> None:
    nulls = df.filter(pl.col("knowledge_time").is_null() | pl.col("ex_date").is_null()).height
    if nulls:
        report.errors.append(
            f"corporate_actions: {nulls} rows have a null ex_date or knowledge_time"
        )
    late = df.filter(pl.col("knowledge_time") > pl.col("ex_date")).height
    if late:
        # An action must be knowable by its ex-date bar, otherwise returns on that bar
        # would embed information the clock has not reached.
        report.errors.append(
            f"corporate_actions: {late} rows become known after their ex_date; "
            "the adapter must set knowledge_time <= ex_date (the bar on which it takes effect)"
        )


def validate_membership(df: pl.DataFrame, report: ValidationReport) -> pl.DataFrame:
    if not _check_schema("universe_membership", df, report):
        return df
    df = df.sort(schemas.SORT_KEYS["universe_membership"])
    bad = df.filter(pl.col("end").is_not_null() & (pl.col("end") <= pl.col("start"))).height
    if bad:
        report.errors.append(f"universe_membership: {bad} intervals end before they start")
    nulls = df.filter(pl.col("start").is_null() | pl.col("knowledge_time").is_null()).height
    if nulls:
        report.errors.append(
            f"universe_membership: {nulls} rows have a null start or knowledge_time"
        )
    nxt = df.with_columns(
        next_start=pl.col("start").shift(-1).over(["universe_id", "instrument_id"])
    ).filter(
        pl.col("next_start").is_not_null()
        & (pl.col("end").is_null() | (pl.col("end") > pl.col("next_start")))
    )
    if nxt.height:
        report.errors.append(
            f"universe_membership: {nxt.height} overlapping intervals for the same instrument"
        )
    return df


def validate_keyed(name: str, df: pl.DataFrame, report: ValidationReport) -> pl.DataFrame:
    """Features and macro: schema, knowledge after event, no exact duplicate vintages."""
    if not _check_schema(name, df, report):
        return df
    df = df.sort(schemas.SORT_KEYS[name])
    _check_knowledge_after_event(name, df, "event_time", report)
    dup = df.height - df.unique(subset=schemas.SORT_KEYS[name]).height
    if dup:
        report.errors.append(f"{name}: {dup} duplicate rows for the same key and knowledge_time")
    bad = df.filter(pl.col("value").is_null() | ~pl.col("value").is_finite()).height
    if bad:
        report.errors.append(f"{name}: {bad} null or non-finite values")
    return df


def validate_tables(
    tables: dict[str, pl.DataFrame],
) -> tuple[dict[str, pl.DataFrame], ValidationReport]:
    """Validate a bundle of tables. Returns cleaned (sorted, flagged) tables and the report."""
    report = ValidationReport()
    out: dict[str, pl.DataFrame] = {}
    unknown = set(tables) - set(schemas.TABLES)
    if unknown:
        report.errors.append(f"unknown tables: {sorted(unknown)}")
    if "bars" not in tables and "macro" not in tables:
        report.errors.append("a dataset needs a 'bars' or a 'macro' table")
    if "bars" in tables:
        out["bars"] = validate_bars(tables["bars"], report)
    if "corporate_actions" in tables:
        out["corporate_actions"] = validate_corporate_actions(
            tables["corporate_actions"], out.get("bars"), report
        )
    if "universe_membership" in tables:
        out["universe_membership"] = validate_membership(tables["universe_membership"], report)
    for name in ("features", "macro"):
        if name in tables:
            out[name] = validate_keyed(name, tables[name], report)
    return out, report
