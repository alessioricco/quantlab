# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Parquet snapshot store (decision D6).

A snapshot is an immutable set of Parquet files described by a manifest. The snapshot ID
is a hash of the dataset ID, schema version and the *content* hash of every table, so
identical content always yields the same ID regardless of when or where it was written.

The store also owns each dataset's holdout boundary. It is fixed by policy at first
ingest and can only move forward; the point-in-time API reads it from here, so no caller
can supply a more permissive boundary of its own.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel

from quantlab.clock import utc_now
from quantlab.data import schemas
from quantlab.data.card import DataCard
from quantlab.data.validation import ValidationReport, validate_tables
from quantlab.domain.errors import DataValidationError
from quantlab.domain.hashing import content_hash
from quantlab.domain.timeutil import ensure_utc


class TableInfo(BaseModel):
    file: str
    content_sha256: str
    rows: int
    min_time: str | None
    max_time: str | None


class Manifest(BaseModel):
    dataset_id: str
    snapshot_id: str
    schema_version: int
    tables: dict[str, TableInfo]
    created_at: str
    adapter: str
    source_params: dict[str, Any]


def frame_content_hash(df: pl.DataFrame) -> str:
    """Hash of a frame's logical content (column names, types, values), independent of
    Parquet encoding details and library versions."""
    h = hashlib.sha256()
    for name in df.columns:
        col = df[name]
        h.update(name.encode())
        h.update(str(col.dtype).encode())
        if col.dtype == pl.String:
            h.update(col.null_count().to_bytes(8, "little"))
            h.update("\x1f".join(col.fill_null("\x00").to_list()).encode())
        elif col.dtype.is_temporal():
            h.update(col.dt.epoch("us").fill_null(-(2**62)).to_numpy().astype("<i8").tobytes())
        elif col.dtype == pl.Boolean:
            h.update(col.fill_null(False).to_numpy().astype(np.uint8).tobytes())
        else:
            h.update(col.cast(pl.Float64).to_numpy().astype("<f8").tobytes())
    return h.hexdigest()


def default_holdout_start(
    first: datetime, last: datetime, *, fraction: float, max_years: float
) -> datetime:
    """Policy: the most recent ``fraction`` of history or ``max_years``, whichever is shorter."""
    span = last - first
    by_fraction = last - span * fraction
    by_years = last - timedelta(days=365.25 * max_years)
    return max(by_fraction, by_years)


class DataStore:
    """Versioned dataset snapshots under ``root/<dataset>/<snapshot>/``."""

    def __init__(
        self, root: Path | str, *, holdout_fraction: float = 0.20, holdout_max_years: float = 5.0
    ):
        self.root = Path(root)
        self._fraction = holdout_fraction
        self._max_years = holdout_max_years

    # ---- writing -------------------------------------------------------------------

    def write_snapshot(
        self,
        card: DataCard,
        tables: dict[str, pl.DataFrame],
        *,
        adapter: str,
        source_params: dict[str, Any] | None = None,
        holdout_not_after: tuple[datetime, str] | None = None,
    ) -> Manifest:
        """Validate, write to staging, and atomically register a new snapshot.

        ``holdout_not_after`` is ``(boundary, reason)``: on the dataset's first snapshot the
        holdout starts no later than ``boundary`` (the same market is locked from then in
        another dataset; ``quantlab.data.markets``). It can only make the boundary earlier,
        and it never touches an existing ``lockbox.json``."""
        cleaned, report = validate_tables(tables)
        if not report.ok:
            raise DataValidationError("; ".join(report.errors))
        infos: dict[str, TableInfo] = {}
        for name, df in cleaned.items():
            tcol = (
                "ex_date"
                if name == "corporate_actions"
                else ("start" if name == "universe_membership" else "event_time")
            )
            infos[name] = TableInfo(
                file=f"{name}.parquet",
                content_sha256=frame_content_hash(df),
                rows=df.height,
                min_time=df[tcol].min().isoformat() if df.height else None,  # type: ignore[union-attr]
                max_time=df[tcol].max().isoformat() if df.height else None,  # type: ignore[union-attr]
            )
        snapshot_id = content_hash(
            {
                "dataset_id": card.dataset_id,
                "schema_version": schemas.SCHEMA_VERSION,
                "tables": {k: v.content_sha256 for k, v in sorted(infos.items())},
            }
        )[:16]
        ddir = self.root / card.dataset_id
        final = ddir / snapshot_id
        manifest = Manifest(
            dataset_id=card.dataset_id,
            snapshot_id=snapshot_id,
            schema_version=schemas.SCHEMA_VERSION,
            tables=infos,
            created_at=utc_now().isoformat(),
            adapter=adapter,
            source_params=source_params or {},
        )
        if not final.exists():
            staging = ddir / f".staging-{snapshot_id}-{os.getpid()}"
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir(parents=True)
            for name, df in cleaned.items():
                df.write_parquet(staging / f"{name}.parquet")
            card = card.model_copy(
                update={"validation": report.summary(), "coverage": self._coverage(cleaned)}
            )
            (staging / "card.json").write_text(card.model_dump_json(indent=2))
            (staging / "manifest.json").write_text(manifest.model_dump_json(indent=2))
            os.replace(staging, final)
        else:
            manifest = self.manifest(card.dataset_id, snapshot_id)
        self._write_atomic(ddir / "CURRENT", snapshot_id)
        self._init_holdout(card.dataset_id, cleaned, holdout_not_after)
        self.last_report: ValidationReport = report
        return manifest

    @staticmethod
    def _coverage(tables: dict[str, pl.DataFrame]) -> dict[str, Any]:
        if "bars" in tables and tables["bars"].height:
            b = tables["bars"]
            return {
                "instruments": b["instrument_id"].n_unique(),
                "first": b["event_time"].min().isoformat(),  # type: ignore[union-attr]
                "last": b["event_time"].max().isoformat(),  # type: ignore[union-attr]
                "bars": b.height,
            }
        if "macro" in tables and tables["macro"].height:
            m = tables["macro"]
            return {
                "series": m["series_id"].n_unique(),
                "first": m["event_time"].min().isoformat(),  # type: ignore[union-attr]
                "last": m["event_time"].max().isoformat(),  # type: ignore[union-attr]
            }
        return {}

    @staticmethod
    def _write_atomic(path: Path, text: str) -> None:
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(text)
        os.replace(tmp, path)

    # ---- holdout boundary ------------------------------------------------------------

    def _init_holdout(
        self,
        dataset: str,
        tables: dict[str, pl.DataFrame],
        not_after: tuple[datetime, str] | None = None,
    ) -> None:
        path = self.root / dataset / "lockbox.json"
        if path.exists():
            return
        main = tables.get("bars", tables.get("macro"))
        assert main is not None
        first, last = main["event_time"].min(), main["event_time"].max()
        assert isinstance(first, datetime)
        assert isinstance(last, datetime)
        start = default_holdout_start(
            first, last, fraction=self._fraction, max_years=self._max_years
        )
        rule = f"most recent {self._fraction:.0%} of history or {self._max_years:g} years, whichever is shorter"
        doc: dict[str, Any] = {
            "holdout_start": start.isoformat(),
            "rule": rule,
            "set_at": utc_now().isoformat(),
            "history": [],
        }
        if not_after is not None and ensure_utc(not_after[0]) < start:
            doc["holdout_start"] = ensure_utc(not_after[0]).isoformat()
            doc["capped_by"] = not_after[1]
        self._write_atomic(path, json.dumps(doc))

    def holdout_start(self, dataset: str) -> datetime:
        """Start of the protected holdout range for a dataset (inclusive)."""
        doc = json.loads((self.root / dataset / "lockbox.json").read_text())
        return ensure_utc(datetime.fromisoformat(doc["holdout_start"]))

    def advance_holdout(self, dataset: str, new_start: datetime) -> datetime:
        """Move the boundary forward (never backward). Returns the previous boundary.

        Called only by ``research.lockbox``, which logs the action and retires the
        hypotheses whose holdout has been exposed.
        """
        path = self.root / dataset / "lockbox.json"
        doc = json.loads(path.read_text())
        old = ensure_utc(datetime.fromisoformat(doc["holdout_start"]))
        new_start = ensure_utc(new_start)
        if new_start <= old:
            raise ValueError("the holdout boundary can only move forward")
        doc["history"].append(
            {"from": old.isoformat(), "to": new_start.isoformat(), "at": utc_now().isoformat()}
        )
        doc["holdout_start"] = new_start.isoformat()
        self._write_atomic(path, json.dumps(doc))
        return old

    # ---- reading ---------------------------------------------------------------------

    def list_datasets(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if (p / "CURRENT").exists())

    def instruments(self, dataset: str, snapshot: str | None = None) -> list[str]:
        """Instrument identifiers that have bars in a snapshot (names only, no values:
        prices are read through the point-in-time API)."""
        if not self.has_table(dataset, snapshot, "bars"):
            return []
        ids = self._scan(dataset, snapshot, "bars").select("instrument_id").unique().collect()
        return sorted(ids["instrument_id"].to_list())

    def latest_snapshot(self, dataset: str) -> str:
        path = self.root / dataset / "CURRENT"
        if not path.exists():
            raise KeyError(f"unknown dataset '{dataset}'")
        return path.read_text().strip()

    def snapshots(self, dataset: str) -> list[str]:
        ddir = self.root / dataset
        return sorted(p.name for p in ddir.iterdir() if (p / "manifest.json").exists())

    def _dir(self, dataset: str, snapshot: str | None) -> Path:
        snap = snapshot or self.latest_snapshot(dataset)
        path = self.root / dataset / snap
        if not (path / "manifest.json").exists():
            raise KeyError(f"unknown snapshot '{snap}' of dataset '{dataset}'")
        return path

    def manifest(self, dataset: str, snapshot: str | None = None) -> Manifest:
        return Manifest.model_validate_json(
            (self._dir(dataset, snapshot) / "manifest.json").read_text()
        )

    def card(self, dataset: str, snapshot: str | None = None) -> DataCard:
        return DataCard.model_validate_json(
            (self._dir(dataset, snapshot) / "card.json").read_text()
        )

    def has_table(self, dataset: str, snapshot: str | None, table: str) -> bool:
        return (self._dir(dataset, snapshot) / f"{table}.parquet").exists()

    def _scan(self, dataset: str, snapshot: str | None, table: str) -> pl.LazyFrame:
        """Raw table access. For use by ``quantlab.data.pit`` only: research code reads
        data exclusively through the point-in-time API."""
        return pl.scan_parquet(self._dir(dataset, snapshot) / f"{table}.parquet")

    def verify(self, dataset: str, snapshot: str | None = None) -> bool:
        """Re-hash stored tables against the manifest."""
        m = self.manifest(dataset, snapshot)
        d = self._dir(dataset, snapshot)
        return all(
            frame_content_hash(pl.read_parquet(d / info.file)) == info.content_sha256
            for info in m.tables.values()
        )
