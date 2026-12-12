# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Registry of custom forecasting models, stored by content hash in the metadata database.

The twin of ``quantlab.sandbox.store`` for interface ``model/v1``. The hash is of the
interface tag and the normalised source, so a signal and a model with identical source
have different hashes and live in different tables: a ``custom:<hash>`` model reference
can never resolve to a signal or the other way round. A row is written for every
registration whose code reached the conformance suite, including failures; rows are never
deleted or changed (triggers enforce it).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from quantlab.clock import utc_now
from quantlab.sandbox.store import CUSTOM_PREFIX, normalise_source
from quantlab.sandbox.store import code_hash as _code_hash

MODEL_INTERFACE = "model/v1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS custom_model (
    code_hash       TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    interface       TEXT NOT NULL,
    source          TEXT NOT NULL,
    passed          INTEGER NOT NULL CHECK (passed IN (0,1)),
    conformance     TEXT NOT NULL,
    isolation_level TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS custom_model_no_delete BEFORE DELETE ON custom_model
BEGIN SELECT RAISE(ABORT, 'custom models are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS custom_model_no_update BEFORE UPDATE ON custom_model
BEGIN SELECT RAISE(ABORT, 'custom models are immutable'); END;
"""


@dataclass(frozen=True)
class CustomModelRecord:
    code_hash: str
    name: str
    interface: str
    source: str
    passed: bool
    conformance: dict[str, Any]
    isolation_level: str
    created_at: str

    @property
    def reference(self) -> str:
        """The model name a forecast spec uses: ``custom:<hash>``."""
        return CUSTOM_PREFIX + self.code_hash

    def summary(self) -> dict[str, Any]:
        return {
            "code_hash": self.code_hash,
            "reference": self.reference,
            "name": self.name,
            "interface": self.interface,
            "usable": self.passed,
            "conformance_passed": self.passed,
            "isolation_level": self.isolation_level,
            "created_at": self.created_at,
            "targets": self.conformance.get("targets", []),
            "defaults": self.conformance.get("defaults", {}),
            "min_history": self.conformance.get("min_history", {}),
            "description": self.conformance.get("description", ""),
            "warnings": self.conformance.get("warnings", []),
        }


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)


def code_hash(source: str) -> str:
    """Content hash of custom model code (interface ``model/v1``)."""
    return _code_hash(source, MODEL_INTERFACE)


def _record(row: sqlite3.Row) -> CustomModelRecord:
    return CustomModelRecord(
        code_hash=row["code_hash"],
        name=row["name"],
        interface=row["interface"],
        source=row["source"],
        passed=bool(row["passed"]),
        conformance=json.loads(row["conformance"]),
        isolation_level=row["isolation_level"],
        created_at=row["created_at"],
    )


def get(conn: sqlite3.Connection, digest: str) -> CustomModelRecord | None:
    ensure_schema(conn)
    row = conn.execute("SELECT * FROM custom_model WHERE code_hash=?", (digest,)).fetchone()
    return _record(row) if row is not None else None


def list_all(conn: sqlite3.Connection) -> list[CustomModelRecord]:
    ensure_schema(conn)
    rows = conn.execute("SELECT * FROM custom_model ORDER BY created_at, code_hash").fetchall()
    return [_record(r) for r in rows]


def insert(
    conn: sqlite3.Connection,
    *,
    digest: str,
    name: str,
    source: str,
    passed: bool,
    conformance: dict[str, Any],
    isolation_level: str,
) -> CustomModelRecord:
    ensure_schema(conn)
    conn.execute(
        "INSERT INTO custom_model(code_hash, name, interface, source, passed, conformance,"
        " isolation_level, created_at) VALUES (?,?,?,?,?,?,?,?)",
        (
            digest,
            name,
            MODEL_INTERFACE,
            normalise_source(source),
            int(passed),
            json.dumps(conformance, sort_keys=True),
            isolation_level,
            utc_now().isoformat(),
        ),
    )
    record = get(conn, digest)
    assert record is not None
    return record
