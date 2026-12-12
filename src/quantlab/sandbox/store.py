# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Registry of custom signals, stored by content hash in the metadata database.

A row is written for every registration attempt whose code reached the conformance suite,
including failures: a failed signal is on record but cannot be used. Rows are never
deleted or changed (triggers enforce it), so a spec that names ``custom:<hash>`` can always
be re-run against exactly the code it ran with.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from quantlab.clock import utc_now
from quantlab.domain.hashing import content_hash

SIGNAL_INTERFACE = "signal/v1"
CUSTOM_PREFIX = "custom:"
_HASH = re.compile(r"^[0-9a-f]{64}$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS custom_signal (
    code_hash       TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    interface       TEXT NOT NULL,
    source          TEXT NOT NULL,
    passed          INTEGER NOT NULL CHECK (passed IN (0,1)),
    conformance     TEXT NOT NULL,
    isolation_level TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS custom_signal_no_delete BEFORE DELETE ON custom_signal
BEGIN SELECT RAISE(ABORT, 'custom signals are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS custom_signal_no_update BEFORE UPDATE ON custom_signal
BEGIN SELECT RAISE(ABORT, 'custom signals are immutable'); END;
"""


@dataclass(frozen=True)
class CustomSignalRecord:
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
        """The signal name a spec uses: ``custom:<hash>``."""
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
            "defaults": self.conformance.get("defaults", {}),
            "features": self.conformance.get("features", []),
            "description": self.conformance.get("description", ""),
        }


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)


def normalise_source(source: str) -> str:
    """Line endings and trailing blank space do not change what the code is."""
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip("\n") + "\n"


def code_hash(source: str, interface: str = SIGNAL_INTERFACE) -> str:
    """Content hash of custom code: same code, same hash."""
    return content_hash({"interface": interface, "source": normalise_source(source)})


def parse_reference(name: str) -> str | None:
    """The code hash in a ``custom:<hash>`` signal name, or ``None`` for other names."""
    if not name.startswith(CUSTOM_PREFIX):
        return None
    digest = name[len(CUSTOM_PREFIX) :]
    return digest if _HASH.match(digest) else None


def _record(row: sqlite3.Row) -> CustomSignalRecord:
    return CustomSignalRecord(
        code_hash=row["code_hash"],
        name=row["name"],
        interface=row["interface"],
        source=row["source"],
        passed=bool(row["passed"]),
        conformance=json.loads(row["conformance"]),
        isolation_level=row["isolation_level"],
        created_at=row["created_at"],
    )


def get(conn: sqlite3.Connection, digest: str) -> CustomSignalRecord | None:
    ensure_schema(conn)
    row = conn.execute("SELECT * FROM custom_signal WHERE code_hash=?", (digest,)).fetchone()
    return _record(row) if row is not None else None


def list_all(conn: sqlite3.Connection) -> list[CustomSignalRecord]:
    ensure_schema(conn)
    rows = conn.execute("SELECT * FROM custom_signal ORDER BY created_at, code_hash").fetchall()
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
    interface: str = SIGNAL_INTERFACE,
) -> CustomSignalRecord:
    ensure_schema(conn)
    conn.execute(
        "INSERT INTO custom_signal(code_hash, name, interface, source, passed, conformance,"
        " isolation_level, created_at) VALUES (?,?,?,?,?,?,?,?)",
        (
            digest,
            name,
            interface,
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
