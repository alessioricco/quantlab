"""Job table: long work survives restarts and needs no message broker (decision D9)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from typing import Any

from quantlab.clock import utc_now

Handler = Callable[[dict[str, Any]], dict[str, Any]]


def enqueue(conn: sqlite3.Connection, kind: str, payload: dict[str, Any]) -> int:
    cur = conn.execute(
        "INSERT INTO job(kind, payload, status, created_at) VALUES (?,?,?,?)",
        (kind, json.dumps(payload, sort_keys=True), "queued", utc_now().isoformat()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def get(conn: sqlite3.Connection, job_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM job WHERE job_id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def cancel(conn: sqlite3.Connection, job_id: int) -> bool:
    cur = conn.execute(
        "UPDATE job SET status='cancelled', finished_at=? WHERE job_id=? AND status='queued'",
        (utc_now().isoformat(), job_id),
    )
    return cur.rowcount == 1


def claim_next(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """Atomically mark the oldest queued job as running and return it."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute(
            "SELECT * FROM job WHERE status='queued' ORDER BY job_id LIMIT 1"
        ).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        conn.execute(
            "UPDATE job SET status='running', started_at=? WHERE job_id=?",
            (utc_now().isoformat(), row["job_id"]),
        )
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return {**dict(row), "status": "running"}


def run_one(conn: sqlite3.Connection, handlers: dict[str, Handler]) -> int | None:
    """Claim and execute one job. Returns its id, or None if the queue is empty."""
    job = claim_next(conn)
    if job is None:
        return None
    job_id = int(job["job_id"])
    try:
        handler = handlers[job["kind"]]
        result = handler(json.loads(job["payload"]))
        conn.execute(
            "UPDATE job SET status='done', result=?, finished_at=? WHERE job_id=?",
            (json.dumps(result, default=str), utc_now().isoformat(), job_id),
        )
    except Exception as exc:
        conn.execute(
            "UPDATE job SET status='failed', error=?, finished_at=? WHERE job_id=?",
            (f"{type(exc).__name__}: {exc}", utc_now().isoformat(), job_id),
        )
    return job_id


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute("SELECT status, COUNT(*) AS n FROM job GROUP BY status").fetchall()
    return {r["status"]: int(r["n"]) for r in rows}
