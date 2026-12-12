# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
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


def claim_next(conn: sqlite3.Connection, kinds: list[str] | None = None) -> dict[str, Any] | None:
    """Atomically mark the oldest queued job as running and return it. With ``kinds``,
    only jobs of those kinds are considered, so a worker never claims work it cannot do."""
    where, args = "status='queued'", []
    if kinds is not None:
        if not kinds:
            return None
        where += f" AND kind IN ({','.join('?' for _ in kinds)})"
        args = list(kinds)
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute(
            f"SELECT * FROM job WHERE {where} ORDER BY job_id LIMIT 1", args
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


def list_jobs(
    conn: sqlite3.Connection, *, kind: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    """Most recent jobs first."""
    sql, args = "SELECT * FROM job", []
    if kind is not None:
        sql += " WHERE kind=?"
        args.append(kind)
    rows = conn.execute(sql + " ORDER BY job_id DESC LIMIT ?", (*args, limit)).fetchall()
    return [dict(r) for r in rows]


def fail_interrupted(conn: sqlite3.Connection, *, kind: str | None = None) -> int:
    """Close jobs left ``running`` by a worker that died. Call when a worker starts and no
    other worker is alive: a job is never re-run automatically, because it may already
    have spent a trial; the caller decides whether to submit it again."""
    sql, args = (
        "UPDATE job SET status='failed', error=?, finished_at=? WHERE status='running'",
        [
            "interrupted: the worker stopped before this job finished",
            utc_now().isoformat(),
        ],
    )
    if kind is not None:
        sql += " AND kind=?"
        args.append(kind)
    return conn.execute(sql, args).rowcount


def run_one(conn: sqlite3.Connection, handlers: dict[str, Handler]) -> int | None:
    """Claim and execute one job of a kind this worker has a handler for. Returns its id,
    or None if there is none queued."""
    job = claim_next(conn, sorted(handlers))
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
