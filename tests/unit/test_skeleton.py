# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""M0 acceptance: sockets are blocked, boundaries are enforced, the skeleton works."""

from __future__ import annotations

import os
import shutil
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from pytest_socket import SocketBlockedError
from typer.testing import CliRunner

from quantlab import __version__, metadb
from quantlab.entrypoints.cli import app
from quantlab.jobs import queue

REPO = Path(__file__).resolve().parents[2]


def test_socket_in_a_test_fails_clearly() -> None:
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)


def test_forbidden_import_fails_boundary_check(tmp_path: Path) -> None:
    shutil.copytree(REPO / "src", tmp_path / "src")
    shutil.copy(REPO / "pyproject.toml", tmp_path / "pyproject.toml")
    probe = tmp_path / "src" / "quantlab" / "domain" / "probe_violation.py"
    probe.write_text("import quantlab.agent  # forbidden: domain must not import the agent\n")
    exe = Path(sys.executable).parent / "lint-imports"
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "src")}
    out = subprocess.run(
        [str(exe), "--config", "pyproject.toml"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode != 0, out.stdout
    assert "BROKEN" in out.stdout


def test_cli_version_and_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert __version__ in res.stdout
    res = runner.invoke(app, ["status"])
    assert res.exit_code == 0, res.stdout
    assert "trials" in res.stdout.lower()


def test_migrations_are_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "meta.sqlite"
    conn = metadb.connect(path)
    v1 = conn.execute("PRAGMA user_version").fetchone()[0]
    conn.close()
    conn = metadb.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == v1 == len(metadb.MIGRATIONS)


def test_job_queue_roundtrip_and_failure_is_recorded() -> None:
    conn = metadb.connect(":memory:")
    ok = queue.enqueue(conn, "double", {"x": 2})
    bad = queue.enqueue(conn, "boom", {})
    skipped = queue.enqueue(conn, "double", {"x": 1})
    assert queue.cancel(conn, skipped)

    def boom(_: dict) -> dict:
        raise RuntimeError("nope")

    handlers = {"double": lambda p: {"y": p["x"] * 2}, "boom": boom}
    assert queue.run_one(conn, handlers) == ok
    assert queue.run_one(conn, handlers) == bad
    assert queue.run_one(conn, handlers) is None
    assert queue.get(conn, ok)["status"] == "done"
    assert '"y": 4' in queue.get(conn, ok)["result"]
    failed = queue.get(conn, bad)
    assert failed["status"] == "failed"
    assert "nope" in failed["error"]
    assert queue.counts(conn) == {"cancelled": 1, "done": 1, "failed": 1}


def test_ledger_tables_reject_delete() -> None:
    conn = metadb.connect(":memory:")
    conn.execute(
        "INSERT INTO trial(started_at,family,kind,spec,spec_hash,dataset,snapshot,synthetic,scope,"
        "period_start,period_end,code_version,seed,status,initiator) "
        "VALUES ('t','f','backtest','{}','h','d','s',0,'exploration','a','b','c',1,'started','user')"
    )
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM trial")
    conn.execute("UPDATE trial SET status='finished'")
    with pytest.raises(sqlite3.IntegrityError, match="cannot be modified"):
        conn.execute("UPDATE trial SET status='failed'")


def test_worker_claims_only_kinds_it_can_handle_and_interrupted_jobs_are_closed() -> None:
    conn = metadb.connect(":memory:")
    other = queue.enqueue(conn, "someone-elses", {})
    mine = queue.enqueue(conn, "double", {"x": 3})
    handlers = {"double": lambda p: {"y": p["x"] * 2}}
    assert queue.run_one(conn, handlers) == mine  # the older foreign job is left alone
    assert queue.run_one(conn, handlers) is None
    assert queue.get(conn, other)["status"] == "queued"
    assert queue.claim_next(conn, []) is None
    assert [j["job_id"] for j in queue.list_jobs(conn)] == [mine, other]
    assert [j["job_id"] for j in queue.list_jobs(conn, kind="double")] == [mine]
    # A worker dies mid-job: the job is closed as failed, never silently re-run.
    claimed = queue.claim_next(conn)
    assert claimed is not None
    assert claimed["job_id"] == other
    assert queue.fail_interrupted(conn, kind="double") == 0
    assert queue.fail_interrupted(conn) == 1
    assert queue.get(conn, other)["status"] == "failed"
    assert "interrupted" in queue.get(conn, other)["error"]
