# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""SQLite metadata store: connection handling and forward-only migrations.

One file (``meta.sqlite``, WAL mode) holds hypotheses, the trial ledger, lockbox state,
jobs and dataset records. Migrations are ordered SQL scripts applied once each and tracked
with ``PRAGMA user_version`` (see docs/adr/0001-stack.md for why this replaces Alembic).

Append-only guarantees for the trial ledger are enforced by triggers defined here, so they
hold for any client of the database, not only for this code base.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

MIGRATIONS: list[str] = [
    # 1: jobs
    """
    CREATE TABLE job (
        job_id      INTEGER PRIMARY KEY AUTOINCREMENT,
        kind        TEXT NOT NULL,
        payload     TEXT NOT NULL,
        status      TEXT NOT NULL CHECK (status IN ('queued','running','done','failed','cancelled')),
        result      TEXT,
        error       TEXT,
        created_at  TEXT NOT NULL,
        started_at  TEXT,
        finished_at TEXT
    );
    CREATE INDEX job_status ON job(status, job_id);
    """,
    # 2: research record
    """
    CREATE TABLE hypothesis (
        hypothesis_id TEXT PRIMARY KEY,
        family        TEXT NOT NULL,
        status        TEXT NOT NULL,
        spec          TEXT NOT NULL,
        spec_hash     TEXT NOT NULL,
        parent_id     TEXT REFERENCES hypothesis(hypothesis_id),
        created_at    TEXT NOT NULL,
        registered_at TEXT,
        frozen_experiment_hash TEXT,
        evaluation    TEXT,
        holdout       TEXT,
        verdict       TEXT,
        abandoned_reason TEXT
    );
    CREATE TABLE hypothesis_event (
        event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
        hypothesis_id TEXT NOT NULL REFERENCES hypothesis(hypothesis_id),
        at            TEXT NOT NULL,
        event         TEXT NOT NULL,
        detail        TEXT
    );
    CREATE TRIGGER hypothesis_no_delete BEFORE DELETE ON hypothesis
    BEGIN SELECT RAISE(ABORT, 'hypotheses are never deleted; abandon instead'); END;
    CREATE TRIGGER hypothesis_event_no_delete BEFORE DELETE ON hypothesis_event
    BEGIN SELECT RAISE(ABORT, 'hypothesis events are append-only'); END;
    CREATE TRIGGER hypothesis_event_no_update BEFORE UPDATE ON hypothesis_event
    BEGIN SELECT RAISE(ABORT, 'hypothesis events are append-only'); END;

    CREATE TABLE trial (
        trial_id      INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at    TEXT NOT NULL,
        finished_at   TEXT,
        hypothesis_id TEXT,
        family        TEXT NOT NULL,
        kind          TEXT NOT NULL,
        spec          TEXT NOT NULL,
        spec_hash     TEXT NOT NULL,
        dataset       TEXT NOT NULL,
        snapshot      TEXT NOT NULL,
        synthetic     INTEGER NOT NULL CHECK (synthetic IN (0,1)),
        scope         TEXT NOT NULL CHECK (scope IN ('exploration','holdout')),
        period_start  TEXT NOT NULL,
        period_end    TEXT NOT NULL,
        code_version  TEXT NOT NULL,
        seed          INTEGER NOT NULL,
        status        TEXT NOT NULL CHECK (status IN ('started','finished','failed','cancelled')),
        headline      TEXT,
        error         TEXT,
        initiator     TEXT NOT NULL
    );
    CREATE INDEX trial_family ON trial(family, synthetic, scope);
    CREATE INDEX trial_spec ON trial(spec_hash, snapshot, scope, status);
    CREATE TRIGGER trial_no_delete BEFORE DELETE ON trial
    BEGIN SELECT RAISE(ABORT, 'the trial ledger is append-only'); END;
    CREATE TRIGGER trial_terminal_is_final BEFORE UPDATE ON trial
    WHEN OLD.status <> 'started'
    BEGIN SELECT RAISE(ABORT, 'a finished trial cannot be modified'); END;
    CREATE TRIGGER trial_identity_is_final BEFORE UPDATE ON trial
    WHEN NEW.spec_hash <> OLD.spec_hash OR NEW.family <> OLD.family OR NEW.snapshot <> OLD.snapshot
      OR NEW.scope <> OLD.scope OR NEW.synthetic <> OLD.synthetic OR NEW.started_at <> OLD.started_at
      OR NEW.dataset <> OLD.dataset OR NEW.seed <> OLD.seed
    BEGIN SELECT RAISE(ABORT, 'trial identity fields are immutable'); END;

    CREATE TABLE lockbox_event (
        event_id  INTEGER PRIMARY KEY AUTOINCREMENT,
        at        TEXT NOT NULL,
        dataset   TEXT,
        hypothesis_id TEXT,
        event     TEXT NOT NULL,
        detail    TEXT
    );
    CREATE TRIGGER lockbox_event_no_delete BEFORE DELETE ON lockbox_event
    BEGIN SELECT RAISE(ABORT, 'lockbox events are append-only'); END;
    CREATE TRIGGER lockbox_event_no_update BEFORE UPDATE ON lockbox_event
    BEGIN SELECT RAISE(ABORT, 'lockbox events are append-only'); END;
    CREATE TABLE holdout_token (
        token_id      TEXT PRIMARY KEY,
        hypothesis_id TEXT NOT NULL UNIQUE REFERENCES hypothesis(hypothesis_id),
        dataset       TEXT NOT NULL,
        experiment_hash TEXT NOT NULL,
        issued_at     TEXT NOT NULL,
        used_at       TEXT,
        trial_id      INTEGER
    );
    CREATE TRIGGER holdout_token_no_delete BEFORE DELETE ON holdout_token
    BEGIN SELECT RAISE(ABORT, 'holdout tokens are never deleted'); END;
    """,
    # 3: registration and evaluation are frozen once written
    """
    CREATE TRIGGER hypothesis_spec_frozen BEFORE UPDATE ON hypothesis
    WHEN OLD.registered_at IS NOT NULL
     AND (NEW.spec <> OLD.spec OR NEW.spec_hash <> OLD.spec_hash OR NEW.family <> OLD.family
          OR NEW.registered_at IS NOT OLD.registered_at)
    BEGIN SELECT RAISE(ABORT, 'a registered hypothesis is frozen; amend it as a new hypothesis'); END;
    CREATE TRIGGER hypothesis_evaluation_frozen BEFORE UPDATE ON hypothesis
    WHEN (OLD.evaluation IS NOT NULL AND NEW.evaluation IS NOT OLD.evaluation)
      OR (OLD.holdout IS NOT NULL AND NEW.holdout IS NOT OLD.holdout)
      OR (OLD.frozen_experiment_hash IS NOT NULL AND NEW.frozen_experiment_hash IS NOT OLD.frozen_experiment_hash)
    BEGIN SELECT RAISE(ABORT, 'evaluation and holdout results are recorded once and never rewritten'); END;
    """,
    # 4: holdout requests made through the tool layer wait for out-of-band user approval
    """
    CREATE TABLE holdout_request (
        request_id    INTEGER PRIMARY KEY AUTOINCREMENT,
        hypothesis_id TEXT NOT NULL REFERENCES hypothesis(hypothesis_id),
        requested_by  TEXT NOT NULL,
        requested_at  TEXT NOT NULL,
        status        TEXT NOT NULL CHECK (status IN ('pending','approved','rejected')),
        decided_at    TEXT
    );
    CREATE TRIGGER holdout_request_no_delete BEFORE DELETE ON holdout_request
    BEGIN SELECT RAISE(ABORT, 'holdout requests are never deleted'); END;
    """,
    # 5: live forecasts (docs/adr/0010-live-forecasts.md). Their own append-only ledger,
    # separate from the trial table, so no trial-counting query can include them.
    """
    CREATE TABLE live_forecast (
        live_id         INTEGER PRIMARY KEY AUTOINCREMENT,
        made_at         TEXT NOT NULL,
        finished_at     TEXT,
        hypothesis_id   TEXT NOT NULL REFERENCES hypothesis(hypothesis_id),
        family          TEXT NOT NULL,
        dataset         TEXT NOT NULL,
        snapshot        TEXT NOT NULL,
        experiment_hash TEXT NOT NULL,
        model           TEXT NOT NULL,
        target          TEXT NOT NULL,
        horizon         INTEGER NOT NULL,
        last_observation TEXT NOT NULL,
        code_version    TEXT NOT NULL,
        seed            INTEGER NOT NULL,
        status          TEXT NOT NULL CHECK (status IN ('started','finished','failed')),
        forecast        TEXT,
        error           TEXT,
        initiator       TEXT NOT NULL
    );
    CREATE TRIGGER live_forecast_no_delete BEFORE DELETE ON live_forecast
    BEGIN SELECT RAISE(ABORT, 'the live-forecast ledger is append-only'); END;
    CREATE TRIGGER live_forecast_terminal_is_final BEFORE UPDATE ON live_forecast
    WHEN OLD.status <> 'started'
    BEGIN SELECT RAISE(ABORT, 'a finished live forecast cannot be modified'); END;
    CREATE TRIGGER live_forecast_identity_is_final BEFORE UPDATE ON live_forecast
    WHEN NEW.hypothesis_id <> OLD.hypothesis_id OR NEW.dataset <> OLD.dataset
      OR NEW.snapshot <> OLD.snapshot OR NEW.made_at <> OLD.made_at
      OR NEW.last_observation <> OLD.last_observation OR NEW.model <> OLD.model
    BEGIN SELECT RAISE(ABORT, 'live-forecast identity fields are immutable'); END;
    """,
    # Live signals (ADR 0010, addendum of 2026-12-14): the position of an evaluated
    # strategy hypothesis's frozen rule after the last observation; never a trial.
    """
    CREATE TABLE live_signal (
        signal_id       INTEGER PRIMARY KEY AUTOINCREMENT,
        made_at         TEXT NOT NULL,
        finished_at     TEXT,
        hypothesis_id   TEXT NOT NULL REFERENCES hypothesis(hypothesis_id),
        family          TEXT NOT NULL,
        dataset         TEXT NOT NULL,
        snapshot        TEXT NOT NULL,
        experiment_hash TEXT NOT NULL,
        last_observation TEXT NOT NULL,
        code_version    TEXT NOT NULL,
        status          TEXT NOT NULL CHECK (status IN ('started','finished','failed')),
        positions       TEXT,
        error           TEXT,
        initiator       TEXT NOT NULL
    );
    CREATE TRIGGER live_signal_no_delete BEFORE DELETE ON live_signal
    BEGIN SELECT RAISE(ABORT, 'live signals are append-only'); END;
    CREATE TRIGGER live_signal_terminal_is_final BEFORE UPDATE ON live_signal
    WHEN OLD.status <> 'started'
    BEGIN SELECT RAISE(ABORT, 'a finished live signal cannot be modified'); END;
    CREATE TRIGGER live_signal_identity_is_final BEFORE UPDATE ON live_signal
    WHEN NEW.hypothesis_id <> OLD.hypothesis_id OR NEW.dataset <> OLD.dataset
      OR NEW.snapshot <> OLD.snapshot OR NEW.made_at <> OLD.made_at
      OR NEW.last_observation <> OLD.last_observation
    BEGIN SELECT RAISE(ABORT, 'live-signal identity fields are immutable'); END;
    """,
]


def connect(path: Path | str) -> sqlite3.Connection:
    """Open (creating and migrating if needed) the metadata database."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations. Returns the resulting schema version."""
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    for i in range(version, len(MIGRATIONS)):
        conn.executescript(
            "BEGIN;\n" + MIGRATIONS[i] + f"\nPRAGMA user_version = {i + 1};\nCOMMIT;"
        )
    return len(MIGRATIONS)
