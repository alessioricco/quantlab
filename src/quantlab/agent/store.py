# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Persistence for conversations, tool calls, model calls, pending confirmations and
budgets. Tables live in the metadata database and are created on demand by
``ensure_schema`` (the migration list in ``metadb.py`` belongs to another milestone).

Full prompts are kept in a separate table (``agent_model_prompt``) so they can be purged
without losing the accounting in ``agent_model_call``.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any

from quantlab.clock import utc_now
from quantlab.domain.hashing import content_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_conversation (
    conversation_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    title TEXT,
    private_at_start INTEGER NOT NULL DEFAULT 0,
    summary TEXT,
    summary_upto INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS agent_message (
    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES agent_conversation(conversation_id),
    role TEXT NOT NULL CHECK (role IN ('user','assistant','decision')),
    content TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_tool_call (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    call_id TEXT,
    name TEXT NOT NULL,
    arguments TEXT NOT NULL,
    result TEXT NOT NULL,
    result_hash TEXT NOT NULL,
    ok INTEGER NOT NULL,
    executed INTEGER NOT NULL DEFAULT 1,
    initiator TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_model_call (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT,
    task TEXT NOT NULL,
    model TEXT NOT NULL,
    local INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    prompt_hash TEXT NOT NULL,
    prompt_version TEXT,
    stop_reason TEXT,
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_model_prompt (
    model_call_id INTEGER PRIMARY KEY REFERENCES agent_model_call(id),
    prompt TEXT NOT NULL,
    response TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_pending (
    pending_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    arguments TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','confirmed','declined')),
    created_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE TABLE IF NOT EXISTS agent_probe (
    model TEXT PRIMARY KEY,
    results TEXT NOT NULL,
    probed_at TEXT NOT NULL
);
"""


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


@dataclass(frozen=True)
class StoredMessage:
    message_id: int
    role: str  # user | assistant | decision
    content: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class StoredToolCall:
    id: int
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    ok: bool
    executed: bool
    initiator: str


@dataclass(frozen=True)
class Pending:
    pending_id: str
    conversation_id: str
    tool: str
    arguments: dict[str, Any]
    reason: str
    status: str


class BudgetExceeded(Exception):
    def __init__(self, scope: str, spent: float, cap: float) -> None:
        self.scope = scope
        self.spent = spent
        self.cap = cap
        super().__init__(
            f"the {scope} spend cap of ${cap:.2f} has been reached (${spent:.4f} spent)"
        )


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str, sort_keys=True)


class AgentStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        ensure_schema(conn)

    # --- conversations and messages ---

    def new_conversation(self, *, private: bool = False, title: str | None = None) -> str:
        cid = "C-" + uuid.uuid4().hex[:12]
        self.conn.execute(
            "INSERT INTO agent_conversation(conversation_id, created_at, title, private_at_start)"
            " VALUES (?,?,?,?)",
            (cid, utc_now().isoformat(), title, int(private)),
        )
        return cid

    def conversation(self, conversation_id: str) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT * FROM agent_conversation WHERE conversation_id=?", (conversation_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no conversation {conversation_id}")
        return dict(row)

    def conversations(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM agent_conversation ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def add_message(
        self, conversation_id: str, role: str, content: str, meta: dict[str, Any] | None = None
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO agent_message(conversation_id, role, content, meta, created_at)"
            " VALUES (?,?,?,?,?)",
            (conversation_id, role, content, _dumps(meta or {}), utc_now().isoformat()),
        )
        return int(cur.lastrowid or 0)

    def messages(self, conversation_id: str, *, after: int = 0) -> list[StoredMessage]:
        rows = self.conn.execute(
            "SELECT * FROM agent_message WHERE conversation_id=? AND message_id>? ORDER BY message_id",
            (conversation_id, after),
        ).fetchall()
        return [
            StoredMessage(r["message_id"], r["role"], r["content"], json.loads(r["meta"]))
            for r in rows
        ]

    def summary(self, conversation_id: str) -> tuple[str, int]:
        c = self.conversation(conversation_id)
        return (c["summary"] or ""), int(c["summary_upto"])

    def set_summary(self, conversation_id: str, summary: str, upto: int) -> None:
        self.conn.execute(
            "UPDATE agent_conversation SET summary=?, summary_upto=? WHERE conversation_id=?",
            (summary, upto, conversation_id),
        )

    # --- tool calls ---

    def log_tool_call(
        self,
        conversation_id: str,
        *,
        call_id: str | None,
        name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        initiator: str,
        executed: bool = True,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO agent_tool_call(conversation_id, call_id, name, arguments, result,"
            " result_hash, ok, executed, initiator, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                conversation_id,
                call_id,
                name,
                _dumps(arguments),
                _dumps(result),
                content_hash(json.loads(_dumps(result))),
                int(bool(result.get("ok"))),
                int(executed),
                initiator,
                utc_now().isoformat(),
            ),
        )
        return int(cur.lastrowid or 0)

    def tool_calls(self, conversation_id: str, *, after: int = 0) -> list[StoredToolCall]:
        rows = self.conn.execute(
            "SELECT * FROM agent_tool_call WHERE conversation_id=? AND id>? ORDER BY id",
            (conversation_id, after),
        ).fetchall()
        return [
            StoredToolCall(
                r["id"],
                r["name"],
                json.loads(r["arguments"]),
                json.loads(r["result"]),
                bool(r["ok"]),
                bool(r["executed"]),
                r["initiator"],
            )
            for r in rows
        ]

    # --- model calls and budgets ---

    def log_model_call(
        self,
        conversation_id: str | None,
        *,
        task: str,
        model: str,
        local: bool,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        latency_ms: float,
        prompt: Any,
        response: Any,
        prompt_version: str | None = None,
        stop_reason: str | None = None,
        error: str | None = None,
        store_prompt: bool = True,
    ) -> int:
        prompt_json = json.loads(_dumps(prompt))
        cur = self.conn.execute(
            "INSERT INTO agent_model_call(conversation_id, task, model, local, input_tokens,"
            " output_tokens, cost_usd, latency_ms, prompt_hash, prompt_version, stop_reason,"
            " error, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                conversation_id,
                task,
                model,
                int(local),
                input_tokens,
                output_tokens,
                cost_usd,
                latency_ms,
                content_hash(prompt_json),
                prompt_version,
                stop_reason,
                error,
                utc_now().isoformat(),
            ),
        )
        call_id = int(cur.lastrowid or 0)
        if store_prompt:
            self.conn.execute(
                "INSERT INTO agent_model_prompt(model_call_id, prompt, response) VALUES (?,?,?)",
                (call_id, _dumps(prompt_json), _dumps(response)),
            )
        return call_id

    def model_calls(self, conversation_id: str | None = None) -> list[dict[str, Any]]:
        if conversation_id is None:
            rows = self.conn.execute("SELECT * FROM agent_model_call ORDER BY id").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM agent_model_call WHERE conversation_id=? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def purge_prompts(self, *, before: str | None = None) -> int:
        """Delete stored prompts and responses (the accounting rows stay)."""
        if before is None:
            cur = self.conn.execute("DELETE FROM agent_model_prompt")
        else:
            cur = self.conn.execute(
                "DELETE FROM agent_model_prompt WHERE model_call_id IN"
                " (SELECT id FROM agent_model_call WHERE created_at < ?)",
                (before,),
            )
        return int(cur.rowcount)

    def spend_conversation(self, conversation_id: str) -> float:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) AS s FROM agent_model_call WHERE conversation_id=?",
            (conversation_id,),
        ).fetchone()
        return float(row["s"])

    def spend_today(self) -> float:
        day = utc_now().date().isoformat()
        row = self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) AS s FROM agent_model_call"
            " WHERE substr(created_at, 1, 10)=?",
            (day,),
        ).fetchone()
        return float(row["s"])

    def check_budget(
        self, conversation_id: str | None, *, conversation_cap: float, daily_cap: float
    ) -> None:
        """Raise ``BudgetExceeded`` if a cap is already reached. Called before every
        hosted-model call; local calls cost nothing and are not capped."""
        if conversation_id is not None:
            spent = self.spend_conversation(conversation_id)
            if spent >= conversation_cap:
                raise BudgetExceeded("per-conversation", spent, conversation_cap)
        today = self.spend_today()
        if today >= daily_cap:
            raise BudgetExceeded("per-day", today, daily_cap)

    # --- pending confirmations ---

    def add_pending(
        self, conversation_id: str, tool: str, arguments: dict[str, Any], reason: str
    ) -> Pending:
        args_json = _dumps(arguments)
        row = self.conn.execute(
            "SELECT * FROM agent_pending WHERE conversation_id=? AND tool=? AND arguments=?"
            " AND status='pending'",
            (conversation_id, tool, args_json),
        ).fetchone()
        if row is not None:
            return self._pending(row)
        pid = "P-" + uuid.uuid4().hex[:8]
        self.conn.execute(
            "INSERT INTO agent_pending(pending_id, conversation_id, tool, arguments, reason,"
            " status, created_at) VALUES (?,?,?,?,?,'pending',?)",
            (pid, conversation_id, tool, args_json, reason, utc_now().isoformat()),
        )
        return Pending(pid, conversation_id, tool, arguments, reason, "pending")

    @staticmethod
    def _pending(row: sqlite3.Row) -> Pending:
        return Pending(
            row["pending_id"],
            row["conversation_id"],
            row["tool"],
            json.loads(row["arguments"]),
            row["reason"],
            row["status"],
        )

    def get_pending(self, pending_id: str) -> Pending:
        row = self.conn.execute(
            "SELECT * FROM agent_pending WHERE pending_id=?", (pending_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no pending confirmation {pending_id}")
        return self._pending(row)

    def pending(self, conversation_id: str) -> list[Pending]:
        rows = self.conn.execute(
            "SELECT * FROM agent_pending WHERE conversation_id=? AND status='pending'"
            " ORDER BY created_at, pending_id",
            (conversation_id,),
        ).fetchall()
        return [self._pending(r) for r in rows]

    def decide_pending(self, pending_id: str, status: str) -> bool:
        """Move a pending confirmation to ``confirmed`` or ``declined``. Returns False
        if it was not pending any more (a confirmation can be used once)."""
        cur = self.conn.execute(
            "UPDATE agent_pending SET status=?, decided_at=? WHERE pending_id=? AND status='pending'",
            (status, utc_now().isoformat(), pending_id),
        )
        return cur.rowcount == 1

    # --- probe cache ---

    def save_probe(self, model: str, results: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO agent_probe(model, results, probed_at) VALUES (?,?,?)"
            " ON CONFLICT(model) DO UPDATE SET results=excluded.results, probed_at=excluded.probed_at",
            (model, _dumps(results), utc_now().isoformat()),
        )

    def load_probe(self, model: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT results FROM agent_probe WHERE model=?", (model,)
        ).fetchone()
        return json.loads(row["results"]) if row else None
