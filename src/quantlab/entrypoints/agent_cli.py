# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Inspecting what the chat agent did: model-call log, spend against caps, stored prompts.

Read-only except ``purge-prompts``, which deletes stored prompt and response text (the
accounting rows stay, so spend totals are unaffected).
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from quantlab import metadb
from quantlab.agent.settings import AgentSettings
from quantlab.agent.store import AgentStore, ensure_schema
from quantlab.config import get_settings

agent_app = typer.Typer(no_args_is_help=True, help="Agent log, spend and stored prompts")
console = Console()


def _store() -> AgentStore:
    settings = get_settings()
    settings.ensure_dirs()
    conn = metadb.connect(settings.meta_path)
    ensure_schema(conn)
    return AgentStore(conn)


@agent_app.command("budget")
def budget() -> None:
    """Hosted-model spend today and per recent conversation, against the caps."""
    store, caps = _store(), AgentSettings()
    console.print(f"today: ${store.spend_today():.4f} of ${caps.daily_spend_cap_usd:.2f} daily cap")
    console.print(
        f"per-conversation cap: ${caps.conversation_spend_cap_usd:.2f}; tool rounds per turn: {caps.max_tool_rounds}"
    )
    rows = store.conversations(limit=10)
    if not rows:
        console.print("no conversations yet")
        return
    table = Table(title="Recent conversations")
    for col in ("conversation", "started", "spend (USD)", "model calls"):
        table.add_column(col)
    for c in rows:
        cid = str(c.get("conversation_id") or c.get("id"))
        calls = store.model_calls(cid)
        table.add_row(
            cid,
            str(c.get("created_at", ""))[:19],
            f"{store.spend_conversation(cid):.4f}",
            str(len(calls)),
        )
    console.print(table)


@agent_app.command("log")
def log(
    conversation: str | None = typer.Option(None, help="limit to one conversation ID"),
    limit: int = typer.Option(30, min=1, max=500),
) -> None:
    """Model calls: which model, tokens, cost, latency. Prompts themselves are not shown."""
    calls = _store().model_calls(conversation)[-limit:]
    if not calls:
        console.print("no model calls recorded")
        return
    for row in calls:
        console.print(
            f"{str(row['created_at'])[:19]}  {row['conversation_id']}  {row['task']}  {row['model']}  "
            f"in {row['input_tokens']} out {row['output_tokens']}  ${row['cost_usd']:.4f}  "
            f"{row['latency_ms']:.0f} ms"
            + (f"  error: {row['error']}" if row.get("error") else ""),
            markup=False,
        )


@agent_app.command("purge-prompts")
def purge_prompts(
    before: str | None = typer.Option(None, help="only prompts of calls made before this ISO date"),
    yes: bool = typer.Option(False, "--yes", help="confirm without prompting"),
) -> None:
    """Delete stored prompt and response text. Spend and token accounting are kept."""
    what = f"stored prompts from before {before}" if before else "ALL stored prompts"
    if not yes and not typer.confirm(f"Delete {what}? This cannot be undone."):
        raise typer.Exit(1)
    removed = _store().purge_prompts(before=before)
    console.print(f"deleted {removed} stored prompt record(s)")
