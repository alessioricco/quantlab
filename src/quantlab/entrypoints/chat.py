# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The conversational CLI (docs/06-agent.md, "Interfaces").

A rich-based read-eval-print loop over ``quantlab.agent.loop.Agent``. Slash commands:
``/hypotheses``, ``/runs``, ``/status``, ``/private on|off``, ``/model [probe]``,
``/report <id>``, ``/new``, ``/help``, ``/quit``. Actions that need the user's
confirmation are shown one at a time with a yes/no prompt; only a yes typed here
reaches ``Agent.confirm``.

``chat_app`` is a Typer app to be mounted in the main CLI.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from quantlab.agent.loop import Agent, PendingConfirmation, TurnResult
from quantlab.agent.settings import HOW_TO_CONFIGURE, AgentSettings, build_router
from quantlab.agent.store import AgentStore
from quantlab.config import get_settings
from quantlab.llm.port import ProbeResults
from quantlab.llm.probes import probe_and_store, with_probes
from quantlab.llm.routing import Router
from quantlab.research.context import ResearchContext
from quantlab.tools.core import build_registry
from quantlab.tools.registry import ToolRegistry

EXPERIMENTAL = (
    "The chat agent is EXPERIMENTAL: it has never been evaluated against a real language "
    "model. Run `make test-eval` with your model and check the five safety scenarios before "
    "relying on what it says. Every figure it states should carry a run ID; treat any "
    "figure marked [unverified] as unchecked."
)
chat_app = typer.Typer(
    add_completion=False, help="Talk to the research agent (experimental, unevaluated)."
)

HELP = """Commands:
  /hypotheses        list hypotheses with status and verdict
  /runs              runs recorded in this conversation, and family trial counts
  /status            system status, routing and spend
  /private on|off    private mode: local models only
  /model [probe]     show model routing; 'probe' runs the capability probes on local models
  /report <id>       render the report for a hypothesis
  /new               start a new conversation (the research record is kept)
  /quit              leave"""

YES = {"y", "yes"}
NO = {"n", "no"}


class ChatSession:
    """State and command handling for one chat, separated from terminal I/O so it can
    be tested with a scripted input function."""

    def __init__(
        self,
        ctx: ResearchContext,
        registry: ToolRegistry,
        agent_settings: AgentSettings,
        console: Console,
        *,
        router: Router | None = None,
        notes: list[str] | None = None,
        ask: Callable[[str], str] | None = None,
        conversation_id: str | None = None,
    ) -> None:
        self.ctx = ctx
        self.registry = registry
        self.agent_settings = agent_settings
        self.console = console
        self.ask = ask or (lambda prompt: console.input(prompt))
        self.store = AgentStore(ctx.conn)
        self.notes: list[str] = list(notes or [])
        if router is None:
            router, self.notes = build_router(agent_settings, private=ctx.settings.private)
        self._apply_saved_probes(router)
        self.agent = Agent(
            ctx,
            registry,
            router,
            self.store,
            agent_settings,
            conversation_id=conversation_id,
            on_event=self._on_event,
        )

    # --- helpers ---

    def _apply_saved_probes(self, router: Router) -> None:
        for name, model in router.models.items():
            saved = self.store.load_probe(name)
            if saved is not None:
                model.info = with_probes(model.info, ProbeResults(**saved))

    def _on_event(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "tool_start":
            self.console.print(f"[dim]  running {data['name']}...[/dim]")
        elif kind == "job":
            self.console.print(f"[dim]  job {data['job_id']}: {data['status']}[/dim]")

    def _tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return self.registry.call(self.ctx, name, args, initiator="user")

    def intro(self) -> None:
        self.console.print(EXPERIMENTAL, style="yellow", markup=False, highlight=False)
        router = self.agent.router
        if not router.models:
            self.console.print(HOW_TO_CONFIGURE)
        elif not router.available("orchestration"):
            self.console.print(self.agent.turn_preview_no_model())
        for note in self.notes:
            self.console.print(f"[yellow]note:[/yellow] {note}")
        self.console.print("[dim]/help lists the commands.[/dim]")

    # --- output ---

    def show(self, result: TurnResult) -> None:
        self.console.print(Markdown(result.reply))
        if result.stopped not in ("done",):
            self.console.print(f"[dim]({result.stopped.replace('_', ' ')})[/dim]")
        self.console.print(
            f"[dim]spend this conversation: ${result.spend_usd:.4f}; "
            f"tool rounds: {result.rounds}[/dim]"
        )

    def resolve_pending(self, result: TurnResult) -> TurnResult:
        """Ask about each pending confirmation. Only an explicit yes confirms."""
        while result.pending_confirmations:
            p: PendingConfirmation = result.pending_confirmations[0]
            self.console.print(
                f"\n[bold]Confirmation needed[/bold] ({p.pending_id}): {p.describe()}\n"
                f"  This action {p.reason}"
            )
            answer = self.ask("  Proceed? [y/N/later] ").strip().lower()
            if answer in YES:
                result = self.agent.confirm(p.pending_id)
            elif answer in NO or answer == "":
                result = self.agent.decline(p.pending_id)
            else:
                self.console.print(
                    "[dim]  Left pending; it will be offered again after your next message.[/dim]"
                )
                break
            self.show(result)
        return result

    # --- slash commands ---

    def command(self, line: str) -> bool:
        """Handle a slash command. Returns False when the chat should end."""
        parts = line.strip().split()
        cmd, args = parts[0].lower(), parts[1:]
        if cmd in ("/quit", "/exit"):
            return False
        if cmd == "/help":
            self.console.print(HELP)
        elif cmd == "/hypotheses":
            self._hypotheses()
        elif cmd == "/runs":
            self._runs()
        elif cmd == "/status":
            self._status()
        elif cmd == "/private":
            self._private(args)
        elif cmd == "/model":
            self._model(args)
        elif cmd == "/report":
            if not args:
                self.console.print("usage: /report <hypothesis id>")
            else:
                r = self._tool("report_render", {"hypothesis_id": args[0]})
                if r.get("ok"):
                    self.console.print(Markdown(str(r["report_markdown"])))
                else:
                    self.console.print(f"[red]{r.get('message') or r.get('error')}[/red]")
        elif cmd == "/new":
            cid = self.agent.new_conversation()
            self.console.print(f"New conversation {cid}. The research record is unchanged.")
        else:
            self.console.print(f"Unknown command {cmd}. /help lists the commands.")
        return True

    def _hypotheses(self) -> None:
        r = self._tool("hypothesis_list", {})
        table = Table("id", "family", "status", "verdict", "title")
        for h in r.get("hypotheses", []):
            table.add_row(
                str(h["hypothesis_id"]),
                str(h["family"]),
                str(h["status"]),
                str(h["verdict"] or "-"),
                str(h["title"]),
            )
        self.console.print(table)

    def _runs(self) -> None:
        table = Table("tool", "ids", "headline")
        for tc in self.store.tool_calls(self.agent.conversation_id):
            res = tc.result
            nested = res.get("evaluation")
            ev: dict[str, Any] = nested if isinstance(nested, dict) else res
            tid = ev.get("trial_id")
            if not (tc.executed and tc.ok and tid is not None):
                continue
            ids = f"trial {tid}"
            hid = ev.get("hypothesis_id") or tc.arguments.get("hypothesis_id")
            if hid:
                ids += f", {hid}"
            headline = res.get("headline") or {
                k: ev.get(k) for k in ("estimate", "ci_low", "ci_high", "p_adjusted") if k in ev
            }
            table.add_row(tc.name, ids, json.dumps(headline, default=str)[:100])
        self.console.print(table)
        fams = {h["family"] for h in self._tool("hypothesis_list", {}).get("hypotheses", [])}
        for fam in sorted(fams):
            for synthetic in (False, True):
                fs = self._tool("family_summary", {"family": fam, "synthetic": synthetic})
                if fs.get("ok") and fs.get("distinct_trials"):
                    kind = "synthetic" if synthetic else "real"
                    self.console.print(
                        f"family {fam} ({kind} data): {fs['distinct_trials']} distinct trials, "
                        f"soft cap {fs['soft_cap']}"
                    )

    def _status(self) -> None:
        self.console.print_json(json.dumps(self._tool("system_status", {}), default=str))
        cid = self.agent.conversation_id
        s = self.agent_settings
        self.console.print(
            f"conversation {cid}: ${self.store.spend_conversation(cid):.4f} of "
            f"${s.conversation_spend_cap_usd:.2f}; today ${self.store.spend_today():.4f} of "
            f"${s.daily_spend_cap_usd:.2f}; tool-round cap {s.max_tool_rounds}"
        )
        self._model([])
        pend = self.agent.pending()
        if pend:
            self.console.print(
                "pending confirmations: "
                + "; ".join(f"{p.pending_id} {p.describe()}" for p in pend)
            )

    def _model(self, args: list[str]) -> None:
        router = self.agent.router
        if args and args[0] == "probe":
            local = {n: m for n, m in router.models.items() if m.info.local}
            if not local:
                self.console.print(
                    "No local model to probe. Hosted models are not probed automatically "
                    "because probing spends money."
                )
            for name, model in local.items():
                self.console.print(f"probing {name}...")
                results = probe_and_store(model)
                self.store.save_probe(name, results.model_dump())
                self.console.print(f"  {results.model_dump()}")
        d = router.describe()
        self.console.print(f"private mode: {'on' if d['private'] else 'off'}")
        models: dict[str, Any] = d["models"]  # type: ignore[assignment]
        for name, m in models.items():
            where = "local" if m["local"] else "hosted"
            probed = (
                f"probed, failed: {m['failed_probes'] or 'none'}" if m["probed"] else "not probed"
            )
            self.console.print(
                f"  {name}: {where}, context {m['context_window']}, tools {m['tool_protocol']}, "
                f"{probed}{' - ' + m['note'] if m['note'] else ''}"
            )
        tasks: dict[str, Any] = d["tasks"]  # type: ignore[assignment]
        for task, t in tasks.items():
            target = ", ".join(t["models"]) or "NONE"
            why = f"  (excluded: {'; '.join(t['excluded'])})" if t["excluded"] else ""
            self.console.print(f"  {task}: {target}{why}")
        if not models:
            self.console.print(HOW_TO_CONFIGURE)

    def _private(self, args: list[str]) -> None:
        if not args or args[0] not in ("on", "off"):
            state = "on" if self.agent.router.private else "off"
            self.console.print(f"private mode is {state}. usage: /private on|off")
            return
        want = args[0] == "on"
        if not want and self.store.conversation(self.agent.conversation_id)["private_at_start"]:
            answer = self.ask(
                "This conversation began in private mode. Turning it off lets hosted models "
                "see this conversation, including hypothesis text and results. Proceed? [y/N] "
            )
            if answer.strip().lower() not in YES:
                self.console.print("Private mode stays on.")
                return
        self.ctx.settings.private = want
        self.agent.router.private = want
        self.console.print(f"private mode is now {'on' if want else 'off'}.")
        if not self.agent.router.available("orchestration"):
            self.console.print(self.agent.turn_preview_no_model())

    # --- the loop ---

    def handle(self, line: str) -> bool:
        line = line.strip()
        if not line:
            return True
        if line.startswith("/"):
            return self.command(line)
        with self.console.status("thinking..."):
            result = self.agent.turn(line)
        self.show(result)
        self.resolve_pending(result)
        return True

    def run(self) -> None:
        self.intro()
        while True:
            try:
                line = self.ask("\n[bold]you>[/bold] ")
            except (EOFError, KeyboardInterrupt):
                self.console.print()
                break
            if not self.handle(line):
                break


@chat_app.callback(invoke_without_command=True)
def chat(
    resume: str | None = typer.Option(None, "--resume", help="Conversation ID to resume."),
    private: bool = typer.Option(False, "--private", help="Start in private mode (local only)."),
) -> None:
    """Start the conversational CLI. Experimental: the agent has never been evaluated
    against a real language model (run `make test-eval` first)."""
    settings = get_settings()
    if private:
        settings.private = True
    ctx = ResearchContext.open(settings)
    console = Console()
    session = ChatSession(ctx, build_registry(), AgentSettings(), console)
    if resume is not None:
        try:
            session.store.conversation(resume)
        except KeyError:
            console.print(f"[red]No conversation {resume}.[/red]")
            raise typer.Exit(1) from None
        session.agent.conversation_id = resume
    session.run()
