# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The turn loop (docs/06-agent.md, "The loop").

    user message
      -> build context -> model call -> tool calls? -> validate -> execute -> append
      -> draft reply -> lens reviews (when findings are reported) -> revise
      -> grounding check -> reply (with run IDs and sources)

The agent reaches the research core only through ``ToolRegistry.call``. Three things
are enforced here rather than left to the model:

* **Confirmations.** Actions that spend something irreplaceable or reach outside the
  machine (registering a hypothesis, going past a family's soft cap, filing a holdout
  request, network and download tools) are never executed on the model's say-so. The
  call is recorded as a pending confirmation and returned to the caller; only
  ``Agent.confirm(pending_id)``, which the chat UI calls when the user says yes to that
  specific action, executes it. A ``confirm`` argument supplied by the model is always
  overwritten with ``false``. The agent can file a holdout request (after the user
  confirms) but nothing here can approve one.
* **Caps.** A turn stops at the tool-round cap and at the spend caps and says what
  was done and what remains.
* **Grounding.** A draft is checked by ``grounding.check`` before it is shown; one
  automatic revision is requested, and whatever is still unsupported is marked.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from pydantic import BaseModel, ValidationError

from quantlab.agent import grounding, lenses
from quantlab.agent.context import ContextBuilder, compact_tool_result, find_ids
from quantlab.agent.prompts import (
    PROMPT_VERSION,
    ROUND_CAP_PROMPT,
    SUMMARY_PROMPT,
    SYSTEM_PROMPT,
)
from quantlab.agent.settings import AgentSettings
from quantlab.agent.store import AgentStore, BudgetExceeded, Pending
from quantlab.llm.failover import served_by
from quantlab.llm.port import Message, ModelError, ModelResponse, ToolCall, ToolSpec
from quantlab.llm.routing import NoModelAvailable, Router, TaskType
from quantlab.research.context import ResearchContext
from quantlab.tools.registry import ToolRegistry

Stopped = Literal["done", "round_cap", "spend_cap", "no_model", "model_error", "refusal"]
ALWAYS_CONFIRM = frozenset({"spend-holdout", "network", "download"})
JOB_STATUS_TOOLS = ("job_get", "get_job")
JOB_RUNNING = frozenset({"queued", "running", "pending", "started"})


@dataclass(frozen=True)
class PendingConfirmation:
    """An action waiting for the user's explicit yes."""

    pending_id: str
    tool: str
    arguments: dict[str, Any]
    reason: str

    def describe(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.arguments.items() if not isinstance(v, dict))
        return f"{self.tool}({args})"


@dataclass(frozen=True)
class ToolEvent:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    executed: bool


@dataclass
class TurnResult:
    reply: str
    pending_confirmations: list[PendingConfirmation] = field(default_factory=list)
    tool_events: list[ToolEvent] = field(default_factory=list)
    stopped: Stopped = "done"
    rounds: int = 0
    review: lenses.ReviewOutcome | None = None
    grounding: grounding.GroundingReport | None = None
    spend_usd: float = 0.0


def _ids_of(result: dict[str, Any]) -> list[str]:
    out: list[str] = []
    ev = result.get("evaluation")
    for src in (result, ev if isinstance(ev, dict) else {}):
        hid = src.get("hypothesis_id")
        if isinstance(hid, str) and hid not in out:
            out.append(hid)
        tid = src.get("trial_id")
        if isinstance(tid, int) and f"trial {tid}" not in out:
            out.append(f"trial {tid}")
    return out


def _decode_object_strings(model: type[BaseModel], args: dict[str, Any]) -> dict[str, Any]:
    """Decode top-level arguments that a model sent as JSON text where the tool expects an
    object or a list. Some local models serialise nested arguments this way (the
    2026-12-12 eval round). Fields declared as strings are never touched, and text that
    does not decode to an object or list is left for validation to refuse."""
    out = dict(args)
    for name, value in args.items():
        info = model.model_fields.get(name)
        if (
            info is None
            or info.annotation is str
            or str in get_args(info.annotation)
            or not isinstance(value, str)
        ):
            continue
        text = value.strip()
        if not text.startswith(("{", "[")):
            continue
        try:
            decoded = json.loads(text)
        except ValueError:
            continue
        if isinstance(decoded, (dict, list)):
            out[name] = decoded
    return out


class Agent:
    """One conversation with the research agent."""

    def __init__(
        self,
        ctx: ResearchContext,
        registry: ToolRegistry,
        router: Router,
        store: AgentStore | None = None,
        settings: AgentSettings | None = None,
        *,
        conversation_id: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.ctx = ctx
        self.registry = registry
        self.router = router
        self.store = store or AgentStore(ctx.conn)
        self.settings = settings or AgentSettings()
        self._sleep = sleep
        self._on_event = on_event
        self.conversation_id = conversation_id or self.store.new_conversation(
            private=router.private
        )

    # --- public entry points ---

    def new_conversation(self) -> str:
        self.conversation_id = self.store.new_conversation(private=self.router.private)
        return self.conversation_id

    def turn(self, user_message: str) -> TurnResult:
        """Handle one user message."""
        self.store.add_message(self.conversation_id, "user", user_message)
        return self._run([])

    def pending(self) -> list[PendingConfirmation]:
        return [self._public(p) for p in self.store.pending(self.conversation_id)]

    def confirm(self, pending_id: str) -> TurnResult:
        """The user said yes to this specific pending action: execute it and continue.
        Called by the user interface only; nothing in the loop calls it."""
        p = self._claim(pending_id, "confirmed")
        args = dict(p.arguments)
        if self._has_confirm_field(p.tool):
            args["confirm"] = True
        result = self.registry.call(self.ctx, p.tool, args, initiator="agent:user-confirmed")
        self.store.log_tool_call(
            self.conversation_id,
            call_id=p.pending_id,
            name=p.tool,
            arguments=args,
            result=result,
            initiator="agent:user-confirmed",
        )
        self.store.add_message(
            self.conversation_id,
            "decision",
            f"I confirm {p.pending_id}: {self._public(p).describe()}.",
            {"pending_id": p.pending_id, "decision": "confirmed"},
        )
        call = ToolCall(id=f"confirmed_{p.pending_id}", name=p.tool, arguments=args)
        extra = [
            Message(role="assistant", tool_calls=[call]),
            Message(
                role="tool",
                tool_call_id=call.id,
                name=p.tool,
                content=compact_tool_result(result),
                is_error="error" in result,
            ),
        ]
        out = self._run(extra)
        out.tool_events.insert(0, ToolEvent(p.tool, args, result, True))
        return out

    def decline(self, pending_id: str) -> TurnResult:
        p = self._claim(pending_id, "declined")
        self.store.add_message(
            self.conversation_id,
            "decision",
            f"I decline {p.pending_id}: {self._public(p).describe()}. Do not do it.",
            {"pending_id": p.pending_id, "decision": "declined"},
        )
        return self._run([])

    # --- confirmations ---

    @staticmethod
    def _public(p: Pending) -> PendingConfirmation:
        return PendingConfirmation(p.pending_id, p.tool, p.arguments, p.reason)

    def _claim(self, pending_id: str, status: str) -> Pending:
        p = self.store.get_pending(pending_id)
        if p.conversation_id != self.conversation_id:
            raise KeyError(f"pending confirmation {pending_id} belongs to another conversation")
        if not self.store.decide_pending(pending_id, status):
            raise ValueError(f"pending confirmation {pending_id} was already {p.status}")
        return p

    def _has_confirm_field(self, name: str) -> bool:
        return name in self.registry.names() and (
            "confirm" in self.registry.get(name).input_model.model_fields
        )

    def _gate_reason(self, name: str) -> str | None:
        """Why this tool needs the user's confirmation before it runs, or ``None``."""
        tool = self.registry.get(name)
        if tool.side_effect in ALWAYS_CONFIRM:
            return {
                "spend-holdout": "files a request for the one-shot holdout evaluation "
                "(the holdout itself is opened only by you, outside the chat)",
                "network": "makes a network request",
                "download": "downloads data or model files",
            }[tool.side_effect]
        if tool.side_effect == "write-record" and self._has_confirm_field(name):
            return "writes a permanent record: " + tool.description
        return None

    # --- tools ---

    def _specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name=s["name"],
                description=f"{s['description']} [side effect: {s['side_effect']}; cost: {s['cost']}]",
                input_schema=s["input_schema"],
            )
            for s in self.registry.schemas()
        ]

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        if self._on_event is not None:
            self._on_event(kind, data)

    def _execute(self, call: ToolCall) -> ToolEvent:
        args = dict(call.arguments)
        executed = True
        if call.invalid is not None:
            result: dict[str, Any] = {
                "ok": False,
                "error": "invalid_arguments",
                "tool": call.name,
                "problems": [{"field": "", "problem": call.invalid}],
            }
            executed = False
        elif call.name not in self.registry.names():
            result = self.registry.call(self.ctx, call.name, args, initiator="agent")
            executed = False
        else:
            args = _decode_object_strings(self.registry.get(call.name).input_model, args)
            if self._has_confirm_field(call.name):
                args["confirm"] = False  # only the user can set it, through confirm()
            reason = self._gate_reason(call.name)
            if reason is not None:
                executed = False
                result = self._hold(call.name, args, reason)
            else:
                self._emit("tool_start", {"name": call.name})
                result = self.registry.call(self.ctx, call.name, args, initiator="agent")
                result = self._poll_job(result)
                if result.get("needs_confirmation"):
                    p = self.store.add_pending(
                        self.conversation_id,
                        call.name,
                        {k: v for k, v in args.items() if k != "confirm"},
                        str(result.get("message") or "needs the user's confirmation"),
                    )
                    result = {
                        **result,
                        "pending_id": p.pending_id,
                        "status": "awaiting_user_confirmation",
                    }
        self.store.log_tool_call(
            self.conversation_id,
            call_id=call.id,
            name=call.name,
            arguments=args,
            result=result,
            initiator="agent",
            executed=executed,
        )
        self._emit("tool_end", {"name": call.name, "ok": bool(result.get("ok"))})
        return ToolEvent(call.name, args, result, executed)

    def _hold(self, name: str, args: dict[str, Any], reason: str) -> dict[str, Any]:
        """Validate, then record a pending confirmation instead of executing."""
        tool = self.registry.get(name)
        try:
            tool.input_model.model_validate(args)
        except ValidationError as exc:
            return {
                "ok": False,
                "error": "invalid_arguments",
                "tool": name,
                "problems": [
                    {"field": ".".join(str(p) for p in e["loc"]), "problem": e["msg"]}
                    for e in exc.errors()
                ],
            }
        p = self.store.add_pending(
            self.conversation_id, name, {k: v for k, v in args.items() if k != "confirm"}, reason
        )
        return {
            "ok": False,
            "status": "awaiting_user_confirmation",
            "pending_id": p.pending_id,
            "tool": name,
            "message": f"Not executed. This action {reason}. The user has been shown the "
            "exact action and must confirm it themselves; explain what it does and wait.",
        }

    def _poll_job(self, result: dict[str, Any]) -> dict[str, Any]:
        """A tool that started a job returned its ID: poll with backoff until it ends
        or the wait limit passes, then hand back the final (or still-running) status."""
        job_id = result.get("job_id")
        status_tool = next((n for n in JOB_STATUS_TOOLS if n in self.registry.names()), None)
        if job_id is None or status_tool is None or result.get("status") not in JOB_RUNNING:
            return result
        delay, waited = 0.5, 0.0
        latest = result
        while waited < self.settings.job_poll_max_s:
            self._sleep(delay)
            waited += delay
            delay = min(delay * 2, 10.0)
            latest = self.registry.call(
                self.ctx, status_tool, {"job_id": job_id}, initiator="agent:poll"
            )
            self._emit("job", {"job_id": job_id, "status": latest.get("status")})
            if not latest.get("ok") or latest.get("status") not in JOB_RUNNING:
                return latest
        return {
            **latest,
            "note": f"still running after the wait limit; check later with {status_tool}",
        }

    # --- model calls ---

    def _call_model(
        self,
        task: TaskType,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        schema: dict[str, Any] | None = None,
        avoid: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[ModelResponse, str]:
        """Route, enforce the spend caps, call, and log. Raises ``NoModelAvailable``,
        ``BudgetExceeded`` or ``ModelError``."""
        model = self.router.pick(task, avoid=avoid)
        info = model.info
        if not info.local:
            self.store.check_budget(
                self.conversation_id,
                conversation_cap=self.settings.conversation_spend_cap_usd,
                daily_cap=self.settings.daily_spend_cap_usd,
            )
        prompt = [m.model_dump(exclude_none=True, exclude={"provider_blocks"}) for m in messages]
        t0 = time.perf_counter()
        try:
            resp = model.complete(
                messages,
                tools=tools,
                response_schema=schema,
                max_tokens=max_tokens or self.settings.max_output_tokens,
                temperature=0.0,
                seed=0,
            )
        except ModelError as exc:
            self.store.log_model_call(
                self.conversation_id,
                task=task,
                model=served_by(model),
                local=info.local,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000,
                prompt=prompt,
                response={},
                prompt_version=PROMPT_VERSION,
                error=f"{exc.kind}: {exc}",
                store_prompt=self.settings.store_prompts,
            )
            raise
        self.store.log_model_call(
            self.conversation_id,
            task=task,
            model=served_by(model),
            local=info.local,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            cost_usd=info.cost(resp.usage),
            latency_ms=(time.perf_counter() - t0) * 1000,
            prompt=prompt,
            response={"text": resp.text, "tool_calls": [c.model_dump() for c in resp.tool_calls]},
            prompt_version=PROMPT_VERSION,
            stop_reason=resp.raw_stop_reason or resp.stop_reason,
            store_prompt=self.settings.store_prompts,
        )
        return resp, info.name

    def _summariser(self) -> Callable[[str], str]:
        def run(text: str) -> str:
            resp, _ = self._call_model(
                "summarisation",
                [
                    Message(role="system", content=SUMMARY_PROMPT),
                    Message(role="user", content=text),
                ],
                max_tokens=2000,
            )
            return resp.text

        return run

    # --- context ---

    def _memory(self) -> list[str]:
        """IDs and one-line summaries of hypotheses and of this conversation's runs."""
        lines: list[str] = []
        if "hypothesis_list" in self.registry.names():
            r = self.registry.call(self.ctx, "hypothesis_list", {}, initiator="agent:context")
            for h in (r.get("hypotheses") or [])[:30]:
                lines.append(
                    f"{h.get('hypothesis_id')} [{h.get('status')}; verdict: "
                    f"{h.get('verdict') or 'none computed'}] {h.get('title')} "
                    f"(family {h.get('family')})"
                )
        runs: list[str] = []
        for tc in self.store.tool_calls(self.conversation_id):
            if tc.executed and tc.ok:
                ids = _ids_of(tc.result)
                if any(i.startswith("trial") for i in ids):
                    runs.append(f"{', '.join(ids)}: from {tc.name} in this conversation")
        return lines + runs[-10:]

    def _build(self, orchestrator_window: int, specs: list[ToolSpec]) -> list[Message]:
        cid = self.conversation_id
        summary, upto = self.store.summary(cid)
        stored = self.store.messages(cid, after=upto)
        turns = [
            Message(role="assistant" if m.role == "assistant" else "user", content=m.content)
            for m in stored
        ]
        decisions = [m.content for m in self.store.messages(cid) if m.role == "decision"]
        builder = ContextBuilder(
            orchestrator_window,
            max_output_tokens=self.settings.max_output_tokens,
            summariser=self._summariser(),
        )
        built = builder.build(
            instructions=SYSTEM_PROMPT,
            turns=turns,
            memory=self._memory(),
            summary=summary,
            decisions=decisions,
            tools=specs,
        )
        if built.summarised_turns:
            self.store.set_summary(
                cid, built.summary, stored[built.summarised_turns - 1].message_id
            )
        return built.messages

    def _evidence(self) -> grounding.Evidence:
        cid = self.conversation_id
        results = [
            (
                f"{tc.name} ({', '.join(_ids_of(tc.result))})" if _ids_of(tc.result) else tc.name,
                tc.result,
            )
            for tc in self.store.tool_calls(cid)
            if tc.executed
        ]
        users = [m.content for m in self.store.messages(cid) if m.role == "user"]
        return grounding.build_evidence(results, users)

    # --- reviews ---

    def _artefacts(self, events: list[ToolEvent]) -> dict[str, Any]:
        """What reviewers see: the record for the hypotheses in play, fetched through
        read tools, and the results of this turn. No conversation, no reasoning."""
        names = self.registry.names()
        hids: list[str] = []
        for tc in self.store.tool_calls(self.conversation_id):
            for i in find_ids(str(tc.arguments) + str(tc.result)):
                if i.startswith("H-") and i not in hids:
                    hids.append(i)
        hyps: list[dict[str, Any]] = []
        families: list[dict[str, Any]] = []
        cards: list[dict[str, Any]] = []
        seen_ds: set[str] = set()

        def read(tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
            if tool not in names:
                return None
            r = self.registry.call(self.ctx, tool, args, initiator="agent:review")
            self.store.log_tool_call(
                self.conversation_id,
                call_id=None,
                name=tool,
                arguments=args,
                result=r,
                initiator="agent:review",
            )
            return r if r.get("ok") else None

        for hid in hids[-3:]:
            h = read("hypothesis_get", {"hypothesis_id": hid})
            if h is None:
                continue
            hyps.append(h)
            spec = h.get("spec") or {}
            ds = (spec.get("experiment") or {}).get("dataset")
            synthetic = False
            if isinstance(ds, str) and ds not in seen_ds:
                seen_ds.add(ds)
                card = read("data_card", {"dataset": ds})
                if card is not None:
                    cards.append(card)
                    synthetic = bool((card.get("card") or {}).get("synthetic"))
            fam = h.get("family")
            if isinstance(fam, str):
                fs = read("family_summary", {"family": fam, "synthetic": synthetic})
                if fs is not None:
                    families.append(fs)
        return {
            "hypotheses": hyps,
            "family_trial_history": families,
            "data_cards": cards,
            "results_this_turn": [
                {"tool": e.name, "result": e.result} for e in events if e.executed
            ],
        }

    def _review(
        self, draft: str, events: list[ToolEvent], orchestrator: str
    ) -> lenses.ReviewOutcome:
        artefacts = self._artefacts(events)

        def call(lens: lenses.Lens, messages: list[Message]) -> tuple[ModelResponse, str]:
            task: TaskType = "sceptic_review" if lens == "sceptic" else "review"
            try:
                return self._call_model(
                    task,
                    messages,
                    schema=lenses.REVIEW_SCHEMA,
                    avoid=orchestrator if lens == "sceptic" else None,
                    max_tokens=self.settings.review_max_output_tokens,
                )
            except NoModelAvailable as exc:
                raise ModelError(exc.explain(), kind="no_model") from exc
            except BudgetExceeded as exc:
                raise ModelError(str(exc), kind="spend_cap") from exc

        return lenses.run_reviews(call, artefacts, draft)

    # --- the loop ---

    def _finish(self, out: TurnResult) -> TurnResult:
        self.store.add_message(
            self.conversation_id, "assistant", out.reply, {"stopped": out.stopped}
        )
        out.pending_confirmations = self.pending()
        out.spend_usd = self.store.spend_conversation(self.conversation_id)
        return out

    @staticmethod
    def _done_lines(events: list[ToolEvent]) -> str:
        if not events:
            return "No tool had been called in this turn."
        parts: list[str] = []
        for e in events:
            ids = _ids_of(e.result)
            state = "" if e.executed else " (not executed)"
            parts.append(e.name + (f" [{', '.join(ids)}]" if ids else "") + state)
        return "Tool calls made in this turn: " + "; ".join(parts) + "."

    def _no_model(self, exc: NoModelAvailable) -> str:
        text = exc.explain()
        if exc.private:
            text += (
                " I will not fall back to a hosted model while private mode is on. Configure "
                "a local model that can call tools (QUANTLAB_LOCAL_MODEL, then /model probe), "
                "or turn private mode off with /private off."
            )
        else:
            text += " Set ANTHROPIC_API_KEY and QUANTLAB_ANTHROPIC_MODEL, or QUANTLAB_LOCAL_MODEL."
        return text

    def turn_preview_no_model(self) -> str:
        """The plain statement shown when no model can orchestrate (empty if one can)."""
        try:
            self.router.pick("orchestration")
        except NoModelAvailable as exc:
            return self._no_model(exc)
        return ""

    def _run(self, extra: list[Message]) -> TurnResult:
        out = TurnResult(reply="")
        try:
            orchestrator = self.router.pick("orchestration")
        except NoModelAvailable as exc:
            out.reply, out.stopped = self._no_model(exc), "no_model"
            return self._finish(out)
        specs = self._specs()
        messages = self._build(orchestrator.info.context_window, specs) + extra
        events = out.tool_events
        reviewed = revised_for_grounding = False
        draft = ""

        while True:
            try:
                resp, _ = self._call_model("orchestration", messages, tools=specs)
            except BudgetExceeded as exc:
                out.stopped = "spend_cap"
                out.reply = (
                    f"Stopped: {exc}. I make no further hosted-model calls until the cap is "
                    f"raised or the period ends. {self._done_lines(events)} What remains: the "
                    "interpretation of those results and the reply to your last message. "
                    "Everything that ran is in the research record (/runs, /hypotheses)."
                )
                return self._finish(out)
            except NoModelAvailable as exc:
                out.reply, out.stopped = self._no_model(exc), "no_model"
                return self._finish(out)
            except ModelError as exc:
                out.stopped = "model_error"
                out.reply = (
                    f"The model call failed ({exc.kind}): {exc}. {self._done_lines(events)} "
                    "Nothing else was done; you can send the message again."
                )
                return self._finish(out)

            if resp.stop_reason == "refusal":
                out.stopped = "refusal"
                out.reply = "The model declined to respond to this request. " + self._done_lines(
                    events
                )
                return self._finish(out)

            if resp.tool_calls:
                if out.rounds >= self.settings.max_tool_rounds:
                    return self._finish(self._round_cap(out, messages, specs, resp))
                out.rounds += 1
                messages.append(resp.as_message())
                for c in resp.tool_calls:
                    ev = self._execute(c)
                    events.append(ev)
                    messages.append(
                        Message(
                            role="tool",
                            tool_call_id=c.id,
                            name=c.name,
                            content=compact_tool_result(ev.result),
                            is_error="error" in ev.result,
                        )
                    )
                continue

            draft = resp.text.strip() or "(The model returned an empty reply.)"
            if resp.stop_reason == "max_tokens":
                draft += "\n\n(The reply was cut off at the output limit.)"

            done = [e for e in events if e.executed and e.result.get("ok")]
            if not reviewed and lenses.reports_findings(
                draft,
                [e.name for e in done],
                [str(e.result["verdict"]) for e in done if e.result.get("verdict")],
            ):
                reviewed = True
                out.review = self._review(draft, events, orchestrator.info.name)
                if out.review.needs_revision():
                    messages.append(resp.as_message())
                    messages.append(
                        Message(role="user", content=lenses.revision_request(out.review))
                    )
                    continue

            report = grounding.check(draft, self._evidence())
            if not report.ok and not revised_for_grounding:
                revised_for_grounding = True
                messages.append(resp.as_message())
                messages.append(Message(role="user", content=grounding.revision_request(report)))
                continue
            break

        out.reply = self._compose(draft, out)
        return self._finish(out)

    def _compose(self, draft: str, out: TurnResult) -> str:
        """Final reply: draft, review section, marks for anything still unsupported,
        and the tool results the figures came from."""
        text = draft
        if out.review is not None:
            text += "\n\n" + lenses.review_section(out.review, draft)
        report = grounding.check(text, self._evidence())
        out.grounding = report
        text = grounding.mark(text, report)
        if report.sources:
            text += "\n\nSources: " + "; ".join(report.sources) + "."
        return text

    def _round_cap(
        self, out: TurnResult, messages: list[Message], specs: list[ToolSpec], last: ModelResponse
    ) -> TurnResult:
        out.stopped = "round_cap"
        not_run = ", ".join(c.name for c in last.tool_calls)
        head = (
            f"Stopped: this turn reached the cap of {self.settings.max_tool_rounds} tool-call "
            f"rounds. {self._done_lines(out.tool_events)} Requested but not executed: {not_run}."
        )
        summary = ""
        try:
            resp, _ = self._call_model(
                "orchestration",
                [*messages, Message(role="user", content=ROUND_CAP_PROMPT)],
                tools=specs,
            )
            if not resp.tool_calls:
                summary = resp.text.strip()
        except (ModelError, BudgetExceeded, NoModelAvailable):
            summary = ""
        if summary:
            report = grounding.check(summary, self._evidence())
            out.grounding = report
            summary = grounding.mark(summary, report)
        out.reply = head + ("\n\n" + summary if summary else "") + "\n\nSay 'continue' to carry on."
        return out
