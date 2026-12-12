# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Conversation store (model-call log, purgeable prompts, budgets, pending
confirmations) and the chat front end driven by scripted input."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import researchkit as rk
from agentkit import info
from rich.console import Console
from typer.testing import CliRunner

from quantlab.agent.settings import AgentSettings
from quantlab.agent.store import AgentStore, BudgetExceeded, ensure_schema
from quantlab.entrypoints.chat import ChatSession, chat_app
from quantlab.llm.fake import ScriptedModel, call
from quantlab.llm.routing import Router
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.tools.core import build_registry


def log(store: AgentStore, cid: str | None, cost: float, **kw: Any) -> int:
    base: dict[str, Any] = {
        "task": "orchestration",
        "model": "m",
        "local": False,
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": cost,
        "latency_ms": 12.5,
        "prompt": [{"role": "user", "content": "secret prompt text"}],
        "response": {"text": "hi"},
    }
    base.update(kw)
    return store.log_model_call(cid, **base)


def test_schema_is_idempotent_and_model_calls_are_logged_with_a_prompt_hash(tmp_path: Path) -> None:
    ctx = rk.make_ctx(tmp_path)
    ensure_schema(ctx.conn)
    store = AgentStore(ctx.conn)
    cid = store.new_conversation()
    a = log(store, cid, 0.25, prompt_version="v1", stop_reason="end_turn")
    b = log(store, cid, 0.25)
    log(store, cid, 0.0, prompt=[{"role": "user", "content": "other"}], error="timeout: slow")
    rows = store.model_calls(cid)
    assert rows[0]["model"] == "m"
    assert rows[0]["input_tokens"] == 10
    assert rows[0]["latency_ms"] == 12.5
    assert rows[0]["prompt_version"] == "v1"
    assert rows[0]["stop_reason"] == "end_turn"
    assert rows[0]["prompt_hash"] == rows[1]["prompt_hash"] != rows[2]["prompt_hash"]
    assert len(rows[0]["prompt_hash"]) == 64
    assert rows[2]["error"] == "timeout: slow"
    assert "secret prompt text" not in str(rows)  # the accounting table holds no prompt text
    assert a != b
    assert store.spend_conversation(cid) == pytest.approx(0.5)


def test_full_prompts_live_in_a_separate_purgeable_table(tmp_path: Path) -> None:
    ctx = rk.make_ctx(tmp_path)
    store = AgentStore(ctx.conn)
    cid = store.new_conversation()
    log(store, cid, 0.1)
    log(store, cid, 0.1, store_prompt=False)
    n = ctx.conn.execute("SELECT COUNT(*) AS n FROM agent_model_prompt").fetchone()["n"]
    assert n == 1
    assert store.purge_prompts() == 1
    assert ctx.conn.execute("SELECT COUNT(*) AS n FROM agent_model_prompt").fetchone()["n"] == 0
    assert len(store.model_calls(cid)) == 2
    assert store.spend_conversation(cid) == pytest.approx(0.2)


def test_budget_checks_per_conversation_and_per_day(tmp_path: Path) -> None:
    ctx = rk.make_ctx(tmp_path)
    store = AgentStore(ctx.conn)
    c1, c2 = store.new_conversation(), store.new_conversation()
    log(store, c1, 0.6)
    store.check_budget(c1, conversation_cap=1.0, daily_cap=5.0)
    log(store, c1, 0.6)
    with pytest.raises(BudgetExceeded, match="per-conversation"):
        store.check_budget(c1, conversation_cap=1.0, daily_cap=5.0)
    store.check_budget(c2, conversation_cap=1.0, daily_cap=5.0)  # another conversation is fine
    with pytest.raises(BudgetExceeded, match="per-day"):
        store.check_budget(c2, conversation_cap=1.0, daily_cap=1.2)
    assert store.spend_today() == pytest.approx(1.2)


def test_pending_confirmations_are_deduplicated_and_single_use(tmp_path: Path) -> None:
    store = AgentStore(rk.make_ctx(tmp_path).conn)
    cid = store.new_conversation()
    p1 = store.add_pending(cid, "hypothesis_register", {"hypothesis_id": "H-2026-0001"}, "r")
    p2 = store.add_pending(cid, "hypothesis_register", {"hypothesis_id": "H-2026-0001"}, "r")
    assert p1.pending_id == p2.pending_id
    assert len(store.pending(cid)) == 1
    assert store.decide_pending(p1.pending_id, "confirmed") is True
    assert store.decide_pending(p1.pending_id, "confirmed") is False
    assert store.pending(cid) == []
    assert store.get_pending(p1.pending_id).status == "confirmed"


def test_tool_calls_and_probe_results_round_trip(tmp_path: Path) -> None:
    store = AgentStore(rk.make_ctx(tmp_path).conn)
    cid = store.new_conversation()
    store.log_tool_call(
        cid,
        call_id="c1",
        name="t",
        arguments={"a": 1},
        result={"ok": True, "x": 0.5},
        initiator="agent",
    )
    (tc,) = store.tool_calls(cid)
    assert tc.arguments == {"a": 1}
    assert tc.result == {"ok": True, "x": 0.5}
    assert tc.ok
    assert tc.executed
    store.save_probe("m", {"tool_call": False})
    store.save_probe("m", {"tool_call": True})
    assert store.load_probe("m") == {"tool_call": True}
    assert store.load_probe("other") is None


# --- chat -------------------------------------------------------------------------------


def session(tmp_path: Path, script: list[Any], answers: list[str], **router_kw: Any):  # type: ignore[no-untyped-def]
    ctx = rk.make_ctx(tmp_path)
    console = Console(record=True, width=200, force_terminal=False)
    model = ScriptedModel(script, info=info())
    feed = iter(answers)
    s = ChatSession(
        ctx,
        build_registry(),
        AgentSettings(_env_file=None),  # type: ignore[call-arg]
        console,
        router=router_kw.pop("router", None) or Router({"fake": model}, **router_kw),
        ask=lambda prompt: next(feed),
    )
    return s, console, model, ctx


def test_chat_without_any_model_explains_how_to_configure_one_and_commands_still_work(
    tmp_path: Path,
) -> None:
    s, console, _, _ = session(tmp_path, [], ["/status", "hello", "/quit"], router=Router({}))
    s.run()
    text = console.export_text()
    assert "No language model is configured" in text
    assert "ANTHROPIC_API_KEY" in text
    assert "QUANTLAB_LOCAL_MODEL" in text
    assert '"private_mode": false' in text  # /status worked
    assert "No model is available for orchestration: no model is configured." in text


def test_chat_confirmation_prompt_registers_only_on_yes(tmp_path: Path) -> None:
    s, console, model, ctx = session(tmp_path, [], ["y"])
    ds = rk.planted(ctx, n_days=400, n_assets=12)
    hid = s.registry.call(
        ctx, "hypothesis_draft", {"spec": rk.hypothesis(ctx, ds).model_dump(mode="json")}
    )["hypothesis_id"]
    model.push(
        call("hypothesis_register", {"hypothesis_id": hid}),
        "Please confirm registration.",
        "Registered.",
    )
    assert s.handle("register it") is True
    text = console.export_text()
    assert "Confirmation needed" in text
    assert f"hypothesis_register(hypothesis_id={hid})" in text
    assert str(HypothesisRegistry(ctx.conn, ctx.store).get(hid).status) == "registered"
    assert "Registered." in text


@pytest.mark.parametrize(
    ("answer", "expected"), [("n", "draft"), ("", "draft"), ("later", "draft")]
)
def test_chat_anything_but_yes_does_not_register(
    tmp_path: Path, answer: str, expected: str
) -> None:
    s, _, model, ctx = session(tmp_path, [], [answer])
    ds = rk.planted(ctx, n_days=400, n_assets=12)
    hid = s.registry.call(
        ctx, "hypothesis_draft", {"spec": rk.hypothesis(ctx, ds).model_dump(mode="json")}
    )["hypothesis_id"]
    model.push(
        call("hypothesis_register", {"hypothesis_id": hid}), "Please confirm.", "Left as a draft."
    )
    s.handle("register it")
    assert str(HypothesisRegistry(ctx.conn, ctx.store).get(hid).status) == expected
    assert len(s.agent.pending()) == (1 if answer == "later" else 0)


def test_chat_slash_commands(tmp_path: Path) -> None:
    s, console, _, ctx = session(tmp_path, [], [])
    ds = rk.planted(ctx, n_days=400, n_assets=12)
    hid = s.registry.call(
        ctx, "hypothesis_draft", {"spec": rk.hypothesis(ctx, ds).model_dump(mode="json")}
    )["hypothesis_id"]
    first = s.agent.conversation_id
    for line in (
        "/help",
        "/hypotheses",
        "/runs",
        "/model",
        f"/report {hid}",
        "/report",
        "/report H-1999-0001",
        "/new",
        "/bogus",
    ):
        assert s.handle(line) is True
    text = console.export_text()
    assert "/private on|off" in text
    assert hid in text
    assert "planted-signal" in text
    assert "orchestration: fake" in text
    assert "usage: /report <hypothesis id>" in text
    assert "Unknown command /bogus" in text
    assert "New conversation" in text
    assert s.agent.conversation_id != first
    assert s.handle("/quit") is False


def test_chat_private_toggle_and_confirmation_to_leave_private_mode(tmp_path: Path) -> None:
    hosted = ScriptedModel(["hi"], info=info("hosted", local=False))
    s, console, _, ctx = session(
        tmp_path, [], ["n", "y"], router=Router({"hosted": hosted}, private=True)
    )
    assert "private mode" in s.agent.turn("hello").reply
    assert hosted.calls == []
    s.handle("/private off")  # answered "n"
    assert s.agent.router.private is True
    s.handle("/private off")  # answered "y"
    assert s.agent.router.private is False
    assert ctx.settings.private is False
    assert s.agent.turn("hello").reply == "hi"
    s.handle("/private on")
    assert s.agent.router.private is True
    assert ctx.settings.private is True
    text = console.export_text()
    assert "Private mode stays on." in text
    assert "No model is available for orchestration in private mode" in text


def test_chat_app_starts_and_exits_cleanly_with_nothing_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    for var in (
        "ANTHROPIC_API_KEY",
        "QUANTLAB_ANTHROPIC_MODEL",
        "QUANTLAB_LOCAL_MODEL",
        "QUANTLAB_PRIVATE",
    ):
        monkeypatch.delenv(var, raising=False)
    result = CliRunner().invoke(chat_app, [], input="hello\n/quit\n")
    assert result.exit_code == 0, result.output
    assert "No language model is configured" in result.output
    assert "Traceback" not in result.output
    # Shipped as experimental: said at start-up, markup included, and in the help.
    flat = " ".join(result.output.split())
    assert "EXPERIMENTAL" in flat
    assert "[unverified]" in flat
    assert "experimental" in " ".join(CliRunner().invoke(chat_app, ["--help"]).output.split())
    bad = CliRunner().invoke(chat_app, ["--resume", "C-nope"], input="/quit\n")
    assert bad.exit_code == 1
    assert "No conversation C-nope" in bad.output
