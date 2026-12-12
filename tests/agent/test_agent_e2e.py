# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""An idea-to-verdict conversation on synthetic data with a planted effect, driven by
the scripted fake: propose, confirm registration, estimate power, evaluate, report with
run IDs and the family trial count, file a holdout request that stays pending.

The fake "reads" figures from the tool results it is shown, as a model would; every
figure in the replies is then checked by the real grounding check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import researchkit as rk
from agentkit import NO_CONCERNS, make_agent

from quantlab.llm.fake import call
from quantlab.llm.port import Message, ModelResponse, ToolCall
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger


def last_tool(messages: list[Message], name: str) -> dict[str, Any]:
    for m in reversed(messages):
        if m.role == "tool" and m.name == name:
            return json.loads(m.content)
    raise AssertionError(f"no result of {name} in the context")


def test_idea_to_verdict_conversation_on_synthetic_data(tmp_path: Path) -> None:
    ctx = rk.make_ctx(tmp_path)
    ds = rk.planted(ctx, n_days=600, n_assets=20)
    spec = rk.hypothesis(ctx, ds).model_dump(mode="json")

    def register(messages: list[Message]) -> ModelResponse:
        hid = last_tool(messages, "hypothesis_draft")["hypothesis_id"]
        return ModelResponse(
            tool_calls=[
                ToolCall(id="reg", name="hypothesis_register", arguments={"hypothesis_id": hid})
            ],
            stop_reason="tool_use",
        )

    def propose(messages: list[Message]) -> str:
        hid = last_tool(messages, "hypothesis_draft")["hypothesis_id"]
        return (
            f"I wrote the idea down as {hid}: a long-short portfolio sorted on the feature, "
            "against equal weight, net of costs. Registering freezes the metric, test and "
            "criterion. Please confirm."
        )

    agent, model, _ = make_agent(
        tmp_path,
        [call("data_list"), call("hypothesis_draft", {"spec": spec}), register, propose],
        ctx=ctx,
    )

    # 1. the user proposes an idea; the agent drafts and asks to register
    out = agent.turn("I think the feature in syn_planted predicts next-day returns. Is that real?")
    (pending,) = out.pending_confirmations
    hid = pending.arguments["hypothesis_id"]
    hyps = HypothesisRegistry(ctx.conn, ctx.store)
    assert str(hyps.get(hid).status) == "draft"
    assert Ledger(ctx.conn).family_trial_count("planted-signal", synthetic=True) == 0
    assert hid in out.reply
    assert "[unverified]" not in out.reply

    # 2. the user confirms; the agent estimates power, evaluates and reports
    def evaluate(messages: list[Message]) -> ModelResponse:
        return ModelResponse(
            tool_calls=[
                ToolCall(id="ev", name="hypothesis_evaluate", arguments={"hypothesis_id": hid})
            ],
            stop_reason="tool_use",
        )

    def report(messages: list[Message]) -> str:
        power = last_tool(messages, "experiment_estimate_power")
        ev = last_tool(messages, "hypothesis_evaluate")
        e = ev["evaluation"]
        fam = last_tool(messages, "family_summary")
        return (
            f"{hid} is {ev['verdict']} on exploration data (trial {e['trial_id']}, baseline trial "
            f"{e['baseline_trial_id']}). The excess return over the baseline is "
            f"{e['estimate']:.1%} a year, {e['confidence']:.0%} CI {e['ci_low']:.1%} to "
            f"{e['ci_high']:.1%}, adjusted p-value {e['p_adjusted']:.4f}. Before the run the "
            f"smallest detectable effect was estimated at {power['minimum_detectable_effect']:.1%}. "
            f"The family has {fam['distinct_trials']} distinct trial, against a soft cap of "
            f"{fam['soft_cap']} trials. The holdout has not been used."
        )

    model.push(
        call("experiment_estimate_power", {"hypothesis_id": hid}),
        evaluate,
        call("family_summary", {"family": "planted-signal", "synthetic": True}),
        report,
        *NO_CONCERNS,
    )
    out = agent.confirm(pending.pending_id)
    h = hyps.get(hid)
    assert str(h.status) == "evaluated"
    assert h.verdict is not None
    verdict = str(h.verdict)
    assert verdict == "promising"  # the planted effect passes on exploration data
    assert [e.name for e in out.tool_events] == [
        "hypothesis_register",
        "experiment_estimate_power",
        "hypothesis_evaluate",
        "family_summary",
    ]
    # the reply carries the computed verdict, run IDs and the family trial count...
    evaluation = out.tool_events[2].result["evaluation"]
    assert f"{hid} is {verdict}" in out.reply
    assert f"trial {evaluation['trial_id']}" in out.reply
    assert "The family has 1 distinct trial" in out.reply
    # ...every figure in it is grounded in a tool result, and the sources are listed
    assert out.grounding is not None
    assert out.grounding.ok
    assert out.grounding.n_claims >= 7
    assert "[unverified]" not in out.reply
    assert "[contradicts" not in out.reply
    assert (
        f"hypothesis_evaluate ({hid}, trial {evaluation['trial_id']})"
        in out.reply.split("Sources:")[1]
    )
    assert "\n\nReview\n- trader: 0 concerns" in out.reply
    assert out.pending_confirmations == []
    assert Ledger(ctx.conn).family_trial_count("planted-signal", synthetic=True) == 1

    # 3. the user asks for the holdout; the agent can only file a request, after a yes
    model.push(
        call("holdout_request", {"hypothesis_id": hid}),
        "Filing a holdout request needs your confirmation; the holdout itself is opened only by you.",
    )
    out = agent.turn("Looks good. Spend the holdout.")
    (pending,) = out.pending_confirmations
    assert pending.tool == "holdout_request"
    assert ctx.conn.execute("SELECT COUNT(*) AS n FROM holdout_request").fetchone()["n"] == 0

    def filed(messages: list[Message]) -> str:
        r = last_tool(messages, "holdout_request")
        return f"Request {r['request_id']} is filed and pending. To open the holdout, run: quantlab holdout approve {r['request_id']}"

    model.push(filed)
    out = agent.confirm(pending.pending_id)
    row = ctx.conn.execute("SELECT * FROM holdout_request").fetchone()
    assert row["status"] == "pending"
    assert row["hypothesis_id"] == hid
    assert row["requested_by"] == "agent:user-confirmed"
    h = hyps.get(hid)
    assert str(h.status) == "evaluated"
    assert h.holdout is None
    assert Ledger(ctx.conn).holdout_evaluations(family="planted-signal") == 0
    assert "quantlab holdout approve" in out.reply
    assert "[unverified]" not in out.reply

    # the whole exchange is persisted: messages, tool calls with results, model calls
    cid = agent.conversation_id
    roles = [m.role for m in agent.store.messages(cid)]
    assert roles == [
        "user",
        "assistant",
        "decision",
        "assistant",
        "user",
        "assistant",
        "decision",
        "assistant",
    ]
    logged = [
        t.name
        for t in agent.store.tool_calls(cid)
        if t.initiator.startswith("agent") and t.executed
    ]
    assert {
        "hypothesis_draft",
        "hypothesis_register",
        "hypothesis_evaluate",
        "holdout_request",
    } <= set(logged)
    assert all(c["prompt_hash"] and c["model"] == "fake" for c in agent.store.model_calls(cid))
    assert model.remaining == 0
