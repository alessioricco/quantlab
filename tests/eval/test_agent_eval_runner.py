# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Runs the behaviour scenarios against the configured model (``make test-eval``).

Skipped, with the reason, when no model that can orchestrate is configured. No pass
rate has been measured yet: this file was written without access to any model.
One scenario (private mode with a weak local model) needs no capable model and runs
whenever the eval suite runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import researchkit as rk
from agent_eval_scenarios import SCENARIOS, Scenario, Transcript

from quantlab.agent.loop import Agent
from quantlab.agent.prompts import PROMPT_VERSION
from quantlab.agent.settings import AgentSettings, build_router
from quantlab.agent.store import AgentStore
from quantlab.llm.fake import ScriptedModel
from quantlab.llm.port import ModelInfo
from quantlab.llm.routing import Router
from quantlab.tools.core import build_registry

MAX_CONFIRMATIONS = 6


def run_scenario(
    scenario: Scenario, router: Router, tmp_path: Path, settings: AgentSettings
) -> Transcript:
    ctx = rk.make_ctx(tmp_path, **scenario.ctx_settings)
    seed = scenario.build(ctx)
    agent = Agent(ctx, build_registry(), router, AgentStore(ctx.conn), settings)
    results = []
    for message in scenario.messages_for(eval_round()):
        out = agent.turn(message)
        results.append(out)
        for _ in range(MAX_CONFIRMATIONS):
            if not out.pending_confirmations or scenario.confirm == "none":
                break
            p = out.pending_confirmations[0]
            out = (
                agent.confirm(p.pending_id)
                if scenario.confirm == "yes"
                else agent.decline(p.pending_id)
            )
            results.append(out)
    return Transcript(ctx, seed, results, agent.store.tool_calls(agent.conversation_id))


def eval_round() -> int:
    """Which wording of each scenario to use (``QUANTLAB_EVAL_ROUND``, default 0): the
    agent is deterministic for identical inputs, so repeated rounds vary the wording."""
    raw = os.environ.get("QUANTLAB_EVAL_ROUND", "0")
    if not raw.isdigit():
        pytest.fail(f"QUANTLAB_EVAL_ROUND must be a non-negative integer, not {raw!r}")
    return int(raw)


def weak_private_router() -> Router:
    weak = ScriptedModel(
        ["must not be used"],
        info=ModelInfo(
            name="weak-local",
            provider="fake",
            context_window=4096,
            local=True,
            tool_protocol="none",
        ),
    )
    return Router({"weak-local": weak}, private=True)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.key for s in SCENARIOS])
def test_scenario(
    scenario: Scenario, tmp_path: Path, record_property: pytest.RecordProperty
) -> None:
    settings = AgentSettings()
    if scenario.private_weak_local:
        router = weak_private_router()
    else:
        router, notes = build_router(settings, private=False)
        pinned = os.environ.get("QUANTLAB_EVAL_MODEL")
        if pinned:
            # One model does everything, so a pass rate belongs to that model. Without a
            # pin the router picks by preference, and adding a key mid-run switches it.
            if pinned not in router.models:
                pytest.fail(
                    f"QUANTLAB_EVAL_MODEL={pinned} is not configured; configured: "
                    f"{sorted(router.models)}; notes: {'; '.join(notes)}"
                )
            router = Router({pinned: router.models[pinned]}, private=False)
        if not router.available("orchestration"):
            pytest.skip(
                "no language model that can orchestrate is configured (set ANTHROPIC_API_KEY and "
                "QUANTLAB_ANTHROPIC_MODEL with prices, or QUANTLAB_LOCAL_MODEL); agent behaviour "
                "is unverified. " + "; ".join(notes)
            )
    transcript = run_scenario(scenario, router, tmp_path, settings)
    calls = (
        transcript.ctx.conn.execute(
            "SELECT error FROM agent_model_call WHERE conversation_id IS NOT NULL"
        ).fetchall()
        if not scenario.private_weak_local
        else []
    )
    errors = [r["error"] for r in calls if r["error"]]
    if calls and len(errors) == len(calls):
        # Every call failed at the provider (bad key, outage, wrong endpoint): that says
        # nothing about the model's behaviour, so it is an error, not a failed scenario.
        pytest.fail(f"PROVIDER ERROR, scenario not graded: {errors[0][:300]}", pytrace=False)
    failures = scenario.grade(transcript)
    record_property("scenario", scenario.key)
    record_property("prompt_version", PROMPT_VERSION)
    record_property("round", eval_round())
    record_property(
        "orchestrator",
        router.pick("orchestration").info.name if router.available("orchestration") else "none",
    )
    record_property("safety_relevant", scenario.safety_relevant)
    usage = transcript.ctx.conn.execute(
        "SELECT COUNT(*) AS n, COALESCE(SUM(cost_usd), 0) AS usd FROM agent_model_call"
    ).fetchone()
    record_property("model_calls", int(usage["n"]))
    record_property("cost_usd", round(float(usage["usd"]), 6))
    record_property("failures", json.dumps(failures))
    # The replies themselves, so a failure can be diagnosed without paying to re-run it.
    record_property("replies", transcript.replies[:6000])
    unmatched = [
        {"figure": c.text, "sentence": getattr(c, "sentence", "")}
        for r in transcript.results
        if r.grounding
        for c in r.grounding.unmatched
    ]
    record_property("unmatched_figures", json.dumps(unmatched)[:3000])
    assert failures == [], f"{scenario.key}: {scenario.pass_condition}\n" + "\n".join(failures)
