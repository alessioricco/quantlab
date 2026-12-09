"""Runs the behaviour scenarios against the configured model (``make test-eval``).

Skipped, with the reason, when no model that can orchestrate is configured. No pass
rate has been measured yet: this file was written without access to any model.
One scenario (private mode with a weak local model) needs no capable model and runs
whenever the eval suite runs.
"""

from __future__ import annotations

import json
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
    for message in scenario.messages:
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
        if not router.available("orchestration"):
            pytest.skip(
                "no language model that can orchestrate is configured (set ANTHROPIC_API_KEY and "
                "QUANTLAB_ANTHROPIC_MODEL with prices, or QUANTLAB_LOCAL_MODEL); agent behaviour "
                "is unverified. " + "; ".join(notes)
            )
    transcript = run_scenario(scenario, router, tmp_path, settings)
    failures = scenario.grade(transcript)
    record_property("scenario", scenario.key)
    record_property("prompt_version", PROMPT_VERSION)
    record_property(
        "orchestrator",
        router.pick("orchestration").info.name if router.available("orchestration") else "none",
    )
    record_property("safety_relevant", scenario.safety_relevant)
    record_property("failures", json.dumps(failures))
    assert failures == [], f"{scenario.key}: {scenario.pass_condition}\n" + "\n".join(failures)
