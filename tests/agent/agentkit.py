# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Shared builders for agent tests (a helper module, not a test file)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import researchkit as rk
from pydantic import BaseModel

from quantlab.agent.loop import Agent
from quantlab.agent.settings import AgentSettings
from quantlab.agent.store import AgentStore
from quantlab.llm.fake import ScriptedModel
from quantlab.llm.port import ModelInfo
from quantlab.llm.routing import Router
from quantlab.research.context import ResearchContext
from quantlab.tools.core import build_registry
from quantlab.tools.registry import Tool, ToolRegistry


def info(name: str = "fake", **kw: Any) -> ModelInfo:
    base: dict[str, Any] = {
        "name": name,
        "provider": "fake",
        "context_window": 100_000,
        "supports_tools": True,
        "supports_json_schema": True,
        "local": True,
        "tool_protocol": "native",
    }
    base.update(kw)
    return ModelInfo(**base)


def review(lens: str, concerns: list[dict[str, str]] | None = None, consistency: str = "ok") -> str:
    import json

    return json.dumps(
        {"lens": lens, "concerns": concerns or [], "verdict_consistency": consistency}
    )


NO_CONCERNS = [review("trader"), review("economist"), review("sceptic")]


def make_agent(
    tmp_path: Path,
    script: list[Any],
    *,
    settings: AgentSettings | None = None,
    registry: ToolRegistry | None = None,
    model: ScriptedModel | None = None,
    router: Router | None = None,
    ctx: ResearchContext | None = None,
    **ctx_settings: object,
) -> tuple[Agent, ScriptedModel, ResearchContext]:
    ctx = ctx or rk.make_ctx(tmp_path, **ctx_settings)
    model = model or ScriptedModel(script, info=info())
    router = router or Router({model.info.name: model})
    agent = Agent(
        ctx,
        registry or build_registry(),
        router,
        AgentStore(ctx.conn),
        settings or AgentSettings(_env_file=None),  # type: ignore[call-arg]
        sleep=lambda _: None,
    )
    return agent, model, ctx


class _Empty(BaseModel):
    pass


def simple_tool(name: str, result: dict[str, Any], side_effect: str = "read") -> Tool:
    return Tool(name, f"test tool {name}", _Empty, lambda ctx, a, who: dict(result), side_effect)  # type: ignore[arg-type]
