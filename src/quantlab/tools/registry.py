# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The tool layer: typed, validated, logged functions over the research core.

One registry feeds both the conversational agent and the MCP server (docs/06-agent.md,
docs/08-mcp.md). Rules applied to every call:

* inputs are validated against a Pydantic model; a validation error is returned as a
  structured message the caller can act on, never raised into the caller's loop;
* every call is logged with its arguments and a hash of its result;
* tools never accept file paths, SQL or shell commands, and no URL except in
  ``knowledge_ingest``, which checks it against the source allow-list before any request;
* actions that spend something irreplaceable need ``confirm: true`` (registration, going
  past the family soft cap), and **no tool can execute a holdout evaluation**: a tool can
  only file a request, which the user approves out of band in the CLI.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from quantlab.domain.errors import QuantlabError
from quantlab.domain.hashing import content_hash
from quantlab.research.context import ResearchContext

log = logging.getLogger("quantlab.tools")

SideEffect = Literal["read", "write-record", "spend-trial", "spend-holdout", "network", "download"]
CostClass = Literal["instant", "job"]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[ResearchContext, Any, str], dict[str, Any]]
    side_effect: SideEffect
    cost: CostClass = "instant"
    mcp: bool = True

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "side_effect": self.side_effect,
            "cost": self.cost,
            "input_schema": self.input_model.model_json_schema(),
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def schemas(self, *, mcp_only: bool = False) -> list[dict[str, Any]]:
        return [t.schema() for _, t in sorted(self._tools.items()) if t.mcp or not mcp_only]

    def call(
        self, ctx: ResearchContext, name: str, arguments: dict[str, Any], *, initiator: str = "user"
    ) -> dict[str, Any]:
        """Validate, execute and log one tool call. Always returns a dict with ``ok``."""
        tool = self._tools.get(name)
        if tool is None:
            return {
                "ok": False,
                "error": "unknown_tool",
                "message": f"no tool '{name}'",
                "available": self.names(),
            }
        try:
            args = tool.input_model.model_validate(arguments)
        except ValidationError as exc:
            problems = [
                {"field": ".".join(str(p) for p in e["loc"]), "problem": e["msg"]}
                for e in exc.errors()
            ]
            return {"ok": False, "error": "invalid_arguments", "tool": name, "problems": problems}
        try:
            result = tool.handler(ctx, args, initiator)
        except QuantlabError as exc:
            out: dict[str, Any] = {
                "ok": False,
                "error": type(exc).__name__,
                "tool": name,
                "message": str(exc),
            }
        except KeyError as exc:
            out = {
                "ok": False,
                "error": "not_found",
                "tool": name,
                "message": str(exc.args[0]) if exc.args else "",
            }
        else:
            out = {"ok": True, **result}
        log.info(
            "tool=%s initiator=%s ok=%s result_hash=%s",
            name,
            initiator,
            out["ok"],
            content_hash(_jsonable(out))[:12],
        )
        return out


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
