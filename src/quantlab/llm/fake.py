# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""A scripted stand-in for a language model (fast suite; docs/09-testing.md).

It returns pre-programmed responses in order and records what it was sent, so agent
logic can be tested without any model call.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from quantlab.llm.port import (
    Message,
    ModelError,
    ModelInfo,
    ModelResponse,
    ToolCall,
    ToolSpec,
    Usage,
)

Step = (
    ModelResponse
    | str
    | ToolCall
    | Sequence[ToolCall]
    | Exception
    | Callable[[list[Message]], "ModelResponse | str"]
)


@dataclass
class RecordedCall:
    messages: list[Message]
    tools: list[ToolSpec] | None
    response_schema: dict[str, Any] | None
    max_tokens: int
    temperature: float
    seed: int | None

    def text(self) -> str:
        """Everything the model was shown, as one string (for assertions)."""
        return "\n".join(m.content for m in self.messages)


def call(name: str, arguments: dict[str, Any] | None = None, *, id: str | None = None) -> ToolCall:
    """Convenience constructor for a scripted tool call."""
    return ToolCall(id=id or f"call_{name}", name=name, arguments=arguments or {})


class ScriptedModel:
    """Satisfies ``ChatModel``. ``script`` items: a string (final text), a ``ToolCall`` or
    list of them, a full ``ModelResponse``, an exception to raise, or a callable given
    the messages. When the script runs out, ``default`` is returned (or an error raised
    if ``default`` is ``None``)."""

    def __init__(
        self,
        script: Sequence[Step] = (),
        *,
        info: ModelInfo | None = None,
        default: str | None = None,
        usage: Usage | None = None,
    ) -> None:
        self.info = info or ModelInfo(
            name="scripted",
            provider="fake",
            context_window=100_000,
            supports_tools=True,
            supports_json_schema=True,
            local=True,
            tool_protocol="native",
        )
        self._script: list[Step] = list(script)
        self._default = default
        self._usage = usage or Usage(input_tokens=100, output_tokens=20)
        self.calls: list[RecordedCall] = []
        self._n = 0

    def push(self, *steps: Step) -> None:
        self._script.extend(steps)

    @property
    def remaining(self) -> int:
        return len(self._script)

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        response_schema: dict[str, Any] | None = None,
        max_tokens: int,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> ModelResponse:
        self.calls.append(
            RecordedCall(
                [m.model_copy(deep=True) for m in messages],
                list(tools) if tools else None,
                response_schema,
                max_tokens,
                temperature,
                seed,
            )
        )
        if self._script:
            step: Step = self._script.pop(0)
        elif self._default is not None:
            step = self._default
        else:
            raise ModelError("scripted model has no more responses", kind="script_exhausted")
        if callable(step):
            step = step(messages)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, ModelResponse):
            resp = step.model_copy(deep=True)
        elif isinstance(step, str):
            resp = ModelResponse(text=step, stop_reason="end")
        else:
            calls = [step] if isinstance(step, ToolCall) else list(step)
            fixed: list[ToolCall] = []
            for c in calls:
                self._n += 1
                fixed.append(c.model_copy(update={"id": f"{c.id}_{self._n}"}))
            resp = ModelResponse(tool_calls=fixed, stop_reason="tool_use")
        if resp.usage == Usage():
            resp.usage = self._usage
        resp.model = resp.model or self.info.name
        resp.provider = resp.provider or self.info.provider
        return resp
