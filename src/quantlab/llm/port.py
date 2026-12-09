"""The language-model port: one internal message and tool-call representation.

Adapters (``anthropic.py``, ``openai_compat.py``) translate this representation to and
from a provider's wire format; the agent only ever sees the types in this module
(docs/06-agent.md, "Language-model providers").
"""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]
StopReason = Literal["end", "tool_use", "max_tokens", "refusal", "other"]


class ToolCall(BaseModel):
    """A request by the model to call one tool."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # Set by an adapter when the model's arguments could not be parsed (for example a
    # JSON string that is not valid JSON). The loop returns the problem to the model
    # instead of executing anything.
    invalid: str | None = None


class Message(BaseModel):
    """One message in the internal conversation representation.

    ``role="tool"`` carries the result of the call ``tool_call_id``. ``provider_blocks``
    is the provider's own content for an assistant message, kept so an adapter can replay
    it unchanged to the same provider and model within a turn (some providers require
    reasoning blocks to be passed back verbatim); other adapters ignore it.
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False
    provider: str | None = None
    provider_model: str | None = None
    provider_blocks: list[dict[str, Any]] | None = None


class ToolSpec(BaseModel):
    """A tool offered to the model: name, description and JSON Schema of its input."""

    name: str
    description: str
    input_schema: dict[str, Any]


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class ModelResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    stop_reason: StopReason = "end"
    raw_stop_reason: str | None = None
    model: str | None = None
    provider: str | None = None
    provider_blocks: list[dict[str, Any]] | None = None

    def as_message(self) -> Message:
        """The assistant message to append to the history for this response."""
        return Message(
            role="assistant",
            content=self.text,
            tool_calls=list(self.tool_calls),
            provider=self.provider,
            provider_model=self.model,
            provider_blocks=self.provider_blocks,
        )


class ProbeResults(BaseModel):
    """Outcome of the capability probe suite (``llm/probes.py``). ``None`` = not run."""

    json_schema: bool | None = None
    tool_call: bool | None = None
    refrains: bool | None = None
    two_step: bool | None = None
    long_context: bool | None = None
    code: bool | None = None

    @property
    def ran(self) -> bool:
        return any(v is not None for v in self.model_dump().values())

    def failed(self) -> list[str]:
        return [k for k, v in self.model_dump().items() if v is False]


class ModelInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    provider: str = "unknown"
    context_window: int = Field(gt=0)
    supports_tools: bool = False
    supports_json_schema: bool = False
    supports_vision: bool = False
    local: bool = False
    cost_per_input_token: float = Field(default=0.0, ge=0)
    cost_per_output_token: float = Field(default=0.0, ge=0)
    # "native": the provider's tool-calling format. "json_fallback": the model is asked
    # for a JSON object {tool, arguments} (slower and less reliable; shown in status).
    tool_protocol: Literal["native", "json_fallback", "none"] = "none"
    probes: ProbeResults = Field(default_factory=ProbeResults)

    def can_orchestrate(self) -> bool:
        """Tool-calling ability: probe results when the probes ran, else what was declared."""
        if self.tool_protocol == "none":
            return False
        p = self.probes
        if p.ran:
            return bool(p.tool_call and p.refrains and p.two_step)
        return self.supports_tools or self.tool_protocol == "json_fallback"

    def can_structure(self) -> bool:
        """Structured (schema-following) output, enough for review and extraction."""
        if self.probes.json_schema is not None:
            return self.probes.json_schema
        return self.supports_json_schema

    def can_code(self) -> bool:
        if self.probes.code is not None:
            return self.probes.code
        return self.can_orchestrate()

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.cost_per_input_token
            + usage.output_tokens * self.cost_per_output_token
        )


class ModelError(Exception):
    """A provider call failed. ``kind`` is the provider's error type or one of
    ``connection``, ``timeout``, ``bad_response``. Never carries credentials."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = "api_error",
        status: int | None = None,
        retryable: bool = False,
        provider: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retryable = retryable
        self.provider = provider
        self.request_id = request_id


@runtime_checkable
class ChatModel(Protocol):
    info: ModelInfo

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        response_schema: dict[str, Any] | None = None,
        max_tokens: int,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> ModelResponse: ...
