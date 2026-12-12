# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Adapter for the Anthropic Messages API over plain HTTP (no SDK dependency).

Wire format checked against the official documentation on 2026-12-09 (details and
links in docs/adr/0005-llm-providers.md):

* ``POST {base_url}/v1/messages`` with headers ``x-api-key``, ``anthropic-version`` and
  ``content-type: application/json``; body ``model``, ``max_tokens``, ``messages``,
  optional top-level ``system``, ``tools`` (``name``, ``description``, ``input_schema``)
  and ``output_config.format`` (``{"type": "json_schema", "schema": ...}``).
* The response ``content`` is a list of blocks; ``text`` blocks carry text and
  ``tool_use`` blocks carry ``id``, ``name``, ``input``. Tool results go back in a
  ``user`` message as ``tool_result`` blocks (``tool_use_id``, ``content``, optional
  ``is_error``), all results of one assistant message in a single user message, before
  any text.
* API version ``2026-10-21`` removed ``temperature``, ``top_p`` and ``top_k`` (a request
  sending them is a 400), so ``temperature`` is sent only to an older pinned version.
  The API has no ``seed`` parameter; ``seed`` is ignored.
* Errors are ``{"type": "error", "error": {"type", "message"}, "request_id"}``.

Not verified against a live endpoint: no key was available when this was written.
"""

from __future__ import annotations

from typing import Any

import httpx

from quantlab.llm._http import Sleep, no_sleep, post_json
from quantlab.llm.port import (
    Message,
    ModelError,
    ModelInfo,
    ModelResponse,
    StopReason,
    ToolCall,
    ToolSpec,
    Usage,
)

PROVIDER = "anthropic"
SAMPLING_REMOVED_FROM = "2026-10-21"
RETRYABLE_STATUS = {429, 500, 504, 529}

_STOP: dict[str, StopReason] = {
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "refusal": "refusal",
    "pause_turn": "other",
}


def to_wire_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in tools
    ]


def to_wire_messages(
    messages: list[Message], *, model: str
) -> tuple[str | None, list[dict[str, Any]]]:
    """Split out the system prompt and build the ``messages`` array.

    Consecutive ``tool`` messages become one ``user`` message of ``tool_result`` blocks;
    a user text that follows them is appended to the same message after the results,
    as the documentation requires.
    """
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role and role == "user":
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        if m.role == "system":
            if m.content:
                system_parts.append(m.content)
        elif m.role == "user":
            push("user", [{"type": "text", "text": m.content}] if m.content else [])
        elif m.role == "tool":
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id or "",
                "content": m.content,
            }
            if m.is_error:
                block["is_error"] = True
            push("user", [block])
        else:
            if (
                m.provider_blocks is not None
                and m.provider == PROVIDER
                and m.provider_model == model
            ):
                blocks = [dict(b) for b in m.provider_blocks]
            else:
                blocks = [{"type": "text", "text": m.content}] if m.content else []
                blocks += [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                    for c in m.tool_calls
                ]
            if blocks:
                out.append({"role": "assistant", "content": blocks})
    return ("\n\n".join(system_parts) or None), out


def from_wire_response(data: dict[str, Any]) -> ModelResponse:
    content = data.get("content")
    if not isinstance(content, list):
        raise ModelError(
            "anthropic: response has no content list", kind="bad_response", provider=PROVIDER
        )
    texts: list[str] = []
    calls: list[ToolCall] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            texts.append(str(block.get("text", "")))
        elif block.get("type") == "tool_use":
            raw_input = block.get("input")
            calls.append(
                ToolCall(
                    id=str(block.get("id", "")),
                    name=str(block.get("name", "")),
                    arguments=raw_input if isinstance(raw_input, dict) else {},
                    invalid=None if isinstance(raw_input, dict) else "tool input is not an object",
                )
            )
    usage = data.get("usage") or {}
    raw_stop = data.get("stop_reason")
    stop: StopReason = _STOP.get(str(raw_stop), "other")
    if calls and stop == "end":
        stop = "tool_use"
    return ModelResponse(
        text="".join(texts),
        tool_calls=calls,
        usage=Usage(
            # input_tokens counts uncached input only; cache reads and writes are billed
            # separately and reported in their own fields. All three are input.
            input_tokens=int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cache_write_tokens=int(usage.get("cache_creation_input_tokens") or 0),
            cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
        ),
        stop_reason=stop,
        raw_stop_reason=str(raw_stop) if raw_stop is not None else None,
        model=str(data["model"]) if data.get("model") else None,
        provider=PROVIDER,
        provider_blocks=[b for b in content if isinstance(b, dict)],
    )


def error_from_response(resp: httpx.Response) -> ModelError:
    kind, message, request_id = "api_error", f"HTTP {resp.status_code}", None
    try:
        data = resp.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            kind = str(err.get("type") or kind)
            message = str(err.get("message") or message)
        rid = data.get("request_id")
        request_id = str(rid) if rid else None
    retryable = resp.status_code in RETRYABLE_STATUS and resp.headers.get("x-should-retry") != (
        "false"
    )
    return ModelError(
        f"anthropic: {kind}: {message}",
        kind=kind,
        status=resp.status_code,
        retryable=retryable,
        provider=PROVIDER,
        request_id=request_id or resp.headers.get("request-id"),
    )


class AnthropicModel:
    """``ChatModel`` over the Messages API. The model name comes from configuration."""

    def __init__(
        self,
        info: ModelInfo,
        *,
        api_key: str,
        base_url: str = "https://api.anthropic.com",
        api_version: str = "2026-10-21",
        timeout: float = 600.0,
        client: httpx.Client | None = None,
        max_retries: int = 2,
        sleep: Sleep = no_sleep,
        effort: str | None = None,
        cache: bool = True,
    ) -> None:
        if not api_key:
            raise ValueError("an API key is required")
        self.info = info
        self._key = api_key
        self._url = base_url.rstrip("/") + "/v1/messages"
        self._version = api_version
        self._client = client or httpx.Client(timeout=timeout)
        self._max_retries = max_retries
        self._sleep = sleep
        self._effort = effort
        self._cache = cache

    def __repr__(self) -> str:  # never show the key
        return f"AnthropicModel(name={self.info.name!r})"

    def build_request(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None,
        response_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        system, wire = to_wire_messages(messages, model=self.info.name)
        body: dict[str, Any] = {"model": self.info.name, "max_tokens": max_tokens, "messages": wire}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = to_wire_tools(tools)
        output_config: dict[str, Any] = {}
        if response_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": response_schema}
        if self._effort is not None:
            # Claude Opus 5.5 defaults to "medium"; the agent's multi-step tool use wants a
            # level set on purpose (QUANTLAB_ANTHROPIC_EFFORT).
            output_config["effort"] = self._effort
        if output_config:
            body["output_config"] = output_config
        if self._cache:
            # Automatic prompt caching: the tool definitions (~25k tokens) and the system
            # prompt are the same on every call of a conversation, so they are read from
            # the cache at a fraction of the input price after the first call.
            body["cache_control"] = {"type": "ephemeral"}
        if self._version < SAMPLING_REMOVED_FROM:
            body["temperature"] = temperature
        return body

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
        body = self.build_request(
            messages,
            tools=tools,
            response_schema=response_schema,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        data = post_json(
            self._client,
            self._url,
            headers={
                "x-api-key": self._key,
                "anthropic-version": self._version,
                "content-type": "application/json",
            },
            body=body,
            provider=PROVIDER,
            parse_error=error_from_response,
            max_retries=self._max_retries,
            sleep=self._sleep,
        )
        resp = from_wire_response(data)
        if resp.model is None:
            resp.model = self.info.name
        return resp
