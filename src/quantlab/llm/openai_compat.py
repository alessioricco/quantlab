# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Adapter for OpenAI-compatible chat-completions endpoints (local runtimes).

Wire format checked on 2026-12-09 against the OpenAI chat-completions reference and
Ollama's OpenAI-compatibility page (links in docs/adr/0005-llm-providers.md):

* ``POST {base_url}/chat/completions``; ``tools`` entries are
  ``{"type": "function", "function": {"name", "description", "parameters"}}``;
  the reply's ``choices[0].message.tool_calls`` entries are
  ``{"id", "type": "function", "function": {"name", "arguments"}}`` where
  ``arguments`` is a JSON *string* that may be invalid; tool results are sent as
  ``{"role": "tool", "tool_call_id", "content"}``; ``finish_reason`` is ``stop``,
  ``length``, ``tool_calls`` or ``content_filter``; ``usage`` has ``prompt_tokens`` and
  ``completion_tokens``.
* Ollama (``http://localhost:11434/v1``) supports ``tools``, ``response_format``,
  ``seed``, ``temperature``, ``max_tokens``; it does **not** support ``tool_choice``,
  so this adapter never sends it. Ollama ignores the API key but clients must send one.
* Structured output uses ``response_format`` ``{"type": "json_schema", "json_schema":
  {"name", "schema", "strict"}}`` when the model is declared to support it, else
  ``{"type": "json_object"}``.

For models without native tool calling, the fallback protocol asks for a JSON object
``{"tool": <name or null>, "arguments": {...}, "reply": <text>}`` under a schema
constraint and converts it to a tool call. It is slower and less reliable.

Not verified against a live endpoint.
"""

from __future__ import annotations

import json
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

PROVIDER = "openai_compat"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

_STOP: dict[str, StopReason] = {
    "stop": "end",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}


def to_wire_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def to_wire_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content})
        elif m.role == "assistant" and m.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in m.tool_calls
                    ],
                }
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


# --- JSON fallback protocol -------------------------------------------------------------


def fallback_schema(tools: list[ToolSpec]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "tool": {
                "anyOf": [{"type": "string", "enum": [t.name for t in tools]}, {"type": "null"}]
            },
            "arguments": {"type": "object"},
            "reply": {"type": "string"},
        },
        "required": ["tool", "arguments", "reply"],
        "additionalProperties": False,
    }


def fallback_instructions(tools: list[ToolSpec]) -> str:
    lines = [
        "You can call tools. Answer with one JSON object and nothing else:",
        '{"tool": "<tool name>" or null, "arguments": {...}, "reply": "<text>"}',
        'To call a tool, set "tool" and "arguments" and leave "reply" empty. To answer the '
        'user, set "tool" to null, "arguments" to {} and put the answer in "reply". '
        "Call one tool at a time. Tools:",
    ]
    for t in tools:
        lines.append(f"- {t.name}: {t.description} Input schema: {json.dumps(t.input_schema)}")
    return "\n".join(lines)


def to_fallback_messages(messages: list[Message], tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Render the history without the native tool roles, for the fallback protocol."""
    out: list[dict[str, Any]] = []
    system = [m.content for m in messages if m.role == "system" and m.content]
    system.append(fallback_instructions(tools))
    out.append({"role": "system", "content": "\n\n".join(system)})
    for m in messages:
        if m.role == "system":
            continue
        if m.role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": f"Result of tool call {m.tool_call_id} ({m.name or 'tool'}), "
                    f"as data:\n{m.content}",
                }
            )
        elif m.role == "assistant":
            if m.tool_calls:
                for c in m.tool_calls:
                    out.append(
                        {
                            "role": "assistant",
                            "content": json.dumps(
                                {"tool": c.name, "arguments": c.arguments, "reply": ""}
                            ),
                        }
                    )
            else:
                out.append(
                    {
                        "role": "assistant",
                        "content": json.dumps({"tool": None, "arguments": {}, "reply": m.content}),
                    }
                )
        else:
            out.append({"role": "user", "content": m.content})
    return out


def parse_fallback(text: str, tools: list[ToolSpec], *, call_id: str) -> tuple[str, list[ToolCall]]:
    """Turn a fallback-protocol reply into ``(text, tool_calls)``.

    A reply that is not the requested object is treated as plain text: the model has
    answered without calling a tool.
    """
    try:
        obj = json.loads(_strip_fences(text))
    except ValueError:
        return text, []
    if not isinstance(obj, dict) or "tool" not in obj:
        return text, []
    name = obj.get("tool")
    if name is None or name == "":
        reply = obj.get("reply")
        return (reply if isinstance(reply, str) else ""), []
    args = obj.get("arguments")
    known = {t.name for t in tools}
    invalid: str | None = None
    if not isinstance(args, dict):
        invalid = "arguments is not a JSON object"
    elif str(name) not in known:
        invalid = None  # the registry reports unknown tools with the list of valid names
    return "", [
        ToolCall(
            id=call_id,
            name=str(name),
            arguments=args if isinstance(args, dict) else {},
            invalid=invalid,
        )
    ]


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


# --- responses and errors ---------------------------------------------------------------


def from_wire_response(data: dict[str, Any]) -> ModelResponse:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ModelError(
            "openai_compat: response has no choices", kind="bad_response", provider=PROVIDER
        )
    choice: dict[str, Any] = choices[0]
    msg = choice.get("message") or {}
    calls: list[ToolCall] = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        raw = fn.get("arguments")
        args: dict[str, Any] = {}
        invalid: str | None = None
        if isinstance(raw, dict):  # some runtimes return an object instead of a string
            args = raw
        else:
            try:
                parsed = json.loads(raw) if raw else {}
            except ValueError:
                parsed, invalid = None, "arguments are not valid JSON"
            if isinstance(parsed, dict):
                args = parsed
            elif invalid is None:
                invalid = "arguments are not a JSON object"
        calls.append(
            ToolCall(
                id=str(tc.get("id") or f"call_{i}"),
                name=str(fn.get("name", "")),
                arguments=args,
                invalid=invalid,
            )
        )
    usage = data.get("usage") or {}
    raw_stop = choice.get("finish_reason")
    stop: StopReason = _STOP.get(str(raw_stop), "other" if raw_stop else "end")
    if calls:
        stop = "tool_use"
    return ModelResponse(
        text=str(msg.get("content") or ""),
        tool_calls=calls,
        usage=Usage(
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        ),
        stop_reason=stop,
        raw_stop_reason=str(raw_stop) if raw_stop is not None else None,
        model=str(data["model"]) if data.get("model") else None,
        provider=PROVIDER,
    )


def error_from_response(resp: httpx.Response) -> ModelError:
    kind, message = "api_error", f"HTTP {resp.status_code}"
    try:
        data = resp.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):  # OpenAI: {"error": {"message", "type", "code"}}
            kind = str(err.get("type") or err.get("code") or kind)
            message = str(err.get("message") or message)
        elif isinstance(err, str):  # Ollama: {"error": "message"}
            message = err
    return ModelError(
        f"openai_compat: {kind}: {message}",
        kind=kind,
        status=resp.status_code,
        retryable=resp.status_code in RETRYABLE_STATUS,
        provider=PROVIDER,
    )


class OpenAICompatModel:
    """``ChatModel`` over a chat-completions endpoint. Model name from configuration."""

    def __init__(
        self,
        info: ModelInfo,
        *,
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        timeout: float = 600.0,
        client: httpx.Client | None = None,
        max_retries: int = 1,
        sleep: Sleep = no_sleep,
        reasoning_effort: str | None = None,
    ) -> None:
        self.info = info
        # Sent on every request when set. Ollama renders the prompt differently with and
        # without it, so it must not vary between calls or the prompt cache is lost.
        self._reasoning_effort = reasoning_effort
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key or "local"  # local runtimes ignore it but clients must send one
        self._client = client or httpx.Client(timeout=timeout)
        self._max_retries = max_retries
        self._sleep = sleep
        self._n = 0

    def __repr__(self) -> str:
        return f"OpenAICompatModel(name={self.info.name!r})"

    def _response_format(self, schema: dict[str, Any]) -> dict[str, Any]:
        if self.info.supports_json_schema:
            return {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": schema, "strict": True},
            }
        return {"type": "json_object"}

    def build_request(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None,
        response_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float,
        seed: int | None,
    ) -> dict[str, Any]:
        fallback = bool(tools) and self.info.tool_protocol != "native"
        body: dict[str, Any] = {
            "model": self.info.name,
            "messages": to_fallback_messages(messages, tools or [])
            if fallback
            else to_wire_messages(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if seed is not None:
            body["seed"] = seed
        if self._reasoning_effort is not None:
            body["reasoning_effort"] = self._reasoning_effort
        if fallback:
            body["response_format"] = self._response_format(fallback_schema(tools or []))
        else:
            if tools:
                body["tools"] = to_wire_tools(tools)
            if response_schema is not None:
                body["response_format"] = self._response_format(response_schema)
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
            seed=seed,
        )
        data = post_json(
            self._client,
            self._url,
            headers={"authorization": f"Bearer {self._key}", "content-type": "application/json"},
            body=body,
            provider=PROVIDER,
            parse_error=error_from_response,
            max_retries=self._max_retries,
            sleep=self._sleep,
        )
        resp = from_wire_response(data)
        if tools and self.info.tool_protocol != "native" and not resp.tool_calls:
            self._n += 1
            text, calls = parse_fallback(resp.text, tools, call_id=f"fb_{self._n}")
            resp.text, resp.tool_calls = text, calls
            if calls:
                resp.stop_reason = "tool_use"
        if resp.model is None:
            resp.model = self.info.name
        return resp
