# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Translation tests for the provider adapters, with request and response fixtures
shaped as the official documentation shows (checked 2026-12-09):

* Anthropic tool use: https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
* Anthropic stop reasons / response shape: https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
* Anthropic errors: https://platform.claude.com/docs/en/api/errors
* Anthropic versioning (sampling parameters removed in 2026-10-21): https://platform.claude.com/docs/en/api/versioning
* Anthropic structured outputs: https://platform.claude.com/docs/en/build-with-claude/structured-outputs
* OpenAI chat completions: https://developers.openai.com/api/reference/resources/chat
* Ollama OpenAI compatibility: https://docs.ollama.com/api/openai-compatibility

No network: respx intercepts httpx.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from agentkit import info

from quantlab.llm.anthropic import AnthropicModel
from quantlab.llm.openai_compat import OpenAICompatModel, parse_fallback
from quantlab.llm.port import ChatModel, Message, ModelError, ToolCall, ToolSpec

WEATHER = ToolSpec(
    name="get_weather",
    description="Get the current weather in a given location",
    input_schema={
        "type": "object",
        "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
        "required": ["location"],
    },
)
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OLLAMA_URL = "http://localhost:11434/v1/chat/completions"

# The documented example response with a tool_use block (handle-tool-calls page).
ANTHROPIC_TOOL_USE = {
    "id": "msg_01Aq9w938a90dw8q",
    "model": "configured-model",
    "type": "message",
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "role": "assistant",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "text", "text": "I'll check the current weather in San Francisco for you."},
        {
            "type": "tool_use",
            "id": "toolu_01A09q90qw90lq917835lq9",
            "name": "get_weather",
            "input": {"location": "San Francisco, CA", "unit": "celsius"},
        },
    ],
    "usage": {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_creation_input_tokens": 7,
        "cache_read_input_tokens": 3,
    },
}


def anthropic(**kw: object) -> AnthropicModel:
    return AnthropicModel(
        info("configured-model", provider="anthropic", local=False),
        api_key="sk-test-not-a-real-key",
        **kw,  # type: ignore[arg-type]
    )


def test_adapters_satisfy_the_port() -> None:
    assert isinstance(anthropic(), ChatModel)
    assert isinstance(OpenAICompatModel(info("m")), ChatModel)


@respx.mock
def test_anthropic_request_headers_tools_system_and_no_sampling_params() -> None:
    route = respx.post(ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=ANTHROPIC_TOOL_USE)
    )
    resp = anthropic().complete(
        [Message(role="system", content="Be exact."), Message(role="user", content="Weather?")],
        tools=[WEATHER],
        max_tokens=1024,
        temperature=0.0,
        seed=7,
    )
    req = route.calls.last.request
    assert req.headers["x-api-key"] == "sk-test-not-a-real-key"
    assert req.headers["anthropic-version"] == "2026-10-21"
    assert req.headers["content-type"] == "application/json"
    body = json.loads(req.content)
    assert body["model"] == "configured-model"
    assert body["max_tokens"] == 1024
    assert body["system"] == "Be exact."
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Weather?"}]}]
    assert body["tools"] == [
        {
            "name": "get_weather",
            "description": WEATHER.description,
            "input_schema": WEATHER.input_schema,
        }
    ]
    # API version 2026-10-21 rejects temperature/top_p/top_k; there is no seed parameter.
    assert not {"temperature", "top_p", "top_k", "seed", "tool_choice"} & set(body)

    assert resp.stop_reason == "tool_use"
    assert resp.raw_stop_reason == "tool_use"
    assert resp.text == "I'll check the current weather in San Francisco for you."
    assert resp.tool_calls == [
        ToolCall(
            id="toolu_01A09q90qw90lq917835lq9",
            name="get_weather",
            arguments={"location": "San Francisco, CA", "unit": "celsius"},
        )
    ]
    assert resp.usage.input_tokens == 110
    assert resp.usage.output_tokens == 50


def test_anthropic_older_pinned_version_still_sends_temperature() -> None:
    body = anthropic(api_version="2023-06-01").build_request(
        [Message(role="user", content="hi")],
        tools=None,
        response_schema=None,
        max_tokens=10,
        temperature=0.0,
    )
    assert body["temperature"] == 0.0


@respx.mock
def test_anthropic_tool_results_follow_in_one_user_message_and_blocks_replay_verbatim() -> None:
    route = respx.post(ANTHROPIC_URL).mock(
        side_effect=[
            httpx.Response(200, json=ANTHROPIC_TOOL_USE),
            httpx.Response(
                200,
                json={
                    "id": "msg_2",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "15 degrees."}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                },
            ),
        ]
    )
    model = anthropic()
    msgs = [Message(role="user", content="Weather?")]
    first = model.complete(msgs, tools=[WEATHER], max_tokens=100)
    msgs += [
        first.as_message(),
        Message(role="tool", tool_call_id=first.tool_calls[0].id, content="15 degrees"),
        Message(role="tool", tool_call_id="toolu_other", content="boom", is_error=True),
        Message(role="user", content="And tomorrow?"),
    ]
    second = model.complete(msgs, tools=[WEATHER], max_tokens=100)
    body = json.loads(route.calls.last.request.content)
    # the assistant content goes back unchanged, including the thinking block
    assert body["messages"][1] == {"role": "assistant", "content": ANTHROPIC_TOOL_USE["content"]}
    # all tool results in a single user message, results first, text after
    assert body["messages"][2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_01A09q90qw90lq917835lq9",
                "content": "15 degrees",
            },
            {
                "type": "tool_result",
                "tool_use_id": "toolu_other",
                "content": "boom",
                "is_error": True,
            },
            {"type": "text", "text": "And tomorrow?"},
        ],
    }
    assert len(body["messages"]) == 3
    assert second.text == "15 degrees."
    assert second.stop_reason == "end"


def test_anthropic_assistant_from_another_provider_is_rebuilt_from_internal_form() -> None:
    body = anthropic().build_request(
        [
            Message(role="user", content="q"),
            Message(
                role="assistant",
                content="checking",
                tool_calls=[ToolCall(id="c1", name="get_weather", arguments={"location": "X"})],
                provider="openai_compat",
                provider_blocks=[{"anything": 1}],
            ),
            Message(role="tool", tool_call_id="c1", content="ok"),
        ],
        tools=[WEATHER],
        response_schema=None,
        max_tokens=5,
        temperature=0.0,
    )
    assert body["messages"][1]["content"] == [
        {"type": "text", "text": "checking"},
        {"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"location": "X"}},
    ]


@respx.mock
def test_anthropic_structured_output_uses_output_config_format() -> None:
    route = respx.post(ANTHROPIC_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "m",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": '{"name": "John Smith"}'}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    resp = anthropic().complete(
        [Message(role="user", content="x")], response_schema=schema, max_tokens=50
    )
    body = json.loads(route.calls.last.request.content)
    assert body["output_config"] == {"format": {"type": "json_schema", "schema": schema}}
    assert json.loads(resp.text) == {"name": "John Smith"}


@pytest.mark.parametrize(
    ("raw", "mapped"),
    [
        ("end_turn", "end"),
        ("stop_sequence", "end"),
        ("max_tokens", "max_tokens"),
        ("model_context_window_exceeded", "max_tokens"),
        ("refusal", "refusal"),
        ("pause_turn", "other"),
        ("something_new", "other"),
    ],
)
@respx.mock
def test_anthropic_stop_reasons(raw: str, mapped: str) -> None:
    respx.post(ANTHROPIC_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "content": [],
                "stop_reason": raw,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        )
    )
    resp = anthropic().complete([Message(role="user", content="x")], max_tokens=5)
    assert resp.stop_reason == mapped
    assert resp.raw_stop_reason == raw


@respx.mock
def test_anthropic_error_is_typed_and_never_contains_the_key() -> None:
    respx.post(ANTHROPIC_URL).mock(
        return_value=httpx.Response(
            401,
            json={
                "type": "error",
                "error": {"type": "authentication_error", "message": "invalid x-api-key"},
                "request_id": "req_011CSHoEeqs5C35K2UUqR7Fy",
            },
        )
    )
    with pytest.raises(ModelError) as ei:
        anthropic().complete([Message(role="user", content="x")], max_tokens=5)
    e = ei.value
    assert e.kind == "authentication_error"
    assert e.status == 401
    assert not e.retryable
    assert e.request_id == "req_011CSHoEeqs5C35K2UUqR7Fy"
    assert "sk-test" not in str(e)
    assert "sk-test" not in repr(anthropic())


@respx.mock
def test_anthropic_overloaded_is_retried_then_succeeds_and_connection_errors_are_typed() -> None:
    ok = {"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn", "usage": {}}
    route = respx.post(ANTHROPIC_URL).mock(
        side_effect=[
            httpx.Response(
                529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}}
            ),
            httpx.Response(200, json=ok),
        ]
    )
    assert anthropic().complete([Message(role="user", content="x")], max_tokens=5).text == "hi"
    assert route.call_count == 2

    respx.post(ANTHROPIC_URL).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(ModelError) as ei:
        anthropic(max_retries=0).complete([Message(role="user", content="x")], max_tokens=5)
    assert ei.value.kind == "connection"
    assert ei.value.retryable


# --- OpenAI-compatible -----------------------------------------------------------------

OPENAI_TOOL_CALL = {
    "id": "chatcmpl-123",
    "object": "chat.completion",
    "model": "local-model",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Paris"}',
                        },
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 82, "completion_tokens": 17, "total_tokens": 99},
}


@respx.mock
def test_openai_compat_request_and_tool_call_translation() -> None:
    route = respx.post(OLLAMA_URL).mock(return_value=httpx.Response(200, json=OPENAI_TOOL_CALL))
    model = OpenAICompatModel(info("local-model"))
    resp = model.complete(
        [Message(role="system", content="sys"), Message(role="user", content="Weather in Paris?")],
        tools=[WEATHER],
        max_tokens=256,
        temperature=0.0,
        seed=3,
    )
    req = route.calls.last.request
    assert req.headers["authorization"].startswith("Bearer ")
    body = json.loads(req.content)
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Weather in Paris?"},
    ]
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": WEATHER.description,
                "parameters": WEATHER.input_schema,
            },
        }
    ]
    assert body["max_tokens"] == 256
    assert body["temperature"] == 0.0
    assert body["seed"] == 3
    assert "tool_choice" not in body  # not supported by Ollama's compatibility layer
    assert resp.stop_reason == "tool_use"
    assert resp.tool_calls == [
        ToolCall(id="call_abc123", name="get_weather", arguments={"location": "Paris"})
    ]
    assert (resp.usage.input_tokens, resp.usage.output_tokens) == (82, 17)

    # the follow-up carries the assistant tool call and a role=tool result
    body2 = model.build_request(
        [
            Message(role="user", content="Weather in Paris?"),
            resp.as_message(),
            Message(role="tool", tool_call_id="call_abc123", content="22C"),
        ],
        tools=[WEATHER],
        response_schema=None,
        max_tokens=10,
        temperature=0.0,
        seed=None,
    )
    assert body2["messages"][1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
            }
        ],
    }
    assert body2["messages"][2] == {"role": "tool", "tool_call_id": "call_abc123", "content": "22C"}
    assert "seed" not in body2


@respx.mock
def test_openai_compat_invalid_argument_json_is_flagged_not_raised() -> None:
    bad = json.loads(json.dumps(OPENAI_TOOL_CALL))
    bad["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"location": '
    respx.post(OLLAMA_URL).mock(return_value=httpx.Response(200, json=bad))
    resp = OpenAICompatModel(info("local-model")).complete(
        [Message(role="user", content="x")], tools=[WEATHER], max_tokens=5
    )
    assert resp.tool_calls[0].invalid == "arguments are not valid JSON"
    assert resp.tool_calls[0].arguments == {}


@respx.mock
def test_openai_compat_response_format_finish_reasons_and_errors() -> None:
    def reply(content: str, finish: str) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": content}, "finish_reason": finish}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    route = respx.post(OLLAMA_URL).mock(return_value=reply('{"a": 1}', "stop"))
    m = OpenAICompatModel(info("local-model"))
    assert (
        m.complete(
            [Message(role="user", content="x")], response_schema=schema, max_tokens=5
        ).stop_reason
        == "end"
    )
    assert json.loads(route.calls.last.request.content)["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": schema, "strict": True},
    }
    weak = OpenAICompatModel(info("local-model", supports_json_schema=False))
    weak.complete([Message(role="user", content="x")], response_schema=schema, max_tokens=5)
    assert json.loads(route.calls.last.request.content)["response_format"] == {
        "type": "json_object"
    }

    respx.post(OLLAMA_URL).mock(return_value=reply("cut", "length"))
    assert m.complete([Message(role="user", content="x")], max_tokens=5).stop_reason == "max_tokens"

    for payload, kind in (
        (
            {"error": {"message": "bad model", "type": "invalid_request_error", "code": None}},
            "invalid_request_error",
        ),
        ({"error": "model 'nope' not found"}, "api_error"),
    ):
        respx.post(OLLAMA_URL).mock(return_value=httpx.Response(404, json=payload))
        with pytest.raises(ModelError) as ei:
            m.complete([Message(role="user", content="x")], max_tokens=5)
        assert ei.value.kind == kind
        assert ei.value.status == 404


@respx.mock
def test_json_fallback_protocol_round_trip() -> None:
    """A model without native tool calling is asked for {tool, arguments}."""
    route = respx.post(OLLAMA_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"tool": "get_weather", "arguments": {"location": "Paris"}, "reply": ""}',
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )
    )
    model = OpenAICompatModel(info("weak", supports_tools=False, tool_protocol="json_fallback"))
    history = [
        Message(role="system", content="sys"),
        Message(role="user", content="Weather?"),
        Message(
            role="assistant",
            tool_calls=[ToolCall(id="fb_0", name="get_weather", arguments={"location": "Rome"})],
        ),
        Message(role="tool", tool_call_id="fb_0", name="get_weather", content='{"t": 20}'),
    ]
    resp = model.complete(history, tools=[WEATHER], max_tokens=64)
    body = json.loads(route.calls.last.request.content)
    assert "tools" not in body
    assert body["response_format"]["json_schema"]["schema"]["required"] == [
        "tool",
        "arguments",
        "reply",
    ]
    assert body["messages"][0]["role"] == "system"
    assert "get_weather" in body["messages"][0]["content"]
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert json.loads(body["messages"][2]["content"])["tool"] == "get_weather"
    assert "as data" in body["messages"][3]["content"]
    assert resp.stop_reason == "tool_use"
    assert resp.tool_calls[0].name == "get_weather"
    assert resp.tool_calls[0].arguments == {"location": "Paris"}


def test_parse_fallback_variants() -> None:
    tools = [WEATHER]
    assert parse_fallback(
        '{"tool": null, "arguments": {}, "reply": "hello"}', tools, call_id="x"
    ) == ("hello", [])
    assert parse_fallback("plain text answer", tools, call_id="x") == ("plain text answer", [])
    text, calls = parse_fallback(
        '```json\n{"tool": "get_weather", "arguments": [], "reply": ""}\n```', tools, call_id="x"
    )
    assert text == ""
    assert calls[0].invalid == "arguments is not a JSON object"
    _, calls = parse_fallback(
        '{"tool": "unknown_tool", "arguments": {}, "reply": ""}', tools, call_id="x"
    )
    assert calls[0].name == "unknown_tool"
    assert calls[0].invalid is None


# ------------------------------------------------- caching, effort and cost (2026-12-10)
# Checked against the Claude API reference of 2026-11-03: Claude Opus 5.5 defaults to
# effort "medium" (output_config.effort); top-level cache_control enables automatic
# prompt caching; usage reports cache_creation_input_tokens / cache_read_input_tokens.


@respx.mock
def test_anthropic_caches_the_prompt_and_sends_effort_with_a_schema() -> None:
    route = respx.post(ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=ANTHROPIC_TOOL_USE)
    )
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    anthropic(effort="high").complete(
        [Message(role="user", content="x")], tools=[WEATHER], response_schema=schema, max_tokens=64
    )
    body = json.loads(route.calls.last.request.content)
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["output_config"] == {
        "format": {"type": "json_schema", "schema": schema},
        "effort": "high",
    }
    anthropic(cache=False).complete([Message(role="user", content="x")], max_tokens=64)
    plain = json.loads(route.calls.last.request.content)
    assert "cache_control" not in plain
    assert "output_config" not in plain  # no effort, no schema: nothing sent


@respx.mock
def test_cache_tokens_are_counted_and_priced_apart() -> None:
    respx.post(ANTHROPIC_URL).mock(return_value=httpx.Response(200, json=ANTHROPIC_TOOL_USE))
    model = AnthropicModel(
        info(
            "configured-model",
            provider="anthropic",
            local=False,
            cost_per_input_token=4e-6,
            cost_per_output_token=20e-6,
        ),
        api_key="sk-test-not-a-real-key",
    )
    usage = model.complete([Message(role="user", content="x")], max_tokens=64).usage
    assert (usage.input_tokens, usage.cache_write_tokens, usage.cache_read_tokens) == (110, 7, 3)
    # 100 plain input tokens at $4/M, 7 written at 1.25x, 3 read at 0.1x, 50 output at $20/M.
    expected = (100 * 4 + 7 * 4 * 1.25 + 3 * 4 * 0.10 + 50 * 20) / 1e6
    assert model.info.cost(usage) == pytest.approx(expected, rel=1e-12)


def test_the_key_can_come_from_dotenv_and_never_reaches_the_settings(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path

    from quantlab.agent.settings import AgentSettings, build_models

    home = Path(str(tmp_path))
    monkeypatch.chdir(home)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    (home / ".env").write_text("ANTHROPIC_API_KEY=sk-test-from-dotenv\n")
    settings = AgentSettings(
        anthropic_model="m-big",
        anthropic_input_usd_per_mtok=4.0,
        anthropic_output_usd_per_mtok=20.0,
        _env_file=None,  # type: ignore[call-arg]
    )
    setup = build_models(settings)
    model = setup.models["m-big"]
    assert model._key == "sk-test-from-dotenv"
    assert "sk-test" not in repr(model)
    assert "sk-test" not in repr(settings)
    assert model._effort == "high"
    # An explicit environment mapping is used as given: no fallback to the file.
    assert "m-big" not in build_models(settings, env={}).models


@respx.mock
def test_openai_compat_sends_reasoning_effort_on_every_call_when_set() -> None:
    reply = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    route = respx.post(OLLAMA_URL).mock(return_value=httpx.Response(200, json=reply))
    model = OpenAICompatModel(info("m"), reasoning_effort="low")
    for _ in range(2):
        model.complete([Message(role="user", content="x")], tools=[WEATHER], max_tokens=10)
        assert json.loads(route.calls.last.request.content)["reasoning_effort"] == "low"
    OpenAICompatModel(info("m")).complete([Message(role="user", content="x")], max_tokens=10)
    assert "reasoning_effort" not in json.loads(route.calls.last.request.content)
