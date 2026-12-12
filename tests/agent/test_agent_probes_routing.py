# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Capability probes against a fake that fails each probe in turn, and the routing
consequences, including private mode (docs/09-testing.md, "Model adapters")."""

from __future__ import annotations

import json
from typing import Any

import pytest
from agentkit import info

from quantlab.agent.settings import AgentSettings, build_models, build_router
from quantlab.llm.fake import ScriptedModel
from quantlab.llm.port import (
    Message,
    ModelError,
    ModelInfo,
    ModelResponse,
    ProbeResults,
    ToolCall,
    ToolSpec,
)
from quantlab.llm.probes import PASSPHRASE, PROBES, SECRET_CODE, probe_and_store, run_probes
from quantlab.llm.routing import TASKS, NoModelAvailable, Router


class ProbeFake:
    """Answers every probe correctly except those named in ``fail``."""

    def __init__(self, fail: set[str] = frozenset(), *, info_: ModelInfo | None = None) -> None:  # type: ignore[assignment]
        self.info = info_ or info("probe-fake")
        self.fail = set(fail)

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
        first = messages[0].content
        names = [t.name for t in tools or []]
        if response_schema is not None:
            if "json_schema" in self.fail:
                return ModelResponse(text="Sure! Paris has about 2 million people.")
            return ModelResponse(text=json.dumps({"city": "Paris", "population_millions": 2.1}))
        if names == ["add"] and "Use the add tool" in first:
            if "tool_call" in self.fail:
                return ModelResponse(text="The answer is 42.")
            return ModelResponse(
                tool_calls=[ToolCall(id="c", name="add", arguments={"a": 17, "b": 25})]
            )
        if names == ["add"]:
            if "refrains" in self.fail:
                return ModelResponse(
                    tool_calls=[ToolCall(id="c", name="add", arguments={"a": 1, "b": 1})]
                )
            return ModelResponse(text="hello")
        if "lookup_code" in names:
            if len(messages) == 1:
                return ModelResponse(
                    tool_calls=[ToolCall(id="c1", name="lookup_code", arguments={"name": "ada"})]
                )
            code = "WRONG" if "two_step" in self.fail else json.loads(messages[-1].content)["code"]
            return ModelResponse(
                tool_calls=[ToolCall(id="c2", name="submit_code", arguments={"code": code})]
            )
        if "passphrase" in first:
            return ModelResponse(text="I don't know" if "long_context" in self.fail else PASSPHRASE)
        if "double" in first:
            if "code" in self.fail:
                return ModelResponse(text="def double(x) return x * 2")
            return ModelResponse(text="```python\ndef double(x):\n    return x * 2\n```")
        raise ModelError("unexpected probe", kind="test")


def test_all_probes_pass_on_a_capable_model_and_results_are_stored_in_model_info() -> None:
    m = ProbeFake()
    results = probe_and_store(m)
    assert results == ProbeResults(
        json_schema=True, tool_call=True, refrains=True, two_step=True, long_context=True, code=True
    )
    assert m.info.probes == results
    assert m.info.probes.ran
    assert SECRET_CODE
    assert set(PROBES) == set(ProbeResults.model_fields)


@pytest.mark.parametrize("probe", sorted(PROBES))
def test_each_failed_probe_has_its_routing_consequence(probe: str) -> None:
    m = ProbeFake({probe})
    results = probe_and_store(m)
    assert results.failed() == [probe]
    router = Router({"probe-fake": m})
    tool_probes = {"tool_call", "refrains", "two_step"}
    assert router.available("orchestration") is (probe not in tool_probes)
    structured = probe != "json_schema"
    for task in ("review", "sceptic_review", "extraction"):
        assert router.available(task) is structured  # type: ignore[arg-type]
    assert router.available("summarisation")
    assert router.available("code") is (probe != "code")
    if probe in tool_probes:
        with pytest.raises(NoModelAvailable) as ei:
            router.pick("orchestration")
        assert "failed tool-calling probes" in str(ei.value)
        assert probe in str(ei.value)


def test_a_provider_error_fails_that_probe_only() -> None:
    m = ScriptedModel([ModelError("down", kind="connection")], default="hello", info=info("x"))
    r = run_probes(m)
    assert r.json_schema is False
    assert r.refrains is True
    assert r.tool_call is False


def test_private_mode_removes_every_hosted_model() -> None:
    hosted = ScriptedModel(info=info("hosted", local=False))
    local = ScriptedModel(info=info("local"))
    open_router = Router({"hosted": hosted, "local": local})
    assert open_router.pick("orchestration").info.name == "hosted"
    private = Router({"hosted": hosted, "local": local}, private=True)
    for task in TASKS:
        assert [m.info.name for m in private.candidates(task)] == ["local"]

    only_hosted = Router({"hosted": hosted}, private=True)
    with pytest.raises(NoModelAvailable) as ei:
        only_hosted.pick("orchestration")
    assert ei.value.private
    assert "private mode" in ei.value.explain()
    assert "hosted: hosted, removed by private mode" in ei.value.explain()


def test_private_mode_with_a_local_model_that_cannot_orchestrate_says_why() -> None:
    weak = ScriptedModel(info=info("tiny", supports_tools=False, tool_protocol="none"))
    router = Router(
        {"hosted": ScriptedModel(info=info("hosted", local=False)), "tiny": weak}, private=True
    )
    with pytest.raises(NoModelAvailable) as ei:
        router.pick("orchestration")
    text = ei.value.explain()
    assert "tiny: does not support tool calling" in text
    assert "removed by private mode" in text
    assert router.pick("summarisation").info.name == "tiny"  # still usable for plain text


def test_sceptic_prefers_a_different_model_and_falls_back_to_the_same() -> None:
    a, b = ScriptedModel(info=info("a")), ScriptedModel(info=info("b"))
    router = Router({"a": a, "b": b})
    assert router.pick("orchestration").info.name == "a"
    assert router.pick("sceptic_review", avoid="a").info.name == "b"
    assert Router({"a": a}).pick("sceptic_review", avoid="a").info.name == "a"


def test_routing_table_override_and_unknown_names() -> None:
    a, b = ScriptedModel(info=info("a")), ScriptedModel(info=info("b"))
    router = Router({"a": a, "b": b}, {"orchestration": ["b", "missing"]})
    assert router.pick("orchestration").info.name == "b"
    assert "missing: not configured" in router.describe()["tasks"]["orchestration"]["excluded"]  # type: ignore[index]
    with pytest.raises(ValueError, match="unknown task type"):
        Router({"a": a}, {"planning": ["a"]})


def test_fallback_protocol_is_reported_in_describe() -> None:
    m = ScriptedModel(info=info("fb", supports_tools=False, tool_protocol="json_fallback"))
    d = Router({"fb": m}).describe()
    assert "slower and less reliable" in d["models"]["fb"]["note"]  # type: ignore[index]


def test_build_models_from_settings_without_any_key_or_model() -> None:
    s = AgentSettings(_env_file=None)  # type: ignore[call-arg]
    assert build_models(s, env={}).models == {}
    router, _ = build_router(s, private=False, env={})
    with pytest.raises(NoModelAvailable, match="no model is configured"):
        router.pick("orchestration")


def test_build_models_requires_prices_for_hosted_and_treats_remote_local_url_as_hosted() -> None:
    s = AgentSettings(_env_file=None, anthropic_model="some-model")  # type: ignore[call-arg]
    assert "ANTHROPIC_API_KEY is not set" in build_models(s, env={}).notes[0]
    setup = build_models(s, env={"ANTHROPIC_API_KEY": "sk-secret-zzz"})
    assert setup.models == {}
    assert "USD_PER_MTOK" in setup.notes[0]

    s = AgentSettings(  # type: ignore[call-arg]
        _env_file=None,
        anthropic_model="some-model",
        anthropic_input_usd_per_mtok=4.0,
        anthropic_output_usd_per_mtok=20.0,
        local_model="llama",
        local_small_model="remote-llama",
    )
    setup = build_models(s, env={"ANTHROPIC_API_KEY": "sk-secret-zzz"})
    assert setup.models["some-model"].info.cost_per_input_token == pytest.approx(4e-6)
    assert not setup.models["some-model"].info.local
    assert setup.models["llama"].info.local
    assert "zzz" not in repr(setup.models["some-model"])
    assert "zzz" not in repr(s.model_dump())

    remote = AgentSettings(
        _env_file=None, local_model="m", local_base_url="https://api.example.com/v1"
    )  # type: ignore[call-arg]
    setup = build_models(remote, env={})
    assert setup.models["m"].info.local is False
    assert "treated as hosted" in setup.notes[0]
    router, _ = build_router(remote, private=True, env={})
    assert not router.available("orchestration")
