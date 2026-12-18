# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""A local model with a fallback: ask the first server, move to the next only when the
first cannot answer (down, timed out, server error), never on a request it refused."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agentkit import info

from quantlab.agent.settings import AgentSettings, build_models
from quantlab.llm.failover import FailoverModel
from quantlab.llm.port import Message, ModelError, ModelInfo, ModelResponse

MSGS = [Message(role="user", content="hi")]


class Backend:
    def __init__(self, name: str, errors: list[ModelError] | None = None, **kw: Any) -> None:
        self.info: ModelInfo = info(name, **kw)
        self.errors = list(errors or [])
        self.calls = 0

    def complete(self, messages: list[Message], **kw: Any) -> ModelResponse:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return ModelResponse(text=f"from {self.info.name}", model=None)


def down() -> ModelError:
    return ModelError("connection refused", kind="connection")


def test_first_server_answers_when_up() -> None:
    fast, slow = Backend("qwen4"), Backend("qwen4:35b")
    m = FailoverModel([fast, slow])
    assert m.complete(MSGS, max_tokens=10).text == "from qwen4"
    assert m.answered_by == "qwen4"
    assert slow.calls == 0
    # The router knows it by the first server's name.
    assert m.info.name == "qwen4"


@pytest.mark.parametrize(
    "err",
    [
        ModelError("refused", kind="connection"),
        ModelError("slow", kind="timeout", retryable=True),
        ModelError("HTTP 503", kind="api_error", status=503, retryable=True),
    ],
)
def test_escalates_when_the_first_cannot_answer(err: ModelError) -> None:
    fast, slow = Backend("qwen4", [err]), Backend("qwen4:35b")
    m = FailoverModel([fast, slow])
    resp = m.complete(MSGS, max_tokens=10)
    assert resp.text == "from qwen4:35b"
    assert resp.model == "qwen4:35b"
    assert m.answered_by == "qwen4:35b"


def test_stays_on_the_fallback_for_the_rest_of_its_life() -> None:
    # One conversation should not switch back and forth between two models.
    fast, slow = Backend("qwen4", [down()]), Backend("qwen4:35b")
    m = FailoverModel([fast, slow])
    m.complete(MSGS, max_tokens=10)
    m.complete(MSGS, max_tokens=10)
    assert fast.calls == 1
    assert slow.calls == 2


def test_a_refused_request_is_not_retried_elsewhere() -> None:
    bad = ModelError("bad schema", kind="invalid_request_error", status=400)
    fast, slow = Backend("qwen4", [bad]), Backend("qwen4:35b")
    with pytest.raises(ModelError, match="bad schema"):
        FailoverModel([fast, slow]).complete(MSGS, max_tokens=10)
    assert slow.calls == 0


def test_all_down_raises_the_last_error() -> None:
    fast = Backend("qwen4", [down()])
    slow = Backend("qwen4:35b", [ModelError("also down", kind="connection")])
    m = FailoverModel([fast, slow])
    with pytest.raises(ModelError, match="also down"):
        m.complete(MSGS, max_tokens=10)
    assert m.answered_by == "qwen4:35b"


def test_local_only_when_every_server_is_local() -> None:
    assert FailoverModel([Backend("a"), Backend("b")]).info.local
    assert not FailoverModel([Backend("a"), Backend("b", local=False)]).info.local


def test_settings_build_the_fallback_behind_the_local_model() -> None:
    s = AgentSettings(  # type: ignore[call-arg]
        _env_file=None,
        local_model="qwen4",
        local_base_url="http://turing.local:8001/v1",
        local_fallback_model="qwen4:35b-a3b-q4_K_M",
        local_fallback_base_url="http://turing.local:11434/v1",
        local_trusted_hosts=["turing.local"],
    )
    setup = build_models(s, env={})
    m = setup.models["qwen4"]
    assert isinstance(m, FailoverModel)
    assert m.info.local
    assert [b.info.name for b in m.backends] == ["qwen4", "qwen4:35b-a3b-q4_K_M"]
    assert "qwen4:35b-a3b-q4_K_M" not in setup.models  # not a second router entry


def test_an_untrusted_fallback_host_makes_the_model_hosted() -> None:
    s = AgentSettings(  # type: ignore[call-arg]
        _env_file=None,
        local_model="qwen4",
        local_base_url="http://localhost:8001/v1",
        local_fallback_model="other",
        local_fallback_base_url="https://api.example.com/v1",
    )
    setup = build_models(s, env={})
    assert setup.models["qwen4"].info.local is False
    assert any("fallback" in n and "treated as hosted" in n for n in setup.notes)


def test_no_fallback_configured_keeps_the_plain_model() -> None:
    s = AgentSettings(_env_file=None, local_model="qwen4")  # type: ignore[call-arg]
    assert not isinstance(build_models(s, env={}).models["qwen4"], FailoverModel)


def test_each_call_records_the_server_that_answered(tmp_path: Path) -> None:
    from agentkit import make_agent

    from quantlab.llm.fake import ScriptedModel
    from quantlab.llm.routing import Router

    fast = ScriptedModel([down()], info=info("qwen4"))
    slow = ScriptedModel(default="Hello.", info=info("qwen4:35b"))
    m = FailoverModel([fast, slow])
    agent, _, _ = make_agent(tmp_path, [], router=Router({"qwen4": m}))
    agent.turn("hello")
    calls = agent.store.model_calls()
    assert calls
    assert {c["model"] for c in calls} == {"qwen4:35b"}
