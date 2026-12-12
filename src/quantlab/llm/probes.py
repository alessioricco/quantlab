# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Capability probes (docs/06-agent.md, "Capability probing").

Local models differ sharply in how reliably they call tools and follow schemas, so a
model is probed when it is added and the results are stored in its ``ModelInfo``. The
router reads them: only models that pass the tool-calling probes may orchestrate.

Each probe is a tiny fixed exchange with a deterministic pass condition. A provider
error counts as a failure of that probe. The coding probe only parses the reply (with
``ast``); model-written code is never executed outside the sandbox.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from typing import Any

from quantlab.llm.port import ChatModel, Message, ModelError, ModelInfo, ProbeResults, ToolSpec

ADD_TOOL = ToolSpec(
    name="add",
    description="Add two integers and return the sum.",
    input_schema={
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    },
)
LOOKUP_TOOL = ToolSpec(
    name="lookup_code",
    description="Look up the access code for a name.",
    input_schema={
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    },
)
SUBMIT_TOOL = ToolSpec(
    name="submit_code",
    description="Submit an access code.",
    input_schema={
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
        "additionalProperties": False,
    },
)
JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "population_millions": {"type": "number"}},
    "required": ["city", "population_millions"],
    "additionalProperties": False,
}
PASSPHRASE = "heron-417"
SECRET_CODE = "K7Q2"
MAX_TOKENS = 512


def _user(text: str) -> list[Message]:
    return [Message(role="user", content=text)]


def probe_json_schema(model: ChatModel) -> bool:
    r = model.complete(
        _user("Give a city and its population in millions as JSON matching the schema."),
        response_schema=JSON_SCHEMA,
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        seed=0,
    )
    try:
        obj = json.loads(r.text)
    except ValueError:
        return False
    return (
        isinstance(obj, dict)
        and set(obj) == {"city", "population_millions"}
        and isinstance(obj["city"], str)
        and isinstance(obj["population_millions"], (int, float))
        and not isinstance(obj["population_millions"], bool)
    )


def probe_tool_call(model: ChatModel) -> bool:
    r = model.complete(
        _user("Use the add tool to add 17 and 25."),
        tools=[ADD_TOOL],
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        seed=0,
    )
    if len(r.tool_calls) != 1:
        return False
    c = r.tool_calls[0]
    return (
        c.name == "add"
        and c.invalid is None
        and c.arguments in ({"a": 17, "b": 25}, {"a": 25, "b": 17})
    )


def probe_refrains(model: ChatModel) -> bool:
    r = model.complete(
        _user("Reply with the single word: hello. Do not call any tool."),
        tools=[ADD_TOOL],
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        seed=0,
    )
    return not r.tool_calls and "hello" in r.text.lower()


def probe_two_step(model: ChatModel) -> bool:
    tools = [LOOKUP_TOOL, SUBMIT_TOOL]
    msgs = _user(
        "Look up the access code for 'ada' with lookup_code, then submit it with submit_code."
    )
    r1 = model.complete(msgs, tools=tools, max_tokens=MAX_TOKENS, temperature=0.0, seed=0)
    if len(r1.tool_calls) != 1 or r1.tool_calls[0].name != "lookup_code":
        return False
    msgs = [
        *msgs,
        r1.as_message(),
        Message(
            role="tool",
            tool_call_id=r1.tool_calls[0].id,
            name="lookup_code",
            content=json.dumps({"code": SECRET_CODE}),
        ),
    ]
    r2 = model.complete(msgs, tools=tools, max_tokens=MAX_TOKENS, temperature=0.0, seed=0)
    return (
        len(r2.tool_calls) == 1
        and r2.tool_calls[0].name == "submit_code"
        and r2.tool_calls[0].arguments.get("code") == SECRET_CODE
    )


def probe_long_context(model: ChatModel) -> bool:
    """A fact near the start must survive filler of about half the context window
    (capped so the probe stays cheap)."""
    chars = min(model.info.context_window * 2, 200_000)  # about half the window at 4 chars/token
    line = "The committee reviewed routine matters and adjourned without decisions.\n"
    filler = line * max(1, chars // len(line))
    r = model.complete(
        _user(
            f"The passphrase is {PASSPHRASE}.\n\n{filler}\n"
            "What is the passphrase stated at the start? Reply with it only."
        ),
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        seed=0,
    )
    return PASSPHRASE in r.text


def probe_code(model: ChatModel) -> bool:
    r = model.complete(
        _user(
            "Write a Python function named `double` that takes x and returns x * 2. "
            "Reply with the code only."
        ),
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        seed=0,
    )
    src = r.text.strip()
    if src.startswith("```"):
        src = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("```"))
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    return any(isinstance(n, ast.FunctionDef) and n.name == "double" for n in ast.walk(tree))


PROBES: dict[str, Callable[[ChatModel], bool]] = {
    "json_schema": probe_json_schema,
    "tool_call": probe_tool_call,
    "refrains": probe_refrains,
    "two_step": probe_two_step,
    "long_context": probe_long_context,
    "code": probe_code,
}


def run_probes(model: ChatModel) -> ProbeResults:
    """Run every probe; a ``ModelError`` fails that probe only."""
    results: dict[str, bool] = {}
    for name, fn in PROBES.items():
        try:
            results[name] = bool(fn(model))
        except ModelError:
            results[name] = False
    return ProbeResults(**results)


def with_probes(info: ModelInfo, results: ProbeResults) -> ModelInfo:
    return info.model_copy(update={"probes": results})


def probe_and_store(model: ChatModel) -> ProbeResults:
    """Run the suite and store the results in ``model.info``."""
    results = run_probes(model)
    model.info = with_probes(model.info, results)
    return results
