# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Contract: the published tool list, its schemas, the snapshot, and the read tools.

Regenerate the snapshot deliberately, after reviewing the interface change::

    QUANTLAB_UPDATE_MCP_SNAPSHOT=1 uv run pytest tests/mcp/test_mcp_contract.py -k snapshot
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import pytest_socket
from mcp.shared.exceptions import MCPError
from pydantic import BaseModel

from conftest import McpEnv, call
from mcp import Client
from quantlab.mcp_server.results import OUTPUT_SCHEMA, UNTRUSTED_FIELDS, UNTRUSTED_META_KEY
from quantlab.mcp_server.server import published_tools
from quantlab.tools.core import build_registry
from quantlab.tools.registry import Tool

SNAPSHOT = Path(__file__).with_name("tool_schemas.snapshot.json")
JOB_TOOLS = {"job_get", "job_list", "job_cancel"}
BANNED_INPUTS = ("path", "file", "filename", "dir", "sql", "query", "url", "uri", "command", "cmd")


def _dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(by_alias=True, exclude_none=True, mode="json")


async def _published(c: Client) -> dict[str, Any]:
    return {
        "tools": [_dump(t) for t in (await c.list_tools()).tools],
        "resource_templates": [
            _dump(t) for t in (await c.list_resource_templates()).resource_templates
        ],
        "prompts": [_dump(p) for p in (await c.list_prompts()).prompts],
    }


def _property_names(schema: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(schema, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            names.update(props)
        for value in schema.values():
            names |= _property_names(value)
    elif isinstance(schema, list):
        for value in schema:
            names |= _property_names(value)
    return names


def test_network_sockets_stay_blocked_in_this_directory() -> None:
    with pytest.raises(pytest_socket.SocketBlockedError), pytest.warns(UserWarning, match="socket"):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)


def test_tool_list_is_the_registry_plus_job_tools_with_valid_closed_schemas(env: McpEnv) -> None:
    published = env.run(_published)
    tools = published["tools"]
    names = [t["name"] for t in tools]
    registry_names = [s["name"] for s in env.registry.schemas(mcp_only=True)]
    assert names == sorted(names)  # deterministic order, as the specification asks
    assert set(names) == set(registry_names) | JOB_TOOLS
    assert published["tools"] == [_dump(t) for t in published_tools(env.registry)]

    costs = {s["name"]: s["cost"] for s in env.registry.schemas(mcp_only=True)}
    effects = {s["name"]: s["side_effect"] for s in env.registry.schemas(mcp_only=True)}
    for tool in tools:
        schema = tool["inputSchema"]
        jsonschema.Draft202012Validator.check_schema(schema)
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert len(tool["description"]) > 30
        assert tool["outputSchema"] == OUTPUT_SCHEMA
        meta = tool["_meta"]
        assert meta[UNTRUSTED_META_KEY] == list(UNTRUSTED_FIELDS.get(tool["name"], ()))
        if tool["name"] in costs:
            assert meta["quantlab/cost"] == costs[tool["name"]]
            assert meta["quantlab/side_effect"] == effects[tool["name"]]
            assert ("job_id" in tool["description"]) is (costs[tool["name"]] == "job")
        assert tool["annotations"]["readOnlyHint"] is (meta["quantlab/side_effect"] == "read")
    job_tools = {n for n, c in costs.items() if c == "job"}
    assert job_tools >= {"experiment_run_backtest", "experiment_run_variant", "hypothesis_evaluate"}


def test_no_tool_accepts_paths_shell_sql_or_urls(env: McpEnv) -> None:
    for tool in env.run(_published)["tools"]:
        names = {n.lower() for n in _property_names(tool["inputSchema"])}
        for banned in BANNED_INPUTS:
            offenders = {n for n in names if banned in n.split("_")}
            if tool["name"] == "knowledge_ingest":
                # The one documented exception: a URL checked against the source allow-list
                # before any request (tests/knowledge cover the refusals).
                offenders -= {"url"}
            if tool["name"] == "knowledge_search":
                offenders -= {"query"}  # a full-text search phrase, escaped before use; not SQL
            assert not offenders, f"{tool['name']} accepts {offenders}"
        text = json.dumps(tool["inputSchema"]).lower()
        assert '"format": "uri"' not in text
        assert '"format": "path"' not in text
        assert '"format": "file-path"' not in text


def test_the_list_does_not_vary_by_client_or_protocol_era(env: McpEnv) -> None:
    first = env.run(_published, client="client-a")
    second = env.run(_published, client="client-b", sync_jobs=True)
    legacy = env.run(_published, client="old-client", mode="legacy")
    assert first == second == legacy


def test_published_interface_matches_the_checked_in_snapshot(env: McpEnv) -> None:
    published = env.run(_published)
    rendered = json.dumps(published, indent=1, sort_keys=True) + "\n"
    if os.environ.get("QUANTLAB_UPDATE_MCP_SNAPSHOT") == "1":
        SNAPSHOT.write_text(rendered)
    assert SNAPSHOT.exists(), "no snapshot: see this module's docstring to create it"
    assert json.loads(SNAPSHOT.read_text()) == published, (
        "the published MCP interface changed; if that is intended, regenerate the snapshot "
        "(see this module's docstring) and review the diff"
    )


def test_protocol_revision_and_server_identity(env: McpEnv) -> None:
    async def scenario(c: Client) -> tuple[str, str | None, bool]:
        caps = c.server_capabilities
        has_all = bool(caps.tools and caps.resources and caps.prompts) and caps.logging is None
        return c.protocol_version, c.server_info.name if c.server_info else None, has_all

    assert env.run(scenario) == ("2026-07-28", "quantlab", True)
    assert env.run(scenario, mode="legacy") == ("2025-11-25", "quantlab", True)


def test_unknown_and_unexposed_tools_are_protocol_errors(env: McpEnv) -> None:
    hidden = build_registry()
    hidden.register(
        Tool(
            "internal_only",
            "A tool the registry does not mark for MCP; it must not be reachable from here.",
            env.registry.get("data_list").input_model,
            lambda ctx, a, who: {"reached": True},
            "read",
            mcp=False,
        )
    )

    async def scenario(c: Client) -> list[str]:
        assert "internal_only" not in [t.name for t in (await c.list_tools()).tools]
        messages = []
        for name in ("internal_only", "no_such_tool"):
            with pytest.raises(MCPError) as err:
                await c.call_tool(name, {})
            assert err.value.code == -32602
            messages.append(err.value.message)
        return messages

    assert env.run(scenario, registry=hidden) == [
        "unknown tool: internal_only",
        "unknown tool: no_such_tool",
    ]


def test_every_read_tool_answers_on_a_seeded_database(env: McpEnv) -> None:
    # Seed through the tool layer: a registered hypothesis, one run, one finished job.
    reg, ctx = env.registry, env.ctx
    hid = reg.call(ctx, "hypothesis_draft", {"spec": env.spec()})["hypothesis_id"]
    assert reg.call(ctx, "hypothesis_register", {"hypothesis_id": hid, "confirm": True})["ok"]
    run = reg.call(ctx, "experiment_run_backtest", {"spec": env.backtest(), "family": "seed"})
    arguments: dict[str, dict[str, Any]] = {
        "data_list": {},
        "data_card": {"dataset": env.dataset},
        "hypothesis_validate": {"spec": env.spec()},
        "hypothesis_list": {},
        "hypothesis_get": {"hypothesis_id": hid},
        "family_summary": {"family": "seed", "synthetic": True},
        "run_get": {"trial_id": run["trial_id"]},
        "report_render": {"hypothesis_id": hid},
        "forecast_track_record": {"hypothesis_id": hid},
        "system_status": {},
        "job_get": {"job_id": 1},
        "job_list": {},
        "knowledge_search": {"query": "momentum"},
        "knowledge_get_card": {"card_id": "SC-0010"},
        "hypothesis_draft_from_card": {"card_id": "SC-0010", "dataset": env.dataset},
        "simulate_family_overfitting": {"family": "seed", "synthetic": True},
        "simulate_overfitting": {"n_trials": 10, "n_obs": 250, "n_paths": 200},
    }

    async def scenario(c: Client) -> dict[str, dict[str, Any]]:
        queued = await call(c, "experiment_run_backtest", spec=env.backtest(seed=5), family="seed")
        assert queued["job_id"] == 1
        env.work()
        read_tools = {
            t.name: t.input_schema
            for t in (await c.list_tools()).tools
            if t.annotations is not None and t.annotations.read_only_hint
        }
        assert set(arguments) <= set(read_tools)
        for name, schema in read_tools.items():
            # A read tool added later is called bare; one that needs arguments must be
            # given them in the table above.
            assert name in arguments or not schema.get("required"), f"add arguments for {name}"
        return {name: await call(c, name, **arguments.get(name, {})) for name in read_tools}

    before = len(env.trials(baselines=True))
    results = env.run(scenario)
    # Only the queued backtest is a new trial: read tools record nothing. (The power
    # estimate can record a baseline run, so it is published as write-record, not read.)
    new_rows = env.trials(baselines=True)[before:]
    assert sorted(r["kind"] for r in new_rows) == ["backtest"]
    validator = jsonschema.Draft202012Validator(OUTPUT_SCHEMA)
    for name, body in results.items():
        assert body["ok"] is True, (name, body)
        validator.validate(body)
        assert body["summary"].startswith(f"{name}: ")
        assert body["untrusted_text"] == [
            p for p in UNTRUSTED_FIELDS.get(name, ()) if p.split(".")[0].removesuffix("[]") in body
        ]
        json.dumps(body, allow_nan=False)  # strictly JSON: no NaN or Infinity on the wire
    assert results["data_list"]["datasets"][0]["dataset"] == env.dataset
    assert results["hypothesis_get"]["untrusted_text"] == ["title", "spec"]
    assert results["report_render"]["untrusted_text"] == ["report_markdown"]
    assert results["run_get"]["trial_id"] == run["trial_id"]
    assert results["job_get"]["status"] == "done"
    assert results["system_status"]["pending_holdout_requests"] == 0


def test_results_carry_a_summary_block_and_a_json_copy(env: McpEnv) -> None:
    async def scenario(c: Client) -> None:
        ok = await c.call_tool("data_list", {})
        assert ok.is_error is False
        texts = [block.text for block in ok.content if block.type == "text"]
        assert texts[0] == "data_list: 1 datasets"
        assert json.loads(texts[1]) == ok.structured_content

        bad = await c.call_tool("hypothesis_get", {"hypothesis_id": "H-0", "path": "/etc/passwd"})
        assert bad.is_error is True
        body = bad.structured_content
        assert body["error"] == "invalid_arguments"
        assert body["summary"] == "hypothesis_get failed: invalid_arguments"
        assert body["untrusted_text"] == ["problems"]

        missing = await c.call_tool("hypothesis_get", {"hypothesis_id": "H-0"})
        assert missing.structured_content["error"] == "not_found"
        assert missing.structured_content["untrusted_text"] == ["message"]

    env.run(scenario)
