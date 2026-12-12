# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Compatibility smoke test (``make test-live``): the SDK's own client against the real
server command, over stdio and over streamable HTTP on a loopback port.

Needs subprocesses and, for HTTP, permission to bind and connect on 127.0.0.1.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import anyio
import httpx2
import mcp_types as types
import pytest
from mcp.client.streamable_http import streamable_http_client

from mcp import Client, StdioServerParameters

SNAPSHOT = json.loads(
    (Path(__file__).resolve().parents[1] / "mcp" / "tool_schemas.snapshot.json").read_text()
)

TOKEN = "live-test-token-0123456789abcdef"
INFO = types.Implementation(name="live-smoke", version="0")


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    return {**os.environ, "QUANTLAB_HOME": str(tmp_path / "home"), **extra}


async def _exercise(client: Client) -> dict[str, Any]:
    tools = [t.name for t in (await client.list_tools()).tools]
    status = await client.call_tool("system_status", {})
    templates = (await client.list_resource_templates()).resource_templates
    prompt = await client.get_prompt("test_idea", {"idea": "smoke"})
    return {
        "protocol": client.protocol_version,
        "server": client.server_info.name if client.server_info else None,
        "tools": tools,
        "status": status.structured_content,
        "templates": len(templates),
        "prompt_messages": len(prompt.messages),
    }


def _check(seen: dict[str, Any]) -> None:
    print(
        f"protocol={seen['protocol']} server={seen['server']} tools={len(seen['tools'])} "
        f"templates={seen['templates']} status={seen['status']['summary']}"
    )
    assert seen["protocol"] == "2026-07-28"
    assert seen["server"] == "quantlab"
    assert {"data_list", "hypothesis_register", "holdout_request", "job_get"} <= set(seen["tools"])
    assert seen["status"]["ok"] is True
    assert seen["templates"] == len(SNAPSHOT["resource_templates"])
    assert seen["prompt_messages"] == 1


def test_sdk_client_over_stdio(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "quantlab.entrypoints.mcp_cli"],
        env=_env(tmp_path),
    )

    async def main() -> dict[str, Any]:
        async with Client(params, client_info=INFO) as client:
            return await _exercise(client)

    _check(anyio.run(main))


def test_sdk_client_over_streamable_http(tmp_path: Path) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "quantlab.entrypoints.mcp_cli", "--http", "--port", str(port)],
        env=_env(tmp_path, QUANTLAB_MCP_HTTP_TOKEN=TOKEN),
        stderr=subprocess.PIPE,
        text=True,
    )
    url = f"http://127.0.0.1:{port}/mcp"
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(f"server did not start: {proc.stderr and proc.stderr.read()}")
                time.sleep(0.2)

        # The guards answer before the protocol does.
        assert httpx2.post(url, json={}).status_code == 401
        assert (
            httpx2.post(url, json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
        )
        evil = {"Authorization": f"Bearer {TOKEN}", "Origin": "https://evil.example.com"}
        assert httpx2.post(url, json={}, headers=evil).status_code == 403

        async def main() -> dict[str, Any]:
            async with (
                httpx2.AsyncClient(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
                Client(streamable_http_client(url, http_client=http), client_info=INFO) as client,
            ):
                return await _exercise(client)

        _check(anyio.run(main))
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def test_http_refuses_a_public_bind_from_the_command_line(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "quantlab.entrypoints.mcp_cli", "--http", "--host", "0.0.0.0"],
        env=_env(tmp_path, QUANTLAB_MCP_HTTP_TOKEN=TOKEN),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 2
    assert "non-loopback" in done.stderr
    assert done.stdout == ""
