# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Transports and their guards: stdio stdout hygiene, HTTP refusal logic, rate limiting."""

from __future__ import annotations

import json
import os
import queue as stdqueue
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from mcp.shared.exceptions import MCPError
from pydantic import SecretStr
from starlette.types import Message, Receive, Scope, Send

from conftest import McpEnv, call, settings
from mcp import Client
from quantlab.mcp_server.http import (
    HttpConfigError,
    HttpGuard,
    build_http_app,
    check_http_config,
    is_loopback,
    origin_allowed,
    security_settings,
    token_matches,
)
from quantlab.mcp_server.ratelimit import MAX_TRACKED_CLIENTS, RateLimiter
from quantlab.mcp_server.server import build_server, client_name
from quantlab.mcp_server.settings import McpSettings

TOKEN = "t0ken-for-tests-0123456789"
META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientInfo": {"name": "pipe-client", "version": "0"},
    "io.modelcontextprotocol/clientCapabilities": {},
}


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


# --- stdio ---------------------------------------------------------------------------


def test_stdio_stdout_carries_only_protocol_messages(tmp_path: Path) -> None:
    """Run the real command over pipes (pipes are not sockets) with a scripted exchange."""
    env = {
        **os.environ,
        "QUANTLAB_HOME": str(tmp_path / "home"),
        "QUANTLAB_LOG_LEVEL": "DEBUG",
        "QUANTLAB_MCP_SYNC_JOBS": "false",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "quantlab.entrypoints.mcp_cli"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=tmp_path,
    )
    assert proc.stdin is not None
    assert proc.stdout is not None
    assert proc.stderr is not None
    lines: stdqueue.Queue[str] = stdqueue.Queue()
    stdout = proc.stdout
    threading.Thread(target=lambda: [lines.put(line) for line in stdout], daemon=True).start()
    errors: list[str] = []
    stderr = proc.stderr
    threading.Thread(target=lambda: errors.extend(stderr), daemon=True).start()

    def exchange(request_id: int, method: str, **params: Any) -> dict[str, Any]:
        message = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": {**params, "_meta": META},
        }
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        reply = json.loads(lines.get(timeout=60))
        assert reply["jsonrpc"] == "2.0"
        assert reply["id"] == request_id
        return reply

    try:
        discover = exchange(1, "server/discover")["result"]
        assert discover["supportedVersions"] == ["2026-07-28"]
        assert set(discover["capabilities"]) == {"tools", "resources", "prompts"}
        tools = exchange(2, "tools/list")["result"]["tools"]
        assert "holdout_request" in [t["name"] for t in tools]
        status = exchange(3, "tools/call", name="system_status", arguments={})["result"]
        assert status["structuredContent"]["ok"] is True
        missing = exchange(
            4, "tools/call", name="hypothesis_get", arguments={"hypothesis_id": "H-0"}
        )["result"]
        assert missing["isError"] is True
        assert missing["structuredContent"]["error"] == "not_found"
        unknown = exchange(5, "tools/call", name="rm_rf", arguments={})
        assert unknown["error"]["code"] == -32602
    finally:
        proc.stdin.close()
        returncode = proc.wait(timeout=30)
    assert returncode == 0  # exits promptly when stdin closes
    assert lines.empty()  # exactly one stdout line per request: nothing else was written
    log_text = "".join(errors)
    assert "tool=system_status initiator=mcp:pipe-client ok=True" in log_text
    assert "tool=hypothesis_get initiator=mcp:pipe-client ok=False" in log_text
    for line in log_text.splitlines():
        assert '"jsonrpc"' not in line


# --- HTTP guards (no socket is opened) -------------------------------------------------


def test_loopback_detection() -> None:
    for host in ("127.0.0.1", "localhost", "LOCALHOST", "::1", "[::1]", "127.8.9.1"):
        assert is_loopback(host), host
    for host in ("0.0.0.0", "::", "192.168.1.10", "example.com", "localhost.evil.com", ""):
        assert not is_loopback(host), host


def test_http_refuses_to_start_without_a_token_or_on_a_public_address() -> None:
    with pytest.raises(HttpConfigError, match="QUANTLAB_MCP_HTTP_TOKEN"):
        check_http_config(settings())
    with pytest.raises(HttpConfigError, match="at least 16"):
        check_http_config(settings(http_token=SecretStr("short")))
    assert check_http_config(settings(http_token=SecretStr(TOKEN))) == TOKEN

    # Non-loopback needs the explicit setting AND a token; either alone is refused.
    with pytest.raises(HttpConfigError, match="non-loopback"):
        check_http_config(settings(http_host="0.0.0.0", http_token=SecretStr(TOKEN)))
    with pytest.raises(HttpConfigError, match="QUANTLAB_MCP_HTTP_TOKEN"):
        check_http_config(settings(http_host="0.0.0.0", http_allow_non_loopback=True))
    with pytest.raises(HttpConfigError):
        check_http_config(settings(http_host="192.168.1.10"))
    both = settings(
        http_host="192.168.1.10", http_allow_non_loopback=True, http_token=SecretStr(TOKEN)
    )
    assert check_http_config(both) == TOKEN
    assert "192.168.1.10:*" in security_settings(both).allowed_hosts
    assert "0.0.0.0:*" not in security_settings(settings()).allowed_hosts

    defaults = McpSettings(_env_file=None)  # type: ignore[call-arg]
    assert defaults.http_host == "127.0.0.1"
    assert defaults.http_token is None
    assert defaults.http_allow_non_loopback is False
    assert TOKEN not in repr(settings(http_token=SecretStr(TOKEN)))


def test_building_the_http_app_checks_the_configuration_first(env: McpEnv) -> None:
    server = build_server(env.ctx, env.registry, settings())
    with pytest.raises(HttpConfigError):
        build_http_app(server, settings(http_host="0.0.0.0", http_token=SecretStr(TOKEN)))
    with pytest.raises(HttpConfigError):
        build_http_app(server, settings())
    assert isinstance(build_http_app(server, settings(http_token=SecretStr(TOKEN))), HttpGuard)


def test_origin_and_token_checks() -> None:
    cfg = settings(http_allowed_origins=("https://app.example.com",))
    for origin in (
        None,
        "http://localhost:3000",
        "http://127.0.0.1:8765",
        "http://[::1]:9",
        "http://localhost",
        "https://app.example.com",
    ):
        assert origin_allowed(origin, cfg), origin
    for origin in (
        "null",
        "",
        "https://evil.example.com",
        "http://localhost.evil.com",
        "http://evil.com:80@localhost",
        "https://localhost:3000",
        "http://localhost:3000/path",
        "http://[::1",
        "https://app.example.com:444",
    ):
        assert not origin_allowed(origin, cfg), origin

    assert token_matches(f"Bearer {TOKEN}", TOKEN)
    assert token_matches(f"bearer {TOKEN}", TOKEN)
    for header in (None, "", TOKEN, f"Basic {TOKEN}", f"Bearer {TOKEN}x", "Bearer ", "Bearer"):
        assert not token_matches(header, TOKEN), header


def test_http_guard_rejects_before_the_server_sees_the_request() -> None:
    reached: list[str] = []

    async def inner(scope: Scope, receive: Receive, send: Send) -> None:
        reached.append(scope["type"])
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

    guard = HttpGuard(inner, settings(), TOKEN)

    def request(headers: dict[str, str], query: bytes = b"") -> tuple[int, dict[str, str]]:
        sent: list[Message] = []

        async def receive() -> Message:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: Message) -> None:
            sent.append(message)

        scope: Scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "query_string": query,
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        }
        anyio.run(guard, scope, receive, send)
        start = sent[0]
        return start["status"], {k.decode(): v.decode() for k, v in start["headers"]}

    auth = {"Authorization": f"Bearer {TOKEN}"}
    assert request({})[0] == 401
    status, headers = request({"Authorization": "Bearer wrong-token-000000000"})
    assert status == 401
    assert headers["www-authenticate"].startswith("Bearer")
    assert request({}, query=f"token={TOKEN}".encode())[0] == 401  # never from the query string
    assert request({**auth, "Origin": "https://evil.example.com"})[0] == 403
    assert request({"Origin": "https://evil.example.com"})[0] == 403
    assert reached == []
    assert request(auth)[0] == 200
    assert request({**auth, "Origin": "http://localhost:5173"})[0] == 200
    assert reached == ["http", "http"]

    async def lifespan() -> None:
        async def receive() -> Message:
            return {"type": "lifespan.startup"}

        async def send(message: Message) -> None:
            return None

        await guard({"type": "lifespan"}, receive, send)

    anyio.run(lifespan)
    assert reached[-1] == "lifespan"


# --- rate limiting -----------------------------------------------------------------------


def test_token_bucket_with_an_injected_clock() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_minute=60.0, burst=3, clock=clock)
    assert [limiter.take("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert limiter.take("a") == pytest.approx(1.0)
    assert limiter.take("b") == 0.0  # another client has its own bucket
    clock.advance(0.5)
    assert limiter.take("a") == pytest.approx(0.5)
    clock.advance(0.5)
    assert limiter.take("a") == 0.0
    assert limiter.take("a") > 0
    clock.advance(3600)
    assert [limiter.take("a") for _ in range(4)][:3] == [0.0, 0.0, 0.0]  # refills to burst only
    clock.advance(-10)  # a clock stepping backwards never mints tokens
    assert limiter.take("a") > 0

    for i in range(MAX_TRACKED_CLIENTS + 50):
        limiter.take(f"client-{i}")
    assert len(limiter._buckets) == MAX_TRACKED_CLIENTS  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError):
        RateLimiter(per_minute=0, burst=1)


def test_rate_limit_applies_per_client_over_mcp(env: McpEnv) -> None:
    clock = FakeClock()
    limits = {"rate_limit_per_minute": 60.0, "rate_limit_burst": 2}

    async def scenario(c: Client) -> None:
        assert (await call(c, "data_list"))["ok"]
        assert (await call(c, "system_status"))["ok"]
        limited = await call(c, "data_list")
        assert limited["error"] == "rate_limited"
        assert limited["retry_after_seconds"] == 1
        assert limited["summary"] == "data_list failed: rate_limited"
        # A refused call reaches nothing: no draft is recorded.
        refused = await call(c, "hypothesis_draft", spec=env.spec())
        assert refused["error"] == "rate_limited"
        with pytest.raises(MCPError, match="rate limited"):
            await c.read_resource(f"quantlab://dataset/{env.dataset}/card")
        clock.advance(1.0)
        assert (await call(c, "hypothesis_list"))["hypotheses"] == []
        assert (await call(c, "data_list"))["error"] == "rate_limited"

    env.run(scenario, client="greedy", clock=clock, **limits)

    async def other(c: Client) -> bool:
        return (await call(c, "data_list"))["ok"]

    assert env.run(other, client="patient", clock=clock, **limits) is True


def test_client_name_is_reduced_to_a_safe_token() -> None:
    def name(raw: str | None) -> str:
        params = None if raw is None else SimpleNamespace(client_info=SimpleNamespace(name=raw))
        rctx: Any = SimpleNamespace(session=SimpleNamespace(client_params=params))
        return client_name(rctx)

    assert name(None) == "unknown"
    assert name("") == "unknown"
    assert name("  ../../ ") == "unknown"
    assert name("claude-ai") == "claude-ai"
    assert name("user\nINFO forged log line") == "user-INFO-forged-log-line"
    assert name("approved:someone") == "approved-someone"  # cannot imitate another prefix
    assert len(name("x" * 500)) == 64
