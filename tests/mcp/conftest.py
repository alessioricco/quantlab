# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""MCP tests drive the SDK's in-process client, which needs an asyncio event loop.

The loop's wake-up channel is an ``AF_UNIX`` socket pair, which the suite-wide
``--disable-socket`` would block. Network sockets stay blocked here: only unix-domain
sockets are allowed, and no test in this directory binds or connects anywhere
(``test_mcp_contract.py`` asserts that an ``AF_INET`` socket still cannot be created).
The plugin re-applies the suite-wide setting in the setup of every following test.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import anyio
import mcp_types as types
import pytest
import pytest_socket
from researchkit import experiment, hypothesis, make_ctx, planted

from mcp import Client
from quantlab.mcp_server.jobs import run_pending_jobs
from quantlab.mcp_server.server import build_server
from quantlab.mcp_server.settings import McpSettings
from quantlab.research.context import ResearchContext
from quantlab.tools.core import build_registry
from quantlab.tools.registry import ToolRegistry


@pytest.hookimpl(trylast=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    pytest_socket.enable_socket()  # undo the suite-wide guard first: guards nest otherwise
    pytest_socket.disable_socket(allow_unix_socket=True)


def settings(**overrides: Any) -> McpSettings:
    """Explicit settings: nothing is read from the developer's environment or .env."""
    base: dict[str, Any] = {
        "sync_jobs": False,
        "rate_limit_per_minute": 6000.0,
        "rate_limit_burst": 1000,
        "http_host": "127.0.0.1",
        "http_port": 8765,
        "http_token": None,
        "http_allow_non_loopback": False,
        "http_allowed_origins": (),
        "http_allowed_hosts": (),
    }
    base.update(overrides)
    return McpSettings(_env_file=None, **base)  # type: ignore[call-arg]


@dataclass
class McpEnv:
    """A research context on synthetic data plus helpers to talk to it over MCP."""

    ctx: ResearchContext
    dataset: str
    registry: ToolRegistry = field(default_factory=build_registry)

    def spec(self, **kw: Any) -> dict[str, Any]:
        return hypothesis(self.ctx, self.dataset, robustness_plan=("subperiods",), **kw).model_dump(
            mode="json"
        )

    def backtest(self, **kw: Any) -> dict[str, Any]:
        return experiment(self.ctx, self.dataset, **kw).model_dump(mode="json")

    def work(self) -> list[int]:
        """Play the background worker: run everything queued."""
        return run_pending_jobs(self.ctx, self.registry)

    def run[T](
        self,
        scenario: Callable[[Client], Awaitable[T]],
        *,
        client: str = "pytest-client",
        mode: str = "auto",
        clock: Callable[[], datetime] | None = None,
        registry: ToolRegistry | None = None,
        **overrides: Any,
    ) -> T:
        server = build_server(
            self.ctx, registry or self.registry, settings(**overrides), clock=clock
        )

        async def main() -> T:
            info = types.Implementation(name=client, version="0")
            async with Client(server, client_info=info, mode=mode) as c:
                return await scenario(c)

        return anyio.run(main)

    def trials(self, *, baselines: bool = False) -> list[dict[str, Any]]:
        """Ledger rows. The power probe records the baseline run as a ``baseline`` row
        (not a counted trial); it is left out unless asked for."""
        rows = [dict(r) for r in self.ctx.conn.execute("SELECT * FROM trial ORDER BY trial_id")]
        return [r for r in rows if baselines or r["kind"] != "baseline"]


async def call(c: Client, name: str, **arguments: Any) -> dict[str, Any]:
    """Call a tool and return its structured content (always a dict with ``ok``)."""
    result = await c.call_tool(name, arguments)
    body = result.structured_content
    assert isinstance(body, dict)
    assert result.is_error is (not body["ok"])
    return body


@pytest.fixture
def env(tmp_path: Path) -> McpEnv:
    ctx = make_ctx(tmp_path, family_soft_cap=2)
    return McpEnv(ctx, planted(ctx, ic=0.08, n_days=900, n_assets=30))


@pytest.fixture
def tool_call() -> Callable[..., Awaitable[dict[str, Any]]]:
    return call
