# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""``quantlab mcp``: run the Model Context Protocol server.

stdio by default (the client launches this command as a subprocess). stdout carries
protocol messages only; all logging goes to stderr. ``--http`` serves streamable HTTP
instead, with the safety rules in ``quantlab.mcp_server.http``.
"""

from __future__ import annotations

import sys
import threading
from typing import Annotated, Any

import anyio
import typer
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from quantlab.config import get_settings
from quantlab.logging_setup import configure_logging
from quantlab.mcp_server.http import HttpConfigError, serve_http
from quantlab.mcp_server.jobs import run_pending_jobs, worker_loop
from quantlab.mcp_server.server import build_server
from quantlab.mcp_server.settings import McpSettings
from quantlab.research.context import ResearchContext
from quantlab.tools.core import build_registry

mcp_app = typer.Typer(
    add_completion=False,
    invoke_without_command=True,
    help="Model Context Protocol server (stdio by default).",
)


async def _serve_stdio(server: Server[Any]) -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


@mcp_app.callback()
def serve(
    ctx: typer.Context,
    http: Annotated[
        bool, typer.Option("--http", help="Serve streamable HTTP instead of stdio.")
    ] = False,
    host: Annotated[str | None, typer.Option(help="HTTP bind address (default 127.0.0.1).")] = None,
    port: Annotated[int | None, typer.Option(help="HTTP port (default 8765).")] = None,
    sync: Annotated[
        bool | None,
        typer.Option(
            "--sync/--queue",
            help="Run long tools inside the call (--sync) or as jobs (--queue, the default).",
        ),
    ] = None,
    worker: Annotated[
        bool,
        typer.Option(
            "--worker/--no-worker",
            help="Execute queued jobs in a background thread of this process.",
        ),
    ] = True,
) -> None:
    """Start the MCP server. Sub-command ``worker`` runs queued jobs without serving."""
    if ctx.invoked_subcommand is not None:
        return
    settings = get_settings()
    configure_logging(settings.log_level)  # stderr only
    overrides: dict[str, Any] = {}
    if host is not None:
        overrides["http_host"] = host
    if port is not None:
        overrides["http_port"] = port
    if sync is not None:
        overrides["sync_jobs"] = sync
    mcp_settings = McpSettings(**overrides)

    registry = build_registry()
    server = build_server(ResearchContext.open(settings), registry, mcp_settings)

    stop = threading.Event()
    if worker and not mcp_settings.sync_jobs:
        threading.Thread(
            target=worker_loop, args=(settings, registry, stop), name="mcp-jobs", daemon=True
        ).start()
    try:
        if http:
            try:
                serve_http(server, mcp_settings)
            except HttpConfigError as exc:
                print(f"error: {exc}", file=sys.stderr)
                raise typer.Exit(code=2) from exc
        else:
            anyio.run(_serve_stdio, server)
    finally:
        stop.set()


@mcp_app.command("worker")
def worker_command(
    once: Annotated[
        bool, typer.Option("--once", help="Run the jobs queued now, then exit.")
    ] = False,
) -> None:
    """Execute queued MCP jobs (for servers started with --no-worker)."""
    settings = get_settings()
    configure_logging(settings.log_level)
    registry = build_registry()
    if once:
        done = run_pending_jobs(ResearchContext.open(settings), registry)
        print(f"ran {len(done)} job(s)", file=sys.stderr)
        return
    stop = threading.Event()
    try:
        worker_loop(settings, registry, stop)
    except KeyboardInterrupt:
        stop.set()


if __name__ == "__main__":
    mcp_app()
