# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Optional streamable HTTP transport, guarded for local use.

Rules (docs/08-mcp.md; MCP 2026-07-28 transport security section):

* binds to 127.0.0.1 unless configured otherwise, and refuses to start on a non-loopback
  address without ``QUANTLAB_MCP_HTTP_ALLOW_NON_LOOPBACK=true``;
* always requires a bearer token from configuration (``QUANTLAB_MCP_HTTP_TOKEN``), sent as
  ``Authorization: Bearer <token>``; the token is never accepted in a query string;
* validates ``Origin``: a present Origin that is not a loopback http origin or explicitly
  configured gets ``403``. The SDK's own Host/Origin check runs behind this guard as well.

A static shared token suits one machine or a trusted network. Exposing the server more
widely needs the specification's OAuth-based authorization, which is not implemented here.
"""

from __future__ import annotations

import hmac
import ipaddress
import logging
from typing import Any
from urllib.parse import urlsplit

from mcp.server.lowlevel import Server
from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from quantlab.mcp_server.settings import McpSettings

log = logging.getLogger("quantlab.mcp.http")

MIN_TOKEN_CHARS = 16
MCP_PATH = "/mcp"


class HttpConfigError(ValueError):
    """The HTTP transport is configured in a way the server refuses to start with."""


def is_loopback(host: str) -> bool:
    name = host.strip().lower()
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name.strip("[]")).is_loopback
    except ValueError:
        return False


def check_http_config(settings: McpSettings) -> str:
    """Return the bearer token, or raise if the server must not start."""
    token = settings.http_token.get_secret_value() if settings.http_token is not None else ""
    if len(token) < MIN_TOKEN_CHARS:
        raise HttpConfigError(
            "the HTTP transport needs a bearer token of at least "
            f"{MIN_TOKEN_CHARS} characters in QUANTLAB_MCP_HTTP_TOKEN"
        )
    if not is_loopback(settings.http_host) and not settings.http_allow_non_loopback:
        raise HttpConfigError(
            f"refusing to bind to non-loopback address {settings.http_host!r}: set "
            "QUANTLAB_MCP_HTTP_ALLOW_NON_LOOPBACK=true to expose the server beyond this machine"
        )
    return token


def origin_allowed(origin: str | None, settings: McpSettings) -> bool:
    """No Origin (a non-browser client) passes; a present one must be local or configured."""
    if origin is None:
        return True
    if origin in settings.http_allowed_origins:
        return True
    try:
        parts = urlsplit(origin)
        host = parts.hostname
    except ValueError:
        return False
    plain = not (parts.path or parts.query or parts.fragment or parts.username)
    return parts.scheme == "http" and host is not None and is_loopback(host) and plain


def token_matches(authorization: str | None, token: str) -> bool:
    scheme, _, value = (authorization or "").partition(" ")
    if scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(value.strip().encode(), token.encode())


class HttpGuard:
    """ASGI wrapper: Origin check, then bearer token, before anything reaches the server."""

    def __init__(self, app: ASGIApp, settings: McpSettings, token: str) -> None:
        self._app = app
        self._settings = settings
        self._token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        if not origin_allowed(headers.get("origin"), self._settings):
            log.warning("rejected request: origin not allowed")
            await JSONResponse({"error": "origin not allowed"}, status_code=403)(
                scope, receive, send
            )
            return
        if not token_matches(headers.get("authorization"), self._token):
            log.warning("rejected request: missing or wrong bearer token")
            await JSONResponse(
                {"error": "unauthorized"},
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer realm="quantlab"'},
            )(scope, receive, send)
            return
        await self._app(scope, receive, send)


def security_settings(settings: McpSettings) -> TransportSecuritySettings:
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", *settings.http_allowed_hosts]
    if not is_loopback(settings.http_host):
        hosts.append(f"{settings.http_host}:*")
    origins = [
        "http://127.0.0.1:*",
        "http://localhost:*",
        "http://[::1]:*",
        *settings.http_allowed_origins,
    ]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=hosts, allowed_origins=origins
    )


def build_http_app(server: Server[Any], settings: McpSettings) -> ASGIApp:
    """The guarded ASGI application. Raises ``HttpConfigError`` before creating anything."""
    token = check_http_config(settings)
    inner = server.streamable_http_app(
        streamable_http_path=MCP_PATH,
        host=settings.http_host,
        transport_security=security_settings(settings),
    )
    return HttpGuard(inner, settings, token)


def serve_http(server: Server[Any], settings: McpSettings) -> None:
    app = build_http_app(server, settings)  # refuses unsafe configuration before binding
    import uvicorn

    log.info("MCP over HTTP at http://%s:%s%s", settings.http_host, settings.http_port, MCP_PATH)
    uvicorn.run(app, host=settings.http_host, port=settings.http_port, log_level="warning")
