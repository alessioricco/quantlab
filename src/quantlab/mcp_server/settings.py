# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Settings for the MCP server (environment prefix ``QUANTLAB_MCP_``)."""

from __future__ import annotations

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class McpSettings(BaseSettings):
    """Server-side configuration. Nothing here can relax the ledger or the lockbox."""

    model_config = SettingsConfigDict(env_prefix="QUANTLAB_MCP_", env_file=".env", extra="ignore")

    # Long tools (registry cost "job") return a job ID by default. Synchronous mode runs
    # them inside the call: for tests and simple clients on small data.
    sync_jobs: bool = False

    # Per-client token bucket (keyed by the client's declared name).
    rate_limit_per_minute: float = Field(default=120.0, gt=0)
    rate_limit_burst: int = Field(default=30, ge=1)

    # Optional streamable HTTP transport. stdio needs none of these.
    http_host: str = "127.0.0.1"
    http_port: int = Field(default=8765, ge=1, le=65535)
    http_token: SecretStr | None = None
    http_allow_non_loopback: bool = False
    http_allowed_origins: tuple[str, ...] = ()
    http_allowed_hosts: tuple[str, ...] = ()
