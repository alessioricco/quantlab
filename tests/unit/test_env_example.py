# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
""".env.example names every setting quantlab reads, so a new one is never only in code.

On 2026-12-21, 19 settings (the local model's trusted hosts and reasoning effort among
them) were read by the code and set in a user's .env but missing from the example.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic_settings import BaseSettings

from quantlab.agent.settings import AgentSettings
from quantlab.config import Settings
from quantlab.mcp_server.settings import McpSettings
from quantlab.sandbox.settings import SandboxSettings

EXAMPLE = (Path(__file__).resolve().parents[2] / ".env.example").read_text()
NAMED = set(re.findall(r"^#?\s*([A-Z_][A-Z0-9_]*)=", EXAMPLE, re.MULTILINE))


def _env_names(cls: type[BaseSettings]) -> list[str]:
    prefix = cls.model_config.get("env_prefix", "") or ""
    out = []
    for name, field in cls.model_fields.items():
        alias = field.validation_alias
        out.append(alias if isinstance(alias, str) else f"{prefix}{name}".upper())
    return out


@pytest.mark.parametrize("cls", [Settings, AgentSettings, McpSettings, SandboxSettings])
def test_every_setting_is_in_the_example(cls: type[BaseSettings]) -> None:
    missing = [n for n in _env_names(cls) if n not in NAMED]
    assert not missing, f".env.example does not mention: {', '.join(missing)}"


def test_the_warehouse_root_keeps_its_shared_name() -> None:
    """FinancialData's variable is shared by every project: no QUANTLAB_ prefix."""
    assert "FD_DATA_ROOT" in _env_names(Settings)
