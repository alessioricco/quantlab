# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Sandbox settings and resource limits (environment prefix ``QUANTLAB_SANDBOX_``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class SandboxLimits:
    """Limits applied to one sandbox session."""

    cpu_seconds: int = 30  # total CPU time of the child process
    wall_seconds: float = 30.0  # per host request (start-up, one signal call, one analysis)
    memory_bytes: int = 1024 * 1024 * 1024
    file_bytes: int = 16 * 1024 * 1024  # largest file the child may write in scratch
    open_files: int = 64
    pids: int = 32  # container level; the reduced level forbids new processes outright
    cpus: float = 1.0  # container level
    max_frame_bytes: int = 4 * 1024 * 1024  # largest single message from the child
    max_text_chars: int = 20_000  # captured stdout/stderr, truncated beyond this
    max_tables: int = 10
    max_rows: int = 200
    max_cols: int = 30

    def child_view(self, *, no_new_processes: bool, cgroup_memory: bool = False) -> dict[str, Any]:
        """Limits as sent to the child. ``cgroup_memory`` is true at the container level,
        where the container's memory cgroup enforces resident memory; the child then sets
        no address-space limit of its own (see ``child_client._apply_limits``)."""
        out = asdict(self)
        out["no_new_processes"] = no_new_processes
        out["cgroup_memory"] = cgroup_memory
        return out

    def with_(self, **changes: Any) -> SandboxLimits:
        return replace(self, **changes)


class SandboxSettings(BaseSettings):
    """``allow_reduced`` is the explicit opt-in to run model-written code without a
    container (``QUANTLAB_SANDBOX_ALLOW_REDUCED=true``). It defaults to false."""

    model_config = SettingsConfigDict(
        env_prefix="QUANTLAB_SANDBOX_", env_file=".env", extra="ignore"
    )

    allow_reduced: bool = False
    image: str = "quantlab-sandbox:1"
    docker_bin: str = "docker"
    cpu_seconds: int = Field(default=30, ge=1)
    wall_seconds: float = Field(default=30.0, gt=0)
    memory_mb: int = Field(default=1024, ge=64)
    signal_session_cpu_seconds: int = Field(default=900, ge=1)  # one whole backtest
    conformance_budget_seconds: float = Field(default=20.0, gt=0)
    # A model is run through the walk-forward driver for every target it declares, three
    # times (base, perturbed, repeat), so its suite gets a larger budget than a signal's.
    model_conformance_budget_seconds: float = Field(default=90.0, gt=0)

    def limits(self) -> SandboxLimits:
        return SandboxLimits(
            cpu_seconds=self.cpu_seconds,
            wall_seconds=self.wall_seconds,
            memory_bytes=self.memory_mb * 1024 * 1024,
        )

    def signal_limits(self) -> SandboxLimits:
        return self.limits().with_(cpu_seconds=self.signal_session_cpu_seconds)
