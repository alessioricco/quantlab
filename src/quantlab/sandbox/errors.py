# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Errors raised by the sandbox layer. All are ``QuantlabError`` so tools return them as
structured messages."""

from __future__ import annotations

from quantlab.domain.errors import QuantlabError


class SandboxError(QuantlabError):
    """Base class for sandbox failures."""


class SandboxUnavailable(SandboxError):
    """No isolation level is available, or the reduced level has not been opted into."""


class SandboxRejected(SandboxError):
    """The static pre-check refused the code. ``problems`` lists each finding."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("code rejected before execution: " + "; ".join(problems))
        self.problems = problems


class SandboxLimitExceeded(SandboxError):
    """A resource limit stopped the code. ``limit`` is one of cpu, memory, wall, output,
    budget."""

    def __init__(self, limit: str, message: str) -> None:
        super().__init__(message)
        self.limit = limit


class SandboxCodeError(SandboxError):
    """The custom code raised. ``error_type`` is the exception class name in the child."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(f"custom code raised {error_type}: {message}")
        self.error_type = error_type


class SandboxContractError(SandboxError):
    """The custom code returned something that violates its interface."""


class SandboxProtocolError(SandboxError):
    """The child sent a malformed frame or died unexpectedly."""
