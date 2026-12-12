# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Wall-clock access, kept in one place.

Engines and research code never call ``datetime.now`` directly (a static test enforces
it): simulated time comes from the point-in-time clock, and record timestamps come from
here so tests can substitute a fixed clock.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

_now: Callable[[], datetime] = lambda: datetime.now(UTC)  # noqa: E731


def utc_now() -> datetime:
    """Current wall-clock time, timezone-aware UTC."""
    return _now()


def set_clock(fn: Callable[[], datetime] | None) -> None:
    """Replace the wall clock (tests only). ``None`` restores the real clock."""
    global _now
    _now = fn if fn is not None else (lambda: datetime.now(UTC))
