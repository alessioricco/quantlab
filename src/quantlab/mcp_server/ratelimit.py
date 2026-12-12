# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Per-client token bucket.

The key is the client's *declared* name, which a client chooses for itself, so this is a
brake on a runaway agent loop, not an access control. The global research budgets (trial
ledger, family soft cap, lockbox) are enforced below, in the tool layer.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime

from quantlab.clock import utc_now

MAX_TRACKED_CLIENTS = 1024


class RateLimiter:
    def __init__(
        self,
        *,
        per_minute: float,
        burst: int,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if per_minute <= 0 or burst < 1:
            raise ValueError("per_minute must be positive and burst at least 1")
        self._rate = per_minute / 60.0  # tokens per second
        self._burst = float(burst)
        self._clock = clock or utc_now
        self._buckets: OrderedDict[str, tuple[float, datetime]] = OrderedDict()

    def take(self, client: str) -> float:
        """Spend one token for ``client``. Returns 0.0 if allowed, else seconds to wait."""
        now = self._clock()
        tokens, last = self._buckets.pop(client, (self._burst, now))
        elapsed = max(0.0, (now - last).total_seconds())
        tokens = min(self._burst, tokens + elapsed * self._rate)
        wait = 0.0
        if tokens >= 1.0:
            tokens -= 1.0
        else:
            wait = (1.0 - tokens) / self._rate
        self._buckets[client] = (tokens, now)
        while len(self._buckets) > MAX_TRACKED_CLIENTS:  # names are client-chosen: bound memory
            self._buckets.popitem(last=False)
        return wait
