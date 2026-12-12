# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Shared result types for the statistics library."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Alternative = Literal["two-sided", "greater", "less"]


class StatsInputError(ValueError):
    """Raised for inputs a method cannot handle (too short, constant, non-finite).

    Statistical functions raise this instead of returning NaN silently.
    """


@dataclass(frozen=True)
class TestResult:
    """Outcome of a hypothesis test or interval estimate.

    ``estimate`` is in the units of the input (per period unless the function says
    otherwise). ``details`` carries method-specific extras such as the block length used.
    """

    __test__ = False  # not a pytest class

    method: str
    estimate: float
    statistic: float
    p_value: float
    ci_low: float
    ci_high: float
    confidence: float
    alternative: Alternative
    n_obs: int
    details: dict[str, float] = field(default_factory=dict)
