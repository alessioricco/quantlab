# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The fixed verdict vocabulary (docs/01-product.md). Verdicts are computed by
``quantlab.research.verdict``; no language model chooses them."""

from __future__ import annotations

from enum import StrEnum


class Verdict(StrEnum):
    SUPPORTED = "supported"
    PROMISING = "promising"
    NOT_SUPPORTED = "not supported"
    INCONCLUSIVE = "inconclusive"
    NOT_REPLICATED = "not replicated"


class HypothesisStatus(StrEnum):
    DRAFT = "draft"
    REGISTERED = "registered"
    EXPLORING = "exploring"
    EVALUATED = "evaluated"
    HOLDOUT_SPENT = "holdout_spent"
    ABANDONED = "abandoned"
