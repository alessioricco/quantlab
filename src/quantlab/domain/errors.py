# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Exceptions shared across layers."""

from __future__ import annotations


class QuantlabError(Exception):
    """Base class for quantlab errors."""


class LockboxViolation(QuantlabError):
    """A read touched the holdout period without a valid holdout token."""


class DataValidationError(QuantlabError):
    """A dataset failed validation on ingest."""


class SpecError(QuantlabError):
    """An experiment or hypothesis specification is invalid."""


class LedgerError(QuantlabError):
    """The trial ledger rule was violated (for example running real data unrecorded)."""


class LifecycleError(QuantlabError):
    """A hypothesis lifecycle transition is not allowed."""
