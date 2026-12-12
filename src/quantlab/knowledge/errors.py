# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Errors raised by the knowledge layer."""

from __future__ import annotations

from quantlab.domain.errors import QuantlabError


class KnowledgeError(QuantlabError):
    """Base class for knowledge-layer errors."""


class PolicyRefusal(KnowledgeError):
    """A URL or venue is not permitted by the source policy. Nothing was requested."""


class FetchError(KnowledgeError):
    """A permitted fetch failed (HTTP error, size cap, content type, robots, login wall)."""


class TextExtractionError(KnowledgeError):
    """Text could not be extracted from a stored document."""


class ExtractionError(KnowledgeError):
    """The extraction model returned something that does not validate against the schema."""


class CardNotFound(KnowledgeError):
    """No card with that id."""
