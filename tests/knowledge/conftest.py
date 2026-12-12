# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from quantlab import metadb
from quantlab.knowledge.fetch import FetchedDocument
from quantlab.knowledge.pipeline import Ingestor
from quantlab.knowledge.policy import SourcePolicy, load_policy
from quantlab.knowledge.store import KnowledgeStore

PAPERS = Path(__file__).resolve().parents[1] / "eval" / "knowledge"


@pytest.fixture
def conn() -> sqlite3.Connection:
    return metadb.connect(":memory:")


@pytest.fixture
def store(conn: sqlite3.Connection) -> KnowledgeStore:
    return KnowledgeStore(conn)


@pytest.fixture
def policy() -> SourcePolicy:
    return load_policy()


@pytest.fixture
def ingestor(store: KnowledgeStore, policy: SourcePolicy, tmp_path: Path) -> Ingestor:
    return Ingestor(store, policy, tmp_path / "sources")


@pytest.fixture
def make_doc() -> Callable[..., FetchedDocument]:
    def _make(text: str, **kw: Any) -> FetchedDocument:
        base: dict[str, Any] = {
            "content": text.encode(),
            "content_type": "text/plain",
            "origin": "file:paper.txt",
            "tier": "D",
            "access": "full_text",
            "fetched_at": datetime(2026, 12, 9, tzinfo=UTC),
        }
        base.update(kw)
        return FetchedDocument(**base)

    return _make
