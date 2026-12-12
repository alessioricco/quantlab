# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Card store, source register, quarantine, change log and FTS5 retrieval (docs/07).

Tables are created with ``CREATE TABLE IF NOT EXISTS`` in ``ensure_schema`` and live in
the metadata database. Nothing deletes a card (a trigger refuses; retire instead), every
card change writes a version row saying what changed, and every tier change, retirement
and venue block is written to an append-only log.

Search returns cards and references only. Document sections are indexed so that a query
can find the card built from a document, but section text is never returned.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from quantlab.clock import utc_now
from quantlab.knowledge.cards import Card, CardKind, CardStatus, load_seed_cards
from quantlab.knowledge.dedup import (
    TITLE_THRESHOLD,
    arxiv_key,
    authors_compatible,
    normalise_doi,
    normalise_title,
    title_similarity,
)
from quantlab.knowledge.errors import CardNotFound, KnowledgeError
from quantlab.knowledge.policy import TIER_ORDER, SourcePolicy, Tier
from quantlab.knowledge.text import Section

SCHEMA = """
CREATE TABLE IF NOT EXISTS kn_card (
    card_id        TEXT PRIMARY KEY,
    kind           TEXT NOT NULL,
    title          TEXT NOT NULL,
    title_norm     TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('unreviewed','reviewed','tested')),
    card           TEXT NOT NULL,
    version        INTEGER NOT NULL,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    retired_at     TEXT,
    retired_reason TEXT
);
CREATE TABLE IF NOT EXISTS kn_card_version (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id    TEXT NOT NULL REFERENCES kn_card(card_id),
    version    INTEGER NOT NULL,
    at         TEXT NOT NULL,
    actor      TEXT NOT NULL,
    reason     TEXT NOT NULL,
    changes    TEXT NOT NULL,
    card       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kn_card_key (
    key_type  TEXT NOT NULL CHECK (key_type IN ('doi','arxiv','sha256')),
    key_value TEXT NOT NULL,
    card_id   TEXT NOT NULL REFERENCES kn_card(card_id),
    PRIMARY KEY (key_type, key_value, card_id)
);
CREATE TABLE IF NOT EXISTS kn_source (
    sha256          TEXT PRIMARY KEY,
    origin          TEXT NOT NULL,
    tier            TEXT NOT NULL,
    access          TEXT NOT NULL,
    content_type    TEXT NOT NULL,
    bytes           INTEGER NOT NULL,
    fetched_at      TEXT NOT NULL,
    reference       TEXT NOT NULL DEFAULT '',
    low_reliability INTEGER NOT NULL DEFAULT 0,
    card_id         TEXT
);
CREATE TABLE IF NOT EXISTS kn_quarantine (
    quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256        TEXT NOT NULL,
    origin        TEXT NOT NULL,
    tier          TEXT NOT NULL,
    reasons       TEXT NOT NULL,
    at            TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('quarantined','released','dismissed')),
    resolved_at   TEXT,
    note          TEXT
);
CREATE TABLE IF NOT EXISTS kn_skipped (
    skipped_id INTEGER PRIMARY KEY AUTOINCREMENT,
    host       TEXT NOT NULL,
    url        TEXT NOT NULL,
    verdict    TEXT NOT NULL,
    reason     TEXT NOT NULL,
    at         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kn_policy_change (
    change_id INTEGER PRIMARY KEY AUTOINCREMENT,
    at        TEXT NOT NULL,
    actor     TEXT NOT NULL,
    action    TEXT NOT NULL CHECK (action IN ('block','set_tier')),
    domain    TEXT NOT NULL,
    tier      TEXT,
    reason    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kn_log (
    log_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    at      TEXT NOT NULL,
    actor   TEXT NOT NULL,
    action  TEXT NOT NULL,
    subject TEXT NOT NULL,
    detail  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kn_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS kn_card_fts
    USING fts5(card_id UNINDEXED, title, body, tokenize='porter unicode61');
CREATE VIRTUAL TABLE IF NOT EXISTS kn_section_fts
    USING fts5(sha256 UNINDEXED, card_id UNINDEXED, heading, body, tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS kn_card_no_delete BEFORE DELETE ON kn_card
BEGIN SELECT RAISE(ABORT, 'cards are never deleted; retire instead'); END;
CREATE TRIGGER IF NOT EXISTS kn_card_version_no_delete BEFORE DELETE ON kn_card_version
BEGIN SELECT RAISE(ABORT, 'card versions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS kn_card_version_no_update BEFORE UPDATE ON kn_card_version
BEGIN SELECT RAISE(ABORT, 'card versions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS kn_log_no_delete BEFORE DELETE ON kn_log
BEGIN SELECT RAISE(ABORT, 'the knowledge log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS kn_log_no_update BEFORE UPDATE ON kn_log
BEGIN SELECT RAISE(ABORT, 'the knowledge log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS kn_policy_change_no_delete BEFORE DELETE ON kn_policy_change
BEGIN SELECT RAISE(ABORT, 'policy changes are append-only'); END;
"""

_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "which",
        "with",
        "about",
        "any",
        "there",
        "we",
        "our",
        "can",
    ]
)
_TIER_WEIGHT: dict[str, float] = {"A": 1.0, "B": 0.66, "C": 0.33, "D": 0.0}
_YEAR = re.compile(r"(?<!\d)(19\d\d|20\d\d)(?!\d)")

NOTHING_RELEVANT = (
    "The library has no card relevant to this query. Say so to the user; do not answer from "
    "general memory as if it were sourced. Offer to ingest a source from the allow-list "
    "(knowledge_ingest) or ask the user to supply one."
)


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the knowledge tables, indexes and triggers if they do not exist."""
    if conn.in_transaction:
        conn.commit()
    conn.executescript(SCHEMA)


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchFilters(_Out):
    kind: CardKind | None = None
    tier: Tier | None = None
    status: CardStatus | None = None
    asset_class: str | None = None
    tested: bool | None = None
    year_from: int | None = None
    year_to: int | None = None
    include_retired: bool = False


class CardHit(_Out):
    card_id: str
    title: str
    kind: str
    tier: Tier
    year: int | None
    status: CardStatus
    tested: bool
    our_tests: list[str]
    reference: str
    claim: str
    has_replication_evidence: bool
    low_reliability: bool
    retired: bool
    matched_in: list[str]
    score: float


class SearchResult(_Out):
    query: str
    hits: list[CardHit]
    matched: int
    omitted: int
    omitted_by_tier: dict[str, int]
    nothing_relevant: bool
    message: str


@dataclass(frozen=True)
class StoredCard:
    card: Card
    version: int
    created_at: str
    updated_at: str
    retired_at: str | None
    retired_reason: str | None

    @property
    def retired(self) -> bool:
        return self.retired_at is not None


@dataclass(frozen=True)
class DuplicateMatch:
    card_id: str
    reason: Literal["doi", "arxiv", "content_hash", "title"]
    similarity: float = 1.0


def diff_cards(old: Card, new: Card) -> dict[str, dict[str, Any]]:
    """Top-level fields that differ, with old and new values (``id`` excluded)."""
    a, b = old.model_dump(mode="json"), new.model_dump(mode="json")
    return {k: {"old": a[k], "new": b[k]} for k in a if k != "id" and a[k] != b[k]}


def fts_query(query: str) -> str | None:
    """An FTS5 MATCH expression from free text: quoted terms joined by OR. No operators
    from the caller survive, so a query cannot inject FTS syntax."""
    terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _STOP and len(t) > 1]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(terms)) if terms else None


class KnowledgeStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        ensure_schema(conn)

    @contextmanager
    def _tx(self) -> Iterator[None]:
        if self.conn.in_transaction:
            yield
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")

    # -- log -------------------------------------------------------------------------------

    def log(self, action: str, subject: str, detail: dict[str, Any], *, actor: str) -> None:
        with self._tx():
            self.conn.execute(
                "INSERT INTO kn_log(at, actor, action, subject, detail) VALUES (?,?,?,?,?)",
                (utc_now().isoformat(), actor, action, subject, json.dumps(detail, default=str)),
            )

    def log_entries(self, subject: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        sql = "SELECT at, actor, action, subject, detail FROM kn_log"
        args: tuple[Any, ...] = ()
        if subject is not None:
            sql += " WHERE subject = ?"
            args = (subject,)
        rows = self.conn.execute(sql + " ORDER BY log_id DESC LIMIT ?", (*args, limit)).fetchall()
        return [
            {"at": r[0], "actor": r[1], "action": r[2], "subject": r[3], "detail": json.loads(r[4])}
            for r in rows
        ]

    # -- cards -----------------------------------------------------------------------------

    def next_card_id(self) -> str:
        rows = self.conn.execute("SELECT card_id FROM kn_card").fetchall()
        top = max((int(r[0].split("-")[1]) for r in rows), default=0)
        return f"SC-{top + 1:04d}"

    def _index(self, card: Card) -> None:
        self.conn.execute("DELETE FROM kn_card_fts WHERE card_id = ?", (card.id,))
        self.conn.execute(
            "INSERT INTO kn_card_fts(card_id, title, body) VALUES (?,?,?)",
            (card.id, card.title, card.index_text()),
        )
        self.conn.execute("DELETE FROM kn_card_key WHERE card_id = ?", (card.id,))
        keys: set[tuple[str, str]] = set()
        for s in card.sources:
            if doi := normalise_doi(s.url_or_doi):
                keys.add(("doi", doi))
            if ax := arxiv_key(s.url_or_doi):
                keys.add(("arxiv", ax))
            if s.sha256:
                keys.add(("sha256", s.sha256))
        self.conn.executemany(
            "INSERT OR IGNORE INTO kn_card_key(key_type, key_value, card_id) VALUES (?,?,?)",
            [(t, v, card.id) for t, v in sorted(keys)],
        )

    def _write_version(
        self, card: Card, version: int, actor: str, reason: str, changes: dict[str, Any]
    ) -> None:
        self.conn.execute(
            "INSERT INTO kn_card_version(card_id, version, at, actor, reason, changes, card) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                card.id,
                version,
                utc_now().isoformat(),
                actor,
                reason,
                json.dumps(changes, default=str),
                card.model_dump_json(),
            ),
        )

    def add_card(self, card: Card, *, actor: str, reason: str = "created") -> Card:
        now = utc_now().isoformat()
        with self._tx():
            if self.conn.execute("SELECT 1 FROM kn_card WHERE card_id = ?", (card.id,)).fetchone():
                raise KnowledgeError(f"card {card.id} already exists")
            self.conn.execute(
                "INSERT INTO kn_card(card_id, kind, title, title_norm, status, card, version, "
                "created_at, updated_at) VALUES (?,?,?,?,?,?,1,?,?)",
                (
                    card.id,
                    card.kind,
                    card.title,
                    normalise_title(card.title),
                    card.status,
                    card.model_dump_json(),
                    now,
                    now,
                ),
            )
            self._write_version(card, 1, actor, reason, {})
            self._index(card)
            self.log("card_created", card.id, {"reason": reason, "tier": card.tier}, actor=actor)
        return card

    def get_card(self, card_id: str) -> StoredCard:
        row = self.conn.execute(
            "SELECT card, version, created_at, updated_at, retired_at, retired_reason "
            "FROM kn_card WHERE card_id = ?",
            (card_id,),
        ).fetchone()
        if row is None:
            raise CardNotFound(f"no card '{card_id}' in the library")
        return StoredCard(Card.model_validate_json(row[0]), row[1], row[2], row[3], row[4], row[5])

    def list_cards(self, *, include_retired: bool = False) -> list[StoredCard]:
        sql = "SELECT card_id FROM kn_card"
        if not include_retired:
            sql += " WHERE retired_at IS NULL"
        ids = [r[0] for r in self.conn.execute(sql + " ORDER BY card_id").fetchall()]
        return [self.get_card(i) for i in ids]

    def update_card(self, card: Card, *, actor: str, reason: str) -> dict[str, dict[str, Any]]:
        """Replace a card's content, recording what changed. Returns the changes."""
        with self._tx():
            current = self.get_card(card.id)
            changes = diff_cards(current.card, card)
            if not changes:
                return {}
            version = current.version + 1
            self.conn.execute(
                "UPDATE kn_card SET kind=?, title=?, title_norm=?, status=?, card=?, version=?, "
                "updated_at=? WHERE card_id=?",
                (
                    card.kind,
                    card.title,
                    normalise_title(card.title),
                    card.status,
                    card.model_dump_json(),
                    version,
                    utc_now().isoformat(),
                    card.id,
                ),
            )
            self._write_version(card, version, actor, reason, changes)
            self._index(card)
            self.log(
                "card_updated",
                card.id,
                {"reason": reason, "version": version, "fields": sorted(changes)},
                actor=actor,
            )
        return changes

    def versions(self, card_id: str) -> list[dict[str, Any]]:
        self.get_card(card_id)
        rows = self.conn.execute(
            "SELECT version, at, actor, reason, changes FROM kn_card_version "
            "WHERE card_id = ? ORDER BY version",
            (card_id,),
        ).fetchall()
        return [
            {
                "version": r[0],
                "at": r[1],
                "actor": r[2],
                "reason": r[3],
                "changes": json.loads(r[4]),
            }
            for r in rows
        ]

    def set_status(self, card_id: str, status: CardStatus, *, actor: str, note: str = "") -> Card:
        card = self.get_card(card_id).card
        updated = Card.model_validate({**card.model_dump(), "status": status})
        self.update_card(updated, actor=actor, reason=f"status -> {status}. {note}".strip())
        return updated

    def record_test(self, card_id: str, hypothesis_id: str, *, actor: str) -> Card:
        """Link a hypothesis that tests this card; the card becomes ``tested``."""
        card = self.get_card(card_id).card
        tests = list(dict.fromkeys([*card.our_tests, hypothesis_id]))
        updated = Card.model_validate({**card.model_dump(), "our_tests": tests, "status": "tested"})
        self.update_card(updated, actor=actor, reason=f"tested by {hypothesis_id}")
        return updated

    def retire(self, card_id: str, *, reason: str, actor: str) -> None:
        if not reason.strip():
            raise KnowledgeError("retiring a card needs a reason")
        with self._tx():
            stored = self.get_card(card_id)
            if stored.retired:
                return
            self.conn.execute(
                "UPDATE kn_card SET retired_at = ?, retired_reason = ? WHERE card_id = ?",
                (utc_now().isoformat(), reason, card_id),
            )
            self.log("card_retired", card_id, {"reason": reason}, actor=actor)

    def set_source_tier(
        self, card_id: str, source_index: int, tier: Tier, *, reason: str, actor: str
    ) -> Card:
        card = self.get_card(card_id).card
        if not 0 <= source_index < len(card.sources):
            raise KnowledgeError(f"{card_id} has no source #{source_index}")
        data = card.model_dump()
        old = data["sources"][source_index]["tier"]
        data["sources"][source_index]["tier"] = tier
        updated = Card.model_validate(data)
        with self._tx():
            self.update_card(updated, actor=actor, reason=f"tier {old} -> {tier}: {reason}")
            self.log(
                "tier_changed",
                card_id,
                {"source": source_index, "old": old, "new": tier, "reason": reason},
                actor=actor,
            )
        return updated

    # -- de-duplication --------------------------------------------------------------------

    def find_duplicate(
        self,
        *,
        title: str,
        authors: Sequence[str] = (),
        doi: str | None = None,
        arxiv: str | None = None,
        sha256: str | None = None,
    ) -> DuplicateMatch | None:
        """An existing card for the same work: by content hash, DOI, arXiv id, then title."""
        for key_type, value, reason in (
            ("sha256", sha256, "content_hash"),
            ("doi", normalise_doi(doi), "doi"),
            ("arxiv", arxiv_key(arxiv), "arxiv"),
        ):
            if value:
                row = self.conn.execute(
                    "SELECT card_id FROM kn_card_key WHERE key_type = ? AND key_value = ? "
                    "ORDER BY card_id LIMIT 1",
                    (key_type, value),
                ).fetchone()
                if row:
                    return DuplicateMatch(row[0], reason)  # type: ignore[arg-type]
        if not normalise_title(title):
            return None
        best: DuplicateMatch | None = None
        for card_id, other_title, raw in self.conn.execute(
            "SELECT card_id, title, card FROM kn_card ORDER BY card_id"
        ).fetchall():
            sim = title_similarity(title, other_title)
            if sim < TITLE_THRESHOLD or (best and sim <= best.similarity):
                continue
            other = Card.model_validate_json(raw)
            others = [a for s in other.sources for a in s.authors]
            if authors_compatible(list(authors), others):
                best = DuplicateMatch(card_id, "title", sim)
        return best

    # -- sources, quarantine, skipped ------------------------------------------------------

    def source_card(self, sha256: str) -> str | None:
        row = self.conn.execute(
            "SELECT card_id FROM kn_source WHERE sha256 = ?", (sha256,)
        ).fetchone()
        return row[0] if row else None

    def has_source(self, sha256: str) -> bool:
        return (
            self.conn.execute("SELECT 1 FROM kn_source WHERE sha256 = ?", (sha256,)).fetchone()
            is not None
        )

    def record_source(
        self,
        *,
        sha256: str,
        origin: str,
        tier: Tier,
        access: str,
        content_type: str,
        size: int,
        fetched_at: str,
        reference: str = "",
        low_reliability: bool = False,
        card_id: str | None = None,
    ) -> None:
        with self._tx():
            self.conn.execute(
                "INSERT INTO kn_source(sha256, origin, tier, access, content_type, bytes, "
                "fetched_at, reference, low_reliability, card_id) VALUES (?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(sha256) DO UPDATE SET card_id = COALESCE(excluded.card_id, card_id), "
                "reference = CASE WHEN excluded.reference != '' THEN excluded.reference "
                "ELSE reference END",
                (
                    sha256,
                    origin,
                    tier,
                    access,
                    content_type,
                    size,
                    fetched_at,
                    reference,
                    int(low_reliability),
                    card_id,
                ),
            )

    def list_sources(self, *, tier: Tier | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Stored documents as references: hash, origin, tier, access, card. Never content."""
        sql = (
            "SELECT sha256, origin, tier, access, content_type, bytes, fetched_at, reference, "
            "low_reliability, card_id FROM kn_source"
        )
        args: tuple[Any, ...] = ()
        if tier is not None:
            sql += " WHERE tier = ?"
            args = (tier,)
        rows = self.conn.execute(sql + " ORDER BY fetched_at DESC LIMIT ?", (*args, limit))
        quarantined = {
            r[0]
            for r in self.conn.execute(
                "SELECT sha256 FROM kn_quarantine WHERE status = 'quarantined'"
            ).fetchall()
        }
        return [
            {
                "sha256": r[0],
                "origin": r[1],
                "tier": r[2],
                "access": r[3],
                "content_type": r[4],
                "bytes": r[5],
                "fetched_at": r[6],
                "reference": r[7],
                "low_reliability": bool(r[8]),
                "card_id": r[9],
                "quarantined": r[0] in quarantined,
            }
            for r in rows.fetchall()
        ]

    def index_sections(self, sha256: str, card_id: str, sections: Sequence[Section]) -> None:
        with self._tx():
            self.conn.execute("DELETE FROM kn_section_fts WHERE sha256 = ?", (sha256,))
            self.conn.executemany(
                "INSERT INTO kn_section_fts(sha256, card_id, heading, body) VALUES (?,?,?,?)",
                [(sha256, card_id, s.heading, s.body) for s in sections],
            )

    def quarantine(
        self, *, sha256: str, origin: str, tier: Tier, reasons: Sequence[str], actor: str
    ) -> int:
        with self._tx():
            cur = self.conn.execute(
                "INSERT INTO kn_quarantine(sha256, origin, tier, reasons, at, status) "
                "VALUES (?,?,?,?,?, 'quarantined')",
                (sha256, origin, tier, json.dumps(list(reasons)), utc_now().isoformat()),
            )
            qid = int(cur.lastrowid or 0)
            self.log(
                "document_quarantined",
                sha256,
                {"quarantine_id": qid, "origin": origin, "reasons": list(reasons)},
                actor=actor,
            )
        return qid

    def list_quarantine(self, *, open_only: bool = True) -> list[dict[str, Any]]:
        sql = "SELECT quarantine_id, sha256, origin, tier, reasons, at, status, note FROM kn_quarantine"
        if open_only:
            sql += " WHERE status = 'quarantined'"
        return [
            {
                "quarantine_id": r[0],
                "sha256": r[1],
                "origin": r[2],
                "tier": r[3],
                "reasons": json.loads(r[4]),
                "at": r[5],
                "status": r[6],
                "note": r[7],
            }
            for r in self.conn.execute(sql + " ORDER BY quarantine_id").fetchall()
        ]

    def resolve_quarantine(
        self, quarantine_id: int, action: Literal["released", "dismissed"], *, note: str, actor: str
    ) -> dict[str, Any]:
        """The user's decision on a quarantined document. ``released`` lets a later ingest of
        the same bytes proceed; it does not create a card by itself."""
        with self._tx():
            row = self.conn.execute(
                "SELECT sha256, status FROM kn_quarantine WHERE quarantine_id = ?", (quarantine_id,)
            ).fetchone()
            if row is None:
                raise KnowledgeError(f"no quarantine entry {quarantine_id}")
            if row[1] != "quarantined":
                raise KnowledgeError(f"quarantine entry {quarantine_id} is already {row[1]}")
            self.conn.execute(
                "UPDATE kn_quarantine SET status = ?, resolved_at = ?, note = ? "
                "WHERE quarantine_id = ?",
                (action, utc_now().isoformat(), note, quarantine_id),
            )
            self.log(
                f"quarantine_{action}", row[0], {"quarantine_id": quarantine_id, "note": note},
                actor=actor,
            )  # fmt: skip
        return {"quarantine_id": quarantine_id, "sha256": row[0], "status": action}

    def quarantine_state(self, sha256: str) -> str | None:
        """Latest quarantine status of a document: quarantined, released, dismissed or None."""
        row = self.conn.execute(
            "SELECT status FROM kn_quarantine WHERE sha256 = ? ORDER BY quarantine_id DESC LIMIT 1",
            (sha256,),
        ).fetchone()
        return row[0] if row else None

    def record_skipped(self, *, host: str, url: str, verdict: str, reason: str) -> None:
        with self._tx():
            self.conn.execute(
                "INSERT INTO kn_skipped(host, url, verdict, reason, at) VALUES (?,?,?,?,?)",
                (host, url.split("?")[0][:500], verdict, reason, utc_now().isoformat()),
            )

    def list_skipped(self) -> list[dict[str, Any]]:
        """Domains that were asked for but are not on the allow-list, for the user to judge."""
        rows = self.conn.execute(
            "SELECT host, verdict, COUNT(*), MAX(at), MAX(reason) FROM kn_skipped "
            "GROUP BY host, verdict ORDER BY MAX(at) DESC"
        ).fetchall()
        return [
            {"host": r[0], "verdict": r[1], "times": r[2], "last": r[3], "reason": r[4]}
            for r in rows
        ]

    # -- policy changes ------------------------------------------------------------------------

    def block_venue(self, domain: str, *, reason: str, actor: str) -> None:
        self._policy_change("block", domain, None, reason, actor)

    def set_venue_tier(self, domain: str, tier: Tier, *, reason: str, actor: str) -> None:
        if tier == "D":
            raise KnowledgeError("tier D is for user-supplied files, not for venues")
        self._policy_change("set_tier", domain, tier, reason, actor)

    def _policy_change(
        self, action: str, domain: str, tier: str | None, reason: str, actor: str
    ) -> None:
        domain = domain.strip().lower().rstrip(".")
        if not reason.strip():
            raise KnowledgeError("a policy change needs a reason")
        with self._tx():
            self.conn.execute(
                "INSERT INTO kn_policy_change(at, actor, action, domain, tier, reason) "
                "VALUES (?,?,?,?,?,?)",
                (utc_now().isoformat(), actor, action, domain, tier, reason),
            )
            self.log(
                "venue_blocked" if action == "block" else "venue_tier_changed",
                domain,
                {"tier": tier, "reason": reason},
                actor=actor,
            )

    def effective_policy(self, base: SourcePolicy) -> SourcePolicy:
        """The policy file with the user's logged blocks and tier changes applied in order."""
        policy = base
        for action, domain, tier in self.conn.execute(
            "SELECT action, domain, tier FROM kn_policy_change ORDER BY change_id"
        ).fetchall():
            try:
                if action == "block":
                    policy = policy.with_blocked([domain])
                else:
                    policy = policy.with_tier(domain, tier)
            except ValueError as exc:
                raise KnowledgeError(f"logged policy change for '{domain}' is invalid") from exc
        return policy

    # -- seed ----------------------------------------------------------------------------------

    def load_seed_cards(self, *, actor: str = "seed") -> list[str]:
        """Insert the packaged seed cards that are not in the library yet (idempotent)."""
        added: list[str] = []
        for card in load_seed_cards():
            exists = self.conn.execute(
                "SELECT 1 FROM kn_card WHERE card_id = ?", (card.id,)
            ).fetchone()
            if not exists:
                self.add_card(card, actor=actor, reason="hand-written seed card")
                added.append(card.id)
        return added

    # -- retrieval -------------------------------------------------------------------------------

    def search_cards(
        self, query: str, filters: SearchFilters | None = None, *, limit: int = 10
    ) -> SearchResult:
        """Cards matching a free-text query, with tier, year, status and tested flag.

        Ranking is text relevance plus small bonuses for a stronger tier, replication
        evidence and recent evidence. Lower tiers are never dropped by the ranking; when
        ``limit`` cuts the list, the result says how many were left out, by tier.
        """
        f = filters or SearchFilters()
        match = fts_query(query)
        relevance: dict[str, float] = {}
        where: dict[str, set[str]] = {}
        if match is not None:
            for cid, score in self.conn.execute(
                "SELECT card_id, bm25(kn_card_fts, 0.0, 5.0, 1.0) FROM kn_card_fts "
                "WHERE kn_card_fts MATCH ?",
                (match,),
            ).fetchall():
                relevance[cid] = max(relevance.get(cid, 0.0), -float(score))
                where.setdefault(cid, set()).add("card")
            for cid, score in self.conn.execute(
                "SELECT card_id, bm25(kn_section_fts) FROM kn_section_fts "
                "WHERE kn_section_fts MATCH ?",
                (match,),
            ).fetchall():
                relevance[cid] = max(relevance.get(cid, 0.0), -0.5 * float(score))
                where.setdefault(cid, set()).add("source_sections")
        top = max(relevance.values(), default=0.0)
        hits: list[CardHit] = []
        for cid, rel in relevance.items():
            try:
                stored = self.get_card(cid)
            except CardNotFound:
                continue
            card = stored.card
            if stored.retired and not f.include_retired:
                continue
            if f.kind and card.kind != f.kind:
                continue
            if f.tier and card.tier != f.tier:
                continue
            if f.status and card.status != f.status:
                continue
            if f.tested is not None and card.tested != f.tested:
                continue
            if f.asset_class and f.asset_class.lower() not in {
                a.lower() for a in card.asset_classes
            }:
                continue
            if f.year_from is not None and (card.year is None or card.year < f.year_from):
                continue
            if f.year_to is not None and (card.year is None or card.year > f.year_to):
                continue
            evidence_years = [
                int(y) for r in card.replication_evidence for y in _YEAR.findall(r.ref)
            ]
            latest = max([*evidence_years, card.latest_source_year or 0])
            recency = min(1.0, max(0.0, (latest - 1950) / 100.0)) if latest else 0.0
            score = (
                (rel / top if top > 0 else 1.0)
                + 0.20 * _TIER_WEIGHT[card.tier]
                + 0.10 * bool(card.replication_evidence)
                + 0.05 * recency
            )
            hits.append(
                CardHit(
                    card_id=card.id,
                    title=card.title,
                    kind=card.kind,
                    tier=card.tier,
                    year=card.year,
                    status=card.status,
                    tested=card.tested,
                    our_tests=card.our_tests,
                    reference=card.sources[0].ref,
                    claim=card.claim,
                    has_replication_evidence=bool(card.replication_evidence),
                    low_reliability=card.low_reliability,
                    retired=stored.retired,
                    matched_in=sorted(where.get(cid, ())),
                    score=round(score, 4),
                )
            )
        hits.sort(key=lambda h: (-h.score, TIER_ORDER[h.tier], h.card_id))
        shown, rest = hits[:limit], hits[limit:]
        omitted_by_tier: dict[str, int] = {}
        for h in rest:
            omitted_by_tier[h.tier] = omitted_by_tier.get(h.tier, 0) + 1
        if not hits:
            message = NOTHING_RELEVANT
        else:
            message = (
                f"{len(hits)} card(s) matched. Cite cards by id and reference, state each card's "
                "tier, and say when a card is unreviewed."
            )
            if rest:
                message += (
                    f" {len(rest)} lower-ranked card(s) not shown: raise the limit to see them."
                )
        return SearchResult(
            query=query,
            hits=shown,
            matched=len(hits),
            omitted=len(rest),
            omitted_by_tier=omitted_by_tier,
            nothing_relevant=not hits,
            message=message,
        )
