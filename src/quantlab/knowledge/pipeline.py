# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Ingestion pipeline (docs/07-knowledge.md).

fetch -> store under ``sources/<sha256>`` -> text extraction -> screen for text addressed
to an AI -> structured extraction (no tools) -> validation -> card draft ->
de-duplication -> stored as ``unreviewed``.

A document that trips the screen, or that the extractor flags, is quarantined for the
user: no card is created or changed, and the extractor is not called on a document the
deterministic screen already flagged. Outcomes carry identifiers and reasons, never
document text.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from quantlab.clock import utc_now
from quantlab.knowledge.cards import Card, CardKind, ExtractionInfo, SourceRef
from quantlab.knowledge.dedup import normalise_doi
from quantlab.knowledge.errors import (
    ExtractionError,
    FetchError,
    PolicyRefusal,
    TextExtractionError,
)
from quantlab.knowledge.extract import ExtractedCard, Extractor, RuleBasedExtractor
from quantlab.knowledge.fetch import (
    ArxivFetcher,
    FetchedDocument,
    Fetcher,
    LocalFolderFetcher,
    UrlFetcher,
    arxiv_id_from_url,
)
from quantlab.knowledge.pdf import default_pdf_extractor
from quantlab.knowledge.policy import SourcePolicy, load_policy
from quantlab.knowledge.screening import screen_text
from quantlab.knowledge.store import KnowledgeStore
from quantlab.knowledge.text import (
    HTML_TYPES,
    PdfTextExtractor,
    decode,
    extract_text,
    segment_sections,
)

IngestStatus = Literal[
    "created",
    "merged",
    "duplicate",
    "quarantined",
    "refused",
    "skipped",
    "stored_no_text",
    "failed",
]
VERBATIM_RUN = 12
_CONTENT_FIELDS = (
    "claim",
    "mechanism",
    "asset_classes",
    "markets_and_period",
    "construction",
    "reported_results",
    "data_required",
    "known_criticisms",
    "replication_evidence",
)


@dataclass(frozen=True)
class IngestOutcome:
    """What happened to one document. Identifiers and reasons only; never document text."""

    status: IngestStatus
    message: str
    card_id: str | None = None
    sha256: str | None = None
    tier: str | None = None
    quarantine_id: int | None = None
    reasons: tuple[str, ...] = ()
    changes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["reasons"] = list(self.reasons)
        out["changed_fields"] = sorted(out.pop("changes"))
        return out


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def strip_verbatim(extracted: ExtractedCard, document_text: str) -> tuple[ExtractedCard, list[str]]:
    """Blank any summary field that reproduces a run of ``VERBATIM_RUN`` words of the source.

    Cards are summaries in our own words; the single marked quotation is the only place
    source wording may be kept. Returns the cleaned card and the names of removed fields.
    """
    grams = _ngrams(_words(document_text), VERBATIM_RUN)
    if not grams:
        return extracted, []

    def copied(value: str) -> bool:
        return bool(_ngrams(_words(value), VERBATIM_RUN) & grams)

    data = extracted.model_dump()
    removed: list[str] = []
    for name in ("claim", "mechanism", "markets_and_period"):
        if copied(data[name]):
            data[name] = ""
            removed.append(name)
    for name, value in data["construction"].items():
        if copied(value):
            data["construction"][name] = ""
            removed.append(f"construction.{name}")
    for name, key in (("known_criticisms", "text"), ("replication_evidence", "finding")):
        kept = [item for item in data[name] if not copied(item[key])]
        if len(kept) != len(data[name]):
            data[name] = kept
            removed.append(name)
    return ExtractedCard.model_validate(data), removed


def _reference(x: ExtractedCard, origin: str) -> str:
    authors = ", ".join(x.authors) if x.authors else "Unknown author"
    year = f" ({x.year})" if x.year else " (n.d.)"
    venue = f" {x.venue}." if x.venue else ""
    where = "" if origin.startswith("file:") else f" [{origin}]"
    return f"{authors}{year}. {x.title}.{venue}{where}"


def _screen_reasons(*texts: str) -> list[str]:
    rules: dict[str, None] = {}
    for t in texts:
        for finding in screen_text(t):
            rules[finding.rule] = None
    return list(rules)


class Ingestor:
    def __init__(
        self,
        store: KnowledgeStore,
        policy: SourcePolicy,
        sources_dir: Path,
        *,
        extractor: Extractor | None = None,
        pdf: PdfTextExtractor | None = None,
    ) -> None:
        self.store = store
        self.policy = policy
        self.sources_dir = Path(sources_dir)
        self.extractor: Extractor = extractor or RuleBasedExtractor()
        self.pdf = pdf

    # -- entry points -------------------------------------------------------------------------

    def ingest_url(
        self, url: str, *, fetcher: Fetcher | None = None, actor: str = "user"
    ) -> IngestOutcome:
        """Ingest by URL. The policy is consulted before any request is made."""
        decision = self.policy.classify(url)
        if decision.verdict == "invalid":
            return IngestOutcome("refused", f"URL refused: {decision.reason}.")
        assert decision.host is not None
        if decision.verdict == "unknown":
            self.store.record_skipped(
                host=decision.host, url=url, verdict="unknown", reason=decision.reason
            )
            return IngestOutcome(
                "skipped",
                f"{decision.reason}. Nothing was fetched. The domain is listed for the user "
                "to allow (edit the source policy) or ignore; the user can also supply the "
                "document as a file.",
            )
        if decision.verdict in ("excluded", "blocked", "metadata_only"):
            self.store.record_skipped(
                host=decision.host, url=url, verdict=decision.verdict, reason=decision.reason
            )
            return IngestOutcome("refused", f"{decision.reason}. Nothing was fetched.")
        assert decision.rule is not None
        if decision.rule.api == "arxiv":
            arxiv_id = arxiv_id_from_url(url)
            if arxiv_id is None:
                return IngestOutcome(
                    "refused", "arXiv is reached through its API: give an arXiv abstract URL or id."
                )
            return self.ingest_arxiv(arxiv_id, actor=actor)
        try:
            doc = (fetcher or UrlFetcher(self.policy)).fetch(url)
        except PolicyRefusal as exc:
            return IngestOutcome("refused", str(exc))
        except FetchError as exc:
            return IngestOutcome("failed", f"fetch failed: {exc}")
        return self.ingest_document(doc, actor=actor)

    def ingest_arxiv(
        self, arxiv_id: str, *, fetcher: Fetcher | None = None, actor: str = "user"
    ) -> IngestOutcome:
        try:
            doc = (fetcher or ArxivFetcher(self.policy)).fetch(arxiv_id)
        except PolicyRefusal as exc:
            return IngestOutcome("refused", str(exc))
        except FetchError as exc:
            return IngestOutcome("failed", f"fetch failed: {exc}")
        return self.ingest_document(doc, actor=actor)

    def ingest_file(
        self,
        path: Path,
        *,
        origin_url: str | None = None,
        kind: CardKind | None = None,
        actor: str = "user",
    ) -> IngestOutcome:
        """Ingest a user-supplied file as tier D. ``origin_url`` only labels where the user
        says it came from (an excluded venue gets a low-reliability flag); it is not fetched."""
        path = Path(path)
        try:
            doc = LocalFolderFetcher(path.parent, max_bytes=self.policy.fetch.max_bytes).fetch(
                path.name
            )
        except FetchError as exc:
            return IngestOutcome("failed", str(exc))
        meta = dict(doc.metadata)
        low = False
        if origin_url:
            verdict = self.policy.classify(origin_url).verdict
            low = verdict in ("excluded", "blocked")
            meta["stated_origin_verdict"] = verdict
        if kind:
            meta["kind"] = kind
        return self.ingest_document(
            dataclasses.replace(doc, metadata=meta, low_reliability=low), actor=actor
        )

    def ingest_folder(self, folder: Path, *, actor: str = "user") -> list[IngestOutcome]:
        """Ingest every supported file in a watched folder (already-known files are no-ops)."""
        return [
            self.ingest_file(Path(folder) / name, actor=actor)
            for name in LocalFolderFetcher(folder).list_files()
        ]

    # -- the pipeline ---------------------------------------------------------------------------

    def _save(self, doc: FetchedDocument) -> None:
        self.sources_dir.mkdir(parents=True, exist_ok=True)
        target = self.sources_dir / doc.sha256
        if not target.exists():
            tmp = target.with_suffix(f".tmp{os.getpid()}")
            tmp.write_bytes(doc.content)
            tmp.chmod(0o600)
            os.replace(tmp, target)

    def _quarantine(self, doc: FetchedDocument, reasons: list[str], actor: str) -> IngestOutcome:
        qid = self.store.quarantine(
            sha256=doc.sha256, origin=doc.origin, tier=doc.tier, reasons=reasons, actor=actor
        )
        return IngestOutcome(
            "quarantined",
            "The document contains text that reads as instructions to an AI system. It is "
            "quarantined for the user; no card was created and nothing in it was acted on.",
            sha256=doc.sha256,
            tier=doc.tier,
            quarantine_id=qid,
            reasons=tuple(reasons),
        )

    def ingest_document(self, doc: FetchedDocument, *, actor: str = "user") -> IngestOutcome:
        sha = doc.sha256
        store = self.store
        existing = store.source_card(sha)
        if existing is not None:
            return IngestOutcome(
                "duplicate",
                f"This exact document is already in the library as {existing}.",
                card_id=existing,
                sha256=sha,
                tier=doc.tier,
            )
        state = store.quarantine_state(sha)
        if state == "quarantined":
            return IngestOutcome(
                "quarantined",
                "This document is already quarantined and waits for the user's decision.",
                sha256=sha,
                tier=doc.tier,
            )
        if state == "dismissed":
            return IngestOutcome(
                "refused", "The user dismissed this document from quarantine.", sha256=sha
            )
        released = state == "released"
        self._save(doc)
        store.record_source(
            sha256=sha,
            origin=doc.origin,
            tier=doc.tier,
            access=doc.access,
            content_type=doc.content_type,
            size=len(doc.content),
            fetched_at=doc.fetched_at.isoformat(),
            low_reliability=doc.low_reliability,
        )
        try:
            extracted_text = extract_text(
                doc.content, doc.content_type, charset=doc.charset, pdf=self.pdf
            )
        except TextExtractionError as exc:
            store.log("text_extraction_failed", sha, {"error": str(exc)}, actor=actor)
            return IngestOutcome(
                "stored_no_text",
                f"Document stored, but no card was drafted: {exc}.",
                sha256=sha,
                tier=doc.tier,
            )
        text = extracted_text.text
        metadata: dict[str, Any] = {**extracted_text.metadata, **doc.metadata}

        if not released:
            raw = decode(doc.content, doc.charset) if doc.content_type in HTML_TYPES else ""
            reasons = _screen_reasons(text, raw, json.dumps(metadata, default=str))
            if reasons:
                return self._quarantine(doc, [f"screen:{r}" for r in reasons], actor)

        try:
            extracted = self.extractor.extract(text, metadata)
        except ExtractionError as exc:
            store.log("extraction_failed", sha, {"error": str(exc)}, actor=actor)
            return IngestOutcome("failed", f"extraction failed: {exc}", sha256=sha, tier=doc.tier)
        if not released:
            if extracted.suspicious_content:
                return self._quarantine(doc, ["extractor:suspicious_content"], actor)
            echoed = _screen_reasons(extracted.model_dump_json())
            if echoed:
                return self._quarantine(doc, [f"extractor_output:{r}" for r in echoed], actor)
        extracted, removed = strip_verbatim(extracted, text)

        notes = [extracted.note] if extracted.note else []
        truncated = metadata.get("pdf_truncated")
        if truncated:
            notes.append(
                f"Only part of the PDF was read ({truncated}); the card may miss later sections."
            )
        if removed:
            notes.append("Removed for reproducing source text: " + ", ".join(removed) + ".")
        if released:
            notes.append(
                "Document was quarantined for instruction-like text and released by the user."
            )
        if doc.low_reliability:
            notes.append("User-supplied from an excluded venue type: low reliability.")
        title = (
            extracted.title.strip()
            if len(extracted.title.strip()) >= 3
            else f"Untitled ({sha[:8]})"
        )
        extracted = extracted.model_copy(update={"title": title})
        doi = normalise_doi(extracted.doi)
        url_or_doi = doi or metadata.get("url") or None
        source = SourceRef(
            ref=_reference(extracted, doc.origin),
            tier=doc.tier,
            year=extracted.year,
            authors=tuple(extracted.authors),
            url_or_doi=str(url_or_doi) if url_or_doi else None,
            access=doc.access,
            sha256=sha,
            version=str(metadata.get("version") or ""),
            low_reliability=doc.low_reliability,
            commercial_interest=doc.commercial_interest,
            quotation=extracted.quotation,
        )
        info = ExtractionInfo(
            model=self.extractor.name,
            prompt_version=self.extractor.prompt_version,
            date=utc_now().date().isoformat(),
            page_refs=extracted.page_refs,
            note=" ".join(notes),
        )
        match = store.find_duplicate(
            title=title, authors=extracted.authors, doi=doi, arxiv=doc.origin
        )
        if match is None:
            card = Card(
                id=store.next_card_id(),
                kind=extracted.kind,
                title=title,
                sources=[source],
                claim=extracted.claim,
                mechanism=extracted.mechanism,
                asset_classes=extracted.asset_classes,
                markets_and_period=extracted.markets_and_period,
                construction=extracted.construction,
                reported_results=extracted.reported_results,
                costs_addressed=extracted.costs_addressed,
                data_required=extracted.data_required,
                known_criticisms=extracted.known_criticisms,
                replication_evidence=extracted.replication_evidence,
                status="unreviewed",
                extraction=info,
            )
            store.add_card(card, actor=actor, reason=f"ingested {doc.origin}")
            outcome = IngestOutcome(
                "created",
                f"Card {card.id} drafted as unreviewed (tier {doc.tier}, {doc.access}).",
                card_id=card.id,
                sha256=sha,
                tier=doc.tier,
            )
        else:
            current = store.get_card(match.card_id).card
            data = current.model_dump()
            data["sources"].append(source.model_dump())
            new = extracted.model_dump()
            content_changed = False
            for name in _CONTENT_FIELDS:
                value = new[name]
                empty = not any(value.values()) if isinstance(value, dict) else not value
                if not empty and value != data[name]:
                    data[name] = value
                    content_changed = True
            if extracted.costs_addressed != "unknown" and (
                extracted.costs_addressed != data["costs_addressed"]
            ):
                data["costs_addressed"] = extracted.costs_addressed
                content_changed = True
            if content_changed:
                data["extraction"] = info.model_dump()
                if data["status"] == "reviewed":
                    data["status"] = "unreviewed"  # the review no longer covers the content
            merged = Card.model_validate(data)
            changes = store.update_card(
                merged,
                actor=actor,
                reason=f"merged {doc.origin} (same work by {match.reason}); both references kept",
            )
            outcome = IngestOutcome(
                "merged",
                f"Same work as {merged.id} (matched by {match.reason}): reference added"
                + (", card content updated and what changed recorded." if content_changed else "."),
                card_id=merged.id,
                sha256=sha,
                tier=doc.tier,
                changes=changes,
            )
        assert outcome.card_id is not None
        store.record_source(
            sha256=sha,
            origin=doc.origin,
            tier=doc.tier,
            access=doc.access,
            content_type=doc.content_type,
            size=len(doc.content),
            fetched_at=doc.fetched_at.isoformat(),
            reference=source.ref,
            low_reliability=doc.low_reliability,
            card_id=outcome.card_id,
        )
        store.index_sections(sha, outcome.card_id, segment_sections(text))
        return outcome


def user_policy_path(home: Path) -> Path:
    return Path(home) / "source_policy.yaml"


def open_ingestor(
    conn: sqlite3.Connection,
    home: Path,
    *,
    extractor: Extractor | None = None,
    pdf: PdfTextExtractor | None = None,
    seed: bool = True,
) -> Ingestor:
    """The library for a quantlab home: the user's policy file if present (else the packaged
    default) with logged blocks and tier changes applied, seed cards loaded once. PDFs are
    read with pypdf when the optional ``pdf`` extra is installed."""
    store = KnowledgeStore(conn)
    path = user_policy_path(home)
    policy = store.effective_policy(load_policy(path if path.exists() else None))
    if seed:
        store.load_seed_cards()
    return Ingestor(
        store,
        policy,
        Path(home) / "sources",
        extractor=extractor,
        pdf=pdf or default_pdf_extractor(),
    )
