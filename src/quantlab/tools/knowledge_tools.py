# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Knowledge tools: search and read cards, list sources, ingest, draft a hypothesis.

Results are cards and references only. No tool returns the text of a stored document;
stored documents are for the user's own research use (docs/07-knowledge.md).

``knowledge_ingest`` is the one tool that accepts a URL. The URL is judged by the source
policy on the server side before any request is made (and again after every redirect);
a model cannot reach a domain that is not on the user's allow-list through it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quantlab.domain.timeutil import parse_utc
from quantlab.engines.backtest.signals import SIGNALS
from quantlab.knowledge.cards import CardKind, CardStatus
from quantlab.knowledge.draft import DatasetInfo, draft_hypothesis
from quantlab.knowledge.errors import KnowledgeError
from quantlab.knowledge.extract import Extractor
from quantlab.knowledge.pipeline import Ingestor, open_ingestor
from quantlab.knowledge.policy import Tier
from quantlab.knowledge.store import SearchFilters, StoredCard
from quantlab.research.context import ResearchContext
from quantlab.tools.registry import Tool, ToolRegistry

SOURCED_NOTE = (
    "Figures under reported_results are claims by the source under its own conditions, "
    "never our findings. Cite cards by id and reference, with tier and status."
)


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchIn(_In):
    query: str = Field(min_length=2, max_length=300)
    kind: CardKind | None = None
    tier: Tier | None = None
    status: CardStatus | None = None
    asset_class: str | None = Field(default=None, max_length=60)
    tested: bool | None = None
    limit: int = Field(default=10, ge=1, le=50)


class CardIn(_In):
    card_id: str = Field(pattern=r"^SC-\d{4,}$")


class SourcesIn(_In):
    tier: Tier | None = None
    limit: int = Field(default=50, ge=1, le=200)


class IngestIn(_In):
    url: str | None = Field(
        default=None, max_length=2000, description="https URL on an allow-listed domain"
    )
    arxiv_id: str | None = Field(
        default=None, max_length=40, description="arXiv identifier such as 2504.20339"
    )

    @model_validator(mode="after")
    def _one(self) -> IngestIn:
        if (self.url is None) == (self.arxiv_id is None):
            raise ValueError("give exactly one of 'url' or 'arxiv_id'")
        return self


class DraftIn(_In):
    card_id: str = Field(pattern=r"^SC-\d{4,}$")
    dataset: str
    decisions: dict[str, Any] = Field(
        default_factory=dict,
        description="the user's choices as a partial hypothesis spec (family, experiment.signal, "
        "experiment.portfolio, experiment.costs, primary_metric, test, minimum_effect, "
        "baseline_description, kill_criteria, ...)",
    )


def _card_view(stored: StoredCard) -> dict[str, Any]:
    card = stored.card
    out: dict[str, Any] = {
        "card": card.model_dump(mode="json"),
        "tier": card.tier,
        "year": card.year,
        "tested": card.tested,
        "version": stored.version,
        "retired": stored.retired,
        "note": SOURCED_NOTE,
    }
    if stored.retired:
        out["retired_reason"] = stored.retired_reason
    if card.status == "unreviewed":
        out["warning"] = (
            f"{card.id} is unreviewed: tell the user when relying on it. Its fields have not "
            "been checked against the source."
        )
    if card.low_reliability:
        out["low_reliability"] = "user-supplied from an excluded venue type"
    return out


def _as_utc(value: Any) -> datetime:
    return value if isinstance(value, datetime) else parse_utc(str(value))


def dataset_info(ctx: ResearchContext, dataset: str) -> DatasetInfo:
    card = ctx.store.card(dataset)
    cov = card.coverage
    if "first" not in cov:
        raise KnowledgeError(f"dataset '{dataset}' has no recorded coverage")
    return DatasetInfo(
        dataset=dataset,
        asset_class=card.asset_class,
        source=card.source,
        frequency=card.frequency,
        first=_as_utc(cov["first"]),
        last=_as_utc(cov["last"]) if "last" in cov else None,
        holdout_start=ctx.store.holdout_start(dataset),
        instruments=cov.get("instruments"),
        survivorship_free=card.survivorship_free,
        knowledge_time_assumed=card.knowledge_time_assumed,
        synthetic=card.synthetic,
    )


def register(registry: ToolRegistry, *, extractor: Extractor | None = None) -> None:
    """Add the knowledge tools. ``extractor`` is the extraction model port; without one the
    deterministic rule-based fallback is used (bibliographic fields only)."""

    def lib(ctx: ResearchContext) -> Ingestor:
        return open_ingestor(ctx.conn, ctx.settings.home, extractor=extractor)

    def search(ctx: ResearchContext, a: SearchIn, who: str) -> dict[str, Any]:
        filters = SearchFilters(
            kind=a.kind, tier=a.tier, status=a.status, asset_class=a.asset_class, tested=a.tested
        )
        return lib(ctx).store.search_cards(a.query, filters, limit=a.limit).model_dump(mode="json")

    def get_card(ctx: ResearchContext, a: CardIn, who: str) -> dict[str, Any]:
        return _card_view(lib(ctx).store.get_card(a.card_id))

    def list_sources(ctx: ResearchContext, a: SourcesIn, who: str) -> dict[str, Any]:
        library = lib(ctx)
        return {
            "sources": library.store.list_sources(tier=a.tier, limit=a.limit),
            "skipped_domains": library.store.list_skipped(),
            "quarantined": len(library.store.list_quarantine()),
            "note": "References only. Stored documents are private to the user and are not served.",
        }

    def ingest(ctx: ResearchContext, a: IngestIn, who: str) -> dict[str, Any]:
        if ctx.settings.private:
            raise KnowledgeError(
                "QUANTLAB_PRIVATE is set: outbound requests are disabled. The user can supply "
                "the document as a file."
            )
        library = lib(ctx)
        if a.arxiv_id is not None:
            outcome = library.ingest_arxiv(a.arxiv_id, actor=who)
        else:
            assert a.url is not None
            outcome = library.ingest_url(a.url, actor=who)
        out = outcome.to_dict()
        if outcome.card_id:
            out["next"] = "knowledge_get_card; the card is unreviewed until the user reviews it"
        return out

    def draft(ctx: ResearchContext, a: DraftIn, who: str) -> dict[str, Any]:
        stored = lib(ctx).store.get_card(a.card_id)
        result = draft_hypothesis(
            stored.card,
            dataset_info(ctx, a.dataset),
            signals={name: d.description for name, d in SIGNALS.items()},
            decisions=a.decisions,
            retired=stored.retired,
        )
        out = result.to_dict()
        out["next"] = (
            "hypothesis_draft with the completed spec"
            if result.complete
            else "ask the user for every field under 'missing'; do not choose them yourself"
        )
        return out

    add = registry.register
    add(
        Tool(
            "knowledge_search",
            "Search the library of strategy and methodology cards. Returns cards with tier, "
            "year, status and whether we have tested them; never source text. If "
            "nothing_relevant is true, say the library has nothing and do not answer from "
            "memory as if sourced. Free.",
            SearchIn,
            search,
            "read",
        )
    )
    add(
        Tool(
            "knowledge_get_card",
            "One card in full: claim, construction, the source's reported figures (as claims "
            "by the source), references, tier and status. Free.",
            CardIn,
            get_card,
            "read",
        )
    )
    add(
        Tool(
            "knowledge_list_sources",
            "List stored source documents as references (hash, origin, tier, access, card), "
            "plus domains that were skipped because they are not on the allow-list. Free.",
            SourcesIn,
            list_sources,
            "read",
        )
    )
    add(
        Tool(
            "knowledge_ingest",
            "Fetch one document from an allow-listed domain (https URL) or arXiv (identifier) "
            "and draft an unreviewed card. Domains outside the user's source policy are "
            "refused before any request. Makes network requests; rate-limited per domain.",
            IngestIn,
            ingest,
            "network",
        )
    )
    add(
        Tool(
            "hypothesis_draft_from_card",
            "Draft a hypothesis skeleton from a strategy card mapped onto a dataset. Lists "
            "every difference from the source and the fields the user must still decide "
            "(minimum effect, costs, metric, test...). Records nothing and runs nothing. Free.",
            DraftIn,
            draft,
            "read",
        )
    )
