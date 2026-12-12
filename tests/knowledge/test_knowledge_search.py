# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Retrieval over cards with FTS5: fields returned, ranking, filters, the empty answer."""

from __future__ import annotations

from typing import Any

from quantlab.knowledge.cards import Card
from quantlab.knowledge.store import NOTHING_RELEVANT, KnowledgeStore, SearchFilters, fts_query


def card(n: int, tier: str = "B", *, title: str = "Carry in test currencies", **kw: Any) -> Card:
    data: dict[str, Any] = {
        "id": f"SC-{n:04d}",
        "kind": "strategy",
        "title": title,
        "sources": [
            {
                "ref": f"Author {n} (2015). {title}.",
                "tier": tier,
                "year": 2015,
                "access": "abstract_only",
            }
        ],
        "claim": "High-yield test currencies outperform low-yield ones.",
        "asset_classes": ["currencies"],
        "extraction": {"model": "test"},
    }
    data.update(kw)
    return Card.model_validate(data)


def test_hits_carry_tier_year_status_and_tested_flag(store: KnowledgeStore) -> None:
    store.add_card(card(1, "A"), actor="t")
    store.add_card(card(2, "C", status="tested", our_tests=["H-2026-0007"]), actor="t")
    result = store.search_cards("carry currencies")
    assert not result.nothing_relevant
    by_id = {h.card_id: h for h in result.hits}
    a, c = by_id["SC-0001"], by_id["SC-0002"]
    assert (a.tier, a.year, a.status, a.tested) == ("A", 2015, "unreviewed", False)
    assert (c.tier, c.status, c.tested, c.our_tests) == ("C", "tested", True, ["H-2026-0007"])
    assert a.reference.startswith("Author 1 (2015)")
    assert "tier" in result.message
    assert "unreviewed" in result.message


def test_ranking_prefers_higher_tier_but_never_hides_lower_tiers(store: KnowledgeStore) -> None:
    for n, tier in enumerate(["D", "C", "B", "A"], start=1):
        store.add_card(card(n, tier), actor="t")
    result = store.search_cards("carry currencies")
    assert [h.tier for h in result.hits] == ["A", "B", "C", "D"]
    assert result.matched == 4
    cut = store.search_cards("carry currencies", limit=2)
    assert [h.tier for h in cut.hits] == ["A", "B"]
    assert (cut.omitted, cut.omitted_by_tier) == (2, {"C": 1, "D": 1})
    assert "not shown" in cut.message


def test_ranking_prefers_replication_evidence_and_recent_evidence(store: KnowledgeStore) -> None:
    store.add_card(card(1), actor="t")
    store.add_card(
        card(2, replication_evidence=[{"ref": "Replicator (2021)", "finding": "holds, weaker"}]),
        actor="t",
    )
    assert [h.card_id for h in store.search_cards("carry currencies").hits] == [
        "SC-0002",
        "SC-0001",
    ]
    assert store.search_cards("carry currencies").hits[0].has_replication_evidence


def test_relevance_still_dominates_tier(store: KnowledgeStore) -> None:
    store.add_card(
        card(1, "A", title="Value in test equities", claim="Cheap stocks outperform."), actor="t"
    )
    store.add_card(
        card(2, "D", title="Barley weekday drift", claim="Barley rises on Tuesday."), actor="t"
    )
    assert store.search_cards("barley tuesday drift").hits[0].card_id == "SC-0002"


def test_filters(store: KnowledgeStore) -> None:
    store.add_card(card(1, "A"), actor="t")
    store.add_card(card(2, "C", kind="methodology", asset_classes=[]), actor="t")
    store.add_card(card(3, "B", status="tested", our_tests=["H-1"]), actor="t")

    def ids(**f: Any) -> list[str]:
        return sorted(h.card_id for h in store.search_cards("carry", SearchFilters(**f)).hits)

    assert ids(tier="A") == ["SC-0001"]
    assert ids(kind="methodology") == ["SC-0002"]
    assert ids(tested=True) == ["SC-0003"]
    assert ids(status="unreviewed") == ["SC-0001", "SC-0002"]
    assert ids(asset_class="Currencies") == ["SC-0001", "SC-0003"]
    assert ids(year_from=2016) == []
    store.retire("SC-0001", reason="test", actor="t")
    assert ids() == ["SC-0002", "SC-0003"]
    assert ids(include_retired=True) == ["SC-0001", "SC-0002", "SC-0003"]


def test_empty_result_says_the_library_has_nothing(store: KnowledgeStore) -> None:
    store.add_card(card(1), actor="t")
    for query in ("zebra migration patterns", "the of and", "???"):
        result = store.search_cards(query)
        assert result.nothing_relevant
        assert result.hits == []
        assert result.message == NOTHING_RELEVANT
    assert "do not answer from general memory" in NOTHING_RELEVANT


def test_all_card_fields_are_searchable_and_updates_reindex(store: KnowledgeStore) -> None:
    c = card(1, mechanism="Compensation for crash exposure", data_required=["forward points"])
    store.add_card(c, actor="t")
    assert store.search_cards("crash exposure").matched == 1
    assert store.search_cards("forward points").matched == 1
    assert store.search_cards("author 2015").matched == 1
    updated = Card.model_validate({**c.model_dump(), "mechanism": "Funding liquidity spirals"})
    store.update_card(updated, actor="t", reason="edit")
    assert store.search_cards("crash exposure").nothing_relevant
    assert store.search_cards("funding liquidity").matched == 1


def test_query_text_cannot_inject_fts_syntax(store: KnowledgeStore) -> None:
    store.add_card(card(1), actor="t")
    assert fts_query('carry" OR title:* NEAR(') == '"carry" OR "title" OR "near"'
    for q in ('"', "carry AND (", "NOT *", "title:carry^2", "a" * 500):
        store.search_cards(q)  # must not raise


def test_seed_library_answers_methodology_questions(store: KnowledgeStore) -> None:
    store.load_seed_cards()
    top = store.search_cards("publication decay of return predictors").hits[0]
    assert (top.card_id, top.tier, top.status, top.tested) == ("SC-0008", "A", "unreviewed", False)
    hits = store.search_cards("momentum", SearchFilters(kind="strategy")).hits
    assert {h.card_id for h in hits} == {"SC-0009", "SC-0010"}
    assert store.search_cards("data snooping bootstrap").hits[0].card_id in {"SC-0001", "SC-0002"}
