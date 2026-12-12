# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Card schema (docs/07-knowledge.md) and the packaged seed cards."""

from __future__ import annotations

from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from quantlab.knowledge.cards import Card, load_seed_cards

DOC_EXAMPLE = """
id: SC-0113
kind: strategy
title: Short-term reversal and liquidity provision
sources:
  - { ref: A full bibliographic reference to a paper, tier: A, year: 2012, url_or_doi: 10.9999/x, access: full_text, sha256: "%s" }
claim: One or two sentences in our own words stating what is claimed.
mechanism: Why the authors say it exists.
asset_classes: [equities]
markets_and_period: US, 1926-2010
construction:
  universe: common stocks
  signal: last month's return, reversed
  portfolio: long losers, short winners
  rebalancing: monthly
  holding_period: one month
reported_results: [{ metric: monthly long-short return, value: "1.2%%", conditions: gross, sample: full }]
costs_addressed: no
data_required: [daily prices, volume, delisting returns]
known_criticisms: [{ text: weaker in large stocks, ref: another paper (2015) }]
related_cards: [SC-0098]
replication_evidence: [{ ref: someone (2018), finding: weaker after 2000 }]
status: unreviewed
our_tests: []
extraction: { model: m, prompt_version: p1, date: "2026-12-09", page_refs: {claim: [3], construction: [7, 8]} }
""" % ("a" * 64)


def example(**changes: Any) -> dict[str, Any]:
    data = yaml.safe_load(DOC_EXAMPLE)
    data.update(changes)
    return data


def test_the_documented_schema_validates() -> None:
    card = Card.model_validate(example())
    assert card.costs_addressed == "no"  # YAML reads a bare `no` as False
    assert (card.tier, card.year, card.tested) == ("A", 2012, False)
    assert card.sample_period() == (1926, 2010)
    assert card.extraction.page_refs["construction"] == [7, 8]


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "113"},
        {"kind": "blog_post"},
        {"sources": []},
        {"status": "approved"},
        {"related_cards": ["H-2026-0001"]},
        {"unknown_field": 1},
        {"status": "tested", "our_tests": []},
        {"status": "reviewed", "claim": ""},
    ],
)
def test_schema_rejects(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Card.model_validate(example(**changes))


@pytest.mark.parametrize("value", [1.2, 12, None, True])
def test_reported_figures_must_be_strings(value: object) -> None:
    bad = [{"metric": "return", "value": value, "conditions": "gross", "sample": "full"}]
    with pytest.raises(ValidationError):
        Card.model_validate(example(reported_results=bad))


def test_reported_figures_need_conditions() -> None:
    for bad in ({"metric": "r", "value": "1%"}, {"metric": "r", "value": "1%", "conditions": ""}):
        with pytest.raises(ValidationError):
            Card.model_validate(example(reported_results=[bad]))


def test_at_most_one_short_marked_quotation_per_source() -> None:
    data = example()
    data["sources"][0]["quotation"] = {
        "text": "a short definition in the source's words",
        "page": 4,
    }
    card = Card.model_validate(data)
    q = card.sources[0].quotation
    assert q is not None
    assert q.is_quotation is True
    data["sources"][0]["quotation"] = {"text": "word " * 41}
    with pytest.raises(ValidationError, match="at most"):
        Card.model_validate(data)
    data["sources"][0]["quotation"] = {"text": "short", "is_quotation": False}
    with pytest.raises(ValidationError):
        Card.model_validate(data)
    data["sources"][0]["quotation"] = [{"text": "one"}, {"text": "two"}]
    with pytest.raises(ValidationError):
        Card.model_validate(data)


def test_quoted_passages_are_not_allowed_in_summary_fields() -> None:
    passage = (
        'The authors say "returns to this strategy are large and persistent across all subperiods".'
    )
    for changes in ({"claim": passage}, {"mechanism": passage}):
        with pytest.raises(ValidationError, match="own words"):
            Card.model_validate(example(**changes))
    Card.model_validate(example(claim='A so-called "winner minus loser" portfolio earns more.'))


def test_tier_is_the_strongest_among_sources() -> None:
    data = example()
    data["sources"].append(
        {
            "ref": "The working paper version (2010)",
            "tier": "B",
            "year": 2010,
            "access": "abstract_only",
        }
    )
    card = Card.model_validate(data)
    assert (card.tier, card.year, card.latest_source_year) == ("A", 2010, 2012)


# -- seed cards ------------------------------------------------------------------------------


def test_seed_cards_load_and_validate() -> None:
    cards = load_seed_cards()
    assert [c.id for c in cards] == [f"SC-{i:04d}" for i in range(1, 11)]
    kinds = {c.kind for c in cards}
    assert kinds == {"methodology", "stylised_fact", "strategy"}


@pytest.mark.parametrize("card", load_seed_cards(), ids=lambda c: c.id)
def test_seed_card_rules(card: Card) -> None:
    assert card.status == "unreviewed"
    assert card.our_tests == []
    assert "hand-written seed, not extracted from the full text" in card.extraction.note
    assert card.claim
    for s in card.sources:
        assert s.access == "metadata_only"
        assert s.sha256 is None
        assert s.quotation is None
        assert s.url_or_doi
        assert s.url_or_doi.startswith("10.")
        assert s.year
        assert str(s.year) in s.ref
    for r in card.reported_results:
        assert isinstance(r.value, str)
        assert r.conditions
    if card.reported_results:  # figures only where the note says they were checked
        assert "checked against the abstract" in card.extraction.note
    ids = {c.id for c in load_seed_cards()}
    assert set(card.related_cards) <= ids - {card.id}


def test_only_the_verified_seed_card_reports_figures() -> None:
    with_results = [c.id for c in load_seed_cards() if c.reported_results]
    assert with_results == ["SC-0008"]
