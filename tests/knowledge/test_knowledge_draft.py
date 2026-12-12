# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""From a strategy card to a draft hypothesis: skeleton, differences, holdout note,
required inputs; a full spec only once the user has decided everything."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from researchkit import baseline, experiment, make_ctx, planted

from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.knowledge.cards import Card, load_seed_cards
from quantlab.knowledge.draft import REQUIRED, DatasetInfo, draft_hypothesis, holdout_note
from quantlab.knowledge.errors import KnowledgeError
from quantlab.research.context import ResearchContext
from quantlab.tools import knowledge_tools
from quantlab.tools.registry import ToolRegistry

SEED = {c.id: c for c in load_seed_cards()}
MOMENTUM = SEED["SC-0009"]


def info(holdout: str = "2021-01-01", **kw: Any) -> DatasetInfo:
    base: dict[str, Any] = {
        "dataset": "toy_equities",
        "asset_class": "equities",
        "source": "Test vendor",
        "frequency": "1d",
        "first": datetime(2005, 1, 3, tzinfo=UTC),
        "holdout_start": datetime.fromisoformat(holdout).replace(tzinfo=UTC),
        "instruments": 50,
    }
    base.update(kw)
    return DatasetInfo(**base)


def card_with(**changes: Any) -> Card:
    return Card.model_validate({**MOMENTUM.model_dump(), **changes})


def test_skeleton_from_card_lists_what_the_user_must_decide() -> None:
    draft = draft_hypothesis(MOMENTUM, info(), signals={"momentum": "x", "reversal": "y"})
    assert not draft.complete
    assert draft.spec is None
    sk = draft.skeleton
    assert sk["published_claim"] is True
    assert sk["source_cards"] == ["SC-0009"]
    assert sk["experiment"]["dataset"] == "toy_equities"
    assert sk["experiment"]["period"] == {"start": "2005-01-03", "end": "2021-01-01"}
    assert sk["title"].startswith("Replication of SC-0009")
    assert [m["field"] for m in draft.missing] == [name for name, _ in REQUIRED]
    # nothing that is a research decision is invented
    for name in ("minimum_effect", "primary_metric", "test", "kill_criteria", "family"):
        assert sk[name] is None
    assert sk["experiment"]["costs"] is None
    assert sk["experiment"]["signal"] is None
    assert "keyword match" in draft.suggestions["experiment.signal"]
    assert "'momentum'" in draft.suggestions["experiment.signal"]
    assert any("unreviewed" in w for w in draft.warnings)


def test_every_difference_from_the_source_is_listed() -> None:
    d = info(asset_class="crypto", survivorship_free=False, knowledge_time_assumed=True)
    draft = draft_hypothesis(MOMENTUM, d)
    text = " | ".join(draft.replication_differences)
    for topic in ("Universe:", "Period:", "Data vendor:", "Cost treatment:", "Signal:", "Portfolio:",
                  "Rebalancing and holding period:", "Asset class:", "not survivorship-free",
                  "Knowledge times", "unreviewed", "Holdout:"):  # fmt: skip
        assert topic in text
    assert "Test vendor" in text
    assert "crypto" in text
    assert "costs still to be set by the user" in text
    assert draft.skeleton["replication_differences"] == text
    same_class = draft_hypothesis(MOMENTUM, info())
    assert not any(x.startswith("Asset class:") for x in same_class.replication_differences)


@pytest.mark.parametrize(
    ("markets", "holdout", "expected"),
    [
        ("US, 1965-1989", "2021-01-01", "post_publication"),
        ("US, 1965-1989", "1991-06-01", "post_sample"),
        ("US, 1965-1989", "1993-06-01", "post_sample"),  # same year as publication: not counted
        ("US, 1965-1989", "1985-01-01", "overlaps_sample"),
        ("US stocks", "1985-01-01", "unknown"),
        ("US stocks", "2021-01-01", "post_publication"),
    ],
)
def test_holdout_is_classified_against_the_source(
    markets: str, holdout: str, expected: str
) -> None:
    card = card_with(markets_and_period=markets)  # published 1993
    note = holdout_note(card, datetime.fromisoformat(holdout).replace(tzinfo=UTC))
    assert note["classification"] == expected
    assert holdout in note["text"]
    draft = draft_hypothesis(card, info(holdout, first=datetime(1970, 1, 2, tzinfo=UTC)))
    assert draft.holdout_note == note
    assert note["text"] in draft.replication_differences[-1]


def test_merged_working_paper_uses_the_latest_publication_year() -> None:
    data = MOMENTUM.model_dump()
    data["sources"].append(
        {**data["sources"][0], "year": 2001, "ref": "A later reprint (2001) of it"}
    )
    note = holdout_note(Card.model_validate(data), datetime(1999, 1, 1, tzinfo=UTC))
    assert note["classification"] != "post_publication"


def test_only_active_strategy_cards_can_be_drafted() -> None:
    with pytest.raises(KnowledgeError, match="methodology"):
        draft_hypothesis(SEED["SC-0001"], info())
    with pytest.raises(KnowledgeError, match="stylised_fact"):
        draft_hypothesis(SEED["SC-0008"], info())
    with pytest.raises(KnowledgeError, match="retired"):
        draft_hypothesis(MOMENTUM, info(), retired=True)


def test_card_without_claim_or_construction_needs_a_claim() -> None:
    empty = card_with(claim="", construction={})
    draft = draft_hypothesis(empty, info())
    assert "claim" in [m["field"] for m in draft.missing]
    assert any("no construction fields" in w for w in draft.warnings)


def test_decisions_cannot_override_provenance() -> None:
    draft = draft_hypothesis(
        MOMENTUM,
        info(),
        decisions={
            "published_claim": False,
            "source_cards": [],
            "replication_differences": "none",
            "experiment": {"dataset": "other"},
        },
    )
    sk = draft.skeleton
    assert sk["published_claim"] is True
    assert sk["source_cards"] == ["SC-0009"]
    assert sk["experiment"]["dataset"] == "toy_equities"
    assert sk["replication_differences"].startswith("Universe:")


# -- through the tool, on a real (synthetic) dataset ---------------------------------------------


@pytest.fixture
def ctx(tmp_path: Path) -> ResearchContext:
    return make_ctx(tmp_path)


@pytest.fixture
def registry() -> ToolRegistry:
    r = ToolRegistry()
    knowledge_tools.register(r)
    return r


def decisions(ctx: ResearchContext, ds: str) -> dict[str, Any]:
    exp = experiment(ctx, ds).model_dump(mode="json")
    # the baseline must cover the same period as the drafted experiment (the exploration period)
    info = knowledge_tools.dataset_info(ctx, ds)
    period = {"start": info.first.date().isoformat(), "end": info.holdout_start.date().isoformat()}
    base = {**baseline(ctx, ds).model_dump(mode="json"), "period": period}
    return {
        "family": "replication-momentum",
        "experiment": {k: exp[k] for k in ("signal", "portfolio", "costs")},
        "baseline": base,
        "baseline_description": "equal-weight buy and hold of the same universe",
        "primary_metric": "net_mean_excess_return",
        "test": "stationary_bootstrap",
        "minimum_effect": 0.02,
        "kill_criteria": "abandon if the net excess return is not positive on exploration data",
    }


def test_tool_returns_a_skeleton_then_a_validated_spec(
    ctx: ResearchContext, registry: ToolRegistry
) -> None:
    ds = planted(ctx, n_days=600, n_assets=10)
    first = registry.call(ctx, "hypothesis_draft_from_card", {"card_id": "SC-0009", "dataset": ds})
    assert first["ok"]
    assert first["complete"] is False
    assert first["spec"] is None
    assert {m["field"] for m in first["missing"]} >= {"minimum_effect", "experiment.costs"}
    assert "do not choose them yourself" in first["next"]
    assert "is synthetic" in " ".join(first["replication_differences"])
    assert set(first["suggestions"]["available_signals"].split(", ")) >= {"momentum", "reversal"}

    partial = decisions(ctx, ds)
    del partial["minimum_effect"]
    half = registry.call(
        ctx,
        "hypothesis_draft_from_card",
        {"card_id": "SC-0009", "dataset": ds, "decisions": partial},
    )
    assert half["complete"] is False
    assert [m["field"] for m in half["missing"]] == ["minimum_effect"]

    done = registry.call(
        ctx,
        "hypothesis_draft_from_card",
        {"card_id": "SC-0009", "dataset": ds, "decisions": decisions(ctx, ds)},
    )
    assert done["complete"] is True, done["problems"]
    assert done["missing"] == []
    spec = HypothesisSpec.model_validate(done["spec"])
    assert spec.published_claim is True
    assert spec.source_cards == ("SC-0009",)
    assert spec.replication_differences.startswith("Universe:")
    assert spec.minimum_effect == 0.02
    assert spec.experiment.dataset == ds
    assert "hypothesis_draft" in done["next"]
    # the cost model the user chose is named in the differences
    assert "user's cost model" in spec.replication_differences
    # the draft recorded nothing
    assert ctx.conn.execute("SELECT COUNT(*) FROM hypothesis").fetchone()[0] == 0
    assert ctx.conn.execute("SELECT COUNT(*) FROM trial").fetchone()[0] == 0


def test_tool_reports_invalid_decisions_instead_of_a_spec(
    ctx: ResearchContext, registry: ToolRegistry
) -> None:
    ds = planted(ctx, n_days=600, n_assets=10)
    bad = decisions(ctx, ds)
    bad["test"] = "hac"
    bad["primary_metric"] = "net_sharpe"  # hac is not defined for the Sharpe ratio
    bad["minimum_effect"] = -1
    out = registry.call(
        ctx, "hypothesis_draft_from_card", {"card_id": "SC-0009", "dataset": ds, "decisions": bad}
    )
    assert out["ok"]
    assert out["complete"] is False
    assert out["spec"] is None
    assert out["problems"]


def test_tool_refuses_methodology_cards_and_unknown_datasets(
    ctx: ResearchContext, registry: ToolRegistry
) -> None:
    ds = planted(ctx, n_days=600, n_assets=10)
    out = registry.call(ctx, "hypothesis_draft_from_card", {"card_id": "SC-0004", "dataset": ds})
    assert not out["ok"]
    assert "methodology" in out["message"]
    out = registry.call(
        ctx, "hypothesis_draft_from_card", {"card_id": "SC-0009", "dataset": "nope"}
    )
    assert not out["ok"]
