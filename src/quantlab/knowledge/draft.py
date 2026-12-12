# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""From a strategy card to a draft hypothesis (docs/07-knowledge.md, 'From card to hypothesis').

The draft is a skeleton: what the card and the chosen dataset determine is filled in, and
everything that is a research decision is returned as a required input. In particular
this module never proposes a minimum effect, a cost level, a primary metric or a test:
those are fixed by the user before any run (docs/03-methodology.md). A complete
``HypothesisSpec`` is produced, and validated, only once every required input is supplied.

Every difference between our setup and the source is listed, and the draft says whether
our holdout period is post-sample or post-publication relative to the source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import ValidationError

from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.knowledge.cards import Card
from quantlab.knowledge.errors import KnowledgeError

HoldoutClass = Literal["post_publication", "post_sample", "overlaps_sample", "unknown"]

REQUIRED: tuple[tuple[str, str], ...] = (
    ("family", "the hypothesis family the trials are counted in"),
    ("experiment.signal", "which engine signal implements the card's signal, and its parameters"),
    ("experiment.portfolio", "the portfolio rule (quantile, weighting, exposure)"),
    (
        "experiment.costs",
        "commission, spread, impact and borrow costs; never assumed from the card",
    ),
    ("primary_metric", "the one metric the verdict rests on"),
    ("test", "the statistical test for the primary metric"),
    (
        "minimum_effect",
        "the smallest annualised effect of practical interest; never taken from the source's reported results",
    ),
    ("baseline_description", "what the strategy is compared against"),
    ("kill_criteria", "what result ends the line of research"),
)
_SIGNAL_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("reversal", ("reversal", "contrarian")),
    ("momentum", ("momentum", "past return", "past winners", "winners", "trend")),
    ("ma_ratio", ("moving average",)),
    ("low_volatility", ("low volatility", "low-volatility", "volatility anomaly")),
)


@dataclass(frozen=True)
class DatasetInfo:
    """What the drafting step needs to know about an available dataset."""

    dataset: str
    asset_class: str
    source: str
    frequency: str
    first: datetime
    holdout_start: datetime
    last: datetime | None = None
    instruments: int | None = None
    survivorship_free: bool = True
    knowledge_time_assumed: bool = False
    synthetic: bool = False


@dataclass
class HypothesisDraft:
    card_id: str
    dataset: str
    skeleton: dict[str, Any]
    missing: list[dict[str, str]]
    replication_differences: list[str]
    holdout_note: dict[str, str]
    suggestions: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    spec: HypothesisSpec | None = None

    @property
    def complete(self) -> bool:
        return self.spec is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "dataset": self.dataset,
            "complete": self.complete,
            "skeleton": self.skeleton,
            "missing": self.missing,
            "replication_differences": self.replication_differences,
            "holdout_note": self.holdout_note,
            "suggestions": self.suggestions,
            "warnings": self.warnings,
            "problems": self.problems,
            "spec": self.spec.model_dump(mode="json") if self.spec else None,
        }


def holdout_note(card: Card, holdout_start: datetime) -> dict[str, str]:
    """Whether our holdout lies after the source's sample and after its publication.

    Years only: the holdout counts as post-publication when it starts after the end of the
    latest source year, which is conservative for a paper published early in that year.
    """
    period = card.sample_period()
    published = card.latest_source_year
    start = holdout_start.date().isoformat()
    if published is not None and holdout_start.year > published:
        cls: HoldoutClass = "post_publication"
        text = (
            f"Our holdout starts {start}, after the source's publication year ({published}): "
            "holdout evidence is post-publication, the most valuable kind."
        )
    elif period is not None and holdout_start.year > period[1]:
        cls = "post_sample"
        text = (
            f"Our holdout starts {start}, after the source's sample ends ({period[1]}) but not "
            f"after its publication ({published}): holdout evidence is post-sample only."
        )
    elif period is not None:
        cls = "overlaps_sample"
        text = (
            f"Our holdout starts {start} and overlaps the source's sample ({period[0]}-{period[1]}): "
            "it is not out-of-sample relative to the source."
        )
    else:
        cls = "unknown"
        text = (
            f"Our holdout starts {start}. The card does not state the source's sample period"
            + (f" (publication year {published})" if published else "")
            + ", so it cannot be said whether the holdout is post-sample."
        )
    return {"classification": cls, "text": text}


def _get(data: Mapping[str, Any], dotted: str) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = dict(v) if isinstance(v, Mapping) else v
    return out


def _src(value: str) -> str:
    return f"'{value}'" if value else "not stated on the card"


def draft_hypothesis(
    card: Card,
    dataset: DatasetInfo,
    *,
    signals: Mapping[str, str] | None = None,
    decisions: Mapping[str, Any] | None = None,
    retired: bool = False,
) -> HypothesisDraft:
    """Draft a hypothesis from a strategy card mapped onto ``dataset``.

    ``signals`` maps available engine signal names to their descriptions; ``decisions`` is
    a partial ``HypothesisSpec`` (nested mapping) with the user's choices.
    """
    if card.kind != "strategy":
        raise KnowledgeError(
            f"{card.id} is a {card.kind} card. Only strategy cards become hypotheses; "
            "methodology cards feed the statistical toolkit's backlog."
        )
    if retired:
        raise KnowledgeError(f"{card.id} is retired and cannot be drafted into a hypothesis")
    if dataset.holdout_start <= dataset.first:
        raise KnowledgeError(f"dataset '{dataset.dataset}' has no exploration period")
    decisions = decisions or {}
    c = card.construction
    period = {
        "start": dataset.first.date().isoformat(),
        "end": dataset.holdout_start.date().isoformat(),
    }
    claim = f"Replication of {card.id}: {card.claim}".strip()
    skeleton: dict[str, Any] = {
        "family": None,
        "title": f"Replication of {card.id}: {card.title}"[:200],
        "claim": claim,
        "rationale": card.mechanism,
        "source_cards": [card.id],
        "kind": "strategy",
        "experiment": {
            "dataset": dataset.dataset,
            "period": period,
            "signal": None,
            "portfolio": None,
            "costs": None,
        },
        "baseline": None,
        "baseline_description": None,
        "primary_metric": None,
        "test": None,
        "minimum_effect": None,
        "kill_criteria": None,
        "published_claim": True,
    }
    forced = {"source_cards": [card.id], "published_claim": True, "kind": "strategy"}
    merged = _merge(_merge(skeleton, decisions), forced)
    merged["experiment"]["dataset"] = dataset.dataset

    suggestions: dict[str, str] = {}
    haystack = f"{c.signal} {card.title}".lower()
    candidates = [
        name
        for name, words in _SIGNAL_HINTS
        if (signals is None or name in signals) and any(w in haystack for w in words)
    ]
    if len(candidates) == 1:
        suggestions["experiment.signal"] = (
            f"The card's signal text suggests the engine signal '{candidates[0]}'. This is a "
            "keyword match, not a mapping: confirm it and choose its parameters."
        )
    if signals:
        suggestions["available_signals"] = ", ".join(sorted(signals))

    ours_period = merged["experiment"].get("period") or period
    ours_signal = merged["experiment"].get("signal")
    ours_portfolio = merged["experiment"].get("portfolio")
    ours_costs = merged["experiment"].get("costs")
    size = f", {dataset.instruments} instruments" if dataset.instruments else ""
    differences = [
        f"Universe: source {_src(c.universe)} ({card.markets_and_period or 'markets not stated'}); "
        f"ours is dataset '{dataset.dataset}' ({dataset.asset_class}{size}).",
        f"Period: source {_src(card.markets_and_period)}; ours is the exploration period "
        f"{ours_period.get('start')} to {ours_period.get('end')} (the holdout is kept aside).",
        f"Data vendor: ours is '{dataset.source}', {dataset.frequency} bars; the source's data is "
        f"{', '.join(card.data_required) if card.data_required else 'not stated on the card'}.",
        f"Cost treatment: the source addresses costs: {card.costs_addressed}; ours is net of "
        + (
            f"the user's cost model {ours_costs}."
            if ours_costs
            else "costs still to be set by the user."
        )
        + " Reported figures on the card are the source's, under its own conditions.",
        f"Signal: source {_src(c.signal)}; ours "
        + (f"is {ours_signal}." if ours_signal else "is still to be chosen."),
        f"Portfolio: source {_src(c.portfolio)}; ours "
        + (f"is {ours_portfolio}." if ours_portfolio else "is still to be chosen."),
        f"Rebalancing and holding period: source {_src(c.rebalancing)} / {_src(c.holding_period)}; "
        f"ours rebalances every {merged['experiment'].get('rebalance_every', 1)} bar(s) with "
        "execution lagged as in the experiment spec.",
    ]
    if card.asset_classes and dataset.asset_class.lower() not in {
        a.lower() for a in card.asset_classes
    }:
        differences.append(
            f"Asset class: the source covers {', '.join(card.asset_classes)}; ours is "
            f"{dataset.asset_class}. This tests transfer to another market, not a replication."
        )
    if not dataset.survivorship_free:
        differences.append(f"Dataset '{dataset.dataset}' is not survivorship-free.")
    if dataset.knowledge_time_assumed:
        differences.append(f"Knowledge times in '{dataset.dataset}' are assumed, not observed.")
    if dataset.synthetic:
        differences.append(f"Dataset '{dataset.dataset}' is synthetic.")

    warnings: list[str] = []
    if card.status == "unreviewed":
        warnings.append(
            f"{card.id} is unreviewed: its construction fields have not been checked against "
            "the source. Tell the user."
        )
        differences.append("The card is unreviewed; the source's construction may be misread.")
    if c.is_empty():
        warnings.append(
            f"{card.id} has no construction fields: nothing about the strategy can be taken "
            "from the card."
        )
    if card.low_reliability:
        warnings.append(f"{card.id} rests only on low-reliability user-supplied sources.")
    note = holdout_note(card, dataset.holdout_start)
    differences.append(f"Holdout: {note['text']}")
    merged["replication_differences"] = " | ".join(differences)

    missing = [{"field": name, "why": why} for name, why in REQUIRED if _get(merged, name) is None]
    if len(str(merged.get("claim") or "")) < 20 or not card.claim.strip():
        missing.append(
            {"field": "claim", "why": "the card has no claim: state the comparison to be tested"}
        )
    draft = HypothesisDraft(
        card_id=card.id,
        dataset=dataset.dataset,
        skeleton=merged,
        missing=missing,
        replication_differences=differences,
        holdout_note=note,
        suggestions=suggestions,
        warnings=warnings,
    )
    if not missing:
        try:
            draft.spec = HypothesisSpec.model_validate(merged)
        except ValidationError as exc:
            draft.problems = [
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            ]
        else:
            draft.problems = draft.spec.problems()
    return draft
