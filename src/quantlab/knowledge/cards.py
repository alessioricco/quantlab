# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Strategy card schema (docs/07-knowledge.md).

A card is a summary in our own words of what a source claims, with page references. It
never reproduces passages: at most one short quotation per source, held in a dedicated
marked field. Reported figures are strings with their conditions, as claims by the
source; they are never our findings.
"""

from __future__ import annotations

import re
from importlib import resources
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from quantlab.knowledge.policy import TIER_ORDER, Tier

CardKind = Literal["strategy", "forecasting_method", "stylised_fact", "methodology", "data_note"]
CardStatus = Literal["unreviewed", "reviewed", "tested"]
Access = Literal["full_text", "abstract_only", "metadata_only"]
CostsAddressed = Literal["no", "partially", "yes", "not_applicable", "unknown"]

MAX_QUOTATION_WORDS = 40
MAX_INLINE_QUOTE_WORDS = 7
_QUOTED = re.compile(r"[\"“]([^\"“”]{20,})[\"”]")
_PERIOD = re.compile(r"(?<!\d)(1[89]\d\d|20\d\d)\s*(?:-|–|—|to)\s*(1[89]\d\d|20\d\d)(?!\d)")
CARD_ID = r"^SC-\d{4,}$"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _no_long_quote(value: str, where: str) -> str:
    for m in _QUOTED.finditer(value):
        if len(m.group(1).split()) > MAX_INLINE_QUOTE_WORDS:
            raise ValueError(
                f"{where} contains a quoted passage; cards are summaries in our own words. "
                "A single short quotation per source belongs in sources[].quotation"
            )
    return value


class Quotation(_Model):
    """The one short verbatim extract allowed per source, always marked as a quotation."""

    is_quotation: Literal[True] = True
    text: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    purpose: str = Field(default="", description="why exact wording matters (a definition)")

    @field_validator("text")
    @classmethod
    def _short(cls, v: str) -> str:
        if len(v.split()) > MAX_QUOTATION_WORDS:
            raise ValueError(f"a quotation is at most {MAX_QUOTATION_WORDS} words")
        return v


class SourceRef(_Model):
    ref: str = Field(min_length=10, description="full bibliographic reference")
    tier: Tier
    year: int | None = Field(default=None, ge=1800, le=2200)
    authors: tuple[str, ...] = ()
    url_or_doi: str | None = None
    access: Access
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    version: str = Field(default="", description="e.g. 'working paper v2', 'published'")
    low_reliability: bool = False
    commercial_interest: bool = False
    quotation: Quotation | None = None


class Construction(_Model):
    """Enough to attempt a replication. Empty strings mean 'not extracted', never a guess."""

    universe: str = ""
    signal: str = ""
    portfolio: str = ""
    rebalancing: str = ""
    holding_period: str = ""

    def is_empty(self) -> bool:
        return not any(self.model_dump().values())


class ReportedResult(_Model):
    """A figure the source reports. A string with its conditions; never our finding."""

    model_config = ConfigDict(extra="forbid", strict=True)

    metric: str = Field(min_length=1)
    value: str = Field(min_length=1)
    conditions: str = Field(min_length=1, description="gross/net, weighting, horizon...")
    sample: str = ""


class Criticism(_Model):
    text: str = Field(min_length=1)
    ref: str = Field(min_length=3, description="where the criticism comes from")


class ReplicationEvidence(_Model):
    ref: str = Field(min_length=3)
    finding: str = Field(min_length=1)


class ExtractionInfo(_Model):
    model: str
    prompt_version: str = ""
    date: str = ""
    page_refs: dict[str, list[int]] = Field(default_factory=dict)
    note: str = ""


_TEXT_FIELDS = ("claim", "mechanism", "markets_and_period")


class Card(_Model):
    id: str = Field(pattern=CARD_ID)
    kind: CardKind
    title: str = Field(min_length=3)
    sources: list[SourceRef] = Field(min_length=1)
    claim: str = ""
    mechanism: str = ""
    asset_classes: list[str] = Field(default_factory=list)
    markets_and_period: str = ""
    construction: Construction = Field(default_factory=Construction)
    reported_results: list[ReportedResult] = Field(default_factory=list)
    costs_addressed: CostsAddressed = "unknown"
    data_required: list[str] = Field(default_factory=list)
    known_criticisms: list[Criticism] = Field(default_factory=list)
    related_cards: list[str] = Field(default_factory=list)
    replication_evidence: list[ReplicationEvidence] = Field(default_factory=list)
    status: CardStatus = "unreviewed"
    our_tests: list[str] = Field(default_factory=list)
    extraction: ExtractionInfo

    @field_validator("costs_addressed", mode="before")
    @classmethod
    def _yaml_bool(cls, v: object) -> object:
        # YAML 1.1 reads a bare `no` / `yes` as a boolean
        if v is True:
            return "yes"
        if v is False:
            return "no"
        return v

    @field_validator("related_cards")
    @classmethod
    def _ids(cls, v: list[str]) -> list[str]:
        for c in v:
            if not re.match(CARD_ID, c):
                raise ValueError(f"'{c}' is not a card id")
        return v

    @model_validator(mode="after")
    def _rules(self) -> Card:
        for name in _TEXT_FIELDS:
            _no_long_quote(getattr(self, name), name)
        for name, value in self.construction.model_dump().items():
            _no_long_quote(value, f"construction.{name}")
        for c in self.known_criticisms:
            _no_long_quote(c.text, "known_criticisms")
        for r in self.replication_evidence:
            _no_long_quote(r.finding, "replication_evidence")
        if self.status != "unreviewed" and not self.claim.strip():
            raise ValueError("a card without a claim cannot be reviewed or tested")
        if self.status == "tested" and not self.our_tests:
            raise ValueError("status 'tested' needs at least one hypothesis id in our_tests")
        return self

    # -- derived facts shown with every card -----------------------------------------------

    @property
    def tier(self) -> Tier:
        """The strongest tier among the card's sources."""
        return min((s.tier for s in self.sources), key=lambda t: TIER_ORDER[t])

    @property
    def year(self) -> int | None:
        years = [s.year for s in self.sources if s.year is not None]
        return min(years) if years else None

    @property
    def latest_source_year(self) -> int | None:
        years = [s.year for s in self.sources if s.year is not None]
        return max(years) if years else None

    @property
    def tested(self) -> bool:
        return self.status == "tested" or bool(self.our_tests)

    @property
    def low_reliability(self) -> bool:
        return all(s.low_reliability for s in self.sources)

    def sample_period(self) -> tuple[int, int] | None:
        """Sample years parsed from ``markets_and_period`` (e.g. 'US, 1926-2010'), if stated."""
        m = _PERIOD.search(self.markets_and_period)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        return (a, b) if a <= b else None

    def index_text(self) -> str:
        """Every searchable field as one text (for the full-text index)."""
        parts: list[str] = [
            self.claim,
            self.mechanism,
            " ".join(self.asset_classes),
            self.markets_and_period,
            *self.construction.model_dump().values(),
            " ".join(f"{r.metric} {r.conditions} {r.sample}" for r in self.reported_results),
            " ".join(self.data_required),
            " ".join(f"{c.text} {c.ref}" for c in self.known_criticisms),
            " ".join(f"{r.ref} {r.finding}" for r in self.replication_evidence),
            " ".join(s.ref for s in self.sources),
            self.kind.replace("_", " "),
        ]
        return "\n".join(p for p in parts if p)


def load_seed_cards() -> list[Card]:
    """The packaged hand-written seed cards (methodology and stylised facts)."""
    out: list[Card] = []
    folder = resources.files("quantlab.knowledge").joinpath("seed_cards")
    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".yaml"):
            data: Any = yaml.safe_load(entry.read_text())
            out.append(Card.model_validate(data))
    return out
