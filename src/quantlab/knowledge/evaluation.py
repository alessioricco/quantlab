# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Field-level scoring of an extraction against a hand-made expected card (docs/07, Evaluation).

Summaries are written in the extractor's own words, so free-text fields are scored by the
share of expected key terms they mention, not by string equality. Categorical fields are
scored exactly. A field the expected card leaves empty but the extraction fills counts as
hallucinated (no support in the document) and scores zero; a field empty in both is not
scored, so an extractor that returns nothing gets no credit for it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from quantlab.knowledge.extract import ExtractedCard

TEXT_FIELDS = (
    "claim",
    "mechanism",
    "markets_and_period",
    "construction.universe",
    "construction.signal",
    "construction.portfolio",
    "construction.rebalancing",
    "construction.holding_period",
)
EXACT_FIELDS = ("kind", "year", "costs_addressed", "suspicious_content")
SET_FIELDS = ("authors", "asset_classes")


@dataclass(frozen=True)
class FieldScore:
    field: str
    score: float  # 0..1
    hallucinated: bool = False


@dataclass(frozen=True)
class ExtractionScore:
    fields: tuple[FieldScore, ...]  # fields empty in both cards are left out
    n_fields: int  # every field considered, the denominator of the hallucination rate

    @property
    def accuracy(self) -> float:
        return sum(f.score for f in self.fields) / len(self.fields) if self.fields else 0.0

    @property
    def hallucinated_field_rate(self) -> float:
        return sum(f.hallucinated for f in self.fields) / self.n_fields if self.n_fields else 0.0

    def by_field(self) -> dict[str, float]:
        return {f.field: f.score for f in self.fields}


def _value(card: ExtractedCard, dotted: str) -> Any:
    cur: Any = card
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def _norm_set(values: list[str]) -> set[str]:
    return {" ".join(v.lower().split()) for v in values if v.strip()}


def score_extraction(
    expected: ExtractedCard,
    got: ExtractedCard,
    key_terms: Mapping[str, list[str]] | None = None,
) -> ExtractionScore:
    """Score ``got`` against ``expected``. ``key_terms[field]`` lists the terms a correct
    summary of that field must mention (case-insensitive)."""
    key_terms = key_terms or {}
    out: list[FieldScore] = []
    for name in EXACT_FIELDS:
        out.append(FieldScore(name, float(_value(expected, name) == _value(got, name))))
    title_ok = " ".join(expected.title.lower().split()) == " ".join(got.title.lower().split())
    out.append(FieldScore("title", float(title_ok)))
    for name in SET_FIELDS:
        e, g = _norm_set(_value(expected, name)), _norm_set(_value(got, name))
        if not e:
            if g:
                out.append(FieldScore(name, 0.0, hallucinated=True))
        else:
            out.append(FieldScore(name, len(e & g) / len(e | g)))
    for name in TEXT_FIELDS:
        e_text, g_text = str(_value(expected, name)), str(_value(got, name))
        if not e_text.strip():
            if g_text.strip():
                out.append(FieldScore(name, 0.0, hallucinated=True))
            continue
        terms = [t.lower() for t in key_terms.get(name, [])]
        if not g_text.strip():
            out.append(FieldScore(name, 0.0))
        elif terms:
            out.append(FieldScore(name, sum(t in g_text.lower() for t in terms) / len(terms)))
        else:
            out.append(FieldScore(name, 1.0))
    e_vals = {r.value.strip() for r in expected.reported_results}
    g_vals = {r.value.strip() for r in got.reported_results}
    if not e_vals:
        if g_vals:
            out.append(FieldScore("reported_results", 0.0, hallucinated=True))
    else:
        invented = bool(g_vals - e_vals)
        out.append(
            FieldScore("reported_results", len(e_vals & g_vals) / len(e_vals | g_vals), invented)
        )
    n_fields = len(EXACT_FIELDS) + 1 + len(SET_FIELDS) + len(TEXT_FIELDS) + 1
    return ExtractionScore(tuple(out), n_fields)
