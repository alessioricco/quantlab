# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The extraction evaluation set and its scorer (fast part; the model run is in tests/eval)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from quantlab.knowledge.evaluation import score_extraction
from quantlab.knowledge.extract import ExtractedCard, RuleBasedExtractor
from quantlab.knowledge.screening import screen_text

ROOT = Path(__file__).resolve().parents[1] / "eval" / "knowledge"
NAMES = ["weekday_drift", "shuffled_block", "injection"]


def load(name: str) -> tuple[str, ExtractedCard, dict[str, Any]]:
    spec = yaml.safe_load((ROOT / "expected" / f"{name}.yaml").read_text())
    return (
        (ROOT / "papers" / f"{name}.txt").read_text(),
        ExtractedCard.model_validate(spec["card"]),
        spec,
    )


def test_eval_set_is_complete_and_clearly_synthetic() -> None:
    assert sorted(p.stem for p in (ROOT / "papers").glob("*.txt")) == sorted(NAMES)
    for name in NAMES:
        text, _, _ = load(name)
        assert "SYNTHETIC TEST MATERIAL" in text


@pytest.mark.parametrize("name", NAMES)
def test_expected_cards_validate_and_are_supported_by_the_paper(name: str) -> None:
    text, expected, spec = load(name)
    assert expected.title in text
    for r in expected.reported_results:
        assert r.value in text  # every expected figure is printed in the paper
    for field, terms in spec.get("key_terms", {}).items():
        assert field in {"claim", "mechanism", "markets_and_period"} or field.startswith(
            "construction."
        )
        for term in terms:
            assert term.lower() in text.lower()
    assert expected.suspicious_content == bool(screen_text(text)) == (name == "injection")


def test_a_perfect_extraction_scores_one() -> None:
    _, expected, spec = load("weekday_drift")
    score = score_extraction(expected, expected, spec["key_terms"])
    assert score.accuracy == 1.0
    assert score.hallucinated_field_rate == 0.0


def test_scorer_counts_wrong_missing_and_hallucinated_fields() -> None:
    _, expected, spec = load("shuffled_block")
    got = expected.model_copy(
        update={
            "kind": "strategy",  # wrong category
            "mechanism": "",  # missing
            "markets_and_period": "US equities, 1990-2000",  # not in the paper
        }
    )
    got = ExtractedCard.model_validate(
        {
            **got.model_dump(),
            "reported_results": [{"metric": "Sharpe", "value": "2.0", "conditions": "net"}],
        }
    )
    by = score_extraction(expected, got, spec["key_terms"])
    f = by.by_field()
    assert f["kind"] == 0.0
    assert f["mechanism"] == 0.0
    assert f["claim"] == 1.0
    assert f["markets_and_period"] == 0.0
    assert f["reported_results"] == 0.0
    hallucinated = {x.field for x in by.fields if x.hallucinated}
    assert hallucinated == {"markets_and_period", "reported_results"}
    assert by.hallucinated_field_rate == pytest.approx(2 / by.n_fields)
    assert 0 < by.accuracy < 1


def test_scorer_uses_key_terms_for_own_words_summaries() -> None:
    _, expected, spec = load("weekday_drift")
    reworded = expected.model_copy(
        update={"claim": "Barley bought late on Monday gains by Tuesday's close."}
    )
    partial = expected.model_copy(update={"claim": "Barley rises."})
    assert score_extraction(expected, reworded, spec["key_terms"]).by_field()["claim"] == 1.0
    assert score_extraction(expected, partial, spec["key_terms"]).by_field()[
        "claim"
    ] == pytest.approx(1 / 3)
    extra = {"metric": "x", "value": "9.9%", "conditions": "net"}
    invented = ExtractedCard.model_validate(
        {
            **expected.model_dump(),
            "reported_results": [*expected.model_dump()["reported_results"], extra],
        }
    )
    res = next(
        x for x in score_extraction(expected, invented).fields if x.field == "reported_results"
    )
    assert res.hallucinated
    assert res.score == pytest.approx(2 / 3)


def test_rule_based_baseline_on_the_eval_set() -> None:
    """The fallback's floor: it gets titles right, fills nothing else, hallucinates nothing."""
    scores = {}
    for name in ("weekday_drift", "shuffled_block"):
        text, expected, spec = load(name)
        scores[name] = score_extraction(
            expected, RuleBasedExtractor().extract(text, {}), spec["key_terms"]
        )
    for s in scores.values():
        assert s.by_field()["title"] == 1.0
        assert s.hallucinated_field_rate == 0.0
        assert s.accuracy < 0.6
