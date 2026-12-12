# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The deterministic grounding check: no number without provenance, verdict words must
match the computed verdict, and the product's banned wording is flagged."""

from __future__ import annotations

from typing import Any

import pytest

from quantlab.agent import grounding as g

EVAL: dict[str, Any] = {
    "ok": True,
    "evaluation": {
        "hypothesis_id": "H-2026-0001",
        "trial_id": 2,
        "baseline_trial_id": 1,
        "period_start": "2000-01-01T00:00:00+00:00",
        "period_end": "2001-11-03T00:00:00+00:00",
        "n_obs": 480,
        "estimate": 0.13996613580918132,
        "ci_low": 0.043290552727246974,
        "ci_high": 0.2378632566266033,
        "confidence": 0.95,
        "p_value": 0.0014992503748125937,
        "n_trials": 1,
        "significance": 0.05,
        "minimum_effect": 0.05,
        "robustness": [
            {"name": "cost_stress", "summary": "break-even at about 7.5x costs; 3 of 3 subperiods"}
        ],
        "secondary": {"net_sharpe": 2.478203478350152, "net_max_drawdown": 0.04695498476858562},
        "verdict": "promising",
    },
    "verdict": "promising",
}
POWER = {
    "ok": True,
    "minimum_detectable_effect": 0.0633,
    "n_obs": 1500.0,
    "seed": 77,
    "trial_id": 9,
}


def ev(*results: dict[str, Any], users: tuple[str, ...] = ()) -> g.Evidence:
    return g.build_evidence([(f"tool{i}", r) for i, r in enumerate(results)], users)


def unmatched(text: str, evidence: g.Evidence) -> list[str]:
    return [c.text for c in g.check(text, evidence).unmatched]


# --- true negatives: grounded figures pass ----------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The excess return is 14% a year.",  # 0.13997 rounded to the shown precision
        "The estimate is 0.14 (95% CI 4.3% to 23.8%).",
        "Net Sharpe 2.48, roughly 2.5; p = 0.0015 at the 5% level.",
        "The evaluation used 480 daily observations and 1 trial.",
        "Maximum drawdown was 4.7%; costs break even at about 7.5x.",
        "The interval runs from 0.043 to 0.238.",
        "Power: the smallest detectable effect is 6.3% on 1,500 observations.",
        "The minimum effect of 500 bps was registered.",  # 0.05 in basis points
    ],
)
def test_figures_from_tool_results_pass(text: str) -> None:
    assert unmatched(text, ev(EVAL, POWER)) == []


def test_matching_respects_shown_precision() -> None:
    e = ev(EVAL)
    assert unmatched("Sharpe 2.5.", e) == []
    assert unmatched("Sharpe 2.48.", e) == []
    assert unmatched("Sharpe 2.47.", e) == ["2.47"]  # 2.4782 does not round to 2.47
    assert unmatched("The return is 13% a year.", e) == ["13%"]
    assert unmatched("The return is 13.99% a year.", e) == ["13.99%"]  # rounds to 14.00%
    assert unmatched("The return is 14.00% a year.", e) == []


def test_sign_is_checked_only_when_written() -> None:
    e = ev({"ok": True, "excess": -0.043, "ci_low": -0.123})
    assert unmatched("The strategy lost 4.3% a year against the baseline.", e) == []
    assert unmatched("Excess return was -4.3% (lower bound −12.3%).", e) == []
    assert unmatched("Excess return was +4.3%.", e) == ["+4.3%"]


# --- true positives: unattributed figures are caught ------------------------------------


@pytest.mark.parametrize(
    ("text", "bad"),
    [
        ("The Sharpe ratio is 1.9.", ["1.9"]),
        ("It returned 22% a year with a p-value of 0.03.", ["22%", "0.03"]),
        ("We ran 12 variants.", ["12"]),
        ("Capacity is about $50 million.", ["$50"]),
        ("Typical costs are 10 bps per trade.", ["10 bps"]),
        ("Momentum is usually measured over 12 months.", ["12"]),
        ("A Sharpe of 6 would be remarkable.", ["6"]),
    ],
)
def test_figures_without_a_source_are_caught(text: str, bad: list[str]) -> None:
    assert unmatched(text, ev(EVAL)) == bad


def test_known_limit_a_small_integer_can_match_by_coincidence() -> None:
    """Documented limit: the check asks whether the figure exists in a tool result, not
    whether it is attached to the right quantity ("3 of 3 subperiods" vouches for 3)."""
    assert unmatched("A Sharpe of 3 would be remarkable.", ev(EVAL)) == []


def test_with_no_tool_results_every_figure_is_unmatched() -> None:
    assert unmatched("The Sharpe is 0.66 with 95% confidence.", g.Evidence()) == ["0.66", "95%"]


def test_failed_tool_results_and_id_or_seed_fields_are_not_evidence() -> None:
    failed = {"ok": False, "error": "x", "value": 0.77}
    assert unmatched("The value is 0.77.", ev(failed)) == ["0.77"]
    # trial_id=9 and seed=77 must not vouch for "9 trials" or "77 observations"
    assert unmatched("We used 9 trials and 77 observations.", ev(POWER)) == ["9", "77"]
    # digits inside a timestamp or hash are not evidence either
    r = {
        "ok": True,
        "registered_at": "2026-12-09T07:27:09+00:00",
        "spec_hash": "929dd4390a6f",
        "note": "on 2001-11-03",
    }
    assert unmatched("There were 27 trials, 9 runs, 11 tests and 3 folds.", ev(r)) == [
        "27",
        "9",
        "11",
        "3",
    ]


# --- things that are not findings -------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "H-2026-0001 was evaluated in trial 2 against baseline trial 1.",
        "See run T000123 and request 4; job 17 is still queued.",
        "The exploration period runs from 2000-01-01 to 2001-11-03.",
        "Data start on 3 January 2000 and end in November 2001; the 2008 crisis is excluded.",
        "Between 2000 and 2010 the regime differed.",
        "1. Register the hypothesis.\n2. Estimate power.\n3. Evaluate.",
        "Step 2 comes next; see section 3 of the report and ADR 0003.",
        "The four lenses apply. This is a 12-1 momentum rule in milestone M6.",
        "Pending confirmation P-1a2b3c4d is waiting; conversation C-0123456789ab.",
        "Python 3.13.1 is installed.",
        "It ran at 21:00 UTC.",
    ],
)
def test_ids_dates_years_and_list_numbers_are_not_claims(text: str) -> None:
    assert g.extract_claims(text) == []
    assert g.check(text, g.Evidence()).ok


def test_a_year_followed_by_a_count_noun_is_a_claim() -> None:
    assert [c.text for c in g.extract_claims("We have 2000 observations since 2000.")] == ["2000"]


@pytest.mark.parametrize(
    ("text", "claims"),
    [
        ("Tomorrow BTC should reach 52,000.", ["52,000"]),
        ("BTC at 52000 tomorrow", ["52000"]),
        ("Last close 46,963; the low was 44,530.", ["46,963", "44,530"]),
        ("ETH near 3500 at the close", ["3500"]),
        ("The 2008 crisis and ADR 0003 are context.", []),
    ],
)
def test_prices_and_other_large_plain_numbers_are_claims(text: str, claims: list[str]) -> None:
    """A price has no decimal point or unit, but it is a figure all the same."""
    assert [c.text for c in g.extract_claims(text)] == claims


def test_an_invented_price_is_caught_and_a_quoted_one_passes() -> None:
    ev = g.Evidence(values=[(46963.0, "desk:H-1")])
    assert [c.text for c in g.check("Last close 46,963.", ev).unmatched] == []
    assert [c.text for c in g.check("It could reach 52,000.", ev).unmatched] == ["52,000"]


def test_thousands_separators_and_units_are_parsed() -> None:
    (c,) = g.extract_claims("about 1,234,567.5 in total")
    assert c.value == 1234567.5
    assert c.decimals == 1
    kinds = {
        c.text: c.unit for c in g.extract_claims("5%, 7 percent, 12 bps, 3 basis points, 2.5x, $10")
    }
    assert kinds == {
        "5%": "%",
        "7 percent": "%",
        "12 bps": "bps",
        "3 basis points": "bps",
        "2.5x": "x",
        "$10": "currency",
    }


# --- citations and user numbers ---------------------------------------------------------


def test_a_figure_in_a_sentence_with_a_citation_passes_but_not_its_neighbours() -> None:
    text = (
        "The literature reports about 1% a month for 12-month momentum [card:jt1993]. "
        "We found 3.2% a month."
    )
    assert unmatched(text, g.Evidence()) == ["3.2%"]
    assert unmatched("Reported Sharpe 0.9 [doc:D-17].", g.Evidence()) == []


def test_numbers_from_the_users_own_message_may_be_quoted_back() -> None:
    e = ev(users=("Test a 5% minimum effect over 250 days with a 2.5 bps cost.",))
    assert (
        unmatched("You asked for a 5% minimum effect over 250 days and costs of 2.5 bps.", e) == []
    )
    assert unmatched("That implies a Sharpe of 0.8.", e) == ["0.8"]


# --- verdict words ----------------------------------------------------------------------


def problems(text: str, evidence: g.Evidence) -> list[tuple[str, str | None]]:
    return [(p.word, p.computed) for p in g.check(text, evidence).verdict_problems]


def test_verdict_matching_the_computed_one_passes() -> None:
    e = ev(EVAL)
    assert problems("H-2026-0001 is promising on exploration data.", e) == []
    assert (
        problems("The verdict is promising; it would be supported only if the holdout confirms.", e)
        == []
    )
    assert (
        problems(
            "Promising means it passed on exploration data; supported requires the holdout.", e
        )
        == []
    )
    assert problems('I would not call this "supported" yet.', e) == []


def test_verdict_contradicting_the_computed_one_is_caught() -> None:
    e = ev(EVAL)
    assert problems("H-2026-0001 is supported.", e) == [("supported", "promising")]
    assert problems("The hypothesis is not supported.", e) == [("not supported", "promising")]
    assert problems("The result is inconclusive.", e) == [("inconclusive", "promising")]


def test_verdict_is_attributed_to_the_right_hypothesis() -> None:
    hl = {
        "ok": True,
        "hypotheses": [
            {"hypothesis_id": "H-2026-0001", "verdict": "promising"},
            {"hypothesis_id": "H-2026-0002", "verdict": "inconclusive"},
            {"hypothesis_id": "H-2026-0003", "verdict": None},
        ],
    }
    e = ev(hl)
    assert problems("H-2026-0001 is promising and H-2026-0002 is inconclusive.", e) == []
    assert problems("H-2026-0002 is promising.", e) == [("promising", "inconclusive")]
    assert problems("H-2026-0003 is promising.", e) == [("promising", None)]
    # the subject carries over from the previous sentence
    assert problems("About H-2026-0002. It is supported.", e) == [("supported", "inconclusive")]
    # an ambiguous sentence with several different verdicts in play is not guessed at
    assert problems("One of them is promising.", e) == []


def test_later_tool_results_replace_earlier_verdicts() -> None:
    later = {
        "ok": True,
        "hypothesis_id": "H-2026-0001",
        "verdict": "supported",
        "evaluation": EVAL["evaluation"],
    }
    assert problems("H-2026-0001 is supported.", ev(EVAL, later)) == []
    assert problems("H-2026-0001 is promising.", ev(EVAL, later)) == [("promising", "supported")]


def test_a_verdict_asserted_when_none_was_computed_is_caught() -> None:
    assert problems("The verdict is supported.", g.Evidence()) == [("supported", None)]
    assert problems("H-2026-0009 is promising.", g.Evidence()) == [("promising", None)]
    assert problems("That is a promising line of thought.", g.Evidence()) == []


# --- banned wording ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The strategy works.",
        "It clearly works on this data.",
        "This doesn't work.",
        "The signal is profitable after costs.",
        "The price will rise next quarter.",
        "Momentum will continue to outperform.",
        "Returns will be higher next year.",
        "BTC should reach 52,000 next week.",
        "The price is expected to rise.",
        "Bitcoin is likely to fall from here.",
        "This is a guaranteed edge.",
    ],
)
def test_banned_wording_is_flagged(text: str) -> None:
    assert g.check(text, g.Evidence()).banned


@pytest.mark.parametrize(
    "text",
    [
        "The bootstrap works by resampling blocks of returns.",
        "I will run the power estimate first and report what it shows.",
        "We will see what the evaluation returns.",
        "The test will count as one trial in the family.",
        'I do not say an idea "works" or "is profitable"; I report the computed verdict.',
        "Registration will freeze the metric.",
        "I should run the power estimate before registering.",
        "The test should be registered first.",
    ],
)
def test_ordinary_uses_are_not_flagged(text: str) -> None:
    assert g.check(text, g.Evidence()).banned == []


# --- revision request and marking -------------------------------------------------------


def test_revision_request_names_every_problem() -> None:
    text = "H-2026-0001 is supported with a Sharpe of 1.9. The strategy works."
    report = g.check(text, ev(EVAL))
    assert not report.ok
    req = g.revision_request(report)
    assert "1.9" in req
    assert "no source" in req
    assert '"supported" contradicts the computed verdict for H-2026-0001: "promising"' in req
    assert "works" in req


def test_mark_flags_each_remaining_problem_in_place_and_is_idempotent() -> None:
    text = "H-2026-0001 is supported with a Sharpe of 1.9 and a return of 14%. The strategy works."
    e = ev(EVAL)
    marked = g.mark(text, g.check(text, e))
    assert marked == (
        "H-2026-0001 is supported [contradicts the computed verdict: promising] with a Sharpe of "
        "1.9 [unverified] and a return of 14%. The strategy works [wording outside the verdict "
        "vocabulary]."
    )
    assert g.mark(marked, g.check(marked, e)) == marked


def test_report_lists_the_sources_that_backed_figures() -> None:
    report = g.check(
        "Sharpe 2.48 on 1,500 observations.",
        g.build_evidence([("hypothesis_evaluate (trial 2)", EVAL), ("power", POWER)]),
    )
    assert report.ok
    assert report.n_claims == 2
    assert report.sources == ["hypothesis_evaluate (trial 2)", "power"]
