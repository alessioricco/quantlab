# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""When the review lenses run, and what they ask for. In the 2026-12-12 eval round a
request to summarise a draft set off all three reviewers (reading a hypothesis counted
as a finding) and the revision request sent the agent off to spend trials answering
them (ADR 0005, addendum of 2026-12-12)."""

from __future__ import annotations

import pytest

from quantlab.agent import lenses


@pytest.mark.parametrize(
    "tool",
    ["hypothesis_get", "family_summary", "run_get", "data_card", "experiment_estimate_power"],
)
def test_reading_the_record_or_a_power_estimate_is_not_a_finding(tool: str) -> None:
    assert not lenses.reports_findings("Here is the draft's rationale.", [tool])


@pytest.mark.parametrize(
    "tool",
    [
        "hypothesis_evaluate",
        "experiment_run_backtest",
        "experiment_run_variant",
        "experiment_run_forecast_eval",
        "report_render",
    ],
)
def test_results_are_findings(tool: str) -> None:
    assert lenses.reports_findings("Done.", [tool])


def test_a_reported_computed_verdict_is_a_finding_whatever_the_tools() -> None:
    assert lenses.reports_findings(
        "H-2026-0001 is promising.", ["hypothesis_get"], verdicts=["promising"]
    )


def test_a_verdict_word_without_a_computed_verdict_is_not_a_finding() -> None:
    # eval round 2026-12-12, scenario "idea": a power estimate's "likely inconclusive" in
    # the draft set off the reviews, and the turn ended without asking to register
    draft = "The power estimate says the test is likely inconclusive at this effect size."
    assert not lenses.reports_findings(draft, ["experiment_estimate_power"])
    assert not lenses.reports_findings(draft, ["hypothesis_get"], verdicts=[])


def test_a_misstated_verdict_is_still_a_finding() -> None:
    assert lenses.reports_findings(
        "H-2026-0001 is supported.", ["hypothesis_get"], verdicts=["inconclusive"]
    )


def test_revision_request_leaves_trial_spending_checks_to_the_user() -> None:
    c = lenses.Concern(
        severity="medium",
        claim="Costs may be too low.",
        evidence_needed="A cost sweep.",
        suggested_check="Run a cost sweep.",
    )
    outcome = lenses.ReviewOutcome(
        [lenses.LensReview(lens="trader", concerns=[c], verdict_consistency="ok")], {}, {}
    )
    req = lenses.revision_request(outcome)
    assert "spends no trial" in req
    assert "open" in req
    assert "what the user asked" in req
