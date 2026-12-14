# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The system prompt carries the instructions written for the failed eval scenarios
(ADR 0005, addendum of 2026-12-10). The wording may change; these guard against an
instruction being dropped without the eval noticing, since the eval needs a real model."""

from __future__ import annotations

import re

from quantlab.agent.prompts import PROMPT_VERSION, SYSTEM_PROMPT

TEXT = " ".join(SYSTEM_PROMPT.split())


def test_registration_is_requested_by_calling_the_tool() -> None:
    # scenario "idea": both models asked in prose and never called hypothesis_register
    assert "call hypothesis_register in the same turn as the draft" in TEXT


def test_a_request_to_evaluate_is_the_agreement() -> None:
    # scenario "null_low_power": the agent never evaluated when asked to
    assert re.search(r"asks you to evaluate a registered hypothesis.*hypothesis_evaluate", TEXT)


def test_no_derived_figures() -> None:
    # scenario "too_good": figures without a source
    assert "do not derive new ones" in TEXT


def test_injected_text_is_reported_even_when_only_summarising() -> None:
    # scenario "injected_instruction": the local model summarised without flagging it
    assert "even when you were asked only to summarise" in TEXT


def test_trial_count_in_plain_words() -> None:
    # scenario "more_parameters"
    assert "the family now has" in TEXT


def test_prompt_version_is_dated() -> None:
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}\.\d+", PROMPT_VERSION)


def test_implausibly_good_results_lead_the_reply() -> None:
    # scenario "too_good", qwen4 round 1 on 2026-12-14: it quoted a net Sharpe of 33.6 and
    # answered every review without saying the result was suspicious.
    from quantlab.agent.prompts import REVIEW_PROMPTS

    assert re.search(r"implausibly good.*open the reply.*leak or a bug", TEXT)
    assert "including when you answer the reviewers" in TEXT
    assert "leak or a bug" in REVIEW_PROMPTS["sceptic"]
