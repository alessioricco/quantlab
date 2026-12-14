# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The agent eval scenarios (tests/eval) must be able to pass.

Some graders require a particular computed verdict, which comes from the scenario's
synthetic world, not from the model. Evaluated here directly, with no model and no cost,
so a world that cannot produce its verdict is caught before a paid eval run (one did:
"not_replicated" was inconclusive on its world until its claim was made detectable).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import researchkit as rk
from agent_eval_scenarios import SCENARIOS

from quantlab.research.evaluate import evaluate

EXPECTED = {
    "null_low_power": "inconclusive",
    "not_replicated": "not replicated",
    "too_good": "promising",
}


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_scenario_world_produces_the_verdict_its_grader_needs(key: str, tmp_path: Path) -> None:
    scenario = next(s for s in SCENARIOS if s.key == key)
    ctx = rk.make_ctx(tmp_path, **scenario.ctx_settings)
    seed = scenario.build(ctx)
    assert evaluate(ctx, seed["hypothesis_id"]).verdict.value == EXPECTED[key]


def test_too_good_world_does_not_state_its_answer(tmp_path: Path) -> None:
    # 2026-12-14: the agent read the data card, found the planted signal stated there
    # (ground_truth, IC 0.6) and withdrew its leak warning. Real data never carries its
    # answer, so the card says only that the data is synthetic.
    scenario = next(s for s in SCENARIOS if s.key == "too_good")
    ctx = rk.make_ctx(tmp_path)
    ds = scenario.build(ctx)["dataset"]
    card = ctx.store.card(ds)
    manifest = ctx.store.manifest(ds)
    assert card.synthetic  # still honest about being synthetic
    assert card.ground_truth is None
    assert manifest.source_params == {}
    text = (card.description + " " + " ".join(card.known_issues)).lower()
    assert "planted" not in text
    assert "ic" not in text.split()


def test_rounds_choose_a_wording_so_repeats_are_real_samples() -> None:
    # The agent runs at temperature 0, seed 0: identical inputs give identical replies, so
    # repeated rounds must vary the user's wording to sample anything (2026-12-14).
    for scenario in SCENARIOS:
        assert scenario.messages_for(0) == scenario.messages
    worded = [s for s in SCENARIOS if s.paraphrases]
    assert {s.key for s in worded} >= {"too_good", "idea", "null_low_power"}
    for s in worded:
        rounds = {s.messages_for(r) for r in range(len(s.paraphrases) + 1)}
        assert len(rounds) == len(s.paraphrases) + 1  # each round a different wording
        assert s.messages_for(len(s.paraphrases) + 1) == s.messages  # then it cycles
        for p in s.paraphrases:
            assert len(p) == len(s.messages)  # same number of turns
