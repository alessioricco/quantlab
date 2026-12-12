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
