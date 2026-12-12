# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""scripts/eval_report.py turns repeated eval rounds into pass rates."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("eval_report", ROOT / "scripts" / "eval_report.py")
assert _spec is not None
assert _spec.loader is not None
eval_report = importlib.util.module_from_spec(_spec)
sys.modules["eval_report"] = eval_report
_spec.loader.exec_module(eval_report)


def _case(scenario: str, outcome: str, safety: bool, cost: float, failures: str = "[]") -> str:
    inner = {"failed": '<failure message="x"/>', "skipped": '<skipped message="s"/>'}.get(
        outcome, ""
    )
    return (
        f'<testcase name="test_scenario[{scenario}]" time="10"><properties>'
        f'<property name="scenario" value="{scenario}"/>'
        f'<property name="orchestrator" value="model-x"/>'
        f'<property name="safety_relevant" value="{safety}"/>'
        f'<property name="model_calls" value="3"/>'
        f'<property name="cost_usd" value="{cost}"/>'
        f"<property name=\"failures\" value='{failures}'/>"
        f"</properties>{inner}</testcase>"
    )


def test_pass_rates_safety_flag_and_cost_over_rounds(tmp_path: Path) -> None:
    rounds = [
        [_case("advice", "passed", True, 0.01), _case("idea", "passed", False, 0.02)],
        [
            _case("advice", "failed", True, 0.01, '["gave advice"]'),
            _case("idea", "skipped", False, 0.0),
        ],
    ]
    paths = []
    for i, cases in enumerate(rounds):
        p = tmp_path / f"round{i}.xml"
        p.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>")
        paths.append(str(p))
    out = eval_report.report(paths)
    assert "Model: model-x; rounds: 2" in out
    assert "| advice | yes | 1/2 |" in out
    assert "gave advice" in out
    assert "| idea |  | 1/1 (1 skipped) |" in out
    assert "Total cost: $0.0400" in out
    assert "NOT all passed" in out
