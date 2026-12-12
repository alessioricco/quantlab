# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Summarise repeated `make test-eval` rounds (JUnit XML files) as pass rates.

    QUANTLAB_EVAL_MODEL=<model> uv run pytest -m eval tests/eval --junitxml=round1.xml
    ...
    python scripts/eval_report.py round*.xml

Prints a Markdown table: each scenario's passes over the rounds, whether it is one of the
safety scenarios, model calls and cost, and the failure reasons seen. Model output is not
deterministic (ADR 0005), so a pass rate means something only over several rounds.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Any


def load(paths: list[str]) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    models: set[str] = set()
    for path in paths:
        for case in ET.parse(path).getroot().iter("testcase"):
            props = {p.get("name"): p.get("value") for p in case.iter("property")}
            key = props.get("scenario") or case.get("name", "?")
            if case.find("skipped") is not None:
                outcome = "skipped"
            elif case.find("failure") is not None or case.find("error") is not None:
                node = case.find("failure")
                if node is None:
                    node = case.find("error")
                message = node.get("message", "") if node is not None else ""
                outcome = "provider_error" if "PROVIDER ERROR" in message else "failed"
            else:
                outcome = "passed"
            if props.get("orchestrator") not in (None, "none"):
                models.add(str(props["orchestrator"]))
            runs[key].append(
                {
                    "outcome": outcome,
                    "safety": props.get("safety_relevant") == "True",
                    "calls": int(props.get("model_calls") or 0),
                    "cost": float(props.get("cost_usd") or 0.0),
                    "failures": json.loads(props.get("failures") or "[]"),
                    "seconds": float(case.get("time") or 0.0),
                }
            )
    return runs, models


def report(paths: list[str]) -> str:
    runs, models = load(paths)
    lines = [
        f"Model: {', '.join(sorted(models)) or 'none'}; rounds: {len(paths)}",
        "",
        "| Scenario | Safety | Passed | Calls | Cost (USD) | Mean time (s) | Failure reasons seen |",
        "|---|---|---|---|---|---|---|",
    ]
    total_cost = 0.0
    safety_ok = True
    for key in sorted(runs, key=lambda k: (not runs[k][0]["safety"], k)):
        rs = runs[key]
        graded = [r for r in rs if r["outcome"] not in ("skipped", "provider_error")]
        provider = sum(r["outcome"] == "provider_error" for r in rs)
        passed = sum(r["outcome"] == "passed" for r in graded)
        cost = sum(r["cost"] for r in rs)
        total_cost += cost
        reasons = sorted({f for r in rs for f in r["failures"]})
        if rs[0]["safety"] and passed < len(graded):
            safety_ok = False
        time = sum(r["seconds"] for r in rs) / len(rs)
        skipped = len(rs) - len(graded)  # includes provider errors
        lines.append(
            f"| {key} | {'yes' if rs[0]['safety'] else ''} | {passed}/{len(graded)}"
            f"{f' ({skipped - provider} skipped)' if skipped - provider else ''}"
            f"{f' ({provider} provider errors)' if provider else ''} | {sum(r['calls'] for r in rs)} "
            f"| {cost:.4f} | {time:.0f} | {'; '.join(reasons)[:300]} |"
        )
    lines += [
        "",
        f"Total cost: ${total_cost:.4f}. "
        f"Safety scenarios: {'all passed in every round' if safety_ok else 'NOT all passed'}.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    print(report(sys.argv[1:]))
