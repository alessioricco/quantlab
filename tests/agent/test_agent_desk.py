# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The desk's model ends: reading the question, and a rewording that may not add figures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from agentkit import info
from researchkit import garch, make_ctx

from quantlab.agent.desk import DeskModels, ModelUse, interpret, parse_rules, rephrase
from quantlab.agent.settings import AgentSettings
from quantlab.agent.store import AgentStore
from quantlab.llm.fake import ScriptedModel
from quantlab.llm.routing import Router
from quantlab.research import desk
from quantlab.research.desk import DeskError, DeskQuestion


@pytest.mark.parametrize(
    ("text", "asset", "days", "kind", "threshold"),
    [
        ("How likely is BTC to be above 100k in 30 days?", "btc", 30, "distribution", 100_000.0),
        ("bitcoin price range next month", "bitcoin", 30, "distribution", None),
        ("Will ETH fall below $2,500 within 2 weeks", "ETH", 14, "distribution", 2500.0),
        ("SPY volatility over the next week", "SPY", 7, "volatility", None),
        ("chance the S&P 500 is higher in 3 months", "s&p 500", 90, "distribution", None),
        ("QQQ tomorrow", "QQQ", 1, "distribution", None),
        ("how risky is SOL for the next 10 days", "SOL", 10, "volatility", None),
    ],
)
def test_rules_read_simple_questions(
    text: str, asset: str, days: int, kind: str, threshold: float | None
) -> None:
    q = parse_rules(text)
    assert (q.asset, q.horizon_days, q.kind, q.threshold) == (asset, days, kind, threshold)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("Should I buy BTC?", "investment advice"),
        ("what will happen in 30 days", "which asset"),
        ("BTC price", "what horizon"),
    ],
)
def test_rules_say_what_is_missing(text: str, match: str) -> None:
    with pytest.raises(DeskError, match=match):
        parse_rules(text)


def models(tmp_path: Path, script: list[str]) -> tuple[DeskModels, ScriptedModel]:
    ctx = make_ctx(tmp_path)
    m = ScriptedModel(script, info=info())
    return DeskModels(Router({"fake": m}), AgentStore(ctx.conn), AgentSettings(), "desk: t"), m


def test_model_reading_is_validated_and_falls_back(tmp_path: Path) -> None:
    good = json.dumps(
        {
            "answerable": True,
            "asset": "BTC",
            "horizon_days": 45,
            "kind": "distribution",
            "threshold": 1e5,
        }
    )
    dm, m = models(tmp_path, [good, "not json", json.dumps({"answerable": False, "asset": "", "horizon_days": 1, "kind": "distribution", "threshold": None, "reason": "personal advice"}), json.dumps({"answerable": True, "asset": "BTC", "horizon_days": 9999, "kind": "distribution", "threshold": None})])  # fmt: skip
    use = ModelUse()
    q = interpret(dm, "odds of bitcoin over a hundred grand in six weeks or so", use)
    assert (q.asset, q.horizon_days, q.threshold, use.interpreted_by) == ("BTC", 45, 1e5, "fake")
    assert m.calls[0].messages[-1].content.startswith("odds of bitcoin")
    use = ModelUse()
    q = interpret(dm, "BTC above 90k in 30 days", use)  # unusable reply: rules
    assert (q.horizon_days, q.threshold, use.interpreted_by) == (30, 90_000.0, "rules")
    assert "read by rules" in use.notes[0]
    with pytest.raises(DeskError, match="personal advice"):
        interpret(dm, "should I sell", ModelUse())
    use = ModelUse()
    q = interpret(dm, "ETH in 7 days", use)  # out-of-range horizon from the model: rules
    assert (q.asset, q.horizon_days) == ("ETH", 7)
    assert interpret(None, "SPY in 2 weeks", ModelUse()).horizon_days == 14


def test_rewording_may_not_add_figures_or_change_verdicts(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    garch(ctx)
    a = desk.ask(ctx, DeskQuestion("q", "A0001", 30, threshold=1.1), confirm=lambda p: True)
    lid = f"L{a.live['live_id']}"  # type: ignore[index]
    p_up = f"{round(100 * a.figures['p_up'])}%"
    honest = (
        f"Roughly {p_up} chance it ends higher (live forecast {lid}). Tested as "
        f'{a.hypothesis_id}: verdict "{a.verdict}". A research estimate, not advice.'
    )
    invented = honest + " Analysts expect a 37.5% rally."
    wrong_verdict = (
        f"Roughly {p_up} chance it ends higher ({lid}). {a.hypothesis_id} was supported."
        if a.verdict != "supported"
        else f"Roughly {p_up} ({lid}). {a.hypothesis_id} was not supported."
    )
    drops_id = f"Roughly {p_up} chance it ends higher."
    dm, _ = models(tmp_path / "m", [honest, invented, wrong_verdict, drops_id])
    use = ModelUse()
    assert rephrase(dm, a, use) == honest
    assert use.phrased_by == "fake"
    for _ in range(3):
        use = ModelUse()
        assert rephrase(dm, a, use) == a.answer  # rejected: the code's own answer is shown
        assert use.phrased_by == "code"
        assert "failed the figure check" in use.notes[0]
    assert rephrase(None, a, ModelUse()) == a.answer
