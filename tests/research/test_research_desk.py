# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The research desk: question -> hypothesis -> the user's yes -> evaluation -> live
forecast -> report folder -> answer from recorded figures."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from researchkit import garch, make_ctx

from quantlab.domain.verdicts import HypothesisStatus
from quantlab.research import desk
from quantlab.research.desk import DeskError, DeskQuestion, Proposal, probability_below
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger
from quantlab.research.live import list_live


def test_probability_below_interpolates_and_never_invents_tails() -> None:
    q = {"0.1": -0.1, "0.5": 0.0, "0.9": 0.2}
    assert probability_below(0.0, q) == (0.5, "exact")
    assert probability_below(0.1, q) == (pytest.approx(0.7), "exact")
    assert probability_below(-0.05, q) == (pytest.approx(0.3), "exact")
    assert probability_below(-0.5, q) == (0.1, "less_than")
    assert probability_below(0.5, q) == (0.9, "more_than")
    with pytest.raises(DeskError):
        probability_below(0.0, {"0.5": 0.0})


def test_questions_are_validated() -> None:
    with pytest.raises(DeskError, match="horizon"):
        DeskQuestion("x", "BTC", 0)
    with pytest.raises(DeskError, match="threshold"):
        DeskQuestion("x", "BTC", 30, threshold=-1.0)


def test_asset_names_resolve_to_real_instruments(monkeypatch: pytest.MonkeyPatch) -> None:
    cards = {
        "binance_spot_1d": SimpleNamespace(synthetic=False),
        "yahoo_daily": SimpleNamespace(synthetic=False),
        "yahoo_crypto_daily": SimpleNamespace(synthetic=False),
        "syn": SimpleNamespace(synthetic=True),
    }
    names = {
        "binance_spot_1d": ["BTCUSDC", "BTCUSDT", "ETHUSDT"],
        "yahoo_daily": ["QQQ", "SPY"],
        "yahoo_crypto_daily": ["BTC-USD", "SOL-USD"],
        "syn": ["A0000", "SPYX"],
    }
    store = SimpleNamespace(
        list_datasets=lambda: list(cards),
        card=lambda ds: cards[ds],
        instruments=lambda ds: names[ds],
    )
    ctx: Any = SimpleNamespace(store=store)
    assert desk.resolve_asset(ctx, "BTC") == ("binance_spot_1d", "BTCUSDT")  # USDT preferred
    assert desk.resolve_asset(ctx, "bitcoin") == ("binance_spot_1d", "BTCUSDT")
    assert desk.resolve_asset(ctx, "Ethereum") == ("binance_spot_1d", "ETHUSDT")
    assert desk.resolve_asset(ctx, "S&P 500") == ("yahoo_daily", "SPY")
    assert desk.resolve_asset(ctx, "btcusdc") == ("binance_spot_1d", "BTCUSDC")
    assert desk.resolve_asset(ctx, "BTC-USD") == ("yahoo_crypto_daily", "BTC-USD")
    assert desk.resolve_asset(ctx, "solana") == ("yahoo_crypto_daily", "SOL-USD")  # Yahoo pair
    assert desk.resolve_asset(ctx, "A0000") == ("syn", "A0000")  # exact synthetic id only
    with pytest.raises(DeskError, match="no dataset has 'DOGE'") as err:
        desk.resolve_asset(ctx, "DOGE")
    assert "BTCUSDT" in str(err.value)
    assert "A0000" not in str(err.value)  # synthetic names are not advertised


def test_ask_needs_a_yes_then_answers_and_reuses(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    q = DeskQuestion("Will A0001 be above 1.1 in a month?", "A0001", 30, threshold=1.1)
    seen: list[Proposal] = []

    # Declined: a draft is kept, nothing is registered, run or forecast.
    no = desk.ask(ctx, q, confirm=lambda p: seen.append(p) or False)
    assert no.status == "declined"
    assert "Nothing was run" in no.answer
    h = HypothesisRegistry(ctx.conn, ctx.store).get(no.hypothesis_id)
    assert h.status is HypothesisStatus.DRAFT
    family = h.family
    assert family == "desk-syn-garch-a0001-distribution"
    assert Ledger(ctx.conn).family_trial_count(family, synthetic=True) == 0
    assert list_live(ctx) == []
    p = seen[0]
    assert (p.horizon_bars, p.instrument, p.dataset) == (21, "A0001", ds)  # 30 days, 252/yr
    assert "spends one counted trial" in p.text()

    # Agreed: registered, evaluated (one trial), forecast, written down.
    yes = desk.ask(ctx, q, confirm=lambda p: True)
    assert yes.status == "answered"
    assert yes.hypothesis_id == no.hypothesis_id  # the draft is reused, not duplicated
    assert Ledger(ctx.conn).family_trial_count(family, synthetic=True) == 1
    h = HypothesisRegistry(ctx.conn, ctx.store).get(yes.hypothesis_id)
    assert h.status is HypothesisStatus.EVALUATED
    expected = "fhs_ewma" if yes.verdict in desk.TRUSTED_VERDICTS else "historical_quantiles"
    assert yes.model_used == expected, yes.verdict
    assert yes.live is not None
    assert yes.live["model"] == expected
    g = yes.figures
    assert g["range_prices"][0] < g["range_prices"][1]
    assert 0.0 <= g["p_up"] <= 1.0
    assert g["p_above"] == pytest.approx(1.0 - g["p_below"])
    assert 0.5 < g["test_interval_coverage"] <= 1.0
    # The answer names its sources and the verdict in the engine's words, and the stale
    # synthetic data are pointed out.
    text = yes.answer
    assert yes.hypothesis_id in text
    assert f"L{yes.live['live_id']}" in text
    assert f'verdict "{yes.verdict}"' in text
    assert "not investment advice" in text
    assert "The data ends on 2007-08-31" in text
    # The folder.
    folder = Path(yes.folder or "")
    assert folder.parent == tmp_path / "home" / "desk"
    assert {f.name for f in folder.iterdir()} == {
        "question.md",
        "answer.md",
        "report.md",
        "answer.json",
    }
    assert (folder / "answer.md").read_text().strip() == text.strip()
    report = (folder / "report.md").read_text()
    assert yes.hypothesis_id in report
    assert f"## Live forecast L{yes.live['live_id']}" in report
    assert json.loads((folder / "answer.json").read_text())["figures"]["p_up"] == g["p_up"]

    # The same question again: no question asked, no new trial, a new forecast.
    def never(p: Proposal) -> bool:
        raise AssertionError("must not ask again")

    again = desk.ask(ctx, q, confirm=never)
    assert again.hypothesis_id == yes.hypothesis_id
    assert Ledger(ctx.conn).family_trial_count(family, synthetic=True) == 1
    assert len(list_live(ctx)) == 2
    assert again.folder != yes.folder


def test_volatility_question(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    garch(ctx)
    a = desk.ask(
        ctx, DeskQuestion("How volatile?", "A0002", 7, kind="volatility"), confirm=lambda p: True
    )
    assert a.status == "answered"
    assert a.horizon_bars == 5
    assert a.model_used in ("garch11", "random_walk")
    assert a.figures["annualised_volatility"] > 0
    assert "Expected volatility" in a.answer
    assert "Chance it ends higher" not in a.answer


def test_volatility_template_is_garch() -> None:
    # ADR 0011, 2026-12-14 addendum: GARCH(1,1) replaced HAR after three supported holdouts.
    t = desk.TEMPLATES["volatility"]
    assert (t.target, t.benchmark, t.candidate, t.score) == (
        "realised_variance",
        "random_walk",
        "garch11",
        "qlike",
    )
    assert t.minimum_effect == 0.05
    assert "GARCH" in t.claim
    assert "HAR" not in t.claim


def test_answer_flags_a_miscalibrated_range() -> None:
    q = DeskQuestion("q", "X", 30)
    a = desk.DeskAnswer(
        "answered",
        q,
        "ds",
        "X",
        1,
        "H-2026-0001",
        None,
        verdict="inconclusive",
        model_used="historical_quantiles",
        model_reason="reason.",
        live={"target": "return_quantiles", "live_id": 3},
        figures={
            "last_observation": "2026-12-10",
            "last_close": 100.0,
            "range_level": 0.8,
            "range_returns": [-0.1, 0.1],
            "range_prices": [90.0, 110.0],
            "p_up": 0.5,
            "p_up_bound": "exact",
            "skill": 0.008,
            "skill_ci": [-0.012, 0.028],
            "evaluation_trial": 2,
            "test_interval_nominal": 0.9,
            "test_interval_coverage": 0.814,
            "test_interval_kupiec_p": 0.0,
        },
    )
    text = desk.compose_answer(a)
    assert "81.4% of the time (it should be 90%)" in text
    assert "treat the range as too narrow" in text
    assert "0.8% better than the simple one" in text
    a.figures["test_interval_kupiec_p"] = 0.4
    assert "too narrow" not in desk.compose_answer(a)
    # Overlapping outcomes: no claim that the gap is real either way.
    a.horizon_bars = 21
    a.figures["test_interval_kupiec_p"] = 0.0
    text = desk.compose_answer(a)
    assert "too narrow" not in text
    assert "this check is rough" in text
    a.figures["skill"] = -0.002
    assert "0.2% worse than the simple one" in desk.compose_answer(a)


def test_ask_from_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from quantlab.entrypoints.cli import app

    ctx = make_ctx(tmp_path)
    garch(ctx)
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()
    question = "Will A0001 be above 1.1 in 30 days?"
    no = runner.invoke(app, ["ask", question, "--no-model"], input="n\n")
    assert no.exit_code == 0, no.output
    out = " ".join(no.output.split())
    assert "Reading the question as: A0001, 30 days ahead, distribution, price level 1.1" in out
    assert "Register this hypothesis and test it?" in out
    assert "Nothing was run" in out
    yes = runner.invoke(app, ["ask", question, "--no-model", "--yes"])
    assert yes.exit_code == 0, yes.output
    out = " ".join(yes.output.split())
    assert "Chance it ends above 1.10" in out
    assert "not investment advice" in out
    assert "(read by rules; worded by code)" in out
    bad = runner.invoke(app, ["ask", "Should I buy BTC?", "--no-model"])
    assert bad.exit_code != 0
    assert "investment advice" in bad.output
    flags = runner.invoke(
        app,
        [
            "ask",
            "anything",
            "--no-model",
            "--asset",
            "A0002",
            "--days",
            "7",
            "--kind",
            "volatility",
            "--yes",
        ],
    )
    assert flags.exit_code == 0, flags.output
    assert "Expected volatility" in flags.output
