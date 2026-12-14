# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Live signals (ADR 0010, addendum of 2026-12-14): the frozen rule of an evaluated
strategy hypothesis applied at the last observation. Who may ask, what is recorded, what
is exposed, and that the position is the engine's own."""

from __future__ import annotations

import inspect
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from researchkit import forecast_hypothesis, garch, hypothesis, make_ctx, planted

from quantlab.data.pit import load_panel
from quantlab.domain.errors import LifecycleError
from quantlab.domain.timeutil import parse_utc
from quantlab.engines.backtest import signals
from quantlab.engines.backtest.portfolio import target_weights
from quantlab.research import live_signal, lockbox
from quantlab.research.evaluate import evaluate
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger


def _evaluated(ctx: Any, ds: str, **kw: Any) -> str:
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(hypothesis(ctx, ds, **kw))
    registry.register(hid, user_confirmed=True)
    evaluate(ctx, hid)
    return hid


def test_only_an_evaluated_strategy_hypothesis_gives_a_live_signal(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(hypothesis(ctx, ds))
    with pytest.raises(LifecycleError, match="exploration verdict"):
        live_signal.live_signal(ctx, hid, initiator="test")
    fds = garch(ctx)
    fid = registry.draft(forecast_hypothesis(ctx, fds))
    with pytest.raises(LifecycleError, match="forecast hypothesis"):
        live_signal.live_signal(ctx, fid, initiator="test")
    assert live_signal.list_signals(ctx) == []  # refusals leave no record


def test_live_signal_is_the_engines_position_recorded_exposed_and_not_a_trial(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx)
    hid = _evaluated(ctx, ds)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    sibling = registry.draft(hypothesis(ctx, ds, title="sibling"))
    ledger = Ledger(ctx.conn)
    trials_before = ledger.list(limit=1000)

    sig = live_signal.live_signal(ctx, hid, initiator="test")

    last = parse_utc(ctx.store.card(ds).coverage["last"])
    assert parse_utc(sig.last_observation) == last
    assert last >= ctx.store.holdout_start(ds)
    assert sig.exploration_verdict == registry.get(hid).verdict.value  # type: ignore[union-attr]
    # The same weights the engine would target at the last bar, computed independently.
    spec = registry.get(hid).spec.backtest
    definition, params = signals.resolve(spec.signal)
    panel = load_panel(
        ctx.store,
        ds,
        start=spec.period.start,
        end=last,
        instruments=spec.universe.instruments,
        features=definition.features(params),
        lookback_bars=600,
        scope=lockbox.LiveScope(ds),
    )
    view = panel.view(panel.n_times - 1)
    scores = signals.transform(definition.fn(view, params), spec.signal.transform)
    weights = target_weights(scores, spec.portfolio, view)
    got = np.array([sig.positions[i]["weight"] for i in panel.instruments])
    np.testing.assert_allclose(got, weights)
    for inst, pos in sig.positions.items():
        assert pos["in_market"] == (pos["weight"] != 0.0)
        assert set(pos) == {"score", "weight", "in_market", "last_close"}
        assert inst in panel.instruments
    # Recorded, not counted; the holdout read is recorded for the family.
    assert ledger.list(limit=1000) == trials_before
    rows = live_signal.list_signals(ctx, hid)
    assert [r["status"] for r in rows] == ["finished"]
    assert rows[0]["signal_id"] == sig.signal_id
    events = [e["event"] for e in registry.events(sibling)]
    assert "holdout_exposed_live" in events
    with pytest.raises(sqlite3.IntegrityError):
        ctx.conn.execute("DELETE FROM live_signal")
    with pytest.raises(sqlite3.IntegrityError):
        ctx.conn.execute("UPDATE live_signal SET positions='{}'")


def test_no_date_argument_so_no_looking_back() -> None:
    params = inspect.signature(live_signal.live_signal).parameters
    assert set(params) == {"ctx", "hypothesis_id", "initiator"}


def test_cli_signal_prints_the_position_and_refuses_an_unevaluated_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from quantlab.entrypoints import cli
    from quantlab.entrypoints.cli import app

    ctx = make_ctx(tmp_path)
    ds = planted(ctx)
    hid = _evaluated(ctx, ds)
    draft = HypothesisRegistry(ctx.conn, ctx.store).draft(hypothesis(ctx, ds, title="draft"))
    monkeypatch.setattr(cli, "_ctx", lambda: ctx)
    res = CliRunner().invoke(app, ["hypothesis", "signal", hid])
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "live signal S1" in out
    assert "in the market" in out or "in cash" in out
    assert "not an order" in out
    bad = CliRunner().invoke(app, ["hypothesis", "signal", draft])
    assert bad.exit_code != 0
