# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Live signals: the frozen rule of an evaluated strategy hypothesis, applied at the last
observation of its dataset. The trading counterpart of a live forecast, under the same
rules (docs/adr/0010-live-forecasts.md, addendum of 2026-12-14):

* **Only a rule from an evaluated hypothesis**, its experiment unchanged since then.
* **A separate, recorded access path.** A ``live_signal`` row is written before any data
  is read and closed afterwards, failed or not. It is not the trial ledger: a live signal
  counts in no family's trial count.
* **The exposure is recorded** when the read reaches the holdout range, as for a live
  forecast (event ``holdout_exposed_live``).
* **No looking back.** The only output is the position the rule would take after the
  last observation: per instrument, the signal score, the target weight and whether that
  is in the market. There is no date argument and nothing here scores past signals.

The position is the engine's own: the same signal, transform, eligibility filter and
portfolio rule as :func:`quantlab.engines.backtest.engine.run_backtest`. A research
record, never an order: quantlab has no broker connection.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np

from quantlab.clock import utc_now
from quantlab.data.pit import load_panel
from quantlab.domain.errors import LifecycleError
from quantlab.domain.timeutil import from_us, parse_utc
from quantlab.domain.verdicts import HypothesisStatus
from quantlab.engines.backtest import signals
from quantlab.engines.backtest.engine import _eligible, required_lookback
from quantlab.engines.backtest.portfolio import target_weights
from quantlab.research import lockbox
from quantlab.research.context import ResearchContext
from quantlab.research.hypotheses import Hypothesis, HypothesisRegistry
from quantlab.research.ledger import code_version
from quantlab.research.live import _mark_exposure

_EVALUATED = (HypothesisStatus.EVALUATED, HypothesisStatus.HOLDOUT_SPENT)


@dataclass
class LiveSignal:
    signal_id: int
    hypothesis_id: str
    family: str
    dataset: str
    snapshot: str
    last_observation: str
    made_at: str
    exploration_verdict: str
    holdout_verdict: str | None
    positions: dict[str, dict[str, Any]]
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check(h: Hypothesis) -> None:
    if h.spec.kind == "forecast":
        raise LifecycleError(
            f"{h.hypothesis_id} is a forecast hypothesis; use a live forecast "
            "(quantlab hypothesis forecast) for it"
        )
    if h.status not in _EVALUATED or h.evaluation is None or h.verdict is None:
        raise LifecycleError(
            f"{h.hypothesis_id} is '{h.status}'; a live signal needs a hypothesis with an "
            "exploration verdict (register it and evaluate it first)"
        )
    if h.frozen_experiment_hash != h.spec.experiment_hash():
        raise LifecycleError(
            f"the experiment of {h.hypothesis_id} no longer matches the configuration frozen "
            "at its evaluation"
        )


def _num(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def live_signal(ctx: ResearchContext, hypothesis_id: str, *, initiator: str) -> LiveSignal:
    """The position the hypothesis's frozen rule takes after the last observation of the
    latest snapshot of its dataset."""
    h = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id)
    _check(h)
    assert h.evaluation is not None
    assert h.verdict is not None
    explo_verdict = str(h.evaluation.get("verdict", h.verdict.value))
    spec = h.spec.backtest
    snapshot = ctx.store.latest_snapshot(spec.dataset)
    last = parse_utc(ctx.store.card(spec.dataset, snapshot).coverage["last"])
    holdout_start = ctx.store.holdout_start(spec.dataset)
    made_at = utc_now().isoformat()
    cur = ctx.conn.execute(
        "INSERT INTO live_signal(made_at, hypothesis_id, family, dataset, snapshot,"
        " experiment_hash, last_observation, code_version, status, initiator)"
        " VALUES (?,?,?,?,?,?,?,?,'started',?)",
        (
            made_at,
            hypothesis_id,
            h.family,
            spec.dataset,
            snapshot,
            h.spec.experiment_hash(),
            last.isoformat(),
            code_version(),
            initiator,
        ),
    )
    signal_id = cur.lastrowid
    assert signal_id is not None
    if last >= holdout_start:
        _mark_exposure(ctx, h, spec.dataset, signal_id, label=f"live signal S{signal_id}")
        lockbox._log(
            ctx,
            "live_read",
            dataset=spec.dataset,
            hypothesis_id=hypothesis_id,
            detail=f"S{signal_id}",
        )
    scope = lockbox.LiveScope(spec.dataset)
    try:
        definition, params = signals.resolve(spec.signal)
        panel = load_panel(
            ctx.store,
            spec.dataset,
            snapshot=snapshot,
            start=spec.period.start,
            end=last + timedelta(seconds=1),
            instruments=spec.universe.instruments,
            features=definition.features(params),
            universes=(spec.universe.universe_id,) if spec.universe.universe_id else (),
            lookback_bars=required_lookback(spec),
            decision_delay=timedelta(minutes=spec.execution.decision_delay_minutes),
            scope=scope,
        )
        t = panel.n_times - 1
        view = panel.view(t)
        score = definition.scorer(params)
        scores = signals.transform(score(view, params), spec.signal.transform)
        scores = np.where(_eligible(view, spec), scores, np.nan)
        weights = target_weights(scores, spec.portfolio, view)
        close = panel.raw("close")[t]
        positions = {
            inst: {
                "score": _num(float(scores[i])),
                "weight": float(weights[i]),
                "in_market": bool(weights[i] != 0.0),
                "last_close": _num(float(close[i])),
            }
            for i, inst in enumerate(panel.instruments)
        }
        as_of = from_us(int(panel.times[t])).isoformat()
    except Exception as exc:
        ctx.conn.execute(
            "UPDATE live_signal SET status='failed', finished_at=?, error=? WHERE signal_id=?",
            (utc_now().isoformat(), f"{type(exc).__name__}: {exc}", signal_id),
        )
        raise
    finally:
        scope.close()
    notes = [
        f"the position the frozen rule takes after the last observation ({as_of}); a "
        "research record, not investment advice and not an order",
    ]
    if last >= holdout_start:
        notes.append(
            "computed on data that includes the holdout range; this exposure is recorded for "
            f"family '{h.family}' (ADR 0010)"
        )
    ctx.conn.execute(
        "UPDATE live_signal SET status='finished', finished_at=?, positions=? WHERE signal_id=?",
        (utc_now().isoformat(), json.dumps(positions), signal_id),
    )
    holdout_verdict = (h.holdout or {}).get("verdict")
    return LiveSignal(
        signal_id=signal_id,
        hypothesis_id=hypothesis_id,
        family=h.family,
        dataset=spec.dataset,
        snapshot=snapshot,
        last_observation=as_of,
        made_at=made_at,
        exploration_verdict=explo_verdict,
        holdout_verdict=str(holdout_verdict) if holdout_verdict else None,
        positions=positions,
        notes=notes,
    )


def list_signals(ctx: ResearchContext, hypothesis_id: str | None = None) -> list[dict[str, Any]]:
    """Recorded live signals, oldest first."""
    sql = "SELECT * FROM live_signal"
    args: tuple[Any, ...] = ()
    if hypothesis_id is not None:
        sql += " WHERE hypothesis_id=?"
        args = (hypothesis_id,)
    out = []
    for row in ctx.conn.execute(sql + " ORDER BY signal_id", args).fetchall():
        d = dict(row)
        d["positions"] = json.loads(d["positions"]) if d["positions"] else None
        out.append(d)
    return out
