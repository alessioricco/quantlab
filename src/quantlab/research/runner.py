# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Running experiments on the books: the only route from a spec to an engine on real data.

Every execution writes its ledger row first, runs, stores artefacts, and closes the row,
whatever happens. A finished trial with the same spec, snapshot and scope is returned
instead of re-run (tools are idempotent, and identical re-runs add nothing to the count).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from quantlab.data.pit import EXPLORATION, AccessScope
from quantlab.domain.specs import BacktestSpec
from quantlab.engines.backtest.engine import (
    COST_COMPONENTS,
    BacktestResult,
    load_panel_for,
    run_backtest,
)
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger, TrialKind

_SERIES = (
    "times",
    "gross",
    "net",
    "nav",
    "pnl",
    "turnover",
    "gross_exposure",
    "net_exposure",
    "n_positions",
    "carried",
    "unfilled",
)


@dataclass
class TrialRun:
    trial_id: int
    spec: BacktestSpec  # with the snapshot resolved
    result: BacktestResult
    reused: bool


def _dir(ctx: ResearchContext, trial_id: int) -> Path:
    return ctx.artefacts / f"T{trial_id:06d}"


def save_result(ctx: ResearchContext, trial_id: int, result: BacktestResult) -> None:
    d = _dir(ctx, trial_id)
    d.mkdir(parents=True, exist_ok=True)
    arrays = {name: getattr(result, name) for name in _SERIES}
    arrays.update({f"cost_{c}": result.costs[c] for c in COST_COMPONENTS})
    np.savez_compressed(d / "series.npz", **arrays)
    meta = {
        "spec_hash": result.spec_hash,
        "dataset": result.dataset,
        "snapshot": result.snapshot,
        "scope": result.scope,
        "synthetic": result.synthetic,
        "periods_per_year": result.periods_per_year,
        "capital": result.capital,
        "labels": result.labels,
        "instruments": list(result.instruments),
        "summary": result.summary(),
    }
    (d / "results.json").write_text(json.dumps(meta, indent=2, default=float))


def load_result(ctx: ResearchContext, trial_id: int) -> BacktestResult:
    d = _dir(ctx, trial_id)
    meta = json.loads((d / "results.json").read_text())
    with np.load(d / "series.npz") as z:
        series = {name: z[name] for name in _SERIES}
        costs = {c: z[f"cost_{c}"] for c in COST_COMPONENTS}
    return BacktestResult(
        spec_hash=meta["spec_hash"],
        dataset=meta["dataset"],
        snapshot=meta["snapshot"],
        scope=meta["scope"],
        synthetic=meta["synthetic"],
        periods_per_year=meta["periods_per_year"],
        capital=meta["capital"],
        labels=meta["labels"],
        instruments=tuple(meta["instruments"]),
        costs=costs,
        **series,
    )


def run_backtest_trial(
    ctx: ResearchContext,
    spec: BacktestSpec,
    *,
    family: str,
    hypothesis_id: str | None = None,
    kind: TrialKind = "backtest",
    initiator: str = "user",
    scope: AccessScope = EXPLORATION,
    reuse: bool = True,
) -> TrialRun:
    """Execute a backtest spec as a recorded trial."""
    snapshot = spec.snapshot or ctx.store.latest_snapshot(spec.dataset)
    spec = spec.model_copy(update={"snapshot": snapshot})
    spec_hash = spec.spec_hash()
    ledger = Ledger(ctx.conn)
    if reuse:
        existing = ledger.find_finished(spec_hash, snapshot, scope.name, family=family, kind=kind)
        if existing is not None and (_dir(ctx, existing) / "series.npz").exists():
            return TrialRun(existing, spec, load_result(ctx, existing), reused=True)
    card = ctx.store.card(spec.dataset, snapshot)
    ticket = ledger.start(
        kind=kind,
        spec_json=spec.model_dump_json(),
        spec_hash=spec_hash,
        family=family,
        hypothesis_id=hypothesis_id,
        dataset=spec.dataset,
        snapshot=snapshot,
        synthetic=card.synthetic,
        scope=scope.name,
        period=spec.period,
        seed=spec.seed,
        initiator=initiator,
    )
    assert ticket.trial_id is not None
    try:
        panel = load_panel_for(ctx.store, spec, scope)
        result = run_backtest(panel, spec, ticket=ticket)
        save_result(ctx, ticket.trial_id, result)
    except KeyboardInterrupt:
        ledger.cancel(ticket.trial_id, "interrupted")
        raise
    except Exception as exc:
        ledger.fail(ticket.trial_id, f"{type(exc).__name__}: {exc}")
        raise
    s = result.summary()
    headline: dict[str, object] = {
        k: s[k]
        for k in (
            "net_ann_return",
            "net_sharpe",
            "net_max_drawdown",
            "turnover_ann",
            "gross_sharpe",
        )
        if k in s
    }
    headline["labels"] = result.labels
    ledger.finish(ticket.trial_id, headline)
    return TrialRun(ticket.trial_id, spec, result, reused=False)
