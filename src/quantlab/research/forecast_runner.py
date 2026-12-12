# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Running forecast evaluations on the books (the forecast twin of ``research.runner``).

Every execution writes its ledger row with kind ``forecast`` first, loads the panel
through the point-in-time API, runs the walk-forward driver, stores artefacts and closes
the row, whatever happens. One spec (all its models, one benchmark, one scheme) is one
counted trial in its family; a different hyperparameter, model list, horizon or scoring
choice is a different spec and another trial (docs/adr/0003-trial-counting.md). A
finished trial with the same spec, snapshot, scope, family and kind is returned instead
of re-run.

Kinds. ``forecast`` (the default) is a counted trial. A forecast *hypothesis* also
records runs that offer no selection: ``baseline`` (the benchmark alone, for the power
estimate) and ``robustness`` (checks fixed in the registered plan). They are written to
the ledger like every other execution but do not enter the family trial count.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from quantlab.data.pit import EXPLORATION, AccessScope, Panel, load_panel
from quantlab.data.store import DataStore
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.driver import (
    Comparison,
    ForecastResult,
    required_history,
    run_forecast_eval,
)
from quantlab.engines.forecast.interface import Forecaster
from quantlab.engines.forecast.tuning import TuningRecord
from quantlab.models import registry
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger, TrialKind


@dataclass
class ForecastTrialRun:
    trial_id: int
    spec: ForecastSpec  # with the snapshot resolved
    result: ForecastResult
    reused: bool


def _dir(ctx: ResearchContext, trial_id: int) -> Path:
    return ctx.artefacts / f"T{trial_id:06d}"


def load_forecast_panel(
    store: DataStore, spec: ForecastSpec, forecasters: dict[str, Forecaster], scope: AccessScope
) -> Panel:
    """Load exactly the data a spec needs, through the point-in-time API: the period
    plus the bars of history the models need before the first decision time."""
    return load_panel(
        store,
        spec.dataset,
        snapshot=spec.snapshot,
        start=spec.period.start,
        end=spec.period.end,
        instruments=spec.instruments,
        lookback_bars=required_history(spec, forecasters),
        scope=scope,
    )


def save_forecast_result(ctx: ResearchContext, trial_id: int, result: ForecastResult) -> None:
    d = _dir(ctx, trial_id)
    d.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "times": result.times,
        "decision_index": result.decision_index,
        "fit_index": result.fit_index,
        "realised": result.realised,
    }
    for i, model in enumerate(result.models):
        arrays[f"forecast_{i}"] = result.forecasts[model]
        for j, score in enumerate(result.scores):
            arrays[f"loss_{j}_{i}"] = result.losses[score][model]
    np.savez_compressed(d / "series.npz", **arrays)
    meta = {
        "kind": "forecast",
        "spec_hash": result.spec_hash,
        "dataset": result.dataset,
        "snapshot": result.snapshot,
        "scope": result.scope,
        "synthetic": result.synthetic,
        "periods_per_year": result.periods_per_year,
        "target": result.target,
        "horizon": result.horizon,
        "benchmark": result.benchmark,
        "models": list(result.models),
        "scores": list(result.scores),
        "instruments": list(result.instruments),
        "scored_cells": result.scored_cells,
        "coverage": result.coverage,
        "comparisons": [c.as_dict() for c in result.comparisons],
        "oos_r2": result.oos_r2,
        "labels": result.labels,
        "tuning": {model: record.as_dict() for model, record in result.tuning.items()},
        "quantile_calibration": result.quantile_calibration,
        "summary": result.summary(),
    }
    # Python's json writes NaN/Infinity literals and reads them back; kept for round-trips.
    (d / "results.json").write_text(json.dumps(meta, indent=2, default=float))


def load_forecast_result(ctx: ResearchContext, trial_id: int) -> ForecastResult:
    d = _dir(ctx, trial_id)
    meta = json.loads((d / "results.json").read_text())
    models, scores = tuple(meta["models"]), tuple(meta["scores"])
    with np.load(d / "series.npz") as z:
        forecasts = {m: z[f"forecast_{i}"] for i, m in enumerate(models)}
        losses = {
            s: {m: z[f"loss_{j}_{i}"] for i, m in enumerate(models)} for j, s in enumerate(scores)
        }
        times, decision_index, fit_index = z["times"], z["decision_index"], z["fit_index"]
        realised = z["realised"]
    comparisons = [Comparison(**{**c, "notes": tuple(c["notes"])}) for c in meta["comparisons"]]
    return ForecastResult(
        spec_hash=meta["spec_hash"],
        dataset=meta["dataset"],
        snapshot=meta["snapshot"],
        scope=meta["scope"],
        synthetic=meta["synthetic"],
        periods_per_year=meta["periods_per_year"],
        target=meta["target"],
        horizon=meta["horizon"],
        benchmark=meta["benchmark"],
        models=models,
        scores=scores,
        instruments=tuple(meta["instruments"]),
        times=times,
        decision_index=decision_index,
        fit_index=fit_index,
        forecasts=forecasts,
        realised=realised,
        losses=losses,
        scored_cells=meta["scored_cells"],
        coverage=meta["coverage"],
        comparisons=comparisons,
        oos_r2=meta["oos_r2"],
        labels=meta["labels"],
        # Runs stored before tuning existed have no "tuning" entry.
        tuning={m: TuningRecord.from_dict(d) for m, d in meta.get("tuning", {}).items()},
        quantile_calibration=meta.get("quantile_calibration", {}),
    )


def run_forecast_trial(
    ctx: ResearchContext,
    spec: ForecastSpec,
    *,
    family: str,
    hypothesis_id: str | None = None,
    initiator: str = "user",
    scope: AccessScope = EXPLORATION,
    reuse: bool = True,
    kind: TrialKind = "forecast",
) -> ForecastTrialRun:
    """Execute a forecast-evaluation spec as a recorded trial of the given ledger kind."""
    snapshot = spec.snapshot or ctx.store.latest_snapshot(spec.dataset)
    spec = spec.model_copy(update={"snapshot": snapshot})
    spec_hash = spec.spec_hash()
    ledger = Ledger(ctx.conn)
    if reuse:
        existing = ledger.find_finished(spec_hash, snapshot, scope.name, family=family, kind=kind)
        if existing is not None and (_dir(ctx, existing) / "series.npz").exists():
            return ForecastTrialRun(
                existing, spec, load_forecast_result(ctx, existing), reused=True
            )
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
        forecasters = registry.build_all(spec)
        panel = load_forecast_panel(ctx.store, spec, forecasters, scope)
        result = run_forecast_eval(panel, spec, forecasters, ticket=ticket)
        save_forecast_result(ctx, ticket.trial_id, result)
    except KeyboardInterrupt:
        ledger.cancel(ticket.trial_id, "interrupted")
        raise
    except Exception as exc:
        ledger.fail(ticket.trial_id, f"{type(exc).__name__}: {exc}")
        raise
    headline: dict[str, object] = {
        "target": result.target,
        "horizon": result.horizon,
        "benchmark": result.benchmark,
        "n_periods": len(result.times),
        "mean_loss": {f"{c.model}.{c.score}": c.mean_loss for c in result.comparisons},
        "dm_p_better": {
            f"{c.model}.{c.score}": c.dm_p_better
            for c in result.comparisons
            if c.model != result.benchmark
        },
        "labels": result.labels,
    }
    ledger.finish(ticket.trial_id, headline)
    return ForecastTrialRun(ticket.trial_id, spec, result, reused=False)
