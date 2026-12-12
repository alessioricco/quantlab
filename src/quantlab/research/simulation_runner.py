# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Simulations on the books: the recorded route from a spec to the simulation engines.

Rule (docs/adr/0003-trial-counting.md): looking at a strategy through a simulation is a
look. Every function here that touches market data first runs the underlying backtest as
a recorded, counted trial through :func:`quantlab.research.runner.run_backtest_trial`
(or reuses the finished run of the same spec in the same family and of the same kind),
and only then hands that trial's ticket to the simulation engine. The simulation is
derived from the recorded trial and adds no further count: its paths, shocked histories
and grid cells are not selection opportunities among strategies, they are views of the
one spec that was counted.

Consequences:

* there is no path from this module to an engine on real data without a ledger row;
* everything runs in exploration scope. A period that reaches the holdout fails in
  ``run_backtest_trial`` with ``LockboxViolation``, the attempt stays in the ledger as a
  failed row, and no simulation runs;
* whether the data is synthetic is read from the loaded panel or the recorded result,
  never from the caller;
* the outcome is stored next to the trial as
  ``artefacts/T<id>/simulation-<kind>-<hash>.json``, where the hash is of the simulation
  specification (so the same simulation of the same trial overwrites itself and a
  different one sits beside it).

:func:`overfitting_from_family` is different in kind: it reads the stored net-return
series of trials that were already run and counted, and runs nothing new.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from quantlab.data.pit import EXPLORATION, Panel
from quantlab.domain.errors import SpecError
from quantlab.domain.hashing import content_hash
from quantlab.domain.simulation import (
    BootstrapSpec,
    MonteCarloSpec,
    ProcessKind,
    ScenarioSpec,
    SweepSpec,
)
from quantlab.domain.specs import BacktestSpec, TrialTicket
from quantlab.engines.backtest.engine import load_panel_for
from quantlab.engines.simulate.bootstrap_worlds import bootstrap_backtest
from quantlab.engines.simulate.montecarlo import Process, fit_process, monte_carlo
from quantlab.engines.simulate.overfitting import NullMethod, max_sharpe_null_from_trials
from quantlab.engines.simulate.result import SimulationResult
from quantlab.engines.simulate.scenarios import ScenarioResult, run_scenario
from quantlab.engines.simulate.sweeps import SweepResult, cost_capacity_sweep
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger
from quantlab.research.runner import TrialRun, load_result, run_backtest_trial

_HASH_CHARS = 12


@dataclass(frozen=True)
class SimulationRun[R]:
    """A simulation derived from one recorded trial.

    ``trial_id`` is the underlying backtest (the counted look); ``reused`` says whether
    that trial already existed in the family (then this call added nothing to the count).
    ``spec`` is the backtest spec with its snapshot resolved; ``artefact`` is the stored
    outcome.
    """

    kind: str
    trial_id: int
    reused: bool
    spec: BacktestSpec
    synthetic: bool
    simulation_hash: str
    artefact: Path
    result: R


@dataclass(frozen=True)
class MonteCarloFit:
    """The process fitted to a recorded trial's net returns and its forward simulation."""

    process: Process
    n_obs_fitted: int
    horizon: int
    periods_per_year: float
    simulation: SimulationResult


@dataclass(frozen=True)
class FamilyOverfitting:
    """Where a family's best (or a named) trial sits among the best of as many skill-less
    strategies with the same return characteristics.

    ``n_counted`` is the family's trial count (distinct specs tried, failures included);
    ``n_finished`` the trials with a stored result; ``used_trial_ids`` the ones that
    entered the null (same observation dates, usable returns); ``skipped`` says why each
    other one did not.
    """

    family: str
    synthetic: bool
    n_counted: int
    n_finished: int
    used_trial_ids: tuple[int, ...]
    skipped: dict[int, str]
    observed_trial_id: int
    observed_sharpe: float
    best_trial_id: int
    n_obs: int
    result: SimulationResult
    labels: list[str] = field(default_factory=list)

    @property
    def n_used(self) -> int:
        return len(self.used_trial_ids)


# --- shared plumbing ------------------------------------------------------------------


def _ticket(run: TrialRun) -> TrialTicket:
    return TrialTicket(trial_id=run.trial_id, spec_hash=run.spec.spec_hash())


def _recorded(ctx: ResearchContext, spec: BacktestSpec, family: str, initiator: str) -> TrialRun:
    """The counted look: run, or reuse within the family, the backtest of ``spec`` on
    exploration data. Raises (leaving a failed ledger row) if it cannot run."""
    return run_backtest_trial(ctx, spec, family=family, initiator=initiator, scope=EXPLORATION)


def _finite(value: Any) -> Any:
    """JSON-safe copy: non-finite floats become strings, numpy scalars become Python."""
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, (bool, str, int)) or value is None:
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else str(number)
    if isinstance(value, np.integer):
        return int(value)
    return str(value)


def simulation_payload(result: SimulationResult) -> dict[str, Any]:
    """A :class:`SimulationResult` as plain data: every metric with its Monte Carlo
    standard errors, the extras and the labels (the per-path draws are not included;
    they are reproducible from the seed)."""
    return {
        "kind": result.kind,
        "seed": result.seed,
        "n_paths": result.n_paths,
        "metrics": {name: dist.as_dict() for name, dist in result.metrics.items()},
        "extras": dict(result.extras),
        "labels": list(result.labels),
    }


def _save(
    ctx: ResearchContext,
    run: TrialRun,
    kind: str,
    simulation: dict[str, Any],
    outcome: dict[str, Any],
) -> tuple[str, Path]:
    digest = content_hash({"kind": kind, "simulation": simulation})
    directory = ctx.artefacts / f"T{run.trial_id:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"simulation-{kind}-{digest[:_HASH_CHARS]}.json"
    document = {
        "kind": kind,
        "trial_id": run.trial_id,
        "spec_hash": run.spec.spec_hash(),
        "dataset": run.spec.dataset,
        "snapshot": run.spec.snapshot,
        "synthetic": run.result.synthetic,
        "scope": EXPLORATION.name,
        "simulation": simulation,
        "simulation_hash": digest,
        "outcome": outcome,
    }
    path.write_text(json.dumps(_finite(document), indent=2, sort_keys=True))
    return digest, path


def _derived[R](
    ctx: ResearchContext,
    spec: BacktestSpec,
    *,
    kind: str,
    family: str,
    initiator: str,
    simulation: dict[str, Any],
    compute: Callable[[TrialRun, Panel, TrialTicket], R],
    outcome: Callable[[R], dict[str, Any]],
) -> SimulationRun[R]:
    """Record the look, then run a panel-based simulation under that trial's ticket."""
    run = _recorded(ctx, spec, family, initiator)
    panel = load_panel_for(ctx.store, run.spec, EXPLORATION)
    result = compute(run, panel, _ticket(run))
    digest, path = _save(ctx, run, kind, simulation, outcome(result))
    return SimulationRun(
        kind=kind,
        trial_id=run.trial_id,
        reused=run.reused,
        spec=run.spec,
        synthetic=panel.synthetic,
        simulation_hash=digest,
        artefact=path,
        result=result,
    )


# --- simulations derived from one recorded trial --------------------------------------


def run_scenario_trial(
    ctx: ResearchContext,
    spec: BacktestSpec,
    scenario: ScenarioSpec,
    *,
    family: str,
    initiator: str = "user",
) -> SimulationRun[ScenarioResult]:
    """Backtest ``spec`` as a recorded trial, then on the same history with the
    scenario's shocks and replay window applied."""
    return _derived(
        ctx,
        spec,
        kind="scenario",
        family=family,
        initiator=initiator,
        simulation=scenario.model_dump(mode="json"),
        compute=lambda run, panel, ticket: run_scenario(panel, run.spec, scenario, ticket=ticket),
        outcome=lambda r: {
            "name": r.name,
            "before": r.before,
            "after": r.after,
            "window_before": r.window_before,
            "delta": r.delta(),
            "n_bars_before": r.n_bars_before,
            "n_bars_after": r.n_bars_after,
            "labels": r.labels,
        },
    )


def run_sweep_trial(
    ctx: ResearchContext,
    spec: BacktestSpec,
    sweep: SweepSpec | None = None,
    *,
    family: str,
    initiator: str = "user",
) -> SimulationRun[SweepResult]:
    """Backtest ``spec`` as a recorded trial, then over a grid of cost multiples and
    capital levels. The grid cells are views of the one counted spec, not further
    trials: they differ from it only in what trading is assumed to cost."""
    grid = sweep or SweepSpec()
    return _derived(
        ctx,
        spec,
        kind="sweep",
        family=family,
        initiator=initiator,
        simulation=grid.model_dump(mode="json"),
        compute=lambda run, panel, ticket: cost_capacity_sweep(
            panel, run.spec, grid, ticket=ticket
        ),
        outcome=lambda r: {
            "table": r.table,
            "break_even": [
                {"capital": b.capital, "status": b.status, "cost_multiple": b.cost_multiple}
                for b in r.break_even
            ],
            "labels": r.labels,
        },
    )


def run_bootstrap_trial(
    ctx: ResearchContext,
    spec: BacktestSpec,
    *,
    family: str,
    n_paths: int,
    block: float | None = None,
    seed: int,
    initiator: str = "user",
) -> SimulationRun[SimulationResult]:
    """Backtest ``spec`` as a recorded trial, then on ``n_paths`` stationary block
    bootstrap histories of the same panel. A row bootstrap weakens any real effect that
    depends on links longer than a block; the observed values are in the extras."""
    sim = BootstrapSpec(n_paths=n_paths, seed=seed, block=block)
    return _derived(
        ctx,
        spec,
        kind="bootstrap",
        family=family,
        initiator=initiator,
        simulation=sim.model_dump(mode="json"),
        compute=lambda run, panel, ticket: bootstrap_backtest(
            panel,
            run.spec,
            n_paths=sim.n_paths,
            block=sim.block,
            seed=sim.seed,
            ticket=ticket,
            quantiles=sim.quantiles,
        ),
        outcome=simulation_payload,
    )


def run_monte_carlo_fit(
    ctx: ResearchContext,
    spec: BacktestSpec,
    kind: ProcessKind,
    *,
    family: str,
    horizon: int,
    n_paths: int,
    seed: int,
    condition_on_last: bool = False,
    initiator: str = "user",
) -> SimulationRun[MonteCarloFit]:
    """Backtest ``spec`` as a recorded trial, fit the named return process to that
    trial's NET return series, and simulate ``n_paths`` forward paths of ``horizon`` bars:
    the distribution of terminal return, maximum drawdown and time under water.

    The fit sees only the recorded series, under the recorded trial's ticket, and whether
    the series is synthetic is taken from the recorded result. The simulated outcomes
    are only as good as the fitted model of returns; the Monte Carlo standard errors
    measure simulation noise, not model error or the error of the fitted parameters.
    """
    run = _recorded(ctx, spec, family, initiator)
    net = np.asarray(run.result.net, dtype=np.float64)
    process = fit_process(
        net,
        kind,
        synthetic=run.result.synthetic,
        ticket=_ticket(run),
        condition_on_last=condition_on_last,
    )
    mc = MonteCarloSpec(
        process=process,
        horizon=horizon,
        n_paths=n_paths,
        seed=seed,
        periods_per_year=run.result.periods_per_year,
    )
    simulation = monte_carlo(mc)
    fit = MonteCarloFit(
        process=process,
        n_obs_fitted=int(net.shape[0]),
        horizon=horizon,
        periods_per_year=run.result.periods_per_year,
        simulation=simulation,
    )
    request = {
        "process": kind,
        "horizon": horizon,
        "n_paths": n_paths,
        "seed": seed,
        "condition_on_last": condition_on_last,
        "fitted_to": "net returns of the recorded trial",
    }
    outcome = {
        "process": process.model_dump(mode="json"),
        "n_obs_fitted": fit.n_obs_fitted,
        **simulation_payload(simulation),
    }
    digest, path = _save(ctx, run, "montecarlo", request, outcome)
    return SimulationRun(
        kind="montecarlo",
        trial_id=run.trial_id,
        reused=run.reused,
        spec=run.spec,
        synthetic=run.result.synthetic,
        simulation_hash=digest,
        artefact=path,
        result=fit,
    )


# --- the family's own overfitting null ------------------------------------------------


def _has_series(ctx: ResearchContext, trial_id: int) -> bool:
    directory = ctx.artefacts / f"T{trial_id:06d}"
    return (directory / "series.npz").exists() and (directory / "results.json").exists()


def overfitting_from_family(
    ctx: ResearchContext,
    family: str,
    *,
    synthetic: bool,
    n_paths: int,
    seed: int,
    method: NullMethod = "bootstrap",
    observed_trial_id: int | None = None,
) -> FamilyOverfitting:
    """Null distribution of the best annualised Sharpe ratio among the strategies
    actually tried in ``family``, built from their stored net-return series, and the
    place of the best trial (or of ``observed_trial_id``) in it.

    Reads stored results only; no trial is run or recorded. The trials are the family's
    counted, finished exploration trials on synthetic or real data as ``synthetic`` says
    (the two are counted separately, ADR 0003). The null resamples whole rows, so the
    trials must share their observation dates: the group with the most trials is used
    (the one containing ``observed_trial_id`` when it is given), and the rest are listed
    in ``skipped`` with the reason, as are forecast trials (no return series) and trials
    whose returns are constant or not finite. When fewer trials enter the null than the
    family's count, the null understates how good the best of the whole family would
    look by luck; the result says so.
    """
    ledger = Ledger(ctx.conn)
    rows = ledger.family_trials(family, synthetic=synthetic)
    n_counted = ledger.family_trial_count(family, synthetic=synthetic)
    if not rows:
        raise SpecError(
            f"family '{family}' has no finished {'synthetic' if synthetic else 'real-data'} "
            "exploration trials to build a null from"
        )
    skipped: dict[int, str] = {}
    series: dict[int, np.ndarray] = {}
    times: dict[int, bytes] = {}
    ppy: dict[int, float] = {}
    for row in rows:
        tid = int(row["trial_id"])
        if not _has_series(ctx, tid):
            skipped[tid] = f"no stored return series (kind '{row['kind']}')"
            continue
        stored = load_result(ctx, tid)
        net = np.asarray(stored.net, dtype=np.float64)
        if net.ndim != 1 or not bool(np.all(np.isfinite(net))):
            skipped[tid] = "net returns are not finite"
            continue
        if net.shape[0] == 0 or float(np.ptp(net)) == 0.0:
            skipped[tid] = "net returns are constant (the strategy never traded)"
            continue
        series[tid] = net
        times[tid] = np.asarray(stored.times).tobytes()
        ppy[tid] = float(stored.periods_per_year)
    if observed_trial_id is not None and observed_trial_id not in series:
        reason = skipped.get(observed_trial_id, "it is not a counted, finished trial of the family")
        raise SpecError(f"trial {observed_trial_id} cannot be placed in the null: {reason}")
    if not series:
        raise SpecError(f"family '{family}' has no trial with a usable stored return series")

    groups: dict[tuple[bytes, float], list[int]] = {}
    for tid in series:
        groups.setdefault((times[tid], ppy[tid]), []).append(tid)
    if observed_trial_id is not None:
        key = (times[observed_trial_id], ppy[observed_trial_id])
    else:
        # Most trials first; ties go to the group holding the earliest trial.
        key = min(groups, key=lambda k: (-len(groups[k]), min(groups[k])))
    used = sorted(groups[key])
    for tid in series:
        if tid not in used:
            skipped[tid] = "different observation dates from the trials used"

    matrix = np.column_stack([series[tid] for tid in used])
    periods_per_year = key[1]
    sharpes = matrix.mean(axis=0) / matrix.std(axis=0, ddof=1) * math.sqrt(periods_per_year)
    best = used[int(np.argmax(sharpes))]
    observed_id = observed_trial_id if observed_trial_id is not None else best
    observed = float(sharpes[used.index(observed_id)])
    result = max_sharpe_null_from_trials(
        matrix,
        periods_per_year=periods_per_year,
        n_paths=n_paths,
        seed=seed,
        method=method,
        observed_sharpe=observed,
    )
    labels = list(result.labels)
    labels.append(
        f"null built from {len(used)} of the family's {n_counted} counted trials "
        f"({len(rows)} finished with a stored result)"
    )
    if len(used) < n_counted:
        labels.append(
            "fewer trials entered the null than were tried: the best of the whole family "
            "would look better by luck than this null says, so the p-value is too small"
        )
    if len(used) == 1:
        labels.append("a single trial: the null is that of one strategy, with no selection")
    return FamilyOverfitting(
        family=family,
        synthetic=synthetic,
        n_counted=n_counted,
        n_finished=len(rows),
        used_trial_ids=tuple(used),
        skipped=dict(sorted(skipped.items())),
        observed_trial_id=observed_id,
        observed_sharpe=observed,
        best_trial_id=best,
        n_obs=int(matrix.shape[0]),
        result=result,
        labels=labels,
    )
