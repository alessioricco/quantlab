# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Simulation tools: what would this look like in other worlds, and how good would the
best of N look if nothing were real?

Every tool that touches market data goes through ``quantlab.research.simulation_runner``,
which first records the underlying backtest as a counted trial of the named family (or
reuses it) and derives the simulation from that trial (docs/adr/0003-trial-counting.md).
A simulation of a spec that is new in its family therefore costs one trial; repeating it,
or simulating a spec already run there, costs none. Nothing here can read the holdout.

Inputs are bounded (paths, horizon, grid size) so a calling model cannot start an
unbounded computation, and take no file paths, SQL or URLs. Results are compact: IDs,
headline numbers with their Monte Carlo standard errors, labels and the dataset's
limitations; the full outcome is the artefact stored next to the trial.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quantlab.domain.simulation import OverfittingSpec, ScenarioSpec, SweepSpec
from quantlab.domain.specs import BacktestSpec
from quantlab.engines.simulate.overfitting import simulate_max_sharpe_null
from quantlab.engines.simulate.result import SimulationResult
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger
from quantlab.research.simulation_runner import (
    SimulationRun,
    overfitting_from_family,
    run_bootstrap_trial,
    run_monte_carlo_fit,
    run_scenario_trial,
    run_sweep_trial,
)
from quantlab.tools.custom import custom_signals
from quantlab.tools.registry import Tool, ToolRegistry

NOT_ADVICE = (
    "A simulation of a hypothesis on past or simulated data; not investment advice and "
    "not a prediction."
)
MAX_PATHS = 5000
MAX_SEED = 2**32 - 1
MAX_NULL_DRAWS = 200_000_000  # n_paths * n_obs * n_trials of the pure-noise demonstration
MAX_SWEEP_CELLS = 60
FAMILY = r"^[a-z0-9][a-z0-9\-]*$"
_SCENARIO_HEADLINE = (
    "net_sharpe",
    "net_ann_return",
    "net_total_return",
    "net_max_drawdown",
    "cost_total_ann",
    "turnover_ann",
)


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OverfittingIn(_In):
    n_trials: int = Field(ge=1, le=2000, description="number of variants tried")
    n_obs: int = Field(ge=4, le=20000, description="observations (bars) per backtest")
    avg_correlation: float = Field(
        default=0.0, ge=0, lt=1, description="average correlation between the variants"
    )
    periods_per_year: float = Field(default=252.0, gt=0, le=100000)
    observed_sharpe: float | None = Field(
        default=None,
        ge=-100,
        le=100,
        description="annualised Sharpe ratio to place in the noise distribution",
    )
    n_paths: int = Field(default=2000, ge=2, le=MAX_PATHS)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)

    @model_validator(mode="after")
    def _bounded(self) -> OverfittingIn:
        if self.n_paths * self.n_obs * self.n_trials > MAX_NULL_DRAWS:
            raise ValueError(
                f"n_paths * n_obs * n_trials must not exceed {MAX_NULL_DRAWS}; use fewer paths"
            )
        return self


class FamilyOverfittingIn(_In):
    family: str = Field(pattern=FAMILY, max_length=80)
    synthetic: bool = Field(
        default=False, description="true to use the family's trials on synthetic data"
    )
    method: Literal["bootstrap", "sign_flip"] = "bootstrap"
    observed_trial_id: int | None = Field(
        default=None, ge=1, description="trial to place in the null (default: the best one)"
    )
    n_paths: int = Field(default=2000, ge=2, le=MAX_PATHS)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)


class _SpecIn(_In):
    spec: BacktestSpec
    family: str = Field(
        pattern=FAMILY, max_length=80, description="family the underlying trial is counted in"
    )


class BootstrapIn(_SpecIn):
    n_paths: int = Field(default=200, ge=2, le=MAX_PATHS)
    block: float | None = Field(
        default=None,
        ge=1,
        le=5000,
        description="expected block length in bars (default: automatic)",
    )
    seed: int = Field(default=0, ge=0, le=MAX_SEED)


class ScenarioIn(_SpecIn):
    scenario: ScenarioSpec

    @model_validator(mode="after")
    def _bounded(self) -> ScenarioIn:
        if len(self.scenario.shocks) > 20:
            raise ValueError("a scenario may hold at most 20 shocks")
        return self


class SweepIn(_SpecIn):
    cost_multiples: tuple[float, ...] = Field(
        default=(0.0, 0.5, 1.0, 2.0, 4.0),
        min_length=1,
        max_length=12,
        description="strictly increasing multiples applied to every cost parameter",
    )
    capitals: tuple[float, ...] | None = Field(
        default=None,
        min_length=1,
        max_length=8,
        description="strictly increasing capital levels (default: the spec's capital)",
    )

    @model_validator(mode="after")
    def _grid(self) -> SweepIn:
        self.sweep()
        if len(self.cost_multiples) * len(self.capitals or (0.0,)) > MAX_SWEEP_CELLS:
            raise ValueError(f"the grid may hold at most {MAX_SWEEP_CELLS} cells")
        return self

    def sweep(self) -> SweepSpec:
        return SweepSpec(cost_multiples=self.cost_multiples, capitals=self.capitals)


class MonteCarloIn(_SpecIn):
    process: Literal["iid_normal", "student_t", "garch11"] = Field(
        default="garch11", description="return process fitted to the trial's net returns"
    )
    horizon: int = Field(default=252, ge=2, le=5040, description="bars to simulate forward")
    n_paths: int = Field(default=2000, ge=2, le=MAX_PATHS)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)


# --- result shaping -------------------------------------------------------------------


def _clean(value: Any) -> Any:
    """Non-finite floats as strings, so every result is plain JSON."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _distribution(result: SimulationResult) -> dict[str, Any]:
    return {
        "simulation": result.kind,
        "n_paths": result.n_paths,
        "seed": result.seed,
        "metrics": {name: dist.as_dict() for name, dist in result.metrics.items()},
        "extras": dict(result.extras),
        "labels": list(result.labels),
        "mcse_note": "'_mcse' entries are Monte Carlo standard errors: simulation noise only",
    }


def _envelope(ctx: ResearchContext, run: SimulationRun[Any], family: str) -> dict[str, Any]:
    return {
        "trial_id": run.trial_id,
        "run_id": f"T{run.trial_id:06d}",
        "reused": run.reused,
        "trial_counted_now": not run.reused,
        "family": family,
        "family_trials": Ledger(ctx.conn).family_trial_count(family, synthetic=run.synthetic),
        "synthetic": run.synthetic,
        "scope": "exploration",
        "simulation_hash": run.simulation_hash[:12],
        "limitations": ctx.store.card(run.spec.dataset).limitations(),
        "disclaimer": NOT_ADVICE,
    }


# --- handlers -------------------------------------------------------------------------


def _overfitting(ctx: ResearchContext, a: OverfittingIn, who: str) -> dict[str, Any]:
    spec = OverfittingSpec(
        n_trials=a.n_trials,
        n_obs=a.n_obs,
        periods_per_year=a.periods_per_year,
        avg_correlation=a.avg_correlation,
        n_paths=a.n_paths,
        seed=a.seed,
    )
    result = simulate_max_sharpe_null(spec, observed_sharpe=a.observed_sharpe)
    return _clean({**_distribution(result), "disclaimer": NOT_ADVICE})


def _family_overfitting(ctx: ResearchContext, a: FamilyOverfittingIn, who: str) -> dict[str, Any]:
    out = overfitting_from_family(
        ctx,
        a.family,
        synthetic=a.synthetic,
        n_paths=a.n_paths,
        seed=a.seed,
        method=a.method,
        observed_trial_id=a.observed_trial_id,
    )
    ledger = Ledger(ctx.conn)
    datasets = sorted({str(ledger.get(t)["dataset"]) for t in out.used_trial_ids})
    limitations: list[str] = []
    for name in datasets:
        limitations.extend(f"{name}: {line}" for line in ctx.store.card(name).limitations())
    body = _distribution(out.result)
    body["labels"] = out.labels
    return _clean(
        {
            **body,
            "family": out.family,
            "synthetic": out.synthetic,
            "family_trials": out.n_counted,
            "trials_finished": out.n_finished,
            "trials_used": out.n_used,
            "used_trial_ids": list(out.used_trial_ids),
            "skipped": {f"T{t:06d}": why for t, why in out.skipped.items()},
            "observed_trial_id": out.observed_trial_id,
            "observed_sharpe": out.observed_sharpe,
            "best_trial_id": out.best_trial_id,
            "n_obs": out.n_obs,
            "trial_counted_now": False,
            "limitations": limitations,
            "disclaimer": NOT_ADVICE,
        }
    )


def _bootstrap(ctx: ResearchContext, a: BootstrapIn, who: str) -> dict[str, Any]:
    with custom_signals(ctx, a.spec):
        run = run_bootstrap_trial(
            ctx,
            a.spec,
            family=a.family,
            n_paths=a.n_paths,
            block=a.block,
            seed=a.seed,
            initiator=who,
        )
    return _clean({**_envelope(ctx, run, a.family), **_distribution(run.result)})


def _scenario(ctx: ResearchContext, a: ScenarioIn, who: str) -> dict[str, Any]:
    with custom_signals(ctx, a.spec):
        run = run_scenario_trial(ctx, a.spec, a.scenario, family=a.family, initiator=who)
    r = run.result

    def pick(summary: dict[str, float] | None) -> dict[str, float] | None:
        if summary is None:
            return None
        return {k: summary[k] for k in _SCENARIO_HEADLINE if k in summary}

    delta = r.delta()
    return _clean(
        {
            **_envelope(ctx, run, a.family),
            "simulation": "scenario",
            "scenario": r.name,
            "before": pick(r.before),
            "after": pick(r.after),
            "window_before": pick(r.window_before),
            "delta": {k: delta[k] for k in _SCENARIO_HEADLINE if k in delta},
            "n_bars_before": r.n_bars_before,
            "n_bars_after": r.n_bars_after,
            "labels": r.labels,
        }
    )


def _sweep(ctx: ResearchContext, a: SweepIn, who: str) -> dict[str, Any]:
    with custom_signals(ctx, a.spec):
        run = run_sweep_trial(ctx, a.spec, a.sweep(), family=a.family, initiator=who)
    r = run.result
    columns = ("capital", "cost_multiple", "net_sharpe", "net_ann_return", "cost_total_ann")
    return _clean(
        {
            **_envelope(ctx, run, a.family),
            "simulation": "cost_capacity_sweep",
            "table": [{c: row[c] for c in columns} for row in r.table],
            "break_even": [
                {"capital": b.capital, "status": b.status, "cost_multiple": b.cost_multiple}
                for b in r.break_even
            ],
            "labels": r.labels,
        }
    )


def _monte_carlo(ctx: ResearchContext, a: MonteCarloIn, who: str) -> dict[str, Any]:
    with custom_signals(ctx, a.spec):
        run = run_monte_carlo_fit(
            ctx,
            a.spec,
            a.process,
            family=a.family,
            horizon=a.horizon,
            n_paths=a.n_paths,
            seed=a.seed,
            initiator=who,
        )
    fit = run.result
    return _clean(
        {
            **_envelope(ctx, run, a.family),
            **_distribution(fit.simulation),
            "process": fit.process.model_dump(mode="json"),
            "fitted_to": f"net returns of {fit.n_obs_fitted} bars of run T{run.trial_id:06d}",
            "horizon": fit.horizon,
        }
    )


def register(registry: ToolRegistry) -> None:
    add = registry.register
    add(
        Tool(
            "simulate_overfitting",
            "How good would the best of N backtests look if nothing were real? Simulates the best "
            "annualised Sharpe ratio among n_trials skill-less Gaussian strategies of n_obs bars "
            "(optionally correlated) and places observed_sharpe in that distribution with a "
            "simulated p-value. Pure simulation: reads no data, costs no trial. Caveat: Gaussian "
            "equicorrelated strategies; Monte Carlo standard errors are reported.",
            OverfittingIn,
            _overfitting,
            "read",
        )
    )
    add(
        Tool(
            "simulate_family_overfitting",
            "Place a family's best trial (or a named one) in the distribution of the best Sharpe "
            "ratio its own trials would show if none had skill, built from the stored net returns "
            "of the family's counted trials (demeaned block bootstrap, or row sign-flips). Reads "
            "stored results only: costs no trial. Caveat: only trials with the same observation "
            "dates enter the null; the result says how many were used and warns when that is "
            "fewer than the family's count.",
            FamilyOverfittingIn,
            _family_overfitting,
            "read",
        )
    )
    add(
        Tool(
            "simulate_bootstrap",
            "Distribution of a strategy's metrics across block-bootstrapped alternative histories "
            "of its exploration data, with Monte Carlo standard errors and the observed values. "
            "The underlying backtest is recorded first: costs one trial if the spec is new in the "
            "family. Caveat: a block bootstrap destroys links longer than a block, so it shrinks "
            "real effects towards zero; it shows dispersion, not whether the effect is real.",
            BootstrapIn,
            _bootstrap,
            "spend-trial",
            "job",
        )
    )
    add(
        Tool(
            "simulate_scenario",
            "Re-run a strategy on its exploration history with shocks applied (level, volatility, "
            "correlation, liquidity, costs) and/or on a replay window, and compare with the "
            "unshocked run. The underlying backtest is recorded first: costs one trial if the spec "
            "is new in the family. Caveat: shocks are mechanical edits of past returns; the "
            "strategy's and the market's reactions to them are not modelled.",
            ScenarioIn,
            _scenario,
            "spend-trial",
            "job",
        )
    )
    add(
        Tool(
            "simulate_cost_sweep",
            "Net performance of a strategy over a grid of cost multiples and capital levels, with "
            "the break-even cost multiple per capital level. The underlying backtest is recorded "
            "first: costs one trial if the spec is new in the family; the grid cells add none. "
            "Caveat: capital matters only through market impact and the participation cap in the "
            "spec; break-evens are interpolated between grid points.",
            SweepIn,
            _sweep,
            "spend-trial",
            "job",
        )
    )
    add(
        Tool(
            "simulate_monte_carlo",
            "Fit a return process (iid_normal, student_t or garch11) to the net returns of a "
            "strategy's recorded backtest and simulate forward: distribution of terminal return, "
            "maximum drawdown and time under water, with Monte Carlo standard errors. The "
            "underlying backtest is recorded first: costs one trial if the spec is new in the "
            "family. Caveat: outcomes are only as good as the fitted model; the standard errors "
            "measure simulation noise, not model or parameter error, and the in-sample mean is "
            "assumed to persist.",
            MonteCarloIn,
            _monte_carlo,
            "spend-trial",
            "job",
        )
    )
