# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""``quantlab simulate`` commands for scenarios, cost sweeps, Monte Carlo and the
family's own overfitting null.

``register(sim_app)`` adds them to the existing ``simulate`` group (which already has
``overfit`` and ``bootstrap``). Every command that reads market data goes through
``quantlab.research.simulation_runner``: the underlying backtest is run (or reused) as a
recorded trial of ``--family`` first, so looking at a strategy this way is counted like
any other look, and the holdout cannot be reached.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from quantlab.config import get_settings
from quantlab.domain.errors import QuantlabError
from quantlab.domain.simulation import ScenarioSpec, SweepSpec
from quantlab.domain.specs import BacktestSpec
from quantlab.engines.simulate.result import SimulationResult
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger
from quantlab.research.simulation_runner import (
    SimulationRun,
    overfitting_from_family,
    run_monte_carlo_fit,
    run_scenario_trial,
    run_sweep_trial,
)
from quantlab.tools.custom import custom_signals

console = Console()
err = Console(stderr=True)

PROCESSES = ("garch11", "iid_normal", "student_t")
MAX_PATHS = 100_000
_SCENARIO_ROWS = (
    "net_sharpe",
    "net_ann_return",
    "net_total_return",
    "net_max_drawdown",
    "gross_ann_return",
    "cost_total_ann",
    "turnover_ann",
)


def _ctx() -> ResearchContext:
    return ResearchContext.open(get_settings())


def _fail(message: str) -> typer.Exit:
    err.print(f"[red]error:[/red] {message}", markup=True)
    return typer.Exit(1)


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        doc = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise _fail(f"cannot read {path}: {exc}") from None
    if not isinstance(doc, dict):
        raise _fail(f"{path} does not contain a mapping")
    return doc


def _floats(text: str, option: str) -> tuple[float, ...]:
    try:
        return tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError:
        raise _fail(f"{option} must be comma-separated numbers, got '{text}'") from None


def _print_distribution(result: SimulationResult) -> None:
    table = Table()
    for col in ("metric", "mean", "MC s.e.", "5%", "MC s.e.", "50%", "MC s.e.", "95%", "MC s.e."):
        table.add_column(col, justify="left" if col == "metric" else "right")
    for name, m in result.metrics.items():
        cells: list[str] = []
        for q in (0.05, 0.5, 0.95):
            if q in m.quantiles:
                cells.extend((f"{m.quantiles[q]:.4f}", f"{m.quantile_se[q]:.4f}"))
            else:
                cells.extend(("", ""))
        table.add_row(name, f"{m.mean:.4f}", f"{m.mean_se:.4f}", *cells)
    console.print(table)
    for key, value in result.extras.items():
        console.print(f"  {key}: {value:.6g}")
    console.print("  MC s.e. = Monte Carlo standard error (simulation noise only)")


def _print_run(ctx: ResearchContext, run: SimulationRun[Any], family: str) -> None:
    n = Ledger(ctx.conn).family_trial_count(family, synthetic=run.synthetic)
    how = "existing run reused, no new trial" if run.reused else "recorded as a new trial"
    console.print(
        f"underlying run T{run.trial_id:06d} ({how}); family '{family}' now has {n} distinct trials"
    )
    console.print(f"  stored: {run.artefact.name}", markup=False)


def _print_caveats(ctx: ResearchContext, datasets: list[str], labels: list[str]) -> None:
    for label in labels:
        console.print(f"  note: {label}", markup=False)
    for name in datasets:
        for line in ctx.store.card(name).limitations():
            console.print(f"  caveat ({name}): {line}", markup=False)


def register(sim_app: typer.Typer) -> None:
    """Add ``scenario``, ``sweep``, ``montecarlo`` and ``family-overfit`` to the group."""

    @sim_app.command("scenario")
    def sim_scenario(
        path: Path = typer.Argument(..., help="backtest spec YAML"),
        scenario_path: Path = typer.Argument(..., help="scenario YAML (shocks, replay window)"),
        family: str = typer.Option(..., help="family the underlying backtest is counted in"),
    ) -> None:
        """A strategy on its history with shocks applied, against the unshocked run.

        The underlying backtest is run (or reused) as a recorded trial first."""
        ctx = _ctx()
        try:
            spec = BacktestSpec.model_validate(_load_yaml(path))
            scenario = ScenarioSpec.model_validate(_load_yaml(scenario_path))
            with custom_signals(ctx, spec):
                run = run_scenario_trial(ctx, spec, scenario, family=family)
        except (QuantlabError, ValidationError, KeyError) as exc:
            raise _fail(str(exc)) from None
        r = run.result
        _print_run(ctx, run, family)
        table = Table(title=f"scenario '{r.name}'")
        cols = ["metric", "before", "after", "change"]
        if r.window_before is not None:
            cols.insert(2, "window, no shocks")
        for col in cols:
            table.add_column(col, justify="left" if col == "metric" else "right")
        delta = r.delta()
        for key in _SCENARIO_ROWS:
            if key not in r.before or key not in r.after:
                continue
            cells = [key, f"{r.before[key]:.4f}", f"{r.after[key]:.4f}", f"{delta[key]:+.4f}"]
            if r.window_before is not None:
                cells.insert(2, f"{r.window_before.get(key, float('nan')):.4f}")
            table.add_row(*cells)
        console.print(table)
        console.print(f"  bars: {r.n_bars_before} before, {r.n_bars_after} in the scenario")
        console.print(
            "  note: shocks are mechanical edits of past returns; reactions to them are not modelled"
        )
        _print_caveats(ctx, [run.spec.dataset], r.labels)

    @sim_app.command("sweep")
    def sim_sweep(
        path: Path = typer.Argument(..., help="backtest spec YAML"),
        family: str = typer.Option(..., help="family the underlying backtest is counted in"),
        cost_multiples: str = typer.Option(
            "0,0.5,1,2,4", help="comma-separated, strictly increasing multiples of every cost"
        ),
        capitals: str | None = typer.Option(
            None, help="comma-separated, strictly increasing capital levels (default: the spec's)"
        ),
    ) -> None:
        """Net performance over a grid of cost multiples and capital, with break-evens.

        The underlying backtest is run (or reused) as a recorded trial first; the grid
        cells are views of that one spec and add no trial."""
        ctx = _ctx()
        multiples = _floats(cost_multiples, "--cost-multiples")
        levels = _floats(capitals, "--capitals") if capitals is not None else None
        try:
            spec = BacktestSpec.model_validate(_load_yaml(path))
            sweep = SweepSpec(cost_multiples=multiples, capitals=levels)
            with custom_signals(ctx, spec):
                run = run_sweep_trial(ctx, spec, sweep, family=family)
        except (QuantlabError, ValidationError, KeyError) as exc:
            raise _fail(str(exc)) from None
        r = run.result
        _print_run(ctx, run, family)
        table = Table(title="cost and capacity sweep")
        for col in ("capital", "cost x", "net Sharpe", "net ann. return", "costs ann.", "turnover"):
            table.add_column(col, justify="right")
        for row in r.table:
            table.add_row(
                f"{row['capital']:.6g}",
                f"{row['cost_multiple']:g}",
                f"{row['net_sharpe']:.3f}",
                f"{row['net_ann_return']:.4f}",
                f"{row['cost_total_ann']:.4f}",
                f"{row['turnover_ann']:.2f}",
            )
        console.print(table)
        for b in r.break_even:
            where = {
                "crossed": f"net return reaches zero at about {b.cost_multiple or 0.0:.2f}x costs",
                "above_grid": "still profitable at the largest multiple tested",
                "not_profitable": "not profitable even at the smallest multiple tested",
            }[b.status]
            console.print(f"  break-even at capital {b.capital:.6g}: {where}")
        console.print("  note: deterministic re-runs of one spec; no Monte Carlo error applies")
        _print_caveats(ctx, [run.spec.dataset], r.labels)

    @sim_app.command("montecarlo")
    def sim_montecarlo(
        path: Path = typer.Argument(..., help="backtest spec YAML"),
        family: str = typer.Option(..., help="family the underlying backtest is counted in"),
        process: str = typer.Option("garch11", help="|".join(PROCESSES)),
        horizon: int = typer.Option(252, min=2, help="bars to simulate forward"),
        paths: int = typer.Option(2000, min=2, max=MAX_PATHS),
        seed: int = typer.Option(0, min=0),
    ) -> None:
        """Fit a return process to a strategy's net returns and simulate forward.

        The underlying backtest is run (or reused) as a recorded trial first; the
        process is fitted to that trial's net return series."""
        if process not in PROCESSES:
            raise _fail(f"unknown process '{process}'; choose from {', '.join(PROCESSES)}")
        ctx = _ctx()
        try:
            spec = BacktestSpec.model_validate(_load_yaml(path))
            with custom_signals(ctx, spec):
                run = run_monte_carlo_fit(
                    ctx,
                    spec,
                    process,  # type: ignore[arg-type]  # checked against PROCESSES above
                    family=family,
                    horizon=horizon,
                    n_paths=paths,
                    seed=seed,
                )
        except (QuantlabError, ValidationError, KeyError) as exc:
            raise _fail(str(exc)) from None
        fit = run.result
        _print_run(ctx, run, family)
        params = ", ".join(
            f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in fit.process.model_dump(mode="json").items()
            if k != "kind"
        )
        console.print(
            f"fitted {fit.process.kind} to {fit.n_obs_fitted} net returns: {params}", markup=False
        )
        console.print(f"{paths} paths of {horizon} bars, seed {seed}")
        _print_distribution(fit.simulation)
        _print_caveats(ctx, [run.spec.dataset], fit.simulation.labels)

    @sim_app.command("family-overfit")
    def sim_family_overfit(
        family: str = typer.Option(..., help="family whose counted trials build the null"),
        synthetic: bool = typer.Option(
            False, "--synthetic", help="use the family's trials on synthetic data"
        ),
        trial: int | None = typer.Option(
            None, min=1, help="trial to place in the null (default: the best)"
        ),
        method: str = typer.Option("bootstrap", help="bootstrap|sign_flip"),
        paths: int = typer.Option(2000, min=2, max=MAX_PATHS),
        seed: int = typer.Option(0, min=0),
    ) -> None:
        """How good would the best of this family's trials look if none had skill?

        Reads the stored returns of the family's counted trials; runs and records nothing."""
        if method not in ("bootstrap", "sign_flip"):
            raise _fail(f"unknown method '{method}'; choose bootstrap or sign_flip")
        ctx = _ctx()
        try:
            out = overfitting_from_family(
                ctx,
                family,
                synthetic=synthetic,
                n_paths=paths,
                seed=seed,
                method=method,  # type: ignore[arg-type]  # checked above
                observed_trial_id=trial,
            )
        except (QuantlabError, ValidationError, KeyError) as exc:
            raise _fail(str(exc)) from None
        console.print(
            f"family '{family}': {out.n_counted} counted trials, {out.n_finished} finished, "
            f"{out.n_used} used ({out.n_obs} observations each); no new trial recorded"
        )
        console.print(
            f"placing run T{out.observed_trial_id:06d}, annualised net Sharpe "
            f"{out.observed_sharpe:.3f} (best of those used: T{out.best_trial_id:06d})"
        )
        for tid, why in out.skipped.items():
            console.print(f"  not used: T{tid:06d}: {why}", markup=False)
        _print_distribution(out.result)
        ledger = Ledger(ctx.conn)
        datasets = sorted({str(ledger.get(t)["dataset"]) for t in out.used_trial_ids})
        _print_caveats(ctx, datasets, out.labels)
