# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point. Sub-commands are added per milestone."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from quantlab import __version__, metadb
from quantlab.config import get_settings
from quantlab.data.store import DataStore
from quantlab.data.synthetic import worlds
from quantlab.domain.errors import QuantlabError
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.specs import BacktestSpec, TrialTicket
from quantlab.domain.timeutil import parse_utc
from quantlab.jobs import queue
from quantlab.logging_setup import configure_logging
from quantlab.research.context import ResearchContext
from quantlab.research.evaluate import (
    SoftCapReached,
    estimate_power,
    evaluate,
    evaluate_holdout,
    family_count,
    run_variant,
)
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger
from quantlab.research.report import render_report
from quantlab.research.runner import run_backtest_trial
from quantlab.tools.custom import custom_signals

app = typer.Typer(no_args_is_help=True, add_completion=False, help="quantlab research harness")
console = Console()
err = Console(stderr=True)


@app.callback()
def _main() -> None:
    configure_logging(get_settings().log_level)


@app.command()
def version() -> None:
    """Print the quantlab version."""
    console.print(f"quantlab {__version__}")


@app.command()
def status() -> None:
    """Show job queue, trial counts by family, and lockbox state."""
    settings = get_settings()
    settings.ensure_dirs()
    conn = metadb.connect(settings.meta_path)
    console.print(f"home: {settings.home}   private mode: {settings.private}")
    jobs = queue.counts(conn)
    console.print("jobs: " + (", ".join(f"{k}={v}" for k, v in sorted(jobs.items())) or "none"))

    table = Table(title="Trials by family (real data, exploration)")
    table.add_column("family")
    table.add_column("distinct trials", justify="right")
    table.add_column("holdout evaluations", justify="right")
    rows = conn.execute(
        """
        SELECT family,
               COUNT(DISTINCT CASE WHEN scope='exploration'
                    AND kind IN ('backtest','forecast','adhoc') THEN spec_hash END) AS n,
               COUNT(DISTINCT CASE WHEN scope='holdout' THEN trial_id END) AS h
        FROM trial WHERE synthetic = 0 GROUP BY family ORDER BY family
        """
    ).fetchall()
    for r in rows:
        flag = "  (over soft cap)" if r["n"] > settings.family_soft_cap else ""
        table.add_row(r["family"], f"{r['n']}{flag}", str(r["h"]))
    console.print(table)

    store = DataStore(settings.data_dir)
    datasets = store.list_datasets()
    if not datasets:
        console.print("lockbox: no datasets ingested yet")
    for name in datasets:
        console.print(f"lockbox: {name} holdout starts {store.holdout_start(name).isoformat()}")


# ------------------------------------------------------------------------------ helpers


def _ctx() -> ResearchContext:
    return ResearchContext.open(get_settings())


def _load_yaml(path: Path) -> dict[str, Any]:
    doc = yaml.safe_load(path.read_text())
    if not isinstance(doc, dict):
        raise typer.BadParameter(f"{path} does not contain a mapping")
    return doc


def _fail(message: str) -> typer.Exit:
    err.print(f"[red]error:[/red] {message}")
    return typer.Exit(1)


# ------------------------------------------------------------------------------ data

data_app = typer.Typer(no_args_is_help=True, help="Datasets: ingest, list, describe")
app.add_typer(data_app, name="data")

WORLDS = {
    "iid": worlds.iid_world,
    "garch": worlds.garch_world,
    "factor": worlds.factor_world,
    "planted": worlds.planted_signal_world,
    "regime": worlds.regime_world,
    "survivorship": worlds.survivorship_world,
    "leaky": worlds.leaky_world,
    "macro": worlds.revised_macro_world,
    "microstructure": worlds.microstructure_world,
}


@data_app.command("synth")
def data_synth(
    world: str = typer.Argument(..., help=f"one of: {', '.join(WORLDS)}"),
    seed: int = typer.Option(..., help="generator seed (recorded)"),
    dataset_id: str | None = typer.Option(None),
    params: str = typer.Option("{}", help="generator parameters as JSON, e.g. '{\"ic\": 0.03}'"),
) -> None:
    """Generate a synthetic world with known truth and store it as a dataset."""
    if world not in WORLDS:
        raise _fail(f"unknown world '{world}'; choose from {', '.join(WORLDS)}")
    try:
        kwargs = json.loads(params)
    except json.JSONDecodeError as exc:
        raise _fail(
            f"--params is not valid JSON ({exc}); quote it, e.g. '{{\"ic\": 0.03}}'"
        ) from None
    if not isinstance(kwargs, dict):
        raise _fail("--params must be a JSON object")
    if dataset_id:
        kwargs["dataset_id"] = dataset_id
    ctx = _ctx()
    try:
        built = WORLDS[world](seed=seed, **kwargs)
    except (TypeError, ValueError) as exc:
        raise _fail(f"invalid parameters for world '{world}': {exc}") from None
    m = built.write(ctx.store)
    console.print(
        f"dataset {m.dataset_id} snapshot {m.snapshot_id}; holdout starts {ctx.store.holdout_start(m.dataset_id).date()}"
    )
    console.print(f"ground truth: {built.truth}")


@data_app.command("binance")
def data_binance(
    symbols: str | None = typer.Option(
        None, help="comma-separated, e.g. BTCUSDT,ETHUSDT (default: the dataset's current ones)"
    ),
    start: str = typer.Option("2017-08-01"),
    interval: str = typer.Option("1d"),
    dataset_id: str = typer.Option("binance_spot_1d"),
) -> None:
    """Download Binance spot bars (public market-data API, no key) and register a snapshot.
    Without --symbols, refreshes the symbols the dataset already has."""
    from quantlab.data.adapters import binance

    ctx = _ctx()
    if symbols is None:
        names = ctx.store.instruments(dataset_id) if dataset_id in ctx.store.list_datasets() else []
        if not names:
            raise _fail(f"dataset '{dataset_id}' does not exist yet; give --symbols")
        wanted = names
    else:
        wanted = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    m = binance.ingest(
        ctx.store,
        symbols=wanted,
        start=parse_utc(start),
        interval=interval,
        dataset_id=dataset_id,
        cache_dir=ctx.settings.home / "raw" / "binance",
    )
    console.print(
        f"dataset {m.dataset_id} snapshot {m.snapshot_id}: {m.tables['bars'].rows} bars; "
        f"holdout starts {ctx.store.holdout_start(m.dataset_id).date()}"
    )
    for line in ctx.store.card(m.dataset_id).limitations():
        console.print(f"  caveat: {line}")


@data_app.command("yahoo")
def data_yahoo(
    tickers: str | None = typer.Option(
        None, help="comma-separated, e.g. SPY,TLT,GLD (default: the dataset's current ones)"
    ),
    start: str | None = typer.Option(
        None,
        help="first day to download (default: 2005-01-01 for a new dataset; a refresh starts "
        "where the dataset starts, so it never drops history)",
    ),
    dataset_id: str | None = typer.Option(
        None, help="default: yahoo_daily, or yahoo_crypto_daily with --crypto"
    ),
    crypto: bool = typer.Option(
        False,
        "--crypto",
        help="crypto pairs such as BTC-USD: 24/7 UTC-day bars, the unfinished day dropped "
        "(an existing crypto dataset is refreshed this way without the flag)",
    ),
) -> None:
    """Download Yahoo Finance daily bars via yfinance and register a snapshot. Without
    --tickers, refreshes the tickers the dataset already has."""
    from quantlab.data.adapters import yahoo

    ctx = _ctx()
    dataset_id = dataset_id or ("yahoo_crypto_daily" if crypto else "yahoo_daily")
    exists = dataset_id in ctx.store.list_datasets()
    if exists:
        is_crypto = ctx.store.card(dataset_id).asset_class == "crypto"
        if tickers is not None and crypto != is_crypto:
            kind = "crypto" if is_crypto else "equity"
            raise _fail(
                f"dataset '{dataset_id}' holds {kind} bars; "
                + ("add --crypto" if is_crypto else "drop --crypto or use another dataset")
            )
        crypto = is_crypto
    if tickers is None:
        names = ctx.store.instruments(dataset_id) if exists else []
        if not names:
            raise _fail(f"dataset '{dataset_id}' does not exist yet; give --tickers")
        wanted = names
    else:
        wanted = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    if start is not None:
        first = parse_utc(start)
    elif exists:
        # A day before the first stored bar's stamp: a crypto day's bar is stamped at its
        # end (00:00 the next day), so starting on the stamp's date would drop it.
        stored = parse_utc(ctx.store.card(dataset_id).coverage["first"])
        first = stored.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    else:
        first = parse_utc("2005-01-01")
    m = yahoo.ingest(
        ctx.store,
        tickers=wanted,
        start=first,
        dataset_id=dataset_id,
        crypto=crypto,
    )
    console.print(
        f"dataset {m.dataset_id} snapshot {m.snapshot_id}: {m.tables['bars'].rows} bars; "
        f"holdout starts {ctx.store.holdout_start(m.dataset_id).date()}"
    )
    for line in ctx.store.card(m.dataset_id).limitations():
        console.print(f"  caveat: {line}")


@data_app.command("french")
def data_french(
    frequency: str = typer.Option("daily", help="daily or monthly"),
    dataset_id: str | None = typer.Option(None, help="default: french_factors_<frequency>"),
    prices: bool = typer.Option(
        False,
        "--prices",
        help="also register the daily factors as price indices (french_factor_prices_daily), "
        "for strategies that hold a factor",
    ),
) -> None:
    """Download the Fama/French US research factors (Kenneth R. French Data Library) and
    register a snapshot, for factor attribution of strategy hypotheses."""
    from quantlab.data.adapters import french

    if frequency not in ("daily", "monthly"):
        raise typer.BadParameter("frequency must be 'daily' or 'monthly'")
    ctx = _ctx()
    if prices and frequency != "daily":
        raise typer.BadParameter("--prices needs --frequency daily")
    prices_id = "french_factor_prices_daily" if prices else None
    m = french.ingest(
        ctx.store,
        frequency=frequency,  # type: ignore[arg-type]
        dataset_id=dataset_id,
        cache_dir=ctx.settings.home / "raw" / "french",
        prices_dataset_id=prices_id,
    )
    console.print(
        f"dataset {m.dataset_id} snapshot {m.snapshot_id}: {m.tables['macro'].rows} factor "
        f"values; holdout starts {ctx.store.holdout_start(m.dataset_id).date()}"
    )
    console.print(
        "  series: MKT_RF, SMB, HML, RMW, CMA, MOM, RF, SMB5 (SMB5 is the five-factor SMB). "
        "Name them under 'attribution' in a strategy hypothesis."
    )
    for line in ctx.store.card(m.dataset_id).limitations():
        console.print(f"  caveat: {line}")
    if prices_id is not None:
        console.print(
            f"dataset {prices_id}: instruments {', '.join(french.PRICE_SERIES)}; holdout starts "
            f"{ctx.store.holdout_start(prices_id).date()}"
        )
        for line in ctx.store.card(prices_id).limitations():
            console.print(f"  caveat: {line}")


@data_app.command("shiller")
def data_shiller(
    url: str | None = typer.Option(
        None, help="the ie_data.xls link, if it has moved (see https://shillerdata.com/)"
    ),
    lag_months: int = typer.Option(
        6, min=0, help="months after a month ends before its values count as known"
    ),
) -> None:
    """Download Robert Shiller's monthly valuation data (CAPE) and the French US market, and
    register them as one dataset (us_market_valuation_daily) for valuation timing rules."""
    from quantlab.data.adapters import shiller

    ctx = _ctx()
    try:
        m = shiller.ingest(
            ctx.store,
            url=url or shiller.FILE_URL,
            lag_months=lag_months,
            cache_dir=ctx.settings.home / "raw" / "shiller",
        )
    except shiller.ShillerFormatError as exc:
        raise _fail(str(exc)) from None
    console.print(
        f"dataset {m.dataset_id} snapshot {m.snapshot_id}: {m.tables['bars'].rows} market bars, "
        f"{m.tables['features'].rows} valuation values; holdout starts "
        f"{ctx.store.holdout_start(m.dataset_id).date()}"
    )
    console.print(
        f"  instrument {shiller.INSTRUMENT}; features "
        f"{', '.join(item for item, _ in shiller.COLUMNS.values())} "
        "(use them with signal 'feature')"
    )
    for line in ctx.store.card(m.dataset_id).limitations():
        console.print(f"  caveat: {line}")


@data_app.command("excess")
def data_excess(
    dataset_id: str = typer.Option(..., help="the dataset to build, e.g. nasdaq_excess_daily"),
    source: str | None = typer.Option(
        None,
        help="price dataset, e.g. yahoo_index_daily (omit to rebuild with the recorded settings)",
    ),
    instrument: str | None = typer.Option(None, help="a price index in it, e.g. ^IXIC"),
    carry_rate: bool = typer.Option(
        False,
        "--carry-rate",
        help="run past the bill file's last date with its last value (an estimate), so the "
        "series stays as fresh as the price",
    ),
) -> None:
    """Build an index in excess of the bill rate (french_factors_daily RF) from a price
    index already in the store, keeping its price level as feature PRICE. For timing rules
    that hold cash: cash then earns the bill rate, and the rule can read the real price.
    With only --dataset-id, rebuilds an existing one from the latest sources."""
    from quantlab.data.adapters import excess

    ctx = _ctx()
    if (source is None) != (instrument is None):
        raise typer.BadParameter("give both --source and --instrument, or neither to rebuild")
    try:
        if source is None:
            m = excess.rebuild(ctx.store, dataset_id)
        else:
            assert instrument is not None
            m = excess.build(
                ctx.store,
                source=source,
                instrument=instrument,
                dataset_id=dataset_id,
                carry_rate=carry_rate,
            )
    except (excess.ExcessBuildError, KeyError, FileNotFoundError) as exc:
        raise _fail(str(exc).strip('"')) from None
    console.print(
        f"dataset {m.dataset_id} snapshot {m.snapshot_id}: {m.tables['bars'].rows} bars in "
        f"excess of the bill rate, feature PRICE; holdout starts "
        f"{ctx.store.holdout_start(m.dataset_id).date()}"
    )
    for line in ctx.store.card(m.dataset_id).limitations():
        console.print(f"  caveat: {line}")


@data_app.command("list")
def data_list() -> None:
    ctx = _ctx()
    for name in ctx.store.list_datasets():
        card = ctx.store.card(name)
        console.print(
            f"{name}  [{'synthetic' if card.synthetic else 'real'}]  {card.coverage}  "
            f"holdout from {ctx.store.holdout_start(name).date()}"
        )


@data_app.command("card")
def data_card(dataset_id: str) -> None:
    console.print(_ctx().store.card(dataset_id).to_markdown(), markup=False)


# ------------------------------------------------------------------------------ hypotheses

hyp_app = typer.Typer(no_args_is_help=True, help="Hypothesis lifecycle: draft, register, evaluate")
app.add_typer(hyp_app, name="hypothesis")


@hyp_app.command("validate")
def hyp_validate(path: Path) -> None:
    """Check a hypothesis file without recording anything."""
    ctx = _ctx()
    try:
        spec = HypothesisSpec.model_validate(_load_yaml(path))
    except ValidationError as exc:
        raise _fail(str(exc)) from None
    problems = HypothesisRegistry(ctx.conn, ctx.store).problems(spec)
    for p in problems:
        console.print(f"problem: {p}")
    if problems:
        raise typer.Exit(1)
    console.print("valid; ready to draft and register")


@hyp_app.command("draft")
def hyp_draft(path: Path) -> None:
    """Record a hypothesis as a draft (still editable; nothing runs)."""
    ctx = _ctx()
    try:
        spec = HypothesisSpec.model_validate(_load_yaml(path))
    except ValidationError as exc:
        raise _fail(str(exc)) from None
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(spec)
    console.print(f"drafted {hid} in family '{spec.family}'")
    for p in registry.problems(spec):
        console.print(f"  must fix before registering: {p}")


@hyp_app.command("revise")
def hyp_revise(hypothesis_id: str, path: Path) -> None:
    """Replace a draft's spec with the file's (only while it is a draft; the change is
    recorded). After registration a change of mind is a new, linked hypothesis."""
    ctx = _ctx()
    try:
        spec = HypothesisSpec.model_validate(_load_yaml(path))
        registry = HypothesisRegistry(ctx.conn, ctx.store)
        registry.revise_draft(hypothesis_id, spec)
    except (QuantlabError, ValidationError, KeyError) as exc:
        raise _fail(str(exc).strip('"')) from None
    console.print(f"revised {hypothesis_id} (family '{spec.family}')")
    for p in registry.problems(spec):
        console.print(f"  must fix before registering: {p}")


@hyp_app.command("register")
def hyp_register(
    hypothesis_id: str, yes: bool = typer.Option(False, "--yes", help="confirm without prompting")
) -> None:
    """Freeze a draft. Its metric, test and success criterion can never be edited afterwards."""
    ctx = _ctx()
    if not yes and not typer.confirm(
        f"Register {hypothesis_id}? Its metric, test and criterion will be frozen."
    ):
        raise typer.Exit(1)
    try:
        h = HypothesisRegistry(ctx.conn, ctx.store).register(hypothesis_id, user_confirmed=True)
    except QuantlabError as exc:
        raise _fail(str(exc)) from None
    console.print(f"registered {h.hypothesis_id} at {h.registered_at}")


@hyp_app.command("list")
def hyp_list() -> None:
    ctx = _ctx()
    table = Table()
    for col in ("id", "family", "status", "verdict", "title"):
        table.add_column(col)
    for h in HypothesisRegistry(ctx.conn, ctx.store).list():
        table.add_row(h.hypothesis_id, h.family, h.status, h.verdict or "", h.spec.title)
    console.print(table)


@hyp_app.command("abandon")
def hyp_abandon(hypothesis_id: str, reason: str = typer.Option(...)) -> None:
    ctx = _ctx()
    try:
        HypothesisRegistry(ctx.conn, ctx.store).abandon(hypothesis_id, reason)
    except QuantlabError as exc:
        raise _fail(str(exc)) from None
    console.print(f"abandoned {hypothesis_id} (recorded, not deleted)")


@hyp_app.command("power")
def hyp_power(hypothesis_id: str) -> None:
    """Before spending trials: could the registered test detect the minimum effect?"""
    ctx = _ctx()
    try:
        h = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id)
        with custom_signals(ctx, h.spec.experiment, getattr(h.spec, "baseline", None)):
            out = estimate_power(ctx, h.spec)
    except (QuantlabError, ValidationError, KeyError) as exc:
        raise _fail(str(exc).strip('"')) from None
    units = "skill: share of the benchmark's loss" if h.spec.kind == "forecast" else "annualised"
    console.print(
        f"minimum detectable effect: {out['minimum_detectable_effect']:.4f} ({units}), "
        f"minimum effect of interest: {out['minimum_effect']:.4f}, observations: {out['n_obs']:.0f}"
    )
    by_rho = out.get("minimum_detectable_effect_by_correlation")
    if by_rho:
        # A Sharpe difference: its noise depends on how closely the strategy tracks the
        # baseline, unknown until the strategy runs (ADR 0013).
        console.print(
            "  assuming the strategy's returns are uncorrelated with the baseline's (the most "
            "cautious case); it is smaller the more closely they move together:"
        )
        for rho, value in by_rho.items():
            console.print(f"    correlation {rho}: {value:.4f}")
        console.print(
            "  a rule that is in the market part of the time usually moves closely with it"
        )
    if h.spec.kind == "forecast":
        refs = out.get("power_references") or []
        how = (
            f"estimated from the benchmark against stand-in models {', '.join(refs)} "
            "(the candidate is not run; ADR 0012)"
            if refs
            else "estimated from the benchmark alone (no stand-in model for this target)"
        )
        console.print(
            f"  {how}; from the benchmark alone it would be "
            f"{out['minimum_detectable_effect_benchmark_only']:.4f}"
        )
    if out["likely_inconclusive"]:
        # Both sides: "likely inconclusive" is about a true effect of the size claimed,
        # not a forecast of the result; a larger true effect would still be detected.
        console.print(
            "if the true effect is about the minimum effect of interest, the test is likely to "
            "be INCONCLUSIVE (it is smaller than the test can detect); a true effect of "
            f"{out['minimum_detectable_effect']:.4f} or more would likely be detected"
        )


@hyp_app.command("variant")
def hyp_variant(
    hypothesis_id: str,
    path: Path,
    over_cap: bool = typer.Option(False, "--over-cap", help="continue past the family soft cap"),
) -> None:
    """Run an exploratory variant (a backtest spec file). Every distinct variant is a counted trial."""
    ctx = _ctx()
    try:
        from quantlab.domain.forecast import ForecastSpec

        kind = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id).spec.kind
        cls = ForecastSpec if kind == "forecast" else BacktestSpec
        spec = cls.model_validate(_load_yaml(path))
        with custom_signals(ctx, spec):
            run = run_variant(ctx, hypothesis_id, spec, confirm_over_cap=over_cap)
    except SoftCapReached as exc:
        raise _fail(f"{exc} Re-run with --over-cap if this is still research.") from None
    except (QuantlabError, ValidationError) as exc:
        raise _fail(str(exc)) from None
    h = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id)
    result: Any = run.result
    if hasattr(result, "comparisons"):
        console.print(
            f"run T{run.trial_id:06d}{' (existing run returned; not re-counted)' if run.reused else ''}"
        )
        for c in result.comparisons:
            if c.model != result.benchmark:
                console.print(
                    f"  {c.model} ({c.score}): skill {c.skill:+.4f}, DM p (better) {c.dm_p_better:.4f}"
                )
    else:
        _print_run(run.trial_id, result.summary(), result.labels, run.reused)
    console.print(f"family '{h.family}' now has {family_count(ctx, h)} distinct trials")


@hyp_app.command("evaluate")
def hyp_evaluate(hypothesis_id: str) -> None:
    """Run the registered primary test on exploration data and compute the verdict (one-shot)."""
    ctx = _ctx()
    try:
        hspec = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id).spec
        with custom_signals(ctx, hspec.experiment, getattr(hspec, "baseline", None)):
            ev = evaluate(ctx, hypothesis_id)
    except QuantlabError as exc:
        raise _fail(str(exc)) from None
    console.print(
        f"{ev.metric}: {ev.estimate:.4f} (95% CI {ev.ci_low:.4f} to {ev.ci_high:.4f}); raw p {ev.p_value:.4f}, "
        f"adjusted p {ev.p_adjusted:.4f} over {ev.n_trials_used} trials; run T{ev.trial_id:06d}"
    )
    for r in ev.robustness:
        console.print(
            f"  robustness {r['name']}: {'passed' if r['passed'] else 'FAILED'}: {r['summary']}"
        )
    console.print(f"verdict: [bold]{ev.verdict}[/bold]")
    for reason in ev.reasons:
        console.print(f"  {reason}")


@hyp_app.command("holdout")
def hyp_holdout(
    hypothesis_id: str, yes: bool = typer.Option(False, "--yes", help="confirm without prompting")
) -> None:
    """Spend the one-shot holdout evaluation. Irreversible; needs explicit confirmation."""
    ctx = _ctx()
    if not yes and not typer.confirm(
        f"Spend the holdout for {hypothesis_id}? This can be done once and the result is recorded whatever it is."
    ):
        raise typer.Exit(1)
    try:
        hspec = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id).spec
        with custom_signals(ctx, hspec.experiment, getattr(hspec, "baseline", None)):
            ho = evaluate_holdout(ctx, hypothesis_id, user_confirmed=True)
    except QuantlabError as exc:
        raise _fail(str(exc)) from None
    console.print(
        f"holdout {ho.period_start[:10]} to {ho.period_end[:10]}: estimate {ho.estimate:.4f} "
        f"(95% CI {ho.ci_low:.4f} to {ho.ci_high:.4f}), p {ho.p_value:.4f}; run T{ho.trial_id:06d}"
    )
    console.print(f"verdict: [bold]{ho.verdict}[/bold]")
    for reason in ho.reasons:
        console.print(f"  {reason}")


@hyp_app.command("forecast")
def hyp_forecast(hypothesis_id: str) -> None:
    """Live forecast: what the frozen model of an evaluated forecast hypothesis says about
    the bars after the last observation. Fits on all data, holdout range included, and
    records that exposure (ADR 0010). Scores nothing; not a counted trial."""
    from quantlab.research.live import live_forecast

    ctx = _ctx()
    try:
        hspec = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id).spec
        with custom_signals(ctx, hspec.experiment):
            fc = live_forecast(ctx, hypothesis_id, initiator="user")
    except QuantlabError as exc:
        raise _fail(str(exc)) from None
    console.print(
        f"live forecast L{fc.live_id}: {fc.model}, {fc.target}, next {fc.horizon} bars after "
        f"{fc.last_observation[:10]} ({fc.dataset})"
    )
    console.print(f"exploration verdict: [bold]{fc.exploration_verdict}[/bold]")
    if fc.holdout_verdict:
        console.print(f"holdout verdict: [bold]{fc.holdout_verdict}[/bold]")
    for inst, f in fc.forecasts.items():
        console.print(f"  {inst}: {_live_line(fc.target, f)}", markup=False)
    for note in fc.notes:
        console.print(f"  {note}", markup=False)


@hyp_app.command("signal")
def hyp_signal(hypothesis_id: str) -> None:
    """Live signal: the position the frozen rule of an evaluated strategy hypothesis takes
    after the last observation (in the market or in cash, per instrument). Reads all data,
    holdout range included, and records that exposure (ADR 0010). Scores nothing; not a
    counted trial; never an order."""
    from quantlab.research.live_signal import live_signal

    ctx = _ctx()
    try:
        hspec = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id).spec
        with custom_signals(ctx, hspec.experiment):
            sig = live_signal(ctx, hypothesis_id, initiator="user")
    except QuantlabError as exc:
        raise _fail(str(exc)) from None
    console.print(
        f"live signal S{sig.signal_id}: {hypothesis_id} after {sig.last_observation[:10]} "
        f"({sig.dataset})"
    )
    console.print(f"exploration verdict: [bold]{sig.exploration_verdict}[/bold]")
    if sig.holdout_verdict:
        console.print(f"holdout verdict: [bold]{sig.holdout_verdict}[/bold]")
    for inst, pos in sig.positions.items():
        where = "in the market" if pos["in_market"] else "in cash"
        score = "n/a" if pos["score"] is None else f"{pos['score']:.4g}"
        console.print(
            f"  {inst}: {where} (weight {pos['weight']:.4g}, signal {score})", markup=False
        )
    for note in sig.notes:
        console.print(f"  {note}", markup=False)


def _live_line(target: str, f: dict[str, Any]) -> str:
    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{100 * x:+.2f}%"

    if target == "return_quantiles":
        q, p = f["quantiles"], f["price_quantiles"]
        lo, hi = min(q, key=float), max(q, key=float)
        mid = min(q, key=lambda k: abs(float(k) - 0.5))
        span = round(100 * (float(hi) - float(lo)))

        def price(k: str) -> str:
            return "n/a" if p[k] is None else f"{p[k]:.6g}"

        return (
            f"median {pct(q[mid])} ({price(mid)}); {span}% range {pct(q[lo])} to {pct(q[hi])} "
            f"({price(lo)} to {price(hi)}); last close {f['last_close']:.6g}"
        )
    if target == "direction":
        pu = f["probability_up"]
        return "n/a" if pu is None else f"probability of a rise {100 * pu:.1f}%"
    if target == "realised_variance":
        v = f["annualised_volatility"]
        return "n/a" if v is None else f"annualised volatility {100 * v:.1f}%"
    return f"expected return {pct(f['expected_return'])}"


@app.command("ask")
def ask_cmd(
    question: str = typer.Argument(
        ..., help="e.g. 'How likely is BTC to be above 100k in 30 days?'"
    ),
    yes: bool = typer.Option(False, "--yes", help="register and test without prompting"),
    no_model: bool = typer.Option(
        False, "--no-model", help="read the question by rules; no rewording"
    ),
    private: bool = typer.Option(False, "--private", help="local models only"),
    asset: str | None = typer.Option(None, help="override the asset read from the question"),
    days: int | None = typer.Option(None, help="override the horizon in days"),
    kind: str | None = typer.Option(None, help="distribution or volatility"),
    above: float | None = typer.Option(None, help="a price level to give the probability of"),
) -> None:
    """The research desk: ask about an asset's future in plain words. quantlab sets up the
    test, asks before registering it, runs it, forecasts from the model the evidence
    supports, writes a report folder and answers in plain words. Not investment advice."""
    import dataclasses

    from rich.markdown import Markdown

    from quantlab.agent.desk import DeskModels, ModelUse, interpret, rephrase
    from quantlab.agent.settings import AgentSettings, build_router
    from quantlab.agent.store import AgentStore
    from quantlab.research import desk

    ctx = _ctx()
    use = ModelUse()
    models = None
    if not no_model:
        settings = AgentSettings()
        router, _notes = build_router(settings, private=private)
        if router.available("extraction") or router.available("summarisation"):
            models = DeskModels(router, AgentStore(ctx.conn), settings, f"desk: {question[:60]}")
    try:
        q = interpret(models, question, use) if not (asset and days) else None
        base = q or desk.DeskQuestion(question, asset or "", days or 1)
        overrides: dict[str, Any] = {
            k: v
            for k, v in (
                ("asset", asset),
                ("horizon_days", days),
                ("kind", kind),
                ("threshold", above),
            )
            if v is not None
        }
        q = dataclasses.replace(base, **overrides)
        console.print(
            f"Reading the question as: {q.asset}, {q.horizon_days} days ahead, {q.kind}"
            + (f", price level {q.threshold:g}" if q.threshold is not None else "")
            + f" (read by {use.interpreted_by})",
            markup=False,
        )

        def confirm(p: desk.Proposal) -> bool:
            console.print(p.text(), markup=False)
            return yes or typer.confirm("Register this hypothesis and test it?")

        answer = desk.ask(ctx, q, confirm=confirm, initiator="desk")
    except QuantlabError as exc:
        raise _fail(str(exc)) from None
    text = rephrase(models, answer, use)
    if answer.folder and text != answer.answer:
        (Path(answer.folder) / "answer_plain.md").write_text(text + "\n")
    console.print()
    console.print(Markdown(text))
    console.print()
    console.print(f"(read by {use.interpreted_by}; worded by {use.phrased_by})", markup=False)
    for note in use.notes:
        console.print(f"note: {note}", markup=False)


@hyp_app.command("track-record")
def hyp_track_record(
    hypothesis_id: str, model: str | None = typer.Option(None, help="one model only")
) -> None:
    """How this hypothesis's live forecasts did once their outcomes became known (range and
    volatility forecasts). Each forecast counts once; the evidence is the independent
    subset, whose outcomes do not overlap. Reads data, spends no trial."""
    from quantlab.research.live import track_record

    ctx = _ctx()
    try:
        rec = track_record(ctx, hypothesis_id, model=model)
    except (QuantlabError, KeyError) as exc:
        raise _fail(str(exc)) from None
    console.print(
        f"{hypothesis_id}: {rec['n_made']} live forecasts made, {rec['n_distinct']} from distinct "
        f"data; horizon {rec['horizon']} bars",
        markup=False,
    )
    if not rec["models"]:
        console.print("No live forecasts yet: `quantlab ask` or `quantlab hypothesis forecast`.")
    for m, r in rec["models"].items():
        s = r["summary"]
        console.print(
            f"[bold]{m}[/bold]: {r['n_matured']} matured ({s.get('n_independent', 0)} independent), "
            f"{r['n_pending']} pending"
            + (f"; next one matures about {r['next_maturity']}" if r["next_maturity"] else "")
        )
        if rec.get("kind") == "volatility":
            _print_volatility_record(r, rec["horizon"])
            continue
        for k, e in sorted(s.get("intervals", {}).items(), key=lambda kv: -float(kv[0])):
            if k not in ("0.9", "0.8"):
                continue
            line = f"  inside the {float(k):.0%} range: {e['coverage']:.0%} of matured"
            if "coverage_independent" in e:
                line += (
                    f"; independent {e['coverage_independent']:.0%} "
                    f"(95% interval {e['ci_low']:.0%} to {e['ci_high']:.0%})"
                )
            console.print(line, markup=False)
        if s.get("n"):
            console.print(
                f"  beyond the outermost quantiles (independent): "
                f"{s['below_lowest_independent']} below, {s['above_highest_independent']} above",
                markup=False,
            )
        for f in r["forecasts"][-10:]:
            if f["matured"]:
                inside = f["inside"].get("0.8")
                console.print(
                    f"  L{f['live_id']} {f['instrument']} from {f['last_observation']}: outcome "
                    f"{f['outcome']:+.1%}, at the {f['pit']:.0%} point of the forecast"
                    + ("" if inside is None else ("; inside 80%" if inside else "; outside 80%"))
                    + ("" if f["independent"] else " (overlaps an earlier one)"),
                    markup=False,
                )
            else:
                console.print(
                    f"  L{f['live_id']} {f['instrument']} from {f['last_observation']}: pending, "
                    f"matures about {f['matures_about']}",
                    markup=False,
                )
    if any(r["summary"].get("n_independent", 0) < 30 for r in rec["models"].values()):
        console.print(
            "Fewer than 30 independent outcomes: read these as a check that nothing is badly "
            "wrong, not as evidence of calibration.",
            markup=False,
        )


def _print_volatility_record(r: dict[str, Any], horizon: int) -> None:
    """The volatility part of ``hypothesis track-record``."""
    s = r["summary"]
    if s.get("n"):
        line = (
            f"  realised variance / forecast variance: {s['variance_ratio']:.2f} (1 = right size)"
        )
        if "variance_ratio_independent" in s:
            line += f"; independent {s['variance_ratio_independent']:.2f}"
        console.print(line, markup=False)
        for key, label in (
            ("0.683", "inside one standard deviation"),
            ("0.9", "inside the 90% range"),
        ):
            e = s["intervals"].get(key)
            if not e:
                continue
            line = f"  {label}: {e['coverage']:.0%} of matured (normal returns: {e['nominal']:.0%})"
            if "coverage_independent" in e:
                line += (
                    f"; independent {e['coverage_independent']:.0%} "
                    f"(95% interval {e['ci_low']:.0%} to {e['ci_high']:.0%})"
                )
            console.print(line, markup=False)
        console.print(
            "  (with fat-tailed returns a right-sized forecast covers more than 68% within one "
            "standard deviation; read the ratio first)",
            markup=False,
        )
    for f in r["forecasts"][-10:]:
        if f["matured"]:
            inside = f["inside"].get("0.683")
            console.print(
                f"  L{f['live_id']} {f['instrument']} from {f['last_observation']}: forecast "
                f"volatility {f['forecast_volatility']:.0%} a year, realised "
                f"{f['realised_volatility']:.0%}; {horizon}-bar return {f['outcome']:+.1%}"
                + ("; within one sd" if inside else "; beyond one sd")
                + ("" if f["independent"] else " (overlaps an earlier one)"),
                markup=False,
            )
        else:
            console.print(
                f"  L{f['live_id']} {f['instrument']} from {f['last_observation']}: pending, "
                f"matures about {f['matures_about']}",
                markup=False,
            )


@hyp_app.command("report")
def hyp_report(
    hypothesis_id: str,
    out: Path | None = typer.Option(None, help="write to this file (.md, or .html with figures)"),
) -> None:
    ctx = _ctx()
    try:
        if out is not None and out.suffix.lower() in (".html", ".htm"):
            from quantlab.research.report_html import render_html

            text = render_html(ctx, hypothesis_id)
        else:
            text = render_report(ctx, hypothesis_id)
    except KeyError as exc:
        raise _fail(str(exc)) from None
    if out:
        out.write_text(text)
        console.print(f"wrote {out}")
    else:
        console.print(text, markup=False)


@app.command("backup")
def backup_cmd(dest: Path) -> None:
    """Copy the whole research record (database, data snapshots, artefacts) to DEST."""
    from quantlab.backup import backup

    try:
        m = backup(get_settings(), dest)
    except OSError as exc:
        raise _fail(str(exc)) from None
    console.print(f"backed up {m['files']} files to {dest}")


@app.command("restore")
def restore_cmd(source: Path) -> None:
    """Restore a backup into the (empty) quantlab home and verify every snapshot."""
    from quantlab.backup import restore

    try:
        m = restore(source, get_settings())
    except OSError as exc:
        raise _fail(str(exc)) from None
    console.print(f"restored {m['files']} files; {m['snapshots_verified']} snapshots verified")


# ------------------------------------------------------------------------------ ad hoc runs


def _print_run(trial_id: int, summary: dict[str, float], labels: list[str], reused: bool) -> None:
    console.print(
        f"run T{trial_id:06d}{' (existing run returned; not re-counted)' if reused else ''}"
    )
    for key in (
        "net_ann_return",
        "net_ann_volatility",
        "net_sharpe",
        "net_max_drawdown",
        "gross_sharpe",
        "turnover_ann",
        "cost_total_ann",
        "capacity_estimate",
    ):
        if key in summary:
            console.print(f"  {key}: {summary[key]:.4f}")
    for label in labels:
        console.print(f"  label: {label}")


@app.command("backtest")
def backtest(
    path: Path, family: str = typer.Option(..., help="family the trial is counted in")
) -> None:
    """Run a backtest spec file as a recorded exploration trial (no hypothesis attached)."""
    ctx = _ctx()
    try:
        spec = BacktestSpec.model_validate(_load_yaml(path))
        with custom_signals(ctx, spec):
            run = run_backtest_trial(ctx, spec, family=family)
    except (QuantlabError, ValidationError, KeyError) as exc:
        raise _fail(str(exc)) from None
    _print_run(run.trial_id, run.result.summary(), run.result.labels, run.reused)
    n = Ledger(ctx.conn).family_trial_count(family, synthetic=run.result.synthetic)
    console.print(f"family '{family}' now has {n} distinct trials")
    for line in ctx.store.card(spec.dataset).limitations():
        console.print(f"  caveat: {line}")


@app.command("forecast")
def forecast(
    path: Path, family: str = typer.Option(..., help="family the trial is counted in")
) -> None:
    """Run a walk-forward forecast evaluation spec as a recorded exploration trial."""
    from quantlab.domain.forecast import ForecastSpec
    from quantlab.research.forecast_runner import run_forecast_trial

    ctx = _ctx()
    try:
        spec = ForecastSpec.model_validate(_load_yaml(path))
        with custom_signals(ctx, spec):
            run = run_forecast_trial(ctx, spec, family=family)
    except (QuantlabError, ValidationError, KeyError) as exc:
        raise _fail(str(exc)) from None
    res = run.result
    console.print(
        f"run T{run.trial_id:06d}{' (existing run returned; not re-counted)' if run.reused else ''}: "
        f"target {res.target}, horizon {res.horizon}, benchmark {res.benchmark}, {len(res.times)} decisions"
    )
    table = Table(
        title="Skill against the benchmark (positive skill = lower loss than the benchmark)"
    )
    for col in (
        "model",
        "score",
        "mean loss",
        "skill",
        "DM p (better)",
        "Clark-West p",
        "MCS p",
        "in MCS",
    ):
        table.add_column(col)
    for c in res.comparisons:
        table.add_row(
            c.model,
            c.score,
            f"{c.mean_loss:.6g}",
            f"{c.skill:+.4f}",
            f"{c.dm_p_better:.4f}",
            "" if c.cw_p != c.cw_p else f"{c.cw_p:.4f}",
            f"{c.mcs_p:.3f}",
            "yes" if c.in_mcs else "no",
        )
    console.print(table)
    for label in res.labels:
        console.print(f"  label: {label}")
    n = Ledger(ctx.conn).family_trial_count(family, synthetic=res.synthetic)
    console.print(f"family '{family}' now has {n} distinct trials")
    for line in ctx.store.card(spec.dataset).limitations():
        console.print(f"  caveat: {line}")


@app.command("models")
def models_list() -> None:
    """List the forecasting models that can be named in a forecast spec."""
    from quantlab.models.registry import list_models

    for m in list_models():
        kind = "baseline" if m.get("is_baseline") else "model"
        console.print(
            f"{m.get('id')}  \\[{kind}]  targets: {', '.join(sorted(m.get('supported_targets', [])))}  {m.get('description', '')}"
        )
        if m.get("tunable"):
            console.print(f"    tunable inside training windows: {', '.join(m['tunable'])}")


sim_app = typer.Typer(
    no_args_is_help=True, help="Simulation lab: what would this look like in other worlds?"
)
app.add_typer(sim_app, name="simulate")


def _print_sim(result: Any) -> None:
    table = Table()
    for col in ("metric", "mean", "MC s.e.", "5%", "50%", "95%"):
        table.add_column(col)
    for name, m in result.metrics.items():
        q = m.quantiles
        table.add_row(
            name,
            f"{m.mean:.4f}",
            f"{m.mean_se:.4f}",
            *(f"{q[k]:.4f}" if k in q else "" for k in (0.05, 0.5, 0.95)),
        )
    console.print(table)
    for key, value in result.extras.items():
        console.print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    for label in result.labels:
        console.print(f"  note: {label}")


@sim_app.command("overfit")
def sim_overfit(
    trials: int = typer.Option(..., help="number of variants tried"),
    obs: int = typer.Option(..., help="observations per backtest"),
    periods_per_year: float = typer.Option(252.0),
    correlation: float = typer.Option(0.0, help="average correlation between variants"),
    observed_sharpe: float | None = typer.Option(
        None, help="annualised Sharpe to place in the noise distribution"
    ),
    paths: int = typer.Option(2000),
    seed: int = typer.Option(0),
) -> None:
    """How good would the best of N backtests look if nothing were real?"""
    from quantlab.domain.simulation import OverfittingSpec
    from quantlab.engines.simulate.overfitting import simulate_max_sharpe_null

    try:
        spec = OverfittingSpec(
            n_trials=trials,
            n_obs=obs,
            periods_per_year=periods_per_year,
            avg_correlation=correlation,
            n_paths=paths,
            seed=seed,
        )
        _print_sim(simulate_max_sharpe_null(spec, observed_sharpe=observed_sharpe))
    except (ValidationError, QuantlabError) as exc:
        raise _fail(str(exc)) from None


@sim_app.command("bootstrap")
def sim_bootstrap(
    path: Path,
    family: str = typer.Option(..., help="family the underlying backtest is counted in"),
    paths: int = typer.Option(500),
    block: float | None = typer.Option(
        None, help="expected block length in bars (default: automatic)"
    ),
    seed: int = typer.Option(0),
) -> None:
    """Distribution of a strategy's metrics across block-bootstrapped alternative histories.

    The underlying backtest is run (or reused) as a recorded trial first, so looking at a
    strategy this way is counted like any other look."""
    from quantlab.data.pit import EXPLORATION
    from quantlab.engines.backtest.engine import load_panel_for
    from quantlab.engines.simulate.bootstrap_worlds import bootstrap_backtest

    ctx = _ctx()
    try:
        spec = BacktestSpec.model_validate(_load_yaml(path))
        with custom_signals(ctx, spec):
            run = run_backtest_trial(ctx, spec, family=family)
            panel = load_panel_for(ctx.store, run.spec, EXPLORATION)
            ticket = TrialTicket(trial_id=run.trial_id, spec_hash=run.spec.spec_hash())
            result = bootstrap_backtest(
                panel, run.spec, n_paths=paths, block=block, seed=seed, ticket=ticket
            )
    except (QuantlabError, ValidationError, KeyError) as exc:
        raise _fail(str(exc)) from None
    console.print(f"underlying run T{run.trial_id:06d}; {paths} bootstrap histories, seed {seed}")
    _print_sim(result)
    console.print(
        "  note: a block bootstrap weakens any effect that depends on links longer than a block; "
        "compare with the observed values above"
    )


from quantlab.entrypoints import simulate_cli  # noqa: E402

simulate_cli.register(sim_app)


signal_app = typer.Typer(
    no_args_is_help=True, help="Custom signals: code that runs only in the sandbox"
)
app.add_typer(signal_app, name="signal")


@signal_app.command("status")
def signal_status() -> None:
    """Which isolation level custom code would run at on this machine."""
    from quantlab.sandbox.runner import sandbox_status

    for key, value in sandbox_status().as_dict().items():
        console.print(f"{key}: {value}")


@signal_app.command("register")
def signal_register(
    path: Path, name: str = typer.Option(..., help="a short label for the signal")
) -> None:
    """Check a custom signal file in the sandbox and store it by content hash.

    The file defines `signal(view, params)` returning one score per instrument. It must
    pass the conformance suite (runs, deterministic, no look-ahead, within budget) before
    a spec can name it as `custom:<hash>`."""
    from quantlab.sandbox.errors import SandboxError
    from quantlab.sandbox.registry import register_custom_signal

    ctx = _ctx()
    try:
        record, created = register_custom_signal(ctx.conn, name, path.read_text())
    except (SandboxError, OSError) as exc:
        raise _fail(str(exc)) from None
    console.print(
        f"{'registered' if created else 'already registered'}: {record.reference}  "
        f"(isolation: {record.isolation_level})"
    )
    if not record.passed:
        console.print("[red]conformance FAILED[/red]; this signal cannot be used:")
    for check in record.conformance.get("checks", []):
        mark = "passed" if check.get("passed") else "FAILED"
        console.print(f"  {check.get('name')}: {mark}: {check.get('detail', '')}", markup=False)
    if not record.passed:
        raise typer.Exit(1)


@signal_app.command("list")
def signal_list() -> None:
    from quantlab.sandbox import store as sandbox_store

    ctx = _ctx()
    sandbox_store.ensure_schema(ctx.conn)
    rows = sandbox_store.list_all(ctx.conn)
    for r in rows:
        console.print(
            f"{r.reference}  {r.name}  {'passed' if r.passed else 'FAILED'}  "
            f"{r.isolation_level}  {r.created_at[:19]}"
        )
    if not rows:
        console.print("no custom signals registered")


model_app = typer.Typer(
    no_args_is_help=True,
    help="Custom forecasting models: code that runs only in the sandbox",
)
app.add_typer(model_app, name="model")


@model_app.command("register")
def model_register(
    path: Path, name: str = typer.Option(..., help="a short label for the model")
) -> None:
    """Check a custom forecasting model in the sandbox and store it by content hash.

    The file defines `fit(view, spec, seed)` and `predict(view, state)`; optional TARGETS,
    DEFAULTS and MIN_HISTORY. It must pass the conformance suite (runs through the
    walk-forward driver, deterministic, no look-ahead, within budget) before a forecast
    spec can name it as `custom:<hash>`."""
    from quantlab.sandbox.errors import SandboxError
    from quantlab.sandbox.registry import register_custom_model

    ctx = _ctx()
    try:
        record, created = register_custom_model(ctx.conn, name, path.read_text())
    except (SandboxError, OSError) as exc:
        raise _fail(str(exc)) from None
    console.print(
        f"{'registered' if created else 'already registered'}: {record.reference}  "
        f"(isolation: {record.isolation_level})",
        markup=False,
    )
    summary = record.summary()
    if record.passed:
        console.print(
            f"  targets: {', '.join(summary['targets'])}; defaults: {summary['defaults']}",
            markup=False,
        )
    else:
        console.print("[red]conformance FAILED[/red]; this model cannot be used:")
    for check in record.conformance.get("checks", []):
        mark = "passed" if check.get("passed") else "FAILED"
        console.print(f"  {check.get('name')}: {mark}: {check.get('detail', '')}", markup=False)
    for warning in summary["warnings"]:
        console.print(f"  warning: {warning}", markup=False)
    if not record.passed:
        raise typer.Exit(1)


@model_app.command("list")
def model_list() -> None:
    """Registered custom models, with their conformance result."""
    from quantlab.sandbox import model_store

    ctx = _ctx()
    rows = model_store.list_all(ctx.conn)
    for r in rows:
        targets = ", ".join(r.conformance.get("targets", []))
        console.print(
            f"{r.reference}  {r.name}  {'passed' if r.passed else 'FAILED'}  "
            f"{r.isolation_level}  targets: {targets or '-'}  {r.created_at[:19]}",
            markup=False,
        )
    if not rows:
        console.print("no custom models registered")


@app.command("calibration")
def calibration_cmd(
    run: str = typer.Argument(..., help="a recorded quantile-forecast run, e.g. T000030 or 30"),
    model: str | None = typer.Option(None, help="one model of the run (default: all)"),
) -> None:
    """How a run's quantile forecasts did, year by year: how often outcomes fell inside
    the forecast ranges and beyond the outermost quantiles. Reads the stored run only:
    no trial is spent and no locked data is read."""
    from quantlab.research.track_record import calibration_by_year

    ctx = _ctx()
    try:
        trial_id = int(run.upper().lstrip("T"))
        review = calibration_by_year(ctx, trial_id, model)
    except ValueError:
        raise _fail(f"not a run ID: {run}") from None
    except (QuantlabError, KeyError) as exc:
        raise _fail(str(exc)) from None
    h = review["horizon"]
    lv = review["levels"]
    console.print(
        f"Run T{trial_id:06d}: {review['target']}, {h}-bar horizon, "
        f"{', '.join(review['instruments'])}",
        markup=False,
    )
    for m, rows in review["models"].items():
        keys = sorted(rows[-1].get("intervals", {}), key=float, reverse=True)
        shown = [k for k in ("0.9", "0.8") if k in keys] or keys[:2]
        table = Table(title=m, title_justify="left")
        table.add_column("period")
        table.add_column("forecasts", justify="right")
        table.add_column("independent", justify="right")
        for k in shown:
            table.add_column(f"inside {float(k):.0%} range", justify="right")
        table.add_column(f"below {lv[0]:.0%} q.", justify="right")
        table.add_column(f"above {lv[-1]:.0%} q.", justify="right")
        for r in rows:
            if not r.get("n"):
                continue
            cells = [r["period"], str(r["n"]), str(r["n_independent"])]
            for k in shown:
                e = r["intervals"][k]
                cell = f"{e['coverage']:.0%}"
                if "coverage_independent" in e:
                    cell += (
                        f" ({e['coverage_independent']:.0%}, {e['ci_low']:.0%}-{e['ci_high']:.0%})"
                    )
                cells.append(cell)
            cells.append(f"{r['below_lowest']:.1%} ({r['below_lowest_independent']})")
            cells.append(f"{r['above_highest']:.1%} ({r['above_highest_independent']})")
            table.add_row(*cells)
        console.print(table)
    console.print(
        f"Ranges: share of all forecasts whose outcome fell inside; in brackets, the share among "
        f"independent forecasts (one every {h} bars, outcomes not overlapping) with its 95% "
        "Wilson interval. Tails: share of all forecasts; in brackets, the count among "
        "independent ones. Read the bracketed figures for evidence: overlapping outcomes "
        "repeat the same moves.",
        markup=False,
    )


@app.command("trials")
def trials(family: str | None = typer.Option(None), limit: int = typer.Option(30)) -> None:
    """List recent ledger entries, including failed and unfinished runs."""
    ctx = _ctx()
    table = Table()
    for col in (
        "trial",
        "family",
        "kind",
        "scope",
        "status",
        "hypothesis",
        "net Sharpe",
        "started",
    ):
        table.add_column(col)
    for t in Ledger(ctx.conn).list(family=family, limit=limit):
        sharpe = (t["headline"] or {}).get("net_sharpe")
        table.add_row(
            f"T{t['trial_id']:06d}",
            t["family"],
            t["kind"],
            t["scope"],
            t["status"],
            t["hypothesis_id"] or "",
            "" if sharpe is None else f"{sharpe:.3f}",
            t["started_at"][:19],
        )
    console.print(table)


holdout_app = typer.Typer(
    no_args_is_help=True, help="Holdout requests filed by agents or MCP clients"
)
app.add_typer(holdout_app, name="holdout")


@holdout_app.command("pending")
def holdout_pending() -> None:
    ctx = _ctx()
    rows = ctx.conn.execute(
        "SELECT * FROM holdout_request WHERE status='pending' ORDER BY request_id"
    ).fetchall()
    for r in rows:
        console.print(
            f"request {r['request_id']}: {r['hypothesis_id']} asked by {r['requested_by']} at {r['requested_at'][:19]}"
        )
    if not rows:
        console.print("no pending holdout requests")


@holdout_app.command("approve")
def holdout_approve(
    request_id: int,
    yes: bool = typer.Option(False, "--yes"),
    reject: bool = typer.Option(False, "--reject"),
) -> None:
    """Approve (and run) or reject a pending holdout request. Only you can do this."""
    from quantlab.tools.core import approve_holdout_request

    ctx = _ctx()
    if (
        not reject
        and not yes
        and not typer.confirm(f"Spend the one-shot holdout for request {request_id}?")
    ):
        raise typer.Exit(1)
    try:
        out = approve_holdout_request(ctx, request_id, approve=not reject)
    except (QuantlabError, KeyError) as exc:
        raise _fail(str(exc)) from None
    console.print(f"request {request_id}: {out['status']}")
    if "holdout" in out:
        console.print(
            f"verdict: [bold]{out['holdout']['verdict']}[/bold] (estimate {out['holdout']['estimate']:.4f})"
        )


from quantlab.entrypoints.mcp_cli import mcp_app  # noqa: E402

app.add_typer(mcp_app, name="mcp")

from quantlab.entrypoints.knowledge_cli import knowledge_app  # noqa: E402

app.add_typer(knowledge_app, name="knowledge")

from quantlab.entrypoints.chat import chat_app  # noqa: E402

app.add_typer(chat_app, name="chat")

from quantlab.entrypoints.agent_cli import agent_app  # noqa: E402

app.add_typer(agent_app, name="agent")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
