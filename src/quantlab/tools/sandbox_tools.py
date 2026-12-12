# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Sandbox tools: custom signals, custom forecasting models and free-form analysis code.

These are the only tools that accept code. The code is never run in this process: it goes
through the static pre-check and then to the sandbox (docs/adr/0008-sandbox.md). On a real
dataset every analysis execution is written to the trial ledger as kind ``adhoc`` in the
``adhoc`` family *before* it runs, and closed afterwards whatever happens.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from quantlab.data.pit import EXPLORATION, load_panel
from quantlab.domain.hashing import canonical_json, content_hash
from quantlab.domain.specs import Period
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger
from quantlab.sandbox import model_store, store
from quantlab.sandbox.analysis import AnalysisResult, run_analysis
from quantlab.sandbox.errors import SandboxRejected
from quantlab.sandbox.precheck import check_source
from quantlab.sandbox.registry import register_custom_model, register_custom_signal
from quantlab.sandbox.runner import resolve_level, sandbox_status
from quantlab.sandbox.settings import SandboxSettings
from quantlab.tools.registry import Tool, ToolRegistry

ADHOC_FAMILY = "adhoc"
_EARLIEST = datetime(1900, 1, 1, tzinfo=UTC)


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Empty(_In):
    pass


class RegisterSignalIn(_In):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$", description="a short label for the signal")
    source: str = Field(
        max_length=65536,
        description=(
            "Python source defining `signal(view, params)` returning a float64 numpy array with "
            "one score per instrument (NaN = no opinion). Optional: DEFAULTS (dict), FEATURES "
            "(tuple of dataset feature names), `lookback(params)` or LOOKBACK. Imports allowed: "
            "numpy, math, statistics. `view` offers window(name, lookback), latest(name), "
            "returns(lookback), prices(lookback), members(universe_id), has_field(name), "
            "instruments, index, clock, periods_per_year."
        ),
    )


class RegisterModelIn(_In):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$", description="a short label for the model")
    source: str = Field(
        max_length=65536,
        description=(
            "Python source defining `fit(view, spec, seed) -> state` and `predict(view, state)` "
            "returning a float64 numpy array with one forecast per instrument (NaN = none). "
            "`state` must be plain data (numbers, strings, numeric arrays, lists, dicts); it "
            "stays in the sandbox. `spec` is read-only: target, horizon, window, rolling_size, "
            "min_train, refit_every, params. Optional: TARGETS (subset of 'return', "
            "'realised_variance', 'direction'), DEFAULTS (dict), MIN_HISTORY or "
            "`min_history(spec)`. Variance forecasts must be positive, direction forecasts "
            "probabilities. Use the seed for any randomness. Imports: numpy, math, statistics."
        ),
    )


class AnalysisIn(_In):
    dataset: str
    source: str = Field(
        max_length=65536,
        description=(
            "Python source run at top level with `view` (point-in-time data as known at the end "
            "of the period), `np` and `table(name, columns)` available. Return results by "
            "calling table(...) with small column dicts, or print short text."
        ),
    )
    period: Period | None = Field(
        default=None,
        description="exploration-range period; default is everything before the holdout",
    )
    instruments: tuple[str, ...] | None = None
    features: tuple[str, ...] = ()


def _signal_register(
    ctx: ResearchContext, args: RegisterSignalIn, initiator: str
) -> dict[str, Any]:
    record, created = register_custom_signal(ctx.conn, args.name, args.source)
    out = record.summary()
    out["created"] = created
    out["checks"] = record.conformance.get("checks", [])
    out["next"] = (
        f"use signal name '{record.reference}' in a backtest spec"
        if record.passed
        else "fix the failed check and register the corrected code; this hash stays unusable"
    )
    return out


def _model_register(ctx: ResearchContext, args: RegisterModelIn, initiator: str) -> dict[str, Any]:
    record, created = register_custom_model(ctx.conn, args.name, args.source)
    out = record.summary()
    out["created"] = created
    out["checks"] = record.conformance.get("checks", [])
    out["next"] = (
        f"name '{record.reference}' as a model in a forecast spec (its benchmark must be a "
        "built-in baseline); it cannot be tuned with a search"
        if record.passed
        else "fix the failed check and register the corrected code; this hash stays unusable"
    )
    return out


def _model_list(ctx: ResearchContext, args: Empty, initiator: str) -> dict[str, Any]:
    return {
        "models": [r.summary() for r in model_store.list_all(ctx.conn)],
        "sandbox": sandbox_status().as_dict(),
    }


def _signal_list(ctx: ResearchContext, args: Empty, initiator: str) -> dict[str, Any]:
    return {
        "signals": [r.summary() for r in store.list_all(ctx.conn)],
        "sandbox": sandbox_status().as_dict(),
    }


def run_adhoc_analysis(
    ctx: ResearchContext,
    args: AnalysisIn,
    *,
    initiator: str,
    settings: SandboxSettings | None = None,
) -> tuple[int, AnalysisResult]:
    """Record, then run, one analysis. The ledger row exists before any data is loaded or
    any code runs; a failure of either closes it as ``failed``."""
    settings = settings or SandboxSettings()
    # Refusals that mean nothing ran and nothing was seen are not trials.
    problems = check_source(args.source, "analysis")
    if problems:
        raise SandboxRejected(problems)
    resolve_level(settings)

    snapshot = ctx.store.latest_snapshot(args.dataset)
    card = ctx.store.card(args.dataset, snapshot)
    boundary = ctx.store.holdout_start(args.dataset)
    period = args.period or Period(start=_EARLIEST, end=boundary - timedelta(microseconds=1))
    spec = {
        "kind": "adhoc",
        "dataset": args.dataset,
        "snapshot": snapshot,
        "period": period,
        "instruments": list(args.instruments) if args.instruments is not None else None,
        "features": list(args.features),
        "code_hash": store.code_hash(args.source, "analysis/v1"),
        "source": store.normalise_source(args.source),
    }
    ledger = Ledger(ctx.conn)
    ticket = ledger.start(
        kind="adhoc",
        spec_json=canonical_json(spec),
        spec_hash=content_hash(spec),
        family=ADHOC_FAMILY,
        hypothesis_id=None,
        dataset=args.dataset,
        snapshot=snapshot,
        synthetic=card.synthetic,
        scope=EXPLORATION.name,
        period=period,
        seed=0,
        initiator=initiator,
    )
    assert ticket.trial_id is not None
    try:
        panel = load_panel(
            ctx.store,
            args.dataset,
            snapshot=snapshot,
            start=period.start,
            end=period.end,
            instruments=args.instruments,
            features=args.features,
            scope=EXPLORATION,
        )
        result = run_analysis(args.source, panel, settings=settings)
    except KeyboardInterrupt:
        ledger.cancel(ticket.trial_id, "interrupted")
        raise
    except Exception as exc:
        ledger.fail(ticket.trial_id, f"{type(exc).__name__}: {exc}"[:2000])
        raise
    ledger.finish(
        ticket.trial_id,
        {
            "tables": [t["name"] for t in result.tables],
            "rows": sum(len(t["rows"]) for t in result.tables),
            "text_chars": len(result.text),
            "isolation_level": result.isolation_level,
        },
    )
    return ticket.trial_id, result


def _run_analysis(ctx: ResearchContext, args: AnalysisIn, initiator: str) -> dict[str, Any]:
    trial_id, result = run_adhoc_analysis(ctx, args, initiator=initiator)
    row = Ledger(ctx.conn).get(trial_id)
    synthetic = bool(row["synthetic"])
    return {
        "trial_id": trial_id,
        "family": ADHOC_FAMILY,
        "synthetic": synthetic,
        "scope": "exploration",
        "isolation_level": result.isolation_level,
        "tables": result.tables,
        "text": result.text,
        "text_truncated": result.text_truncated,
        "adhoc_trials_in_family": Ledger(ctx.conn).family_trial_count(
            ADHOC_FAMILY, synthetic=synthetic
        ),
        "note": (
            "Recorded as an ad hoc trial: looking at many cuts of the data is multiple testing. "
            "Descriptive output only; test an idea with a registered hypothesis."
        ),
    }


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            "signal_register_custom",
            "Register a custom signal written in Python. The code is checked statically, then run "
            "in the sandbox through a conformance suite on synthetic data (contract, determinism, "
            "look-ahead perturbation test, runtime budget) and stored by content hash with the "
            "result. If it passes, reference it in a backtest spec as 'custom:<hash>'. No real "
            "data is touched and no trial is spent.",
            RegisterSignalIn,
            _signal_register,
            "write-record",
        )
    )
    registry.register(
        Tool(
            "signal_list_custom",
            "List registered custom signals with their conformance result and whether each is "
            "usable, plus the sandbox isolation level currently in effect.",
            Empty,
            _signal_list,
            "read",
        )
    )
    registry.register(
        Tool(
            "model_register_custom",
            "Register a custom forecasting model written in Python. The code is checked "
            "statically, then run in the sandbox through the walk-forward driver on synthetic "
            "data for every target it declares (output contract, determinism, look-ahead "
            "perturbation test, runtime budget) and stored by content hash with the result. If "
            "it passes, name it in a forecast spec as 'custom:<hash>'. No real data is touched "
            "and no trial is spent.",
            RegisterModelIn,
            _model_register,
            "write-record",
        )
    )
    registry.register(
        Tool(
            "model_list_custom",
            "List registered custom forecasting models with their conformance result, declared "
            "targets and default hyperparameters, plus the sandbox isolation level in effect.",
            Empty,
            _model_list,
            "read",
        )
    )
    registry.register(
        Tool(
            "sandbox_run_analysis",
            "Run free-form descriptive analysis code in the sandbox on exploration-range data and "
            "get back small tables and captured text. The holdout cannot be read. EVERY execution "
            "is recorded in the trial ledger as an ad hoc trial (family 'adhoc') before it runs. "
            "Prefer declarative experiments for testing ideas; use this for description and "
            "diagnostics.",
            AnalysisIn,
            _run_analysis,
            "spend-trial",
        )
    )
