# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Core tools over data, hypotheses, experiments and results.

Tool descriptions say what a tool does, what it costs and what to call next, because a
calling model chooses tools from them. Results are compact: headline numbers and IDs,
with the full artefact left on disk.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from quantlab.clock import utc_now
from quantlab.domain.errors import LifecycleError, SpecError
from quantlab.domain.forecast import ForecastSpec
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.specs import BacktestSpec
from quantlab.models.registry import list_models
from quantlab.research.context import ResearchContext
from quantlab.research.evaluate import (
    SoftCapReached,
    estimate_power,
    evaluate,
    evaluate_holdout,
    family_count,
    run_variant,
)
from quantlab.research.forecast_runner import run_forecast_trial
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger
from quantlab.research.live import live_forecast, track_record
from quantlab.research.report import render_report
from quantlab.research.runner import run_backtest_trial
from quantlab.sandbox.runner import sandbox_status
from quantlab.tools import knowledge_tools, sandbox_tools, simulation_tools
from quantlab.tools.custom import custom_signals
from quantlab.tools.registry import Tool, ToolRegistry

NOT_ADVICE = "Evidence about a hypothesis on past data; not investment advice and not a prediction."


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Empty(_In):
    pass


class DatasetIn(_In):
    dataset: str


class HypothesisIn(_In):
    hypothesis_id: str


class SpecIn(_In):
    spec: HypothesisSpec


class RegisterIn(_In):
    hypothesis_id: str
    confirm: bool = Field(
        default=False, description="true only after the user has agreed to freeze the hypothesis"
    )


class BacktestIn(_In):
    spec: BacktestSpec
    family: str = Field(
        pattern=r"^[a-z0-9][a-z0-9\-]*$", description="family the trial is counted in"
    )


class VariantIn(_In):
    hypothesis_id: str
    spec: BacktestSpec | ForecastSpec
    confirm: bool = Field(
        default=False,
        description="true to continue past the family soft cap, after asking the user",
    )


class ForecastIn(_In):
    spec: ForecastSpec
    family: str = Field(
        pattern=r"^[a-z0-9][a-z0-9\-]*$", description="family the trial is counted in"
    )


class FamilyIn(_In):
    family: str
    synthetic: bool = False


class TrialIn(_In):
    trial_id: int = Field(ge=1)


def _registry(ctx: ResearchContext) -> HypothesisRegistry:
    return HypothesisRegistry(ctx.conn, ctx.store)


def _hyp_summary(h: Any) -> dict[str, Any]:
    return {
        "hypothesis_id": h.hypothesis_id,
        "family": h.family,
        "status": str(h.status),
        "verdict": str(h.verdict) if h.verdict else None,
        "title": h.spec.title,
    }


def _data_list(ctx: ResearchContext, a: Empty, who: str) -> dict[str, Any]:
    out = []
    for name in ctx.store.list_datasets():
        card = ctx.store.card(name)
        out.append(
            {
                "dataset": name,
                "synthetic": card.synthetic,
                "coverage": card.coverage,
                "holdout_starts": ctx.store.holdout_start(name).isoformat(),
                "limitations": card.limitations(),
            }
        )
    return {"datasets": out}


def _data_card(ctx: ResearchContext, a: DatasetIn, who: str) -> dict[str, Any]:
    card = ctx.store.card(a.dataset)
    return {
        "card": card.model_dump(mode="json"),
        "limitations": card.limitations(),
        "holdout_starts": ctx.store.holdout_start(a.dataset).isoformat(),
    }


def _hyp_validate(ctx: ResearchContext, a: SpecIn, who: str) -> dict[str, Any]:
    problems = _registry(ctx).problems(a.spec)
    return {"valid": not problems, "problems": problems}


def _hyp_draft(ctx: ResearchContext, a: SpecIn, who: str) -> dict[str, Any]:
    reg = _registry(ctx)
    hid = reg.draft(a.spec)
    return {
        "hypothesis_id": hid,
        "status": "draft",
        "problems": reg.problems(a.spec),
        "next": "resolve any problems, get the user's agreement, then hypothesis_register with confirm=true",
    }


def _hyp_register(ctx: ResearchContext, a: RegisterIn, who: str) -> dict[str, Any]:
    h = _registry(ctx).register(a.hypothesis_id, user_confirmed=a.confirm)
    return {
        **_hyp_summary(h),
        "registered_at": h.registered_at,
        "next": "experiment_estimate_power, then hypothesis_evaluate",
    }


def _hyp_list(ctx: ResearchContext, a: Empty, who: str) -> dict[str, Any]:
    return {"hypotheses": [_hyp_summary(h) for h in _registry(ctx).list()]}


def _hyp_get(ctx: ResearchContext, a: HypothesisIn, who: str) -> dict[str, Any]:
    h = _registry(ctx).get(a.hypothesis_id)
    return {
        **_hyp_summary(h),
        "spec": h.spec.model_dump(mode="json"),
        "evaluation": h.evaluation,
        "holdout": h.holdout,
        "family_trials": family_count(ctx, h),
        "disclaimer": NOT_ADVICE,
    }


def _power(ctx: ResearchContext, a: HypothesisIn, who: str) -> dict[str, Any]:
    spec = _registry(ctx).get(a.hypothesis_id).spec
    with custom_signals(ctx, spec.experiment, spec.baseline):
        return estimate_power(ctx, spec, initiator=who)


def _run_headline(run: Any) -> dict[str, Any]:
    if hasattr(run.result, "comparisons"):  # a forecast run
        return {
            "trial_id": run.trial_id,
            "reused": run.reused,
            "labels": run.result.labels,
            "comparisons": [c.as_dict() for c in run.result.comparisons],
        }
    s = run.result.summary()
    keys = (
        "net_ann_return",
        "net_ann_volatility",
        "net_sharpe",
        "net_max_drawdown",
        "gross_sharpe",
        "turnover_ann",
        "cost_total_ann",
    )
    return {
        "trial_id": run.trial_id,
        "reused": run.reused,
        "labels": run.result.labels,
        "headline": {k: s[k] for k in keys if k in s},
    }


def _backtest(ctx: ResearchContext, a: BacktestIn, who: str) -> dict[str, Any]:
    with custom_signals(ctx, a.spec):
        run = run_backtest_trial(ctx, a.spec, family=a.family, initiator=who)
    n = Ledger(ctx.conn).family_trial_count(a.family, synthetic=run.result.synthetic)
    return {
        **_run_headline(run),
        "family": a.family,
        "family_trials": n,
        "limitations": ctx.store.card(a.spec.dataset).limitations(),
        "disclaimer": NOT_ADVICE,
    }


def _forecast(ctx: ResearchContext, a: ForecastIn, who: str) -> dict[str, Any]:
    with custom_signals(ctx, a.spec):
        run = run_forecast_trial(ctx, a.spec, family=a.family, initiator=who)
    res = run.result
    n = Ledger(ctx.conn).family_trial_count(a.family, synthetic=res.synthetic)
    return {
        "trial_id": run.trial_id,
        "reused": run.reused,
        "target": res.target,
        "horizon": res.horizon,
        "benchmark": res.benchmark,
        "decisions": len(res.times),
        "labels": res.labels,
        "comparisons": [c.as_dict() for c in res.comparisons],
        "family": a.family,
        "family_trials": n,
        "limitations": ctx.store.card(a.spec.dataset).limitations(),
        "disclaimer": NOT_ADVICE,
    }


def _models(ctx: ResearchContext, a: Empty, who: str) -> dict[str, Any]:
    return {
        "models": [
            {k: (sorted(v) if isinstance(v, (set, frozenset)) else v) for k, v in m.items()}
            for m in list_models()
        ]
    }


def _variant(ctx: ResearchContext, a: VariantIn, who: str) -> dict[str, Any]:
    try:
        with custom_signals(ctx, a.spec):
            run = run_variant(
                ctx, a.hypothesis_id, a.spec, initiator=who, confirm_over_cap=a.confirm
            )
    except SoftCapReached as exc:
        return {
            "needs_confirmation": True,
            "message": str(exc),
            "next": "discuss with the user whether more variants are research or fishing; retry with confirm=true only if they agree",
        }
    h = _registry(ctx).get(a.hypothesis_id)
    return {
        **_run_headline(run),
        "family": h.family,
        "family_trials": family_count(ctx, h),
        "disclaimer": NOT_ADVICE,
    }


def _evaluate(ctx: ResearchContext, a: HypothesisIn, who: str) -> dict[str, Any]:
    spec = _registry(ctx).get(a.hypothesis_id).spec
    with custom_signals(ctx, spec.experiment, spec.baseline):
        ev = evaluate(ctx, a.hypothesis_id, initiator=who)
    return {
        "evaluation": ev.model_dump(mode="json"),
        "verdict": str(ev.verdict),
        "disclaimer": NOT_ADVICE,
        "next": "holdout_request (only if promising and the user wants the one-shot check)",
    }


def _forecast_live(ctx: ResearchContext, a: HypothesisIn, who: str) -> dict[str, Any]:
    spec = _registry(ctx).get(a.hypothesis_id).spec
    with custom_signals(ctx, spec.experiment):
        fc = live_forecast(ctx, a.hypothesis_id, initiator=who)
    return {
        **fc.as_dict(),
        "disclaimer": NOT_ADVICE,
        "how_to_report": (
            "state the exploration verdict (and the holdout verdict if any) next to the "
            "forecast, in those exact words; cite the live forecast id"
        ),
    }


def _track_record(ctx: ResearchContext, a: HypothesisIn, who: str) -> dict[str, Any]:
    try:
        rec = track_record(ctx, a.hypothesis_id)
    except SpecError as exc:  # not a quantile forecast hypothesis: nothing to score
        return {"hypothesis_id": a.hypothesis_id, "models": {}, "note": str(exc)}
    return {
        **rec,
        "how_to_report": (
            "the evidence is the independent subset (outcomes that do not overlap); with fewer "
            "than 30 of them, say the record is too short to judge calibration"
        ),
    }


def _holdout_request(ctx: ResearchContext, a: HypothesisIn, who: str) -> dict[str, Any]:
    h = _registry(ctx).get(a.hypothesis_id)  # raises not_found for an unknown id
    cur = ctx.conn.execute(
        "INSERT INTO holdout_request(hypothesis_id, requested_by, requested_at, status) VALUES (?,?,?,'pending')",
        (h.hypothesis_id, who, utc_now().isoformat()),
    )
    return {
        "request_id": cur.lastrowid,
        "status": "pending",
        "hypothesis_id": h.hypothesis_id,
        "message": "The holdout can be spent once and only by the user. Ask them to run: "
        f"quantlab holdout approve {cur.lastrowid}",
    }


def _family(ctx: ResearchContext, a: FamilyIn, who: str) -> dict[str, Any]:
    ledger = Ledger(ctx.conn)
    trials = ledger.family_trials(a.family, synthetic=a.synthetic)
    count = ledger.family_trial_count(a.family, synthetic=a.synthetic)
    # Real and synthetic trials are counted apart. Say which one this is, and give the
    # other count, so that 0 trials of one kind is not read as an empty family.
    other = ledger.family_trial_count(a.family, synthetic=not a.synthetic)
    extra: dict[str, Any] = {}
    if count == 0 and other > 0:
        kind, other_kind = ("synthetic", "real") if a.synthetic else ("real", "synthetic")
        extra["note"] = (
            f"0 trials on {kind} data, but {other} on {other_kind} data: "
            f"ask again with synthetic={'false' if a.synthetic else 'true'} for those."
        )
    return {
        "family": a.family,
        "synthetic": a.synthetic,
        "distinct_trials": count,
        "other_data_trials": other,
        **extra,
        "soft_cap": ctx.settings.family_soft_cap,
        "holdout_evaluations": ledger.holdout_evaluations(family=a.family),
        "trials": [
            {
                "trial_id": t["trial_id"],
                "status": t["status"],
                "hypothesis_id": t["hypothesis_id"],
                "headline": t["headline"],
            }
            for t in trials
        ],
    }


def _run_get(ctx: ResearchContext, a: TrialIn, who: str) -> dict[str, Any]:
    t = Ledger(ctx.conn).get(a.trial_id)
    return {
        k: t[k]
        for k in (
            "trial_id",
            "family",
            "kind",
            "scope",
            "status",
            "hypothesis_id",
            "dataset",
            "snapshot",
            "spec_hash",
            "code_version",
            "seed",
            "period_start",
            "period_end",
            "headline",
            "error",
        )
    }


def _report(ctx: ResearchContext, a: HypothesisIn, who: str) -> dict[str, Any]:
    return {"report_markdown": render_report(ctx, a.hypothesis_id)}


def _status(ctx: ResearchContext, a: Empty, who: str) -> dict[str, Any]:
    ledger = Ledger(ctx.conn)
    pending = ctx.conn.execute(
        "SELECT COUNT(*) AS n FROM holdout_request WHERE status='pending'"
    ).fetchone()["n"]
    return {
        "datasets": ctx.store.list_datasets(),
        "hypotheses": len(_registry(ctx).list()),
        "unfinished_trials": [t["trial_id"] for t in ledger.stale()],
        "pending_holdout_requests": int(pending),
        "family_soft_cap": ctx.settings.family_soft_cap,
        "private_mode": ctx.settings.private,
        "sandbox": sandbox_status().as_dict(),
    }


def approve_holdout_request(
    ctx: ResearchContext, request_id: int, *, approve: bool = True
) -> dict[str, Any]:
    """Out-of-band approval by the user (CLI only; deliberately not a tool)."""
    row = ctx.conn.execute(
        "SELECT * FROM holdout_request WHERE request_id=?", (request_id,)
    ).fetchone()
    if row is None:
        raise KeyError(f"no holdout request {request_id}")
    if row["status"] != "pending":
        raise LifecycleError(f"holdout request {request_id} is already {row['status']}")
    ctx.conn.execute(
        "UPDATE holdout_request SET status=?, decided_at=? WHERE request_id=?",
        ("approved" if approve else "rejected", utc_now().isoformat(), request_id),
    )
    if not approve:
        return {"request_id": request_id, "status": "rejected"}
    spec = HypothesisRegistry(ctx.conn, ctx.store).get(row["hypothesis_id"]).spec
    with custom_signals(ctx, spec.experiment, spec.baseline):
        ho = evaluate_holdout(
            ctx,
            row["hypothesis_id"],
            user_confirmed=True,
            initiator=f"approved:{row['requested_by']}",
        )
    return {"request_id": request_id, "status": "approved", "holdout": ho.model_dump(mode="json")}


def build_registry() -> ToolRegistry:
    r = ToolRegistry()
    add = r.register
    add(
        Tool(
            "data_list",
            "List datasets with coverage, holdout boundary and known limitations. Free.",
            Empty,
            _data_list,
            "read",
        )
    )
    add(
        Tool(
            "data_card",
            "Full data card for a dataset: source, licence, biases, how knowledge times were set. Free.",
            DatasetIn,
            _data_card,
            "read",
        )
    )
    add(
        Tool(
            "hypothesis_validate",
            "Check a hypothesis spec without recording anything. Returns the problems that would block registration. Free.",
            SpecIn,
            _hyp_validate,
            "read",
        )
    )
    add(
        Tool(
            "hypothesis_draft",
            "Record a hypothesis as an editable draft. Nothing runs. Next: hypothesis_register after the user agrees.",
            SpecIn,
            _hyp_draft,
            "write-record",
        )
    )
    add(
        Tool(
            "hypothesis_register",
            "Freeze a draft: its metric, test and success criterion can never be edited afterwards. Requires confirm=true; obtain the user's agreement first.",
            RegisterIn,
            _hyp_register,
            "write-record",
        )
    )
    add(
        Tool(
            "hypothesis_list",
            "List hypotheses with status and verdict. Free.",
            Empty,
            _hyp_list,
            "read",
        )
    )
    add(
        Tool(
            "hypothesis_get",
            "One hypothesis with its spec, evaluation, holdout result and family trial count. Free.",
            HypothesisIn,
            _hyp_get,
            "read",
        )
    )
    add(
        Tool(
            "experiment_estimate_power",
            "Before spending a trial: the smallest effect the registered test could detect. Use it first; if the effect of interest is smaller, say that a true effect of that size would likely leave the test inconclusive, while a true effect at or above the minimum detectable one would likely be detected (it is not a forecast of the result). Does not run the strategy; it may run and record the baseline (not a counted trial).",
            HypothesisIn,
            _power,
            "write-record",
        )
    )
    add(
        Tool(
            "experiment_run_backtest",
            "Run a backtest spec on exploration data as a recorded trial in a family. Costs one trial if the spec is new in that family.",
            BacktestIn,
            _backtest,
            "spend-trial",
            "job",
        )
    )
    add(
        Tool(
            "experiment_run_variant",
            "Run a variant of a registered hypothesis. Each distinct variant is a counted trial that raises the bar for the whole family. Past the soft cap it returns needs_confirmation.",
            VariantIn,
            _variant,
            "spend-trial",
            "job",
        )
    )
    add(
        Tool(
            "hypothesis_evaluate",
            "Run the registered primary test on exploration data, adjusted for the family's trial count, with power and the robustness plan. One-shot per hypothesis. Returns the computed verdict; report it in those exact words.",
            HypothesisIn,
            _evaluate,
            "spend-trial",
            "job",
        )
    )
    add(
        Tool(
            "forecast_live",
            "Forecast what comes after the last observation with the frozen model of a forecast hypothesis that has an exploration verdict (any verdict): probabilities, quantiles and price levels, or volatility, per instrument. Fits on all data, the holdout range included, and records that exposure for the hypothesis's family (ADR 0010). Scores nothing and cannot forecast a past date. Not a counted trial.",
            HypothesisIn,
            _forecast_live,
            "write-record",
        )
    )
    add(
        Tool(
            "forecast_track_record",
            "How a forecast hypothesis's live forecasts did once their outcomes became known, for range (quantile) and volatility forecasts: matured and pending forecasts; for ranges, coverage of the forecast ranges and outcomes beyond the outermost quantiles; for volatility, realised over forecast variance (1 = right size) and coverage of the implied one-standard-deviation and 90% bands. Each with an independent (non-overlapping) subset and its intervals. Reads data; spends no trial. Free.",
            HypothesisIn,
            _track_record,
            "read",
        )
    )
    add(
        Tool(
            "holdout_request",
            "File a request for the one-shot holdout evaluation. Never executes it: the user must approve in the quantlab CLI. Only sensible for a promising hypothesis.",
            HypothesisIn,
            _holdout_request,
            "spend-holdout",
        )
    )
    add(
        Tool(
            "family_summary",
            "Trial count, soft cap, holdout use and headline results for a family. Real and synthetic trials are counted apart: set synthetic=true for a family on synthetic data. Show the count whenever you report a result. Free.",
            FamilyIn,
            _family,
            "read",
        )
    )
    add(
        Tool(
            "run_get",
            "The ledger record of one run: spec hash, snapshot, code version, seed, status, headline. Free.",
            TrialIn,
            _run_get,
            "read",
        )
    )
    add(
        Tool(
            "report_render",
            "Render the fixed-section Markdown report for a hypothesis. Free.",
            HypothesisIn,
            _report,
            "read",
        )
    )
    add(
        Tool(
            "system_status",
            "Datasets, hypotheses, unfinished runs, pending holdout requests, settings. Free.",
            Empty,
            _status,
            "read",
        )
    )
    add(
        Tool(
            "experiment_run_forecast_eval",
            "Walk-forward evaluation of forecasting models against a baseline benchmark on exploration "
            "data, with proper scoring rules, Diebold-Mariano and the model confidence set. Costs one "
            "trial if the spec is new in that family. Never report a model's skill without the benchmark.",
            ForecastIn,
            _forecast,
            "spend-trial",
            "job",
        )
    )
    add(
        Tool(
            "model_list",
            "Forecasting models that can be named in a forecast spec, with targets and which are baselines. Free.",
            Empty,
            _models,
            "read",
        )
    )
    knowledge_tools.register(r)
    sandbox_tools.register(r)
    simulation_tools.register(r)
    return r
