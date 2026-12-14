# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Evaluating a hypothesis: exploration trials, the registered primary test with
multiple-testing adjustment, power, the robustness plan, and the one-shot holdout.

This module is the lifecycle from ``registered`` to a verdict (docs/03-methodology.md).
It runs without any language model.

Both kinds of hypothesis enter here. ``run_variant``, ``evaluate``, ``estimate_power``
and ``evaluate_holdout`` handle strategy hypotheses themselves and hand forecast
hypotheses (``kind: forecast``) to ``research.forecast_evaluate``, which documents the
forecast-specific choices (metric, tests, trial counting, power). The records returned
(:class:`Evaluation`, :class:`HoldoutEvaluation`) are the same for both kinds.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel

from quantlab.data.pit import EXPLORATION
from quantlab.domain.errors import LifecycleError, QuantlabError
from quantlab.domain.forecast import ForecastSpec
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.specs import BacktestSpec, Period
from quantlab.domain.timeutil import parse_utc
from quantlab.domain.verdicts import HypothesisStatus, Verdict
from quantlab.engines.backtest.engine import load_panel_for
from quantlab.engines.stats import hac, multiple, sharpe
from quantlab.engines.stats.types import StatsInputError
from quantlab.research import live, lockbox, robustness
from quantlab.research.attribution import factor_attribution
from quantlab.research.context import ResearchContext
from quantlab.research.hypotheses import Hypothesis, HypothesisRegistry
from quantlab.research.inference import (
    PrimaryResult,
    directional,
    minimum_detectable_effect,
    primary_test,
)
from quantlab.research.ledger import Ledger
from quantlab.research.runner import TrialRun, load_result, run_backtest_trial
from quantlab.research.verdict import (
    ExplorationFacts,
    HoldoutFacts,
    exploration_verdict,
    final_verdict,
)

if TYPE_CHECKING:
    from quantlab.research.forecast_runner import ForecastTrialRun


class SoftCapReached(QuantlabError):
    """The family has reached its soft cap of distinct trials: stop and discuss whether
    further variation is research or fishing. Pass ``confirm_over_cap=True`` to continue."""


class Evaluation(BaseModel):
    """The exploration evaluation, stored with the hypothesis and never rewritten.

    The same record serves both kinds. For a strategy hypothesis the estimate, interval,
    minimum effect and minimum detectable effect are annualised and ``n_trials`` is the
    family's distinct counted specs. For a forecast hypothesis they are in skill units
    and ``n_trials`` is the family's selection opportunities (``trial_count_rule`` says
    how they were counted; ``n_trial_specs`` is the number of distinct specs behind
    them). ``kind``, ``n_trial_specs`` and ``trial_count_rule`` have defaults so that
    evaluations stored before forecast hypotheses existed still load.
    """

    hypothesis_id: str
    kind: str = "strategy"
    scope: str
    trial_id: int
    baseline_trial_id: int | None
    dataset: str
    snapshot: str
    period_start: str
    period_end: str
    n_obs: int
    periods_per_year: float
    metric: str
    method: str
    estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    statistic: float
    p_value: float
    p_adjusted: float
    adjustment: str
    n_trials: int
    n_trial_specs: int | None = None
    trial_count_rule: str = ""
    n_trials_effective: float | None
    n_trials_used: int
    significance: float
    minimum_effect: float
    minimum_detectable_effect: float
    power_adequate: bool
    rejects: bool
    exceeds_minimum: bool
    robustness: list[dict[str, Any]]
    secondary: dict[str, float]
    supplementary: dict[str, float]
    labels: list[str]
    limitations: list[str]
    verdict: Verdict
    reasons: list[str]
    #: Factor attribution (``quantlab.research.attribution``), when the hypothesis asks
    #: for it. Supplementary: never used for the verdict. Absent in older evaluations.
    attribution: dict[str, Any] | None = None


class HoldoutEvaluation(BaseModel):
    hypothesis_id: str
    kind: str = "strategy"
    trial_id: int
    baseline_trial_id: int | None
    period_start: str
    period_end: str
    n_obs: int
    method: str
    estimate: float
    ci_low: float
    ci_high: float
    statistic: float
    p_value: float
    significance: float
    rejects: bool
    same_sign: bool
    exceeds_minimum: bool
    minimum_detectable_effect: float
    power_adequate: bool
    inside_exploration_ci: bool
    weak_confirmation: bool
    holdout_evaluations_in_family: int
    holdout_evaluations_on_dataset: int
    secondary: dict[str, float]
    verdict: Verdict
    reasons: list[str]


#: Correlations with the baseline at which a Sharpe-difference power check is also shown.
SHARPE_POWER_CORRELATIONS: tuple[float, ...] = (0.5, 0.8, 0.9)


def _registry(ctx: ResearchContext) -> HypothesisRegistry:
    return HypothesisRegistry(ctx.conn, ctx.store)


def _synthetic(ctx: ResearchContext, spec: BacktestSpec | ForecastSpec) -> bool:
    return ctx.store.card(spec.dataset, spec.snapshot).synthetic


def family_count(ctx: ResearchContext, h: Hypothesis) -> int:
    return Ledger(ctx.conn).family_trial_count(
        h.family, synthetic=_synthetic(ctx, h.spec.experiment)
    )


def run_variant(
    ctx: ResearchContext,
    hypothesis_id: str,
    spec: BacktestSpec | ForecastSpec,
    *,
    initiator: str = "user",
    confirm_over_cap: bool = False,
) -> TrialRun | ForecastTrialRun:
    """Run an exploratory variant for a registered hypothesis. It is a counted trial.

    The variant is a backtest spec for a strategy hypothesis and a forecast spec for a
    forecast hypothesis (where every non-benchmark model in it is counted as a selection
    opportunity when the hypothesis is evaluated)."""
    registry = _registry(ctx)
    h = registry.get(hypothesis_id)
    if h.status not in (HypothesisStatus.REGISTERED, HypothesisStatus.EXPLORING):
        raise LifecycleError(
            f"{hypothesis_id} is '{h.status}'; exploratory variants run between registration and evaluation "
            "(register the idea first; after evaluation, amend it as a new hypothesis)"
        )
    if h.spec.kind == "forecast":
        if not isinstance(spec, ForecastSpec):
            raise LifecycleError(
                f"{hypothesis_id} is a forecast hypothesis: its variants are forecast specs"
            )
        from quantlab.research import forecast_evaluate

        return forecast_evaluate.run_forecast_variant(
            ctx, h, spec, initiator=initiator, confirm_over_cap=confirm_over_cap
        )
    if not isinstance(spec, BacktestSpec):
        raise LifecycleError(
            f"{hypothesis_id} is a strategy hypothesis: its variants are backtest specs"
        )
    if spec.dataset != h.spec.experiment.dataset:
        raise LifecycleError("a variant must use the hypothesis's dataset")
    snapshot = spec.snapshot or ctx.store.latest_snapshot(spec.dataset)
    resolved = spec.model_copy(update={"snapshot": snapshot})
    ledger = Ledger(ctx.conn)
    is_new = (
        ledger.find_finished(
            resolved.spec_hash(), snapshot, "exploration", family=h.family, kind="backtest"
        )
        is None
    )
    count = family_count(ctx, h)
    if is_new and count >= ctx.settings.family_soft_cap and not confirm_over_cap:
        raise SoftCapReached(
            f"family '{h.family}' already has {count} distinct trials (soft cap {ctx.settings.family_soft_cap}). "
            "Each further variant raises the bar every result in the family must clear."
        )
    run = run_backtest_trial(
        ctx, resolved, family=h.family, hypothesis_id=hypothesis_id, initiator=initiator
    )
    registry.mark_exploring(hypothesis_id)
    return run


def adjust_p(p: float, n: int, method: str) -> float:
    return (
        multiple.bonferroni_adjust(p, n) if method == "bonferroni" else multiple.sidak_adjust(p, n)
    )


def adjusted_alpha(alpha: float, n: int, method: str) -> float:
    return alpha / n if method == "bonferroni" else 1.0 - (1.0 - alpha) ** (1.0 / n)


def _family_series(ctx: ResearchContext, h: Hypothesis, n_obs: int) -> np.ndarray | None:
    """Net return series of the family's distinct trials that share the evaluation sample."""
    cols = []
    for trial in Ledger(ctx.conn).family_trials(
        h.family, synthetic=_synthetic(ctx, h.spec.experiment)
    ):
        try:
            net = load_result(ctx, int(trial["trial_id"])).net
        except FileNotFoundError:
            continue
        if net.size == n_obs and float(net.std()) > 0:
            cols.append(net)
    return np.column_stack(cols) if len(cols) >= 2 else None


def _secondary(result_summary: dict[str, float], wanted: tuple[str, ...]) -> dict[str, float]:
    return {k: float(result_summary[k]) for k in wanted if k in result_summary}


def evaluate(ctx: ResearchContext, hypothesis_id: str, *, initiator: str = "user") -> Evaluation:
    """Compute the registered primary test on exploration data and the exploration verdict.

    Runs the frozen experiment and its baseline as recorded trials, adjusts the p-value
    for the family's trial count, estimates the minimum detectable effect, executes the
    robustness plan, and stores the result. One-shot: an evaluated hypothesis cannot be
    re-evaluated.
    """
    registry = _registry(ctx)
    h = registry.get(hypothesis_id)
    if h.status not in (HypothesisStatus.REGISTERED, HypothesisStatus.EXPLORING):
        raise LifecycleError(
            f"{hypothesis_id} is '{h.status}'; only a registered hypothesis can be evaluated"
        )
    if h.spec.kind == "forecast":
        from quantlab.research import forecast_evaluate

        return forecast_evaluate.evaluate_forecast(ctx, h, initiator=initiator)
    spec = h.spec
    experiment = spec.backtest
    run = run_backtest_trial(
        ctx, experiment, family=h.family, hypothesis_id=hypothesis_id, initiator=initiator
    )
    registry.mark_exploring(hypothesis_id)
    base_run = None
    if spec.baseline is not None:
        base_run = run_backtest_trial(
            ctx,
            spec.baseline,
            family=h.family,
            hypothesis_id=hypothesis_id,
            kind="baseline",
            initiator=initiator,
        )
    strat = run.result.net
    base = None if base_run is None else base_run.result.net
    ppy = run.result.periods_per_year
    card = ctx.store.card(experiment.dataset, run.spec.snapshot)

    n_raw = max(1, family_count(ctx, h))
    fam = _family_series(ctx, h, strat.size)
    n_eff = float(multiple.effective_number_of_trials(fam)) if fam is not None else None
    n_used = n_raw if spec.trial_count == "raw" or n_eff is None else max(1, math.ceil(n_eff))
    alpha_adj = adjusted_alpha(spec.significance, n_used, spec.multiple_testing)

    data_problem: str | None = None
    primary: PrimaryResult | None = None
    try:
        primary = primary_test(spec, strat, base, ppy, seed=experiment.seed)
    except StatsInputError as exc:
        data_problem = f"the primary test could not be computed ({exc})"

    outcomes: list[robustness.RobustnessOutcome] = []
    supplementary: dict[str, float] = {}
    if primary is not None:
        p_adj = adjust_p(primary.p_value, n_used, spec.multiple_testing)
        mde = minimum_detectable_effect(
            primary.se, alpha=alpha_adj, power=ctx.settings.target_power
        )
        rejects = p_adj <= spec.significance
        exceeds = directional(primary.estimate, spec.alternative) >= spec.minimum_effect
        for check in spec.robustness_plan:
            if check == "subperiods":
                outcomes.append(robustness.subperiods(spec, strat, base, ppy))
            elif check == "cost_stress":
                outcomes.append(
                    robustness.cost_stress(ctx, spec, hypothesis_id, primary.estimate, initiator)
                )
            elif check == "parameter_neighbourhood":
                outcomes.append(
                    robustness.parameter_neighbourhood(ctx, spec, hypothesis_id, initiator)
                )
            elif check == "exclude_flagged":
                outcomes.append(robustness.exclude_flagged(ctx, spec, hypothesis_id, initiator))
        try:
            supplementary["probabilistic_sharpe"] = sharpe.probabilistic_sharpe_ratio(strat)
            if base is not None:
                # Attribution against the baseline: alpha and beta with HAC errors.
                ols = hac.hac_ols(strat, base)
                supplementary["alpha_vs_baseline_ann"] = float(ols.params[0]) * ppy
                supplementary["alpha_t_stat_hac"] = float(ols.tvalues[0])
                supplementary["beta_vs_baseline"] = float(ols.params[1])
            if fam is not None:
                per_period = fam.mean(axis=0) / fam.std(axis=0, ddof=1)
                supplementary["deflated_sharpe"] = sharpe.deflated_sharpe_from_trials(
                    strat, per_period
                )
                bench = base[:, None] if base is not None else 0.0
                rc = multiple.reality_check(fam - bench, seed=experiment.seed)
                supplementary["reality_check_p"] = rc.p_value
        except StatsInputError:
            pass
    else:
        p_adj, mde, rejects, exceeds = 1.0, float("inf"), False, False

    net_of_costs = not experiment.costs.is_zero and experiment.execution.lag_bars >= 1
    decision = exploration_verdict(
        ExplorationFacts(
            rejects=rejects,
            exceeds_minimum=exceeds,
            power_adequate=spec.minimum_effect >= mde,
            net_of_costs=net_of_costs,
            robustness_failed=tuple(o.name for o in outcomes if not o.passed),
            data_problem=data_problem,
        )
    )
    verdict = decision.verdict
    if spec.published_claim and verdict is Verdict.NOT_SUPPORTED:
        verdict = Verdict.NOT_REPLICATED
    summary = run.result.summary()
    attributed = None
    if spec.attribution is not None:
        # Computed after the verdict's inputs and passed to nothing that decides it.
        attributed = factor_attribution(ctx, spec.attribution, run.result.times, strat).as_dict()
    evaluation = Evaluation(
        hypothesis_id=hypothesis_id,
        scope="exploration",
        trial_id=run.trial_id,
        baseline_trial_id=None if base_run is None else base_run.trial_id,
        dataset=experiment.dataset,
        snapshot=run.spec.snapshot or "",
        period_start=experiment.period.start.isoformat(),
        period_end=experiment.period.end.isoformat(),
        n_obs=int(strat.size),
        periods_per_year=ppy,
        metric=spec.primary_metric,
        method=primary.method if primary else "n/a",
        estimate=primary.estimate if primary else float("nan"),
        ci_low=primary.ci_low if primary else float("nan"),
        ci_high=primary.ci_high if primary else float("nan"),
        confidence=0.95,
        statistic=primary.statistic if primary else float("nan"),
        p_value=primary.p_value if primary else 1.0,
        p_adjusted=p_adj,
        adjustment=spec.multiple_testing,
        n_trials=n_raw,
        n_trials_effective=n_eff,
        n_trials_used=n_used,
        significance=spec.significance,
        minimum_effect=spec.minimum_effect,
        minimum_detectable_effect=mde,
        power_adequate=spec.minimum_effect >= mde,
        rejects=rejects,
        exceeds_minimum=exceeds,
        robustness=[o.to_dict() for o in outcomes],
        secondary=_secondary(summary, spec.secondary_metrics),
        supplementary=supplementary,
        labels=run.result.labels,
        limitations=card.limitations(),
        verdict=verdict,
        reasons=list(decision.reasons),
        attribution=attributed,
    )
    registry.record_evaluation(
        hypothesis_id, evaluation.model_dump(mode="json"), verdict, spec.experiment_hash()
    )
    return evaluation


def estimate_power(
    ctx: ResearchContext, spec: HypothesisSpec, *, extra_trials: int = 0, initiator: str = "user"
) -> dict[str, Any]:
    """Before spending a trial: the smallest effect the registered test could detect.

    The strategy itself is never run here. For a Sharpe-ratio metric the standard error
    near zero depends only on the sample length, so only the number of bars is read. For
    metrics relative to a baseline, the baseline's volatility on exploration data stands
    in for the noise of the test statistic (the baseline is run and recorded as a
    baseline trial, which is not a counted trial). Returns the minimum detectable effect
    at the adjusted significance and whether the minimum effect of interest is below it.

    For a forecast hypothesis the candidate model is never run either: the benchmark
    and two stand-in models are, the figures are in skill units, and the result also
    names the stand-ins (``power_references``; see
    ``research.forecast_evaluate.estimate_forecast_power`` and ADR 0012).
    """
    if spec.kind == "forecast":
        from quantlab.research import forecast_evaluate

        return forecast_evaluate.estimate_forecast_power(
            ctx, spec, extra_trials=extra_trials, initiator=initiator
        )
    synthetic = _synthetic(ctx, spec.experiment)
    base_net = None
    if spec.baseline is None:
        panel = load_panel_for(ctx.store, spec.backtest, EXPLORATION)
        n_obs = panel.n_times - panel.first_index
        ppy = panel.periods_per_year
        se = math.sqrt(ppy / n_obs)  # standard error of an annualised Sharpe ratio near zero
    else:
        run = run_backtest_trial(
            ctx, spec.baseline, family=spec.family, kind="baseline", initiator=initiator
        )
        base_net = r = run.result.net
        n_obs, ppy = int(r.size), run.result.periods_per_year
        se = float(r.std(ddof=1)) / math.sqrt(n_obs) * ppy  # a difference of similar risk
    n = max(1, Ledger(ctx.conn).family_trial_count(spec.family, synthetic=synthetic) + extra_trials)
    alpha_adj = adjusted_alpha(spec.significance, n, spec.multiple_testing)
    extra: dict[str, Any] = {}
    if spec.primary_metric == "net_sharpe_difference":
        # The noise of a Sharpe difference depends on how closely the strategy tracks the
        # baseline, which cannot be known without running the strategy. Memmel (2003),
        # "Performance hypothesis testing with the Sharpe ratio", Finance Letters 1, 21-23
        # (IID normal returns): Var(SR_a - SR_b) = (2 - 2 rho + (SR_a^2 + SR_b^2
        # - 2 SR_a SR_b rho^2) / 2) / T per period, taken at SR_a = SR_b = the baseline's
        # (the null). The headline assumes rho = 0, the most cautious case; the others are
        # reported for the user to judge (ADR 0013).
        assert base_net is not None  # the metric requires a baseline
        sd = float(base_net.std(ddof=0))
        sr = float(base_net.mean()) / sd if sd > 0 else 0.0

        def _se(rho: float) -> float:
            return math.sqrt((2.0 - 2.0 * rho + sr**2 * (1.0 - rho**2)) / n_obs * ppy)

        se = _se(0.0)
        extra = {
            "assumed_correlation": 0.0,
            "baseline_sharpe_per_period": sr,
            "minimum_detectable_effect_by_correlation": {
                str(rho): minimum_detectable_effect(
                    _se(rho), alpha=alpha_adj, power=ctx.settings.target_power
                )
                for rho in SHARPE_POWER_CORRELATIONS
            },
        }
    mde = minimum_detectable_effect(se, alpha=alpha_adj, power=ctx.settings.target_power)
    return {
        "minimum_detectable_effect": mde,
        "minimum_effect": spec.minimum_effect,
        "n_obs": float(n_obs),
        "family_trials_assumed": float(n),
        "adjusted_significance": alpha_adj,
        "likely_inconclusive": float(spec.minimum_effect < mde),
        **extra,
    }


def evaluate_holdout(
    ctx: ResearchContext, hypothesis_id: str, *, user_confirmed: bool, initiator: str = "user"
) -> HoldoutEvaluation:
    """Spend the one-shot holdout evaluation for a promising hypothesis.

    Runs exactly the configuration frozen at the exploration evaluation on the lockbox
    period. The result is recorded whatever it is.
    """
    registry = _registry(ctx)
    if registry.get(hypothesis_id).spec.kind == "forecast":
        from quantlab.research import forecast_evaluate

        return forecast_evaluate.evaluate_forecast_holdout(
            ctx, hypothesis_id, user_confirmed=user_confirmed, initiator=initiator
        )
    token = lockbox.open_lockbox(ctx, hypothesis_id, user_confirmed=user_confirmed)
    h = registry.get(hypothesis_id)
    spec = h.spec
    experiment = spec.backtest
    assert h.evaluation is not None
    explo = Evaluation.model_validate(h.evaluation)
    dataset = experiment.dataset
    start = ctx.store.holdout_start(dataset)
    last = parse_utc(ctx.store.card(dataset, explo.snapshot).coverage["last"])
    period = Period(start=start, end=last + timedelta(seconds=1))
    # Same snapshot as exploration: the frozen configuration on data that existed then.
    exp = experiment.model_copy(update={"period": period, "snapshot": explo.snapshot})
    bl = (
        None
        if spec.baseline is None
        else spec.baseline.model_copy(update={"period": period, "snapshot": explo.snapshot})
    )
    with lockbox.holdout_session(ctx, token) as scope:
        run = run_backtest_trial(
            ctx, exp, family=h.family, hypothesis_id=hypothesis_id, initiator=initiator, scope=scope
        )
        ctx.conn.execute(
            "UPDATE holdout_token SET trial_id=? WHERE token_id=?", (run.trial_id, token.token_id)
        )
        base_run = None
        if bl is not None:
            base_run = run_backtest_trial(
                ctx,
                bl,
                family=h.family,
                hypothesis_id=hypothesis_id,
                kind="baseline",
                initiator=initiator,
                scope=scope,
            )
    strat = run.result.net
    base = None if base_run is None else base_run.result.net
    ppy = run.result.periods_per_year
    try:
        primary = primary_test(spec, strat, base, ppy, seed=experiment.seed)
        mde = minimum_detectable_effect(
            primary.se, alpha=spec.significance, power=ctx.settings.target_power
        )
        facts = HoldoutFacts(
            same_sign=directional(primary.estimate, spec.alternative) > 0,
            exceeds_minimum=directional(primary.estimate, spec.alternative) >= spec.minimum_effect,
            rejects=primary.p_value <= spec.significance,  # unadjusted: one pre-specified test
            power_adequate=spec.minimum_effect >= mde,
            inside_exploration_ci=explo.ci_low <= primary.estimate <= explo.ci_high,
        )
        decision = final_verdict(Verdict.PROMISING, facts, published_claim=spec.published_claim)
        verdict, reasons, weak = (
            decision.verdict,
            list(decision.reasons),
            decision.weak_confirmation,
        )
    except StatsInputError as exc:
        primary, mde = None, float("inf")
        facts = HoldoutFacts(False, False, False, False, False)
        verdict, reasons, weak = (
            Verdict.INCONCLUSIVE,
            [f"the holdout test could not be computed ({exc})"],
            False,
        )
    exposure = lockbox.exposure(ctx, family=h.family, dataset=dataset)
    if exposure["family"] > 1:
        reasons.append(
            f"{exposure['family']} hypotheses in family '{h.family}' have now used this holdout; "
            "its evidential value for the family is reduced"
        )
    live_note = live.exposure_note(ctx, hypothesis_id)
    if live_note is not None:
        reasons.append(live_note)
    result = HoldoutEvaluation(
        hypothesis_id=hypothesis_id,
        trial_id=run.trial_id,
        baseline_trial_id=None if base_run is None else base_run.trial_id,
        period_start=start.isoformat(),
        period_end=_last_time(run).isoformat(),
        n_obs=int(strat.size),
        method=primary.method if primary else "n/a",
        estimate=primary.estimate if primary else float("nan"),
        ci_low=primary.ci_low if primary else float("nan"),
        ci_high=primary.ci_high if primary else float("nan"),
        statistic=primary.statistic if primary else float("nan"),
        p_value=primary.p_value if primary else 1.0,
        significance=spec.significance,
        rejects=facts.rejects,
        same_sign=facts.same_sign,
        exceeds_minimum=facts.exceeds_minimum,
        minimum_detectable_effect=mde,
        power_adequate=facts.power_adequate,
        inside_exploration_ci=facts.inside_exploration_ci,
        weak_confirmation=weak,
        holdout_evaluations_in_family=exposure["family"],
        holdout_evaluations_on_dataset=exposure["dataset"],
        secondary=_secondary(run.result.summary(), spec.secondary_metrics),
        verdict=verdict,
        reasons=reasons,
    )
    registry.record_holdout(hypothesis_id, result.model_dump(mode="json"), verdict)
    return result


def _last_time(run: TrialRun) -> datetime:
    from quantlab.domain.timeutil import from_us

    return from_us(int(run.result.times[-1]))
