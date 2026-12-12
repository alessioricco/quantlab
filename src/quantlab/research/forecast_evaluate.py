# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The lifecycle of a FORECAST hypothesis: the twin of ``research.evaluate`` for
``kind: forecast`` (docs/03-methodology.md). ``research.evaluate`` dispatches here, so
callers use ``evaluate``, ``evaluate_holdout``, ``estimate_power`` and ``run_variant``
for both kinds and get the same ``Evaluation`` / ``HoldoutEvaluation`` records back.

Claim, metric, test and interval
--------------------------------
The claim is "the named model's mean loss on the named score is lower than the
benchmark's". The primary metric is the skill ``1 - mean loss(model) / mean
loss(benchmark)``; the p-value comes from the registered test of the loss differential
and the confidence interval from a ratio bootstrap. Both are defined, with their
sources and with the caveat that they can disagree at the margin, in
``research.inference``.

How trials are counted (the multiple-testing adjustment)
--------------------------------------------------------
The adjustment is the same as for strategies (Bonferroni or Sidak on the primary
p-value, per the spec), but the number it uses is NOT the number of distinct specs.
One forecast spec walks several models forward against its benchmark, so a spec with K
non-benchmark models offers K ways to pick a winner while being a single row in the
ledger. Counting it once would let a user compare ten models in one exploratory run,
register the best, and pay for one trial. The rule implemented here:

    trial count = sum, over the family's distinct counted specs on exploration data
                  (ledger kinds ``forecast``, ``backtest``, ``adhoc``; failed and
                  cancelled attempts included), of the number of non-benchmark models
                  the spec contained, read from the spec JSON stored in the ledger.

A counted spec that is not a forecast spec, or a forecast spec with only its benchmark,
counts as one, so the sum is never below the family trial count of
docs/adr/0003-trial-counting.md. The registered hypothesis itself must contain exactly
the benchmark and the candidate (``HypothesisSpec.problems``), so its own evaluation
adds one. ``baseline`` and ``robustness`` rows are recorded but not counted, as for
strategies. ``Evaluation.n_trials`` is this sum and ``Evaluation.n_trial_specs`` the
number of distinct specs behind it.

The sum is conservative in one respect and blind in another. Conservative: a model that
appears in two specs is counted twice. Blind: a spec scored with several scoring rules
also offers a choice of score, which is not counted; the registered score is fixed
before the evaluation, but a user who explores first and registers afterwards has seen
every score. The report says how the count was made.

``trial_count: effective`` uses the average correlation of the loss differentials
(benchmark minus model, on the registered score) of the family's candidates that share
the evaluation sample; candidates that cannot be compared (another score, another
sample, a failed run) are added back at full weight, so the effective number is never
below one per unmatched opportunity.

Power
-----
The minimum detectable effect uses the Newey-West standard error of the mean loss
differential divided by the benchmark's mean loss (skill units) in the same one-sided
normal formula as strategies. ``estimate_forecast_power`` must not run the candidate:
seeing its losses before the claim is frozen would be a look at the result. What sets
the standard error is how much the benchmark-minus-candidate differential varies, and
two forecasts of the same target share most of their loss (both are poor on volatile
days), so the differential varies far less than either loss series.

The estimate therefore walks forward *reference pairs* (ADR 0012): the benchmark and
two fixed stand-in models for the same target, the first two names in
``POWER_REFERENCES[target]`` that are neither the candidate nor the benchmark, with
default parameters. The spread of each benchmark-minus-stand-in differential stands in
for the candidate's, and the larger is used: one stand-in may sit closer to the
benchmark than the candidate does, which would understate the minimum detectable
effect (EWMA for HAR at a 20-bar volatility horizon did, by 0.4 times). The run is
recorded as an uncounted ``baseline`` row; only the spreads are used and nothing about
how the stand-ins scored is returned. Without a stand-in (or with fewer than
``MIN_REFERENCE_OBS`` paired losses) it falls back to the earlier proxy, the dispersion
of the benchmark's own loss series, which overstates the minimum detectable effect of
quantile forecasts about nine times (on 1-day BTC and on GARCH worlds). Both figures
are returned. The slow calibration test
(``tests/stats_slow/test_calibration_forecast_power.py``) checks that the estimate is
between 0.67 and 2.5 times the measured one on GARCH worlds at 1 to 20 bars, and never
further from it than the old proxy.

Costs
-----
A forecast comparison has no trading costs, so ``net_of_costs`` is true for the verdict
rules. A supported forecast hypothesis is evidence of statistical skill, not of economic
value: turning a better forecast into money has costs this evaluation does not model.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.domain.errors import LifecycleError
from quantlab.domain.forecast import ForecastSpec, ModelRef
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.specs import Period
from quantlab.domain.timeutil import from_us, parse_utc
from quantlab.domain.verdicts import Verdict
from quantlab.engines.forecast.driver import ForecastResult
from quantlab.engines.stats import multiple
from quantlab.engines.stats.types import StatsInputError
from quantlab.research import live, lockbox, robustness
from quantlab.research.context import ResearchContext
from quantlab.research.evaluate import (
    Evaluation,
    HoldoutEvaluation,
    SoftCapReached,
    adjust_p,
    adjusted_alpha,
)
from quantlab.research.forecast_runner import (
    ForecastTrialRun,
    load_forecast_result,
    run_forecast_trial,
)
from quantlab.research.hypotheses import Hypothesis, HypothesisRegistry
from quantlab.research.inference import (
    PrimaryResult,
    forecast_loss_se,
    forecast_primary_test,
    minimum_detectable_effect,
    paired_losses,
)
from quantlab.research.ledger import Ledger
from quantlab.research.verdict import (
    ExplorationFacts,
    HoldoutFacts,
    exploration_verdict,
    final_verdict,
)

FloatArray = NDArray[np.float64]

#: Stand-in models for the advance power estimate, per target, in order of preference
#: (ADR 0012). Each is a competent forecaster of the target; the first
#: ``N_POWER_REFERENCES`` that are neither the candidate nor the benchmark are used.
POWER_REFERENCES: dict[str, tuple[str, ...]] = {
    # har last: an unconstrained regression can forecast near-zero variance on short
    # training windows, and its QLIKE losses then blow up the spread (ADR 0012).
    "realised_variance": ("ewma", "garch11", "ar1", "historical_mean", "har"),
    "return_quantiles": ("gaussian_ewma", "gaussian_garch", "fhs_ewma", "historical_quantiles"),
    "return": ("historical_mean", "ar1", "zero"),
    "direction": ("climatology",),
}
N_POWER_REFERENCES = 2
MIN_REFERENCE_OBS = 30

TRIAL_COUNT_RULE = (
    "sum over the family's distinct counted specs of the non-benchmark models each contained "
    "(one forecast spec with K candidate models is K ways to pick a winner)"
)
STATISTICAL_SKILL_LABEL = (
    "forecast comparison: statistical skill on the registered score, not economic value "
    "(no trading costs are involved)"
)


def _names(spec: HypothesisSpec) -> tuple[str, str]:
    if spec.model is None or spec.score is None:  # the spec validator guarantees both
        raise LifecycleError("a forecast hypothesis must name a model and a score")
    return spec.model, spec.score


def _synthetic(ctx: ResearchContext, spec: ForecastSpec) -> bool:
    return ctx.store.card(spec.dataset, spec.snapshot).synthetic


def selection_count(ctx: ResearchContext, family: str, *, synthetic: bool) -> tuple[int, int]:
    """``(distinct counted specs, trial count used for the adjustment)``; see the module
    docstring for the rule."""
    return Ledger(ctx.conn).family_selection_opportunities(family, synthetic=synthetic)


def _losses(result: ForecastResult, model: str, score: str) -> tuple[FloatArray, FloatArray]:
    losses = result.losses[score]
    return paired_losses(losses[model], losses[result.benchmark])


def _family_differentials(
    ctx: ResearchContext, h: Hypothesis, score: str, n_obs: int
) -> FloatArray | None:
    """Loss differentials (benchmark - model) of every candidate in the family's counted
    forecast trials that was scored with ``score`` on a sample of the same length."""
    cols: list[FloatArray] = []
    for trial in Ledger(ctx.conn).family_trials(
        h.family, synthetic=_synthetic(ctx, h.spec.forecast)
    ):
        if trial["kind"] != "forecast":
            continue
        try:
            res = load_forecast_result(ctx, int(trial["trial_id"]))
        except (FileNotFoundError, KeyError):
            continue
        if score not in res.scores:
            continue
        for model in res.models:
            if model == res.benchmark:
                continue
            la, lb = _losses(res, model, score)
            d = lb - la
            if d.size == n_obs and float(d.std()) > 0:
                cols.append(d)
    return np.column_stack(cols) if len(cols) >= 2 else None


def _secondary(result: ForecastResult, spec: HypothesisSpec) -> dict[str, float]:
    """Mean losses of the model and the benchmark on the registered score, then the
    experiment's other scores named as secondary metrics."""
    model, score = _names(spec)
    out: dict[str, float] = {}
    for s in (score, *spec.secondary_metrics):
        if s not in result.scores:
            continue
        c = result.comparison(model, s)
        out[f"{s}.mean_loss.{model}"] = c.mean_loss
        out[f"{s}.mean_loss.{result.benchmark}"] = c.benchmark_loss
        if s != score:
            out[f"{s}.skill"] = c.skill
            out[f"{s}.dm_p_better"] = c.dm_p_better
    return out


def _supplementary(result: ForecastResult, spec: HypothesisSpec) -> dict[str, float]:
    model, score = _names(spec)
    c = result.comparison(model, score)
    out = {
        "loss_diff_mean": -c.loss_diff,  # benchmark - model; positive = the model is better
        "dm_stat_model_minus_benchmark": c.dm_stat,
        "dm_p_better": c.dm_p_better,
    }
    if math.isfinite(c.cw_stat):
        out["clark_west_stat"] = c.cw_stat
        out["clark_west_p"] = c.cw_p
    if model in result.oos_r2:
        out["oos_r2"] = result.oos_r2[model]
    return {k: v for k, v in out.items() if math.isfinite(v)}


def _labels(result: ForecastResult, spec: HypothesisSpec) -> list[str]:
    model, score = _names(spec)
    notes = [f"{model} on {score}: {n}" for n in result.comparison(model, score).notes]
    return [STATISTICAL_SKILL_LABEL, *result.labels, *notes]


def _robustness(
    ctx: ResearchContext,
    spec: HypothesisSpec,
    hypothesis_id: str,
    la: FloatArray,
    lb: FloatArray,
    initiator: str,
) -> list[robustness.RobustnessOutcome]:
    outcomes: list[robustness.RobustnessOutcome] = []
    for check in spec.robustness_plan:
        if check == "subperiods":
            outcomes.append(robustness.forecast_subperiods(la, lb))
        elif check == "refit_frequency":
            outcomes.append(robustness.refit_frequency(ctx, spec, hypothesis_id, initiator))
        elif check == "window":
            outcomes.append(robustness.window(ctx, spec, hypothesis_id, initiator))
    return outcomes


def run_forecast_variant(
    ctx: ResearchContext,
    h: Hypothesis,
    spec: ForecastSpec,
    *,
    initiator: str,
    confirm_over_cap: bool,
) -> ForecastTrialRun:
    """An exploratory forecast spec for a registered forecast hypothesis: a counted trial
    (every non-benchmark model in it is a selection opportunity). The soft cap is on the
    family's distinct specs, as for strategies."""
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    if spec.dataset != h.spec.experiment.dataset:
        raise LifecycleError("a variant must use the hypothesis's dataset")
    snapshot = spec.snapshot or ctx.store.latest_snapshot(spec.dataset)
    resolved = spec.model_copy(update={"snapshot": snapshot})
    ledger = Ledger(ctx.conn)
    is_new = (
        ledger.find_finished(
            resolved.spec_hash(), snapshot, "exploration", family=h.family, kind="forecast"
        )
        is None
    )
    count = ledger.family_trial_count(h.family, synthetic=_synthetic(ctx, resolved))
    if is_new and count >= ctx.settings.family_soft_cap and not confirm_over_cap:
        raise SoftCapReached(
            f"family '{h.family}' already has {count} distinct trials (soft cap {ctx.settings.family_soft_cap}). "
            "Each further variant raises the bar every result in the family must clear."
        )
    run = run_forecast_trial(
        ctx, resolved, family=h.family, hypothesis_id=h.hypothesis_id, initiator=initiator
    )
    registry.mark_exploring(h.hypothesis_id)
    return run


def evaluate_forecast(ctx: ResearchContext, h: Hypothesis, *, initiator: str) -> Evaluation:
    """The registered test of a forecast hypothesis on exploration data, adjusted for the
    family's selection opportunities, with power, the robustness plan and the verdict."""
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    spec, hypothesis_id = h.spec, h.hypothesis_id
    exp = spec.forecast
    model, score = _names(spec)
    run = run_forecast_trial(
        ctx, exp, family=h.family, hypothesis_id=hypothesis_id, initiator=initiator
    )
    registry.mark_exploring(hypothesis_id)
    result = run.result
    la, lb = _losses(result, model, score)
    card = ctx.store.card(exp.dataset, run.spec.snapshot)

    n_specs, n_sum = selection_count(ctx, h.family, synthetic=result.synthetic)
    n_raw = max(1, n_sum)
    fam = _family_differentials(ctx, h, score, int(la.size))
    n_eff: float | None = None
    if fam is not None:
        unmatched = max(0, n_raw - fam.shape[1])
        n_eff = float(multiple.effective_number_of_trials(fam)) + unmatched
    n_used = n_raw if spec.trial_count == "raw" or n_eff is None else max(1, math.ceil(n_eff))
    alpha_adj = adjusted_alpha(spec.significance, n_used, spec.multiple_testing)

    data_problem: str | None = None
    primary: PrimaryResult | None = None
    try:
        primary = forecast_primary_test(spec, la, lb, result.horizon, seed=exp.seed)
    except StatsInputError as exc:
        data_problem = f"the primary test could not be computed ({exc})"

    outcomes: list[robustness.RobustnessOutcome] = []
    if primary is not None:
        p_adj = adjust_p(primary.p_value, n_used, spec.multiple_testing)
        mde = minimum_detectable_effect(
            primary.se, alpha=alpha_adj, power=ctx.settings.target_power
        )
        rejects = p_adj <= spec.significance
        exceeds = primary.estimate >= spec.minimum_effect
        outcomes = _robustness(ctx, spec, hypothesis_id, la, lb, initiator)
    else:
        p_adj, mde, rejects, exceeds = 1.0, float("inf"), False, False

    decision = exploration_verdict(
        ExplorationFacts(
            rejects=rejects,
            exceeds_minimum=exceeds,
            power_adequate=spec.minimum_effect >= mde,
            net_of_costs=True,  # no trading costs in a forecast comparison (module docstring)
            robustness_failed=tuple(o.name for o in outcomes if not o.passed),
            data_problem=data_problem,
        )
    )
    verdict = decision.verdict
    if spec.published_claim and verdict is Verdict.NOT_SUPPORTED:
        verdict = Verdict.NOT_REPLICATED
    evaluation = Evaluation(
        hypothesis_id=hypothesis_id,
        kind="forecast",
        scope="exploration",
        trial_id=run.trial_id,
        baseline_trial_id=None,
        dataset=exp.dataset,
        snapshot=run.spec.snapshot or "",
        period_start=exp.period.start.isoformat(),
        period_end=exp.period.end.isoformat(),
        n_obs=int(la.size),
        periods_per_year=result.periods_per_year,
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
        n_trial_specs=n_specs,
        trial_count_rule=TRIAL_COUNT_RULE,
        n_trials_effective=n_eff,
        n_trials_used=n_used,
        significance=spec.significance,
        minimum_effect=spec.minimum_effect,
        minimum_detectable_effect=mde,
        power_adequate=spec.minimum_effect >= mde,
        rejects=rejects,
        exceeds_minimum=exceeds,
        robustness=[o.to_dict() for o in outcomes],
        secondary=_secondary(result, spec),
        supplementary=_supplementary(result, spec),
        labels=_labels(result, spec),
        limitations=card.limitations(),
        verdict=verdict,
        reasons=list(decision.reasons),
    )
    registry.record_evaluation(
        hypothesis_id, evaluation.model_dump(mode="json"), verdict, spec.experiment_hash()
    )
    return evaluation


def power_references(exp: Any, candidate: str) -> tuple[str, ...]:
    """The stand-in models for the advance power estimate: the first
    ``N_POWER_REFERENCES`` names in ``POWER_REFERENCES[exp.target]`` that the candidate
    and the benchmark do not use (possibly fewer, possibly none)."""
    by_key = {m.key: m for m in exp.models}
    taken = {candidate, exp.benchmark}
    for key in (candidate, exp.benchmark):
        if key in by_key:
            taken.add(by_key[key].name)
    free = [n for n in POWER_REFERENCES.get(exp.target, ()) if n not in taken]
    return tuple(free[:N_POWER_REFERENCES])


def estimate_forecast_power(
    ctx: ResearchContext, spec: HypothesisSpec, *, extra_trials: int, initiator: str
) -> dict[str, Any]:
    """Before spending a trial: the smallest skill the registered test could detect.

    The candidate model is never run. The benchmark and up to two fixed stand-in models
    are walked forward (one uncounted ``baseline`` row); for each stand-in, the
    Newey-West standard error of the benchmark-minus-stand-in mean loss differential,
    over the benchmark's mean loss, stands in for the standard error of the skill, and
    the larger (more cautious) is used (module docstring, ADR 0012). Returns that
    figure, the benchmark-only figure used before, and the stand-ins' names (empty if
    there were none and the benchmark-only figure is the estimate). How the stand-ins
    scored is not returned.
    """
    exp = spec.forecast
    model, score = _names(spec)
    bench = next(m for m in exp.models if m.key == exp.benchmark)
    refs = power_references(exp, model)
    models = (bench, *(ModelRef(name=n) for n in refs))
    run = run_forecast_trial(
        ctx,
        exp.model_copy(update={"models": models}),
        family=spec.family,
        kind="baseline",
        initiator=initiator,
    )
    losses = run.result.losses[score]
    series = losses[exp.benchmark]
    lb = series[np.isfinite(series)]
    mean = float(lb.mean()) if lb.size else float("nan")
    if not (math.isfinite(mean) and mean > 0.0):
        raise StatsInputError(
            "the benchmark's mean loss is not positive, so relative skill is undefined"
        )
    se_alone = forecast_loss_se(lb, exp.horizon) / mean
    used: list[str] = []
    pair_se: list[float] = []
    pair_n: list[int] = []
    for name in refs:
        ls, lbp = paired_losses(losses[name], series)
        if ls.size >= MIN_REFERENCE_OBS and float(lbp.mean()) > 0.0:
            pair_se.append(forecast_loss_se(lbp - ls, exp.horizon) / float(lbp.mean()))
            pair_n.append(int(lbp.size))
            used.append(name)
    se = max(pair_se) if pair_se else se_alone
    n_obs = min(pair_n) if pair_n else int(lb.size)
    _, n_sum = selection_count(ctx, spec.family, synthetic=run.result.synthetic)
    n = max(1, n_sum + extra_trials)
    alpha_adj = adjusted_alpha(spec.significance, n, spec.multiple_testing)
    target_power = ctx.settings.target_power
    mde = minimum_detectable_effect(se, alpha=alpha_adj, power=target_power)
    return {
        "minimum_detectable_effect": mde,
        "minimum_detectable_effect_benchmark_only": minimum_detectable_effect(
            se_alone, alpha=alpha_adj, power=target_power
        ),
        "power_references": used,
        "minimum_effect": spec.minimum_effect,
        "n_obs": float(n_obs),
        "family_trials_assumed": float(n),
        "adjusted_significance": alpha_adj,
        "likely_inconclusive": float(spec.minimum_effect < mde),
    }


def evaluate_forecast_holdout(
    ctx: ResearchContext, hypothesis_id: str, *, user_confirmed: bool, initiator: str
) -> HoldoutEvaluation:
    """Spend the one-shot holdout of a promising forecast hypothesis: the frozen spec,
    model and score on the lockbox period, with the unadjusted registered test. The
    models train on data before the holdout and are scored only inside it."""
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    token = lockbox.open_lockbox(ctx, hypothesis_id, user_confirmed=user_confirmed)
    h = registry.get(hypothesis_id)
    spec = h.spec
    exp = spec.forecast
    model, score = _names(spec)
    assert h.evaluation is not None
    explo = Evaluation.model_validate(h.evaluation)
    start = ctx.store.holdout_start(exp.dataset)
    last = parse_utc(ctx.store.card(exp.dataset, explo.snapshot).coverage["last"])
    period = Period(start=start, end=last + timedelta(seconds=1))
    # Same snapshot as exploration: the frozen configuration on data that existed then.
    frozen = exp.model_copy(update={"period": period, "snapshot": explo.snapshot})
    with lockbox.holdout_session(ctx, token) as scope:
        run = run_forecast_trial(
            ctx,
            frozen,
            family=h.family,
            hypothesis_id=hypothesis_id,
            initiator=initiator,
            scope=scope,
        )
        ctx.conn.execute(
            "UPDATE holdout_token SET trial_id=? WHERE token_id=?", (run.trial_id, token.token_id)
        )
    result = run.result
    la, lb = _losses(result, model, score)
    primary: PrimaryResult | None
    try:
        primary = forecast_primary_test(spec, la, lb, result.horizon, seed=exp.seed)
        mde = minimum_detectable_effect(
            primary.se, alpha=spec.significance, power=ctx.settings.target_power
        )
        facts = HoldoutFacts(
            same_sign=primary.estimate > 0,
            exceeds_minimum=primary.estimate >= spec.minimum_effect,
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
    exposure = lockbox.exposure(ctx, family=h.family, dataset=exp.dataset)
    if exposure["family"] > 1:
        reasons.append(
            f"{exposure['family']} hypotheses in family '{h.family}' have now used this holdout; "
            "its evidential value for the family is reduced"
        )
    live_note = live.exposure_note(ctx, hypothesis_id)
    if live_note is not None:
        reasons.append(live_note)
    out = HoldoutEvaluation(
        hypothesis_id=hypothesis_id,
        kind="forecast",
        trial_id=run.trial_id,
        baseline_trial_id=None,
        period_start=start.isoformat(),
        period_end=from_us(int(result.times[-1])).isoformat(),
        n_obs=int(la.size),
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
        secondary=_secondary(result, spec),
        verdict=verdict,
        reasons=reasons,
    )
    registry.record_holdout(hypothesis_id, out.model_dump(mode="json"), verdict)
    return out


def describe(spec: HypothesisSpec) -> dict[str, Any]:
    """The method of a forecast hypothesis in words, for section 3 of the report."""
    exp = spec.forecast
    model, score = _names(spec)
    scheme = exp.scheme
    window = (
        "expanding window"
        if scheme.window == "expanding"
        else f"rolling window of {scheme.rolling_size} bars"
    )
    return {
        "target": exp.target,
        "horizon": exp.horizon,
        "model": model,
        "benchmark": exp.benchmark,
        "models": [f"{m.key} ({m.name} {dict(m.params)})" for m in exp.models],
        "scheme": (
            f"walk-forward, {window}, at least {scheme.min_train} bars of history, refit every "
            f"{scheme.refit_every} decision time(s), gap {scheme.gap} bar(s) between the last "
            "training label and the fit"
        ),
        "score": score,
        "other_scores": [s for s in exp.scoring if s != score],
    }
