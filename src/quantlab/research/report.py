# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Result reports with a fixed set of sections (docs/03-methodology.md), so that nothing
can be left out by eloquence. Every figure comes from a stored evaluation or run.

Strategy and forecast hypotheses share the nine sections. For a forecast hypothesis
section 3 describes the target, horizon, models, walk-forward scheme and score; section
4 the skill with its interval, the test, raw and adjusted p-values, the trial count and
how it was counted, and the minimum detectable skill; section 5 the mean losses of the
model and the benchmark and the experiment's other scores."""

from __future__ import annotations

from typing import Any

from quantlab.domain.hypothesis import METRIC_HELP, HypothesisSpec
from quantlab.research import forecast_evaluate, live, lockbox
from quantlab.research.context import ResearchContext
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger

DISCLAIMER = (
    "This report is evidence about a hypothesis on past data under stated assumptions. "
    "It is not investment advice and not a prediction."
)


def _f(x: Any, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def render_report(ctx: ResearchContext, hypothesis_id: str) -> str:
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    h = registry.get(hypothesis_id)
    s, e, ho = h.spec, h.evaluation, h.holdout
    exp = s.experiment
    is_forecast = s.kind == "forecast"
    units = "skill, as a share of the benchmark's mean loss" if is_forecast else "annualised"
    ledger = Ledger(ctx.conn)
    out: list[str] = [
        f"# {hypothesis_id}: {s.title}",
        "",
        f"**Verdict: {h.verdict or 'none yet'}** (status: {h.status})",
        "",
        DISCLAIMER,
        "",
    ]

    out += [
        "## 1. Hypothesis as registered",
        "",
        f"- Family: `{h.family}`",
        *(
            ["- Kind: forecast hypothesis (statistical skill of one model against a benchmark)"]
            if is_forecast
            else []
        ),
        f"- Claim: {s.claim}",
        f"- Rationale: {s.rationale or 'none stated'}",
        f"- Source cards: {', '.join(s.source_cards) or 'none'}",
        f"- Primary metric: `{s.primary_metric}` ({METRIC_HELP[s.primary_metric]})",
        f"- Test: `{s.test}`, alternative `{s.alternative}`, significance {s.significance} after "
        f"{s.multiple_testing} adjustment ({s.trial_count} trial count)",
        f"- Minimum effect of practical interest: {s.minimum_effect} ({units})",
        f"- Baseline: {s.baseline_description}",
        f"- Kill criteria: {s.kill_criteria}",
        f"- Registered at: {h.registered_at or 'not registered'}; spec hash `{h.spec_hash[:16]}`",
        "",
    ]

    out += ["## 2. Data", ""]
    try:
        card = ctx.store.card(exp.dataset, e["snapshot"] if e else exp.snapshot)
        out += [
            f"- Dataset `{exp.dataset}`, snapshot `{e['snapshot'] if e else ctx.store.latest_snapshot(exp.dataset)}`",
            f"- Source: {card.source}; licence: {card.licence}",
            f"- Coverage: {card.coverage}",
            f"- Exploration period: {exp.period.start.date()} to {exp.period.end.date()}",
            f"- Holdout starts: {ctx.store.holdout_start(exp.dataset).date()} (set by policy)",
            "- Known limitations: " + ("; ".join(card.limitations()) or "none recorded"),
            "",
        ]
    except (KeyError, FileNotFoundError):
        out += [f"- Dataset `{exp.dataset}` is not in the store.", ""]

    out += ["## 3. Method", ""]
    if is_forecast:
        out += _forecast_method(h.spec)
    else:
        out += _strategy_method(h.spec)

    out += ["## 4. Result (exploration)", ""]
    if e is None:
        out += ["Not evaluated yet.", ""]
    elif is_forecast:
        out += _forecast_result(ctx, e)
    else:
        out += _strategy_result(ctx, s.primary_metric, e, ledger)
    if e is None:
        out += [
            "## 5. Secondary metrics and baseline",
            "",
            "Not evaluated yet.",
            "",
            "## 6. Robustness",
            "",
            "Not evaluated yet.",
            "",
        ]

    out += [
        "## 7. Lens reviews",
        "",
        "Not run: this report was produced without the language-model review step.",
        "",
    ]

    out += ["## 8. Verdict and what would change it", "", f"**{h.verdict or 'none yet'}**", ""]
    if e is not None:
        out += [f"- Exploration: {r}" for r in e["reasons"]]
    if ho is not None:
        out += [
            f"- Holdout ({ho['period_start'][:10]} to {ho['period_end'][:10]}, {ho['n_obs']} observations): estimate "
            f"{_f(ho['estimate'])} (95% CI {_f(ho['ci_low'])} to {_f(ho['ci_high'])}), p = {_f(ho['p_value'])} unadjusted; "
            f"run T{ho['trial_id']:06d}"
        ]
        out += [f"- Holdout: {r}" for r in ho["reasons"]]
        if ho["weak_confirmation"]:
            out += ["- Confirmation is weak: the holdout lacked power on its own."]
    elif e is not None and h.verdict == "promising":
        out += [
            "- The holdout has not been spent. A one-shot holdout evaluation would confirm or contradict this."
        ]
    if is_forecast:
        out += [
            "- This verdict is about statistical forecasting skill on the registered score. It is "
            "not a statement of economic value: no trading rule, cost or capacity is involved."
        ]
    try:
        exposure = lockbox.exposure(ctx, family=h.family, dataset=exp.dataset)
        out += [
            f"- Holdout exposure: {exposure['family']} hypothesis(es) in this family and {exposure['dataset']} on this dataset have used the holdout."
        ]
        note = live.exposure_note(ctx, h.hypothesis_id)
        if note is not None:
            out += [f"- Live forecasting: {note}."]
        n_live = len(live.list_live(ctx, h.hypothesis_id))
        if n_live:
            out += [
                f"- Live forecasts made: {n_live}. Their record once outcomes are known: "
                f"`quantlab hypothesis track-record {h.hypothesis_id}`."
            ]
    except Exception:  # pragma: no cover - reporting must not fail on accounting
        pass
    out += [""]

    out += ["## 9. Reproduction", ""]
    for t in reversed(ledger.list(hypothesis_id=hypothesis_id, limit=500)):
        out += [
            f"- T{t['trial_id']:06d} [{t['kind']}, {t['scope']}, {t['status']}] spec `{t['spec_hash'][:16]}` snapshot "
            f"`{t['snapshot']}` code `{t['code_version']}` seed {t['seed']}"
        ]
    return "\n".join(out) + "\n"


def _robustness_lines(e: dict[str, Any]) -> list[str]:
    lines = ["", "## 6. Robustness", ""]
    lines += [
        f"- **{r['name']}**: {'passed' if r['passed'] else 'FAILED'}: {r['summary']}"
        for r in e["robustness"]
    ] or ["No checks in the plan."]
    return [*lines, ""]


def _forecast_method(spec: HypothesisSpec) -> list[str]:
    d = forecast_evaluate.describe(spec)
    return [
        f"- Target: `{d['target']}` over a horizon of {d['horizon']} bar(s)",
        f"- Models: {'; '.join(d['models'])}",
        f"- Claim under test: `{d['model']}` has a lower mean loss than the benchmark `{d['benchmark']}`",
        f"- Scheme: {d['scheme']}",
        f"- Score: `{d['score']}` (registered); also scored, as secondary: "
        f"{', '.join(d['other_scores']) or 'none'}",
        "- Losses are cross-sectional means per period over the cells every model forecast; the test "
        "runs on those per-period series",
        f"- Test: `{spec.test}` on the loss differential (benchmark minus model), one-sided. The "
        "confidence interval of the skill is a stationary-bootstrap percentile interval of the ratio, "
        "resampling both loss series jointly; because the p-value and the interval come from "
        "different procedures they can disagree at the margin",
        "- Costs: none. A forecast comparison measures statistical skill, not economic value",
        "",
    ]


def _forecast_result(ctx: ResearchContext, e: dict[str, Any]) -> list[str]:
    out = [
        f"- {e['metric']}: **{_f(e['estimate'])}** (95% CI {_f(e['ci_low'])} to {_f(e['ci_high'])}), "
        "the share by which the model's mean loss is below the benchmark's",
        f"- Test `{e['method']}`: statistic {_f(e['statistic'], 3)}, raw p = {_f(e['p_value'])}, "
        f"adjusted p = {_f(e['p_adjusted'])} ({e['adjustment']}, {e['n_trials_used']} trials)",
        f"- Family trial count: {e['n_trials']} selection opportunities from "
        f"{_f(e.get('n_trial_specs'))} distinct spec(s); effective number: {_f(e['n_trials_effective'], 2)}",
        f"- How trials were counted: {e.get('trial_count_rule') or 'n/a'}",
        f"- Minimum detectable skill at {ctx.settings.target_power:.0%} power: {_f(e['minimum_detectable_effect'])} "
        f"(minimum effect of interest {e['minimum_effect']}; power {'adequate' if e['power_adequate'] else 'INADEQUATE'})",
        f"- Observations: {e['n_obs']} scored periods; run T{e['trial_id']:06d}",
    ]
    out += [f"- Label: {label}" for label in e["labels"]]
    out += ["", "## 5. Secondary metrics and baseline", ""]
    out += [f"- {k}: {_f(v, 6)}" for k, v in e["secondary"].items()]
    out += [
        f"- {k}: {_f(v, 6)} (supplementary, not used for the verdict)"
        for k, v in e["supplementary"].items()
    ]
    out += [
        "- The baseline is the experiment's benchmark model, walked forward in the same run "
        f"(T{e['trial_id']:06d}) on the same scored cells."
    ]
    return [*out, *_robustness_lines(e)]


def _attribution_lines(a: dict[str, Any] | None) -> list[str]:
    """Factor attribution, supplementary (``quantlab.research.attribution``)."""
    if not a:
        return []
    head = (
        f"- Factor attribution on `{a['dataset']}` (snapshot {str(a['snapshot'])[:12]}, read as "
        f"known just before its holdout, {a['read_as_of']}); supplementary, not used for the verdict"
    )
    if a.get("problem"):
        return [head, f"  - Not reported: {a['problem']}"]
    out = [
        head,
        f"  - {a['n_periods']} factor periods, {a['first_date']} to {a['last_date']}; "
        f"{a['strategy_bars_used']} of {a['strategy_bars_total']} strategy bars used "
        f"({a['coverage']:.0%})",
        f"  - Alpha: {_f(a['alpha_ann'])} a year (HAC t {_f(a['alpha_t_hac'], 2)}, "
        f"p = {_f(a['alpha_p_hac'])}, {a['hac_lags']} lags); R-squared {_f(a['r2'], 3)}",
    ]
    out += [
        f"  - Beta on {name}: {_f(beta, 3)} (HAC t {_f(a['beta_t_hac'][name], 2)})"
        for name, beta in a["betas"].items()
    ]
    out += [f"  - {label}" for label in a.get("labels", [])]
    return out


def _strategy_method(spec: HypothesisSpec) -> list[str]:
    exp = spec.backtest
    c = exp.costs
    return [
        f"- Signal: `{exp.signal.name}` {dict(exp.signal.params)}, transform `{exp.signal.transform}`",
        f"- Portfolio: `{exp.portfolio.rule}`, gross exposure {exp.portfolio.gross_exposure}, rebalance every {exp.rebalance_every} bar(s)",
        f"- Execution: decisions executed {exp.execution.lag_bars} bar(s) later at the close",
        f"- Costs: commission {c.commission_bps} bps, half-spread {c.half_spread_bps} bps, impact coefficient "
        f"{c.impact_coeff}, borrow {c.borrow_bps_annual} bps/yr, financing {c.financing_bps_annual} bps/yr",
        "",
    ]


def _strategy_result(
    ctx: ResearchContext, metric: str, e: dict[str, Any], ledger: Ledger
) -> list[str]:
    out = [
        f"- {metric}: **{_f(e['estimate'])}** (95% CI {_f(e['ci_low'])} to {_f(e['ci_high'])}), annualised",
        f"- Test `{e['method']}`: statistic {_f(e['statistic'], 3)}, raw p = {_f(e['p_value'])}, "
        f"adjusted p = {_f(e['p_adjusted'])} ({e['adjustment']}, {e['n_trials_used']} trials)",
        f"- Family trial count: {e['n_trials']} distinct; effective number: {_f(e['n_trials_effective'], 2)}",
        f"- Minimum detectable effect at {ctx.settings.target_power:.0%} power: {_f(e['minimum_detectable_effect'])} "
        f"(minimum effect of interest {e['minimum_effect']}; power {'adequate' if e['power_adequate'] else 'INADEQUATE'})",
        f"- Observations: {e['n_obs']} at {e['periods_per_year']:g} per year; run T{e['trial_id']:06d}",
    ]
    out += [f"- Label: {label}" for label in e["labels"]]
    out += ["", "## 5. Secondary metrics and baseline", ""]
    out += [f"- {k}: {_f(v)}" for k, v in e["secondary"].items()]
    out += [
        f"- {k}: {_f(v)} (supplementary, not used for the verdict)"
        for k, v in e["supplementary"].items()
    ]
    out += _attribution_lines(e.get("attribution"))
    if e["baseline_trial_id"] is not None:
        b = ledger.get(e["baseline_trial_id"])["headline"] or {}
        out += [
            f"- Baseline run T{e['baseline_trial_id']:06d}: net annual return {_f(b.get('net_ann_return'))}, Sharpe {_f(b.get('net_sharpe'))}"
        ]
    return [*out, *_robustness_lines(e)]
