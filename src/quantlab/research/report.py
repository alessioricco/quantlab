"""Result reports with a fixed set of sections (docs/03-methodology.md), so that nothing
can be left out by eloquence. Every figure comes from a stored evaluation or run."""

from __future__ import annotations

from typing import Any

from quantlab.domain.hypothesis import METRIC_HELP
from quantlab.research import lockbox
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
        f"- Claim: {s.claim}",
        f"- Rationale: {s.rationale or 'none stated'}",
        f"- Source cards: {', '.join(s.source_cards) or 'none'}",
        f"- Primary metric: `{s.primary_metric}` ({METRIC_HELP[s.primary_metric]})",
        f"- Test: `{s.test}`, alternative `{s.alternative}`, significance {s.significance} after "
        f"{s.multiple_testing} adjustment ({s.trial_count} trial count)",
        f"- Minimum effect of practical interest: {s.minimum_effect} (annualised)",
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

    c = exp.costs
    out += [
        "## 3. Method",
        "",
        f"- Signal: `{exp.signal.name}` {dict(exp.signal.params)}, transform `{exp.signal.transform}`",
        f"- Portfolio: `{exp.portfolio.rule}`, gross exposure {exp.portfolio.gross_exposure}, rebalance every {exp.rebalance_every} bar(s)",
        f"- Execution: decisions executed {exp.execution.lag_bars} bar(s) later at the close",
        f"- Costs: commission {c.commission_bps} bps, half-spread {c.half_spread_bps} bps, impact coefficient "
        f"{c.impact_coeff}, borrow {c.borrow_bps_annual} bps/yr, financing {c.financing_bps_annual} bps/yr",
        "",
    ]

    out += ["## 4. Result (exploration)", ""]
    if e is None:
        out += ["Not evaluated yet.", ""]
    else:
        out += [
            f"- {s.primary_metric}: **{_f(e['estimate'])}** (95% CI {_f(e['ci_low'])} to {_f(e['ci_high'])}), annualised",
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
        if e["baseline_trial_id"] is not None:
            b = ledger.get(e["baseline_trial_id"])["headline"] or {}
            out += [
                f"- Baseline run T{e['baseline_trial_id']:06d}: net annual return {_f(b.get('net_ann_return'))}, Sharpe {_f(b.get('net_sharpe'))}"
            ]
        out += ["", "## 6. Robustness", ""]
        out += [
            f"- **{r['name']}**: {'passed' if r['passed'] else 'FAILED'}: {r['summary']}"
            for r in e["robustness"]
        ] or ["No checks in the plan."]
        out += [""]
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
    try:
        exposure = lockbox.exposure(ctx, family=h.family, dataset=exp.dataset)
        out += [
            f"- Holdout exposure: {exposure['family']} hypothesis(es) in this family and {exposure['dataset']} on this dataset have used the holdout."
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
