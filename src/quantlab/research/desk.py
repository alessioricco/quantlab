# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The research desk: a plain question about an asset's future, answered through the full
research workflow, with a report folder and an answer in plain words.

``quantlab ask "how likely is BTC to be above 100k in 30 days?"`` becomes:

1. **A question** (:class:`DeskQuestion`): an asset, a horizon in days and what is asked
   (the price distribution, which also answers "above X?" and "up or down?", or the
   volatility). Turning free text into this is done outside this module (by a language
   model or by simple rules, ``quantlab.agent.desk``); this module takes the structure.
2. **A hypothesis**, built from a fixed template per question kind (:data:`TEMPLATES`):
   a named candidate model against a simple benchmark, on the exploration period of the
   asset's dataset. A desk hypothesis is an ordinary hypothesis in its own family
   (``desk-<dataset>-<instrument>-<kind>``). An identical earlier one is reused, so asking
   the same question twice spends nothing the second time.
3. **Power, then the user's yes.** Registration freezes the claim and evaluation spends
   one counted trial; both happen only after ``confirm`` returns True for a proposal that
   shows the claim, the power estimate and the cost.
4. **Evaluation** on exploration data, giving the computed verdict.
5. **A live forecast** (docs/adr/0010-live-forecasts.md) from the model the evidence
   supports: the candidate when the verdict is *promising* or *supported*, otherwise the
   benchmark, and the answer says which and why.
6. **A report folder** with the question, the answer, the hypothesis report and the
   forecast, and an answer written by code from recorded figures only.

Every figure in the answer comes from the live forecast, the evaluation or the data card,
and the answer cites their IDs. Nothing here decides a verdict or invents a number.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from quantlab.clock import utc_now
from quantlab.domain.errors import LifecycleError, SpecError
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.timeutil import parse_utc
from quantlab.domain.verdicts import HypothesisStatus
from quantlab.research.context import ResearchContext
from quantlab.research.evaluate import estimate_power, evaluate
from quantlab.research.forecast_runner import load_forecast_result
from quantlab.research.hypotheses import Hypothesis, HypothesisRegistry
from quantlab.research.ledger import Ledger
from quantlab.research.live import LiveForecast, live_forecast
from quantlab.research.report import render_report

Kind = Literal["distribution", "volatility"]
TRUSTED_VERDICTS = ("promising", "supported")
STALE_AFTER = timedelta(days=4)


class DeskError(SpecError):
    """A question the desk cannot turn into an experiment, with the reason."""


@dataclass(frozen=True)
class DeskQuestion:
    """What is asked. ``asset`` is a name as the user wrote it (``BTC``, ``bitcoin``,
    ``SPY``); ``threshold`` is a price level the user asked about, if any."""

    text: str
    asset: str
    horizon_days: int
    kind: Kind = "distribution"
    threshold: float | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.horizon_days <= 366:
            raise DeskError("the horizon must be between 1 and 366 days")
        if self.threshold is not None and not self.threshold > 0:
            raise DeskError("a price threshold must be positive")
        if self.kind not in ("distribution", "volatility"):
            raise DeskError(f"unknown question kind '{self.kind}'")


@dataclass(frozen=True)
class Template:
    target: str
    benchmark: str
    candidate: str
    candidate_params: dict[str, Any]
    score: str
    minimum_effect: float
    describe_candidate: str
    describe_benchmark: str
    claim: str


#: The experiment each question kind runs. Choices are deliberately standard and few:
#: the desk answers questions, it does not search for the best model (that would be
#: many counted trials; use ``quantlab forecast`` for that).
TEMPLATES: dict[Kind, Template] = {
    "distribution": Template(
        target="return_quantiles",
        benchmark="historical_quantiles",
        candidate="fhs_ewma",
        candidate_params={},
        score="quantile_score",
        minimum_effect=0.01,
        describe_candidate=(
            "filtered historical simulation: past moves, rescaled to today's volatility"
        ),
        describe_benchmark="the historical distribution of past moves, as they came",
        claim=(
            "filtered historical simulation has a quantile score at least 1% lower than the "
            "historical distribution"
        ),
    ),
    "volatility": Template(
        target="realised_variance",
        benchmark="random_walk",
        # GARCH(1,1) since 2026-12-14 (ADR 0011 addendum): supported on three holdouts
        # at 5 bars (H-2026-0003, H-2026-0012, H-2026-0014); HAR's 30-day holdout was inconclusive.
        candidate="garch11",
        candidate_params={},
        score="qlike",
        minimum_effect=0.05,
        describe_candidate=(
            "GARCH(1,1): today's volatility from yesterday's move and yesterday's volatility, "
            "drifting back to its long-run level"
        ),
        describe_benchmark="last period's realised volatility, carried forward",
        claim="GARCH(1,1) has a QLIKE loss at least 5% lower than the random-walk forecast",
    ),
}

#: Common names for instruments, matched before the identifiers themselves.
ALIASES: dict[str, str] = {
    "bitcoin": "BTC",
    "btc": "BTC",
    "ether": "ETH",
    "ethereum": "ETH",
    "solana": "SOL",
    "s&p 500": "SPY",
    "s&p500": "SPY",
    "sp500": "SPY",
    "nasdaq": "QQQ",
    "nasdaq 100": "QQQ",
    "gold": "GLD",
}
_QUOTES = ("USDT", "USDC", "USD", "BUSD")


@dataclass
class Proposal:
    """What the user is asked to agree to before anything is registered or run."""

    hypothesis_id: str
    family: str
    claim: str
    dataset: str
    instrument: str
    horizon_bars: int
    minimum_effect: float
    minimum_detectable_effect: float
    likely_inconclusive: bool
    family_trials: int

    def text(self) -> str:
        lines = [
            f"To answer this, the desk will test hypothesis {self.hypothesis_id} "
            f"(family '{self.family}'):",
            f"  {self.claim}",
            f"  Data: {self.dataset}, exploration period only.",
            f"  The test can detect an improvement of {self.minimum_detectable_effect:.1%} or "
            f"more; the claim is {self.minimum_effect:.1%}.",
        ]
        if self.likely_inconclusive:
            lines.append(
                "  If the true improvement is about the size claimed, the test is likely to be "
                "inconclusive; an improvement of "
                f"{self.minimum_detectable_effect:.1%} or more would likely be detected. "
                "An inconclusive answer uses the simple benchmark."
            )
        lines.append(
            f"  Registering freezes the claim; evaluating it spends one counted trial in the "
            f"family ({self.family_trials} so far). The holdout is not touched by the test; "
            "the live forecast afterwards reads it and records that."
        )
        return "\n".join(lines)


@dataclass
class DeskAnswer:
    status: Literal["answered", "declined"]
    question: DeskQuestion
    dataset: str
    instrument: str
    horizon_bars: int
    hypothesis_id: str
    proposal: Proposal | None
    verdict: str | None = None
    model_used: str | None = None
    model_reason: str | None = None
    live: dict[str, Any] | None = None
    figures: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    folder: str | None = None
    answer: str = ""

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["question"] = asdict(self.question)
        return out


# ------------------------------------------------------------------ resolution


def _base(instrument: str) -> str:
    for q in _QUOTES:
        if instrument.endswith(q) and len(instrument) > len(q):
            return instrument[: -len(q)].rstrip("-")  # BTCUSDT and BTC-USD are both BTC
    return instrument


def resolve_asset(ctx: ResearchContext, asset: str) -> tuple[str, str]:
    """``(dataset, instrument)`` for a name such as ``BTC``, ``bitcoin`` or ``SPY``:
    an exact identifier first, then a crypto pair quoted in a dollar stablecoin. Only
    real (non-synthetic) datasets with bars are searched, unless the name is an exact
    identifier of a synthetic one. Raises :class:`DeskError` listing what exists."""
    want = ALIASES.get(asset.strip().lower(), asset.strip()).upper()
    exact: list[tuple[str, str]] = []
    based: list[tuple[str, str]] = []
    known: list[str] = []
    for ds in ctx.store.list_datasets():
        card = ctx.store.card(ds)
        names = ctx.store.instruments(ds)
        if not card.synthetic:
            known.extend(names)
        for name in names:
            if name.upper() == want:
                exact.append((ds, name))
            elif not card.synthetic and _base(name.upper()) == want:
                based.append((ds, name))
    if exact:
        return exact[0]
    if based:
        # Prefer the deepest-liquidity quote: USDT before USDC before USD.
        based.sort(key=lambda p: next(i for i, q in enumerate(_QUOTES) if p[1].endswith(q)))
        return based[0]
    sample = ", ".join(sorted(set(known))[:20]) or "none (ingest data first)"
    raise DeskError(f"no dataset has '{asset}'. Instruments available: {sample}")


def horizon_bars(ctx: ResearchContext, dataset: str, days: int) -> int:
    """Calendar days to bars: 30 days are 30 daily crypto bars, or 21 trading days."""
    ppy = ctx.store.card(dataset).periods_per_year
    return max(1, round(days * ppy / 365.0))


def _family(dataset: str, instrument: str, kind: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", f"desk-{dataset}-{instrument}-{kind}".lower())


def desk_spec(
    ctx: ResearchContext, q: DeskQuestion, dataset: str, instrument: str
) -> HypothesisSpec:
    """The hypothesis that answers a question, from the kind's template."""
    t = TEMPLATES[q.kind]
    card = ctx.store.card(dataset)
    h = horizon_bars(ctx, dataset, q.horizon_days)
    first = parse_utc(card.coverage["first"]).date()
    end = (ctx.store.holdout_start(dataset) - timedelta(days=1)).date()
    experiment: dict[str, Any] = {
        "kind": "forecast",
        "dataset": dataset,
        "instruments": [instrument],
        "period": {"start": first.isoformat(), "end": end.isoformat()},
        "target": t.target,
        "horizon": h,
        "benchmark": t.benchmark,
        "models": [
            {"name": t.benchmark},
            {"name": t.candidate, "params": t.candidate_params},
        ],
        "scheme": {"min_train": 500, "refit_every": 21},
    }
    if t.target == "return_quantiles":
        experiment["forecast_type"] = "quantile"
    return HypothesisSpec.model_validate(
        {
            "family": _family(dataset, instrument, q.kind),
            "kind": "forecast",
            "title": f"Desk: {instrument} {q.kind}, {h}-bar horizon",
            "claim": f"On {instrument}, at a {h}-bar horizon, {t.claim}.",
            "rationale": (
                "Asked through the research desk. Volatility clusters, so a forecast that "
                "tracks it should describe the coming period better than one that does not."
            ),
            "experiment": experiment,
            "model": t.candidate,
            "score": t.score,
            "baseline_description": t.describe_benchmark,
            "primary_metric": "forecast_skill",
            "test": "diebold_mariano",
            "minimum_effect": t.minimum_effect,
            "kill_criteria": "The skill interval includes zero, or the skill is confined to one subperiod.",
        }
    )


_STATUS_RANK = {
    HypothesisStatus.HOLDOUT_SPENT: 0,
    HypothesisStatus.EVALUATED: 1,
    HypothesisStatus.REGISTERED: 2,
    HypothesisStatus.EXPLORING: 2,
    HypothesisStatus.DRAFT: 3,
}


def find_existing(ctx: ResearchContext, spec: HypothesisSpec) -> Hypothesis | None:
    """An earlier hypothesis with the same family, experiment, model and score, the most
    advanced first (abandoned ones are ignored)."""
    want = spec.experiment_hash()
    same = [
        h
        for h in HypothesisRegistry(ctx.conn, ctx.store).list()
        if h.family == spec.family
        and h.status in _STATUS_RANK
        and h.spec.model == spec.model
        and h.spec.score == spec.score
        and h.spec.experiment_hash() == want
    ]
    same.sort(key=lambda h: (_STATUS_RANK[h.status], h.hypothesis_id))
    return same[0] if same else None


# ------------------------------------------------------------------ figures


def _round_price(x: float) -> float:
    if abs(x) >= 1000:
        return float(round(x))
    if abs(x) >= 1:
        return round(x, 2)
    return float(f"{x:.4g}")


def probability_below(r: float, quantiles: dict[str, float | None]) -> tuple[float, str]:
    """The forecast probability that the return ends below ``r``, by linear interpolation
    between forecast quantiles. Outside the outermost quantiles the forecast says only
    that it is below the lowest level (``"less_than"``) or above the highest
    (``"more_than"``), and the level is returned instead of an invented tail value."""
    pts = sorted((float(k), v) for k, v in quantiles.items() if v is not None)
    if len(pts) < 2:
        raise DeskError("the forecast has too few quantiles")
    levels = [p[0] for p in pts]
    values = [p[1] for p in pts]
    if r < values[0]:
        return levels[0], "less_than"
    if r > values[-1]:
        return levels[-1], "more_than"
    for i in range(len(values) - 1):
        lo, hi = values[i], values[i + 1]
        if lo <= r <= hi:
            frac = 0.5 if hi == lo else (r - lo) / (hi - lo)
            return levels[i] + frac * (levels[i + 1] - levels[i]), "exact"
    return levels[-1], "more_than"  # pragma: no cover - unreachable for sorted values


def _above(p_below: float, bound: str) -> tuple[float, str]:
    flip = {"less_than": "more_than", "more_than": "less_than", "exact": "exact"}
    return 1.0 - p_below, flip[bound]


def _say_p(p: float, bound: str) -> str:
    pct = f"{round(100 * p)}%"
    return {
        "exact": f"about {pct}",
        "less_than": f"less than {pct}",
        "more_than": f"more than {pct}",
    }[bound]


def _figures(
    ctx: ResearchContext, q: DeskQuestion, fc: LiveForecast, h: Hypothesis
) -> dict[str, Any]:
    f = next(iter(fc.forecasts.values()))
    out: dict[str, Any] = {"live_id": fc.live_id, "last_observation": fc.last_observation[:10]}
    ev = h.evaluation or {}
    out["skill"] = round(float(ev.get("estimate", float("nan"))), 3)
    out["skill_ci"] = [
        round(float(ev.get("ci_low", float("nan"))), 3),
        round(float(ev.get("ci_high", float("nan"))), 3),
    ]
    out["evaluation_trial"] = ev.get("trial_id")
    if fc.target == "realised_variance":
        vol = f.get("annualised_volatility")
        out["annualised_volatility"] = None if vol is None else round(vol, 3)
        var = f.get("variance")
        out["horizon_move"] = None if var is None else round(var**0.5, 3)
        return out
    close = f["last_close"]
    qs: dict[str, float | None] = f["quantiles"]
    out["last_close"] = _round_price(close)
    if "0.1" in qs and "0.9" in qs and qs["0.1"] is not None and qs["0.9"] is not None:
        lo_r, hi_r = qs["0.1"], qs["0.9"]
        out["range_level"] = 0.8
    else:
        keys = sorted(qs, key=float)
        lo_r, hi_r = qs[keys[0]], qs[keys[-1]]
        out["range_level"] = round(float(keys[-1]) - float(keys[0]), 2)
    if lo_r is None or hi_r is None:
        raise DeskError("the model produced no forecast for this instrument")
    med_key = min(qs, key=lambda k: abs(float(k) - 0.5))
    med_r = qs[med_key]
    out["range_returns"] = [round(lo_r, 3), round(hi_r, 3)]
    out["range_prices"] = [_round_price(close * (1 + lo_r)), _round_price(close * (1 + hi_r))]
    if med_r is not None:
        out["median_return"] = round(med_r, 3)
        out["median_price"] = _round_price(close * (1 + med_r))
    p_up, b_up = _above(*probability_below(0.0, qs))
    out["p_up"], out["p_up_bound"] = round(p_up, 2), b_up
    if q.threshold is not None:
        p_above, bound = _above(*probability_below(q.threshold / close - 1.0, qs))
        out["threshold"] = q.threshold
        out["p_above"], out["p_above_bound"] = round(p_above, 2), bound
        out["p_below"] = round(1.0 - p_above, 2)
    trial = ev.get("trial_id")
    if trial is not None:
        cal = load_forecast_result(ctx, int(trial)).quantile_calibration.get(fc.model)
        if cal:
            out["test_interval_nominal"] = round(float(cal["interval_nominal"]), 2)
            out["test_interval_coverage"] = round(float(cal["interval_coverage"]), 3)
            out["test_interval_kupiec_p"] = round(float(cal["interval_kupiec_p"]), 3)
    return out


def _fmt_price(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.2f}" if abs(x) >= 1 else f"{x:.4g}"


def compose_answer(a: DeskAnswer) -> str:
    """The plain-words answer, written by code from the recorded figures only."""
    q, g = a.question, a.figures
    if a.status == "declined":
        return (
            f"Nothing was run. Answering needs hypothesis {a.hypothesis_id} to be registered and "
            "tested, and you declined. It is kept as a draft; ask again to reconsider."
        )
    assert a.live is not None
    lines = [
        f"**{a.instrument}, {q.horizon_days} days ahead** (the next {a.horizon_bars} daily bars "
        f"after {g['last_observation']})",
        "",
    ]
    if a.live["target"] == "realised_variance":
        if g.get("annualised_volatility") is None:
            lines.append("- The model gave no forecast for this instrument.")
        else:
            lines.append(f"- Expected volatility: {g['annualised_volatility']:.1%} a year.")
            lines.append(
                f"- A typical move over the {q.horizon_days} days (one standard deviation) is "
                f"about {g['horizon_move']:.1%}, up or down."
            )
    else:
        lo, hi = g["range_prices"]
        lr, hr = g["range_returns"]
        lines.append(
            f"- Last close {_fmt_price(g['last_close'])}. In {q.horizon_days} days the middle "
            f"{g['range_level']:.0%} of outcomes runs from {_fmt_price(lo)} to {_fmt_price(hi)} "
            f"({lr:+.1%} to {hr:+.1%})."
        )
        if "median_price" in g:
            lines.append(f"- Middle of the distribution: {_fmt_price(g['median_price'])}.")
        lines.append(f"- Chance it ends higher than now: {_say_p(g['p_up'], g['p_up_bound'])}.")
        if "threshold" in g:
            lines.append(
                f"- Chance it ends above {_fmt_price(g['threshold'])}: "
                f"{_say_p(g['p_above'], g['p_above_bound'])}."
            )
    t = TEMPLATES[q.kind]
    used = t.describe_candidate if a.model_used == t.candidate else t.describe_benchmark
    lines += ["", "**How much to trust this**", ""]
    lines.append(f"- Model: {used}. {a.model_reason}")
    skill = g.get("skill")
    skill_text = (
        f" The tested model's forecasts scored {abs(skill):.1%} "
        f"{'better' if skill >= 0 else 'worse'} than the simple one "
        f"(95% interval {g['skill_ci'][0]:.1%} to {g['skill_ci'][1]:.1%}, run "
        f"T{int(g['evaluation_trial']):06d})."
        if skill is not None and g.get("evaluation_trial") is not None and skill == skill
        else ""
    )
    lines.append(
        f'- Tested on past data as hypothesis {a.hypothesis_id}: verdict "{a.verdict}".{skill_text}'
    )
    if "test_interval_coverage" in g:
        nominal, cover = g["test_interval_nominal"], g["test_interval_coverage"]
        line = (
            f"- In that test, its {nominal:.0%} range contained the outcome {cover:.1%} of the "
            f"time (it should be {nominal:.0%})"
        )
        if a.horizon_bars > 1:
            line += (
                f"; outcomes {a.horizon_bars} bars ahead overlap, so this check is rough and "
                "cannot say whether the gap is real"
            )
        elif g.get("test_interval_kupiec_p", 1.0) < 0.05:
            line += (
                f"; the gap is statistically clear, so treat the range as too "
                f"{'narrow' if cover < nominal else 'wide'}"
            )
        lines.append(line + ".")
    lines += [f"- {n}" for n in a.notes]
    lines += [
        "",
        f"A research estimate from past data (live forecast L{a.live['live_id']}), not a "
        "prediction and not investment advice.",
    ]
    if a.folder:
        lines.append(f"Full report: {a.folder}/report.md")
    return "\n".join(lines)


# ------------------------------------------------------------------ the workflow


def _folder(ctx: ResearchContext, a: DeskAnswer) -> Path:
    stamp = utc_now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(
        r"[^a-z0-9]+", "-", f"{a.instrument}-{a.question.horizon_days}d-{a.question.kind}".lower()
    )
    tag = f"L{a.live['live_id']}" if a.live else a.hypothesis_id
    path = ctx.settings.home / "desk" / f"{stamp}-{slug}-{tag.lower()}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _write(ctx: ResearchContext, a: DeskAnswer) -> None:
    path = _folder(ctx, a)
    a.folder = str(path)
    a.answer = compose_answer(a)
    q = a.question
    (path / "question.md").write_text(
        f"# Question\n\n{q.text}\n\n## Read as\n\n- asset: {q.asset} -> {a.instrument} ({a.dataset})\n"
        f"- horizon: {q.horizon_days} days = {a.horizon_bars} bars\n- kind: {q.kind}\n"
        + (f"- price threshold: {q.threshold}\n" if q.threshold is not None else "")
    )
    (path / "answer.md").write_text(a.answer + "\n")
    report = render_report(ctx, a.hypothesis_id)
    if a.live is not None:
        report += (
            f"\n\n## Live forecast L{a.live['live_id']}\n\n"
            f"Model `{a.live['model']}` ({a.model_reason}), made at the last observation "
            f"{a.live['last_observation']} for the next {a.live['horizon']} bars of "
            f"`{a.live['dataset']}` (snapshot `{a.live['snapshot']}`).\n\n```json\n"
            + json.dumps(a.live["forecasts"], indent=2)
            + "\n```\n\n"
            + "\n".join(f"- {n}" for n in a.live["notes"])
            + "\n"
        )
    (path / "report.md").write_text(report)
    (path / "answer.json").write_text(json.dumps(a.as_dict(), indent=2, default=str) + "\n")


def ask(
    ctx: ResearchContext,
    q: DeskQuestion,
    *,
    confirm: Callable[[Proposal], bool],
    initiator: str = "desk",
    now: datetime | None = None,
) -> DeskAnswer:
    """Answer a question through the workflow described in the module docstring.
    ``confirm`` is asked once, before anything is registered or run, and only when no
    evaluated hypothesis for the question exists yet."""
    dataset, instrument = resolve_asset(ctx, q.asset)
    spec = desk_spec(ctx, q, dataset, instrument)
    hbars = spec.forecast.horizon
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    h = find_existing(ctx, spec)
    proposal: Proposal | None = None
    if h is None or h.status in (
        HypothesisStatus.DRAFT,
        HypothesisStatus.REGISTERED,
        HypothesisStatus.EXPLORING,
    ):
        hid = h.hypothesis_id if h is not None else registry.draft(spec)
        power = estimate_power(ctx, spec, initiator=initiator)
        proposal = Proposal(
            hypothesis_id=hid,
            family=spec.family,
            claim=spec.claim,
            dataset=dataset,
            instrument=instrument,
            horizon_bars=hbars,
            minimum_effect=spec.minimum_effect,
            minimum_detectable_effect=float(power["minimum_detectable_effect"]),
            likely_inconclusive=bool(power["likely_inconclusive"]),
            family_trials=Ledger(ctx.conn).family_trial_count(
                spec.family, synthetic=ctx.store.card(dataset).synthetic
            ),
        )
        current = registry.get(hid)
        if current.status is HypothesisStatus.DRAFT or not current.registered_at:
            if not confirm(proposal):
                out = DeskAnswer("declined", q, dataset, instrument, hbars, hid, proposal)
                out.answer = compose_answer(out)
                return out
            registry.register(hid, user_confirmed=True)
        evaluate(ctx, hid, initiator=initiator)
        h = registry.get(hid)
    if h.status not in (HypothesisStatus.EVALUATED, HypothesisStatus.HOLDOUT_SPENT):
        raise LifecycleError(f"{h.hypothesis_id} is '{h.status}' and cannot answer questions")
    verdict = str(
        (h.holdout or {}).get("verdict") or (h.evaluation or {}).get("verdict") or h.verdict
    )
    t = TEMPLATES[q.kind]
    if verdict in TRUSTED_VERDICTS:
        model, reason = t.candidate, f'It was tested and the verdict was "{verdict}".'
    else:
        model, reason = (
            t.benchmark,
            f'The better-sounding model was not shown to beat it (verdict "{verdict}"), so the '
            "answer uses the simple one.",
        )
    fc = live_forecast(ctx, h.hypothesis_id, initiator=initiator, model=model)
    notes: list[str] = []
    last = parse_utc(fc.last_observation)
    if (now or utc_now()) - last > STALE_AFTER:
        notes.append(
            f"The data ends on {fc.last_observation[:10]}; update it (`quantlab data fdata "
            f"--dataset-id {dataset}`, once FinancialData has synced) for a forecast from today."
        )
    notes += ctx.store.card(dataset).limitations()
    out = DeskAnswer(
        "answered",
        q,
        dataset,
        instrument,
        hbars,
        h.hypothesis_id,
        proposal,
        verdict=verdict,
        model_used=model,
        model_reason=reason,
        live=fc.as_dict(),
        notes=notes,
    )
    out.figures = _figures(ctx, q, fc, h)
    _write(ctx, out)
    return out


__all__ = [
    "TEMPLATES",
    "DeskAnswer",
    "DeskError",
    "DeskQuestion",
    "Proposal",
    "ask",
    "compose_answer",
    "desk_spec",
    "find_existing",
    "probability_below",
    "resolve_asset",
]
