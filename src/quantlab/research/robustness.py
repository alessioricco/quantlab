# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The pre-registered robustness plan (docs/03-methodology.md).

Each check is mechanical and can only count against a hypothesis: it never rescues one.
Checks that need new runs record them in the ledger as ``robustness`` trials, which are
not selection opportunities and so do not add to the family trial count.

Forecast hypotheses have their own checks (strategy checks about costs and signal
parameters do not apply to a forecast comparison, and are rejected when the spec is
validated):

* ``subperiods``: the skill must be positive in at least two of three equal subperiods
  of the evaluation sample.
* ``refit_frequency``: the frozen spec is re-run with ``scheme.refit_every`` halved and
  doubled; the skill must stay positive in both. (With ``refit_every = 1`` there is no
  shorter interval, so only the doubled one is run.)
* ``window``: the frozen spec is re-run with the other training window. An expanding
  scheme is re-run as a rolling one of ``ROLLING_MULTIPLE x min_train`` bars (twice the
  minimum training history: long enough to fit, short enough to differ from expanding
  once the sample has grown past it); a rolling scheme is re-run as expanding. The
  skill must stay positive.

The re-runs are ledger rows of kind ``robustness`` (not counted).
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.domain.forecast import ForecastSpec
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.specs import BacktestSpec
from quantlab.research.context import ResearchContext
from quantlab.research.forecast_runner import run_forecast_trial
from quantlab.research.inference import (
    directional,
    forecast_skill,
    paired_losses,
    point_estimate,
)
from quantlab.research.runner import run_backtest_trial

FloatArray = NDArray[np.float64]
N_SUBPERIODS = 3
COST_MULTIPLES = (2.0, 3.0)
NEIGHBOUR_STEP = 0.2
NEIGHBOUR_PASS_SHARE = 0.75
ROLLING_MULTIPLE = 2  # rolling window of the `window` check, in units of scheme.min_train


@dataclass
class RobustnessOutcome:
    name: str
    passed: bool
    summary: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def subperiods(
    spec: HypothesisSpec, strat: FloatArray, base: FloatArray | None, ppy: float
) -> RobustnessOutcome:
    """The effect must not be confined to one subperiod: it needs the claimed sign in at
    least two of three equal subperiods."""
    edges = np.linspace(0, strat.size, N_SUBPERIODS + 1).astype(int)
    estimates = [
        point_estimate(spec, strat[a:b], None if base is None else base[a:b], ppy)
        for a, b in itertools.pairwise(edges)
    ]
    right = sum(directional(e, spec.alternative) > 0 for e in estimates)
    passed = right >= 2
    return RobustnessOutcome(
        "subperiods",
        passed,
        f"claimed sign in {right} of {N_SUBPERIODS} subperiods (estimates: "
        + ", ".join(f"{e:+.4f}" for e in estimates)
        + ")",
        {"estimates": estimates, "right_sign": right},
    )


def _variant_estimate(
    ctx: ResearchContext,
    spec: HypothesisSpec,
    hypothesis_id: str,
    experiment: BacktestSpec,
    baseline: BacktestSpec | None,
    initiator: str,
) -> tuple[float, int]:
    run = run_backtest_trial(
        ctx,
        experiment,
        family=spec.family,
        hypothesis_id=hypothesis_id,
        kind="robustness",
        initiator=initiator,
    )
    base = None
    if baseline is not None:
        base = run_backtest_trial(
            ctx,
            baseline,
            family=spec.family,
            hypothesis_id=hypothesis_id,
            kind="baseline",
            initiator=initiator,
        ).result.net
    return point_estimate(spec, run.result.net, base, run.result.periods_per_year), run.trial_id


def cost_stress(
    ctx: ResearchContext,
    spec: HypothesisSpec,
    hypothesis_id: str,
    base_estimate: float,
    initiator: str,
) -> RobustnessOutcome:
    """Re-run at multiples of the registered costs (strategy and baseline alike). The
    claimed sign must survive doubled costs. Reports the break-even cost multiple."""
    estimates = {1.0: base_estimate}
    trials: list[int] = []
    for m in COST_MULTIPLES:
        exp = spec.backtest.model_copy(update={"costs": spec.backtest.costs.scaled(m)})
        bl = (
            None
            if spec.baseline is None
            else spec.baseline.model_copy(update={"costs": spec.baseline.costs.scaled(m)})
        )
        estimates[m], tid = _variant_estimate(ctx, spec, hypothesis_id, exp, bl, initiator)
        trials.append(tid)
    passed = directional(estimates[2.0], spec.alternative) > 0
    ms = sorted(estimates)
    vals = [directional(estimates[m], spec.alternative) for m in ms]
    breakeven: float | None = None
    for (m0, v0), (m1, v1) in zip(
        zip(ms, vals, strict=True), zip(ms[1:], vals[1:], strict=True), strict=False
    ):
        if v0 > 0 >= v1:
            breakeven = m0 + (m1 - m0) * v0 / (v0 - v1)
            break
    if breakeven is None and vals[0] > 0 and vals[-1] > 0 and vals[0] > vals[-1]:
        breakeven = ms[0] + (ms[-1] - ms[0]) * vals[0] / (
            vals[0] - vals[-1]
        )  # linear extrapolation
    text = "; ".join(f"{m:g}x costs: {estimates[m]:+.4f}" for m in ms)
    text += (
        f"; break-even at about {breakeven:.1f}x costs"
        if breakeven is not None
        else "; no break-even found"
    )
    return RobustnessOutcome(
        "cost_stress",
        passed,
        text,
        {"estimates": estimates, "breakeven_multiple": breakeven, "trials": trials},
    )


def _neighbours(experiment: BacktestSpec) -> list[BacktestSpec]:
    out: list[BacktestSpec] = []
    for key, value in experiment.signal.params.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            continue
        step = max(1, round(abs(value) * NEIGHBOUR_STEP))
        for v in (value - step, value + step):
            if v >= 1:
                params = {**experiment.signal.params, key: v}
                signal = experiment.signal.model_copy(update={"params": params})
                out.append(experiment.model_copy(update={"signal": signal}))
    return out


def parameter_neighbourhood(
    ctx: ResearchContext, spec: HypothesisSpec, hypothesis_id: str, initiator: str
) -> RobustnessOutcome:
    """Nudge each integer signal parameter by about 20% either way. A real effect should
    not vanish next door: at least three quarters of the neighbours must keep the sign."""
    variants = _neighbours(spec.backtest)
    if not variants:
        return RobustnessOutcome(
            "parameter_neighbourhood", True, "the signal has no integer parameters to vary", {}
        )
    estimates: list[float] = []
    for v in variants:
        try:
            est, _ = _variant_estimate(ctx, spec, hypothesis_id, v, spec.baseline, initiator)
        except Exception:  # an invalid neighbour (e.g. fast >= slow) is skipped, not counted
            continue
        estimates.append(est)
    if not estimates:
        return RobustnessOutcome(
            "parameter_neighbourhood", True, "no valid neighbouring parameter sets", {}
        )
    share = float(np.mean([directional(e, spec.alternative) > 0 for e in estimates]))
    return RobustnessOutcome(
        "parameter_neighbourhood",
        share >= NEIGHBOUR_PASS_SHARE,
        f"{share:.0%} of {len(estimates)} neighbouring parameter sets keep the claimed sign "
        f"(estimates {min(estimates):+.4f} to {max(estimates):+.4f})",
        {"estimates": estimates, "share_right_sign": share},
    )


def exclude_flagged(
    ctx: ResearchContext, spec: HypothesisSpec, hypothesis_id: str, initiator: str
) -> RobustnessOutcome:
    """Recompute with observations flagged at ingest (suspect returns, stale prices) made
    ineligible. The claimed sign must survive."""
    exp = spec.backtest.model_copy(update={"exclude_flagged": True})
    bl = (
        None
        if spec.baseline is None
        else spec.baseline.model_copy(update={"exclude_flagged": True})
    )
    est, tid = _variant_estimate(ctx, spec, hypothesis_id, exp, bl, initiator)
    return RobustnessOutcome(
        "exclude_flagged",
        directional(est, spec.alternative) > 0,
        f"estimate with flagged observations excluded: {est:+.4f}",
        {"estimate": est, "trial": tid},
    )


# ------------------------------------------------------------------- forecast hypotheses


def forecast_subperiods(model_loss: FloatArray, benchmark_loss: FloatArray) -> RobustnessOutcome:
    """The skill must not be confined to one subperiod: it has to be positive in at least
    two of three equal subperiods of the evaluation sample. A subperiod in which the
    skill is undefined (no benchmark loss) does not count in favour."""
    edges = np.linspace(0, model_loss.size, N_SUBPERIODS + 1).astype(int)
    estimates: list[float] = []
    for a, b in itertools.pairwise(edges):
        try:
            estimates.append(forecast_skill(model_loss[a:b], benchmark_loss[a:b]))
        except ValueError:
            estimates.append(float("nan"))
    right = sum(e > 0 for e in estimates)
    return RobustnessOutcome(
        "subperiods",
        right >= 2,
        f"positive skill in {right} of {N_SUBPERIODS} subperiods (skill: "
        + ", ".join(f"{e:+.4f}" for e in estimates)
        + ")",
        {"estimates": estimates, "right_sign": right},
    )


def _forecast_variant_skill(
    ctx: ResearchContext,
    spec: HypothesisSpec,
    hypothesis_id: str,
    experiment: ForecastSpec,
    initiator: str,
) -> tuple[float, int]:
    run = run_forecast_trial(
        ctx,
        experiment,
        family=spec.family,
        hypothesis_id=hypothesis_id,
        kind="robustness",
        initiator=initiator,
    )
    assert spec.model is not None
    assert spec.score is not None
    losses = run.result.losses[spec.score]
    la, lb = paired_losses(losses[spec.model], losses[run.result.benchmark])
    return forecast_skill(la, lb), run.trial_id


def _sign_check(
    name: str,
    ctx: ResearchContext,
    spec: HypothesisSpec,
    hypothesis_id: str,
    variants: dict[str, ForecastSpec],
    initiator: str,
) -> RobustnessOutcome:
    estimates: dict[str, float] = {}
    trials: list[int] = []
    for label, variant in variants.items():
        estimates[label], tid = _forecast_variant_skill(
            ctx, spec, hypothesis_id, variant, initiator
        )
        trials.append(tid)
    passed = all(e > 0 for e in estimates.values())
    return RobustnessOutcome(
        name,
        passed,
        "; ".join(f"{label}: skill {e:+.4f}" for label, e in estimates.items()),
        {"estimates": estimates, "trials": trials},
    )


def refit_frequency(
    ctx: ResearchContext, spec: HypothesisSpec, hypothesis_id: str, initiator: str
) -> RobustnessOutcome:
    """Re-run with the refit interval halved and doubled. A forecasting edge that exists
    only at one refit schedule is a tuning artefact: the skill must stay positive."""
    exp = spec.forecast
    every = exp.scheme.refit_every
    variants: dict[str, ForecastSpec] = {}
    for candidate in (max(1, every // 2), every * 2):
        if candidate != every:
            scheme = exp.scheme.model_copy(update={"refit_every": candidate})
            variants[f"refit every {candidate}"] = exp.model_copy(update={"scheme": scheme})
    return _sign_check("refit_frequency", ctx, spec, hypothesis_id, variants, initiator)


def window(
    ctx: ResearchContext, spec: HypothesisSpec, hypothesis_id: str, initiator: str
) -> RobustnessOutcome:
    """Re-run with the other training window (expanding <-> rolling; see the module
    docstring for the rolling size). The skill must stay positive."""
    exp = spec.forecast
    if exp.scheme.window == "expanding":
        size = ROLLING_MULTIPLE * exp.scheme.min_train
        scheme = exp.scheme.model_copy(update={"window": "rolling", "rolling_size": size})
        label = f"rolling window of {size} bars"
    else:
        scheme = exp.scheme.model_copy(update={"window": "expanding", "rolling_size": None})
        label = "expanding window"
    variants = {label: exp.model_copy(update={"scheme": scheme})}
    return _sign_check("window", ctx, spec, hypothesis_id, variants, initiator)
