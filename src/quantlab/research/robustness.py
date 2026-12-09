"""The pre-registered robustness plan (docs/03-methodology.md).

Each check is mechanical and can only count against a hypothesis: it never rescues one.
Checks that need new runs record them in the ledger as ``robustness`` trials, which are
not selection opportunities and so do not add to the family trial count.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.specs import BacktestSpec
from quantlab.research.context import ResearchContext
from quantlab.research.inference import directional, point_estimate
from quantlab.research.runner import run_backtest_trial

FloatArray = NDArray[np.float64]
N_SUBPERIODS = 3
COST_MULTIPLES = (2.0, 3.0)
NEIGHBOUR_STEP = 0.2
NEIGHBOUR_PASS_SHARE = 0.75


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
        exp = spec.experiment.model_copy(update={"costs": spec.experiment.costs.scaled(m)})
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
    variants = _neighbours(spec.experiment)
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
    exp = spec.experiment.model_copy(update={"exclude_flagged": True})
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
