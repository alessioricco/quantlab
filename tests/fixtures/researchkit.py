"""Shared builders for research-layer tests."""

from __future__ import annotations

from pathlib import Path

from quantlab.config import Settings
from quantlab.data.synthetic import worlds
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.specs import BacktestSpec, CostSpec, PortfolioSpec, SignalSpec
from quantlab.research.context import ResearchContext

COSTS = CostSpec(commission_bps=0.5, half_spread_bps=1.0)


def make_ctx(tmp_path: Path, **settings: object) -> ResearchContext:
    return ResearchContext.open(Settings(home=tmp_path / "home", **settings))  # type: ignore[arg-type]


def planted(
    ctx: ResearchContext,
    *,
    ic: float = 0.05,
    seed: int = 11,
    n_days: int = 1500,
    n_assets: int = 50,
    dataset_id: str = "syn_planted",
) -> str:
    worlds.planted_signal_world(
        seed=seed, ic=ic, n_days=n_days, n_assets=n_assets, dataset_id=dataset_id
    ).write(ctx.store)
    return dataset_id


def exploration_period(ctx: ResearchContext, dataset: str) -> dict[str, str]:
    boundary = ctx.store.holdout_start(dataset)
    return {"start": "2000-01-01", "end": boundary.date().isoformat()}


def experiment(
    ctx: ResearchContext, dataset: str, signal: SignalSpec | None = None, **kw: object
) -> BacktestSpec:
    base: dict[str, object] = {
        "dataset": dataset,
        "period": exploration_period(ctx, dataset),
        "signal": signal or SignalSpec(name="feature", params={"name": "signal"}),
        "portfolio": PortfolioSpec(rule="long_short_quantile"),
        "costs": COSTS,
    }
    base.update(kw)
    return BacktestSpec(**base)  # type: ignore[arg-type]


def baseline(ctx: ResearchContext, dataset: str) -> BacktestSpec:
    return experiment(
        ctx,
        dataset,
        SignalSpec(name="constant"),
        portfolio=PortfolioSpec(rule="signal_proportional"),
        rebalance_every=21,
    )


def hypothesis(ctx: ResearchContext, dataset: str, **kw: object) -> HypothesisSpec:
    base: dict[str, object] = {
        "family": "planted-signal",
        "title": "Feature predicts next-day returns",
        "claim": "A long-short portfolio sorted on the feature earns at least 5% a year more than equal-weight, net of costs.",
        "rationale": "Planted by the generator.",
        "experiment": experiment(ctx, dataset),
        "baseline": baseline(ctx, dataset),
        "baseline_description": "equal-weight buy and hold, monthly rebalance",
        "primary_metric": "net_mean_excess_return",
        "test": "stationary_bootstrap",
        "minimum_effect": 0.05,
        "kill_criteria": "Confidence interval includes zero, or the effect is confined to one subperiod.",
    }
    base.update(kw)
    return HypothesisSpec(**base)  # type: ignore[arg-type]
