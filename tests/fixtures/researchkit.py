# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Shared builders for research-layer tests."""

from __future__ import annotations

from pathlib import Path

from quantlab.config import Settings
from quantlab.data.synthetic import worlds
from quantlab.domain.forecast import ForecastSpec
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


# ------------------------------------------------------------------- forecast hypotheses


def garch(
    ctx: ResearchContext,
    *,
    seed: int = 3,
    n_days: int = 2000,
    n_assets: int = 3,
    dataset_id: str = "syn_garch",
) -> str:
    """A world where volatility is forecastable and returns are not."""
    worlds.garch_world(seed=seed, n_days=n_days, n_assets=n_assets, dataset_id=dataset_id).write(
        ctx.store
    )
    return dataset_id


def iid(
    ctx: ResearchContext,
    *,
    seed: int = 5,
    n_days: int = 1500,
    n_assets: int = 4,
    mean: float = 0.0,
    dataset_id: str = "syn_iid",
) -> str:
    """A world with nothing to forecast (beyond a constant mean, if one is set)."""
    worlds.iid_world(
        seed=seed, n_days=n_days, n_assets=n_assets, mean=mean, dataset_id=dataset_id
    ).write(ctx.store)
    return dataset_id


def forecast_experiment(ctx: ResearchContext, dataset: str, **kw: object) -> ForecastSpec:
    """EWMA against the random-walk variance forecast, 5-bar realised variance; small
    training window and few bootstrap draws so tests stay quick."""
    base: dict[str, object] = {
        "dataset": dataset,
        "period": exploration_period(ctx, dataset),
        "target": "realised_variance",
        "horizon": 5,
        "benchmark": "random_walk",
        "models": [{"name": "random_walk"}, {"name": "ewma"}],
        "scheme": {"min_train": 100, "refit_every": 50},
        "mcs_n_boot": 100,
    }
    base.update(kw)
    return ForecastSpec(**base)  # type: ignore[arg-type]


def forecast_hypothesis(ctx: ResearchContext, dataset: str, **kw: object) -> HypothesisSpec:
    base: dict[str, object] = {
        "family": "garch-vol",
        "kind": "forecast",
        "title": "EWMA beats the random-walk variance forecast",
        "claim": "EWMA has a mean QLIKE loss at least 15% lower than the random-walk forecast of 5-day realised variance.",
        "rationale": "Volatility clusters; one week of squared returns is a noisy estimate of it.",
        "experiment": forecast_experiment(ctx, dataset),
        "model": "ewma",
        "score": "qlike",
        "baseline_description": "random walk: last period's realised variance",
        "primary_metric": "forecast_skill",
        "test": "diebold_mariano",
        "minimum_effect": 0.15,
        "kill_criteria": "The skill interval includes zero, or the skill is confined to one subperiod.",
    }
    base.update(kw)
    return HypothesisSpec.model_validate(base)
