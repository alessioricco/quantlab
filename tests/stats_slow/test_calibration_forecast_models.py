# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""M5 acceptance on known-truth worlds (docs/10-roadmap.md): the forecast engine finds
predictability where the generator put it and nowhere else.

* GARCH world, variance target: GARCH(1,1) and EWMA beat the random-walk (no-change)
  volatility baseline; the model confidence set drops the random walk and keeps GARCH.
* GARCH world, return target: the conditional mean is zero, so no model beats the zero
  forecast. Across seeds the one-sided tests reject at no more than the nominal rate
  (four binomial standard errors of tolerance) and the out-of-sample R-squared is not
  positive.
* IID world: nothing beats the historical mean, for returns or for variance.

Seeds are fixed, so every number here is reproducible.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from stats_sim import tolerance

from quantlab.data.pit import synthetic_panel
from quantlab.data.synthetic import worlds
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.driver import ForecastResult, run_forecast_eval
from quantlab.models import registry

ALPHA = 0.05
GBM = {"name": "gbm", "params": {"max_iter": 50, "min_samples_leaf": 40, "min_rows": 200}}


def evaluate(ret: np.ndarray, **kw: Any) -> ForecastResult:
    base: dict[str, Any] = {
        "dataset": "memory",
        "period": {"start": "2000-01-01", "end": "2030-01-01"},
        "scheme": {"min_train": 500, "refit_every": 250},
        "mcs_n_boot": 500,
    }
    base.update(kw)
    spec = ForecastSpec(**base)
    return run_forecast_eval(synthetic_panel(ret), spec, registry.build_all(spec))


def rate(flags: list[bool]) -> float:
    return float(np.mean(flags))


@pytest.mark.parametrize("seed", [101, 102, 103])
@pytest.mark.parametrize("horizon", [5, 10])
def test_garch_world_garch_and_ewma_beat_the_random_walk_for_variance(
    seed: int, horizon: int
) -> None:
    world = worlds.garch_world(seed=seed, n_days=3000, n_assets=5)
    res = evaluate(
        world.arrays["ret"],
        target="realised_variance",
        horizon=horizon,
        models=[{"name": m} for m in ("random_walk", "ewma", "garch11", "har")],
        benchmark="random_walk",
        seed=seed,
    )
    assert len(res.times) == 3000 - 500 - horizon + 1
    for model in ("garch11", "ewma"):
        c = res.comparison(model, "qlike")
        assert c.mean_loss < c.benchmark_loss
        assert c.skill > 0.2
        assert c.dm_p_better < 1e-6  # Diebold-Mariano rejects in favour of the model
        assert c.diff_ci_high < 0.0
    assert not res.comparison("random_walk", "qlike").in_mcs
    assert res.comparison("random_walk", "qlike").mcs_p < 0.01
    assert res.comparison("garch11", "qlike").in_mcs
    # Squared error ranks the models the same way, but no significance is asserted on it.
    # The squared-error loss of a variance forecast is a fourth power of returns, and under
    # this GARCH(1,1) (alpha 0.08, beta 0.90) the eighth moment of returns is infinite:
    # E[(beta + alpha z^2)^4] = 0.6561 + 0.2333 + 0.0933 + 0.0276 + 0.0043 = 1.015 > 1. The
    # loss differential then has no variance and the test statistic is erratic (p-values
    # from 1e-16 to 0.23 across these six cases). This is why QLIKE is the primary loss for
    # volatility (Patton 2011).
    mse = res.comparison("garch11", "mse")
    assert mse.mean_loss < mse.benchmark_loss
    assert mse.in_mcs
    # The true model is at least as good as the RiskMetrics approximation to it.
    assert res.comparison("garch11", "qlike").mean_loss < res.comparison("ewma", "qlike").mean_loss
    assert all(v == 1.0 for v in res.coverage.values())


def test_garch_world_no_model_beats_zero_for_returns() -> None:
    n_seeds = 40
    models = ("historical_mean", "ar1", "gbm")
    dm: dict[str, list[bool]] = {m: [] for m in models}
    cw: dict[str, list[bool]] = {m: [] for m in ("historical_mean", "ar1")}
    r2: dict[str, list[float]] = {m: [] for m in models}
    in_mcs: list[bool] = []
    for seed in range(n_seeds):
        world = worlds.garch_world(seed=1000 + seed, n_days=1500, n_assets=3)
        res = evaluate(
            world.arrays["ret"],
            target="return",
            models=[{"name": "zero"}, {"name": "historical_mean"}, {"name": "ar1"}, GBM],
            benchmark="zero",
            seed=seed,
        )
        for m in models:
            c = res.comparison(m, "mse")
            dm[m].append(c.dm_p_better < ALPHA)
            r2[m].append(res.oos_r2[m])
            if m in cw:
                assert np.isfinite(c.cw_p)
                cw[m].append(c.cw_p < ALPHA)
        in_mcs.append(res.comparison("zero", "mse").in_mcs)
    tol = tolerance(ALPHA, n_seeds)
    for m in models:
        # No model is declared better than zero more often than the nominal 5%.
        assert rate(dm[m]) <= ALPHA + tol, (m, rate(dm[m]))
        # Estimating parameters whose true value is zero costs accuracy out of sample.
        assert np.median(r2[m]) < 0.0, (m, np.median(r2[m]))
        assert np.max(r2[m]) < 0.01, (m, np.max(r2[m]))
    for m, flags in cw.items():
        assert rate(flags) <= ALPHA + tol, (m, rate(flags))
    # The zero forecast is among the best models essentially always (nominal 90%).
    assert rate(in_mcs) >= 0.90 - tolerance(0.10, n_seeds)


def test_iid_world_nothing_beats_the_mean_for_returns() -> None:
    n_seeds = 40
    dm: dict[str, list[bool]] = {"ar1": [], "gbm": []}
    cw: list[bool] = []
    r2: dict[str, list[float]] = {"ar1": [], "gbm": []}
    for seed in range(n_seeds):
        world = worlds.iid_world(
            seed=2000 + seed, n_days=1500, n_assets=3, mean=0.0005, dist="t", df=5.0
        )
        res = evaluate(
            world.arrays["ret"],
            target="return",
            models=[{"name": "historical_mean"}, {"name": "ar1"}, GBM],
            benchmark="historical_mean",
            seed=seed,
        )
        for m in dm:
            dm[m].append(res.comparison(m, "mse").dm_p_better < ALPHA)
            r2[m].append(res.oos_r2[m])
        cw.append(res.comparison("ar1", "mse").cw_p < ALPHA)
    tol = tolerance(ALPHA, n_seeds)
    for m in dm:
        assert rate(dm[m]) <= ALPHA + tol, (m, rate(dm[m]))
        assert np.median(r2[m]) < 0.0, (m, np.median(r2[m]))
    assert rate(cw) <= ALPHA + tol, rate(cw)


def test_iid_world_no_volatility_model_beats_the_mean_variance() -> None:
    n_seeds = 24
    models = ("ewma", "garch11", "har")
    dm: dict[str, list[bool]] = {m: [] for m in models}
    worse: dict[str, list[bool]] = {m: [] for m in models}
    for seed in range(n_seeds):
        world = worlds.iid_world(seed=3000 + seed, n_days=1500, n_assets=3)
        res = evaluate(
            world.arrays["ret"],
            target="realised_variance",
            horizon=5,
            models=[{"name": m} for m in ("historical_mean", *models)],
            benchmark="historical_mean",
            seed=seed,
        )
        for m in models:
            c = res.comparison(m, "qlike")
            dm[m].append(c.dm_p_better < ALPHA)
            worse[m].append(c.loss_diff > 0)
    tol = tolerance(ALPHA, n_seeds)
    for m in models:
        assert rate(dm[m]) <= ALPHA + tol, (m, rate(dm[m]))
    # With constant volatility a model that chases recent squared returns is worse than
    # the constant in most samples.
    assert rate(worse["ewma"]) > 0.9
    assert rate(worse["har"]) > 0.5
