# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Quantile forecasts on known-truth worlds.

* Size: on independent fat-tailed returns with constant volatility (Student t, 5 degrees
  of freedom), the historical-quantile and filtered-historical-simulation forecasts are
  calibrated: Kupiec's test of the 90% interval and the PIT uniformity test reject at no
  more than their nominal rate (four binomial standard errors of tolerance), at a
  one-bar horizon where outcomes do not overlap.
* Power: the same world's tails are fatter than normal, so the PIT test rejects the
  Gaussian forecast in most samples, although its 90% interval covers about right.
* Value of volatility: on a GARCH world, a forecast that tracks volatility (FHS, GARCH)
  has a lower quantile score than the historical quantiles, and Diebold-Mariano finds it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from stats_sim import tolerance

from quantlab.data.pit import synthetic_panel
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.driver import ForecastResult, run_forecast_eval
from quantlab.models import registry

ALPHA = 0.05


def evaluate(ret: np.ndarray, models: list[dict[str, Any]], **kw: Any) -> ForecastResult:
    base: dict[str, Any] = {
        "dataset": "memory",
        "period": {"start": "2000-01-01", "end": "2030-01-01"},
        "target": "return_quantiles",
        "forecast_type": "quantile",
        "horizon": 1,
        "models": [{"name": "historical_quantiles"}, *models],
        "benchmark": "historical_quantiles",
        "scheme": {"min_train": 500, "refit_every": 100},
        "mcs_n_boot": 100,
    }
    base.update(kw)
    spec = ForecastSpec(**base)
    return run_forecast_eval(synthetic_panel(ret), spec, registry.build_all(spec))


def t5(seed: int, n_days: int = 1500, n_assets: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.01 * rng.standard_t(5, size=(n_days, n_assets)) / np.sqrt(5 / 3)


def test_calibrated_forecasts_pass_and_gaussian_tails_are_caught() -> None:
    n_seeds = 24
    kupiec: dict[str, list[bool]] = {"historical_quantiles": [], "fhs_ewma": []}
    pit: dict[str, list[bool]] = {"historical_quantiles": [], "fhs_ewma": [], "gaussian_ewma": []}
    for seed in range(n_seeds):
        res = evaluate(t5(7000 + seed), [{"name": "fhs_ewma"}, {"name": "gaussian_ewma"}])
        for m in kupiec:
            kupiec[m].append(res.quantile_calibration[m]["interval_kupiec_p"] < ALPHA)
        for m in pit:
            pit[m].append(res.quantile_calibration[m]["pit_uniformity_p"] < ALPHA)
    tol = tolerance(ALPHA, n_seeds)
    for m in kupiec:
        assert np.mean(kupiec[m]) <= ALPHA + tol, (m, np.mean(kupiec[m]))
        assert np.mean(pit[m]) <= ALPHA + tol, (m, np.mean(pit[m]))
    assert np.mean(pit["gaussian_ewma"]) >= 0.8, np.mean(pit["gaussian_ewma"])


def garch_world(seed: int, n_days: int = 2000, n_assets: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n_days, n_assets))
    s2 = np.full(n_assets, 1e-4)
    for i in range(n_days):
        out[i] = np.sqrt(s2) * rng.standard_normal(n_assets)
        s2 = 2e-6 + 0.08 * out[i] ** 2 + 0.90 * s2
    return out


def test_tracking_volatility_beats_historical_quantiles() -> None:
    for seed in (8001, 8002, 8003):
        res = evaluate(
            garch_world(seed), [{"name": "fhs_ewma"}, {"name": "gaussian_garch"}], seed=seed
        )
        for m in ("fhs_ewma", "gaussian_garch"):
            c = res.comparison(m, "quantile_score")
            assert c.skill > 0.0, (seed, m, c.skill)
            assert c.dm_p_better < 0.01, (seed, m, c.dm_p_better)
