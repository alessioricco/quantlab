# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Hyperparameter tuning inside training windows on known-truth worlds.

* Size: on a GARCH world the conditional mean of returns is zero. A gradient-boosted
  model tuned over four configurations by purged cross-validation, and one tuned by a
  nested walk-forward, must not be declared better than the zero forecast more often
  than the nominal rate (four binomial standard errors of tolerance), and their
  out-of-sample R-squared must not be positive. This is what makes it legitimate to
  count a tuned model as one selection opportunity (ADR 0003, tuning addendum): the
  search never sees evaluation data, so its cost is borne by the out-of-sample losses.
* Power: tuning does not hide skill that is there. A tuned HAR beats the random-walk
  volatility baseline on a GARCH world, and a tuned model beats zero for returns on an
  AR(1) world.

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
GBM_FIXED = {"max_iter": 30, "min_samples_leaf": 40, "min_rows": 200}
GRID = {"max_depth": [1, 3], "learning_rate": [0.05, 0.2]}


def evaluate(ret: np.ndarray, **kw: Any) -> ForecastResult:
    base: dict[str, Any] = {
        "dataset": "memory",
        "period": {"start": "2000-01-01", "end": "2030-01-01"},
        "scheme": {"min_train": 500, "refit_every": 250},
        "mcs_n_boot": 200,
    }
    base.update(kw)
    spec = ForecastSpec(**base)
    return run_forecast_eval(synthetic_panel(ret), spec, registry.build_all(spec))


def rate(flags: list[bool]) -> float:
    return float(np.mean(flags))


@pytest.mark.parametrize("cv", ["purged_kfold", "nested_walk_forward"])
def test_tuning_does_not_manufacture_skill_where_there_is_none(cv: str) -> None:
    n_seeds = 30
    dm: list[bool] = []
    r2: list[float] = []
    for seed in range(n_seeds):
        world = worlds.garch_world(seed=5000 + seed, n_days=1500, n_assets=3)
        res = evaluate(
            world.arrays["ret"],
            target="return",
            models=[
                {"name": "zero"},
                {"name": "gbm", "params": GBM_FIXED, "search": {"grid": GRID, "cv": cv}},
            ],
            benchmark="zero",
            seed=seed,
        )
        rec = res.tuning["gbm"]
        assert rec.n_candidates == 4
        assert rec.unranked_refits == 0
        dm.append(res.comparison("gbm", "mse").dm_p_better < ALPHA)
        r2.append(res.oos_r2["gbm"])
    assert rate(dm) <= ALPHA + tolerance(ALPHA, n_seeds), rate(dm)
    assert np.median(r2) < 0.0, np.median(r2)
    assert np.max(r2) < 0.01, np.max(r2)


@pytest.mark.parametrize("seed", [201, 202])
def test_tuned_har_still_beats_the_random_walk_on_a_garch_world(seed: int) -> None:
    world = worlds.garch_world(seed=seed, n_days=3000, n_assets=5)
    res = evaluate(
        world.arrays["ret"],
        target="realised_variance",
        horizon=5,
        models=[
            {"name": "random_walk"},
            {"name": "har", "search": {"grid": {"weekly": [3, 5], "monthly": [15, 22]}}},
        ],
        benchmark="random_walk",
        seed=seed,
    )
    c = res.comparison("har", "qlike")
    assert c.skill > 0.1
    assert c.dm_p_better < 1e-4
    assert res.tuning["har"].unranked_refits == 0


def test_tuned_model_finds_return_predictability_where_it_was_planted() -> None:
    n_seeds = 6
    found: list[bool] = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(6000 + seed)
        n_days, n_assets, phi = 1500, 3, 0.25
        eps = 0.01 * rng.standard_normal((n_days, n_assets))
        ret = np.empty_like(eps)
        ret[0] = eps[0]
        for t in range(1, n_days):
            ret[t] = phi * ret[t - 1] + eps[t]
        res = evaluate(
            ret,
            target="return",
            models=[
                {"name": "zero"},
                {"name": "gbm", "params": GBM_FIXED, "search": {"grid": GRID}},
            ],
            benchmark="zero",
            seed=seed,
        )
        found.append(res.comparison("gbm", "mse").dm_p_better < ALPHA)
    assert rate(found) >= 5 / 6, found
