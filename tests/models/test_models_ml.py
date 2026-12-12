# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Gradient-boosted forecaster: point-in-time features, seeding, a planted signal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from quantlab.data.pit import synthetic_panel
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.driver import run_forecast_eval
from quantlab.models import registry
from quantlab.models.ml import (
    FEATURE_LOOKBACK,
    FEATURE_NAMES,
    GradientBoosting,
    lag_features,
)

BENCH = {"return": "zero", "realised_variance": "random_walk", "direction": "climatology"}
SMALL = {"max_iter": 30, "min_rows": 100, "min_samples_leaf": 20}


def make_spec(target: str = "return", horizon: int = 1, **kw: Any) -> ForecastSpec:
    base: dict[str, Any] = {
        "dataset": "memory",
        "period": {"start": "2000-01-01", "end": "2030-01-01"},
        "target": target,
        "horizon": horizon,
        "models": [{"name": BENCH[target]}, {"name": "gbm", "params": SMALL}],
        "benchmark": BENCH[target],
        "scheme": {"min_train": 150, "refit_every": 100},
        "forecast_type": "probability" if target == "direction" else "point",
        "mcs_n_boot": 100,
    }
    base.update(kw)
    return ForecastSpec(**base)


def test_features_by_hand_and_point_in_time() -> None:
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.01, (40, 2))
    f = lag_features(ret, "realised_variance", 3)
    assert f.shape == (40, 2, len(FEATURE_NAMES))
    assert FEATURE_NAMES == (
        "ret_lag0", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4",
        "msq_1", "msq_5", "msq_22", "mom_5", "mom_22", "last_target",
    )  # fmt: skip
    t, i = 30, 1
    col = ret[:, i]
    expect = [
        col[30], col[29], col[28], col[27], col[26],
        col[30] ** 2,
        (col[26:31] ** 2).mean(),
        (col[9:31] ** 2).mean(),
        col[26:31].mean(),
        col[9:31].mean(),
        (col[28:31] ** 2).sum(),  # last realised 3-bar variance: bars 28..30
    ]  # fmt: skip
    np.testing.assert_allclose(f[t, i], expect, rtol=1e-12)
    # Row t depends on rows <= t only: changing every later row leaves it bit-identical.
    other = ret.copy()
    other[t + 1 :] = rng.normal(0, 0.05, (9, 2))
    g = lag_features(other, "realised_variance", 3)
    np.testing.assert_array_equal(f[: t + 1], g[: t + 1])
    assert not np.array_equal(f[t + 1 :], g[t + 1 :])
    # ... and does not depend on where the window starts (as at predict time).
    tail = lag_features(ret[t - FEATURE_LOOKBACK : t + 1], "realised_variance", 3)[-1]
    np.testing.assert_array_equal(tail, f[t])
    # Incomplete lookbacks are NaN, not zero.
    assert np.isnan(f[3, 0, 4])
    assert np.isnan(f[20, 0, 7])
    assert np.isfinite(f[21, 0]).all()


def planted(seed: int, phi: float, t: int = 900, n: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = np.zeros((t, n))
    for k in range(1, t):
        r[k] = phi * r[k - 1] + rng.normal(0, 0.01, n)
    return r


def test_finds_a_planted_autoregression_and_is_seeded() -> None:
    panel = synthetic_panel(planted(1, 0.5))
    spec = make_spec()
    res = run_forecast_eval(panel, spec, registry.build_all(spec))
    c = res.comparison("gbm", "mse")
    # Population R2 of the planted AR(1) is 0.25; trees on 600-750 pooled rows get most of it.
    assert res.oos_r2["gbm"] > 0.15
    assert c.dm_p_better < 1e-6
    assert res.coverage["gbm"] == 1.0
    again = run_forecast_eval(panel, spec, registry.build_all(spec))
    np.testing.assert_array_equal(res.forecasts["gbm"], again.forecasts["gbm"])


def test_no_skill_on_noise() -> None:
    panel = synthetic_panel(planted(2, 0.0))
    spec = make_spec()
    res = run_forecast_eval(panel, spec, registry.build_all(spec))
    assert res.oos_r2["gbm"] < 0.0  # fitted noise costs accuracy out of sample
    assert res.comparison("gbm", "mse").dm_p_better > 0.5


def test_variance_forecasts_are_positive_and_probabilities_bounded() -> None:
    ret = planted(3, 0.0)
    panel = synthetic_panel(ret)
    spec = make_spec("realised_variance", 2)
    m = GradientBoosting(**SMALL)
    state = m.fit(panel.view(500), spec, 7)
    assert state.model is not None
    assert state.floor > 0
    out = np.array([m.predict(panel.view(t), state) for t in range(500, 560)])
    assert (out >= state.floor).all()
    sq = ret[:501] ** 2
    labels = sq[23:500] + sq[24:501]  # 2-bar variances of decisions 22..498 (end by bar 500)
    assert state.floor == pytest.approx(labels.min())
    assert state.scale == pytest.approx(labels.std())

    spec = make_spec("direction")
    state = m.fit(panel.view(500), spec, 7)
    probs = np.array([m.predict(panel.view(t), state) for t in range(500, 560)])
    assert ((probs >= 0.01) & (probs <= 0.99)).all()
    assert 0.3 < probs.mean() < 0.7


def test_no_forecast_without_enough_rows_or_a_current_bar() -> None:
    ret = planted(4, 0.0, t=300, n=2)
    ret[250, 1] = np.nan
    panel = synthetic_panel(ret)
    m = GradientBoosting(**SMALL)
    spec = make_spec()
    early = m.fit(panel.view(60), spec, 0)  # (60 - 22) * 2 = 76 rows < min_rows
    assert early.model is None
    assert np.isnan(m.predict(panel.view(60), early)).all()
    state = m.fit(panel.view(240), spec, 0)
    out = m.predict(panel.view(250), state)
    assert np.isfinite(out[0])
    assert np.isnan(out[1])
    assert np.isnan(m.predict(panel.view(10), state)).all()  # lookback not yet available
    assert m.min_history(make_spec(horizon=5)) == 22 + 5 + 100


@pytest.mark.parametrize(
    "bad",
    [
        {"max_iter": 0},
        {"max_depth": 0},
        {"learning_rate": 0.0},
        {"learning_rate": 1.5},
        {"l2_regularization": -1.0},
        {"min_rows": 50, "min_samples_leaf": 40},
    ],
)
def test_hyperparameter_validation(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        GradientBoosting(**bad)
