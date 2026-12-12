# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Quantile (distribution) forecasts: the spec, the driver's checks and scoring, and
known answers for each model."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import norm

from quantlab.data.pit import PITView, synthetic_panel
from quantlab.domain.forecast import DEFAULT_QUANTILE_LEVELS, ForecastSpec
from quantlab.engines.forecast.driver import run_forecast_eval
from quantlab.engines.forecast.interface import Forecaster, ForecastError, training_window
from quantlab.engines.forecast.scoring import quantile_score
from quantlab.models import registry
from quantlab.models.baselines import EwmaVariance
from quantlab.models.distribution import ewma_variance_last, ewma_variance_rows

PERIOD = {"start": "2000-01-01", "end": "2030-01-01"}


def qspec(**kw: Any) -> ForecastSpec:
    base: dict[str, Any] = {
        "dataset": "memory",
        "period": PERIOD,
        "target": "return_quantiles",
        "forecast_type": "quantile",
        "models": [{"name": "historical_quantiles", "params": {"min_obs": 30}}],
        "benchmark": "historical_quantiles",
        "scheme": {"min_train": 60, "refit_every": 20},
        "mcs_n_boot": 100,
    }
    base.update(kw)
    return ForecastSpec(**base)


def test_spec_levels_default_validated_and_omitted_elsewhere() -> None:
    assert qspec().quantile_levels == DEFAULT_QUANTILE_LEVELS
    assert len(DEFAULT_QUANTILE_LEVELS) == 19
    assert qspec(quantile_levels=[0.1, 0.5, 0.9]).quantile_levels == (0.1, 0.5, 0.9)
    with pytest.raises(ValidationError, match="strictly increasing"):
        qspec(quantile_levels=[0.5, 0.1])
    with pytest.raises(ValidationError, match="inside"):
        qspec(quantile_levels=[0.0, 0.5])
    with pytest.raises(ValidationError, match="forecast_type 'quantile'"):
        qspec(forecast_type="point")
    with pytest.raises(ValidationError, match="only to target"):
        ForecastSpec(
            dataset="memory",
            period=PERIOD,  # type: ignore[arg-type]
            target="return",
            models=[{"name": "zero"}],  # type: ignore[list-item]
            benchmark="zero",
            quantile_levels=(0.1, 0.9),
        )
    plain = ForecastSpec(
        dataset="memory",
        period=PERIOD,
        target="return",
        models=[{"name": "zero"}],
        benchmark="zero",  # type: ignore[arg-type,list-item]
    )
    assert "quantile_levels" not in plain.model_dump()
    assert qspec().spec_hash() != qspec(quantile_levels=[0.1, 0.9]).spec_hash()


class Fixed(Forecaster):
    """Returns whatever quantile rows it was given, to exercise the driver's checks."""

    name: ClassVar[str] = "fixed"
    supported_targets: ClassVar[frozenset[str]] = frozenset({"return_quantiles"})

    def __init__(self, row: list[float]) -> None:
        self.row = np.array(row)

    def min_history(self, spec: ForecastSpec) -> int:
        return 1

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> int:
        return len(view.instruments)

    def predict(self, view: PITView, state: int) -> np.ndarray:
        return np.tile(self.row, (state, 1))


def test_driver_scores_quantiles_and_refuses_bad_sets() -> None:
    rng = np.random.default_rng(0)
    panel = synthetic_panel(0.01 * rng.standard_normal((200, 2)))
    spec = qspec(
        quantile_levels=[0.1, 0.5, 0.9],
        models=[{"name": "historical_quantiles", "params": {"min_obs": 30}}, {"name": "fixed"}],
    )
    bench = registry.build(spec.models[0])
    good = Fixed([-0.013, 0.0, 0.013])
    res = run_forecast_eval(panel, spec, {"historical_quantiles": bench, "fixed": good})
    assert res.forecasts["fixed"].shape == (len(res.times), 2, 3)
    # Losses are the quantile score of each cell, averaged across instruments per period.
    y = res.realised
    manual = np.array(
        [
            quantile_score(y[i], res.forecasts["fixed"][i], [0.1, 0.5, 0.9]).mean()
            for i in range(len(y))
        ]
    )
    ok = np.isfinite(res.losses["quantile_score"]["fixed"])
    np.testing.assert_allclose(res.losses["quantile_score"]["fixed"][ok], manual[ok], rtol=1e-12)
    cal = res.quantile_calibration["fixed"]
    assert cal["interval_nominal"] == pytest.approx(0.8)
    assert set(cal["hit_rate"]) == {"0.1", "0.5", "0.9"}
    assert "fixed.interval_coverage" in res.summary()
    for bad, match in (([0.01, 0.0, 0.02], "crossing"), ([np.nan, 0.0, 0.01], "incomplete")):
        with pytest.raises(ForecastError, match=match):
            run_forecast_eval(panel, spec, {"historical_quantiles": bench, "fixed": Fixed(bad)})


def test_model_known_answers() -> None:
    rng = np.random.default_rng(1)
    ret = 0.01 * rng.standard_normal((400, 2))
    panel = synthetic_panel(ret)
    spec = qspec(horizon=3, quantile_levels=[0.1, 0.5, 0.9])
    view = panel.view(399)
    levels = np.array([0.1, 0.5, 0.9])
    # Historical: empirical quantiles of the 3-bar compounded returns known at the fit.
    hist = registry.build(spec.models[0])
    q = hist.predict(view, hist.fit(view, spec, 0))
    window = training_window(view, spec)
    labels = np.array(
        [np.prod(1 + window[s + 1 : s + 4], axis=0) - 1 for s in range(window.shape[0] - 3)]
    )
    np.testing.assert_allclose(q, np.quantile(labels, levels, axis=0).T, rtol=1e-12)
    # Gaussian EWMA: zero mean, the ewma model's variance times the horizon, normal z.
    g = registry.MODELS["gaussian_ewma"]()
    gq = g.predict(view, g.fit(view, spec, 0))
    var = EwmaVariance().one_bar_variance(view.returns(500))
    np.testing.assert_allclose(
        gq, np.sqrt(3 * var)[:, None] * norm.ppf(levels)[None, :], rtol=1e-12
    )
    # The trailing EWMA used by FHS matches the ewma model at the last row.
    rows = ewma_variance_rows(ret, 0.94, 500, 20)
    np.testing.assert_allclose(rows[-1], var, rtol=1e-12)
    np.testing.assert_allclose(ewma_variance_last(ret, 0.94, 500, 20), var, rtol=1e-12)
    np.testing.assert_allclose(rows[250], ewma_variance_last(ret[:251], 0.94, 500, 20), rtol=1e-12)
    # FHS: with constant volatility, standardised quantiles times today's scale.
    const = synthetic_panel(np.tile([[0.01], [-0.01]], (200, 1)))
    fhs = registry.MODELS["fhs_ewma"](min_obs=60)
    one = qspec(horizon=1, quantile_levels=[0.25, 0.75])
    out = fhs.predict(const.view(399), fhs.fit(const.view(399), one, 0))
    assert out[0, 0] < 0 < out[0, 1]
    assert out[0, 1] == pytest.approx(-out[0, 0], rel=1e-6)
    # Gaussian GARCH: the garch11 model's h-bar variance under normal quantiles.
    gg = registry.MODELS["gaussian_garch"](min_obs=100)
    ggq = gg.predict(view, gg.fit(view, spec, 0))
    garch = registry.MODELS["garch11"](min_obs=100)
    vspec = spec.model_copy(
        update={"target": "realised_variance", "forecast_type": "point", "quantile_levels": None}
    )
    gv = garch.predict(view, garch.fit(view, vspec, 0))
    np.testing.assert_allclose(ggq, np.sqrt(gv)[:, None] * norm.ppf(levels)[None, :], rtol=1e-12)
    for quant in (q, gq, out, ggq):
        assert (np.diff(quant, axis=1) >= 0).all()


def test_forecast_at_matches_the_driver_at_a_refit_row() -> None:
    """A single forecast (the live path) is the walk-forward driver's forecast at a row
    where the driver refits: same training window, same seed, same value."""
    from quantlab.engines.forecast.driver import forecast_at

    rng = np.random.default_rng(4)
    panel = synthetic_panel(0.01 * rng.standard_t(5, size=(400, 2)))
    spec = qspec(
        models=[
            {"name": "historical_quantiles", "params": {"min_obs": 30}},
            {"name": "fhs_ewma", "params": {"min_obs": 60}},
        ],
        scheme={"min_train": 150, "refit_every": 20},
    )
    built = registry.build_all(spec)
    res = run_forecast_eval(panel, spec, built)
    for j in (0, 20, 40):
        t = int(res.decision_index[j])
        for key, model in built.items():
            np.testing.assert_array_equal(
                forecast_at(panel, spec, key, model, t), res.forecasts[key][j]
            )
    with pytest.raises(Exception, match="needs"):
        forecast_at(panel, spec, "fhs_ewma", built["fhs_ewma"], 10)
