# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Baseline forecasters: hand-worked known answers through the point-in-time view."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from quantlab.data.pit import synthetic_panel
from quantlab.domain.forecast import ForecastSpec
from quantlab.models.baselines import (
    Ar1,
    Climatology,
    EwmaVariance,
    HistoricalMean,
    RandomWalkVariance,
    ZeroReturn,
    column_mean,
    positive_floor,
)

BENCH = {"return": "zero", "realised_variance": "random_walk", "direction": "climatology"}


def make_spec(target: str, horizon: int = 1, **scheme: Any) -> ForecastSpec:
    return ForecastSpec(
        dataset="memory",
        period={"start": "2000-01-01", "end": "2030-01-01"},
        target=target,  # type: ignore[arg-type]
        horizon=horizon,
        models=[{"name": BENCH[target]}],  # type: ignore[list-item]
        benchmark=BENCH[target],
        scheme={"min_train": 10, **scheme},  # type: ignore[arg-type]
        forecast_type="probability" if target == "direction" else "point",
    )


# Two instruments; B is A with the sign flipped.
A = np.array([0.01, 0.02, 0.03, 0.04, -0.05, 0.06, -0.01, 0.02, 0.00, 0.03, 0.01, -0.02])
PANEL = synthetic_panel(np.column_stack([A, -A]))


def test_zero_return() -> None:
    m = ZeroReturn()
    state = m.fit(PANEL.view(3), make_spec("return"), 0)
    np.testing.assert_array_equal(m.predict(PANEL.view(5), state), [0.0, 0.0])
    assert m.is_baseline
    assert m.supported_targets == {"return"}


def test_historical_mean_uses_only_labels_that_ended_by_the_fit_time() -> None:
    m = HistoricalMean(min_obs=2)
    # Fit at bar 3, h = 1: labels are the returns of bars 1, 2, 3 (targets of decisions
    # 0, 1, 2). Bar 0 is no decision's target here; bar 4 is not known yet.
    #   mean = (0.02 + 0.03 + 0.04) / 3 = 0.03
    state = m.fit(PANEL.view(3), make_spec("return"), 0)
    np.testing.assert_allclose(m.predict(PANEL.view(3), state), [0.03, -0.03], rtol=1e-12)
    # The forecast is a parameter: it does not move until the next fit.
    np.testing.assert_array_equal(m.predict(PANEL.view(7), state), state.value)
    # h = 2 variance at bar 3: decisions 0 and 1, windows (bars 1,2) and (bars 2,3):
    #   (0.0004 + 0.0009 + 0.0009 + 0.0016) / 2 = 0.0019
    state = m.fit(PANEL.view(3), make_spec("realised_variance", 2), 0)
    np.testing.assert_allclose(state.value, [0.0019, 0.0019], rtol=1e-12)
    # h = 2 return at bar 3: (1.02 * 1.03 - 1 + 1.03 * 1.04 - 1) / 2
    state = m.fit(PANEL.view(3), make_spec("return", 2), 0)
    assert state.value[0] == pytest.approx((1.02 * 1.03 + 1.03 * 1.04) / 2 - 1)
    # Too few labels: no forecast.
    assert np.isnan(
        HistoricalMean(min_obs=5).fit(PANEL.view(3), make_spec("return"), 0).value
    ).all()


def test_historical_mean_rolling_window() -> None:
    m = HistoricalMean(min_obs=2)
    spec = make_spec("return", window="rolling", rolling_size=10)
    # Fit at bar 11 on bars 2..11; labels are bars 3..11 (9 values).
    state = m.fit(PANEL.view(11), spec, 0)
    assert state.value[0] == pytest.approx(A[3:12].mean())
    expanding = m.fit(PANEL.view(11), make_spec("return"), 0)
    assert expanding.value[0] == pytest.approx(A[1:12].mean())


def test_random_walk_is_the_last_realised_h_bar_variance() -> None:
    m = RandomWalkVariance()
    state = m.fit(PANEL.view(3), make_spec("realised_variance", 2), 0)
    # At bar 3: 0.03^2 + 0.04^2 = 0.0025 ; at bar 5: 0.05^2 + 0.06^2 = 0.0061.
    np.testing.assert_allclose(m.predict(PANEL.view(3), state), [0.0025, 0.0025], rtol=1e-12)
    np.testing.assert_allclose(m.predict(PANEL.view(5), state), [0.0061, 0.0061], rtol=1e-12)
    one = m.fit(PANEL.view(3), make_spec("realised_variance", 1), 0)
    # A zero return gives no usable (strictly positive) variance forecast.
    assert np.isnan(m.predict(PANEL.view(8), one)).all()
    assert m.predict(PANEL.view(9), one)[0] == pytest.approx(0.0009)
    # Not enough bars yet.
    assert np.isnan(m.predict(PANEL.view(0), state)).all()


def test_ewma_by_hand_and_against_the_riskmetrics_recursion() -> None:
    m = EwmaVariance(lam=0.5, lookback=3, min_obs=1)
    state = m.fit(PANEL.view(2), make_spec("realised_variance", 1), 0)
    # Bars 0..2: r^2 = 1e-4, 4e-4, 9e-4 with weights 0.25, 0.5, 1:
    #   (0.25 * 1 + 0.5 * 4 + 1 * 9) e-4 / 1.75 = 11.25e-4 / 1.75
    np.testing.assert_allclose(m.predict(PANEL.view(2), state), [11.25e-4 / 1.75] * 2, rtol=1e-12)
    # Flat term structure: the h-bar forecast is h times the one-bar variance.
    state5 = m.fit(PANEL.view(2), make_spec("realised_variance", 5), 0)
    np.testing.assert_allclose(
        m.predict(PANEL.view(2), state5), [5 * 11.25e-4 / 1.75] * 2, rtol=1e-12
    )
    # With a long lookback the weighted average is the RiskMetrics recursion
    # s = lam * s + (1 - lam) * r^2 (the start-up value has decayed to nothing).
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, (700, 1))
    default = EwmaVariance()
    assert (default.lam, default.lookback) == (0.94, 500)
    s = r[0, 0] ** 2
    for x in r[1:, 0]:
        s = 0.94 * s + 0.06 * x**2
    got = default.predict(
        synthetic_panel(r).view(699), default.fit(PANEL.view(2), make_spec("realised_variance"), 0)
    )
    assert got[0] == pytest.approx(s, rel=1e-10)


def test_ewma_skips_missing_bars_and_needs_min_obs() -> None:
    r = np.array([[0.01], [np.nan], [0.03]])
    m = EwmaVariance(lam=0.5, lookback=3, min_obs=2)
    state = m.fit(PANEL.view(2), make_spec("realised_variance"), 0)
    # weights 0.25 and 1 on 1e-4 and 9e-4: (0.25 + 9) e-4 / 1.25
    assert m.predict(synthetic_panel(r).view(2), state)[0] == pytest.approx(9.25e-4 / 1.25)
    assert np.isnan(m.predict(synthetic_panel(r).view(1), state)[0])  # one observation only
    for bad in ({"lam": 1.0}, {"lam": 0.0}, {"lookback": 5, "min_obs": 10}):
        with pytest.raises(ValueError):
            EwmaVariance(**bad)  # type: ignore[arg-type]


def test_ar1_matches_a_direct_regression() -> None:
    m = Ar1(min_obs=5)
    spec = make_spec("return")
    state = m.fit(PANEL.view(11), spec, 0)
    # h = 1: regress ret[s+1] on ret[s] for s = 0..10.
    slope, const = np.polyfit(A[:-1], A[1:], 1)
    assert state.slope[0] == pytest.approx(slope, rel=1e-9)
    assert state.const[0] == pytest.approx(const, rel=1e-9)
    assert m.predict(PANEL.view(11), state)[0] == pytest.approx(const + slope * A[11], rel=1e-9)
    # Mirror image instrument: same slope, opposite intercept.
    assert state.slope[1] == pytest.approx(slope, rel=1e-9)
    assert state.const[1] == pytest.approx(-const, rel=1e-9)
    # Fitting at bar 8 must not use bars 9..11.
    early = m.fit(PANEL.view(8), spec, 0)
    slope8, const8 = np.polyfit(A[:8], A[1:9], 1)
    assert (early.slope[0], early.const[0]) == pytest.approx((slope8, const8), rel=1e-9)
    assert np.isnan(Ar1(min_obs=30).fit(PANEL.view(11), spec, 0).slope).all()


def test_ar1_direct_multi_step_and_variance_floor() -> None:
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, (400, 1))
    panel = synthetic_panel(r)
    h = 3
    m = Ar1()
    spec = make_spec("realised_variance", h)
    state = m.fit(panel.view(399), spec, 0)
    sq = r[:, 0] ** 2
    # x_s = variance of bars s-2..s, y_s = variance of bars s+1..s+3, for s = 2..396.
    x = np.array([sq[s - 2 : s + 1].sum() for s in range(2, 397)])
    y = np.array([sq[s + 1 : s + 4].sum() for s in range(2, 397)])
    slope, const = np.polyfit(x, y, 1)
    assert (state.slope[0], state.const[0]) == pytest.approx((slope, const), rel=1e-7)
    assert state.floor[0] == pytest.approx(y.min())
    forecast = m.predict(panel.view(399), state)[0]
    assert forecast == pytest.approx(max(const + slope * sq[397:400].sum(), y.min()), rel=1e-7)
    # A negative fitted value is raised to the floor.
    low = type(state)(state.target, state.horizon, np.array([-1.0]), state.slope, state.floor)
    assert m.predict(panel.view(399), low)[0] == state.floor[0]


def test_ar1_recovers_a_planted_coefficient() -> None:
    rng = np.random.default_rng(2)
    r = np.zeros((4000, 1))
    for t in range(1, 4000):
        r[t] = 0.4 * r[t - 1] + rng.normal(0, 0.01)
    state = Ar1().fit(synthetic_panel(r).view(3999), make_spec("return"), 0)
    assert state.slope[0] == pytest.approx(0.4, abs=0.05)  # s.e. ~ sqrt((1 - 0.16) / 4000) = 0.014


def test_climatology_is_the_frequency_of_up_moves() -> None:
    m = Climatology(min_obs=3)
    # Fit at bar 7, h = 1: labels are bars 1..7 of A: + + + - + - +  -> 5/7 ; B -> 2/7.
    state = m.fit(PANEL.view(7), make_spec("direction"), 0)
    np.testing.assert_allclose(m.predict(PANEL.view(9), state), [5 / 7, 2 / 7], rtol=1e-12)
    # Bar 8 is a zero return: it counts as "not up" for both. Fit at 9: A 6/9, B 2/9.
    state = m.fit(PANEL.view(9), make_spec("direction"), 0)
    np.testing.assert_allclose(state.value, [6 / 9, 2 / 9], rtol=1e-12)
    assert np.isnan(
        Climatology(min_obs=20).fit(PANEL.view(9), make_spec("direction"), 0).value
    ).all()


def test_helpers() -> None:
    x = np.array([[1.0, np.nan], [3.0, np.nan], [np.nan, 2.0]])
    np.testing.assert_array_equal(column_mean(x), [2.0, 2.0])
    np.testing.assert_array_equal(column_mean(x, min_obs=2), [2.0, np.nan])
    np.testing.assert_array_equal(
        positive_floor(np.array([[0.0, -1.0], [2.0, np.nan], [1.0, 0.0]])), [1.0, np.nan]
    )
    for bad in (HistoricalMean, Climatology):
        with pytest.raises(ValueError):
            bad(min_obs=0)
    with pytest.raises(ValueError):
        Ar1(min_obs=2)
