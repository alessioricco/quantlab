# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""GARCH(1,1) and HAR: formulas checked against ``arch`` and a direct OLS."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import statsmodels.api as sm
from arch import arch_model

from quantlab.data.pit import synthetic_panel
from quantlab.data.synthetic import worlds
from quantlab.domain.forecast import ForecastSpec
from quantlab.models.classical import (
    Garch11,
    Har,
    fit_garch11,
    garch_aggregate_variance,
    har_features,
    trailing_mean,
)


def make_spec(horizon: int = 1, **scheme: Any) -> ForecastSpec:
    return ForecastSpec(
        dataset="memory",
        period={"start": "2000-01-01", "end": "2030-01-01"},
        target="realised_variance",
        horizon=horizon,
        models=[{"name": "random_walk"}],  # type: ignore[list-item]
        benchmark="random_walk",
        scheme={"min_train": 10, **scheme},  # type: ignore[arg-type]
    )


def garch_returns(seed: int = 7, n_days: int = 1500, n_assets: int = 2) -> np.ndarray:
    return worlds.garch_world(seed=seed, n_days=n_days, n_assets=n_assets).arrays["ret"]


RET = garch_returns()

# ---------------------------------------------------------------------------- GARCH(1,1)


@pytest.mark.parametrize("horizon", [1, 2, 5, 22])
def test_aggregate_variance_matches_arch_forecast(horizon: int) -> None:
    """Reference: ``arch``'s own analytic forecast, ``forecast(horizon=h).variance``, summed
    over the horizon (arch 9; data in percent, so variances are divided by 100^2)."""
    r = RET[:, 0]
    res = arch_model(100 * r, mean="zero", vol="garch", p=1, q=1, rescale=False).fit(disp="off")
    reference = float(res.forecast(horizon=horizon).variance.iloc[-1].sum()) / 1e4
    est = fit_garch11(r)
    assert est is not None
    omega, alpha, beta, nxt = est
    assert (omega * 1e4, alpha, beta) == pytest.approx(tuple(res.params), rel=1e-12)
    assert nxt * 1e4 == pytest.approx(
        float(res.forecast(horizon=1).variance.iloc[-1, 0]), rel=1e-10
    )
    got = float(garch_aggregate_variance(omega, alpha, beta, nxt, horizon))
    assert got == pytest.approx(reference, rel=1e-9)


def test_aggregate_variance_formula_by_hand_and_by_recursion() -> None:
    # omega = 1, alpha = 0.1, beta = 0.8, sigma2_{t+1} = 4: rho = 0.9, vbar = 10.
    #   k=1: 4 ; k=2: 1 + 0.9 * 4 = 4.6 ; k=3: 1 + 0.9 * 4.6 = 5.14 ; sum = 13.74
    assert float(garch_aggregate_variance(1.0, 0.1, 0.8, 4.0, 1)) == pytest.approx(4.0)
    assert float(garch_aggregate_variance(1.0, 0.1, 0.8, 4.0, 3)) == pytest.approx(13.74)
    rng = np.random.default_rng(0)
    for _ in range(20):
        omega, alpha, beta, s = (
            rng.uniform(0.01, 1),
            rng.uniform(0, 0.3),
            rng.uniform(0, 0.69),
            rng.uniform(0.1, 5),
        )
        e, total = s, 0.0
        for _k in range(10):
            total += e
            e = omega + (alpha + beta) * e
        assert float(garch_aggregate_variance(omega, alpha, beta, s, 10)) == pytest.approx(total)
        # ... and the closed form of the module docstring:
        rho, vbar = alpha + beta, omega / (1 - alpha - beta)
        closed = 10 * vbar + (s - vbar) * (1 - rho**10) / (1 - rho)
        assert total == pytest.approx(closed, rel=1e-10)
    # Started at the unconditional variance, the forecast is h times it.
    assert float(garch_aggregate_variance(1.0, 0.1, 0.8, 10.0, 7)) == pytest.approx(70.0)
    # Integrated case rho = 1: h * s + omega * h (h - 1) / 2 = 3 * 4 + 1 * 3 = 15, with no
    # loss of precision just below one (where the closed form cancels catastrophically).
    assert float(garch_aggregate_variance(1.0, 0.2, 0.8, 4.0, 3)) == pytest.approx(15.0)
    near = float(garch_aggregate_variance(1.0, 0.2, 0.8 - 1e-9, 4.0, 3))
    assert near == pytest.approx(15.0, rel=1e-8)
    # Vectorised over instruments.
    out = garch_aggregate_variance(
        np.array([1.0, 1.0]), np.array([0.1, 0.2]), np.array([0.8, 0.8]), np.array([4.0, 4.0]), 3
    )
    np.testing.assert_allclose(out, [13.74, 15.0])
    with pytest.raises(ValueError):
        garch_aggregate_variance(1.0, 0.1, 0.8, 4.0, 0)


def test_forecaster_filters_forward_with_fixed_parameters() -> None:
    panel = synthetic_panel(RET)
    h, t_fit = 5, 999
    m = Garch11()
    spec = make_spec(h)
    state = m.fit(panel.view(t_fit), spec, 0)
    assert state.fit_index == t_fit
    for i in range(2):
        est = fit_garch11(RET[: t_fit + 1, i])  # the fit saw bars 0..t_fit only
        assert est is not None
        assert (state.omega[i], state.alpha[i], state.beta[i], state.fit_next[i]) == pytest.approx(
            est, rel=1e-12
        )
    first = m.predict(panel.view(t_fit), state)
    np.testing.assert_allclose(
        first, garch_aggregate_variance(state.omega, state.alpha, state.beta, state.fit_next, h)
    )
    # 40 bars later: sigma2 advanced by hand with the parameters of the fit.
    t = t_fit + 40
    s2 = state.fit_next.copy()
    for k in range(t_fit + 1, t + 1):
        s2 = state.omega + state.alpha * RET[k] ** 2 + state.beta * s2
    later = m.predict(panel.view(t), state)
    np.testing.assert_allclose(
        later, garch_aggregate_variance(state.omega, state.alpha, state.beta, s2, h), rtol=1e-12
    )
    # Independent reference: arch with the parameters fixed at the fit's estimates, run
    # over bars 0..t (its start-up variance differs slightly; it has decayed by now).
    for i in range(2):
        fixed = arch_model(
            100 * RET[: t + 1, i], mean="zero", vol="garch", p=1, q=1, rescale=False
        ).fix([state.omega[i] * 1e4, state.alpha[i], state.beta[i]])
        ref = float(fixed.forecast(horizon=h).variance.iloc[-1].sum()) / 1e4
        assert later[i] == pytest.approx(ref, rel=1e-6)
    # The cursor is only a cache: going back in time gives the same answer as a fresh state.
    back = m.predict(panel.view(t_fit + 10), state)
    fresh = m.predict(panel.view(t_fit + 10), m.fit(panel.view(t_fit), spec, 0))
    np.testing.assert_array_equal(back, fresh)
    np.testing.assert_array_equal(m.predict(panel.view(t), state), later)
    with pytest.raises(ValueError):
        m.predict(panel.view(t_fit - 1), state)


def test_garch_recovers_the_generating_parameters() -> None:
    ret = garch_returns(seed=3, n_days=6000, n_assets=1)
    est = fit_garch11(ret[:, 0])
    assert est is not None
    omega, alpha, beta, _ = est
    # True values 2e-6, 0.08, 0.90; QML standard errors at n = 6000 are about 0.01.
    assert alpha == pytest.approx(0.08, abs=0.03)
    assert beta == pytest.approx(0.90, abs=0.04)
    assert omega / (1 - alpha - beta) == pytest.approx(1e-4, rel=0.25)


def test_garch_gives_no_forecast_when_it_cannot_be_estimated() -> None:
    ret = RET[:400].copy()
    ret[:, 1] = 0.0  # a constant series
    ret[::2, 0] = np.nan  # 200 valid bars, below min_obs
    panel = synthetic_panel(ret)
    m = Garch11(min_obs=250)
    state = m.fit(panel.view(399), make_spec(), 0)
    assert np.isnan(m.predict(panel.view(399), state)).all()
    # Missing bars are skipped by the filter, not treated as zero returns.
    ok = Garch11(min_obs=100)
    st = ok.fit(panel.view(397), make_spec(), 0)
    a = ok.predict(panel.view(397), st)[0]
    b = ok.predict(panel.view(398), st)[0]  # bar 398 is missing: nothing changes
    c = ok.predict(panel.view(399), st)[0]  # bar 399 has a return: the filter advances
    assert np.isfinite(a)
    assert b == a
    assert c != a
    with pytest.raises(ValueError):
        Garch11(min_obs=10)
    assert Garch11().min_history(make_spec()) == 251


# ----------------------------------------------------------------------------------- HAR


def test_trailing_mean_and_har_features_by_hand() -> None:
    x = np.array([[1.0], [2.0], [3.0], [4.0], [np.nan], [6.0]])
    np.testing.assert_array_equal(
        trailing_mean(x, 2)[:, 0], [np.nan, 1.5, 2.5, 3.5, np.nan, np.nan]
    )
    assert np.isnan(trailing_mean(x[:1], 2)).all()
    r = np.array([[0.1], [0.2], [-0.3]])
    f = har_features(r, (1, 2, 3))
    assert f.shape == (3, 1, 3)
    # At the last bar: r^2 = 0.09 ; mean of (0.04, 0.09) ; mean of (0.01, 0.04, 0.09).
    np.testing.assert_allclose(f[2, 0], [0.09, 0.065, 0.14 / 3], rtol=1e-12)


@pytest.mark.parametrize("horizon", [1, 5])
def test_har_coefficients_match_a_direct_ols(horizon: int) -> None:
    """Reference: statsmodels OLS on a design matrix built row by row."""
    t_fit = 899
    panel = synthetic_panel(RET)
    m = Har()
    state = m.fit(panel.view(t_fit), make_spec(horizon), 0)
    for i in range(2):
        sq = RET[:, i] ** 2
        rows, ys = [], []
        for s in range(21, t_fit - horizon + 1):  # label of s ends at s + h <= t_fit
            rows.append([1.0, sq[s], sq[s - 4 : s + 1].mean(), sq[s - 21 : s + 1].mean()])
            ys.append(sq[s + 1 : s + 1 + horizon].sum())
        ref = sm.OLS(np.array(ys), np.array(rows)).fit().params
        np.testing.assert_allclose(state.coef[i], ref, rtol=1e-6)
        assert state.floor[i] == pytest.approx(min(ys))
        t = t_fit + 17
        x = [1.0, sq[t], sq[t - 4 : t + 1].mean(), sq[t - 21 : t + 1].mean()]
        expect = max(float(np.dot(ref, x)), min(ys))
        assert m.predict(panel.view(t), state)[i] == pytest.approx(expect, rel=1e-6)


def test_har_floor_window_and_validation() -> None:
    panel = synthetic_panel(RET)
    m = Har()
    state = m.fit(panel.view(600), make_spec(), 0)
    low = type(state)(np.tile([-1.0, 0.0, 0.0, 0.0], (2, 1)), state.floor)
    np.testing.assert_array_equal(m.predict(panel.view(700), low), state.floor)
    assert (m.predict(panel.view(700), state) > 0).all()
    assert np.isnan(m.predict(panel.view(10), state)).all()  # fewer than 22 bars visible
    # Rolling window: only the last 300 bars enter the regression.
    rolling = m.fit(panel.view(600), make_spec(window="rolling", rolling_size=300), 0)
    alone = m.fit(synthetic_panel(RET[301:601]).view(299), make_spec(), 0)
    np.testing.assert_allclose(rolling.coef, alone.coef, rtol=1e-12)
    # Too little data: no coefficients, no forecast.
    short = m.fit(panel.view(60), make_spec(), 0)
    assert np.isnan(m.predict(panel.view(60), short)).all()
    assert m.min_history(make_spec(5)) == 22 + 5 + 60
    assert m.lags == (1, 5, 22)
    for bad in ({"weekly": 1}, {"weekly": 30}, {"min_obs": 5}):
        with pytest.raises(ValueError):
            Har(**bad)
