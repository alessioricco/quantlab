# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Classical volatility models: GARCH(1,1) and a HAR-style realised-variance regression.

GARCH(1,1)
----------
Bollerslev, T. (1986), "Generalized Autoregressive Conditional Heteroskedasticity",
Journal of Econometrics 31(3), 307-327. With zero conditional mean,

    ``r_t = sigma_t * z_t``,  ``sigma2_t = omega + alpha * r_{t-1}**2 + beta * sigma2_{t-1}``.

Parameters are estimated per instrument by Gaussian quasi-maximum likelihood with the
``arch`` package (``arch_model(mean="zero", vol="garch", p=1, q=1)``) on the training
window's returns, scaled by 100 for the optimiser and converted back.

Multi-step forecast. Since ``E_t[r_{t+k}**2] = E_t[sigma2_{t+k}]`` and, for ``k >= 2``,
``E_t[sigma2_{t+k}] = omega + (alpha + beta) * E_t[sigma2_{t+k-1}]``, with
``rho = alpha + beta`` and ``s = sigma2_{t+1}`` (known at ``t``):

    ``E_t[sigma2_{t+k}] = vbar + rho**(k-1) * (s - vbar)``,   ``vbar = omega / (1 - rho)``,

    ``E_t[sum_{k=1..h} r_{t+k}**2] = h * vbar + (s - vbar) * (1 - rho**h) / (1 - rho)``   (rho < 1),

and in the integrated limit ``rho = 1``: ``h * s + omega * h * (h - 1) / 2``.
The closed form loses precision when ``rho`` is very close to one (``vbar`` explodes and
the two terms cancel), which fitted models often are, so the code sums the recursion
``E_t[sigma2_{t+k}] = omega + rho * E_t[sigma2_{t+k-1}]`` directly; a test checks that it
equals the closed form.
This is the forecast of the h-bar realised variance (returns are serially uncorrelated
with zero mean under the model). A test checks it against the sum of ``arch``'s own
``forecast(horizon=h).variance``.

Between refits the parameters are held fixed and the variance filter is advanced with
each new return, so ``sigma2_{t+1}`` always conditions on everything known at ``t``.
Missing bars are skipped (the filter is not advanced). An instrument whose estimation
fails or has too few observations gets no forecast (NaN) until the next refit.

HAR
---
Corsi, F. (2009), "A Simple Approximate Long-Memory Model of Realized Volatility",
Journal of Financial Econometrics 7(2), 174-196: realised variance regressed on its own
daily, weekly (5-bar) and monthly (22-bar) averages,

    ``RV_{t+1..t+h} = c + b_d * RV_t^(1) + b_w * RV_t^(5) + b_m * RV_t^(22) + e``,

estimated by OLS per instrument as a direct h-step regression. **HAR-style**, not
Corsi's model proper: Corsi uses realised variance from intraday returns, while with one
return per bar the only available measure is the squared bar return, a much noisier
proxy (``RV_t^(k)`` here is the mean squared return over the last ``k`` bars). Negative
fitted forecasts are raised to the smallest positive target in the training window.

Hyperparameters are fixed in the spec; nothing is tuned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from arch import arch_model
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.interface import (
    Forecaster,
    WindowForecaster,
    training_targets,
    training_window,
)
from quantlab.models.baselines import ols, positive_floor

FloatArray = NDArray[np.float64]
_SCALE = 100.0  # returns are fitted in percent; arch's optimiser is tuned for that scale


def garch_aggregate_variance(
    omega: FloatArray | float,
    alpha: FloatArray | float,
    beta: FloatArray | float,
    sigma2_next: FloatArray | float,
    horizon: int,
) -> FloatArray:
    """Expected sum of the next ``horizon`` squared returns under GARCH(1,1), given the
    one-step-ahead variance ``sigma2_next`` (formula in the module docstring; computed
    by summing the forecast recursion, which is exact for any ``alpha + beta``)."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    w = np.asarray(omega, dtype=np.float64)
    rho = np.asarray(alpha, dtype=np.float64) + np.asarray(beta, dtype=np.float64)
    step = np.asarray(sigma2_next, dtype=np.float64) + 0.0 * (w + rho)  # broadcast
    total = np.zeros_like(step)
    for _ in range(horizon):
        total = total + step
        step = w + rho * step
    return np.asarray(total, dtype=np.float64)


def fit_garch11(returns: FloatArray) -> tuple[float, float, float, float] | None:
    """QML estimates ``(omega, alpha, beta, sigma2_next)`` in the units of ``returns``,
    where ``sigma2_next`` is the conditional variance of the bar after the sample.
    ``None`` if estimation fails or gives unusable parameters."""
    scaled = _SCALE * returns
    try:
        res = arch_model(
            scaled, mean="zero", vol="garch", p=1, q=1, dist="normal", rescale=False
        ).fit(disp="off", show_warning=False)
        params = np.asarray(res.params, dtype=np.float64)  # order: omega, alpha[1], beta[1]
        omega, alpha, beta = float(params[0]), float(params[1]), float(params[2])
        last = float(np.asarray(res.conditional_volatility, dtype=np.float64)[-1]) ** 2
    except Exception:  # arch raises several unrelated types on degenerate data
        return None
    nxt = omega + alpha * float(scaled[-1]) ** 2 + beta * last
    vals = np.array([omega, alpha, beta, nxt])
    if not bool(np.isfinite(vals).all()) or omega < 0 or alpha < 0 or beta < 0 or nxt <= 0:
        return None
    return omega / _SCALE**2, alpha, beta, nxt / _SCALE**2


@dataclass
class GarchState:
    """Parameters per instrument and the position of the variance filter.

    ``fit_next`` is ``sigma2`` for bar ``fit_index + 1``; ``cur_next`` the same for bar
    ``cur_index + 1`` after advancing the filter. The cursor is a cache: resetting it to
    the fit position and re-advancing gives the same numbers.
    """

    horizon: int
    omega: FloatArray
    alpha: FloatArray
    beta: FloatArray
    fit_index: int
    fit_next: FloatArray
    cur_index: int
    cur_next: FloatArray


@dataclass(frozen=True)
class Garch11(Forecaster):
    min_obs: int = 250

    name: ClassVar[str] = "garch11"
    description: ClassVar[str] = "GARCH(1,1), Gaussian QML per instrument, h-bar aggregate."
    is_baseline = True  # a standard volatility benchmark; see BASELINE_TARGETS
    supported_targets: ClassVar[frozenset[str]] = frozenset({"realised_variance"})

    def __post_init__(self) -> None:
        if self.min_obs < 50:
            raise ValueError("min_obs must be >= 50 for a GARCH(1,1) fit")

    def min_history(self, spec: ForecastSpec) -> int:
        return self.min_obs + 1

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> GarchState:
        window = training_window(view, spec)
        n = window.shape[1]
        omega, alpha, beta, nxt = (np.full(n, np.nan) for _ in range(4))
        for i in range(n):
            r = window[:, i]
            r = r[np.isfinite(r)]
            if len(r) < self.min_obs or float(np.ptp(r)) <= 0.0:
                continue
            est = fit_garch11(r)
            if est is not None:
                omega[i], alpha[i], beta[i], nxt[i] = est
        return GarchState(spec.horizon, omega, alpha, beta, view.index, nxt, view.index, nxt.copy())

    def predict(self, view: PITView, state: GarchState) -> FloatArray:
        t = view.index
        if t < state.fit_index:
            raise ValueError("predict called before the fit time of this state")
        if t < state.cur_index:
            state.cur_index, state.cur_next = state.fit_index, state.fit_next.copy()
        steps = t - state.cur_index
        if steps > 0:
            new = view.returns(steps)
            cur = state.cur_next
            for k in range(steps):
                r = new[k]
                cur = np.where(
                    np.isfinite(r), state.omega + state.alpha * r * r + state.beta * cur, cur
                )
            state.cur_index, state.cur_next = t, cur
        out = garch_aggregate_variance(
            state.omega, state.alpha, state.beta, state.cur_next, state.horizon
        )
        return np.where(np.isfinite(out) & (out > 0.0), out, np.nan)


def trailing_mean(x: FloatArray, k: int) -> FloatArray:
    """``[T, N]``: mean of rows ``t-k+1 .. t`` (NaN for the first ``k - 1`` rows and for
    any window with a missing value). Each window is summed on its own, so a value does
    not depend on where the array starts."""
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.shape[0] >= k:
        out[k - 1 :] = sliding_window_view(x, k, axis=0).mean(axis=-1)
    return out


def har_features(ret: FloatArray, lags: tuple[int, ...]) -> FloatArray:
    """``[T, N, len(lags)]``: mean squared return over the last ``k`` bars for each lag."""
    sq = ret * ret
    return np.stack([trailing_mean(sq, k) for k in lags], axis=-1)


@dataclass(frozen=True)
class _HarState:
    coef: FloatArray  # [N, 1 + len(lags)], intercept first
    floor: FloatArray


@dataclass(frozen=True)
class Har(WindowForecaster):
    weekly: int = 5
    monthly: int = 22
    min_obs: int = 60

    name: ClassVar[str] = "har"
    description: ClassVar[str] = "HAR-style regression on 1/5/22-bar mean squared returns."
    is_baseline = True  # a standard volatility benchmark; see BASELINE_TARGETS
    supported_targets: ClassVar[frozenset[str]] = frozenset({"realised_variance"})
    #: The lag structure may be searched inside each training window when HAR is a
    #: candidate model; as the benchmark it is always fixed.
    tunable: ClassVar[tuple[str, ...]] = ("weekly", "monthly")

    def __post_init__(self) -> None:
        if not 1 < self.weekly < self.monthly:
            raise ValueError("need 1 < weekly < monthly")
        if self.min_obs < 10:
            raise ValueError("min_obs must be >= 10")

    @property
    def lags(self) -> tuple[int, ...]:
        return (1, self.weekly, self.monthly)

    def min_history(self, spec: ForecastSpec) -> int:
        return self.monthly + spec.horizon + self.min_obs

    def warmup(self, spec: ForecastSpec) -> int:
        return self.monthly - 1

    def fit_rows(
        self, window: FloatArray, spec: ForecastSpec, seed: int, rows: NDArray[np.bool_]
    ) -> _HarState:
        y = np.where(rows[:, None], training_targets(window, spec), np.nan)
        x = har_features(window, self.lags)
        n, k = window.shape[1], len(self.lags)
        coef = np.full((n, k + 1), np.nan)
        for i in range(n):
            ok = np.isfinite(y[:, i]) & np.isfinite(x[:, i, :]).all(axis=1)
            if int(ok.sum()) < self.min_obs:
                continue
            design = np.column_stack([np.ones(int(ok.sum())), x[ok, i, :]])
            coef[i] = ols(design, y[ok, i])
        return _HarState(coef, positive_floor(y))

    def predict_rows(
        self, window: FloatArray, spec: ForecastSpec, state: _HarState, rows: NDArray[np.bool_]
    ) -> FloatArray:
        x = har_features(window, self.lags)  # [L, N, k]; NaN before a complete lookback
        out = state.coef[:, 0] + (state.coef[:, 1:] * x).sum(axis=-1)
        out = np.where(np.isfinite(out), np.maximum(out, state.floor), np.nan)
        return np.where(rows[:, None], out, np.nan)

    def predict(self, view: PITView, state: _HarState) -> FloatArray:
        r = view.returns(self.monthly)
        if r.shape[0] < self.monthly:
            return np.full(r.shape[1], np.nan)
        x = har_features(r, self.lags)[-1]  # [N, k]
        out = state.coef[:, 0] + (state.coef[:, 1:] * x).sum(axis=1)
        return np.where(np.isfinite(out), np.maximum(out, state.floor), np.nan)
