# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Naive baselines: the comparisons without which a forecasting claim means nothing
(docs/05-engines.md, "Baselines (always included)").

All parameters are estimated at fit times from the training window the scheme defines
(``quantlab.engines.forecast.interface.training_window``); conditioning information (the
latest returns) is read at each decision time. Every model works per instrument.

=================  ====================  ==============================================
name               targets               forecast at decision ``t`` for bars t+1..t+h
=================  ====================  ==============================================
``zero``           return                ``0``
``historical_mean``  return, variance    mean of the training-window targets
``random_walk``    variance              the last realised h-bar variance,
                                         ``sum_{k=0..h-1} ret[t-k]**2``
``ewma``           variance              ``h * sigma2_t`` with the RiskMetrics EWMA
``ar1``            return, variance      ``c + phi * y_t`` with ``y_t`` the last realised
                                         h-bar target (bars t-h+1..t), OLS on the window
``climatology``    direction             share of positive h-bar returns in the window
=================  ====================  ==============================================

Sources
-------
- Historical-mean benchmark for returns: Welch, I. and Goyal, A. (2008), "A Comprehensive
  Look at the Empirical Performance of Equity Premium Prediction", Review of Financial
  Studies 21(4), 1455-1508; Campbell, J. Y. and Thompson, S. B. (2008), Review of
  Financial Studies 21(4), 1509-1531.
- EWMA variance: J.P. Morgan/Reuters (1996), "RiskMetrics Technical Document", 4th ed.:
  ``sigma2_{t+1|t} = lambda * sigma2_{t|t-1} + (1 - lambda) * r_t**2`` with
  ``lambda = 0.94`` for daily data. Here the recursion is written as its equivalent
  weighted average over a finite lookback, ``sum_j w_j r_{t-j}**2 / sum_j w_j`` with
  ``w_j = lambda**j`` (the weights are renormalised, so no start-up value is needed and
  the forecast does not depend on where the panel begins). The term structure is flat:
  the h-bar forecast is ``h`` times the one-bar variance.
- Climatological frequency as the reference probability forecast: Brier, G. W. (1950),
  Monthly Weather Review 78(1), 1-3; Murphy, A. H. (1973), "A New Vector Partition of
  the Probability Score", Journal of Applied Meteorology 12(4), 595-600.

Variance forecasts must be strictly positive (QLIKE is undefined otherwise). A model
with no usable positive forecast returns NaN ("no forecast") for that instrument and the
cell drops out of the common evaluation sample; the result reports each model's coverage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.interface import Forecaster, training_targets, training_window
from quantlab.engines.forecast.targets import trailing_target

FloatArray = NDArray[np.float64]


def column_mean(x: FloatArray, *, min_obs: int = 1) -> FloatArray:
    """Mean of the finite entries of each column; NaN with fewer than ``min_obs``."""
    ok = np.isfinite(x)
    count = ok.sum(axis=0)
    total = np.where(ok, x, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count >= max(min_obs, 1), total / count, np.nan)


def ols(x: FloatArray, y: FloatArray) -> FloatArray:
    """Least-squares coefficients of ``y`` on the columns of ``x`` (no intercept added)."""
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return np.asarray(beta, dtype=np.float64)


def positive_floor(y: FloatArray) -> FloatArray:
    """Smallest strictly positive finite value of each column (NaN if there is none).

    Regression forecasts of a variance can come out negative; they are raised to this
    floor, the smallest variance seen in the training window.
    """
    masked = np.where(np.isfinite(y) & (y > 0.0), y, np.inf)
    low = masked.min(axis=0) if y.shape[0] else np.full(y.shape[1], np.inf)
    return np.where(np.isfinite(low), low, np.nan)


@dataclass(frozen=True)
class _ConstState:
    value: FloatArray


@dataclass(frozen=True)
class ZeroReturn(Forecaster):
    name: ClassVar[str] = "zero"
    description: ClassVar[str] = "Zero return (no drift, no predictability)."
    supported_targets: ClassVar[frozenset[str]] = frozenset({"return"})
    is_baseline: ClassVar[bool] = True

    def min_history(self, spec: ForecastSpec) -> int:
        return 1

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> _ConstState:
        return _ConstState(np.zeros(len(view.instruments)))

    def predict(self, view: PITView, state: _ConstState) -> FloatArray:
        return state.value.copy()


@dataclass(frozen=True)
class HistoricalMean(Forecaster):
    """Mean of the h-bar targets in the training window (labels ending by the fit time)."""

    min_obs: int = 20

    name: ClassVar[str] = "historical_mean"
    description: ClassVar[str] = "Mean of the target over the training window."
    supported_targets: ClassVar[frozenset[str]] = frozenset({"return", "realised_variance"})
    is_baseline: ClassVar[bool] = True
    nests: ClassVar[tuple[str, ...]] = ("zero",)

    def __post_init__(self) -> None:
        if self.min_obs < 1:
            raise ValueError("min_obs must be >= 1")

    def min_history(self, spec: ForecastSpec) -> int:
        return self.min_obs + spec.horizon

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> _ConstState:
        y = training_targets(training_window(view, spec), spec)
        mean = column_mean(y, min_obs=self.min_obs)
        if spec.target == "realised_variance":
            mean = np.where(mean > 0.0, mean, np.nan)
        return _ConstState(mean)

    def predict(self, view: PITView, state: _ConstState) -> FloatArray:
        return state.value.copy()


@dataclass(frozen=True)
class _HorizonState:
    horizon: int


@dataclass(frozen=True)
class RandomWalkVariance(Forecaster):
    """No-change forecast: the h-bar realised variance of the last h bars."""

    name: ClassVar[str] = "random_walk"
    description: ClassVar[str] = "Last realised h-bar variance (no-change forecast)."
    supported_targets: ClassVar[frozenset[str]] = frozenset({"realised_variance"})
    is_baseline: ClassVar[bool] = True

    def min_history(self, spec: ForecastSpec) -> int:
        return spec.horizon + 1

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> _HorizonState:
        return _HorizonState(spec.horizon)

    def predict(self, view: PITView, state: _HorizonState) -> FloatArray:
        r = view.returns(state.horizon)
        if r.shape[0] < state.horizon:
            return np.full(r.shape[1], np.nan)
        last = (r * r).sum(axis=0)
        return np.where(last > 0.0, last, np.nan)


@dataclass(frozen=True)
class EwmaVariance(Forecaster):
    """RiskMetrics exponentially weighted variance, flat term structure."""

    lam: float = 0.94
    lookback: int = 500
    min_obs: int = 20

    name: ClassVar[str] = "ewma"
    description: ClassVar[str] = "RiskMetrics EWMA variance (lambda 0.94), times the horizon."
    supported_targets: ClassVar[frozenset[str]] = frozenset({"realised_variance"})
    is_baseline: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if not 0.0 < self.lam < 1.0:
            raise ValueError("lam must lie strictly between 0 and 1")
        if self.min_obs < 1 or self.lookback < self.min_obs:
            raise ValueError("need lookback >= min_obs >= 1")

    def min_history(self, spec: ForecastSpec) -> int:
        return self.min_obs + 1

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> _HorizonState:
        return _HorizonState(spec.horizon)

    def one_bar_variance(self, r: FloatArray) -> FloatArray:
        """EWMA of squared returns over the rows of ``r`` (last row newest)."""
        rows = r.shape[0]
        w = self.lam ** np.arange(rows - 1, -1, -1, dtype=np.float64)[:, None]
        ok = np.isfinite(r)
        num = (w * np.where(ok, r * r, 0.0)).sum(axis=0)
        den = (w * ok).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(ok.sum(axis=0) >= self.min_obs, num / den, np.nan)

    def predict(self, view: PITView, state: _HorizonState) -> FloatArray:
        var = self.one_bar_variance(view.returns(self.lookback))
        return np.where(var > 0.0, state.horizon * var, np.nan)


@dataclass(frozen=True)
class _Ar1State:
    target: str
    horizon: int
    const: FloatArray
    slope: FloatArray
    floor: FloatArray


@dataclass(frozen=True)
class Ar1(Forecaster):
    """Direct h-step AR(1) on the target: ``y_{s} = c + phi * x_s + e`` where ``y_s`` is
    the target of decision ``s`` (bars s+1..s+h) and ``x_s`` the last realised target at
    ``s`` (bars s-h+1..s). OLS per instrument on the training window; for ``h > 1`` the
    observations overlap, which leaves the coefficients consistent."""

    min_obs: int = 30

    name: ClassVar[str] = "ar1"
    description: ClassVar[str] = "AR(1) on the h-bar target, OLS per instrument."
    supported_targets: ClassVar[frozenset[str]] = frozenset({"return", "realised_variance"})
    is_baseline: ClassVar[bool] = True
    nests: ClassVar[tuple[str, ...]] = ("historical_mean", "zero")

    def __post_init__(self) -> None:
        if self.min_obs < 3:
            raise ValueError("min_obs must be >= 3")

    def min_history(self, spec: ForecastSpec) -> int:
        return self.min_obs + 2 * spec.horizon

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> _Ar1State:
        window = training_window(view, spec)
        y = training_targets(window, spec)
        x = trailing_target(window, spec.target, spec.horizon)
        n = window.shape[1]
        const, slope = np.full(n, np.nan), np.full(n, np.nan)
        for i in range(n):
            ok = np.isfinite(y[:, i]) & np.isfinite(x[:, i])
            if int(ok.sum()) < self.min_obs:
                continue
            xi = x[ok, i]
            if float(np.ptp(xi)) <= 0.0:
                continue
            const[i], slope[i] = ols(np.column_stack([np.ones(len(xi)), xi]), y[ok, i])
        floor = positive_floor(y) if spec.target == "realised_variance" else np.full(n, np.nan)
        return _Ar1State(spec.target, spec.horizon, const, slope, floor)

    def predict(self, view: PITView, state: _Ar1State) -> FloatArray:
        r = view.returns(state.horizon)
        x = trailing_target(r, state.target, state.horizon)[-1]
        out = state.const + state.slope * x
        if state.target == "realised_variance":
            out = np.where(np.isfinite(out), np.maximum(out, state.floor), np.nan)
        return out


@dataclass(frozen=True)
class Climatology(Forecaster):
    """Probability of a positive h-bar return = its frequency in the training window."""

    min_obs: int = 20

    name: ClassVar[str] = "climatology"
    description: ClassVar[str] = "Frequency of positive h-bar returns in the training window."
    supported_targets: ClassVar[frozenset[str]] = frozenset({"direction"})
    is_baseline: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.min_obs < 1:
            raise ValueError("min_obs must be >= 1")

    def min_history(self, spec: ForecastSpec) -> int:
        return self.min_obs + spec.horizon

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> _ConstState:
        y = training_targets(training_window(view, spec), spec)
        return _ConstState(column_mean(y, min_obs=self.min_obs))

    def predict(self, view: PITView, state: _ConstState) -> FloatArray:
        return state.value.copy()
