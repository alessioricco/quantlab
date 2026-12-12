# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Quantile (distribution) forecasts of the h-bar return, target ``return_quantiles``.

Each model returns, per instrument, the forecast quantiles of the compounded h-bar return
at the spec's ``quantile_levels`` (shape ``[N, Q]``, non-decreasing along the levels;
NaN rows where there is no forecast). They are scored with the quantile score
(``engines/forecast/scoring.py``) and checked for calibration by the driver.

* ``historical_quantiles`` (baseline): empirical quantiles of the h-bar returns of the
  training window's labelled decisions. No view of current volatility.
* ``gaussian_ewma``: zero mean, normal quantiles with variance ``h * sigma^2``, where
  ``sigma^2`` is the RiskMetrics EWMA of squared daily returns (the ``ewma`` model's
  estimator). Zero mean, because at daily-to-monthly horizons the mean is small against
  the error of estimating it.
* ``gaussian_garch``: normal quantiles with the h-bar variance forecast of a GARCH(1,1)
  fitted by Gaussian QML (the ``garch11`` model, refitted at each refit).
* ``fhs_ewma``: filtered historical simulation (Barone-Adesi, G., Giannopoulos, K. and
  Vosper, L. (1999), "VaR without correlations for portfolios of derivative securities",
  Journal of Futures Markets 19(5), 583-602). Each training decision's h-bar return is
  divided by ``sqrt(h) * sigma_t``, with ``sigma_t`` the EWMA volatility known at that
  decision; the forecast is today's ``sqrt(h) * sigma`` times the empirical quantiles of
  those standardised returns. Fat tails and skew come from the data, the scale from the
  current volatility.

Point in time: every quantity at a decision uses returns up to that decision only;
training labels come from ``training_targets`` (NaN for the last ``h`` rows of the
window, whose outcome is not yet known at the fit time). The trailing EWMA uses the same
fixed lookback at fit and at predict time, so standardisation and rescaling agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy.stats import norm

from quantlab.data.pit import PITView
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.interface import Forecaster, training_targets, training_window
from quantlab.models.classical import Garch11

FloatArray = NDArray[np.float64]
TARGETS: frozenset[str] = frozenset({"return_quantiles"})


def _levels(spec: ForecastSpec) -> FloatArray:
    assert spec.quantile_levels is not None, "return_quantiles specs always carry levels"
    return np.asarray(spec.quantile_levels, dtype=np.float64)


def ewma_variance_rows(ret: FloatArray, lam: float, lookback: int, min_obs: int) -> FloatArray:
    """``[T, N]``: row ``t`` is the EWMA of squared returns over rows ``t-lookback+1 .. t``
    (weights ``lam ** age``, missing bars skipped), NaN with fewer than ``min_obs``
    returns in the window. Uses nothing after row ``t``."""
    t, n = ret.shape
    out = np.full((t, n), np.nan)
    if t == 0:
        return out
    pad = np.vstack([np.full((lookback - 1, n), np.nan), ret])
    win = sliding_window_view(pad, lookback, axis=0)  # [T, N, lookback], newest last
    w = lam ** np.arange(lookback - 1, -1, -1, dtype=np.float64)
    ok = np.isfinite(win)
    num = (np.where(ok, win * win, 0.0) * w).sum(axis=-1)
    den = (ok * w).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok.sum(axis=-1) >= min_obs, num / den, np.nan)


def ewma_variance_last(ret: FloatArray, lam: float, lookback: int, min_obs: int) -> FloatArray:
    """``[N]``: the last row of :func:`ewma_variance_rows`, computed directly (what a
    forecast at the decision needs; ``ret`` holds the rows up to the decision)."""
    r = ret[-lookback:]
    w = lam ** np.arange(r.shape[0] - 1, -1, -1, dtype=np.float64)[:, None]
    ok = np.isfinite(r)
    num = (w * np.where(ok, r * r, 0.0)).sum(axis=0)
    den = (w * ok).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok.sum(axis=0) >= min_obs, num / den, np.nan)


def _empirical(values: FloatArray, levels: FloatArray, min_obs: int) -> FloatArray:
    """``[N, Q]`` empirical quantiles of each column's finite values (NaN rows with fewer
    than ``min_obs``)."""
    n = values.shape[1]
    out = np.full((n, levels.shape[0]), np.nan)
    for i in range(n):
        x = values[np.isfinite(values[:, i]), i]
        if x.shape[0] >= min_obs:
            out[i] = np.quantile(x, levels)
    return out


@dataclass(frozen=True)
class _QuantState:
    quantiles: FloatArray  # [N, Q] (historical) or standardised quantiles (FHS)


@dataclass(frozen=True)
class HistoricalQuantiles(Forecaster):
    min_obs: int = 120

    name: ClassVar[str] = "historical_quantiles"
    description: ClassVar[str] = "Empirical quantiles of past h-bar returns (baseline)."
    supported_targets: ClassVar[frozenset[str]] = TARGETS
    is_baseline: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.min_obs < 20:
            raise ValueError("min_obs must be at least 20")

    def min_history(self, spec: ForecastSpec) -> int:
        return self.min_obs + spec.horizon + 1

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> _QuantState:
        labels = training_targets(training_window(view, spec), spec)
        return _QuantState(_empirical(labels, _levels(spec), self.min_obs))

    def predict(self, view: PITView, state: _QuantState) -> FloatArray:
        return state.quantiles.copy()


@dataclass(frozen=True)
class GaussianEwma(Forecaster):
    lam: float = 0.94
    lookback: int = 500
    min_obs: int = 20

    name: ClassVar[str] = "gaussian_ewma"
    description: ClassVar[str] = "Normal quantiles, zero mean, EWMA variance times the horizon."
    supported_targets: ClassVar[frozenset[str]] = TARGETS

    def __post_init__(self) -> None:
        if not 0.0 < self.lam < 1.0:
            raise ValueError("lam must lie strictly between 0 and 1")
        if self.min_obs < 1 or self.lookback < self.min_obs:
            raise ValueError("need lookback >= min_obs >= 1")

    def min_history(self, spec: ForecastSpec) -> int:
        return self.min_obs + 1

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> tuple[int, FloatArray]:
        return spec.horizon, norm.ppf(_levels(spec))

    def predict(self, view: PITView, state: tuple[int, FloatArray]) -> FloatArray:
        horizon, z = state
        var = ewma_variance_last(view.returns(self.lookback), self.lam, self.lookback, self.min_obs)
        sd = np.where(np.isfinite(var) & (var > 0), np.sqrt(horizon * var), np.nan)
        return sd[:, None] * z[None, :]


@dataclass(frozen=True)
class GaussianGarch(Forecaster):
    min_obs: int = 250

    name: ClassVar[str] = "gaussian_garch"
    description: ClassVar[str] = "Normal quantiles, zero mean, GARCH(1,1) h-bar variance."
    supported_targets: ClassVar[frozenset[str]] = TARGETS

    def _garch(self) -> Garch11:
        return Garch11(min_obs=self.min_obs)

    @staticmethod
    def _variance_spec(spec: ForecastSpec) -> ForecastSpec:
        # GARCH reads only the horizon and scheme; it is asked for the h-bar variance.
        return spec.model_copy(
            update={
                "target": "realised_variance",
                "forecast_type": "point",
                "quantile_levels": None,
            }
        )

    def min_history(self, spec: ForecastSpec) -> int:
        return self._garch().min_history(self._variance_spec(spec))

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> tuple[Any, FloatArray]:
        state = self._garch().fit(view, self._variance_spec(spec), seed)
        return state, norm.ppf(_levels(spec))

    def predict(self, view: PITView, state: tuple[Any, FloatArray]) -> FloatArray:
        garch_state, z = state
        var = np.asarray(self._garch().predict(view, garch_state), dtype=np.float64)
        sd = np.where(np.isfinite(var) & (var > 0), np.sqrt(var), np.nan)
        return sd[:, None] * z[None, :]


@dataclass(frozen=True)
class FhsEwma(Forecaster):
    lam: float = 0.94
    lookback: int = 500
    min_obs: int = 250

    name: ClassVar[str] = "fhs_ewma"
    description: ClassVar[str] = "Filtered historical simulation: EWMA-standardised past returns."
    supported_targets: ClassVar[frozenset[str]] = TARGETS

    def __post_init__(self) -> None:
        if not 0.0 < self.lam < 1.0:
            raise ValueError("lam must lie strictly between 0 and 1")
        if self.min_obs < 50 or self.lookback < 20:
            raise ValueError("need min_obs >= 50 and lookback >= 20")

    def min_history(self, spec: ForecastSpec) -> int:
        return self.min_obs + spec.horizon + 21

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> tuple[int, _QuantState]:
        window = training_window(view, spec)
        labels = training_targets(window, spec)  # [L, N]; NaN for the last h rows
        var = ewma_variance_rows(window, self.lam, self.lookback, 20)  # known at each row
        with np.errstate(invalid="ignore", divide="ignore"):
            z = labels / np.sqrt(spec.horizon * var)
        z = np.where(np.isfinite(z), z, np.nan)
        return spec.horizon, _QuantState(_empirical(z, _levels(spec), self.min_obs))

    def predict(self, view: PITView, state: tuple[int, _QuantState]) -> FloatArray:
        horizon, qs = state
        var = ewma_variance_last(view.returns(self.lookback), self.lam, self.lookback, 20)
        sd = np.where(np.isfinite(var) & (var > 0), np.sqrt(horizon * var), np.nan)
        return sd[:, None] * qs.quantiles


__all__ = ["FhsEwma", "GaussianEwma", "GaussianGarch", "HistoricalQuantiles"]
