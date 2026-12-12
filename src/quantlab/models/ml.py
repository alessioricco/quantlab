# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Gradient-boosted trees on a small fixed set of point-in-time lag features.

Model. ``sklearn.ensemble.HistGradientBoostingRegressor`` with squared-error loss: the
histogram-based gradient boosting of Ke et al. (2017), an implementation of Friedman's
(2001) gradient boosting machine.

- Friedman, J. H. (2001), "Greedy Function Approximation: A Gradient Boosting Machine",
  Annals of Statistics 29(5), 1189-1232.
- Ke, G. et al. (2017), "LightGBM: A Highly Efficient Gradient Boosting Decision Tree",
  Advances in Neural Information Processing Systems 30.

One model is fitted on all instruments pooled (rows are instrument-dates). The features
of decision ``t`` use bars up to ``t`` only:

====================  ==============================================================
``ret_lag0..4``       the last five bar returns ``ret[t], ..., ret[t-4]``
``msq_1, _5, _22``    mean squared return over the last 1, 5 and 22 bars
``mom_5, mom_22``     mean return over the last 5 and 22 bars
``last_target``       the last realised h-bar target (bars ``t-h+1 .. t``)
====================  ==============================================================

Labels are the h-bar targets of decisions ``s`` in the training window with
``s + h <= t_fit``. The label is divided by its training standard deviation before
fitting and the forecast multiplied back (boosting is otherwise sensitive to the
tiny scale of daily variances).

Targets. ``return`` and ``realised_variance`` are regressed directly; variance forecasts
are raised to the smallest positive label in the training window. For ``direction`` the
0/1 outcome is regressed with squared error (the Brier score, a proper rule, so the fit
estimates the probability) and the forecast is clipped to ``[0.01, 0.99]``.

Hyperparameters. Fixed in the spec's ``params``, or, for those named in ``tunable``,
searched over a grid inside each training window (``search`` in the spec;
``quantlab.engines.forecast.tuning`` does the cross-validation and explains how it is
counted). The model supports that by fitting on a chosen subset of the training
decisions (``fit_rows``): the label scale and the variance floor are then computed from
that subset alone. Early stopping is off so that no random validation split is drawn;
the fit is seeded with the seed it is passed and runs on a single thread.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import ThreadpoolController

from quantlab.data.pit import PITView
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.interface import WindowForecaster, training_targets
from quantlab.engines.forecast.targets import trailing_target
from quantlab.models.classical import trailing_mean

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
RETURN_LAGS = 5
MEAN_WINDOWS = (5, 22)
FEATURE_NAMES: tuple[str, ...] = (
    *(f"ret_lag{k}" for k in range(RETURN_LAGS)),
    "msq_1",
    *(f"msq_{k}" for k in MEAN_WINDOWS),
    *(f"mom_{k}" for k in MEAN_WINDOWS),
    "last_target",
)
FEATURE_LOOKBACK = max(MEAN_WINDOWS)
# One OpenMP thread for fitting and predicting: results cannot then depend on the number
# of cores, and for training sets of this size it is also many times faster than the
# default thread pool (measured: about 10x for a fit, 20x for a five-row predict).
_THREADS = ThreadpoolController()


def lag_features(ret: FloatArray, target: str, horizon: int) -> FloatArray:
    """``[T, N, F]`` features; row ``t`` uses rows ``<= t`` of ``ret`` only. Entries
    whose lookback is incomplete are NaN (the trees handle missing values)."""
    t, n = ret.shape
    cols: list[FloatArray] = []
    for k in range(RETURN_LAGS):
        lagged = np.full((t, n), np.nan)
        if t > k:
            lagged[k:] = ret[: t - k]
        cols.append(lagged)
    sq = ret * ret
    cols.append(sq)
    cols.extend(trailing_mean(sq, k) for k in MEAN_WINDOWS)
    cols.extend(trailing_mean(ret, k) for k in MEAN_WINDOWS)
    cols.append(trailing_target(ret, target, horizon))
    return np.stack(cols, axis=-1)


@dataclass(frozen=True)
class _GbmState:
    target: str
    horizon: int
    model: HistGradientBoostingRegressor | None
    scale: float
    floor: float


@dataclass(frozen=True)
class GradientBoosting(WindowForecaster):
    max_iter: int = 100
    learning_rate: float = 0.05
    max_depth: int = 3
    min_samples_leaf: int = 50
    l2_regularization: float = 1.0
    min_rows: int = 200

    name: ClassVar[str] = "gbm"
    description: ClassVar[str] = "Pooled gradient-boosted trees on fixed lag features."
    supported_targets: ClassVar[frozenset[str]] = frozenset(
        {"return", "realised_variance", "direction"}
    )
    tunable: ClassVar[tuple[str, ...]] = (
        "max_iter",
        "learning_rate",
        "max_depth",
        "min_samples_leaf",
        "l2_regularization",
    )

    def __post_init__(self) -> None:
        if self.max_iter < 1 or self.max_depth < 1 or self.min_samples_leaf < 1:
            raise ValueError("max_iter, max_depth and min_samples_leaf must be >= 1")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must lie in (0, 1]")
        if self.l2_regularization < 0.0:
            raise ValueError("l2_regularization must be >= 0")
        if self.min_rows < 2 * self.min_samples_leaf:
            raise ValueError("min_rows must be at least twice min_samples_leaf")

    def min_history(self, spec: ForecastSpec) -> int:
        return FEATURE_LOOKBACK + spec.horizon + self.min_rows

    def warmup(self, spec: ForecastSpec) -> int:
        return FEATURE_LOOKBACK

    def fit_rows(
        self, window: FloatArray, spec: ForecastSpec, seed: int, rows: BoolArray
    ) -> _GbmState:
        y = training_targets(window, spec)
        x = lag_features(window, spec.target, spec.horizon)
        ok = np.isfinite(y)
        ok[:FEATURE_LOOKBACK] = False  # rows without a complete feature lookback
        ok &= rows[:, None]
        yy, xx = y[ok], x[ok]
        scale = float(yy.std()) if len(yy) else 0.0
        floor = float("nan")
        if spec.target == "realised_variance" and bool((yy > 0.0).any()):
            floor = float(yy[yy > 0.0].min())
        if len(yy) < self.min_rows or scale <= 0.0:
            return _GbmState(spec.target, spec.horizon, None, 1.0, floor)
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            early_stopping=False,  # pyright: ignore[reportArgumentType]  (stub says str)
            random_state=seed,
        )
        with _THREADS.limit(limits=1, user_api="openmp"):
            model.fit(xx, yy / scale)
        return _GbmState(spec.target, spec.horizon, model, scale, floor)

    @staticmethod
    def _forecast(state: _GbmState, x: FloatArray) -> FloatArray:
        """Forecasts for feature rows ``[M, F]``; NaN where the model or the current bar
        is missing."""
        out = np.full(x.shape[0], np.nan)
        if state.model is None:
            return out
        have = np.isfinite(x[:, 0])  # no forecast for an instrument without a current bar
        if bool(have.any()):
            with _THREADS.limit(limits=1, user_api="openmp"):
                pred = state.model.predict(x[have])
            out[have] = np.asarray(pred, dtype=np.float64) * state.scale
        if state.target == "realised_variance":
            out = np.where(np.isfinite(out), np.maximum(out, state.floor), np.nan)
        elif state.target == "direction":
            out = np.where(np.isfinite(out), np.clip(out, 0.01, 0.99), np.nan)
        return out

    def predict_rows(
        self, window: FloatArray, spec: ForecastSpec, state: _GbmState, rows: BoolArray
    ) -> FloatArray:
        out = np.full(window.shape, np.nan)
        use = rows.copy()
        use[: max(FEATURE_LOOKBACK, state.horizon)] = False  # as predict: needs the lookback
        if state.model is None or not bool(use.any()):
            return out
        x = lag_features(window, state.target, state.horizon)[use]  # [R, N, F]
        out[use] = self._forecast(state, x.reshape(-1, x.shape[-1])).reshape(x.shape[:2])
        return out

    def predict(self, view: PITView, state: _GbmState) -> FloatArray:
        need = max(FEATURE_LOOKBACK, state.horizon) + 1
        r = view.returns(need)
        n = r.shape[1]
        if state.model is None or r.shape[0] < need:
            return np.full(n, np.nan)
        return self._forecast(state, lag_features(r, state.target, state.horizon)[-1])
