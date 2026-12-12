# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The ``Forecaster`` interface (docs/05-engines.md, "Model interface"), adapted to the
panel design of ADR 0002.

A forecaster never receives the panel. The walk-forward driver owns the clock and hands
it a :class:`~quantlab.data.pit.PITView` bound to one decision time:

* ``fit(view, spec, seed)`` is called at a fit decision time ``t_fit``. The view exposes
  nothing knowable after ``t_fit``, so every training label the model can build ends at
  or before ``t_fit`` (the label of decision ``s`` covers bars ``s+1 .. s+h``, so the
  last usable one is ``s = t_fit - h``: the gap equals the horizon by construction).
  Models take their training rows from :func:`training_window`, which applies the
  spec's expanding or rolling scheme.
* ``predict(view, state)`` is called at every decision time ``t >= t_fit`` and returns
  one forecast per instrument for the target over bars ``t+1 .. t+h``: a point forecast
  of the h-bar return or realised variance, or the probability that the h-bar return is
  positive. ``NaN`` means "no forecast". It may use the view (information up to ``t``)
  to update conditioning information, but parameters come from ``state``.

The split is deliberate: *parameters* are estimated at fit times (every
``refit_every`` bars), *conditioning information* (the latest returns) is read at every
decision time.

A :class:`WindowForecaster` can in addition be fitted on a chosen subset of the
training decisions and forecast every decision of the training window. That is what
cross-validation inside a training window needs (``quantlab.engines.forecast.tuning``);
it works on the array the view returned, so it can reach nothing the view does not show.

Fitted states must be plain data (arrays, numbers, dataclasses) so they can be stored.
A state may cache a filter position between consecutive ``predict`` calls, but the
forecast for a given view must not depend on the order of calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.errors import QuantlabError
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.targets import realised_target

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


class ForecastError(QuantlabError):
    """A forecaster broke its contract (wrong shape, impossible value)."""


class Forecaster(ABC):
    """Base class of every forecasting model.

    Class attributes
    ----------------
    name:               registry identifier.
    description:        one line for listings.
    supported_targets:  targets the model can forecast.
    is_baseline:        True for the naive comparisons a benchmark may be chosen from.
    nests:              names of the models this one nests (reduces to them under a
                        parameter restriction). The driver runs the Clark-West test
                        instead of relying on Diebold-Mariano when the benchmark is
                        nested in the model.
    tunable:            hyperparameters a spec may search over inside each training
                        window (empty: the model cannot be tuned).
    """

    name: ClassVar[str]
    description: ClassVar[str] = ""
    supported_targets: ClassVar[frozenset[str]]
    is_baseline: ClassVar[bool] = False
    nests: ClassVar[tuple[str, ...]] = ()
    tunable: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def min_history(self, spec: ForecastSpec) -> int:
        """Bars of history (rows up to and including the decision bar) the model needs
        before its first fit and forecast."""

    @abstractmethod
    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> Any:
        """Estimate parameters from what is knowable at ``view``'s decision time."""

    @abstractmethod
    def predict(self, view: PITView, state: Any) -> FloatArray:
        """One forecast per instrument (shape ``[N]``; NaN = no forecast)."""


class WindowForecaster(Forecaster):
    """A forecaster whose estimation is a function of the training window and of which
    of its decisions may be used as training examples.

    ``fit`` is ``fit_rows`` with every decision allowed, so an implementation has one
    estimation code path and a model fitted on the whole window is the same whether or
    not it was reached through a hyperparameter search.
    """

    def warmup(self, spec: ForecastSpec) -> int:
        """Leading decisions of a window the model cannot use (incomplete lookback)."""
        return 0

    @abstractmethod
    def fit_rows(self, window: FloatArray, spec: ForecastSpec, seed: int, rows: BoolArray) -> Any:
        """Estimate parameters from ``window`` (``[L, N]`` bar returns, as returned by
        :func:`training_window`) using as training examples only the decisions ``s``
        with ``rows[s]`` true. Everything estimated from labels (coefficients, scales,
        floors) must come from those decisions alone."""

    @abstractmethod
    def predict_rows(
        self, window: FloatArray, spec: ForecastSpec, state: Any, rows: BoolArray
    ) -> FloatArray:
        """``[L, N]`` forecasts: row ``s`` is the forecast of decision ``s`` made from
        ``window[: s + 1]`` and ``state``, equal to what ``predict`` returns from a view
        bound to that bar. Only rows with ``rows[s]`` true are read; others may be NaN."""

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> Any:
        window = training_window(view, spec)
        return self.fit_rows(window, spec, seed, np.ones(window.shape[0], dtype=np.bool_))


def training_window(view: PITView, spec: ForecastSpec) -> FloatArray:
    """Bar returns of the training window ending at the view's decision bar.

    ``expanding``: every row from the start of the panel; ``rolling``: the last
    ``rolling_size`` rows. Shape ``[L, N]``; the last row is the decision bar itself.
    """
    if spec.scheme.window == "rolling":
        assert spec.scheme.rolling_size is not None
        return view.returns(spec.scheme.rolling_size)
    return view.returns(view.index + 1)


def training_targets(window: FloatArray, spec: ForecastSpec) -> FloatArray:
    """Labels a model may train on: row ``s`` of the result is the target of decision
    row ``s`` of ``window`` and is NaN for the last ``horizon`` rows, whose targets are
    not yet known at the fit time."""
    return realised_target(window, spec.target, spec.horizon)
