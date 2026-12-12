# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The ``forecast`` signal: a registered forecasting model, walked forward inside a
backtest, so a forecast's economic value can be tested net of costs (docs/05-engines.md,
"Economic value").

Parameters (``SignalSpec.params``)::

    model        registered model name ("garch11", "ewma", "gbm", "custom:<hash>", ...)
    target       "realised_variance" | "direction" | "return"
    horizon      bars ahead the model forecasts (default 1)
    min_train    bars of history before the first fit (default 252)
    refit_every  decisions between refits (default 21)
    window       "expanding" | "rolling"; rolling_size (bars) when rolling
    deadband     direction only: |p - 0.5| below this scores 0 (flat); default 0
    seed         seed of the forecast spec the model is fitted under (default 0)
    model.<name> a hyperparameter of the model, e.g. "model.lam": 0.94

The score at each decision:

* ``realised_variance``: the forecast **annualised volatility**,
  ``sqrt(variance / horizon * periods_per_year)``, which rule ``vol_target`` reads;
* ``direction``: ``p - 0.5`` (``p`` the forecast probability of a positive h-bar
  return), set to 0 inside the dead band; with rule ``sign`` this is long, short or flat;
* ``return``: the forecast h-bar return.

How it stays honest. The model sees only the point-in-time view the backtest engine
passes at each decision. It is fitted on the first decision and again every
``refit_every`` decisions, exactly as the forecast engine's walk-forward does (same
training window, same seed: ``derive_seed(seed, key)``), and predicts from the latest fit
in between. A test checks the scores equal the forecast engine's forecasts bit for bit,
and a perturbation test checks that data after a date cannot change any score before it.
The fitting state lives in a scorer the engine creates afresh for every run
(``SignalDef.start``). The model, its hyperparameters and the scheme are signal
parameters, so they are part of the spec hash: another model is another counted trial.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.errors import SpecError
from quantlab.domain.forecast import ForecastSpec, ModelRef, SchemeSpec
from quantlab.domain.specs import ParamValue
from quantlab.engines.backtest import signals
from quantlab.engines.backtest.signals import Params, Scorer, SignalDef
from quantlab.engines.forecast.driver import derive_seed
from quantlab.engines.forecast.interface import Forecaster
from quantlab.models import registry

FloatArray = NDArray[np.float64]
MODEL_PREFIX = "model."
BENCHMARK = {"realised_variance": "random_walk", "direction": "climatology", "return": "zero"}
DEFAULTS: dict[str, ParamValue] = {
    "model": "ewma",
    "target": "realised_variance",
    "horizon": 1,
    "min_train": 252,
    "refit_every": 21,
    "window": "expanding",
    "rolling_size": 0,
    "deadband": 0.0,
    "seed": 0,
}


def _int(params: Params, key: str, minimum: int) -> int:
    v = params[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or int(v) < minimum:
        raise SpecError(f"forecast signal: '{key}' must be an integer >= {minimum}, got {v!r}")
    return int(v)


def forecast_setup(params: Params) -> tuple[ForecastSpec, str]:
    """The forecast spec the model is fitted under, and the model's key in it.
    Parameters not given take their defaults."""
    params = {**DEFAULTS, **params}
    target = str(params["target"])
    if target not in BENCHMARK:
        raise SpecError(f"forecast signal: target must be one of {sorted(BENCHMARK)}")
    window = str(params["window"])
    rolling = _int(params, "rolling_size", 0)
    if window == "rolling" and rolling < 10:
        raise SpecError("forecast signal: window 'rolling' needs rolling_size >= 10")
    deadband = params["deadband"]
    if (
        isinstance(deadband, bool)
        or not isinstance(deadband, (int, float))
        or not 0 <= deadband < 0.5
    ):
        raise SpecError("forecast signal: deadband must be a number in [0, 0.5)")
    hyper = {k[len(MODEL_PREFIX) :]: v for k, v in params.items() if k.startswith(MODEL_PREFIX)}
    ref = ModelRef(name=str(params["model"]), params=hyper)
    bench = BENCHMARK[target]
    models = (ref,) if ref.key == bench else (ModelRef(name=bench), ref)
    spec = ForecastSpec(
        dataset="forecast-signal",
        period={"start": "1970-01-01", "end": "2200-01-01"},  # type: ignore[arg-type]
        target=target,  # type: ignore[arg-type]
        horizon=_int(params, "horizon", 1),
        models=models,
        benchmark=bench,
        scheme=SchemeSpec(
            min_train=_int(params, "min_train", 10),
            refit_every=_int(params, "refit_every", 1),
            window=window,  # type: ignore[arg-type]
            rolling_size=rolling if window == "rolling" else None,
        ),
        forecast_type="probability" if target == "direction" else "point",
        seed=_int(params, "seed", 0),
    )
    return spec, ref.key


def _model(spec: ForecastSpec, key: str) -> Forecaster:
    ref = next(m for m in spec.models if m.key == key)
    model = registry.build(ref)
    if spec.target not in model.supported_targets:
        raise SpecError(
            f"forecast signal: model '{ref.name}' does not forecast '{spec.target}' "
            f"(it supports {sorted(model.supported_targets)})"
        )
    return model


def history_needed(params: Params) -> int:
    spec, key = forecast_setup(params)
    return max(spec.scheme.min_train, _model(spec, key).min_history(spec))


def to_score(
    raw: FloatArray, spec: ForecastSpec, params: Params, periods_per_year: float
) -> FloatArray:
    """Turn the model's forecasts into the scores described in the module docstring."""
    out = np.asarray(raw, dtype=np.float64)
    if spec.target == "realised_variance":
        with np.errstate(invalid="ignore"):
            return np.where(
                np.isfinite(out) & (out > 0), np.sqrt(out / spec.horizon * periods_per_year), np.nan
            )
    if spec.target == "direction":
        edge = out - 0.5
        band = float(params.get("deadband", 0.0))  # type: ignore[arg-type]
        return np.where(np.isfinite(edge) & (np.abs(edge) < band), 0.0, edge)
    return out


class ForecastScorer:
    """Walks one model forward through one backtest run (see the module docstring)."""

    def __init__(self, params: Params) -> None:
        self.params = {**DEFAULTS, **params}
        self.spec, self.key = forecast_setup(self.params)
        self.model = _model(self.spec, self.key)
        self.seed = derive_seed(self.spec.seed, self.key)
        self.need = max(self.spec.scheme.min_train, self.model.min_history(self.spec))
        self.state: Any = None
        self.since_fit = 0
        self.last_index = -1

    def forecast(self, view: PITView) -> FloatArray:
        """The model's raw forecast at this decision (NaN before enough history)."""
        if view.index < self.last_index:
            raise SpecError("forecast signal: decisions must come in time order within a run")
        self.last_index = view.index
        if view.index + 1 < self.need:
            return np.full(len(view.instruments), np.nan)
        if self.state is None or self.since_fit >= self.spec.scheme.refit_every:
            self.state = self.model.fit(view, self.spec, self.seed)
            self.since_fit = 0
        self.since_fit += 1
        return np.asarray(self.model.predict(view, self.state), dtype=np.float64)

    def __call__(self, view: PITView, params: Params) -> FloatArray:
        return to_score(self.forecast(view), self.spec, self.params, view.periods_per_year)


def _start(params: Params) -> Scorer:
    return ForecastScorer(params)


def _unstarted(view: PITView, params: Params) -> FloatArray:
    raise SpecError("the forecast signal is stateful: the engine must call its start()")


FORECAST_SIGNAL = SignalDef(
    fn=_unstarted,
    lookback=history_needed,
    features=lambda params: (),
    defaults=dict(DEFAULTS),
    description=(
        "A registered forecasting model walked forward point-in-time: annualised "
        "volatility for a variance target (use rule vol_target), p - 0.5 for direction "
        "(use rule sign), the forecast return otherwise."
    ),
    start=_start,
    open_prefixes=(MODEL_PREFIX,),
)

signals.provide("forecast", FORECAST_SIGNAL)
