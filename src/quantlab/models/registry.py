"""Model registry: the built-in forecasters by name (docs/05-engines.md, "Registry").

``build(ref)`` turns a ``ModelRef`` from a spec into a forecaster, rejecting unknown
names and unknown or invalid hyperparameters. A reference with a ``search`` becomes a
``TunedForecaster`` over every configuration of its grid; only the hyperparameters a
model declares ``tunable`` may be searched, and the naive baselines declare none. ``list_models()`` describes every model,
with a hash of the module that defines it so a stored run can tell whether the model
code has changed since.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
from typing import Any

from quantlab.domain.errors import SpecError
from quantlab.domain.forecast import ForecastSpec, ModelRef
from quantlab.domain.specs import ParamValue
from quantlab.engines.forecast.interface import Forecaster, WindowForecaster
from quantlab.engines.forecast.tuning import TunedForecaster
from quantlab.models.baselines import (
    Ar1,
    Climatology,
    EwmaVariance,
    HistoricalMean,
    RandomWalkVariance,
    ZeroReturn,
)
from quantlab.models.classical import Garch11, Har
from quantlab.models.ml import GradientBoosting

_CLASSES: tuple[type[Forecaster], ...] = (
    ZeroReturn,
    HistoricalMean,
    RandomWalkVariance,
    EwmaVariance,
    Ar1,
    Climatology,
    Garch11,
    Har,
    GradientBoosting,
)

#: name -> factory taking the hyperparameters as keyword arguments.
MODELS: dict[str, type[Forecaster]] = {cls.name: cls for cls in _CLASSES}


def default_params(cls: type[Forecaster]) -> dict[str, Any]:
    if not dataclasses.is_dataclass(cls):
        return {}
    return {f.name: f.default for f in dataclasses.fields(cls)}


def _check_value(name: str, key: str, value: ParamValue, defaults: dict[str, Any]) -> None:
    want = type(defaults[key])
    if isinstance(value, bool) or not isinstance(value, (int, float) if want is float else want):
        raise SpecError(
            f"parameter '{key}' of model '{name}' must be {want.__name__}, got {value!r}"
        )


def _instantiate(cls: type[Forecaster], name: str, params: dict[str, ParamValue]) -> Forecaster:
    try:
        return cls(**params)
    except (TypeError, ValueError) as exc:
        raise SpecError(f"invalid parameters {params} for model '{name}': {exc}") from exc


def tunable_models() -> list[str]:
    return sorted(name for name, cls in MODELS.items() if cls.tunable)


def build(ref: ModelRef) -> Forecaster:
    """Instantiate the model a spec refers to."""
    try:
        cls = MODELS[ref.name]
    except KeyError:
        raise SpecError(f"unknown model '{ref.name}'; available: {sorted(MODELS)}") from None
    defaults = default_params(cls)
    unknown = sorted(set(ref.params) - set(defaults))
    if unknown:
        raise SpecError(
            f"model '{ref.name}' has no parameters {unknown}; it takes {sorted(defaults)}"
        )
    for key, value in ref.params.items():
        _check_value(ref.name, key, value, defaults)
    if ref.search is None:
        return _instantiate(cls, ref.name, ref.params)

    if not cls.tunable or not issubclass(cls, WindowForecaster):
        raise SpecError(
            f"model '{ref.name}' cannot be tuned: it declares no tunable hyperparameters. "
            f"A search is available for: {tunable_models()}"
        )
    not_tunable = sorted(set(ref.search.grid) - set(cls.tunable))
    if not_tunable:
        raise SpecError(
            f"model '{ref.name}' cannot be tuned over {not_tunable}; its tunable "
            f"hyperparameters are {sorted(cls.tunable)}"
        )
    configs = ref.search.candidates()
    candidates: list[WindowForecaster] = []
    for config in configs:
        for key, value in config.items():
            _check_value(ref.name, key, value, defaults)
        model = _instantiate(cls, ref.name, {**ref.params, **config})
        assert isinstance(model, WindowForecaster)
        candidates.append(model)
    return TunedForecaster(tuple(candidates), configs, ref.search)


def build_all(spec: ForecastSpec) -> dict[str, Forecaster]:
    """Every model of a spec, keyed by ``ModelRef.key``; checks each supports the target."""
    out: dict[str, Forecaster] = {}
    for ref in spec.models:
        model = build(ref)
        if spec.target not in model.supported_targets:
            raise SpecError(
                f"model '{ref.name}' does not forecast target '{spec.target}' "
                f"(supports {sorted(model.supported_targets)})"
            )
        out[ref.key] = model
    return out


def code_hash(cls: type[Forecaster]) -> str:
    """SHA-256 of the source of the module defining the model."""
    module = inspect.getmodule(cls)
    assert module is not None
    return hashlib.sha256(inspect.getsource(module).encode("utf-8")).hexdigest()


def list_models() -> list[dict[str, Any]]:
    return [
        {
            "id": name,
            "description": cls.description,
            "supported_targets": sorted(cls.supported_targets),
            "is_baseline": cls.is_baseline,
            "nests": list(cls.nests),
            "default_params": default_params(cls),
            "tunable": list(cls.tunable),
            "module": cls.__module__,
            "code_hash": code_hash(cls),
        }
        for name, cls in sorted(MODELS.items())
    ]
