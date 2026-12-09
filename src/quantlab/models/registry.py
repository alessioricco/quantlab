"""Model registry: the built-in forecasters by name (docs/05-engines.md, "Registry").

``build(ref)`` turns a ``ModelRef`` from a spec into a forecaster, rejecting unknown
names and unknown or invalid hyperparameters. ``list_models()`` describes every model,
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
from quantlab.engines.forecast.interface import Forecaster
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
        want = type(defaults[key])
        if isinstance(value, bool) or not isinstance(
            value, (int, float) if want is float else want
        ):
            raise SpecError(
                f"parameter '{key}' of model '{ref.name}' must be {want.__name__}, got {value!r}"
            )
    try:
        return cls(**ref.params)
    except (TypeError, ValueError) as exc:
        raise SpecError(f"invalid parameters for model '{ref.name}': {exc}") from exc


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
            "module": cls.__module__,
            "code_hash": code_hash(cls),
        }
        for name, cls in sorted(MODELS.items())
    ]
