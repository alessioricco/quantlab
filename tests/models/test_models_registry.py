# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Model registry: listing, building, rejection of unknown names and parameters."""

from __future__ import annotations

import hashlib
import inspect
from typing import Any

import numpy as np
import pytest

from quantlab.data.pit import synthetic_panel
from quantlab.domain.errors import SpecError
from quantlab.domain.forecast import BASELINE_TARGETS, ForecastSpec, ModelRef
from quantlab.engines.forecast.interface import Forecaster
from quantlab.models import baselines, classical, distribution, ml, registry

EXPECTED = {
    "zero": baselines,
    "historical_mean": baselines,
    "random_walk": baselines,
    "ewma": baselines,
    "ar1": baselines,
    "climatology": baselines,
    "garch11": classical,
    "har": classical,
    "gbm": ml,
    "historical_quantiles": distribution,
    "gaussian_ewma": distribution,
    "gaussian_garch": distribution,
    "fhs_ewma": distribution,
}


def make_spec(target: str, models: list[dict[str, Any]], benchmark: str) -> ForecastSpec:
    return ForecastSpec(
        dataset="memory",
        period={"start": "2000-01-01", "end": "2030-01-01"},  # type: ignore[arg-type]
        target=target,  # type: ignore[arg-type]
        models=models,  # type: ignore[arg-type]
        benchmark=benchmark,
        forecast_type={"direction": "probability", "return_quantiles": "quantile"}.get(
            target, "point"
        ),
    )


def test_lists_every_model_with_its_declaration_and_code_hash() -> None:
    listed = {m["id"]: m for m in registry.list_models()}
    assert set(listed) == set(EXPECTED) == set(registry.MODELS)
    assert [m["id"] for m in registry.list_models()] == sorted(EXPECTED)
    for name, module in EXPECTED.items():
        entry = listed[name]
        cls = registry.MODELS[name]
        assert cls.name == name
        assert issubclass(cls, Forecaster)
        assert entry["description"]
        assert entry["module"] == module.__name__
        source = inspect.getsource(module).encode()
        assert entry["code_hash"] == hashlib.sha256(source).hexdigest()
        assert set(entry["supported_targets"]) <= {
            "return",
            "realised_variance",
            "direction",
            "return_quantiles",
        }
        assert entry["supported_targets"]
        assert set(entry["nests"]) <= set(EXPECTED)
    assert listed["ewma"]["default_params"] == {"lam": 0.94, "lookback": 500, "min_obs": 20}
    assert listed["zero"]["default_params"] == {}
    assert listed["ar1"]["nests"] == ["historical_mean", "zero"]
    assert listed["historical_mean"]["nests"] == ["zero"]
    assert len({m["code_hash"] for m in listed.values()}) == 4  # one per defining module


def test_baseline_flags_agree_with_the_table_specs_are_validated_against() -> None:
    listed = {m["id"]: m for m in registry.list_models()}
    assert {name for name, m in listed.items() if m["is_baseline"]} == set(BASELINE_TARGETS)
    for name, targets in BASELINE_TARGETS.items():
        assert set(targets) <= set(listed[name]["supported_targets"])
    # Every target has at least one baseline to be measured against.
    for target in ("return", "realised_variance", "direction"):
        assert any(target in t for t in BASELINE_TARGETS.values())


def test_build_applies_parameters() -> None:
    ewma = registry.build(ModelRef(name="ewma", params={"lam": 0.9, "lookback": 100}))
    assert isinstance(ewma, baselines.EwmaVariance)
    assert (ewma.lam, ewma.lookback, ewma.min_obs) == (0.9, 100, 20)
    assert isinstance(registry.build(ModelRef(name="garch11")), classical.Garch11)
    gbm = registry.build(ModelRef(name="gbm", params={"learning_rate": 1, "max_depth": 2}))
    assert isinstance(gbm, ml.GradientBoosting)
    assert (gbm.learning_rate, gbm.max_depth) == (1, 2)


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ({"name": "lstm"}, "unknown model 'lstm'"),
        ({"name": "ewma", "params": {"lambda": 0.9}}, r"no parameters \['lambda'\]"),
        ({"name": "zero", "params": {"drift": 0.1}}, "no parameters"),
        ({"name": "ewma", "params": {"lam": "high"}}, "must be float"),
        ({"name": "ewma", "params": {"lookback": 100.5}}, "must be int"),
        ({"name": "gbm", "params": {"max_depth": True}}, "must be int"),
        ({"name": "ewma", "params": {"lam": 1.5}}, "invalid parameters"),
        ({"name": "har", "params": {"weekly": 40}}, "invalid parameters"),
    ],
)
def test_build_rejects_unknown_names_and_parameters(ref: dict[str, Any], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        registry.build(ModelRef(**ref))


def test_build_all_keys_by_label_and_checks_the_target() -> None:
    spec = make_spec(
        "realised_variance",
        [
            {"name": "random_walk"},
            {"name": "ewma"},
            {"name": "ewma", "label": "ewma_fast", "params": {"lam": 0.8}},
        ],
        "random_walk",
    )
    built = registry.build_all(spec)
    assert list(built) == ["random_walk", "ewma", "ewma_fast"]
    assert built["ewma_fast"].lam == 0.8  # type: ignore[attr-defined]
    bad = make_spec("return", [{"name": "zero"}, {"name": "garch11"}], "zero")
    with pytest.raises(SpecError, match="does not forecast target 'return'"):
        registry.build_all(bad)
    with pytest.raises(SpecError, match="unknown model"):
        registry.build_all(make_spec("return", [{"name": "zero"}, {"name": "nope"}], "zero"))


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_conformance_fit_and_predict_on_synthetic_data(name: str) -> None:
    """Every registered model fits and returns one finite forecast per instrument for
    each target it declares, once it has ``min_history`` bars."""
    rng = np.random.default_rng(5)
    panel = synthetic_panel(rng.normal(0.0002, 0.01, (400, 3)))
    model = registry.build(ModelRef(name=name))
    bench = {
        "return": "zero",
        "realised_variance": "random_walk",
        "direction": "climatology",
        "return_quantiles": "historical_quantiles",
    }
    for target in sorted(model.supported_targets):
        spec = make_spec(target, [{"name": bench[target]}], bench[target])
        need = model.min_history(spec)
        assert 1 <= need <= 400
        state = model.fit(panel.view(need - 1), spec, 1)
        for t in (need - 1, need + 20):
            out = model.predict(panel.view(t), state)
            if target == "return_quantiles":
                assert spec.quantile_levels is not None
                assert out.shape == (3, len(spec.quantile_levels))
                assert (np.diff(out, axis=1) >= 0).all()  # no crossing quantiles
            else:
                assert out.shape == (3,)
            assert np.isfinite(out).all(), (name, target, t)
            if target == "realised_variance":
                assert (out > 0).all()
            if target == "direction":
                assert ((out >= 0) & (out <= 1)).all()
