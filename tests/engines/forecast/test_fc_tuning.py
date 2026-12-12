# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Hyperparameter tuning inside training windows (docs/05-engines.md, "Hyperparameters").

Known answers on hand-built windows, the purge and embargo of every split, the
perturbation test for look-ahead, determinism and seeds, the spec and its hash, the
registry rules and the record of what was chosen.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, ClassVar

import numpy as np
import pytest
from pydantic import ValidationError

from quantlab.data.pit import synthetic_panel
from quantlab.domain.errors import SpecError
from quantlab.domain.forecast import ForecastSpec, ModelRef, SearchSpec
from quantlab.engines.forecast.driver import run_forecast_eval
from quantlab.engines.forecast.interface import WindowForecaster, training_window
from quantlab.engines.forecast.tuning import (
    TunedForecaster,
    TunedState,
    TuningRecord,
    choose,
    cv_losses,
    cv_splits,
    fold_seed,
)
from quantlab.models import registry
from quantlab.research.ledger import selection_opportunities

PERIOD = {"start": "2000-01-01", "end": "2030-01-01"}


def make_spec(**kw: Any) -> ForecastSpec:
    base: dict[str, Any] = {
        "dataset": "memory",
        "period": PERIOD,
        "target": "return",
        "horizon": 1,
        "models": [{"name": "zero"}, {"name": "level", "search": {"grid": {"level": [0.0]}}}],
        "benchmark": "zero",
        "scheme": {"min_train": 40, "refit_every": 20},
        "mcs_n_boot": 100,
    }
    base.update(kw)
    return ForecastSpec(**base)


def garch_like(seed: int, t: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ret = np.empty((t, n))
    s2 = np.full(n, 1e-4)
    for i in range(t):
        ret[i] = np.sqrt(s2) * rng.standard_normal(n) + 2e-4
        s2 = 5e-6 + 0.1 * ret[i] ** 2 + 0.85 * s2
    return ret


@dataclasses.dataclass(frozen=True)
class Level(WindowForecaster):
    """Forecasts a constant ``level``; ``tag`` changes nothing. Records what it was given."""

    level: float = 0.0
    tag: int = 0
    name: ClassVar[str] = "level"
    description: ClassVar[str] = "constant"
    supported_targets: ClassVar[frozenset[str]] = frozenset({"return"})
    tunable: ClassVar[tuple[str, ...]] = ("level", "tag")
    log: list[tuple[str, np.ndarray, int]] = dataclasses.field(
        default_factory=list, compare=False, repr=False
    )
    lead: int = 0

    def warmup(self, spec: ForecastSpec) -> int:
        return self.lead

    def min_history(self, spec: ForecastSpec) -> int:
        return 1

    def fit_rows(self, window: np.ndarray, spec: ForecastSpec, seed: int, rows: np.ndarray) -> int:
        self.log.append(("fit", rows.copy(), seed))
        return window.shape[1]

    def predict_rows(
        self, window: np.ndarray, spec: ForecastSpec, state: int, rows: np.ndarray
    ) -> np.ndarray:
        self.log.append(("predict", rows.copy(), -1))
        return np.full(window.shape, self.level)

    def predict(self, view: Any, state: int) -> np.ndarray:
        return np.full(state, self.level)


def tuned_level(levels: list[float], **search: Any) -> tuple[TunedForecaster, SearchSpec]:
    s = SearchSpec(grid={"level": tuple(levels)}, **search)
    configs = s.candidates()
    cands = tuple(Level(level=float(c["level"])) for c in configs)
    return TunedForecaster(cands, configs, s), s


# ------------------------------------------------------------------------ the spec


def test_candidates_are_the_grid_product_in_an_order_independent_of_how_it_was_written() -> None:
    a = SearchSpec(grid={"b": (1, 2), "a": (0.1, 0.2, 0.3)}, max_candidates=6)
    b = SearchSpec(grid={"a": (0.1, 0.2, 0.3), "b": (1, 2)}, max_candidates=6)
    assert a.candidates() == b.candidates()
    assert a.n_candidates == 6
    assert a.candidates()[:3] == ({"a": 0.1, "b": 1}, {"a": 0.1, "b": 2}, {"a": 0.2, "b": 1})
    assert a.model_dump() == b.model_dump()


def test_budget_is_hard_and_never_sampled() -> None:
    with pytest.raises(ValidationError, match="never sampled"):
        SearchSpec(grid={"a": (1, 2, 3), "b": (1, 2, 3)}, max_candidates=8)
    with pytest.raises(ValidationError):
        SearchSpec(grid={"a": tuple(range(65))}, max_candidates=65)
    with pytest.raises(ValidationError, match="repeats"):
        SearchSpec(grid={"a": (1, 1)})
    with pytest.raises(ValidationError):
        SearchSpec(grid={})
    with pytest.raises(ValidationError, match="no candidate"):
        SearchSpec(grid={"a": ()})
    with pytest.raises(ValidationError, match="embargo"):
        SearchSpec(grid={"a": (1,)}, cv="nested_walk_forward", embargo=2)
    # 1 and 1.0 are different values to a model with a float field and an int field.
    assert SearchSpec(grid={"a": (1, 1.0)}).n_candidates == 2


def test_a_hyperparameter_is_either_fixed_or_searched() -> None:
    with pytest.raises(ValidationError, match="both fixed"):
        ModelRef(name="gbm", params={"max_depth": 2}, search={"grid": {"max_depth": [1, 3]}})


def test_benchmark_cannot_be_tuned() -> None:
    with pytest.raises(ValidationError, match="fixed baseline"):
        make_spec(
            models=[
                {"name": "har", "search": {"grid": {"weekly": [5]}}},
                {"name": "gbm", "search": {"grid": {"max_depth": [1]}}},
            ],
            target="realised_variance",
            benchmark="har",
        )


def test_tuning_score_defaults_from_the_spec_and_must_suit_the_target() -> None:
    def search_of(spec: ForecastSpec) -> SearchSpec:
        s = spec.models[1].search
        assert s is not None
        return s

    variance = {"target": "realised_variance", "horizon": 5, "benchmark": "random_walk"}
    grid = {"grid": {"max_depth": [1, 2]}}
    spec = make_spec(models=[{"name": "random_walk"}, {"name": "gbm", "search": grid}], **variance)
    # The spec scores ("mse", "qlike"); squared error cannot tune a variance forecast.
    assert search_of(spec).score == "qlike"
    assert search_of(spec).embargo == 5  # purged k-fold embargo defaults to the horizon
    with pytest.raises(ValidationError, match="cannot be used to tune"):
        make_spec(
            models=[{"name": "random_walk"}, {"name": "gbm", "search": {**grid, "score": "mse"}}],
            **variance,
        )
    with pytest.raises(ValidationError, match="none of the spec's scoring rules"):
        make_spec(
            models=[{"name": "random_walk"}, {"name": "gbm", "search": grid}],
            scoring=["mse"],
            **variance,
        )
    ret = make_spec(models=[{"name": "zero"}, {"name": "gbm", "search": grid}])
    assert search_of(ret).score == "mse"
    nested = make_spec(
        models=[{"name": "zero"}, {"name": "gbm", "search": {**grid, "cv": "nested_walk_forward"}}]
    )
    assert search_of(nested).embargo is None


def test_spec_hash_records_the_search_and_is_unchanged_without_one() -> None:
    # Hashes computed on build/core (before the search field existed) for these two
    # specs. Recorded trials are identified by them, so they must not move.
    common: dict[str, Any] = {
        "dataset": "d",
        "period": {"start": "2010-01-01", "end": "2020-01-01"},
        "scheme": {"min_train": 100, "refit_every": 20},
    }
    a = ForecastSpec(
        target="return",
        models=[{"name": "zero"}, {"name": "gbm", "params": {"max_iter": 20}}],
        benchmark="zero",
        **common,
    )
    b = ForecastSpec(
        target="realised_variance",
        horizon=5,
        models=[{"name": "random_walk"}, {"name": "har", "label": "h"}],
        benchmark="random_walk",
        **common,
    )
    assert a.spec_hash() == "2a151f365f9e36f5d2409683853b034303eae5329b34f616a84477ed4a836729"
    assert b.spec_hash() == "b11524db51920e1f07c1b93cbaff24386466140971d8c2de580d6dfdeeb2c414"
    assert "search" not in json.dumps(a.model_dump(mode="json"))

    def tuned(**search: Any) -> str:
        return ForecastSpec(
            target="return",
            models=[
                {"name": "zero"},
                {"name": "gbm", "params": {"max_iter": 20}, "search": search},
            ],
            benchmark="zero",
            **common,
        ).spec_hash()

    base = tuned(grid={"max_depth": [1, 3]})
    assert base != a.spec_hash()
    # Every part of the search is in the hash ...
    assert tuned(grid={"max_depth": [1, 4]}) != base
    assert tuned(grid={"max_depth": [3, 1]}) != base  # the order breaks ties
    assert tuned(grid={"max_depth": [1, 3]}, max_candidates=2) != base
    assert tuned(grid={"max_depth": [1, 3]}, folds=4) != base
    assert tuned(grid={"max_depth": [1, 3]}, embargo=0) != base
    assert tuned(grid={"max_depth": [1, 3]}, cv="nested_walk_forward") != base
    assert tuned(grid={"max_depth": [1, 3]}, score="mae") != base
    # ... and defaults written out explicitly are the same spec.
    assert tuned(grid={"max_depth": [1, 3]}, score="mse", embargo=1, folds=3) == base
    # A stored spec reloads to the same hash.
    spec = ForecastSpec.model_validate_json(
        ForecastSpec(
            target="return",
            models=[{"name": "zero"}, {"name": "gbm", "search": {"grid": {"max_depth": [1, 3]}}}],
            benchmark="zero",
            **common,
        ).model_dump_json()
    )
    assert ForecastSpec.model_validate(spec.model_dump()).spec_hash() == spec.spec_hash()


def test_a_tuned_model_is_one_selection_opportunity() -> None:
    spec = make_spec(
        models=[
            {"name": "zero"},
            {"name": "gbm", "search": {"grid": {"max_depth": [1, 2, 3], "max_iter": [10, 20]}}},
        ]
    )
    stored = json.dumps({"kind": "forecast", **spec.model_dump(mode="json")})
    assert selection_opportunities(stored) == 1


# ------------------------------------------------------------------------ the registry


def test_registry_builds_one_candidate_per_configuration_on_top_of_fixed_params() -> None:
    ref = ModelRef(
        name="gbm",
        params={"max_iter": 7},
        search={"grid": {"max_depth": [1, 2], "learning_rate": [0.1, 0.2]}},
    )
    model = registry.build(ref)
    assert isinstance(model, TunedForecaster)
    assert [(c.max_iter, c.learning_rate, c.max_depth) for c in model.candidates] == [  # type: ignore[attr-defined]
        (7, 0.1, 1),
        (7, 0.1, 2),
        (7, 0.2, 1),
        (7, 0.2, 2),
    ]
    assert model.name == "gbm"
    assert not model.is_baseline
    assert model.supported_targets == registry.MODELS["gbm"].supported_targets
    described = {m["id"]: m for m in registry.list_models()}
    assert described["gbm"]["tunable"]
    assert described["har"]["tunable"]
    assert described["zero"]["tunable"] == []


@pytest.mark.parametrize(
    ("ref", "match"),
    [
        ({"name": "zero", "search": {"grid": {"x": [1]}}}, "cannot be tuned"),
        ({"name": "har", "search": {"grid": {"min_obs": [10, 20]}}}, "cannot be tuned over"),
        ({"name": "gbm", "search": {"grid": {"max_depth": [1.5]}}}, "must be int"),
        ({"name": "gbm", "search": {"grid": {"max_depth": [True]}}}, "must be int"),
        ({"name": "har", "search": {"grid": {"weekly": [5, 30]}}}, "invalid parameters"),
    ],
)
def test_registry_refuses_searches_it_cannot_run(ref: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        registry.build(ModelRef(**ref))


# ------------------------------------------------------------------------ splits


@pytest.mark.parametrize("h", [1, 3, 7])
@pytest.mark.parametrize("folds", [2, 3, 5])
@pytest.mark.parametrize("embargo", [0, 4])
def test_purged_kfold_training_labels_never_overlap_test_labels(
    h: int, folds: int, embargo: int
) -> None:
    n = 120
    search = SearchSpec(grid={"a": (1,)}, folds=folds, embargo=embargo)
    splits = cv_splits(n, search, h)
    assert len(splits) == folds
    tested = np.concatenate([test for _, test in splits])
    np.testing.assert_array_equal(np.sort(tested), np.arange(n))  # every decision tested once
    for train, test in splits:
        a, b = int(test[0]), int(test[-1]) + 1
        np.testing.assert_array_equal(test, np.arange(a, b))
        test_labels = set(range(a + 1, b + h))  # bars s+1 .. s+h of every test decision
        for s in train:
            assert not (set(range(s + 1, s + h + 1)) & test_labels), (s, a, b)
            assert not (b <= s < b + h + embargo), (s, b)  # purge, then embargo, after


@pytest.mark.parametrize("h", [1, 5])
@pytest.mark.parametrize("folds", [2, 4])
def test_nested_walk_forward_trains_only_on_the_past(h: int, folds: int) -> None:
    n = 100
    search = SearchSpec(grid={"a": (1,)}, folds=folds, cv="nested_walk_forward")
    splits = cv_splits(n, search, h)
    assert len(splits) == folds
    assert int(splits[-1][1][-1]) == n - 1  # the last block ends at the last decision
    for train, test in splits:
        assert int(train[0]) == 0
        assert int(train[-1]) + h < int(test[0])  # last training label ends before the block


def test_cv_uses_only_labelled_decisions_after_the_warmup_and_the_split_rows() -> None:
    # Window of 40 rows, horizon 2: decisions 0 .. 37 have labels; warm-up 5 drops 0 .. 4.
    spec = make_spec(horizon=2)
    search = SearchSpec(grid={"level": (0.0,)}, folds=3, embargo=1)
    model = Level(lead=5)
    window = np.arange(80.0).reshape(40, 2) / 1000.0
    cv_losses((model,), window, spec, search.model_copy(update={"score": "mse"}), seed=1)
    fits = [rows for kind, rows, _ in model.log if kind == "fit"]
    tests = [rows for kind, rows, _ in model.log if kind == "predict"]
    assert len(fits) == len(tests) == 3
    expected = cv_splits(38 - 5, search, 2)
    for (train, test), fit_rows, test_rows in zip(expected, fits, tests, strict=True):
        np.testing.assert_array_equal(np.flatnonzero(fit_rows), train + 5)
        np.testing.assert_array_equal(np.flatnonzero(test_rows), test + 5)
        assert not fit_rows[:5].any()
        assert not test_rows[:5].any()
        assert not fit_rows[38:].any()
        assert not test_rows[38:].any()


# ------------------------------------------------------------------------ known answers


def test_cv_loss_of_a_constant_forecast_is_the_hand_computed_fold_average() -> None:
    # Horizon 1, 31 rows: decisions 0 .. 29 with label window[s + 1]; three folds of ten.
    rng = np.random.default_rng(0)
    window = rng.normal(0.01, 0.02, size=(31, 2))
    spec = make_spec()
    search = SearchSpec(grid={"level": (0.0, 0.01)}, folds=3, embargo=0, score="mse")
    cands = (Level(level=0.0), Level(level=0.01))
    losses = cv_losses(cands, window, spec, search, seed=0)
    for c, level in enumerate((0.0, 0.01)):
        folds = [np.mean((window[a + 1 : a + 11] - level) ** 2) for a in (0, 10, 20)]
        assert losses[c] == pytest.approx(np.mean(folds), rel=1e-12)
    mae = cv_losses(cands, window, spec, search.model_copy(update={"score": "mae"}), seed=0)
    for c, level in enumerate((0.0, 0.01)):
        folds = [np.mean(np.abs(window[a + 1 : a + 11] - level)) for a in (0, 10, 20)]
        assert mae[c] == pytest.approx(np.mean(folds), rel=1e-12)


def test_choose_takes_the_lowest_finite_loss_and_the_first_on_ties() -> None:
    assert choose(np.array([0.3, 0.1, 0.2])) == 1
    assert choose(np.array([0.1, 0.1, 0.2])) == 0
    assert choose(np.array([np.nan, 0.5, 0.4])) == 2
    assert choose(np.array([np.nan, np.nan])) == 0


def test_driver_picks_the_level_nearest_the_true_mean_at_every_refit() -> None:
    rng = np.random.default_rng(3)
    ret = 0.01 + 0.001 * rng.standard_normal((200, 3))
    spec = make_spec(
        models=[
            {"name": "zero"},
            {"name": "level", "search": {"grid": {"level": [0.0, 0.01, 0.02]}}},
        ]
    )
    model, _ = tuned_level([0.0, 0.01, 0.02])
    res = run_forecast_eval(
        synthetic_panel(ret), spec, {"zero": registry.build(spec.models[0]), "level": model}
    )
    rec = res.tuning["level"]
    assert len(rec.chosen) == len(res.fit_index)
    assert (rec.chosen == 1).all()
    assert rec.modal_share == 1.0
    assert rec.n_distinct_chosen == 1
    assert (res.forecasts["level"] == 0.01).all()
    assert rec.cv == "purged_kfold"
    assert rec.score == "mse"
    assert rec.embargo == 1
    assert any(
        "tuned over 3 configurations" in label and "one model" in label for label in res.labels
    )
    summary = res.summary()
    assert summary["level.tuning.n_candidates"] == 3.0
    assert summary["level.tuning.modal_share"] == 1.0


def test_ties_go_to_the_first_configuration_in_grid_order() -> None:
    s = SearchSpec(grid={"tag": (2, 1)})
    configs = s.candidates()
    model = TunedForecaster(tuple(Level(tag=int(c["tag"])) for c in configs), configs, s)
    rng = np.random.default_rng(1)
    spec = make_spec(
        models=[{"name": "zero"}, {"name": "level", "search": {"grid": {"tag": [2, 1]}}}]
    )
    res = run_forecast_eval(
        synthetic_panel(rng.normal(size=(120, 2))),
        spec,
        {"zero": registry.build(spec.models[0]), "level": model},
    )
    assert (res.tuning["level"].chosen == 0).all()


def test_a_window_too_short_to_split_is_reported_as_unranked() -> None:
    spec = make_spec(
        models=[
            {"name": "zero"},
            {
                "name": "level",
                "search": {"grid": {"level": [0.0, 1.0]}, "folds": 10, "cv": "nested_walk_forward"},
            },
        ],
        scheme={"min_train": 10, "refit_every": 50},
    )
    model, _ = tuned_level([0.0, 1.0], folds=10, cv="nested_walk_forward")
    rng = np.random.default_rng(2)
    res = run_forecast_eval(
        synthetic_panel(rng.normal(size=(150, 1))),
        spec,
        {"zero": registry.build(spec.models[0]), "level": model},
    )
    rec = res.tuning["level"]
    # The first refit sees about ten labelled decisions: too few for ten walk-forward folds.
    assert rec.unranked_refits == 1
    assert np.isnan(rec.cv_loss[0]).all()
    assert rec.chosen[0] == 0
    assert any("could not rank" in label for label in res.labels)


# ------------------------------------------------------------------------ built-in models


FAST: dict[str, dict[str, Any]] = {
    "har": {"min_obs": 40},
    "gbm": {"max_iter": 15, "min_samples_leaf": 10, "min_rows": 50},
}


@pytest.mark.parametrize("window", ["expanding", "rolling"])
@pytest.mark.parametrize(
    ("name", "target"),
    [
        ("har", "realised_variance"),
        ("gbm", "return"),
        ("gbm", "realised_variance"),
        ("gbm", "direction"),
    ],
)
def test_predict_rows_equals_predict_at_every_bar(name: str, target: str, window: str) -> None:
    """``predict_rows`` row s must be what ``predict`` returns from a view at that bar,
    otherwise cross-validation would score a different model from the one deployed."""
    ret = garch_like(5, 260, 3)
    ret[100:110, 1] = np.nan  # a gap in one instrument
    panel = synthetic_panel(ret)
    scheme: dict[str, Any] = {"min_train": 150, "refit_every": 50, "window": window}
    if window == "rolling":
        scheme["rolling_size"] = 160
    bench = {"return": "zero", "realised_variance": "random_walk", "direction": "climatology"}[
        target
    ]
    spec = make_spec(
        target=target,
        horizon=3,
        models=[{"name": bench}, {"name": name, "params": FAST[name]}],
        benchmark=bench,
        scheme=scheme,
        forecast_type="probability" if target == "direction" else "point",
    )
    model = registry.build(spec.models[1])
    assert isinstance(model, WindowForecaster)
    t = 240
    view = panel.view(t)
    win = training_window(view, spec)
    state = model.fit(view, spec, 0)
    rows = np.ones(win.shape[0], dtype=np.bool_)
    out = model.predict_rows(win, spec, state, rows)
    first = t - win.shape[0] + 1  # bar of window row 0
    checked = 0
    for s in range(model.warmup(spec) + spec.horizon, win.shape[0]):
        direct = model.predict(panel.view(first + s), state)
        np.testing.assert_array_equal(out[s], direct, err_msg=f"row {s}")
        checked += int(np.isfinite(direct).any())
    assert checked > 50


@pytest.mark.parametrize(("name", "target"), [("har", "realised_variance"), ("gbm", "return")])
def test_fit_rows_uses_only_the_rows_it_is_given(name: str, target: str) -> None:
    """Labels outside the training rows must not reach the fitted state: change them and
    the fit is identical."""
    ret = garch_like(6, 300, 2)
    bench = "zero" if target == "return" else "random_walk"
    spec = make_spec(
        target=target,
        horizon=2,
        models=[{"name": bench}, {"name": name, "params": FAST[name]}],
        benchmark=bench,
        scheme={"min_train": 150, "refit_every": 50},
    )
    model = registry.build(spec.models[1])
    assert isinstance(model, WindowForecaster)
    win = ret.copy()
    rows = np.zeros(300, dtype=np.bool_)
    rows[30:200] = True
    other = win.copy()
    # Training decisions end at 199, whose label ends at bar 201; features look back at
    # most 22 bars. Bars 202 .. 299 feed neither a training label nor a training feature.
    other[202:] *= 5.0
    a = model.fit_rows(win, spec, 0, rows)
    b = model.fit_rows(other, spec, 0, rows)
    probe = np.ones(300, dtype=np.bool_)
    np.testing.assert_array_equal(
        model.predict_rows(win, spec, a, probe)[:200], model.predict_rows(win, spec, b, probe)[:200]
    )
    c = model.fit_rows(other, spec, 0, np.ones(300, dtype=np.bool_))
    assert not np.array_equal(
        model.predict_rows(win, spec, a, probe)[:200], model.predict_rows(win, spec, c, probe)[:200]
    )


@pytest.mark.parametrize(
    ("ref", "target", "bench"),
    [
        ({"name": "har", "params": {"min_obs": 40}}, "realised_variance", "random_walk"),
        (
            {"name": "gbm", "params": {"max_iter": 15, "min_samples_leaf": 10, "min_rows": 50}},
            "return",
            "zero",
        ),
    ],
)
def test_a_one_configuration_search_reproduces_the_untuned_model_bit_for_bit(
    ref: dict[str, Any], target: str, bench: str
) -> None:
    ret = garch_like(7, 260, 2)
    common: dict[str, Any] = {
        "target": target,
        "horizon": 2,
        "benchmark": bench,
        "scheme": {"min_train": 120, "refit_every": 40},
    }
    key = next(k for k in registry.MODELS[ref["name"]].tunable if k not in ref["params"])
    value = registry.default_params(registry.MODELS[ref["name"]])[key]
    plain = make_spec(models=[{"name": bench}, ref], **common)
    tuned = make_spec(
        models=[{"name": bench}, {**ref, "search": {"grid": {key: [value]}}}], **common
    )
    a = run_forecast_eval(synthetic_panel(ret), plain, registry.build_all(plain))
    b = run_forecast_eval(synthetic_panel(ret), tuned, registry.build_all(tuned))
    np.testing.assert_array_equal(a.forecasts[ref["name"]], b.forecasts[ref["name"]])
    assert plain.spec_hash() != tuned.spec_hash()


TUNED_CASES = [
    (
        "realised_variance",
        "random_walk",
        {
            "name": "har",
            "params": {"min_obs": 40},
            "search": {"grid": {"weekly": [3, 5], "monthly": [15, 22]}, "max_candidates": 4},
        },
    ),
    (
        "return",
        "zero",
        {
            "name": "gbm",
            "params": {"max_iter": 10, "min_samples_leaf": 10, "min_rows": 50},
            "search": {"grid": {"max_depth": [1, 3]}, "cv": "nested_walk_forward"},
        },
    ),
    (
        "direction",
        "climatology",
        {
            "name": "gbm",
            "params": {"max_iter": 10, "min_samples_leaf": 10, "min_rows": 50},
            "search": {"grid": {"learning_rate": [0.05, 0.3]}, "embargo": 6},
        },
    ),
]


@pytest.mark.parametrize("window", ["expanding", "rolling"])
@pytest.mark.parametrize(("target", "bench", "ref"), TUNED_CASES)
def test_perturbation_after_T_leaves_choices_and_forecasts_before_T_unchanged(
    target: str, bench: str, ref: dict[str, Any], window: str
) -> None:
    """docs/09-testing.md, perturbation test, for tuned models: alter every return after
    bar T. Choices made at refits up to T, their cross-validation losses, and forecasts
    at decisions up to T must be bit-identical."""
    t_all, cut, h = 330, 250, 2
    ret = garch_like(11, t_all, 3)
    other = ret.copy()
    other[cut + 1 :] = garch_like(99, t_all - cut - 1, 3) * 3.0
    scheme: dict[str, Any] = {"min_train": 120, "refit_every": 30, "window": window}
    if window == "rolling":
        scheme["rolling_size"] = 150
    spec = make_spec(
        target=target,
        horizon=h,
        models=[{"name": bench}, ref],
        benchmark=bench,
        scheme=scheme,
        forecast_type="probability" if target == "direction" else "point",
    )
    a = run_forecast_eval(synthetic_panel(ret), spec, registry.build_all(spec))
    b = run_forecast_eval(synthetic_panel(other), spec, registry.build_all(spec))
    name = ref["name"]
    ra, rb = a.tuning[name], b.tuning[name]
    before = a.fit_index <= cut
    assert before.sum() >= 3
    assert (~before).sum() >= 1
    np.testing.assert_array_equal(ra.chosen[before], rb.chosen[before])
    np.testing.assert_array_equal(ra.cv_loss[before], rb.cv_loss[before])
    assert np.isfinite(ra.cv_loss[before]).all()  # the search really ranked candidates
    assert not np.array_equal(ra.cv_loss[~before], rb.cv_loss[~before])  # and has teeth
    seen = a.decision_index <= cut
    np.testing.assert_array_equal(a.forecasts[name][seen], b.forecasts[name][seen])
    assert not np.array_equal(a.forecasts[name][~seen], b.forecasts[name][~seen])


def test_tuned_runs_are_deterministic_and_seeds_depend_only_on_their_arguments() -> None:
    ret = garch_like(4, 260, 2)
    spec = make_spec(
        target="direction",
        forecast_type="probability",
        horizon=2,
        benchmark="climatology",
        models=[{"name": "climatology"}, TUNED_CASES[2][2]],
        scheme={"min_train": 120, "refit_every": 50},
    )
    a = run_forecast_eval(synthetic_panel(ret), spec, registry.build_all(spec))
    b = run_forecast_eval(synthetic_panel(ret), spec, registry.build_all(spec))
    np.testing.assert_array_equal(a.forecasts["gbm"], b.forecasts["gbm"])
    assert repr(a.tuning["gbm"].as_dict()) == repr(b.tuning["gbm"].as_dict())
    seeds = {fold_seed(s, c, k) for s in (0, 1) for c in range(4) for k in range(3)}
    assert len(seeds) == 24
    assert fold_seed(3, 1, 2) == fold_seed(3, 1, 2)


def test_fold_fits_receive_fold_seeds_and_the_final_fit_the_model_seed() -> None:
    model, search = tuned_level([0.0, 0.01])
    spec = make_spec()
    rng = np.random.default_rng(0)
    panel = synthetic_panel(rng.normal(size=(60, 2)))
    state = model.fit(panel.view(50), spec, 77)
    assert isinstance(state, TunedState)
    for c, cand in enumerate(model.candidates):
        seeds = [seed for kind, _, seed in cand.log if kind == "fit"]  # type: ignore[attr-defined]
        expected = [fold_seed(77, c, k) for k in range(search.folds)]
        if c == state.chosen:
            expected.append(77)
        assert seeds == expected


# ------------------------------------------------------------------------ the record


def test_tuning_record_round_trips_through_json() -> None:
    rec = TuningRecord(
        configs=({"a": 1}, {"a": 2.5}),
        cv="purged_kfold",
        folds=3,
        embargo=2,
        score="qlike",
        chosen=np.array([0, 1, 1], dtype=np.int64),
        cv_loss=np.array([[0.1, 0.2], [np.nan, np.nan], [0.3, 0.1]]),
    )
    back = TuningRecord.from_dict(json.loads(json.dumps(rec.as_dict())))
    assert back.configs == rec.configs
    np.testing.assert_array_equal(back.chosen, rec.chosen)
    np.testing.assert_array_equal(back.cv_loss, rec.cv_loss)
    assert back.unranked_refits == 1
    assert back.modal_config == 1
    assert back.modal_share == pytest.approx(2 / 3)
    assert back.chosen_configs() == [{"a": 1}, {"a": 2.5}, {"a": 2.5}]
    assert "purged 3-fold, embargo 2, score qlike" in back.labels("m")[0]
