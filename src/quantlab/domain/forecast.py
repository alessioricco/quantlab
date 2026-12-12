# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Declarative forecast-evaluation specification (docs/05-engines.md, "Forecast evaluation").

A :class:`ForecastSpec` names a target, a horizon, the competing models, the benchmark
they are measured against, the walk-forward scheme and the scoring rules. Like every
other spec it is a hashable document; ``spec_hash()`` identifies the trial in the ledger.

Scope of this pass
------------------
* Targets: the h-bar compounded ``return``, the h-bar ``realised_variance`` (sum of
  squared bar returns) and the ``direction`` of the h-bar return.
* Forecast types: ``point`` (for return and realised variance) and ``probability`` (for
  direction: the probability that the h-bar return is positive). **Quantile and full
  distribution forecasts are out of scope for this pass**; the scoring rules for them
  exist in ``quantlab.engines.forecast.scoring`` but the driver does not produce them.
* Scoring rules must be proper for the target: squared error and QLIKE for variance
  (Patton 2011), squared and absolute error for returns, Brier score and log loss for
  direction. Anything else is rejected.
* A benchmark is mandatory and must be a naive baseline appropriate to the target: a
  forecasting claim is meaningless without the right naive comparison.
* The walk-forward gap between the last training label and the fit time always equals
  the horizon (no overlapping-label leakage). It is recorded in the spec but cannot be
  set to anything else.
* A model may carry a hyperparameter ``search`` (:class:`SearchSpec`): an explicit grid
  and a hard budget, tuned inside each training window
  (``quantlab.engines.forecast.tuning``). The search space, budget, cross-validation
  scheme and tuning score are part of the spec and therefore of its hash: changing any
  of them is a different spec and another counted trial. A model without ``search``
  serialises exactly as it did before the field existed, so existing hashes stand.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from quantlab.domain.hashing import content_hash
from quantlab.domain.specs import ParamValue, Period, Spec

Target = Literal["return", "realised_variance", "direction", "return_quantiles"]
ForecastType = Literal["point", "probability", "quantile"]
Score = Literal["mse", "mae", "qlike", "brier", "log_loss", "quantile_score"]

#: Default quantile levels of a ``return_quantiles`` forecast: 5% to 95% in steps of 5%.
#: Twice the mean pinball loss over an even grid approximates the CRPS (Laio and Tamea
#: 2007), so the score rewards the whole distribution, not a few of its points.
DEFAULT_QUANTILE_LEVELS: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(1, 20))

#: Scoring rules allowed for each target; the first entries are the default.
SCORES_BY_TARGET: dict[str, tuple[str, ...]] = {
    "return": ("mse", "mae"),
    "realised_variance": ("mse", "qlike"),
    "direction": ("brier", "log_loss"),
    "return_quantiles": ("quantile_score",),
}

#: Scoring rules a hyperparameter search may minimise. Squared error is excluded for a
#: variance target for the reason it is not the judging score there (ADR 0009): it is a
#: fourth power of returns, so a handful of bars would decide every choice.
TUNING_SCORES_BY_TARGET: dict[str, tuple[str, ...]] = {
    "return": ("mse", "mae"),
    "realised_variance": ("qlike",),
    "direction": ("brier", "log_loss"),
    "return_quantiles": ("quantile_score",),
}

#: Upper bound on the budget of one hyperparameter search.
MAX_SEARCH_CANDIDATES = 64

#: The forecast type each target takes in this pass.
FORECAST_TYPE_BY_TARGET: dict[str, str] = {
    "return": "point",
    "realised_variance": "point",
    "direction": "probability",
    "return_quantiles": "quantile",
}

#: Naive baselines and the targets for which each is an acceptable benchmark. The model
#: registry must agree with this table (a test checks it); it lives in the domain so a
#: spec can be validated without importing any model code.
BASELINE_TARGETS: dict[str, tuple[str, ...]] = {
    "zero": ("return",),
    "historical_mean": ("return", "realised_variance"),
    "random_walk": ("realised_variance",),
    "ewma": ("realised_variance",),
    "ar1": ("return", "realised_variance"),
    "climatology": ("direction",),
    # Standard volatility baselines (docs/05-engines.md): a new volatility model should
    # be able to be judged against GARCH(1,1) or HAR, not only against naive forecasts.
    "garch11": ("realised_variance",),
    "har": ("realised_variance",),
    # Empirical quantiles of past h-bar returns: the naive distribution forecast.
    "historical_quantiles": ("return_quantiles",),
}


class SearchSpec(Spec):
    """A hyperparameter search carried out inside each training window.

    ``grid`` gives explicit candidate values per hyperparameter; the candidate set is
    their Cartesian product (hyperparameters in sorted name order, values in the order
    written, the last name varying fastest). ``max_candidates`` is a hard budget: a grid
    with more candidates is rejected, never sampled. ``cv`` splits the training
    decisions into ``folds`` test blocks: ``purged_kfold`` trains on both sides of each
    block, with labels overlapping the block purged and a further ``embargo`` decisions
    dropped after it (default: the horizon); ``nested_walk_forward`` trains only on
    decisions before each block, a horizon apart, and takes no embargo. ``score`` is
    the loss minimised (default: the first of the spec's scoring rules that may be used
    for tuning the target).
    """

    grid: dict[str, tuple[ParamValue, ...]] = Field(min_length=1)
    max_candidates: int = Field(default=12, ge=1, le=MAX_SEARCH_CANDIDATES)
    cv: Literal["purged_kfold", "nested_walk_forward"] = "purged_kfold"
    folds: int = Field(default=3, ge=2, le=10)
    embargo: int | None = Field(default=None, ge=0)
    score: Score | None = None

    @model_validator(mode="after")
    def _budget(self) -> SearchSpec:
        for name, values in self.grid.items():
            if not name:
                raise ValueError("grid hyperparameter names must not be empty")
            if not values:
                raise ValueError(f"grid for '{name}' lists no candidate value")
            # repr keeps 1, 1.0 and True apart, which == would not.
            if len({repr(v) for v in values}) != len(values):
                raise ValueError(f"grid for '{name}' repeats a value: {list(values)}")
        if self.n_candidates > self.max_candidates:
            raise ValueError(
                f"the grid has {self.n_candidates} candidate configurations, more than the "
                f"budget max_candidates={self.max_candidates}; shrink the grid or raise the "
                f"budget (at most {MAX_SEARCH_CANDIDATES}). Candidates are never sampled."
            )
        if self.cv == "nested_walk_forward" and self.embargo is not None:
            raise ValueError(
                "embargo applies to cv='purged_kfold' only; a nested walk-forward trains "
                "only on decisions before each test block"
            )
        return self

    @property
    def n_candidates(self) -> int:
        return math.prod(len(values) for values in self.grid.values())

    def candidates(self) -> tuple[dict[str, ParamValue], ...]:
        """Every configuration of the grid, in the canonical order described above. The
        order does not depend on the order the hyperparameters were written in."""
        out: list[dict[str, ParamValue]] = [{}]
        for name in sorted(self.grid):
            out = [{**done, name: value} for done in out for value in self.grid[name]]
        return tuple(out)


def resolve_search(
    search: SearchSpec, *, target: str, horizon: int, scoring: tuple[str, ...]
) -> SearchSpec:
    """Fill a search's defaults from the spec it belongs to and check its score."""
    allowed = TUNING_SCORES_BY_TARGET[target]
    score = search.score
    if score is None:
        usable = [s for s in scoring if s in allowed]
        if not usable:
            raise ValueError(
                f"none of the spec's scoring rules {list(scoring)} can be used to tune a "
                f"'{target}' forecast; set search.score to one of {list(allowed)}"
            )
        score = usable[0]
    elif score not in allowed:
        raise ValueError(
            f"search.score '{score}' cannot be used to tune a '{target}' forecast; "
            f"allowed: {list(allowed)}"
        )
    embargo = search.embargo
    if search.cv == "purged_kfold" and embargo is None:
        embargo = horizon
    return search.model_copy(update={"score": score, "embargo": embargo})


class ModelRef(Spec):
    """A registered model and its hyperparameters. ``label`` distinguishes two
    configurations of the same model inside one spec; it defaults to the model name.
    ``search`` asks for the hyperparameters in its grid to be tuned inside each
    training window instead of being fixed in ``params``."""

    name: str = Field(min_length=1)
    params: dict[str, ParamValue] = Field(default_factory=dict)
    label: str | None = Field(default=None, min_length=1)
    search: SearchSpec | None = None

    @model_validator(mode="after")
    def _one_place_per_parameter(self) -> ModelRef:
        if self.search is not None:
            both = sorted(set(self.params) & set(self.search.grid))
            if both:
                raise ValueError(
                    f"hyperparameters {both} are both fixed in params and searched in the grid"
                )
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_search(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # A model without a search must serialise, and so hash, exactly as it did before
        # the field existed: recorded spec hashes identify trials in the ledger.
        out: dict[str, Any] = handler(self)
        if self.search is None:
            out.pop("search", None)
        return out

    @property
    def key(self) -> str:
        return self.label or self.name


class SchemeSpec(Spec):
    """Walk-forward scheme.

    ``window``: ``expanding`` trains on every bar available up to the fit time;
    ``rolling`` on the last ``rolling_size`` bars. ``min_train`` is the number of bars
    of history required before the first fit. Models are refitted every ``refit_every``
    decision times. ``gap`` is the number of bars between the decision time of the last
    usable training label and the fit time; it always equals the forecast horizon.
    """

    window: Literal["expanding", "rolling"] = "expanding"
    rolling_size: int | None = Field(default=None, ge=10)
    min_train: int = Field(default=252, ge=10)
    refit_every: int = Field(default=21, ge=1)
    gap: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _window(self) -> SchemeSpec:
        if self.window == "rolling":
            if self.rolling_size is None:
                raise ValueError("a rolling window needs rolling_size")
            if self.rolling_size < self.min_train:
                raise ValueError("rolling_size must be at least min_train")
        elif self.rolling_size is not None:
            raise ValueError("rolling_size is only meaningful with window='rolling'")
        return self


class ForecastSpec(Spec):
    """One forecast-evaluation experiment: every listed model is walked forward over
    ``period`` and compared with ``benchmark``. One spec is one counted trial."""

    kind: Literal["forecast"] = "forecast"
    dataset: str
    snapshot: str | None = None  # resolved to the latest snapshot when the trial is recorded
    period: Period
    instruments: tuple[str, ...] | None = None  # None = every instrument in the dataset
    target: Target
    horizon: int = Field(default=1, ge=1)
    models: tuple[ModelRef, ...] = Field(min_length=1)
    benchmark: str
    scheme: SchemeSpec = Field(default_factory=SchemeSpec)
    forecast_type: ForecastType = "point"
    scoring: tuple[Score, ...] = ()
    mcs_alpha: float = Field(default=0.10, gt=0, lt=1)
    mcs_n_boot: int = Field(default=1000, ge=100)
    seed: int = 0
    # return_quantiles only: the levels forecast, strictly increasing in (0, 1); default
    # DEFAULT_QUANTILE_LEVELS. Omitted from the dump when unset, so other specs keep
    # their hashes.
    quantile_levels: tuple[float, ...] | None = None

    @model_serializer(mode="wrap")
    def _omit_unused_levels(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        out: dict[str, Any] = handler(self)
        if self.quantile_levels is None:
            out.pop("quantile_levels", None)
        return out

    @model_validator(mode="after")
    def _consistent(self) -> ForecastSpec:
        keys = [m.key for m in self.models]
        if len(set(keys)) != len(keys):
            raise ValueError(f"model labels must be unique, got {keys}")
        by_key = {m.key: m for m in self.models}
        if self.benchmark not in by_key:
            raise ValueError(
                f"benchmark '{self.benchmark}' is not one of the models {sorted(by_key)}"
            )
        bench = by_key[self.benchmark].name
        if bench not in BASELINE_TARGETS:
            raise ValueError(
                f"benchmark '{bench}' is not a baseline; choose one of {sorted(BASELINE_TARGETS)}"
            )
        if self.target not in BASELINE_TARGETS[bench]:
            ok = sorted(b for b, t in BASELINE_TARGETS.items() if self.target in t)
            raise ValueError(
                f"baseline '{bench}' is not a benchmark for target '{self.target}'; use one of {ok}"
            )
        if self.target == "return_quantiles":
            levels = self.quantile_levels or DEFAULT_QUANTILE_LEVELS
            if len(levels) < 2 or any(not 0.0 < q < 1.0 for q in levels):
                raise ValueError("quantile_levels needs at least two levels strictly inside (0, 1)")
            if any(b <= a for a, b in itertools.pairwise(levels)):
                raise ValueError("quantile_levels must be strictly increasing")
            object.__setattr__(self, "quantile_levels", tuple(float(q) for q in levels))
        elif self.quantile_levels is not None:
            raise ValueError("quantile_levels applies only to target 'return_quantiles'")
        expected = FORECAST_TYPE_BY_TARGET[self.target]
        if self.forecast_type != expected:
            raise ValueError(
                f"target '{self.target}' takes forecast_type '{expected}', "
                f"not '{self.forecast_type}'"
            )
        allowed = SCORES_BY_TARGET[self.target]
        if not self.scoring:
            object.__setattr__(self, "scoring", allowed)
        bad = [s for s in self.scoring if s not in allowed]
        if bad:
            raise ValueError(
                f"scoring rules {bad} are not proper for target '{self.target}'; "
                f"allowed: {list(allowed)}"
            )
        if len(set(self.scoring)) != len(self.scoring):
            raise ValueError("scoring rules must be unique")
        if self.scheme.gap is None:
            object.__setattr__(self, "scheme", self.scheme.model_copy(update={"gap": self.horizon}))
        elif self.scheme.gap != self.horizon:
            raise ValueError(
                f"scheme.gap must equal the horizon ({self.horizon}); a smaller gap would train "
                "on labels that overlap the forecast, a larger one is not supported"
            )
        if any(m.search is not None for m in self.models):
            if by_key[self.benchmark].search is not None:
                raise ValueError(
                    f"benchmark '{self.benchmark}' carries a hyperparameter search; the "
                    "benchmark must be a fixed baseline"
                )
            resolved = tuple(
                m
                if m.search is None
                else m.model_copy(
                    update={
                        "search": resolve_search(
                            m.search,
                            target=self.target,
                            horizon=self.horizon,
                            scoring=self.scoring,
                        )
                    }
                )
                for m in self.models
            )
            object.__setattr__(self, "models", resolved)
        return self

    @property
    def model_keys(self) -> tuple[str, ...]:
        return tuple(m.key for m in self.models)

    def spec_hash(self) -> str:
        return content_hash(self)

    def with_period(self, period: Period) -> ForecastSpec:
        return self.model_copy(update={"period": period})
