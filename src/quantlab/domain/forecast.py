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
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from quantlab.domain.hashing import content_hash
from quantlab.domain.specs import ParamValue, Period, Spec

Target = Literal["return", "realised_variance", "direction"]
ForecastType = Literal["point", "probability"]
Score = Literal["mse", "mae", "qlike", "brier", "log_loss"]

#: Scoring rules allowed for each target; the first entries are the default.
SCORES_BY_TARGET: dict[str, tuple[str, ...]] = {
    "return": ("mse", "mae"),
    "realised_variance": ("mse", "qlike"),
    "direction": ("brier", "log_loss"),
}

#: The forecast type each target takes in this pass.
FORECAST_TYPE_BY_TARGET: dict[str, str] = {
    "return": "point",
    "realised_variance": "point",
    "direction": "probability",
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
}


class ModelRef(Spec):
    """A registered model and its hyperparameters. ``label`` distinguishes two
    configurations of the same model inside one spec; it defaults to the model name."""

    name: str = Field(min_length=1)
    params: dict[str, ParamValue] = Field(default_factory=dict)
    label: str | None = Field(default=None, min_length=1)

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
        return self

    @property
    def model_keys(self) -> tuple[str, ...]:
        return tuple(m.key for m in self.models)

    def spec_hash(self) -> str:
        return content_hash(self)

    def with_period(self, period: Period) -> ForecastSpec:
        return self.model_copy(update={"period": period})
