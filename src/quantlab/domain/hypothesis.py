# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Hypothesis specification (docs/03-methodology.md).

A hypothesis is a registered, falsifiable statement: one primary metric, one test, one
success criterion, a baseline and a minimum effect of practical interest, all fixed
before any test is run. The claim is expressed through an enumerated metric and test so
that it is always a comparison computable from the experiment's outputs.

Two kinds
---------
``kind: strategy`` (the default)
    ``experiment`` is a :class:`BacktestSpec`; the metrics are net returns, most of them
    against a baseline backtest.

``kind: forecast``
    ``experiment`` is a :class:`ForecastSpec`. The hypothesis names ONE ``model`` (a key
    of the spec's models) and ONE ``score`` (a scoring rule of the spec, hence proper for
    the target), and its claim is always: *the model's mean loss is lower than the
    benchmark's*. The only primary metric is ``forecast_skill``, the relative reduction
    in mean loss against the spec's benchmark, ``1 - mean_loss(model) /
    mean_loss(benchmark)``, on the per-period cross-sectional mean losses the forecast
    driver computes. ``minimum_effect`` is in skill units (0.05 = a 5% lower mean loss).
    There is no separate ``baseline`` spec: the baseline is the forecast spec's
    benchmark, which :class:`ForecastSpec` already forces to be a naive baseline model.
    ``baseline_description`` is still required. A forecast comparison has no trading
    costs: what it measures is statistical skill, not economic value.

    Registration (``problems()``) additionally requires that the forecast spec contains
    exactly two models, the benchmark and the candidate. A spec with K candidate models
    offers K ways to pick a winner; multi-model comparisons belong in exploration
    (``quantlab forecast``), where every distinct spec is a counted trial and every
    candidate model in it is counted as a selection opportunity when the hypothesis is
    evaluated (see ``quantlab.research.forecast_evaluate``). Squared error is refused as
    the registered score of a variance target: with heavy-tailed returns the loss
    differential may have no finite variance and its test is unreliable (docs/memory.md);
    use ``qlike``, which is also the default score for a variance target.

Backward compatibility
----------------------
The fields that exist only for forecast hypotheses (``model``, ``score``) are omitted
from the serialised form of a strategy hypothesis, so strategy specs dump, and therefore
hash, exactly as they did before forecast hypotheses existed. A test pins the hashes of
``examples/planted_hypothesis.yaml``.

``attribution`` (strategy only, optional: a factor dataset and the factors to regress
the strategy's net returns on, reported as supplementary and never part of the verdict)
follows the same rule: it is omitted from the dump when not set, so hypotheses written
before it existed keep their hashes. It is not part of ``experiment_hash``: it changes
what is reported about a run, not the run.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, cast

from pydantic import (
    Discriminator,
    Field,
    SerializerFunctionWrapHandler,
    Tag,
    field_validator,
    model_serializer,
    model_validator,
)

from quantlab.domain.forecast import ForecastSpec, Score
from quantlab.domain.hashing import content_hash
from quantlab.domain.specs import BacktestSpec, Spec

PrimaryMetric = Literal[
    "net_mean_excess_return", "net_alpha", "net_sharpe", "net_sharpe_difference", "forecast_skill"
]
PrimaryTest = Literal["stationary_bootstrap", "hac", "diebold_mariano"]
RobustnessCheck = Literal[
    "subperiods",
    "cost_stress",
    "parameter_neighbourhood",
    "exclude_flagged",
    "refit_frequency",
    "window",
]

#: Robustness checks defined for each kind. ``subperiods`` is the only shared one.
STRATEGY_CHECKS: tuple[str, ...] = (
    "subperiods",
    "cost_stress",
    "parameter_neighbourhood",
    "exclude_flagged",
)
FORECAST_CHECKS: tuple[str, ...] = ("subperiods", "refit_frequency", "window")
STRATEGY_METRICS: tuple[str, ...] = (
    "net_mean_excess_return",
    "net_alpha",
    "net_sharpe",
    "net_sharpe_difference",
)
#: Fields that exist only for forecast hypotheses; left out of a strategy spec's dump.
FORECAST_ONLY_FIELDS: tuple[str, ...] = ("model", "score")

METRIC_HELP: dict[str, str] = {
    "net_mean_excess_return": "annualised mean of (strategy net return - baseline net return)",
    "net_alpha": "annualised intercept of strategy net returns regressed on baseline net returns",
    "net_sharpe": "annualised Sharpe ratio of strategy net returns (benchmark: zero)",
    "net_sharpe_difference": (
        "annualised Sharpe ratio of strategy net returns minus the baseline's "
        "(Ledoit-Wolf 2008 HAC test)"
    ),
    "forecast_skill": (
        "relative reduction in mean loss versus the benchmark forecast: "
        "1 - mean loss of the model / mean loss of the benchmark"
    ),
}
VALID_TESTS: dict[str, tuple[str, ...]] = {
    "net_mean_excess_return": ("stationary_bootstrap", "hac"),
    "net_alpha": ("hac",),
    "net_sharpe": ("stationary_bootstrap",),
    "net_sharpe_difference": ("hac",),
    "forecast_skill": ("diebold_mariano", "stationary_bootstrap"),
}


def _experiment_tag(value: Any) -> str | None:
    """Which experiment class a value is: by type, else by its ``kind`` (a mapping without
    one is a backtest unless :class:`HypothesisSpec` has filled it in from its own kind)."""
    if isinstance(value, ForecastSpec):
        return "forecast"
    if isinstance(value, BacktestSpec):
        return "backtest"
    if isinstance(value, dict):
        kind = cast("dict[str, Any]", value).get("kind", "backtest")
        return str(kind) if kind in ("backtest", "forecast") else None
    return None


Experiment = Annotated[
    Annotated[BacktestSpec, Tag("backtest")] | Annotated[ForecastSpec, Tag("forecast")],
    Discriminator(_experiment_tag),
]


class AttributionSpec(Spec):
    """Factor attribution requested for a strategy hypothesis.

    ``dataset`` is a dataset with a ``macro`` table of factor returns (for example
    ``french_factors_daily``); ``factors`` are series of it. The strategy's net returns
    are regressed on them over the dates both share (``quantlab.research.attribution``
    states the alignment rule). The result is supplementary: it never enters the
    verdict. ``snapshot`` pins the factor dataset's snapshot; ``None`` means the latest
    one at evaluation, which the evaluation records.
    """

    dataset: str = Field(min_length=1)
    factors: tuple[str, ...] = Field(min_length=1)
    snapshot: str | None = None

    @field_validator("factors")
    @classmethod
    def _distinct(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if any(not f for f in v):
            raise ValueError("attribution factor names must be non-empty")
        if len(set(v)) != len(v):
            raise ValueError("attribution lists a factor twice")
        if "RF" in v:
            raise ValueError(
                "RF is the risk-free rate, not a factor: net returns are already in excess "
                "of cash (docs/05-engines.md)"
            )
        return v


class HypothesisSpec(Spec):
    family: str = Field(pattern=r"^[a-z0-9][a-z0-9\-]*$")
    title: str = Field(min_length=5)
    claim: str = Field(min_length=20)
    rationale: str = ""
    source_cards: tuple[str, ...] = ()
    kind: Literal["strategy", "forecast"] = "strategy"
    experiment: Experiment
    baseline: BacktestSpec | None = None
    model: str | None = None  # forecast only: the candidate, a model key of the experiment
    score: Score | None = None  # forecast only: the scoring rule the claim is about
    baseline_description: str = Field(min_length=3)
    primary_metric: PrimaryMetric
    test: PrimaryTest
    alternative: Literal["greater", "less"] = "greater"
    significance: float = Field(default=0.05, gt=0, lt=0.5)
    # A magnitude in the metric's units: annualised for strategies, skill for forecasts.
    minimum_effect: float = Field(gt=0)
    multiple_testing: Literal["bonferroni", "sidak"] = "bonferroni"
    trial_count: Literal["raw", "effective"] = "raw"
    # Strategy default shown; a forecast hypothesis defaults to the experiment's other scores.
    secondary_metrics: tuple[str, ...] = ("net_sharpe", "net_max_drawdown", "turnover_ann")
    # Strategy default shown; a forecast hypothesis defaults to ("subperiods",).
    robustness_plan: tuple[RobustnessCheck, ...] = ("subperiods", "cost_stress")
    kill_criteria: str = Field(min_length=10)
    published_claim: bool = False
    replication_differences: str = ""
    # Strategy only, optional: factor attribution reported as supplementary.
    attribution: AttributionSpec | None = None

    @field_validator("robustness_plan")
    @classmethod
    def _unique(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(v)) != len(v):
            raise ValueError("robustness_plan lists a check twice")
        return v

    @model_validator(mode="before")
    @classmethod
    def _experiment_kind(cls, data: Any) -> Any:
        """Let a forecast hypothesis's experiment mapping omit its own ``kind``."""
        if not isinstance(data, dict):
            return data
        doc = cast("dict[str, Any]", data)
        exp = doc.get("experiment")
        if doc.get("kind") == "forecast" and isinstance(exp, dict) and "kind" not in exp:
            return {**doc, "experiment": {**cast("dict[str, Any]", exp), "kind": "forecast"}}
        return doc

    @model_serializer(mode="wrap")
    def _dump(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        out: dict[str, Any] = handler(self)
        if self.kind == "strategy":
            for name in FORECAST_ONLY_FIELDS:
                out.pop(name, None)
        # Absent from the dump when unset, so specs written before it keep their hashes.
        if self.attribution is None:
            out.pop("attribution", None)
        return out

    @model_validator(mode="after")
    def _coherent(self) -> HypothesisSpec:
        if self.kind == "forecast":
            return self._coherent_forecast()
        if not isinstance(self.experiment, BacktestSpec):
            raise ValueError(
                "a strategy hypothesis needs a backtest experiment; set 'kind: forecast' for a "
                "forecast-evaluation experiment"
            )
        if self.primary_metric not in STRATEGY_METRICS:
            raise ValueError(
                f"metric '{self.primary_metric}' is for forecast hypotheses; a strategy "
                f"hypothesis uses one of {STRATEGY_METRICS}"
            )
        if self.model is not None or self.score is not None:
            raise ValueError("'model' and 'score' belong to forecast hypotheses (kind: forecast)")
        wrong = [c for c in self.robustness_plan if c not in STRATEGY_CHECKS]
        if wrong:
            raise ValueError(
                f"robustness checks {wrong} are for forecast hypotheses; a strategy hypothesis "
                f"can plan {list(STRATEGY_CHECKS)}"
            )
        if self.test not in VALID_TESTS[self.primary_metric]:
            raise ValueError(
                f"test '{self.test}' is not defined for metric '{self.primary_metric}'; "
                f"use one of {VALID_TESTS[self.primary_metric]}"
            )
        needs_baseline = self.primary_metric in (
            "net_mean_excess_return",
            "net_alpha",
            "net_sharpe_difference",
        )
        if needs_baseline and self.baseline is None:
            raise ValueError(
                f"metric '{self.primary_metric}' is relative to a baseline: supply a baseline spec"
            )
        if self.baseline is not None:
            b, e = self.baseline, self.experiment
            if (b.dataset, b.period, b.snapshot) != (e.dataset, e.period, e.snapshot):
                raise ValueError(
                    "the baseline must use the same dataset, snapshot and period as the experiment"
                )
        return self

    def _coherent_forecast(self) -> HypothesisSpec:
        exp = self.experiment
        if not isinstance(exp, ForecastSpec):
            raise ValueError("a forecast hypothesis needs a forecast-evaluation experiment")
        if self.attribution is not None:
            raise ValueError(
                "factor attribution is for strategy hypotheses: a forecast comparison has no "
                "return series to attribute"
            )
        if self.baseline is not None:
            raise ValueError(
                "a forecast hypothesis has no separate baseline spec: the baseline is the "
                f"experiment's benchmark ('{exp.benchmark}'); describe it in baseline_description"
            )
        if self.primary_metric != "forecast_skill":
            raise ValueError(
                "the primary metric of a forecast hypothesis is 'forecast_skill' "
                f"({METRIC_HELP['forecast_skill']})"
            )
        if self.test not in VALID_TESTS["forecast_skill"]:
            raise ValueError(
                f"test '{self.test}' is not defined for metric 'forecast_skill'; "
                f"use one of {VALID_TESTS['forecast_skill']}"
            )
        if self.alternative != "greater":
            raise ValueError(
                "a forecast hypothesis claims the model's mean loss is LOWER than the "
                "benchmark's, i.e. positive skill: alternative must be 'greater'"
            )
        if self.minimum_effect >= 1.0:
            raise ValueError(
                "minimum_effect is in skill units (0.05 = a 5% lower mean loss than the "
                "benchmark) and must be below 1"
            )
        if self.model is None:
            raise ValueError(
                "a forecast hypothesis names one model: set 'model' to one of "
                f"{[k for k in exp.model_keys if k != exp.benchmark]}"
            )
        if self.model not in exp.model_keys:
            raise ValueError(
                f"model '{self.model}' is not one of the experiment's models {list(exp.model_keys)}"
            )
        if self.model == exp.benchmark:
            raise ValueError(
                f"model '{self.model}' is the benchmark: the candidate must differ from it"
            )
        if self.score is None:
            default = "qlike" if exp.target == "realised_variance" else exp.scoring[0]
            if default not in exp.scoring:
                raise ValueError(
                    "the recommended score for a variance target is 'qlike', but the "
                    f"experiment scores only {list(exp.scoring)}: add 'qlike' to its scoring"
                )
            object.__setattr__(self, "score", default)
        elif self.score not in exp.scoring:
            raise ValueError(
                f"score '{self.score}' is not among the experiment's scoring rules "
                f"{list(exp.scoring)} (the proper rules for target '{exp.target}' are the only "
                "ones an experiment accepts)"
            )
        others = tuple(s for s in exp.scoring if s != self.score)
        if "secondary_metrics" not in self.model_fields_set:
            object.__setattr__(self, "secondary_metrics", others)
        else:
            bad = [m for m in self.secondary_metrics if m not in others]
            if bad:
                raise ValueError(
                    f"secondary metrics {bad} are not available: a forecast hypothesis reports "
                    f"the experiment's other scoring rules {list(others)}"
                )
        if "robustness_plan" not in self.model_fields_set:
            object.__setattr__(self, "robustness_plan", ("subperiods",))
        else:
            wrong = [c for c in self.robustness_plan if c not in FORECAST_CHECKS]
            if wrong:
                raise ValueError(
                    f"robustness checks {wrong} are for strategy hypotheses (a forecast "
                    "comparison has no costs and no signal parameters); a forecast hypothesis "
                    f"can plan {list(FORECAST_CHECKS)}"
                )
        return self

    @property
    def backtest(self) -> BacktestSpec:
        """The experiment of a strategy hypothesis."""
        if not isinstance(self.experiment, BacktestSpec):
            raise TypeError("this is a forecast hypothesis; it has no backtest experiment")
        return self.experiment

    @property
    def forecast(self) -> ForecastSpec:
        """The experiment of a forecast hypothesis."""
        if not isinstance(self.experiment, ForecastSpec):
            raise TypeError("this is a strategy hypothesis; it has no forecast experiment")
        return self.experiment

    def _claim_problems(self) -> list[str]:
        out: list[str] = []
        vague = re.search(r"\b(works?|profitable|good|better|outperforms?)\b", self.claim, re.I)
        if vague and not re.search(r"\d", self.claim):
            out.append(
                f"the claim uses '{vague.group(0)}' without a quantity: state the comparison "
                "(what exceeds what, by how much, on which universe)"
            )
        if self.published_claim and not self.replication_differences:
            out.append(
                "a published claim needs 'replication_differences' (data, period, construction)"
            )
        return out

    def _forecast_problems(self) -> list[str]:
        exp = self.forecast
        out: list[str] = []
        if len(exp.models) != 2:
            out.append(
                f"the forecast spec lists {len(exp.models)} models; a registered forecast "
                f"hypothesis compares exactly two, the benchmark '{exp.benchmark}' and the "
                f"candidate '{self.model}'. Every extra candidate is another way to pick a "
                "winner: explore multi-model specs with `quantlab forecast` (each distinct spec "
                "is a counted trial in the family), then register the one model you claim"
            )
        if exp.target == "realised_variance" and self.score == "mse":
            out.append(
                "score 'mse' cannot be the registered score of a variance forecast: with "
                "heavy-tailed returns the squared-error loss differential may have no finite "
                "variance, so its test is unreliable; register 'qlike' (squared error can stay "
                "in the experiment's scoring as a secondary metric)"
            )
        return [*out, *self._claim_problems()]

    def problems(self) -> list[str]:
        """Reasons this spec cannot be registered (beyond schema validity)."""
        if self.kind == "forecast":
            return self._forecast_problems()
        out: list[str] = []
        if self.backtest.costs.is_zero:
            out.append("the experiment has zero costs: a gross result cannot support a verdict")
        if (
            self.baseline is not None
            and self.baseline.costs.is_zero
            and not _is_passive(self.baseline)
        ):
            out.append("the baseline trades but has zero costs")
        if self.backtest.execution.lag_bars == 0:
            out.append(
                "same-close execution (lag_bars=0) is optimistic and cannot support a verdict"
            )
        return [*out, *self._claim_problems()]

    def spec_hash(self) -> str:
        return content_hash(self)

    def experiment_hash(self) -> str:
        """Hash of the configuration frozen at evaluation and re-run on the holdout. For a
        forecast hypothesis it also covers the model and the score the claim is about."""
        frozen: dict[str, Any] = {"experiment": self.experiment, "baseline": self.baseline}
        if self.kind == "forecast":
            frozen.update(model=self.model, score=self.score)
        return content_hash(frozen)


def _is_passive(spec: BacktestSpec) -> bool:
    return spec.signal.name == "constant"
