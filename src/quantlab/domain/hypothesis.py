"""Hypothesis specification (docs/03-methodology.md).

A hypothesis is a registered, falsifiable statement: one primary metric, one test, one
success criterion, a baseline and a minimum effect of practical interest, all fixed
before any test is run. The claim is expressed through an enumerated metric and test so
that it is always a comparison computable from the experiment's outputs.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field, field_validator, model_validator

from quantlab.domain.hashing import content_hash
from quantlab.domain.specs import BacktestSpec, Spec

PrimaryMetric = Literal["net_mean_excess_return", "net_alpha", "net_sharpe"]
PrimaryTest = Literal["stationary_bootstrap", "hac"]
RobustnessCheck = Literal["subperiods", "cost_stress", "parameter_neighbourhood", "exclude_flagged"]

METRIC_HELP: dict[str, str] = {
    "net_mean_excess_return": "annualised mean of (strategy net return - baseline net return)",
    "net_alpha": "annualised intercept of strategy net returns regressed on baseline net returns",
    "net_sharpe": "annualised Sharpe ratio of strategy net returns (benchmark: zero)",
}
VALID_TESTS: dict[str, tuple[str, ...]] = {
    "net_mean_excess_return": ("stationary_bootstrap", "hac"),
    "net_alpha": ("hac",),
    "net_sharpe": ("stationary_bootstrap",),
}


class HypothesisSpec(Spec):
    family: str = Field(pattern=r"^[a-z0-9][a-z0-9\-]*$")
    title: str = Field(min_length=5)
    claim: str = Field(min_length=20)
    rationale: str = ""
    source_cards: tuple[str, ...] = ()
    kind: Literal["strategy"] = "strategy"
    experiment: BacktestSpec
    baseline: BacktestSpec | None = None
    baseline_description: str = Field(min_length=3)
    primary_metric: PrimaryMetric
    test: PrimaryTest
    alternative: Literal["greater", "less"] = "greater"
    significance: float = Field(default=0.05, gt=0, lt=0.5)
    minimum_effect: float = Field(gt=0)  # annualised, in the metric's units; a magnitude
    multiple_testing: Literal["bonferroni", "sidak"] = "bonferroni"
    trial_count: Literal["raw", "effective"] = "raw"
    secondary_metrics: tuple[str, ...] = ("net_sharpe", "net_max_drawdown", "turnover_ann")
    robustness_plan: tuple[RobustnessCheck, ...] = ("subperiods", "cost_stress")
    kill_criteria: str = Field(min_length=10)
    published_claim: bool = False
    replication_differences: str = ""

    @field_validator("robustness_plan")
    @classmethod
    def _unique(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(v)) != len(v):
            raise ValueError("robustness_plan lists a check twice")
        return v

    @model_validator(mode="after")
    def _coherent(self) -> HypothesisSpec:
        if self.test not in VALID_TESTS[self.primary_metric]:
            raise ValueError(
                f"test '{self.test}' is not defined for metric '{self.primary_metric}'; "
                f"use one of {VALID_TESTS[self.primary_metric]}"
            )
        needs_baseline = self.primary_metric in ("net_mean_excess_return", "net_alpha")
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

    def problems(self) -> list[str]:
        """Reasons this spec cannot be registered (beyond schema validity)."""
        out: list[str] = []
        if self.experiment.costs.is_zero:
            out.append("the experiment has zero costs: a gross result cannot support a verdict")
        if (
            self.baseline is not None
            and self.baseline.costs.is_zero
            and not _is_passive(self.baseline)
        ):
            out.append("the baseline trades but has zero costs")
        if self.experiment.execution.lag_bars == 0:
            out.append(
                "same-close execution (lag_bars=0) is optimistic and cannot support a verdict"
            )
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

    def spec_hash(self) -> str:
        return content_hash(self)

    def experiment_hash(self) -> str:
        return content_hash({"experiment": self.experiment, "baseline": self.baseline})


def _is_passive(spec: BacktestSpec) -> bool:
    return spec.signal.name == "constant"
