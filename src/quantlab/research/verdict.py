# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Verdict rules (docs/03-methodology.md, "Verdict rules").

Pure functions of computed quantities. No language model and no judgement call decides a
verdict; the reasons returned alongside say exactly which rule fired.
"""

from __future__ import annotations

from dataclasses import dataclass

from quantlab.domain.verdicts import Verdict


@dataclass(frozen=True)
class ExplorationFacts:
    rejects: bool  # primary test rejects at the registered significance after adjustment
    exceeds_minimum: bool  # point estimate beyond the minimum effect, in the claimed direction
    power_adequate: bool  # the minimum effect was detectable (>= minimum detectable effect)
    net_of_costs: bool  # the experiment includes costs and uses a non-optimistic execution lag
    robustness_failed: tuple[str, ...] = ()  # names of planned checks that failed
    data_problem: str | None = None  # anything that prevents a conclusion


@dataclass(frozen=True)
class HoldoutFacts:
    same_sign: bool
    exceeds_minimum: bool
    rejects: bool  # at the registered significance, unadjusted (one pre-specified test)
    power_adequate: bool
    inside_exploration_ci: bool


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    reasons: tuple[str, ...]
    weak_confirmation: bool = False


def exploration_verdict(f: ExplorationFacts) -> Decision:
    if f.data_problem:
        return Decision(
            Verdict.INCONCLUSIVE, (f"data problem prevents a conclusion: {f.data_problem}",)
        )
    if not f.net_of_costs:
        return Decision(
            Verdict.INCONCLUSIVE,
            (
                "the result is gross of costs or uses optimistic execution, so it cannot support a verdict",
            ),
        )
    if not f.rejects:
        if f.power_adequate:
            return Decision(
                Verdict.NOT_SUPPORTED,
                (
                    "the primary test did not reject, and it had adequate power to detect the minimum effect",
                ),
            )
        return Decision(
            Verdict.INCONCLUSIVE,
            (
                "the primary test did not reject, but it lacked the power to detect the minimum effect",
            ),
        )
    if not f.exceeds_minimum:
        return Decision(
            Verdict.NOT_SUPPORTED,
            (
                "statistically distinguishable from zero but below the minimum effect of practical interest",
            ),
        )
    if f.robustness_failed:
        return Decision(
            Verdict.NOT_SUPPORTED,
            tuple(f"planned robustness check failed: {name}" for name in f.robustness_failed),
        )
    return Decision(
        Verdict.PROMISING,
        (
            "primary test rejects after multiple-testing adjustment; estimate exceeds the minimum effect, "
            "net of costs; planned robustness checks passed",
        ),
    )


def final_verdict(
    exploration: Verdict, holdout: HoldoutFacts | None, *, published_claim: bool = False
) -> Decision:
    """Verdict after (optionally) spending the holdout."""
    if holdout is None or exploration is not Verdict.PROMISING:
        decision = Decision(
            exploration, ("holdout not spent",) if exploration is Verdict.PROMISING else ()
        )
    elif not holdout.same_sign or not holdout.exceeds_minimum:
        decision = Decision(
            Verdict.NOT_SUPPORTED,
            (
                "holdout contradicts exploration: the estimate is below the minimum effect or has the wrong sign",
            ),
        )
    elif holdout.rejects:
        decision = Decision(
            Verdict.SUPPORTED, ("confirmed on the holdout by the pre-specified test",)
        )
    elif holdout.power_adequate:
        decision = Decision(
            Verdict.NOT_SUPPORTED,
            ("the holdout test did not reject although it had adequate power",),
        )
    elif holdout.inside_exploration_ci:
        decision = Decision(
            Verdict.SUPPORTED,
            (
                "holdout power is low; the holdout estimate exceeds the minimum effect and lies inside the "
                "exploration confidence interval: confirmation is weak",
            ),
            weak_confirmation=True,
        )
    else:
        decision = Decision(
            Verdict.INCONCLUSIVE,
            (
                "the holdout test lacked power and its estimate lies outside the exploration confidence interval",
            ),
        )
    if published_claim and decision.verdict is Verdict.NOT_SUPPORTED:
        return Decision(Verdict.NOT_REPLICATED, decision.reasons, decision.weak_confirmation)
    return decision
