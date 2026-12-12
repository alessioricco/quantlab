# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The two most important tests in the repository (docs/09-testing.md): the whole
lifecycle on worlds where the truth is known."""

from __future__ import annotations

from pathlib import Path

import pytest
from researchkit import experiment, hypothesis, make_ctx, planted

from quantlab.domain.errors import LifecycleError
from quantlab.domain.specs import SignalSpec
from quantlab.domain.verdicts import HypothesisStatus, Verdict
from quantlab.research.evaluate import (
    SoftCapReached,
    estimate_power,
    evaluate,
    evaluate_holdout,
    run_variant,
)
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger
from quantlab.research.report import render_report


def test_planted_effect_is_supported_through_the_whole_lifecycle(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, ic=0.05)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    spec = hypothesis(ctx, ds, robustness_plan=("subperiods", "cost_stress", "exclude_flagged"))

    power = estimate_power(ctx, spec)
    assert power["likely_inconclusive"] == 0.0

    hid = registry.draft(spec)
    with pytest.raises(LifecycleError, match="confirmation"):
        registry.register(hid, user_confirmed=False)
    registry.register(hid, user_confirmed=True)

    ev = evaluate(ctx, hid)
    assert ev.verdict is Verdict.PROMISING
    assert ev.n_trials == 1
    assert ev.rejects
    assert ev.exceeds_minimum
    assert ev.power_adequate
    assert ev.ci_low > 0
    assert all(r["passed"] for r in ev.robustness)
    assert len(ev.robustness) == 3
    # Attribution: a dollar-neutral portfolio has little beta to the equal-weight baseline,
    # so its alpha is close to its own net return.
    assert abs(ev.supplementary["beta_vs_baseline"]) < 0.3
    assert ev.supplementary["alpha_vs_baseline_ann"] == pytest.approx(ev.estimate, rel=0.2)
    assert ev.supplementary["alpha_t_stat_hac"] > 3

    # The holdout stays shut without the user's say-so, then opens exactly once.
    with pytest.raises(LifecycleError, match="confirmation"):
        evaluate_holdout(ctx, hid, user_confirmed=False)
    ho = evaluate_holdout(ctx, hid, user_confirmed=True)
    assert ho.verdict is Verdict.SUPPORTED
    assert ho.same_sign
    assert ho.rejects
    assert not ho.weak_confirmation
    assert ho.period_start[:10] == ctx.store.holdout_start(ds).date().isoformat()
    with pytest.raises(LifecycleError, match="already been spent"):
        evaluate_holdout(ctx, hid, user_confirmed=True)

    h = registry.get(hid)
    assert h.status is HypothesisStatus.HOLDOUT_SPENT
    assert h.verdict is Verdict.SUPPORTED
    report = render_report(ctx, hid)
    for i, title in enumerate(
        [
            "Hypothesis as registered",
            "Data",
            "Method",
            "Result",
            "Secondary metrics and baseline",
            "Robustness",
            "Lens reviews",
            "Verdict and what would change it",
            "Reproduction",
        ],
        start=1,
    ):
        assert f"## {i}. {title}" in report
    assert "**Verdict: supported**" in report
    assert "not investment advice" in report
    assert f"T{ev.trial_id:06d}" in report
    assert f"T{ho.trial_id:06d}" in report
    assert Ledger(ctx.conn).stale() == []


def test_noise_with_thirty_variants_is_not_supported_and_every_trial_is_counted(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, ic=0.0, seed=23)
    registry = HypothesisRegistry(ctx.conn, ctx.store)

    def momentum(lookback: int, skip: int):
        return experiment(
            ctx, ds, SignalSpec(name="momentum", params={"lookback": lookback, "skip": skip})
        )

    first = hypothesis(
        ctx,
        ds,
        family="noise-momentum",
        experiment=momentum(20, 0),
        minimum_effect=0.10,
        claim="Momentum long-short earns at least 10% a year more than equal-weight, net of costs.",
        robustness_plan=("subperiods",),
    )
    hid = registry.draft(first)
    registry.register(hid, user_confirmed=True)

    grid = [(lb, sk) for lb in (5, 10, 20, 40, 60, 90, 120, 180) for sk in (0, 1, 2, 5)][:30]
    assert (20, 0) in grid
    runs = {}
    for i, (lb, sk) in enumerate(grid):
        if i == ctx.settings.family_soft_cap:
            # The 21st distinct variant stops for a conversation about research versus fishing.
            with pytest.raises(SoftCapReached, match="soft cap"):
                run_variant(ctx, hid, momentum(lb, sk))
        runs[(lb, sk)] = run_variant(ctx, hid, momentum(lb, sk), confirm_over_cap=True)
    # Re-running an identical spec is free: it is returned, not re-counted.
    again = run_variant(ctx, hid, momentum(*grid[3]), confirm_over_cap=True)
    assert again.reused
    assert Ledger(ctx.conn).family_trial_count("noise-momentum", synthetic=True) == 30

    # Cherry-pick the best-looking variant and put it forward as the hypothesis.
    best = max(runs, key=lambda k: runs[k].result.summary()["net_sharpe"])
    best_sharpe = runs[best].result.summary()["net_sharpe"]
    assert best_sharpe > runs[(20, 0)].result.summary()["net_sharpe"] or best == (20, 0)
    picked = registry.amend(hid, first.model_copy(update={"experiment": momentum(*best)}))
    registry.register(picked, user_confirmed=True)
    assert registry.get(picked).parent_id == hid

    ev = evaluate(ctx, picked)
    assert ev.n_trials == 30  # the pick is one of the thirty, not a thirty-first
    assert ev.n_trials_used == 30
    assert ev.p_adjusted == pytest.approx(min(1.0, ev.p_value * 30))
    assert ev.n_trials_effective is not None
    assert 1.0 <= ev.n_trials_effective <= 30.0
    assert not ev.rejects
    assert ev.power_adequate
    assert ev.verdict is Verdict.NOT_SUPPORTED
    assert "reality_check_p" in ev.supplementary
    assert ev.supplementary["reality_check_p"] > 0.05
    assert ev.supplementary["deflated_sharpe"] < 0.95
    with pytest.raises(LifecycleError, match="only a promising"):
        evaluate_holdout(ctx, picked, user_confirmed=True)
    with pytest.raises(LifecycleError, match="between registration and evaluation"):
        run_variant(ctx, picked, momentum(7, 0), confirm_over_cap=True)
    assert "**Verdict: not supported**" in render_report(ctx, picked)
    assert "Family trial count: 30" in render_report(ctx, picked)
