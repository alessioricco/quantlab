# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Primary-test variants and the robustness checks, on worlds with known truth."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from researchkit import COSTS, baseline, experiment, hypothesis, make_ctx, planted

from quantlab.domain.specs import CostSpec, SignalSpec
from quantlab.domain.verdicts import Verdict
from quantlab.research import robustness
from quantlab.research.evaluate import evaluate
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.inference import (
    directional,
    minimum_detectable_effect,
    point_estimate,
    primary_test,
)
from quantlab.research.ledger import Ledger
from quantlab.research.runner import run_backtest_trial


def _series(n: int = 1500, mean: float = 0.0005, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0002, 0.01, n)
    strat = 0.5 * base + mean + rng.normal(0.0, 0.004, n)
    return strat, base


def test_each_metric_estimates_what_it_says(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    strat, base = _series()
    ppy = 252.0

    excess = hypothesis(ctx, ds)
    r = primary_test(excess, strat, base, ppy, seed=1)
    assert r.estimate == pytest.approx((strat - base).mean() * ppy)
    assert r.estimate == pytest.approx(point_estimate(excess, strat, base, ppy))
    assert r.ci_low < r.estimate < r.ci_high
    hac = primary_test(excess.model_copy(update={"test": "hac"}), strat, base, ppy, seed=1)
    assert hac.estimate == pytest.approx(r.estimate)
    assert hac.method != r.method
    assert hac.p_value == pytest.approx(
        r.p_value, abs=0.05
    )  # two valid tests of the same null agree roughly

    alpha = hypothesis(ctx, ds, primary_metric="net_alpha", test="hac")
    a = primary_test(alpha, strat, base, ppy, seed=1)
    slope, intercept = np.polyfit(base, strat, 1)
    assert slope == pytest.approx(0.5, abs=0.03)
    assert a.estimate == pytest.approx(intercept * ppy)
    assert a.estimate == pytest.approx(point_estimate(alpha, strat, base, ppy))
    assert a.estimate == pytest.approx(0.0005 * ppy, abs=3 * a.se)  # recovers the planted alpha
    assert a.p_value < 0.01
    assert a.ci_low == pytest.approx(a.estimate - 1.959964 * a.se, rel=1e-6)

    sharpe = hypothesis(
        ctx,
        ds,
        primary_metric="net_sharpe",
        baseline=None,
        baseline_description="zero (cash)",
        minimum_effect=0.5,
    )
    s = primary_test(sharpe, strat, None, ppy, seed=1)
    assert s.estimate == pytest.approx(strat.mean() / strat.std(ddof=1) * np.sqrt(ppy))
    assert s.estimate == pytest.approx(point_estimate(sharpe, strat, None, ppy))
    assert s.se == pytest.approx(np.sqrt(ppy / strat.size), rel=0.2)
    assert point_estimate(sharpe, np.zeros(10), None, ppy) == 0.0

    less = excess.model_copy(update={"alternative": "less"})
    low = primary_test(less, strat, base, ppy, seed=1)
    assert low.p_value == pytest.approx(1 - r.p_value, abs=0.02)
    assert directional(-0.03, "less") == 0.03
    assert directional(-0.03, "greater") == -0.03
    assert minimum_detectable_effect(0.01, alpha=0.05, power=0.8) == pytest.approx(
        (1.6449 + 0.8416) * 0.01, rel=1e-3
    )


def test_sharpe_difference_metric_is_the_ledoit_wolf_test_annualised(tmp_path: Path) -> None:
    from quantlab.engines.stats import sharpe

    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    strat, base = _series()
    ppy = 252.0
    spec = hypothesis(
        ctx, ds, primary_metric="net_sharpe_difference", test="hac", minimum_effect=0.1
    )
    r = primary_test(spec, strat, base, ppy, seed=1)
    lw = sharpe.sharpe_difference_test(strat, base, alternative="greater")
    root = np.sqrt(ppy)
    # Known answer: per-period Sharpe ratios with divisor T, as in Ledoit and Wolf (2008).
    by_hand = strat.mean() / strat.std(ddof=0) - base.mean() / base.std(ddof=0)
    assert r.estimate == pytest.approx(by_hand * root)
    assert r.estimate == pytest.approx(lw.estimate * root)
    assert r.estimate == pytest.approx(point_estimate(spec, strat, base, ppy))
    assert r.se == pytest.approx(lw.details["se"] * root)
    assert (r.ci_low, r.ci_high) == pytest.approx((lw.ci_low * root, lw.ci_high * root))
    assert r.p_value == pytest.approx(lw.p_value)
    assert r.method == "sharpe_difference_ledoit_wolf_hac"
    assert r.estimate > 0  # half the risk plus a planted alpha
    assert r.p_value < 0.01
    less = primary_test(spec.model_copy(update={"alternative": "less"}), strat, base, ppy, seed=1)
    assert less.p_value == pytest.approx(1 - r.p_value)
    # The same strategy against itself has no difference.
    assert point_estimate(spec, base, base, ppy) == pytest.approx(0.0)


def test_subperiod_check_fails_an_effect_confined_to_one_third(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    spec = hypothesis(ctx, ds)
    rng = np.random.default_rng(2)
    base = rng.normal(0, 0.01, 900)
    steady = base + 0.002
    one_burst = base - 0.0005
    one_burst[:300] += 0.01
    assert robustness.subperiods(spec, steady, base, 252.0).passed
    out = robustness.subperiods(spec, one_burst, base, 252.0)
    assert not out.passed
    assert out.detail["right_sign"] == 1
    assert (one_burst - base).mean() > 0  # the full-sample average still looks fine


def test_cost_stress_finds_the_break_even_and_fails_a_thin_edge(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, ic=0.05, n_days=900, n_assets=30)
    gross = run_backtest_trial(
        ctx,
        experiment(ctx, ds, costs=CostSpec(commission_bps=0, half_spread_bps=0)),
        family="probe",
    )
    s = gross.result.summary()
    # Choose a spread that eats about 70% of the gross return: positive at 1x, negative at 2x.
    spread_bps = 0.7 * s["gross_ann_return"] / s["turnover_ann"] * 1e4
    thin = CostSpec(commission_bps=0, half_spread_bps=spread_bps)
    spec = hypothesis(
        ctx,
        ds,
        family="thin-edge",
        experiment=experiment(ctx, ds, costs=thin),
        primary_metric="net_sharpe",
        baseline=None,
        baseline_description="zero (cash)",
        minimum_effect=0.3,
        robustness_plan=("cost_stress",),
    )
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(spec)
    registry.register(hid, user_confirmed=True)
    ev = evaluate(ctx, hid)
    stress = ev.robustness[0]
    assert stress["name"] == "cost_stress"
    assert not stress["passed"]
    assert 1.0 < stress["detail"]["breakeven_multiple"] < 2.0
    assert stress["detail"]["breakeven_multiple"] == pytest.approx(1 / 0.7, rel=0.15)
    assert ev.estimate > 0
    assert ev.verdict in (Verdict.NOT_SUPPORTED, Verdict.INCONCLUSIVE)
    if ev.rejects and ev.exceeds_minimum:
        assert ev.verdict is Verdict.NOT_SUPPORTED
        assert any("cost_stress" in r for r in ev.reasons)
    kinds = [t["kind"] for t in Ledger(ctx.conn).list(family="thin-edge")]
    assert kinds.count("robustness") == 2  # the 2x and 3x reruns, recorded but not counted
    assert ev.n_trials == 1


def test_parameter_neighbourhood_and_flag_exclusion_rerun_recorded_variants(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, ic=0.0, n_days=700, n_assets=20, seed=5)
    mom = experiment(ctx, ds, SignalSpec(name="momentum", params={"lookback": 20, "skip": 2}))
    spec = hypothesis(
        ctx,
        ds,
        family="nbhd",
        experiment=mom,
        robustness_plan=("parameter_neighbourhood", "exclude_flagged"),
    )
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(spec)
    registry.register(hid, user_confirmed=True)
    ev = evaluate(ctx, hid)
    nb, fl = ev.robustness
    # lookback 20 -> 16 and 24; skip 2 -> 1 and 3: four neighbours.
    assert len(nb["detail"]["estimates"]) == 4
    assert nb["passed"] == (nb["detail"]["share_right_sign"] >= 0.75)
    # The synthetic world has no flagged bars, so excluding them changes nothing.
    assert fl["detail"]["estimate"] == pytest.approx(ev.estimate)
    assert ev.n_trials == 1
    kinds = [t["kind"] for t in Ledger(ctx.conn).list(family="nbhd")]
    assert kinds.count("robustness") == 5
    assert ev.verdict in (Verdict.NOT_SUPPORTED, Verdict.INCONCLUSIVE)  # there is nothing to find

    no_ints = hypothesis(ctx, ds, family="nbhd2", robustness_plan=("parameter_neighbourhood",))
    out = robustness.parameter_neighbourhood(ctx, no_ints, hid, "user")
    assert out.passed
    assert "no integer parameters" in out.summary
    assert COSTS.is_zero is False
    assert baseline(ctx, ds).signal.name == "constant"


def test_constant_difference_is_reported_as_a_data_problem_not_a_crash(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=500, n_assets=10)
    same = baseline(ctx, ds)
    spec = hypothesis(
        ctx, ds, family="degenerate", experiment=same, baseline=same, robustness_plan=()
    )
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(spec)
    registry.register(hid, user_confirmed=True)
    ev = evaluate(ctx, hid)
    assert ev.verdict is Verdict.INCONCLUSIVE
    assert "could not be computed" in ev.reasons[0]
    assert ev.p_adjusted == 1.0
