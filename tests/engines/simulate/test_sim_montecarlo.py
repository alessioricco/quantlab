# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Parametric Monte Carlo: processes, their moments, fitting, outcomes, determinism."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from quantlab.domain.errors import LedgerError, SpecError
from quantlab.domain.simulation import (
    Garch11Process,
    IIDNormalProcess,
    MonteCarloSpec,
    RegimeSwitchingProcess,
    StudentTProcess,
)
from quantlab.domain.specs import TrialTicket
from quantlab.engines.backtest.metrics import max_drawdown
from quantlab.engines.simulate import montecarlo as mc

NORMAL = IIDNormalProcess(mean=0.0004, std=0.011)
STUDENT = StudentTProcess(loc=0.0003, scale=0.008, df=6.0)
GARCH = Garch11Process(mu=0.0005, omega=2e-6, alpha=0.1, beta=0.8)
REGIMES = RegimeSwitchingProcess(means=(0.001, -0.002), stds=(0.008, 0.02), p_stay=(0.97, 0.9))
PROCESSES = [NORMAL, STUDENT, GARCH, REGIMES]


@pytest.mark.parametrize("process", PROCESSES, ids=lambda p: p.kind)
def test_reproducible_and_independent_of_path_order(process: mc.Process) -> None:
    kw = {"horizon": 60, "n_paths": 9, "seed": 4}
    full = mc.simulate_paths(process, **kw)
    assert full.shape == (9, 60)
    assert np.array_equal(full, mc.simulate_paths(process, **kw))
    assert not np.array_equal(full, mc.simulate_paths(process, horizon=60, n_paths=9, seed=5))
    # Reverse order; two unequal chunks; one path at a time; a larger run.
    assert np.array_equal(full, mc.simulate_paths(process, paths=range(8, -1, -1), **kw)[::-1])
    chunks = [mc.simulate_paths(process, paths=ids, **kw) for ids in ([6, 7, 8], range(6))]
    assert np.array_equal(full, np.vstack(chunks[::-1]))
    singles = [mc.simulate_paths(process, paths=[i], **kw)[0] for i in range(9)]
    assert np.array_equal(full, np.stack(singles))
    assert np.array_equal(
        full, mc.simulate_paths(process, horizon=60, n_paths=30, seed=4, paths=range(9))
    )
    # Outcomes are computed path by path too.
    whole = mc.path_outcomes(full)
    for name, values in whole.items():
        parts = [mc.path_outcomes(full[i : i + 1])[name][0] for i in range(9)]
        assert np.array_equal(values, np.array(parts))


def test_theoretical_moments_hand_checked() -> None:
    assert mc.process_mean(NORMAL) == 0.0004
    assert mc.process_variance(NORMAL) == pytest.approx(0.011**2)
    # Student-t: variance = scale^2 * df / (df - 2) = 0.008^2 * 6 / 4 = 9.6e-5.
    assert mc.process_variance(STUDENT) == pytest.approx(9.6e-5)
    # GARCH: omega / (1 - alpha - beta) = 2e-6 / 0.1 = 2e-5.
    assert mc.process_variance(GARCH) == pytest.approx(2e-5)
    # rho_1 = a(1 - ab - b^2) / (1 - 2ab - b^2) = 0.1 * (1 - 0.08 - 0.64) / (1 - 0.16 - 0.64)
    #       = 0.1 * 0.28 / 0.2 = 0.14; rho_3 = 0.14 * 0.9^2 = 0.1134.
    assert mc.garch_squared_acf(GARCH, 1) == pytest.approx(0.14)
    assert mc.garch_squared_acf(GARCH, 3) == pytest.approx(0.1134)
    # Regimes: pi_0 = (1 - 0.9) / (2 - 0.97 - 0.9) = 0.1 / 0.13 = 0.76923.
    pi0, pi1 = mc.regime_stationary_probabilities(REGIMES)
    assert pi0 == pytest.approx(0.1 / 0.13)
    mean = pi0 * 0.001 + pi1 * -0.002
    assert mc.process_mean(REGIMES) == pytest.approx(mean)
    second = pi0 * (0.008**2 + 0.001**2) + pi1 * (0.02**2 + 0.002**2)
    assert mc.process_variance(REGIMES) == pytest.approx(second - mean**2)
    with pytest.raises(SpecError):
        mc.garch_squared_acf(Garch11Process(mu=0, omega=1e-6, alpha=0.3, beta=0.69), 1)
    with pytest.raises(SpecError):
        mc.garch_squared_acf(GARCH, 0)


@pytest.mark.parametrize("process", PROCESSES, ids=lambda p: p.kind)
def test_simulated_mean_and_variance_match_the_process(process: mc.Process) -> None:
    # 400 independent paths of 1000 bars. Each path gives one estimate of the mean and of
    # the second central moment (about the true mean); the average over paths must be
    # within 4 standard errors (from the spread across paths) of the theoretical value.
    x = mc.simulate_paths(process, horizon=1000, n_paths=400, seed=17)
    mu, var = mc.process_mean(process), mc.process_variance(process)
    means = x.mean(axis=1)
    seconds = ((x - mu) ** 2).mean(axis=1)
    assert abs(means.mean() - mu) < 4 * means.std(ddof=1) / 20
    assert abs(seconds.mean() - var) < 4 * seconds.std(ddof=1) / 20
    assert seconds.mean() == pytest.approx(var, rel=0.05)  # and the check is not vacuous


def test_garch_squared_returns_autocorrelation_matches_the_formula() -> None:
    # Autocovariance of squared innovations about the true variance, pooled over 400
    # paths of 2000 bars, divided by their pooled variance. Tolerance 0.02 absolute on
    # values of 0.14, 0.126 and 0.092: squared GARCH innovations are heavy-tailed
    # (kurtosis 3.35), so this ratio converges slowly; the slow suite uses more paths.
    x = mc.simulate_paths(GARCH, horizon=2000, n_paths=400, seed=23)
    sq = (x - GARCH.mu) ** 2 - mc.process_variance(GARCH)
    denom = (sq * sq).mean()
    for lag in (1, 2, 5):
        acf = (sq[:, lag:] * sq[:, :-lag]).mean() / denom
        assert acf == pytest.approx(mc.garch_squared_acf(GARCH, lag), abs=0.02)
    # Returns themselves are serially uncorrelated.
    e = x - GARCH.mu
    assert abs((e[:, 1:] * e[:, :-1]).mean() / (e * e).mean()) < 0.01


def test_garch_initial_variance_and_burn_in() -> None:
    # Conditioned start: the first return of every path has variance initial_variance.
    hot = GARCH.model_copy(update={"initial_variance": 1e-4})
    first = mc.simulate_paths(hot, horizon=2, n_paths=4000, seed=3)[:, 0] - GARCH.mu
    assert first.var() == pytest.approx(1e-4, rel=4 * math.sqrt(2 / 4000))
    # Without burn-in the first bar starts exactly at the unconditional variance.
    cold = GARCH.model_copy(update={"burn_in": 0})
    z = np.random.default_rng(np.random.SeedSequence(3).spawn(1)[0]).standard_normal(2)
    path = mc.simulate_paths(cold, horizon=2, n_paths=1, seed=3)[0]
    assert path[0] == pytest.approx(GARCH.mu + math.sqrt(2e-5) * z[0])
    # Second bar by hand: h = omega + alpha * e1^2 + beta * 2e-5.
    e1 = math.sqrt(2e-5) * z[0]
    h2 = 2e-6 + 0.1 * e1**2 + 0.8 * 2e-5
    assert path[1] == pytest.approx(GARCH.mu + math.sqrt(h2) * z[1])


def test_regime_paths_spend_the_stationary_share_of_time_in_each_state() -> None:
    # Make the states unmistakable (means +1 and -1, tiny noise) and count.
    proc = RegimeSwitchingProcess(means=(1.0, -1.0), stds=(1e-3, 1e-3), p_stay=(0.9, 0.6))
    x = mc.simulate_paths(proc, horizon=500, n_paths=200, seed=8)
    share = (x > 0).mean(axis=1)  # pi_0 = 0.4 / 0.5 = 0.8
    assert abs(share.mean() - 0.8) < 4 * share.std(ddof=1) / math.sqrt(200)
    # The first bar is drawn from the stationary distribution, not from state 0.
    assert (x[:, 0] > 0).mean() == pytest.approx(0.8, abs=4 * math.sqrt(0.16 / 200))
    # Probability of staying in state 0 from one bar to the next is 0.9.
    in0 = x[:, :-1] > 0
    stay = ((x[:, 1:] > 0) & in0).sum() / in0.sum()
    assert stay == pytest.approx(0.9, abs=0.01)


def test_path_outcomes_hand_checked() -> None:
    # Returns +10%, -20%, +5%, +30%: curve 1.1, 0.88, 0.924, 1.2012.
    # Peak (starting at 1): 1.1, 1.1, 1.1, 1.2012. Drawdown: 0, 0.2, 0.16, 0.
    # Under water on bars 2 and 3: longest spell 2, share 2/4.
    # Second path loses 10% then is flat: drawdown 0.1, under water on all 4 bars.
    r = np.array([[0.10, -0.20, 0.05, 0.30], [-0.10, 0.0, 0.0, 0.0]])
    out = mc.path_outcomes(r)
    np.testing.assert_allclose(out["terminal_return"], [0.2012, -0.1])
    np.testing.assert_allclose(out["max_drawdown"], [0.2, 0.1])
    np.testing.assert_allclose(out["max_time_under_water"], [2, 4])
    np.testing.assert_allclose(out["frac_time_under_water"], [0.5, 1.0])
    # A return below -100% is ruin: the curve stays at zero.
    ruined = mc.path_outcomes(np.array([[0.1, -1.5, 0.2]]))
    assert ruined["terminal_return"][0] == -1.0
    assert ruined["max_drawdown"][0] == 1.0
    with pytest.raises(SpecError):
        mc.path_outcomes(np.zeros(5))


def test_path_outcomes_agree_with_backtest_metrics() -> None:
    x = mc.simulate_paths(GARCH, horizon=300, n_paths=20, seed=2)
    out = mc.path_outcomes(x)
    for i in range(20):
        mdd, under = max_drawdown(x[i])
        assert out["max_drawdown"][i] == pytest.approx(mdd, abs=1e-15)
        assert out["max_time_under_water"][i] == under


def test_monte_carlo_result_and_standard_errors() -> None:
    spec = MonteCarloSpec(process=NORMAL, horizon=250, n_paths=3000, seed=6)
    res = mc.monte_carlo(spec)
    assert res.summary() == mc.monte_carlo(spec).summary()
    assert res.seed == 6
    assert res.n_paths == 3000
    assert set(res.draws) == {
        "terminal_return",
        "max_drawdown",
        "max_time_under_water",
        "frac_time_under_water",
    }
    # Independent returns compound to (1 + mean)^250 - 1 in expectation.
    tr = res.metrics["terminal_return"]
    assert abs(tr.mean - (1.0004**250 - 1)) < 4 * tr.mean_se
    assert tr.mean_se == pytest.approx(tr.std / math.sqrt(3000))
    s = res.summary()
    assert s["horizon_years"] == pytest.approx(250 / 252)
    assert s["process_variance"] == pytest.approx(0.011**2)
    assert 0 < s["max_drawdown_q05"] < s["max_drawdown_q50"] < s["max_drawdown_q95"] < 1
    assert s["max_drawdown_q50_mcse"] > 0


def test_monte_carlo_standard_error_matches_repeated_runs() -> None:
    # 200 independent runs (different seeds) of 100 paths each: the spread of the 200
    # reported means must match the reported standard error of the mean.
    means, ses = [], []
    for seed in range(200):
        res = mc.monte_carlo(MonteCarloSpec(process=STUDENT, horizon=40, n_paths=100, seed=seed))
        means.append(res.metrics["max_drawdown"].mean)
        ses.append(res.metrics["max_drawdown"].mean_se)
    # sd of an sd estimated from 200 values: about 5%; tolerance 4 of those.
    assert np.std(means, ddof=1) == pytest.approx(np.mean(ses), rel=0.2)


def test_fit_normal_and_student_t() -> None:
    x = mc.simulate_paths(NORMAL, horizon=500, n_paths=1, seed=1)[0]
    fitted = mc.fit_process(x, "iid_normal", synthetic=True)
    assert isinstance(fitted, IIDNormalProcess)
    assert fitted.mean == pytest.approx(x.mean())
    assert fitted.std == pytest.approx(x.std(ddof=1))
    y = mc.simulate_paths(STUDENT, horizon=4000, n_paths=1, seed=1)[0]
    t = mc.fit_process(y, "student_t", synthetic=True)
    assert isinstance(t, StudentTProcess)
    assert t.loc == pytest.approx(0.0003, abs=4 * 0.0098 / math.sqrt(4000))
    assert t.scale == pytest.approx(0.008, rel=0.1)
    assert 4.0 < t.df < 10.0


def test_fit_garch_recovers_parameters_and_conditions_on_the_last_bar() -> None:
    x = mc.simulate_paths(GARCH, horizon=4000, n_paths=1, seed=5)[0]
    g = mc.fit_process(x, "garch11", synthetic=True)
    assert isinstance(g, Garch11Process)
    assert g.initial_variance is None
    assert g.alpha == pytest.approx(0.1, abs=0.04)
    assert g.beta == pytest.approx(0.8, abs=0.1)
    assert mc.process_variance(g) == pytest.approx(2e-5, rel=0.2)
    assert g.mu == pytest.approx(0.0005, abs=4 * math.sqrt(2e-5 / 4000))
    here = mc.fit_process(x, "garch11", synthetic=True, condition_on_last=True)
    assert isinstance(here, Garch11Process)
    assert here.initial_variance is not None
    # The one-step-ahead variance by hand: run the fitted recursion through the sample.
    # After 4000 bars the starting value has decayed by beta^4000, so any start will do.
    h = float(x.var())
    for value in x:
        h = g.omega + g.alpha * (value - g.mu) ** 2 + g.beta * h
    assert here.initial_variance == pytest.approx(h, rel=1e-6)
    assert (here.alpha, here.beta) == (g.alpha, g.beta)


def test_fit_regime_switching_recovers_parameters() -> None:
    x = mc.simulate_paths(REGIMES, horizon=3000, n_paths=1, seed=1)[0]
    r = mc.fit_process(x, "regime_switching", synthetic=True)
    assert isinstance(r, RegimeSwitchingProcess)
    calm, wild = (0, 1) if r.stds[0] < r.stds[1] else (1, 0)
    assert r.stds[calm] == pytest.approx(0.008, rel=0.1)
    assert r.stds[wild] == pytest.approx(0.02, rel=0.15)
    assert r.p_stay[calm] == pytest.approx(0.97, abs=0.02)
    assert r.p_stay[wild] == pytest.approx(0.9, abs=0.06)
    assert r.means[calm] > r.means[wild]


def test_fitting_real_data_needs_a_recorded_ticket() -> None:
    x = mc.simulate_paths(NORMAL, horizon=200, n_paths=1, seed=1)[0]
    for kind in ("iid_normal", "student_t", "garch11", "regime_switching"):
        with pytest.raises(LedgerError):
            mc.fit_process(x, kind, synthetic=False)
    ok = mc.fit_process(x, "iid_normal", synthetic=False, ticket=TrialTicket(trial_id=3))
    assert isinstance(ok, IIDNormalProcess)


def test_fit_input_errors() -> None:
    x = mc.simulate_paths(NORMAL, horizon=200, n_paths=1, seed=1)[0]
    with pytest.raises(SpecError, match="at least"):
        mc.fit_process(x[:50], "garch11", synthetic=True)
    with pytest.raises(SpecError, match="constant"):
        mc.fit_process(np.full(200, 0.01), "iid_normal", synthetic=True)
    with pytest.raises(SpecError, match="NaN"):
        mc.fit_process(np.where(np.arange(200) == 3, np.nan, x), "iid_normal", synthetic=True)
    with pytest.raises(SpecError, match="1-D"):
        mc.fit_process(x.reshape(2, 100), "iid_normal", synthetic=True)
    with pytest.raises(SpecError, match="unknown process"):
        mc.fit_process(x, "ornstein", synthetic=True)  # type: ignore[arg-type]
    with pytest.raises(SpecError):
        mc.simulate_paths(NORMAL, horizon=0, n_paths=2, seed=1)


def test_spec_validation() -> None:
    with pytest.raises(ValidationError, match="alpha \\+ beta"):
        Garch11Process(mu=0.0, omega=1e-6, alpha=0.2, beta=0.8)
    with pytest.raises(ValidationError):
        Garch11Process(mu=0.0, omega=0.0, alpha=0.1, beta=0.8)
    with pytest.raises(ValidationError):
        StudentTProcess(loc=0.0, scale=0.01, df=2.0)
    with pytest.raises(ValidationError):
        IIDNormalProcess(mean=0.0, std=0.0)
    with pytest.raises(ValidationError):
        RegimeSwitchingProcess(means=(0.0, 0.0), stds=(0.01, 0.02), p_stay=(1.0, 0.9))
    with pytest.raises(ValidationError):
        MonteCarloSpec(process=NORMAL, horizon=1, n_paths=10, seed=1)
    with pytest.raises(ValidationError):
        MonteCarloSpec(process=NORMAL, horizon=10, n_paths=10, seed=1, extra_field=1)  # type: ignore[call-arg]
    # The process is a discriminated union: a spec round-trips through JSON.
    spec = MonteCarloSpec(process=GARCH, horizon=10, n_paths=10, seed=1)
    assert MonteCarloSpec.model_validate_json(spec.model_dump_json()) == spec
