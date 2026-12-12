# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""M10 acceptance: calibration of the simulation lab (slow).

* the noise distribution of the best of N Sharpe ratios matches its exact and analytical
  expectations for several (N, T), and falls with correlation between trials;
* simulated p-values against that distribution are calibrated;
* simulations from fitted processes reproduce the fitted moments;
* the bootstrap-history interval for a strategy's Sharpe ratio covers the true value in
  an i.i.d. world at close to the nominal rate.

Seeds are fixed; tolerances are four standard errors unless a comment says why not.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate
from scipy import stats as sps
from stats_sim import assert_rate, tolerance

from quantlab.data.pit import synthetic_panel
from quantlab.domain.simulation import (
    Garch11Process,
    IIDNormalProcess,
    OverfittingSpec,
    RegimeSwitchingProcess,
    StudentTProcess,
)
from quantlab.domain.specs import (
    BacktestSpec,
    CostSpec,
    ExecutionSpec,
    Period,
    PortfolioSpec,
    SignalSpec,
)
from quantlab.engines.simulate import bootstrap_worlds as bw
from quantlab.engines.simulate import montecarlo as mc
from quantlab.engines.simulate import overfitting as of

PPY = 252.0


# --- the best of N Sharpe ratios under pure noise ---------------------------------------


def exact_expected_max_sharpe(n_trials: int, n_obs: int) -> float:
    """Exact expected maximum annualised Sharpe ratio of ``n_trials`` independent series
    of ``n_obs`` i.i.d. normal returns: ``sqrt(T)`` times a per-bar Sharpe estimate is
    Student-t with ``T - 1`` degrees of freedom, and the expected maximum of N i.i.d.
    variables with density f and distribution F is the integral of ``x N f(x) F(x)^(N-1)``.
    """
    dist = sps.t(n_obs - 1)

    def integrand(x: float) -> float:
        return x * n_trials * dist.pdf(x) * dist.cdf(x) ** (n_trials - 1)

    value, _ = integrate.quad(integrand, -12.0, 12.0, epsabs=1e-10, limit=200)
    return float(value) * math.sqrt(PPY / n_obs)


@pytest.mark.parametrize(
    ("n_trials", "n_obs", "seed"),
    [(10, 250, 601), (50, 500, 602), (100, 1000, 603), (500, 250, 604)],
)
def test_best_of_n_noise_sharpe_matches_exact_and_analytical_expectation(
    n_trials: int, n_obs: int, seed: int
) -> None:
    spec = OverfittingSpec(n_trials=n_trials, n_obs=n_obs, n_paths=2000, seed=seed)
    res = of.simulate_max_sharpe_null(spec)
    m = res.metrics["max_sharpe"]
    # 1. Against the exact expectation: Monte Carlo error only, four standard errors.
    exact = exact_expected_max_sharpe(n_trials, n_obs)
    assert abs(m.mean - exact) < 4 * m.mean_se, (m.mean, exact, m.mean_se)
    # 2. Against the Bailey-López de Prado expression the system reports. It approximates
    #    the expected maximum of N normals (2.3% high at N = 10, 0.9% at N = 100, 0.4% at
    #    N = 500), hence 3% of its value on top of the four standard errors.
    analytical = res.extras["analytical_expected_max"]
    assert abs(m.mean - analytical) < 0.03 * analytical + 4 * m.mean_se, (m.mean, analytical)
    assert abs(analytical - exact) < 0.03 * exact
    # The reported Monte Carlo standard error is itself right: split the paths into 20
    # batches of 100 and compare the spread of batch means with sd / sqrt(100).
    batches = res.draws["max_sharpe"].reshape(20, 100).mean(axis=1)
    assert batches.std(ddof=1) == pytest.approx(m.std / 10, rel=4 / math.sqrt(2 * 19))


def test_expected_maximum_falls_with_correlation_between_trials() -> None:
    means, ses = [], []
    for k, rho in enumerate((0.0, 0.3, 0.6, 0.9)):
        spec = OverfittingSpec(
            n_trials=50, n_obs=250, n_paths=2000, seed=610 + k, avg_correlation=rho
        )
        res = of.simulate_max_sharpe_null(spec)
        m = res.metrics["max_sharpe"]
        means.append(m.mean)
        ses.append(m.mean_se)
        # E[max] = sqrt(1 - rho) * E[max of independent trials], up to the approximation
        # error of the analytical expression (3%) and Monte Carlo error.
        analytical = res.extras["analytical_expected_max"]
        assert abs(m.mean - analytical) < 0.03 * analytical + 4 * m.mean_se, (rho, m.mean)
        exact = math.sqrt(1 - rho) * exact_expected_max_sharpe(50, 250)
        assert abs(m.mean - exact) < 0.01 * exact + 4 * m.mean_se, (rho, m.mean, exact)
    for a, b, sa, sb in zip(means, means[1:], ses, ses[1:], strict=False):
        assert a - b > 4 * math.hypot(sa, sb)  # each step down is far outside the noise


def test_simulated_p_value_is_calibrated_under_the_null() -> None:
    # Observed "best of 20" Sharpe ratios drawn from the same null with other seeds must
    # get uniform p-values: rejection rates at 5% and 10% within four binomial standard
    # errors (the null itself has 4000 paths, so its own noise is small beside that).
    null = OverfittingSpec(n_trials=20, n_obs=100, n_paths=4000, seed=620)
    observed = of.max_sharpe_draws(null.model_copy(update={"seed": 621, "n_paths": 1500}))
    draws = np.sort(of.max_sharpe_draws(null))
    at_least = 4000 - np.searchsorted(draws, observed, side="left")
    p = (1 + at_least) / 4001
    one = of.simulate_max_sharpe_null(null, observed_sharpe=float(observed[0]))
    assert one.extras["p_value"] == pytest.approx(p[0])
    assert_rate(float((p < 0.05).mean()), 0.05, 1500, "best-of-20 p-value at 5%")
    assert_rate(float((p < 0.10).mean()), 0.10, 1500, "best-of-20 p-value at 10%")


@pytest.mark.parametrize(("method", "seed"), [("bootstrap", 630), ("sign_flip", 631)])
def test_null_from_trials_does_not_over_reject(method: of.NullMethod, seed: int) -> None:
    # 400 datasets of 10 skill-less, correlated (rho 0.3), fat-tailed (t5) strategies
    # over 250 bars. The observed best Sharpe ratio is tested against the null built from
    # the same data, 199 paths. Nominal 10%.
    n_rep, alpha = 400, 0.10
    rng = np.random.default_rng(seed)
    p_values = []
    for i in range(n_rep):
        common = rng.standard_t(5, (250, 1))
        x = 0.01 * (math.sqrt(0.3) * common + math.sqrt(0.7) * rng.standard_t(5, (250, 10)))
        res = of.max_sharpe_null_from_trials(
            x, periods_per_year=PPY, n_paths=199, seed=seed * 1000 + i, method=method, block=2.0
        )
        p_values.append(res.extras["p_value"])
    rate = float(np.mean(np.asarray(p_values) <= alpha))
    assert_rate(rate, alpha, n_rep, f"best-of-10 from trials ({method}) at 10%")


# --- fitted processes -------------------------------------------------------------------

TRUE_PROCESSES = {
    "iid_normal": IIDNormalProcess(mean=0.0004, std=0.012),
    "student_t": StudentTProcess(loc=0.0003, scale=0.009, df=6.0),
    "garch11": Garch11Process(mu=0.0005, omega=2e-6, alpha=0.1, beta=0.8),
    "regime_switching": RegimeSwitchingProcess(
        means=(0.001, -0.002), stds=(0.008, 0.02), p_stay=(0.97, 0.9)
    ),
}


@pytest.mark.parametrize("kind", list(TRUE_PROCESSES))
def test_fitted_process_simulations_reproduce_the_fitted_moments(kind: str) -> None:
    # Data from a known process -> fit -> simulate 1000 paths of 2000 bars from the fit.
    # The simulated mean and variance must equal the FITTED process's theoretical moments
    # within four standard errors (from the spread across paths); and the fit must be
    # near the truth, or agreement with it would mean little.
    truth = TRUE_PROCESSES[kind]
    data = mc.simulate_paths(truth, horizon=5000, n_paths=1, seed=640)[0]
    fitted = mc.fit_process(data, kind, synthetic=True)  # type: ignore[arg-type]
    mu, var = mc.process_mean(fitted), mc.process_variance(fitted)
    assert var == pytest.approx(mc.process_variance(truth), rel=0.15)
    assert mu == pytest.approx(mc.process_mean(truth), abs=4 * math.sqrt(var / 5000))
    # The fitted moments are also the data's own (maximum likelihood matches them).
    assert var == pytest.approx(data.var(), rel=0.1)

    x = mc.simulate_paths(fitted, horizon=2000, n_paths=1000, seed=641)
    means = x.mean(axis=1)
    seconds = ((x - mu) ** 2).mean(axis=1)
    se = math.sqrt(1000)
    assert abs(means.mean() - mu) < 4 * means.std(ddof=1) / se
    assert abs(seconds.mean() - var) < 4 * seconds.std(ddof=1) / se
    assert seconds.std(ddof=1) / se < 0.01 * var  # the variance is pinned down to 1%


def test_fitted_garch_reproduces_unconditional_variance_and_squared_acf() -> None:
    truth = TRUE_PROCESSES["garch11"]
    assert isinstance(truth, Garch11Process)
    data = mc.simulate_paths(truth, horizon=5000, n_paths=1, seed=650)[0]
    fitted = mc.fit_process(data, "garch11", synthetic=True)
    assert isinstance(fitted, Garch11Process)
    assert fitted.alpha == pytest.approx(truth.alpha, abs=0.03)
    assert fitted.beta == pytest.approx(truth.beta, abs=0.08)
    uncond = fitted.omega / (1 - fitted.alpha - fitted.beta)

    # 2000 paths of 2000 bars. For each lag, per-path autocovariance and variance of the
    # squared innovations about the fitted unconditional variance; the ratio of their
    # averages estimates the autocorrelation. Its standard error comes from 40 batches of
    # 50 paths (a ratio has no simple formula; squared GARCH innovations are heavy-tailed).
    x = mc.simulate_paths(fitted, horizon=2000, n_paths=2000, seed=651)
    e2 = (x - fitted.mu) ** 2
    per_path_var = e2.mean(axis=1)
    assert abs(per_path_var.mean() - uncond) < 4 * per_path_var.std(ddof=1) / math.sqrt(2000)
    sq = e2 - uncond
    denom = (sq * sq).mean(axis=1)
    for lag in (1, 2, 5, 10):
        num = (sq[:, lag:] * sq[:, :-lag]).mean(axis=1)
        acf = num.mean() / denom.mean()
        batch = num.reshape(40, 50).mean(axis=1) / denom.reshape(40, 50).mean(axis=1)
        se = batch.std(ddof=1) / math.sqrt(40)
        theory = mc.garch_squared_acf(fitted, lag)
        assert abs(acf - theory) < 4 * se, (lag, acf, theory, se)
        assert se < 0.15 * theory  # the check has teeth
    # Returns are serially uncorrelated; their squares are not.
    e = x - fitted.mu
    assert abs((e[:, 1:] * e[:, :-1]).mean() / (e * e).mean()) < 4 / math.sqrt(x.size)


# --- bootstrap histories ----------------------------------------------------------------


def test_bootstrap_interval_covers_zero_sharpe_in_an_iid_world() -> None:
    # World: 6 assets, 250 bars of i.i.d. returns, and a feature unrelated to them. A
    # strategy trading on the feature has a true Sharpe ratio of exactly zero. For each of
    # 180 such worlds: 39 bootstrap histories (block 10), and the 90% interval between
    # the 5% and 95% quantiles of the strategy's Sharpe ratio across them. ((39 + 1) *
    # 0.05 = 2: the interval's ends are exact order statistics.)
    #
    # Expected coverage. Two documented effects pull in opposite directions. The one-bar
    # link between feature and next return survives a block join with probability
    # 1 - 1/10 = 0.9, so histories are centred on 0.9 times the world's own chance Sharpe
    # ratio, which widens coverage (P(|Z| < 1.645 / 0.9) = 93%). And the block bootstrap
    # understates the sampling spread by a share of order block / T (4% here), which
    # narrows it. The tolerance is four binomial standard errors (8.9 points at 180
    # worlds) around the nominal 90%.
    #
    # A first version of this test used 160 bars and blocks of 25 and covered only 79%:
    # with 6 blocks per history the spread across histories was 22% below the sampling
    # spread (measured: 1.01 against 1.29). That is the block / T bias, not a defect, and
    # is why the engine's documentation asks for blocks much shorter than the sample.
    n_worlds, n_paths, level = 180, 39, 0.90
    spec = BacktestSpec(
        dataset="memory",
        period=Period(start="2000-01-01", end="2001-01-01"),
        signal=SignalSpec(name="feature", params={"name": "s"}, transform="zscore"),
        portfolio=PortfolioSpec(rule="signal_proportional"),
        execution=ExecutionSpec(lag_bars=0),
        costs=CostSpec(commission_bps=0.0, half_spread_bps=0.0),
    )
    covered = 0
    centres, observed, spreads = [], [], []
    for i in range(n_worlds):
        rng = np.random.default_rng(66_000 + i)
        panel = synthetic_panel(
            0.01 * rng.standard_normal((250, 6)), features={"s": rng.standard_normal((250, 6))}
        )
        res = bw.bootstrap_backtest(
            panel, spec, n_paths=n_paths, block=10, seed=67_000 + i, quantiles=(0.05, 0.95)
        )
        m = res.metrics["net_sharpe"]
        covered += m.quantiles[0.05] <= 0.0 <= m.quantiles[0.95]
        centres.append(m.mean)
        spreads.append(m.std)
        observed.append(res.extras["observed_net_sharpe"])
    coverage = covered / n_worlds
    assert abs(coverage - level) <= tolerance(level, n_worlds), coverage
    # The mechanism behind the interval, checked directly:
    # the true Sharpe ratio is zero - the worlds' own Sharpe ratios average to zero;
    obs = np.asarray(observed)
    assert abs(obs.mean()) < 4 * obs.std(ddof=1) / math.sqrt(n_worlds)
    # the spread across histories matches the sampling spread across worlds (within 15%);
    assert np.mean(spreads) == pytest.approx(obs.std(ddof=1), rel=0.15)
    # and histories are centred on a shrunken copy of the world's own outcome.
    slope = float(np.polyfit(obs, np.asarray(centres), 1)[0])
    assert slope == pytest.approx(0.9, abs=0.08)
