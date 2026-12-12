# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The overfitting demonstration (fast checks; calibration is in the slow suite)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from quantlab.domain.errors import SpecError
from quantlab.domain.simulation import OverfittingSpec
from quantlab.engines.simulate import overfitting as of
from quantlab.engines.stats.sharpe import expected_max_sharpe


def test_reproducible_and_independent_of_path_order() -> None:
    spec = OverfittingSpec(n_trials=15, n_obs=60, n_paths=20, seed=3, avg_correlation=0.3)
    full = of.max_sharpe_draws(spec)
    assert np.array_equal(full, of.max_sharpe_draws(spec))
    assert not np.array_equal(full, of.max_sharpe_draws(spec.model_copy(update={"seed": 4})))
    assert np.array_equal(full, of.max_sharpe_draws(spec, paths=range(19, -1, -1))[::-1])
    chunks = [of.max_sharpe_draws(spec, paths=ids) for ids in (range(13, 20), range(13))]
    assert np.array_equal(full, np.concatenate(chunks[::-1]))
    bigger = spec.model_copy(update={"n_paths": 50})
    assert np.array_equal(full, of.max_sharpe_draws(bigger, paths=range(20)))
    res = of.simulate_max_sharpe_null(spec)
    assert np.array_equal(res.draws["max_sharpe"], full)
    assert res.summary() == of.simulate_max_sharpe_null(spec).summary()


def test_sharpe_std_formula_against_simulation() -> None:
    # T = 30, 252 periods: s = sqrt(252 * 29 / (30 * 27)) = 3.0037. The naive sqrt(252/30)
    # = 2.898 is 3.5% too small. With a single trial the "maximum" is one Sharpe estimate.
    s = of.null_sharpe_std(30, 252.0)
    assert s == pytest.approx(math.sqrt(252 * 29 / (30 * 27)))
    draws = of.max_sharpe_draws(OverfittingSpec(n_trials=1, n_obs=30, n_paths=20000, seed=1))
    # sd of a sample sd of n values with kurtosis near 3: s / sqrt(2n) = 0.5%; allow 4.
    assert draws.std(ddof=1) == pytest.approx(s, rel=0.02)
    assert abs(draws.mean()) < 4 * s / math.sqrt(20000)
    with pytest.raises(SpecError):
        of.null_sharpe_std(3, 252.0)


def test_best_of_n_matches_the_analytical_expectation() -> None:
    # 20 trials of 120 bars, 2000 paths. The Bailey-López de Prado expression overstates
    # the exact expected maximum of 20 normals (1.867) by about 1.5%: tolerance is 3% of
    # the analytical value plus 4 Monte Carlo standard errors.
    spec = OverfittingSpec(n_trials=20, n_obs=120, n_paths=2000, seed=10)
    res = of.simulate_max_sharpe_null(spec)
    m = res.metrics["max_sharpe"]
    analytical = res.extras["analytical_expected_max"]
    assert analytical == pytest.approx(expected_max_sharpe(20, of.null_sharpe_std(120, 252.0)))
    assert abs(m.mean - analytical) < 0.03 * analytical + 4 * m.mean_se
    assert m.mean > 2.0  # an annualised Sharpe above 2 from nothing at all
    assert res.extras["sharpe_std"] == of.null_sharpe_std(120, 252.0)
    assert any("zero true mean" in label for label in res.labels)


def test_single_trial_has_nothing_to_select() -> None:
    res = of.simulate_max_sharpe_null(OverfittingSpec(n_trials=1, n_obs=100, n_paths=2000, seed=2))
    assert res.extras["analytical_expected_max"] == 0.0
    assert abs(res.metrics["max_sharpe"].mean) < 4 * res.metrics["max_sharpe"].mean_se


def test_correlated_trials_have_a_lower_expected_maximum() -> None:
    means = []
    for rho in (0.0, 0.5, 0.9):
        spec = OverfittingSpec(n_trials=30, n_obs=100, n_paths=1500, seed=5, avg_correlation=rho)
        res = of.simulate_max_sharpe_null(spec)
        m = res.metrics["max_sharpe"]
        means.append(m.mean)
        # Analytical value scales by sqrt(1 - rho).
        assert res.extras["analytical_expected_max"] == pytest.approx(
            math.sqrt(1 - rho) * expected_max_sharpe(30, of.null_sharpe_std(100, 252.0))
        )
        assert abs(m.mean - res.extras["analytical_expected_max"]) < (
            0.03 * res.extras["analytical_expected_max"] + 4 * m.mean_se
        )
    assert means[0] > means[1] > means[2]


def test_observed_sharpe_is_placed_in_the_null_distribution() -> None:
    spec = OverfittingSpec(n_trials=20, n_obs=120, n_paths=999, seed=10)
    base = of.simulate_max_sharpe_null(spec)
    assert "p_value" not in base.extras
    draws = base.draws["max_sharpe"]
    median = float(np.median(draws))
    res = of.simulate_max_sharpe_null(spec, observed_sharpe=median)
    # The median of 999 draws: 500 draws are >= it, so p = 501 / 1000.
    assert res.extras["p_value"] == pytest.approx(0.501)
    assert res.extras["p_value_mcse"] == pytest.approx(math.sqrt((500 / 999) * (499 / 999) / 999))
    assert res.extras["observed_percentile"] == pytest.approx(499 / 999)
    top = of.simulate_max_sharpe_null(spec, observed_sharpe=100.0)
    assert top.extras["p_value"] == pytest.approx(1 / 1000)  # never zero
    assert top.extras["p_value_mcse"] == 0.0
    # A Sharpe ratio of 2 looks excellent alone and is unremarkable as the best of 20.
    two = of.simulate_max_sharpe_null(spec, observed_sharpe=2.0)
    assert two.extras["p_value"] > 0.3
    with pytest.raises(SpecError):
        of.simulate_max_sharpe_null(spec, observed_sharpe=float("nan"))


def _noise_trials(seed: int, t: int = 250, k: int = 12, rho: float = 0.3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((t, 1))
    return 0.01 * (math.sqrt(rho) * common + math.sqrt(1 - rho) * rng.standard_normal((t, k)))


@pytest.mark.parametrize("method", ["bootstrap", "sign_flip"])
def test_null_from_trials_reproducible_and_order_independent(method: of.NullMethod) -> None:
    x = _noise_trials(1)
    kw = {"periods_per_year": 252.0, "n_paths": 16, "seed": 4, "method": method, "block": 3.0}
    full = of.trial_null_draws(x, **kw)
    assert np.array_equal(full, of.trial_null_draws(x, **kw))
    assert np.array_equal(full, of.trial_null_draws(x, paths=range(15, -1, -1), **kw)[::-1])
    chunks = [of.trial_null_draws(x, paths=ids, **kw) for ids in (range(9, 16), range(9))]
    assert np.array_equal(full, np.concatenate(chunks[::-1]))
    res = of.max_sharpe_null_from_trials(
        x, periods_per_year=252.0, n_paths=16, seed=4, method=method, block=3.0
    )
    assert np.array_equal(res.draws["max_sharpe"], full)
    assert res.kind == f"overfitting_null_{method}"


@pytest.mark.parametrize("method", ["bootstrap", "sign_flip"])
def test_null_from_trials_separates_noise_from_a_real_effect(method: of.NullMethod) -> None:
    noise = _noise_trials(7)
    res = of.max_sharpe_null_from_trials(
        noise, periods_per_year=252.0, n_paths=400, seed=1, method=method
    )
    sharpes = noise.mean(axis=0) / noise.std(axis=0, ddof=1) * math.sqrt(252)
    assert res.extras["best_trial_sharpe"] == pytest.approx(sharpes.max())
    assert res.extras["observed_sharpe"] == res.extras["best_trial_sharpe"]  # the default
    assert res.extras["p_value"] > 0.05
    assert res.extras["n_trials"] == 12.0
    assert ("block" in res.extras) == (method == "bootstrap")
    # The null keeps the trials' correlation: its mean is close to the equicorrelated
    # Gaussian null with the same N, T and rho = 0.3 (analytical value, 5% + 4 MCSE).
    m = res.metrics["max_sharpe"]
    reference = math.sqrt(0.7) * expected_max_sharpe(12, of.null_sharpe_std(250, 252.0))
    assert abs(m.mean - reference) < 0.05 * reference + 4 * m.mean_se

    real = noise.copy()
    real[:, 3] += 0.005  # one strategy with a true annualised Sharpe near 8 (t-stat 8)
    strong = of.max_sharpe_null_from_trials(
        real, periods_per_year=252.0, n_paths=400, seed=1, method=method
    )
    assert strong.extras["p_value"] < 0.02
    # Sign flips keep the planted mean's magnitude in the data (as variance); the
    # bootstrap removes it. Either way the null is centred far below the observed best.
    assert strong.metrics["max_sharpe"].quantiles[0.95] < strong.extras["observed_sharpe"]


def test_sign_flip_keeps_magnitudes_and_bootstrap_removes_means() -> None:
    # One trial, so the "maximum" is the Sharpe ratio of the transformed series itself.
    x = _noise_trials(3, k=1) + 0.004  # a large positive mean
    flips = of.trial_null_draws(x, periods_per_year=252.0, n_paths=600, seed=2, method="sign_flip")
    boots = of.trial_null_draws(
        x, periods_per_year=252.0, n_paths=600, seed=2, method="bootstrap", block=1.0
    )
    for draws in (flips, boots):  # both nulls are centred on zero despite the mean
        assert abs(draws.mean()) < 4 * draws.std(ddof=1) / math.sqrt(600)
    observed = float(x.mean() / x.std(ddof=1) * math.sqrt(252))
    assert observed > flips.max()
    assert observed > boots.max()


def test_validation_errors() -> None:
    x = _noise_trials(1)
    kw = {"periods_per_year": 252.0, "n_paths": 10, "seed": 1}
    with pytest.raises(SpecError, match=r"\[T, K\]"):
        of.max_sharpe_null_from_trials(x[:, 0], **kw)
    with pytest.raises(SpecError, match="at least 11"):
        of.max_sharpe_null_from_trials(x[:8], **kw)
    with pytest.raises(SpecError, match="NaN"):
        of.max_sharpe_null_from_trials(np.where(x > 0.03, np.nan, x), **kw)
    with pytest.raises(SpecError, match="constant"):
        of.max_sharpe_null_from_trials(np.column_stack([x, np.zeros(250)]), **kw)
    with pytest.raises(SpecError, match="unknown null method"):
        of.trial_null_draws(x, method="shuffle", **kw)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="periods_per_year"):
        of.max_sharpe_null_from_trials(x, periods_per_year=0.0, n_paths=10, seed=1)
    with pytest.raises(ValidationError):
        of.max_sharpe_null_from_trials(x, periods_per_year=252.0, n_paths=1, seed=1)
    with pytest.raises(ValidationError):
        OverfittingSpec(n_trials=0, n_obs=100, n_paths=10, seed=1)
    with pytest.raises(ValidationError):
        OverfittingSpec(n_trials=5, n_obs=3, n_paths=10, seed=1)
    with pytest.raises(ValidationError):
        OverfittingSpec(n_trials=5, n_obs=100, n_paths=10, seed=1, avg_correlation=1.0)
    with pytest.raises(ValidationError):
        OverfittingSpec(n_trials=5, n_obs=100, n_paths=10, seed=1, avg_correlation=-0.1)
