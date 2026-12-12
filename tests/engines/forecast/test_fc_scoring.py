# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Scoring rules: hand-computed values, reference implementations, propriety by simulation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, stats
from sklearn.metrics import brier_score_loss, mean_pinball_loss
from sklearn.metrics import log_loss as sk_log_loss

from quantlab.engines.forecast.scoring import (
    absolute_error,
    brier_score,
    crps_ensemble,
    crps_normal,
    interval_score,
    log_loss,
    log_score_normal,
    mean_score,
    oos_r2,
    pinball_loss,
    qlike,
    squared_error,
)
from quantlab.engines.stats.types import StatsInputError

# ------------------------------------------------------------------------------ known answers


def test_point_losses_known_answers() -> None:
    y = np.array([1.0, -2.0, 0.5])
    f = np.array([0.0, 1.0, 0.5])
    # errors: 1, -3, 0
    assert np.allclose(squared_error(y, f), [1.0, 9.0, 0.0])
    assert np.allclose(absolute_error(y, f), [1.0, 3.0, 0.0])
    assert mean_score(squared_error(y, f)) == pytest.approx(10.0 / 3.0)
    # scalar forecasts are broadcast
    assert np.allclose(squared_error(y, 0.0), y**2)


def test_qlike_known_answers() -> None:
    # y/h = 2: 2 - ln 2 - 1 = 0.306853; y/h = 0.5: 0.5 + ln 2 - 1 = 0.193147; y = h: 0.
    out = qlike(np.array([2.0, 1.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert np.allclose(out, [1.0 - np.log(2.0), np.log(2.0) - 0.5, 0.0])
    assert out[0] == pytest.approx(0.3068528194)
    assert out[1] == pytest.approx(0.1931471806)
    # under-prediction of variance (h < y) costs more than over-prediction by the same factor
    assert out[0] > out[1]


def test_pinball_known_answers_and_sklearn() -> None:
    # y=3, q=1, tau=0.9: 0.9 * 2 = 1.8;  y=1, q=3: 0.1 * 2 = 0.2;  y=q: 0.
    out = pinball_loss(np.array([3.0, 1.0, 2.0]), np.array([1.0, 3.0, 2.0]), 0.9)
    assert np.allclose(out, [1.8, 0.2, 0.0])
    rng = np.random.default_rng(0)
    y, q = rng.standard_normal(200), rng.standard_normal(200)
    for tau in (0.05, 0.5, 0.8):
        assert mean_score(pinball_loss(y, q, tau)) == pytest.approx(
            mean_pinball_loss(y, q, alpha=tau), rel=1e-12
        )
    # tau = 0.5 is half the absolute error
    assert np.allclose(pinball_loss(y, q, 0.5), 0.5 * absolute_error(y, q))


def test_interval_score_known_answers() -> None:
    # [0, 2], alpha = 0.1 -> width 2, penalty 2/alpha = 20 per unit of miss.
    # y = 1: 2;  y = 3: 2 + 20 * 1 = 22;  y = -0.5: 2 + 20 * 0.5 = 12.
    out = interval_score(np.array([1.0, 3.0, -0.5]), 0.0, 2.0, 0.1)
    assert np.allclose(out, [2.0, 22.0, 12.0])
    # Gneiting-Raftery: interval score = (2/alpha) * (pinball(l, a/2) + pinball(u, 1 - a/2))
    rng = np.random.default_rng(1)
    y = rng.standard_normal(100)
    lo, hi = rng.uniform(-2, -1, 100), rng.uniform(1, 2, 100)
    alpha = 0.2
    via_pinball = (2.0 / alpha) * (
        pinball_loss(y, lo, alpha / 2) + pinball_loss(y, hi, 1 - alpha / 2)
    )
    assert np.allclose(interval_score(y, lo, hi, alpha), via_pinball)


def test_log_score_normal_matches_scipy() -> None:
    rng = np.random.default_rng(2)
    y, mu = rng.standard_normal(50), rng.standard_normal(50)
    sigma = rng.uniform(0.5, 2.0, 50)
    assert np.allclose(log_score_normal(y, mu, sigma), -stats.norm.logpdf(y, mu, sigma))
    # y = mu, sigma = 1: 0.5 * ln(2 pi) = 0.918939
    assert log_score_normal(np.array([0.0]), 0.0, 1.0)[0] == pytest.approx(0.9189385332)


def test_crps_normal_known_value_and_numerical_integral() -> None:
    # y = mu: sigma * (2 * phi(0) - 1/sqrt(pi)) = sigma * (0.7978845608 - 0.5641895835)
    assert crps_normal(np.array([1.0]), 1.0, 2.0)[0] == pytest.approx(2.0 * 0.2336949773)
    # Definition: CRPS = integral (F(x) - 1{x >= y})^2 dx
    for y0, mu, sigma in ((0.3, 0.0, 1.0), (-1.5, 0.5, 0.7), (4.0, 1.0, 2.0)):

        def integrand(x: float, y0: float = y0, mu: float = mu, sigma: float = sigma) -> float:
            return float((stats.norm.cdf(x, mu, sigma) - (x >= y0)) ** 2)

        left, _ = integrate.quad(integrand, mu - 12 * sigma, y0, epsabs=1e-12)
        right, _ = integrate.quad(integrand, y0, mu + 12 * sigma, epsabs=1e-12)
        assert crps_normal(np.array([y0]), mu, sigma)[0] == pytest.approx(left + right, abs=1e-9)


def test_crps_ensemble_hand_computed() -> None:
    # y = 0, members {1, 2, 4}: mean |x - y| = 7/3.
    # sum_i sum_j |x_i - x_j| = 2 * (1 + 3 + 2) = 12.
    # standard: 7/3 - 12 / (2 * 9) = 7/3 - 2/3 = 5/3;  fair: 7/3 - 12 / (2 * 3 * 2) = 4/3.
    y = np.array([0.0])
    x = np.array([[4.0, 1.0, 2.0]])
    assert crps_ensemble(y, x)[0] == pytest.approx(5.0 / 3.0)
    assert crps_ensemble(y, x, fair=True)[0] == pytest.approx(4.0 / 3.0)


def test_crps_ensemble_brute_force_pairwise() -> None:
    rng = np.random.default_rng(3)
    y = rng.standard_normal(7)
    x = rng.standard_normal((7, 13))
    m = x.shape[1]
    pair = np.abs(x[:, :, None] - x[:, None, :]).sum(axis=(1, 2))
    t1 = np.abs(x - y[:, None]).mean(axis=1)
    assert np.allclose(crps_ensemble(y, x), t1 - pair / (2 * m * m))
    assert np.allclose(crps_ensemble(y, x, fair=True), t1 - pair / (2 * m * (m - 1)))


def test_crps_reduces_to_absolute_error_for_point_mass() -> None:
    y = np.array([0.3, -1.0, 2.0])
    point = np.array([1.0, -1.0, 0.5])
    assert np.allclose(crps_ensemble(y, point[:, None]), absolute_error(y, point))
    assert np.allclose(crps_ensemble(y, np.repeat(point[:, None], 9, axis=1)), np.abs(y - point))
    # normal forecast with vanishing sigma
    assert np.allclose(crps_normal(y, point, 1e-9), absolute_error(y, point), atol=1e-8)


def test_crps_closed_form_agrees_with_large_ensemble() -> None:
    rng = np.random.default_rng(4)
    t, m = 40, 20_000
    mu = rng.standard_normal(t)
    sigma = rng.uniform(0.5, 2.0, t)
    y = mu + sigma * rng.standard_normal(t)
    x = mu[:, None] + sigma[:, None] * rng.standard_normal((t, m))
    exact = crps_normal(y, mu, sigma)
    # Monte-Carlo error of each term is O(sigma / sqrt(M)) ~ 0.014 at worst.
    assert np.max(np.abs(crps_ensemble(y, x) - exact)) < 0.03
    assert np.max(np.abs(crps_ensemble(y, x, fair=True) - exact)) < 0.03


def test_fair_ensemble_crps_is_unbiased_and_standard_is_biased_up() -> None:
    # With M = 4 members from N(0,1): E[standard] - CRPS = E|X - X'| / (2M) = (2/sqrt(pi)) / 8.
    rng = np.random.default_rng(5)
    t, m = 200_000, 4
    y = rng.standard_normal(t)
    x = rng.standard_normal((t, m))
    target = mean_score(crps_normal(y, 0.0, 1.0))
    fair = mean_score(crps_ensemble(y, x, fair=True))
    standard = mean_score(crps_ensemble(y, x))
    assert fair == pytest.approx(target, abs=0.006)
    assert standard - fair == pytest.approx((2 / np.sqrt(np.pi)) / (2 * m), abs=0.003)


def test_brier_and_log_loss_known_answers_and_sklearn() -> None:
    o = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.array([0.9, 0.2, 0.4, 0.5])
    # Brier: 0.01, 0.04, 0.36, 0.25
    assert np.allclose(brier_score(o, p), [0.01, 0.04, 0.36, 0.25])
    # log loss: -ln 0.9, -ln 0.8, -ln 0.4, -ln 0.5
    assert np.allclose(log_loss(o, p), -np.log([0.9, 0.8, 0.4, 0.5]))
    rng = np.random.default_rng(6)
    prob = rng.uniform(0.02, 0.98, 500)
    out = (rng.random(500) < prob).astype(float)
    assert mean_score(brier_score(out, prob)) == pytest.approx(
        brier_score_loss(out, prob), rel=1e-12
    )
    assert mean_score(log_loss(out, prob)) == pytest.approx(sk_log_loss(out, prob), rel=1e-12)


def test_log_loss_clips_certain_wrong_forecasts() -> None:
    out = log_loss(np.array([1.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0]), eps=1e-6)
    assert np.allclose(out[:2], -np.log(1e-6))
    assert out[2] == pytest.approx(1e-6, rel=1e-3)
    assert np.all(np.isfinite(out))


def test_oos_r2_known_answer() -> None:
    # SSE model = 0 + 0 + 1 = 1; SSE benchmark = 1 + 0 + 1 = 2; R2 = 1 - 1/2.
    assert oos_r2([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], [2.0, 2.0, 2.0]) == pytest.approx(0.5)
    assert oos_r2([1.0, 2.0, 3.0], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0]) == pytest.approx(0.0)
    # worse than the benchmark is negative
    assert oos_r2([1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [2.0, 2.0, 2.0]) == pytest.approx(-3.0)


# ---------------------------------------------------------------------------------- propriety


def test_propriety_distributional_scores() -> None:
    """The true N(0.3, 1.5^2) scores better on average than any perturbed forecast."""
    rng = np.random.default_rng(10)
    y = 0.3 + 1.5 * rng.standard_normal(100_000)
    for rule in (log_score_normal, crps_normal):
        truth = mean_score(rule(y, 0.3, 1.5))
        for mu, sigma in ((0.6, 1.5), (0.0, 1.5), (0.3, 1.0), (0.3, 2.2), (0.8, 2.0)):
            assert mean_score(rule(y, mu, sigma)) > truth


def test_propriety_quantile_and_interval() -> None:
    rng = np.random.default_rng(11)
    y = rng.standard_t(5, 200_000)
    for tau in (0.05, 0.5, 0.9):
        q_true = float(stats.t.ppf(tau, 5))
        truth = mean_score(pinball_loss(y, q_true, tau))
        for shift in (-0.4, -0.15, 0.15, 0.4):
            assert mean_score(pinball_loss(y, q_true + shift, tau)) > truth
    alpha = 0.1
    lo, hi = float(stats.t.ppf(alpha / 2, 5)), float(stats.t.ppf(1 - alpha / 2, 5))
    truth = mean_score(interval_score(y, lo, hi, alpha))
    for scale in (0.6, 0.85, 1.2, 1.6):
        assert mean_score(interval_score(y, lo * scale, hi * scale, alpha)) > truth


def test_propriety_point_and_probability_scores() -> None:
    rng = np.random.default_rng(12)
    y = rng.exponential(1.0, 200_000)  # mean 1, median ln 2
    assert mean_score(squared_error(y, 1.0)) < mean_score(squared_error(y, np.log(2.0)))
    assert mean_score(absolute_error(y, np.log(2.0))) < mean_score(absolute_error(y, 1.0))
    p_true = rng.uniform(0.05, 0.95, 200_000)
    out = (rng.random(200_000) < p_true).astype(float)
    for rule in (brier_score, log_loss):
        truth = mean_score(rule(out, p_true))
        overconfident = np.clip(0.5 + 1.5 * (p_true - 0.5), 0.01, 0.99)
        hedged = 0.5 + 0.5 * (p_true - 0.5)
        shifted = np.clip(p_true + 0.1, 0.01, 0.99)
        for other in (overconfident, hedged, shifted):
            assert mean_score(rule(out, other)) > truth


def test_qlike_and_mse_rank_correctly_with_a_noisy_proxy() -> None:
    """Patton (2011): with a conditionally unbiased noisy proxy the true variance still wins."""
    rng = np.random.default_rng(13)
    n = 200_000
    true_var = np.exp(0.5 * rng.standard_normal(n))
    proxy = true_var * rng.chisquare(1, n)  # squared return: unbiased, very noisy
    for other in (0.6 * true_var, 1.6 * true_var, np.full(n, float(np.mean(true_var)))):
        assert mean_score(qlike(proxy, true_var)) < mean_score(qlike(proxy, other))
        assert mean_score(squared_error(proxy, true_var)) < mean_score(squared_error(proxy, other))


# --------------------------------------------------------------------------------- edge cases


def test_shape_and_value_errors() -> None:
    y = np.array([1.0, 2.0, 3.0])
    with pytest.raises(StatsInputError):
        squared_error(y, np.array([1.0, 2.0]))
    with pytest.raises(StatsInputError):
        absolute_error(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(StatsInputError):
        squared_error(np.array([]), np.array([]))
    with pytest.raises(StatsInputError):
        squared_error(np.ones((2, 2)), np.ones((2, 2)))
    with pytest.raises(StatsInputError):
        mean_score(np.array([1.0, np.inf]))


def test_qlike_rejects_non_positive_inputs() -> None:
    with pytest.raises(StatsInputError, match="forecast_var"):
        qlike(np.array([1.0, 1.0]), np.array([1.0, 0.0]))
    with pytest.raises(StatsInputError, match="forecast_var"):
        qlike(np.array([1.0, 1.0]), np.array([1.0, -0.5]))
    with pytest.raises(StatsInputError, match="realised_var"):
        qlike(np.array([0.0, 1.0]), np.array([1.0, 1.0]))


def test_parameter_domain_errors() -> None:
    y = np.array([0.0, 1.0])
    for tau in (0.0, 1.0, -0.1):
        with pytest.raises(StatsInputError):
            pinball_loss(y, y, tau)
    with pytest.raises(StatsInputError):
        interval_score(y, 0.0, 1.0, 0.0)
    with pytest.raises(StatsInputError):
        interval_score(y, 1.0, 0.0, 0.1)  # lower > upper
    for rule in (log_score_normal, crps_normal):
        with pytest.raises(StatsInputError):
            rule(y, 0.0, 0.0)
        with pytest.raises(StatsInputError):
            rule(y, 0.0, np.array([1.0, -1.0]))
    with pytest.raises(StatsInputError):
        crps_ensemble(y, np.ones((3, 4)))
    with pytest.raises(StatsInputError):
        crps_ensemble(y, np.ones(2))
    with pytest.raises(StatsInputError):
        crps_ensemble(y, np.ones((2, 1)), fair=True)
    with pytest.raises(StatsInputError):
        brier_score(np.array([0.0, 2.0]), np.array([0.5, 0.5]))
    with pytest.raises(StatsInputError):
        brier_score(np.array([0.0, 1.0]), np.array([0.5, 1.5]))
    with pytest.raises(StatsInputError):
        log_loss(np.array([0.0, 1.0]), np.array([0.5, -0.1]))
    with pytest.raises(StatsInputError):
        log_loss(np.array([0.0, 1.0]), np.array([0.5, 0.5]), eps=0.0)
    with pytest.raises(StatsInputError):
        oos_r2(y, y, y)  # benchmark SSE is zero


# ------------------------------------------------------------ quantile score (2026-12-10)


def test_quantile_score_by_hand_and_against_sklearn() -> None:
    from quantlab.engines.forecast.scoring import quantile_score

    y = np.array([0.0, 1.0])
    q = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    levels = np.array([0.1, 0.5, 0.9])
    # y = 0: losses 0.1*1, 0, 0.1*1 -> mean 0.0667, times 2. y = 1: 0.1*2, 0.5*1, 0 -> 0.2333.
    np.testing.assert_allclose(quantile_score(y, q, levels), [2 * 0.2 / 3, 2 * 0.7 / 3])
    rng = np.random.default_rng(0)
    yy = rng.normal(size=200)
    qq = np.sort(rng.normal(size=(200, 3)), axis=1)
    ours = quantile_score(yy, qq, levels).mean()
    ref = 2 * np.mean([mean_pinball_loss(yy, qq[:, j], alpha=a) for j, a in enumerate(levels)])
    assert ours == pytest.approx(ref, rel=1e-12)


def test_quantile_score_approximates_the_normal_crps() -> None:
    """Laio and Tamea (2007): CRPS is the integral of twice the pinball loss over the
    levels; a fine even grid of normal quantiles must reproduce the closed form."""
    from scipy.stats import norm

    from quantlab.engines.forecast.scoring import crps_normal, quantile_score

    levels = np.arange(1, 200) / 200.0
    rng = np.random.default_rng(1)
    y = rng.normal(0.3, 1.5, size=500)
    mu, sigma = np.full(500, 0.1), np.full(500, 1.2)
    q = mu[:, None] + sigma[:, None] * norm.ppf(levels)[None, :]
    approx = quantile_score(y, q, levels).mean()
    exact = crps_normal(y, mu, sigma).mean()
    assert approx == pytest.approx(exact, rel=0.01)


def test_quantile_score_is_lowest_for_the_true_quantiles() -> None:
    from scipy.stats import norm

    from quantlab.engines.forecast.scoring import quantile_score

    levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    y = np.random.default_rng(2).standard_normal(20_000)
    truth = np.tile(norm.ppf(levels), (y.size, 1))
    best = quantile_score(y, truth, levels).mean()
    for wrong in (0.7 * truth, 1.4 * truth, truth + 0.2):
        assert quantile_score(y, wrong, levels).mean() > best


def test_quantile_score_refuses_bad_inputs() -> None:
    from quantlab.engines.forecast.scoring import cell_losses, quantile_score
    from quantlab.engines.stats.types import StatsInputError

    y, q = np.zeros(2), np.zeros((2, 2))
    with pytest.raises(StatsInputError, match="shape"):
        quantile_score(y, np.zeros((2, 3)), [0.1, 0.9])
    with pytest.raises(StatsInputError, match="strictly between"):
        quantile_score(y, q, [0.0, 0.9])
    with pytest.raises(StatsInputError, match="levels"):
        cell_losses("quantile_score", y, q)
