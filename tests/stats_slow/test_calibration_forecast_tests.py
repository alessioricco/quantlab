# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Calibration (size) and power of the forecast comparison tests and calibration diagnostics.

Every test simulates many datasets with a fixed seed and compares a rejection or coverage
rate with its nominal value. Tolerances are four binomial standard errors,
``4 * sqrt(p (1 - p) / reps)``, as prescribed in docs/09-testing.md. Where a method is
known from its source paper to be conservative (Clark-West) the assertion is one-sided
and says so.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy import special, stats

from quantlab.engines.forecast.calibration import (
    interval_coverage,
    pit_uniformity_test,
    pit_values_normal,
)
from quantlab.engines.stats.forecast_tests import (
    clark_west,
    diebold_mariano,
    giacomini_white,
    model_confidence_set,
)

FloatArray = np.ndarray


def tol(p: float, reps: int) -> float:
    return 4.0 * float(np.sqrt(p * (1.0 - p) / reps))


def ma_errors(rng: np.random.Generator, reps: int, n: int, q: int) -> FloatArray:
    """``[reps, n]`` Gaussian MA(q) series with unit variance (h = q + 1 step forecast errors)."""
    e = rng.standard_normal((reps, n + q))
    return sum(e[:, k : k + n] for k in range(q + 1)) / np.sqrt(q + 1)


def rejection_rate(p_values: list[float], level: float) -> float:
    return float(np.mean(np.asarray(p_values) < level))


# ------------------------------------------------------------------------ Diebold-Mariano


def test_dm_size_one_step() -> None:
    """h = 1, n = 100, squared-error losses of two equally accurate, correlated forecasts."""
    reps, n = 2000, 100
    rng = np.random.default_rng(20261)
    common = rng.standard_normal((reps, n))
    ea = 0.6 * common + 0.8 * rng.standard_normal((reps, n))
    eb = 0.6 * common + 0.8 * rng.standard_normal((reps, n))
    p = [diebold_mariano(ea[i] ** 2, eb[i] ** 2).p_value for i in range(reps)]
    for level in (0.05, 0.10):
        assert abs(rejection_rate(p, level) - level) <= tol(level, reps)


def test_dm_size_overlapping_five_step_with_hln() -> None:
    """h = 5: forecast errors are MA(4), so the loss differential is autocorrelated to lag 4.

    n = 200. With the HLN correction the size is within tolerance; without it (normal
    reference, no factor) the test rejects more often, which is why the correction is the
    default. (At n = 60 the corrected test still rejects about 7-8% at the 5% level: the
    small-sample over-rejection documented by HLN and in the function docstring.)
    """
    reps, n, h = 2000, 200, 5
    rng = np.random.default_rng(20262)
    la = ma_errors(rng, reps, n, h - 1) ** 2
    lb = ma_errors(rng, reps, n, h - 1) ** 2
    corrected = [diebold_mariano(la[i], lb[i], horizon=h).p_value for i in range(reps)]
    raw = [
        diebold_mariano(la[i], lb[i], horizon=h, hln_correction=False).p_value for i in range(reps)
    ]
    for level in (0.05, 0.10):
        assert abs(rejection_rate(corrected, level) - level) <= tol(level, reps)
    assert rejection_rate(raw, 0.05) > rejection_rate(corrected, 0.05)
    # ignoring the overlap (horizon=1 on MA(4) losses) over-rejects badly
    naive = [diebold_mariano(la[i], lb[i]).p_value for i in range(reps)]
    assert rejection_rate(naive, 0.05) > 0.05 + 2 * tol(0.05, reps)


def test_dm_one_sided_size() -> None:
    reps, n = 2000, 150
    rng = np.random.default_rng(20263)
    la = rng.standard_normal((reps, n)) ** 2
    lb = rng.standard_normal((reps, n)) ** 2
    p = [diebold_mariano(la[i], lb[i], alternative="less").p_value for i in range(reps)]
    assert abs(rejection_rate(p, 0.05) - 0.05) <= tol(0.05, reps)


def test_dm_power_rises_with_accuracy_gap_and_sample_size() -> None:
    reps = 600
    rng = np.random.default_rng(20264)

    def power(scale_b: float, n: int) -> float:
        la = rng.standard_normal((reps, n)) ** 2
        lb = (scale_b * rng.standard_normal((reps, n))) ** 2
        # H1: A better (lower loss)
        return rejection_rate(
            [diebold_mariano(la[i], lb[i], alternative="less").p_value for i in range(reps)], 0.05
        )

    rates = [power(s, 100) for s in (1.0, 1.15, 1.3, 1.6)]
    assert abs(rates[0] - 0.05) <= tol(0.05, reps)
    assert rates[0] < rates[1] < rates[2] < rates[3]
    assert rates[3] > 0.95
    assert power(1.15, 400) > rates[1] + 0.15


# ----------------------------------------------------------------------------- Clark-West


def _nested_recursive_forecasts(
    rng: np.random.Generator, reps: int, beta: float, horizon: int, total: int, first: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Recursive (expanding-window) OLS forecasts from nested models, vectorised over reps.

    DGP: ``y_{s+1} = beta * x_s + e_{s+1}``; the target at origin ``s`` is the ``horizon``-period
    sum ``y_{s+1} + ... + y_{s+h}`` (overlapping for ``h > 1``). Small model: recursive mean
    of the target. Large model: recursive OLS of the target on a constant and ``x_s``. A
    forecast made at origin ``t`` uses only pairs ``(x_s, target_s)`` with ``s <= t - h``,
    i.e. targets fully realised by ``t``. Returns ``(target, f_small, f_large)`` for origins
    ``first .. total - 1``.
    """
    x = rng.standard_normal((reps, total + horizon))
    e = rng.standard_normal((reps, total + horizon))
    y = np.zeros_like(x)
    y[:, 1:] = beta * x[:, :-1] + e[:, 1:]
    cs = np.cumsum(y, axis=1)
    target = (cs[:, horizon:] - cs[:, :-horizon])[:, :total]
    x = x[:, :total]
    n_cum = np.cumsum(np.ones_like(x), axis=1)
    sx, sy = np.cumsum(x, axis=1), np.cumsum(target, axis=1)
    sxx, sxy = np.cumsum(x * x, axis=1), np.cumsum(x * target, axis=1)
    origins = np.arange(first, total)
    k = origins - horizon
    n = n_cum[:, k]
    mx, my = sx[:, k] / n, sy[:, k] / n
    slope = (sxy[:, k] - n * mx * my) / (sxx[:, k] - n * mx * mx)
    f_large = (my - slope * mx) + slope * x[:, origins]
    return target[:, origins], my, f_large


@pytest.mark.parametrize("horizon", [1, 3])
def test_clark_west_size_at_or_below_nominal_under_nested_null(horizon: int) -> None:
    """The extra regressor has a zero coefficient; forecasts come from recursive OLS.

    Clark and West (2007) show the test is approximately normal and, if anything,
    undersized (actual size about 0.05-0.10 at nominal 0.10). So the assertion is
    one-sided: the rejection rate does not exceed nominal by more than the tolerance, and
    it is not degenerate. The plain DM test on the same losses is far more undersized,
    which is the reason the adjustment exists.
    """
    reps = 2000
    rng = np.random.default_rng(20270 + horizon)
    y, fs, fl = _nested_recursive_forecasts(rng, reps, 0.0, horizon, total=200, first=80)
    cw = [clark_west(y[i], fs[i], fl[i], horizon=horizon).p_value for i in range(reps)]
    dm = [
        diebold_mariano(
            (y[i] - fs[i]) ** 2, (y[i] - fl[i]) ** 2, horizon=horizon, alternative="greater"
        ).p_value
        for i in range(reps)
    ]
    for level in (0.05, 0.10):
        rate = rejection_rate(cw, level)
        assert rate <= level + tol(level, reps)
        assert rate >= level / 4
    assert rejection_rate(dm, 0.10) < rejection_rate(cw, 0.10) - 0.02


def test_clark_west_power_rises_with_coefficient() -> None:
    reps = 600
    rng = np.random.default_rng(20275)
    rates = []
    dm_rates = []
    for beta in (0.0, 0.1, 0.2, 0.35):
        y, fs, fl = _nested_recursive_forecasts(rng, reps, beta, 1, total=200, first=80)
        rates.append(
            rejection_rate([clark_west(y[i], fs[i], fl[i]).p_value for i in range(reps)], 0.05)
        )
        dm_rates.append(
            rejection_rate(
                [
                    diebold_mariano(
                        (y[i] - fs[i]) ** 2, (y[i] - fl[i]) ** 2, alternative="greater"
                    ).p_value
                    for i in range(reps)
                ],
                0.05,
            )
        )
    assert rates[0] < rates[1] < rates[2] < rates[3]
    assert rates[3] > 0.95
    # more powerful than the unadjusted DM comparison at every alternative
    assert all(c > d for c, d in zip(rates[1:], dm_rates[1:], strict=True))


# ------------------------------------------------------------------------ Giacomini-White


def test_giacomini_white_size_one_step() -> None:
    """Equal conditional accuracy: i.i.d. absolute-error losses, default instruments, n = 200."""
    reps, n = 2000, 200
    rng = np.random.default_rng(20280)
    la = np.abs(rng.standard_normal((reps, n)))
    lb = np.abs(rng.standard_normal((reps, n)))
    p = [giacomini_white(la[i], lb[i]).p_value for i in range(reps)]
    for level in (0.05, 0.10):
        assert abs(rejection_rate(p, level) - level) <= tol(level, reps)


def test_giacomini_white_size_heavy_tailed_and_multistep_is_not_above_nominal() -> None:
    """With squared-error (chi-square) losses the Wald statistic is conservative.

    The lagged-differential instrument makes ``Z`` heavy-tailed and the uncentred variance
    estimate overstates the null variance in finite samples, so the rejection rate sits
    somewhat below nominal (about 4% at the 5% level for n = 200). The same holds for the
    multi-step (h = 3, MA(2) errors) version. The assertions are therefore one-sided plus
    a non-degeneracy floor.
    """
    reps, n = 2000, 200
    rng = np.random.default_rng(20281)
    la = rng.standard_normal((reps, n)) ** 2
    lb = rng.standard_normal((reps, n)) ** 2
    one_step = [giacomini_white(la[i], lb[i]).p_value for i in range(reps)]
    ma = ma_errors(rng, reps, n, 2) ** 2
    mb = ma_errors(rng, reps, n, 2) ** 2
    multi = [giacomini_white(ma[i], mb[i], horizon=3).p_value for i in range(reps)]
    for p in (one_step, multi):
        rate = rejection_rate(p, 0.05)
        assert rate <= 0.05 + tol(0.05, reps)
        assert rate >= 0.02


def test_giacomini_white_power_against_mean_gap_and_predictability() -> None:
    reps, n = 500, 200
    rng = np.random.default_rng(20282)

    def rate(make: Callable[[], tuple[FloatArray, FloatArray]]) -> float:
        out = []
        for _ in range(reps):
            la, lb = make()
            out.append(giacomini_white(la, lb).p_value)
        return rejection_rate(out, 0.05)

    def mean_gap(scale: float) -> Callable[[], tuple[FloatArray, FloatArray]]:
        return lambda: (
            np.abs(rng.standard_normal(n)),
            np.abs(scale * rng.standard_normal(n)),
        )

    def predictable(phi: float) -> Callable[[], tuple[FloatArray, FloatArray]]:
        # the differential has mean zero but is forecastable from its own lag
        def make() -> tuple[FloatArray, FloatArray]:
            eps = rng.standard_normal(n)
            d = np.empty(n)
            d[0] = eps[0]
            for t in range(1, n):
                d[t] = phi * d[t - 1] + eps[t]
            base = 5.0 + rng.standard_normal(n)
            return base + d, base

        return make

    gap = [rate(mean_gap(s)) for s in (1.0, 1.2, 1.5)]
    assert abs(gap[0] - 0.05) <= tol(0.05, reps)
    assert gap[0] < gap[1] < gap[2]
    assert gap[2] > 0.9
    pred = [rate(predictable(phi)) for phi in (0.0, 0.15, 0.3)]
    assert abs(pred[0] - 0.05) <= tol(0.05, reps)
    assert pred[0] < pred[1] < pred[2]
    assert pred[2] > 0.9


# -------------------------------------------------------------------- Model confidence set


def _mcs_rates(
    seed: int,
    gaps: np.ndarray,
    statistic: str,
    reps: int,
    t: int = 250,
    block: float | None = None,
    gaussian: bool = False,
) -> tuple[float, float, float]:
    """Return (P[model 0 in set], P[all models in set], P[set == {0}]).

    Losses are i.i.d. squared standard normals plus ``gaps`` (or standard normals plus
    ``gaps`` when ``gaussian``); model 0 has gap 0.
    """
    rng = np.random.default_rng(seed)
    has_best = all_in = only_best = 0
    for i in range(reps):
        noise = rng.standard_normal((t, gaps.shape[0]))
        losses = (noise if gaussian else noise**2) + gaps
        res = model_confidence_set(
            losses,
            alpha=0.10,
            n_boot=500,
            block=block,
            statistic=statistic,  # type: ignore[arg-type]
            seed=seed * 100_000 + i,
        )
        has_best += 0 in res.included
        all_in += len(res.included) == gaps.shape[0]
        only_best += res.included == (0,)
    return has_best / reps, all_in / reps, only_best / reps


@pytest.mark.parametrize("statistic", ["range", "max"])
def test_mcs_contains_the_best_model_and_drops_clearly_inferior_ones(statistic: str) -> None:
    reps = 500
    # A unique best model with a modest edge: coverage of the best must be >= 1 - alpha.
    best_in, _, _ = _mcs_rates(301, np.array([0.0, 0.15, 0.15, 0.15, 0.15]), statistic, reps)
    assert best_in >= 0.90 - tol(0.90, reps)
    # A large gap: the best is always kept and the inferior models are eliminated.
    best_in, all_in, only_best = _mcs_rates(
        302, np.array([0.0, 1.0, 1.0, 1.0, 1.0]), statistic, reps
    )
    assert best_in >= 0.99
    # (T_max measures each model against the set average, so with one good and four bad
    # models it is less sharp than T_R; hence "almost never" instead of "never".)
    assert all_in <= 0.01
    assert only_best >= 0.95


@pytest.mark.parametrize("statistic", ["range", "max"])
def test_mcs_keeps_all_equally_good_models_with_matching_bootstrap(statistic: str) -> None:
    """All five models equally good, i.i.d. losses, i.i.d. bootstrap (block = 1).

    HLN guarantee: the set contains every best model with probability >= 1 - alpha, so
    nothing is eliminated in at least 90% of samples (up to tolerance).
    """
    reps = 600
    _, all_in, _ = _mcs_rates(303, np.zeros(5), statistic, reps, block=1.0)
    assert all_in >= 0.90 - tol(0.90, reps)


@pytest.mark.parametrize("statistic", ["range", "max"])
def test_mcs_tied_models_default_block_is_mildly_liberal(statistic: str) -> None:
    """Documents a finite-sample limitation instead of hiding it.

    With all models tied and the default block length (6 at T = 250) on i.i.d. Gaussian
    losses, the full set survives in roughly 85-88% of samples instead of the nominal 90%
    (3,000-replication study during development: 0.855 range, 0.869 max; 0.883/0.885 at
    T = 1000; 0.89-0.90 with block = 1). The block bootstrap's variance estimate is biased
    downward by O(block / T), so the equivalence test in the first step is oversized; the
    arch reference implementation gives identical p-values on the same indices, so this is
    a property of the method, not of this code. The shortfall is bounded here so that a
    regression making it worse is caught; the guarantee proper is tested above.
    """
    reps = 600
    _, all_in, _ = _mcs_rates(304, np.zeros(5), statistic, reps, gaussian=True)
    assert all_in >= 0.80
    assert all_in <= 0.90 + tol(0.90, reps)


# -------------------------------------------------------------- calibration diagnostics


def test_pit_uniformity_calibrated_and_rejects_mis_scaled_forecaster() -> None:
    reps, n = 2000, 500
    rng = np.random.default_rng(20290)
    mu = rng.standard_normal((reps, n))
    sigma = rng.uniform(0.5, 2.0, (reps, n))
    y = mu + sigma * rng.standard_normal((reps, n))
    good = [
        pit_uniformity_test(pit_values_normal(y[i], mu[i], sigma[i])).p_value for i in range(reps)
    ]
    for level in (0.05, 0.10):
        assert abs(rejection_rate(good, level) - level) <= tol(level, reps)
    # forecast standard deviation 30% too wide, and 25% too narrow
    for scale in (1.3, 0.75):
        bad = [
            pit_uniformity_test(pit_values_normal(y[i], mu[i], scale * sigma[i])).p_value
            for i in range(300)
        ]
        assert rejection_rate(bad, 0.05) > 0.9
    # a biased mean is also detected
    biased = [
        pit_uniformity_test(pit_values_normal(y[i], mu[i] + 0.3 * sigma[i], sigma[i])).p_value
        for i in range(300)
    ]
    assert rejection_rate(biased, 0.05) > 0.9


def test_kupiec_coverage_calibrated_and_rejects_mis_scaled_intervals() -> None:
    reps, n, nominal = 2000, 500, 0.90
    rng = np.random.default_rng(20291)
    y = rng.standard_normal((reps, n))
    z = float(stats.norm.ppf(0.5 + nominal / 2))
    results = [interval_coverage(y[i], -z, z, nominal) for i in range(reps)]
    rate = rejection_rate([r.p_value for r in results], 0.05)
    # The LR statistic is discrete; its exact size follows from the binomial distribution.
    k = np.arange(n + 1)
    lr = -2.0 * (
        special.xlogy(k, nominal)
        + special.xlog1py(n - k, -nominal)
        - special.xlogy(k, k / n)
        - special.xlog1py(n - k, -k / n)
    )
    exact_size = float(stats.binom.pmf(k, n, nominal)[stats.chi2.sf(lr, 1) < 0.05].sum())
    assert abs(exact_size - 0.05) < 0.01  # the chi-square approximation is good at n = 500
    assert abs(rate - exact_size) <= tol(exact_size, reps)
    # the Wilson 95% interval covers the true coverage about 95% of the time
    covered = float(np.mean([r.ci_low <= nominal <= r.ci_high for r in results]))
    assert abs(covered - 0.95) <= tol(0.95, reps)
    # intervals 30% too wide (over-coverage) and 25% too narrow (under-coverage) are rejected
    for scale in (1.3, 0.75):
        bad = [interval_coverage(y[i], -scale * z, scale * z, nominal).p_value for i in range(300)]
        assert rejection_rate(bad, 0.05) > 0.9
