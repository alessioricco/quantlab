# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Stationary bootstrap: arch reference for block length, brute-force and invariance checks."""

from __future__ import annotations

import math

import numpy as np
import pytest
from arch.bootstrap import optimal_block_length as arch_optimal_block_length

from quantlab.engines.stats import bootstrap as bs
from quantlab.engines.stats import sharpe
from quantlab.engines.stats.resample import stationary_bootstrap_indices
from quantlab.engines.stats.types import StatsInputError


def _ar1(n: int, phi: float, seed: int, *, student_t: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_t(4, n) if student_t else rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _lrv_direct(x: np.ndarray, block: float) -> float:
    """Hansen (2005) form: ordinary autocovariances with weights
    (1 - i/n) r^i + (i/n) r^(n - i), r = 1 - 1/block. Plain loops, no FFT."""
    n = len(x)
    d = x - x.mean()
    r = 1.0 - 1.0 / block
    total = float(d @ d) / n
    for i in range(1, n):
        gamma = float(d[i:] @ d[: n - i]) / n
        total += 2.0 * ((1 - i / n) * r**i + (i / n) * r ** (n - i)) * gamma
    return total


# ----------------------------------------------------------------------------- block length


@pytest.mark.parametrize(
    ("n", "phi", "seed", "student_t"),
    [
        (200, 0.5, 1, False),
        (1000, 0.9, 2, False),
        (333, -0.4, 3, False),
        (5000, 0.3, 4, False),
        (750, 0.2, 5, True),
        (60, 0.7, 6, False),
        (11, 0.5, 7, False),
    ],
)
def test_optimal_block_length_matches_arch(n: int, phi: float, seed: int, student_t: bool) -> None:
    # Reference: arch.bootstrap.optimal_block_length (Politis-White 2004 with the
    # Patton-Politis-White 2009 correction), column "stationary".
    x = _ar1(n, phi, seed, student_t=student_t)
    ref = float(arch_optimal_block_length(x)["stationary"].iloc[0])
    assert ref >= 1.0  # these series are dependent enough that the floor is inactive
    assert bs.optimal_block_length(x) == pytest.approx(ref, rel=1e-9)


def test_optimal_block_length_is_floored_at_one() -> None:
    x = np.random.default_rng(5).standard_normal(50)
    ref = float(arch_optimal_block_length(x)["stationary"].iloc[0])
    assert ref < 1.0  # arch reports a sub-unit length for this white-noise draw
    assert bs.optimal_block_length(x) == 1.0


def test_optimal_block_length_grows_with_dependence_and_is_scale_invariant() -> None:
    weak, strong = _ar1(2000, 0.2, 8), _ar1(2000, 0.9, 8)
    assert bs.optimal_block_length(weak) < bs.optimal_block_length(strong)
    assert bs.optimal_block_length(1e-3 * strong + 5.0) == pytest.approx(
        bs.optimal_block_length(strong), rel=1e-9
    )


def test_resolve_block_for_matrix_is_mean_of_column_lengths() -> None:
    x = np.column_stack([_ar1(400, 0.2, 9), _ar1(400, 0.8, 10), _ar1(400, 0.5, 11)])
    per_col = arch_optimal_block_length(x)["stationary"].to_numpy()
    assert bs.resolve_block(x, None) == pytest.approx(
        float(np.maximum(per_col, 1).mean()), rel=1e-9
    )
    assert bs.resolve_block(x, 7.5) == 7.5


# --------------------------------------------------------------------- bootstrap variance


@pytest.mark.parametrize("n", [37, 64])
@pytest.mark.parametrize("block", [1.0, 2.5, 9.0])
def test_bootstrap_variance_formula_matches_direct_sum(n: int, block: float) -> None:
    x = _ar1(n, 0.5, 12)
    assert float(bs.stationary_bootstrap_lrv(x, block)) == pytest.approx(
        _lrv_direct(x, block), rel=1e-10
    )


def test_bootstrap_variance_block_one_is_plain_variance_and_rows_are_independent() -> None:
    x = np.vstack([_ar1(50, 0.3, 13), _ar1(50, 0.6, 14)])
    out = bs.stationary_bootstrap_lrv(x, 1.0)
    np.testing.assert_allclose(out, x.var(axis=1), rtol=1e-12)
    out4 = bs.stationary_bootstrap_lrv(x, 4.0)
    assert out4.shape == (2,)
    assert out4[1] == pytest.approx(float(bs.stationary_bootstrap_lrv(x[1], 4.0)), rel=1e-12)


def test_bootstrap_variance_formula_is_the_actual_bootstrap_variance() -> None:
    # Politis-Romano closed form against brute-force resampling: 200,000 resamples, so
    # the Monte-Carlo standard error of the variance is about sqrt(2/200000) = 0.3%.
    n, block = 60, 4.0
    x = _ar1(n, 0.5, 15)
    idx = stationary_bootstrap_indices(n, block, 200_000, np.random.default_rng(16))
    simulated = n * float(x[idx].mean(axis=1).var())
    assert float(bs.stationary_bootstrap_lrv(x, block)) == pytest.approx(simulated, rel=0.013)


# ----------------------------------------------------------------------- bootstrap_statistic


def test_bootstrap_statistic_matches_manual_loop_and_is_deterministic() -> None:
    x = _ar1(80, 0.4, 17)
    theta, draws = bs.bootstrap_statistic(
        x, lambda v: float(np.median(v)), n_boot=50, block=5, seed=3
    )
    idx = stationary_bootstrap_indices(80, 5.0, 50, np.random.default_rng(3))
    assert theta == float(np.median(x))
    np.testing.assert_array_equal(draws, [float(np.median(x[i])) for i in idx])
    _, again = bs.bootstrap_statistic(x, lambda v: float(np.median(v)), n_boot=50, block=5, seed=3)
    _, other = bs.bootstrap_statistic(x, lambda v: float(np.median(v)), n_boot=50, block=5, seed=4)
    np.testing.assert_array_equal(draws, again)
    assert not np.array_equal(draws, other)


def test_bootstrap_statistic_resamples_rows_jointly() -> None:
    a = _ar1(100, 0.3, 18)
    x = np.column_stack([a, 2.0 * a + 1.0])  # perfectly correlated columns

    def corr(m: np.ndarray) -> float:
        return float(np.corrcoef(m[:, 0], m[:, 1])[0, 1])

    theta, draws = bs.bootstrap_statistic(x, corr, n_boot=40, seed=5)
    assert theta == pytest.approx(1.0)
    np.testing.assert_allclose(draws, 1.0, atol=1e-10)  # only true if pairs stay together


def test_bootstrap_statistic_rejects_non_finite_statistic() -> None:
    x = _ar1(30, 0.1, 19)
    with pytest.raises(StatsInputError, match="non-finite"):
        bs.bootstrap_statistic(x, lambda v: float("nan"), n_boot=5, block=2, seed=0)


# --------------------------------------------------------------------------------- mean_test


def test_mean_test_matches_brute_force_recomputation() -> None:
    # Independent recomputation: same indices, variances by explicit lag sums.
    n, block, n_boot, null = 40, 3.0, 199, 0.05
    x = _ar1(n, 0.4, 20) * 0.1 + 0.08
    res = bs.mean_test(x, null=null, alternative="greater", n_boot=n_boot, block=block, seed=21)
    idx = stationary_bootstrap_indices(n, block, n_boot, np.random.default_rng(21))
    se = math.sqrt(_lrv_direct(x, block) / n)
    t_obs = (x.mean() - null) / se
    t_star = np.array(
        [(x[i].mean() - x.mean()) / math.sqrt(_lrv_direct(x[i], block) / n) for i in idx]
    )
    assert res.statistic == pytest.approx(t_obs, rel=1e-10)
    assert res.p_value == pytest.approx((1 + np.sum(t_star >= t_obs)) / (n_boot + 1), abs=1e-12)
    # 95% interval: k = floor(200 * 0.025) = 5 -> 5th smallest and 5th largest t*.
    ordered = np.sort(t_star)
    assert res.ci_low == pytest.approx(x.mean() - ordered[-5] * se, rel=1e-9)
    assert res.ci_high == pytest.approx(x.mean() - ordered[4] * se, rel=1e-9)
    assert res.details == {"block": block, "n_boot": float(n_boot), "se": pytest.approx(se)}
    assert (res.n_obs, res.alternative, res.confidence) == (n, "greater", 0.95)


def test_mean_test_alternatives_are_consistent() -> None:
    x = _ar1(120, 0.3, 22) + 0.2
    kw = {"n_boot": 299, "block": 4.0, "seed": 23}
    greater = bs.mean_test(x, alternative="greater", **kw)
    less_mirror = bs.mean_test(-x, alternative="less", **kw)
    less = bs.mean_test(x, alternative="less", **kw)
    two = bs.mean_test(x, alternative="two-sided", **kw)
    # Same seed -> same resamples -> t* of -x is exactly -t* of x.
    assert less_mirror.p_value == greater.p_value
    assert less_mirror.statistic == pytest.approx(-greater.statistic)
    assert (less_mirror.ci_low, less_mirror.ci_high) == pytest.approx(
        (-greater.ci_high, -greater.ci_low)
    )
    # Each resample is counted in at least one tail (both if t* == t, which has prob. 0).
    assert greater.p_value + less.p_value == pytest.approx(1 + 1 / 300, abs=1e-12)
    assert two.p_value >= min(greater.p_value, less.p_value)
    assert (two.ci_low, two.ci_high) == (greater.ci_low, greater.ci_high)


def test_mean_test_is_scale_and_shift_equivariant_and_deterministic() -> None:
    x = _ar1(90, 0.2, 24) * 0.01 + 0.002
    base = bs.mean_test(x, null=0.001, n_boot=199, seed=25)
    scaled = bs.mean_test(250.0 * x + 3.0, null=250.0 * 0.001 + 3.0, n_boot=199, seed=25)
    assert scaled.p_value == base.p_value
    assert scaled.statistic == pytest.approx(base.statistic, rel=1e-8)
    assert scaled.details["block"] == pytest.approx(base.details["block"], rel=1e-8)
    assert scaled.ci_low == pytest.approx(250.0 * base.ci_low + 3.0, rel=1e-8)
    assert bs.mean_test(x, null=0.001, n_boot=199, seed=25) == base
    assert bs.mean_test(x, null=0.001, n_boot=199, seed=26).ci_low != base.ci_low


def test_mean_test_detects_a_large_mean_and_not_a_zero_one() -> None:
    x = _ar1(400, 0.3, 27)
    x = x - x.mean()
    assert bs.mean_test(x, n_boot=499, seed=1).p_value > 0.3  # sample mean exactly zero
    strong = bs.mean_test(x + 1.0, n_boot=499, seed=1)
    assert strong.p_value == pytest.approx(1 / 500)  # smallest attainable, never zero
    assert strong.ci_low > 0
    assert strong.details["block"] == pytest.approx(bs.optimal_block_length(x), rel=1e-9)


def test_paired_difference_is_mean_test_of_the_difference() -> None:
    a, b = _ar1(150, 0.3, 28) + 0.1, _ar1(150, 0.3, 29)
    paired = bs.paired_difference_test(a, b, n_boot=199, seed=30, alternative="two-sided")
    direct = bs.mean_test(a - b, n_boot=199, seed=30, alternative="two-sided")
    assert paired.method == "stationary_bootstrap_t_paired_difference"
    assert (paired.estimate, paired.statistic, paired.p_value, paired.ci_low, paired.ci_high) == (
        direct.estimate,
        direct.statistic,
        direct.p_value,
        direct.ci_low,
        direct.ci_high,
    )
    swapped = bs.paired_difference_test(b, a, n_boot=199, seed=30, alternative="two-sided")
    assert swapped.estimate == pytest.approx(-paired.estimate)
    assert swapped.p_value == paired.p_value
    with pytest.raises(StatsInputError, match="same length"):
        bs.paired_difference_test(a, b[:-1], n_boot=199, seed=0)
    with pytest.raises(StatsInputError, match="constant"):
        bs.paired_difference_test(a, a - 0.5, n_boot=199, seed=0)


# --------------------------------------------------------------------------------- sharpe_ci


def test_sharpe_se_with_block_one_equals_the_mertens_opdyke_formula() -> None:
    # With no serial-correlation terms the delta-method variance of the influence series
    # is 1 - g3 SR + (g4 - 1)/4 SR^2, i.e. the Mertens/Opdyke variance. The two code
    # paths differ only in ddof conventions, O(1/n).
    x = np.random.default_rng(31).gamma(2.0, 1.0, 4000) - 1.5
    sr, se = bs.sharpe_and_se(x, 1.0)
    assert float(sr) == pytest.approx(sharpe.sharpe_ratio(x), rel=1e-12)
    assert float(se) == pytest.approx(sharpe.sharpe_se(x, method="opdyke"), rel=2e-3)


def test_sharpe_ci_matches_brute_force_recomputation() -> None:
    n, block, n_boot = 60, 3.0, 199
    x = _ar1(n, 0.3, 32) * 0.02 + 0.004

    def sr_se(v: np.ndarray) -> tuple[float, float]:
        d = v - v.mean()
        s = v.std(ddof=1)
        sr = v.mean() / s
        y = d / s - sr * (d**2 - np.mean(d**2)) / (2 * s**2)
        return sr, math.sqrt(_lrv_direct(y, block) / n)

    res = bs.sharpe_ci(x, periods_per_year=252, n_boot=n_boot, block=block, seed=33)
    idx = stationary_bootstrap_indices(n, block, n_boot, np.random.default_rng(33))
    sr, se = sr_se(x)
    t_star = np.sort([(sr_se(x[i])[0] - sr) / sr_se(x[i])[1] for i in idx])
    ann = math.sqrt(252)
    assert res.estimate == pytest.approx(sharpe.sharpe_ratio(x, 252), rel=1e-12)
    assert res.statistic == pytest.approx(sr / se, rel=1e-9)
    assert res.p_value == pytest.approx((1 + np.sum(t_star >= sr / se)) / (n_boot + 1), abs=1e-12)
    assert res.ci_low == pytest.approx((sr - t_star[-5] * se) * ann, rel=1e-8)
    assert res.ci_high == pytest.approx((sr - t_star[4] * se) * ann, rel=1e-8)
    assert res.alternative == "greater"


def test_sharpe_ci_is_scale_invariant_and_annualisation_is_a_unit_change() -> None:
    x = _ar1(200, 0.2, 34) * 0.01 + 0.001
    base = bs.sharpe_ci(x, n_boot=199, seed=35)
    scaled = bs.sharpe_ci(37.0 * x, n_boot=199, seed=35)
    assert scaled.p_value == base.p_value
    for field in ("estimate", "statistic", "ci_low", "ci_high"):
        assert getattr(scaled, field) == pytest.approx(getattr(base, field), rel=1e-8)
    annual = bs.sharpe_ci(x, periods_per_year=252, n_boot=199, seed=35)
    assert annual.p_value == base.p_value
    assert annual.statistic == pytest.approx(base.statistic)
    assert annual.estimate == pytest.approx(base.estimate * math.sqrt(252))
    assert annual.ci_low == pytest.approx(base.ci_low * math.sqrt(252))
    assert annual.ci_low < annual.estimate < annual.ci_high
    assert bs.sharpe_ci(x, n_boot=199, seed=35) == base


# ------------------------------------------------------------------------------- edge cases


def test_input_errors() -> None:
    good = _ar1(60, 0.2, 36)
    for fn in (bs.mean_test, bs.sharpe_ci):
        with pytest.raises(StatsInputError, match="constant"):
            fn(np.full(60, 0.3), n_boot=99, seed=0)
        with pytest.raises(StatsInputError, match="NaN"):
            fn(np.r_[good, np.nan], n_boot=99, seed=0)
        with pytest.raises(StatsInputError, match="at least 11"):
            fn(good[:10], n_boot=99, seed=0)  # automatic block length needs 11
        with pytest.raises(StatsInputError, match="n_boot"):
            fn(good, n_boot=0, seed=0)
        with pytest.raises(StatsInputError, match="block"):
            fn(good, n_boot=99, block=0.5, seed=0)
        with pytest.raises(StatsInputError, match="too small"):
            fn(good, n_boot=20, seed=0)  # 21 * 0.025 < 1: no 95% interval from 20 draws
        with pytest.raises(StatsInputError, match="confidence"):
            fn(good, n_boot=99, confidence=0.0, seed=0)
    with pytest.raises(StatsInputError, match="at least 11"):
        bs.optimal_block_length(good[:10])
    with pytest.raises(StatsInputError, match="constant"):
        bs.optimal_block_length(np.ones(30))
    with pytest.raises(StatsInputError, match="periods_per_year"):
        bs.sharpe_ci(good, periods_per_year=0.0, n_boot=99, seed=0)
    with pytest.raises(StatsInputError, match="alternative"):
        bs.mean_test(good, alternative="up", n_boot=99, seed=0)  # type: ignore[arg-type]


def test_degenerate_resamples_raise_instead_of_being_dropped() -> None:
    # 11 zeros and a single one: about a third of IID resamples are all zeros.
    x = np.r_[np.zeros(11), 1.0]
    with pytest.raises(StatsInputError, match="resample"):
        bs.mean_test(x, n_boot=199, block=1.0, seed=0)
    with pytest.raises(StatsInputError, match="resample"):
        bs.sharpe_ci(x, n_boot=199, block=1.0, seed=0)
