# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Multiple testing: statsmodels/arch references, brute-force recomputation, invariances."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from arch.bootstrap import SPA
from statsmodels.stats.multitest import multipletests

from quantlab.engines.stats import multiple as mt
from quantlab.engines.stats.resample import stationary_bootstrap_indices
from quantlab.engines.stats.types import StatsInputError


def _excess(t: int, k: int, seed: int, *, phi: float = 0.3) -> np.ndarray:
    """K serially correlated excess-return series with different scales and means."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((t, k))
    x = np.empty((t, k))
    x[0] = e[0]
    for i in range(1, t):
        x[i] = phi * x[i - 1] + e[i]
    return x * rng.uniform(0.5, 2.0, k) + rng.uniform(-0.15, 0.08, k)


def _borderline(t: int, k: int, seed: int) -> np.ndarray:
    """Excess returns whose sample means range from clearly negative to about 1.9
    naive standard errors above zero, so the tests' p-values are well inside (0, 1)."""
    x = _excess(t, k, seed)
    x = x - x.mean(axis=0)
    return x + np.linspace(-3.0, 1.9, k) * x.std(axis=0) * 1.36 / math.sqrt(t)


def _lrv_direct(x: np.ndarray, block: float) -> float:
    """Hansen (2005) omega^2: sum of autocovariances with kernel
    (1 - i/n) r^i + (i/n) r^(n - i), r = 1 - 1/block. Plain loops."""
    n = len(x)
    d = x - x.mean()
    r = 1.0 - 1.0 / block
    total = float(d @ d) / n
    for i in range(1, n):
        total += 2.0 * ((1 - i / n) * r**i + (i / n) * r ** (n - i)) * float(d[i:] @ d[: n - i]) / n
    return total


# ------------------------------------------------------------------------ p-value adjustments

_ADJUSTMENTS = [
    (mt.bonferroni, "bonferroni"),
    (mt.holm, "holm"),
    (mt.benjamini_hochberg, "fdr_bh"),
    (mt.benjamini_yekutieli, "fdr_by"),
]


@pytest.mark.parametrize(("fn", "sm_name"), _ADJUSTMENTS)
def test_adjusted_p_values_match_statsmodels(fn, sm_name: str) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(1)
    cases = [
        rng.uniform(size=40) ** 3,
        rng.uniform(size=7),
        np.array([0.02, 0.02, 0.02, 0.5, 0.5, 1.0, 0.0]),  # ties and boundaries
        np.array([0.03]),
    ]
    for p in cases:
        np.testing.assert_allclose(
            fn(p), multipletests(p, method=sm_name)[1], rtol=1e-12, atol=1e-15
        )


def test_adjustments_hand_computed() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # Bonferroni: p * 4.
    np.testing.assert_allclose(mt.bonferroni(p), [0.04, 0.16, 0.12, 0.02])
    # Holm: sorted (0.005, 0.01, 0.03, 0.04) * (4, 3, 2, 1) = (0.02, 0.03, 0.06, 0.04);
    # running maximum = (0.02, 0.03, 0.06, 0.06); back in the original order.
    np.testing.assert_allclose(mt.holm(p), [0.03, 0.06, 0.06, 0.02])
    # BH: sorted * 4 / (1, 2, 3, 4) = (0.02, 0.02, 0.04, 0.04); running minimum from the
    # right leaves it unchanged.
    np.testing.assert_allclose(mt.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])
    # BY: BH times (1 + 1/2 + 1/3 + 1/4) = 25/12.
    np.testing.assert_allclose(
        mt.benjamini_yekutieli(p), np.array([0.02, 0.04, 0.04, 0.02]) * 25 / 12
    )


def test_adjustments_are_order_equivariant_and_monotone() -> None:
    rng = np.random.default_rng(2)
    p = rng.uniform(size=25) ** 2
    perm = rng.permutation(25)
    for fn, _ in _ADJUSTMENTS:
        adj = fn(p)
        np.testing.assert_allclose(fn(p[perm]), adj[perm], rtol=1e-14)
        assert np.all(adj >= p - 1e-15)
        assert np.all(adj <= 1.0)
        assert np.all(np.diff(adj[np.argsort(p)]) >= -1e-15)
    assert np.all(mt.benjamini_hochberg(p) <= mt.holm(p) + 1e-15)
    assert np.all(mt.holm(p) <= mt.bonferroni(p) + 1e-15)
    assert np.all(mt.benjamini_hochberg(p) <= mt.benjamini_yekutieli(p) + 1e-15)


def test_single_p_value_adjustments() -> None:
    # Sidak: 1 - 0.99^10 = 0.0956179250; Bonferroni: 0.1.
    assert mt.sidak_adjust(0.01, 10) == pytest.approx(0.09561792499119559, rel=1e-12)
    assert mt.bonferroni_adjust(0.01, 10) == pytest.approx(0.1)
    assert mt.sidak_adjust(0.2, 1) == pytest.approx(0.2)
    assert mt.bonferroni_adjust(0.2, 1) == 0.2
    assert mt.bonferroni_adjust(0.2, 10) == 1.0
    assert mt.sidak_adjust(1.0, 3) == 1.0
    assert mt.sidak_adjust(0.0, 3) == 0.0
    assert mt.sidak_adjust(1e-18, 5) == pytest.approx(5e-18, rel=1e-9)  # no cancellation
    assert mt.sidak_adjust(0.01, 10) <= mt.bonferroni_adjust(0.01, 10)


def test_adjustment_input_errors() -> None:
    for fn, _ in _ADJUSTMENTS:
        with pytest.raises(StatsInputError):
            fn([0.1, float("nan")])
        with pytest.raises(StatsInputError):
            fn([0.1, 1.2])
        with pytest.raises(StatsInputError):
            fn([])
        with pytest.raises(StatsInputError):
            fn([[0.1, 0.2]])
    for fn1 in (mt.sidak_adjust, mt.bonferroni_adjust):
        with pytest.raises(StatsInputError):
            fn1(-0.1, 3)
        with pytest.raises(StatsInputError):
            fn1(0.1, 0)


# ------------------------------------------------------------------------------ reality check


def test_reality_check_matches_brute_force_recomputation() -> None:
    t, k, block, n_boot = 80, 6, 4.0, 300
    x = _excess(t, k, 3)
    res = mt.reality_check(x, n_boot=n_boot, block=block, seed=11)
    idx = stationary_bootstrap_indices(t, block, n_boot, np.random.default_rng(11))
    means = x.mean(axis=0)
    stat = math.sqrt(t) * means.max()
    boot = np.array([math.sqrt(t) * (x[i].mean(axis=0) - means).max() for i in idx])
    assert res.statistic == pytest.approx(stat, rel=1e-12)
    assert res.estimate == pytest.approx(means.max(), rel=1e-12)
    assert res.p_value == pytest.approx((1 + np.sum(boot >= stat)) / (n_boot + 1), abs=1e-12)
    assert res.details["best_index"] == float(np.argmax(means))
    assert res.details["n_strategies"] == k
    assert res.alternative == "greater"
    assert math.isnan(res.ci_low)
    assert math.isnan(res.ci_high)


def test_reality_check_agrees_with_arch_unstudentised_upper_p_value() -> None:
    # arch.bootstrap.SPA takes LOSSES and tests benchmark - model, so excess performance
    # maps to benchmark = 0, models = -excess. With studentize=False its "upper" p-value
    # (recentre every model at its sample mean) is White's reality check. The two use
    # different random streams: with 4000 resamples each and p near 0.25, the standard
    # error of the difference is about sqrt(2 * 0.25 * 0.75 / 4000) = 0.0097.
    t = 400
    x = _borderline(t, 10, 4)
    ours = mt.reality_check(x, n_boot=4000, block=8, seed=5).p_value
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = SPA(np.zeros(t), -x, block_size=8, reps=4000, studentize=False, seed=6)
        ref.compute()
    assert 0.02 < ours < 0.98  # an informative comparison, not 0 vs 0
    assert ours == pytest.approx(float(ref.pvalues["upper"]), abs=0.04)


def test_reality_check_invariances_and_determinism() -> None:
    x = _excess(150, 8, 7)
    base = mt.reality_check(x, n_boot=400, block=5, seed=1)
    perm = np.random.default_rng(8).permutation(8)
    permuted = mt.reality_check(x[:, perm], n_boot=400, block=5, seed=1)
    assert permuted.p_value == base.p_value
    assert perm[int(permuted.details["best_index"])] == int(base.details["best_index"])
    assert mt.reality_check(100.0 * x, n_boot=400, block=5, seed=1).p_value == base.p_value
    again = mt.reality_check(x, n_boot=400, block=5, seed=1)
    assert (again.p_value, again.statistic, again.details) == (
        base.p_value,
        base.statistic,
        base.details,
    )
    assert mt.reality_check(x, n_boot=400, block=5, seed=2).p_value != base.p_value
    auto = mt.reality_check(x, n_boot=400, seed=1)
    auto_perm = mt.reality_check(x[:, perm], n_boot=400, seed=1)
    assert auto_perm.details["block"] == pytest.approx(auto.details["block"], rel=1e-12)
    assert auto_perm.p_value == auto.p_value


def test_reality_check_extremes() -> None:
    x = _excess(200, 5, 9)
    x = x - x.mean(axis=0)
    bad = mt.reality_check(x - 1.0, n_boot=300, block=4, seed=2)
    assert bad.p_value == 1.0  # every strategy far below the benchmark
    good = x.copy()
    good[:, 2] += 1.0
    res = mt.reality_check(good, n_boot=300, block=4, seed=2)
    assert res.p_value == pytest.approx(1 / 301)
    assert res.details["best_index"] == 2.0
    single = mt.reality_check(good[:, 2], n_boot=300, block=4, seed=2)  # 1-D input, K = 1
    assert single.details["n_strategies"] == 1.0


# ---------------------------------------------------------------------------------------- SPA


@pytest.mark.parametrize("studentize", ["full_sample", "resample"])
def test_spa_matches_brute_force_recomputation(studentize: str) -> None:
    # Hansen (2005) computed with explicit loops over resamples and lags.
    t, k, block, n_boot = 60, 5, 3.0, 250
    x = _excess(t, k, 12)
    x[:, 0] -= 1.2  # clearly poor: excluded from recentring by the consistent rule
    res = mt.spa_test(x, n_boot=n_boot, block=block, studentize=studentize, seed=13)  # type: ignore[arg-type]
    idx = stationary_bootstrap_indices(t, block, n_boot, np.random.default_rng(13))
    means = x.mean(axis=0)
    omega = np.sqrt([_lrv_direct(x[:, j], block) for j in range(k)])
    t_k = math.sqrt(t) * means / omega
    stat = max(0.0, t_k.max())
    keep = t_k >= -math.sqrt(2 * math.log(math.log(t)))
    assert not keep[0]
    assert keep[1:].any()
    centres = {
        "lower": np.maximum(means, 0),
        "consistent": np.where(keep, means, 0),
        "upper": means,
    }
    counts = dict.fromkeys(centres, 0)
    for i in idx:
        xb = x[i]
        scale = (
            omega
            if studentize == "full_sample"
            else np.sqrt([_lrv_direct(xb[:, j], block) for j in range(k)])
        )
        for name, g in centres.items():
            counts[name] += max(0.0, (math.sqrt(t) * (xb.mean(axis=0) - g) / scale).max()) >= stat
    assert res.statistic == pytest.approx(stat, rel=1e-10)
    assert res.p_lower == pytest.approx((1 + counts["lower"]) / (n_boot + 1), abs=1e-12)
    assert res.p_consistent == pytest.approx((1 + counts["consistent"]) / (n_boot + 1), abs=1e-12)
    assert res.p_upper == pytest.approx((1 + counts["upper"]) / (n_boot + 1), abs=1e-12)
    assert res.p_lower <= res.p_consistent <= res.p_upper
    assert res.p_consistent < res.p_upper  # the poor strategy matters for this draw
    assert (res.best_index, res.n_obs, res.n_strategies) == (int(np.argmax(t_k)), t, k)
    assert (res.block, res.n_boot, res.studentize) == (block, n_boot, studentize)


def test_spa_agrees_with_arch_within_monte_carlo_error() -> None:
    # arch.bootstrap.SPA (losses: benchmark = 0, models = -excess) with studentize=True
    # re-studentises inside each resample with the same stationary-bootstrap kernel, as
    # studentize="resample" does here. Different random streams, 4000 resamples each:
    # standard error of a difference of p-values near 0.2 is about 0.009.
    t = 400
    x = _borderline(t, 10, 4)
    ours = mt.spa_test(x, n_boot=4000, block=8, seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = SPA(np.zeros(t), -x, block_size=8, reps=4000, studentize=True, seed=6)
        ref.compute()
    assert 0.02 < ours.p_lower <= ours.p_upper < 0.98
    assert ours.p_lower == pytest.approx(float(ref.pvalues["lower"]), abs=0.04)
    assert ours.p_consistent == pytest.approx(float(ref.pvalues["consistent"]), abs=0.04)
    assert ours.p_upper == pytest.approx(float(ref.pvalues["upper"]), abs=0.04)


@pytest.mark.parametrize("studentize", ["full_sample", "resample"])
def test_spa_invariances_and_determinism(studentize: str) -> None:
    x = _excess(120, 7, 14)
    kw = {"n_boot": 300, "block": 4.0, "seed": 3, "studentize": studentize}
    base = mt.spa_test(x, **kw)  # type: ignore[arg-type]
    perm = np.random.default_rng(15).permutation(7)
    permuted = mt.spa_test(x[:, perm], **kw)  # type: ignore[arg-type]
    assert (permuted.p_lower, permuted.p_consistent, permuted.p_upper) == (
        base.p_lower,
        base.p_consistent,
        base.p_upper,
    )
    assert perm[permuted.best_index] == base.best_index
    # Studentised: each strategy may be rescaled separately without changing anything.
    scales = np.array([1.0, 10.0, 0.01, 3.0, 250.0, 0.5, 2.0])
    scaled = mt.spa_test(x * scales, **kw)  # type: ignore[arg-type]
    assert scaled.statistic == pytest.approx(base.statistic, rel=1e-9)
    assert (scaled.p_lower, scaled.p_consistent, scaled.p_upper) == (
        base.p_lower,
        base.p_consistent,
        base.p_upper,
    )
    assert mt.spa_test(x, **kw) == base  # type: ignore[arg-type]


def test_spa_extremes() -> None:
    x = _excess(200, 5, 9)
    x = x - x.mean(axis=0)
    bad = mt.spa_test(x - 1.0, n_boot=300, block=4, seed=2)
    assert bad.statistic == 0.0
    assert (bad.p_lower, bad.p_consistent, bad.p_upper) == (1.0, 1.0, 1.0)
    good = x.copy()
    good[:, 3] += 1.0
    res = mt.spa_test(good, n_boot=300, block=4, seed=2)
    assert res.p_upper == pytest.approx(1 / 301)
    assert res.best_index == 3


def test_reality_check_and_spa_input_errors() -> None:
    x = _excess(50, 3, 16)
    for fn in (mt.reality_check, mt.spa_test):
        with pytest.raises(StatsInputError, match="NaN"):
            fn(np.where(np.arange(150).reshape(50, 3) == 4, np.nan, x), n_boot=50, seed=0)
        with pytest.raises(StatsInputError, match="at least"):
            fn(x[:3], n_boot=50, block=2, seed=0)
        with pytest.raises(StatsInputError, match="n_boot"):
            fn(x, n_boot=0, seed=0)
        with pytest.raises(StatsInputError, match="block"):
            fn(x, n_boot=50, block=0.0, seed=0)
        with pytest.raises(StatsInputError):
            fn(np.zeros((50, 2)), n_boot=50, block=2, seed=0)
        with pytest.raises(StatsInputError):
            fn(x.reshape(50, 3, 1), n_boot=50, seed=0)
    with_constant = np.column_stack([x, np.full(50, -0.01)])
    with pytest.raises(StatsInputError, match="constant"):
        mt.spa_test(with_constant, n_boot=50, block=2, seed=0)
    assert 0 < mt.reality_check(with_constant, n_boot=50, block=2, seed=0).p_value <= 1
    with pytest.raises(StatsInputError, match="studentize"):
        mt.spa_test(x, n_boot=50, studentize="none", seed=0)  # type: ignore[arg-type]


# ------------------------------------------------------------------- effective trials, hurdle


def test_effective_number_of_trials_known_structures() -> None:
    rng = np.random.default_rng(17)
    # Two exactly orthogonal factors, five identical copies of each: the average
    # off-diagonal correlation is 2 * (5 * 4) / (10 * 9) = 4/9, so
    # N_eff = 10 / (1 + 9 * 4/9) = 2.
    f, _ = np.linalg.qr(rng.standard_normal((200, 3)) - 0.0)
    f = f - f.mean(axis=0)
    q, _ = np.linalg.qr(np.column_stack([np.ones(200), rng.standard_normal((200, 2))]))
    a, b = q[:, 1], q[:, 2]  # orthogonal to the constant and to each other: correlation 0
    blocks = np.column_stack([a] * 5 + [b] * 5)
    assert mt.effective_number_of_trials(blocks) == pytest.approx(2.0, rel=1e-9)
    assert mt.effective_number_of_trials(np.column_stack([a, 3 * a + 1, 0.5 * a])) == pytest.approx(
        1.0
    )
    assert mt.effective_number_of_trials(a) == 1.0
    assert mt.effective_number_of_trials(np.column_stack([a, b])) == pytest.approx(2.0)
    # Negative average correlation is capped at K.
    assert mt.effective_number_of_trials(np.column_stack([a, -a])) == 2.0


def test_effective_number_of_trials_formula_and_invariances() -> None:
    rng = np.random.default_rng(18)
    common = rng.standard_normal((5000, 1))
    x = math.sqrt(0.5) * common + math.sqrt(0.5) * rng.standard_normal((5000, 8))
    corr = np.corrcoef(x, rowvar=False)
    rho_bar = (corr.sum() - 8) / 56
    n_eff = mt.effective_number_of_trials(x)
    assert n_eff == pytest.approx(8 / (1 + 7 * rho_bar), rel=1e-12)
    assert n_eff == pytest.approx(8 / (1 + 7 * 0.5), rel=0.05)  # population rho = 0.5 -> 1.78
    assert mt.effective_number_of_trials(x[:, ::-1] * 3.0 + 1.0) == pytest.approx(n_eff, rel=1e-10)
    independent = rng.standard_normal((5000, 8))
    assert mt.effective_number_of_trials(independent) == pytest.approx(8.0, rel=0.1)
    with pytest.raises(StatsInputError, match="constant"):
        mt.effective_number_of_trials(np.column_stack([x[:, 0], np.ones(5000)]))
    with pytest.raises(StatsInputError, match="NaN"):
        mt.effective_number_of_trials(np.where(x > 3.5, np.nan, x))


def test_harvey_liu_zhu_hurdle() -> None:
    assert mt.harvey_liu_zhu_hurdle() == 3.0
