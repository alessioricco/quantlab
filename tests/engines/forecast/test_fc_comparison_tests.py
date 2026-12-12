# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Forecast comparison tests: hand-computed values, references, invariances, edge cases.

References used: ``scipy.stats.ttest_1samp`` (the HLN-corrected DM statistic at horizon 1
is algebraically the one-sample t statistic), ``statsmodels`` OLS with plain and HAC
standard errors (Clark-West; Giacomini-White n*R^2 form), ``statsmodels.tsa.stattools.acovf``
(autocovariances), and ``arch.bootstrap.MCS`` (model confidence set).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import statsmodels.api as sm
from arch.bootstrap import MCS
from scipy import stats
from statsmodels.tsa.stattools import acovf

from quantlab.engines.stats.forecast_tests import (
    MCSResult,
    _mcs_from_indices,  # pyright: ignore[reportPrivateUsage]
    clark_west,
    diebold_mariano,
    giacomini_white,
    model_confidence_set,
)
from quantlab.engines.stats.types import StatsInputError

LOSS_A = np.array([1.0, 4.0, 2.0, 6.0, 3.0, 5.0])
LOSS_B = np.full(6, 2.0)
# d = A - B = [-1, 2, 0, 4, 1, 3]; mean 1.5; deviations [-2.5, .5, -1.5, 2.5, -.5, 1.5]
# sum of squares = 6.25 + .25 + 2.25 + 6.25 + .25 + 2.25 = 17.5; gamma_0 = 17.5 / 6


def _ma(rng: np.random.Generator, n: int, q: int) -> np.ndarray:
    e = rng.standard_normal(n + q)
    return sum(e[k : k + n] for k in range(q + 1)) / np.sqrt(q + 1)


# ------------------------------------------------------------------------ Diebold-Mariano


def test_dm_hand_formula_without_correction() -> None:
    # V = gamma_0 / n = (17.5 / 6) / 6 = 0.486111; DM = 1.5 / sqrt(0.486111) = 2.151411
    res = diebold_mariano(LOSS_A, LOSS_B, hln_correction=False)
    assert res.estimate == pytest.approx(1.5)
    assert res.statistic == pytest.approx(1.5 / np.sqrt(17.5 / 36.0))
    assert res.statistic == pytest.approx(2.151411, abs=1e-6)
    assert res.p_value == pytest.approx(2 * stats.norm.sf(2.151411), abs=1e-6)
    assert res.n_obs == 6
    assert res.details["bartlett_fallback"] == 0.0
    assert res.details["hln_factor"] == 1.0


def test_dm_hln_at_horizon_one_is_the_one_sample_t_test() -> None:
    # factor = sqrt((n + 1 - 2) / n) = sqrt(5/6); 2.151411 * 0.912871 = 1.963961
    res = diebold_mariano(LOSS_A, LOSS_B)
    assert res.statistic == pytest.approx(1.963961, abs=1e-6)
    ref: Any = stats.ttest_1samp(LOSS_A - LOSS_B, 0.0)
    assert res.statistic == pytest.approx(float(ref.statistic))
    assert res.p_value == pytest.approx(float(ref.pvalue))
    ci = ref.confidence_interval(0.95)
    assert res.ci_low == pytest.approx(float(ci.low))
    assert res.ci_high == pytest.approx(float(ci.high))
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(57) ** 2, rng.standard_normal(57) ** 2
    for alt in ("two-sided", "less", "greater"):
        ours = diebold_mariano(a, b, alternative=alt)
        theirs: Any = stats.ttest_1samp(a - b, 0.0, alternative=alt)
        assert ours.statistic == pytest.approx(float(theirs.statistic))
        assert ours.p_value == pytest.approx(float(theirs.pvalue))


def test_dm_horizon_two_hand_computed() -> None:
    # gamma_1 = [(-2.5)(.5) + (.5)(-1.5) + (-1.5)(2.5) + (2.5)(-.5) + (-.5)(1.5)] / 6
    #         = (-1.25 - .75 - 3.75 - 1.25 - .75) / 6 = -7.75 / 6
    # V = (17.5/6 + 2 * (-7.75/6)) / 6 = (2/6) / 6 = 1/18;  DM = 1.5 * sqrt(18) = 6.363961
    # HLN factor = sqrt((6 + 1 - 4 + 2*1/6) / 6) = sqrt(10/18);  DM* = 1.5 * sqrt(10) = 4.743416
    raw = diebold_mariano(LOSS_A, LOSS_B, horizon=2, hln_correction=False)
    assert raw.statistic == pytest.approx(1.5 * np.sqrt(18.0))
    assert raw.details["long_run_variance"] == pytest.approx(2.0 / 6.0)
    hln = diebold_mariano(LOSS_A, LOSS_B, horizon=2)
    assert hln.statistic == pytest.approx(1.5 * np.sqrt(10.0))
    assert hln.p_value == pytest.approx(2 * stats.t.sf(1.5 * np.sqrt(10.0), df=5))


@pytest.mark.parametrize("h", [1, 3, 5])
def test_dm_general_horizon_against_independent_autocovariances(h: int) -> None:
    rng = np.random.default_rng(h)
    n = 150
    a, b = _ma(rng, n, h - 1) ** 2, _ma(rng, n, h - 1) ** 2
    d = a - b
    gamma = acovf(d, adjusted=False, demean=True, fft=False, nlag=h)
    lrv = gamma[0] + 2.0 * gamma[1:h].sum()
    dm = d.mean() / np.sqrt(lrv / n)
    factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    raw = diebold_mariano(a, b, horizon=h, hln_correction=False)
    hln = diebold_mariano(a, b, horizon=h)
    assert raw.statistic == pytest.approx(dm)
    assert raw.p_value == pytest.approx(2 * stats.norm.sf(abs(dm)))
    assert hln.statistic == pytest.approx(dm * factor)
    assert hln.p_value == pytest.approx(2 * stats.t.sf(abs(dm * factor), df=n - 1))
    assert hln.details["hln_factor"] == pytest.approx(factor)


def test_dm_sign_convention_and_swap() -> None:
    rng = np.random.default_rng(1)
    good = 0.5 * rng.standard_normal(300) ** 2  # A: clearly lower loss
    bad = 1.5 * rng.standard_normal(300) ** 2
    ab = diebold_mariano(good, bad)
    ba = diebold_mariano(bad, good)
    assert ab.estimate < 0  # negative = A better
    assert ab.statistic < 0
    assert ab.estimate == pytest.approx(-ba.estimate)
    assert ab.statistic == pytest.approx(-ba.statistic)
    assert ab.p_value == pytest.approx(ba.p_value)
    assert (ab.ci_low, ab.ci_high) == pytest.approx((-ba.ci_high, -ba.ci_low))
    less = diebold_mariano(good, bad, alternative="less")  # H1: A better
    greater = diebold_mariano(good, bad, alternative="greater")
    assert less.p_value < 1e-6
    assert less.p_value + greater.p_value == pytest.approx(1.0)
    assert less.p_value == pytest.approx(ab.p_value / 2)
    assert less.ci_low == -np.inf
    assert less.ci_high < 0
    assert greater.ci_high == np.inf
    # invariant to a common shift of both losses; statistic invariant to rescaling
    shifted = diebold_mariano(good + 3.0, bad + 3.0)
    scaled = diebold_mariano(10 * good, 10 * bad)
    assert shifted.statistic == pytest.approx(ab.statistic)
    assert scaled.statistic == pytest.approx(ab.statistic)
    assert scaled.estimate == pytest.approx(10 * ab.estimate)


def test_dm_bartlett_fallback_when_rectangular_variance_is_negative() -> None:
    # d alternates +-1 around 0.1: centred gamma_0 = 1, gamma_1 = -(n-1)/n = -0.95 (n = 20).
    # rectangular, h = 2: 1 - 1.9 = -0.9 < 0  ->  Bartlett: 1 + 2 * (1/2) * (-0.95) = 0.05
    # se = sqrt(0.05 / 20) = 0.05;  DM = 0.1 / 0.05 = 2.
    d = 0.1 + np.tile([1.0, -1.0], 10)
    res = diebold_mariano(d, np.zeros(20), horizon=2, hln_correction=False)
    assert res.details["bartlett_fallback"] == 1.0
    assert res.details["long_run_variance"] == pytest.approx(0.05)
    assert res.statistic == pytest.approx(2.0)
    assert np.isfinite(res.p_value)


def test_dm_errors() -> None:
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal(30), rng.standard_normal(30)
    with pytest.raises(StatsInputError):
        diebold_mariano(a, b[:-1])
    with pytest.raises(StatsInputError):
        diebold_mariano(a[:2], b[:2])
    with pytest.raises(StatsInputError):
        diebold_mariano(a[:9], b[:9], horizon=5)  # needs 2h = 10
    with pytest.raises(StatsInputError, match="constant"):
        diebold_mariano(a, a + 0.3)  # zero-variance differential
    with pytest.raises(StatsInputError, match="constant"):
        diebold_mariano(a, a)
    bad = a.copy()
    bad[3] = np.nan
    with pytest.raises(StatsInputError):
        diebold_mariano(bad, b)
    with pytest.raises(StatsInputError):
        diebold_mariano(a, b, horizon=0)
    with pytest.raises(StatsInputError):
        diebold_mariano(a, b, alternative="sideways")  # type: ignore[arg-type]
    with pytest.raises(StatsInputError):
        diebold_mariano(a.reshape(5, 6), b.reshape(5, 6))


# ----------------------------------------------------------------------------- Clark-West


def test_cw_hand_computed() -> None:
    # y = [1, 0, 2], small forecast 0, large forecast 1:
    # f = y^2 - [(y - 1)^2 - (0 - 1)^2] = [1 - (0 - 1), 0 - (1 - 1), 4 - (1 - 1)] = [2, 0, 4]
    # mean 2, sample variance 4, se = sqrt(4/3), t = 2 / 1.154701 = 1.732051
    res = clark_west([1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert res.estimate == pytest.approx(2.0)
    assert res.statistic == pytest.approx(np.sqrt(3.0))
    assert res.p_value == pytest.approx(float(stats.norm.sf(np.sqrt(3.0))))
    assert res.alternative == "greater"
    assert res.ci_high == np.inf
    assert res.ci_low == pytest.approx(2.0 - stats.norm.ppf(0.95) * np.sqrt(4.0 / 3.0))
    assert res.details["mspe_small"] == pytest.approx(5.0 / 3.0)
    assert res.details["mspe_large"] == pytest.approx(2.0 / 3.0)
    assert res.details["adjustment"] == pytest.approx(1.0)


def _cw_series(seed: int, n: int = 120) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    y = 0.2 * x + rng.standard_normal(n)
    f_small = 0.05 * rng.standard_normal(n)
    f_large = f_small + 0.15 * x + 0.05 * rng.standard_normal(n)
    f = (y - f_small) ** 2 - ((y - f_large) ** 2 - (f_small - f_large) ** 2)
    return y, f_small, f_large, f


def test_cw_horizon_one_matches_ols_on_a_constant() -> None:
    y, f_small, f_large, f = _cw_series(3)
    ols = sm.OLS(f, np.ones_like(f)).fit()
    res = clark_west(y, f_small, f_large)
    assert res.estimate == pytest.approx(float(ols.params[0]))
    assert res.statistic == pytest.approx(float(ols.tvalues[0]))
    assert res.p_value == pytest.approx(float(stats.norm.sf(ols.tvalues[0])))


@pytest.mark.parametrize("h", [2, 4])
def test_cw_multistep_matches_statsmodels_newey_west(h: int) -> None:
    # Bandwidth 1.5h is an integer for even h; statsmodels' Bartlett weights are
    # 1 - j / (maxlags + 1), so maxlags = 1.5h - 1 reproduces it (no small-sample factor).
    y, f_small, f_large, f = _cw_series(10 + h)
    maxlags = int(1.5 * h) - 1
    ols = sm.OLS(f, np.ones_like(f)).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags, "use_correction": False}
    )
    res = clark_west(y, f_small, f_large, horizon=h)
    assert res.details["hac_bandwidth"] == 1.5 * h
    assert res.details["std_error"] == pytest.approx(float(ols.bse[0]))
    assert res.statistic == pytest.approx(float(ols.tvalues[0]))


def test_cw_adjustment_raises_the_statistic_relative_to_raw_mspe_difference() -> None:
    y, f_small, f_large, _ = _cw_series(5)
    res = clark_west(y, f_small, f_large)
    raw_diff = res.details["mspe_small"] - res.details["mspe_large"]
    assert res.estimate == pytest.approx(raw_diff + res.details["adjustment"])
    assert res.estimate > raw_diff


def test_cw_errors() -> None:
    y, f_small, f_large, _ = _cw_series(6, n=40)
    with pytest.raises(StatsInputError):
        clark_west(y, f_small[:-1], f_large)
    with pytest.raises(StatsInputError):
        clark_west(y, f_small, f_large[:-1])
    with pytest.raises(StatsInputError):
        clark_west(y[:2], f_small[:2], f_large[:2])
    with pytest.raises(StatsInputError, match="constant"):
        clark_west(y, f_small, f_small)  # identical forecasts: f is identically zero
    with pytest.raises(StatsInputError):
        clark_west(y, f_small, f_large, horizon=0)
    bad = y.copy()
    bad[0] = np.inf
    with pytest.raises(StatsInputError):
        clark_west(bad, f_small, f_large)


# ------------------------------------------------------------------------ Giacomini-White


def test_gw_default_instruments_equal_n_r_squared() -> None:
    rng = np.random.default_rng(7)
    a, b = rng.standard_normal(200) ** 2, 1.2 * rng.standard_normal(200) ** 2
    res = giacomini_white(a, b)
    d = a - b
    z = np.column_stack([d[1:], d[1:] * d[:-1]])  # h_t * d_{t+1}, h_t = (1, d_t)
    ols = sm.OLS(np.ones(199), z).fit()  # no constant in z -> uncentred R^2
    assert res.n_obs == 199
    assert res.statistic == pytest.approx(199 * float(ols.rsquared))
    assert res.p_value == pytest.approx(float(stats.chi2.sf(199 * ols.rsquared, 2)))
    assert res.details["dof"] == 2.0
    assert res.estimate == pytest.approx(float(d[1:].mean()))
    assert np.isnan(res.ci_low)
    assert np.isnan(res.ci_high)
    # explicit instruments reproduce the default
    explicit = giacomini_white(a[1:], b[1:], instruments=np.column_stack([np.ones(199), d[:-1]]))
    assert explicit.statistic == pytest.approx(res.statistic)


def test_gw_constant_instrument_hand_formula() -> None:
    # h = 1: T = n * dbar^2 / mean(d^2). With d = [-1, 2, 0, 4, 1, 3, -1, 2, 0, 4]:
    # dbar = 14/10 = 1.4, mean(d^2) = (1+4+0+16+1+9+1+4+0+16)/10 = 5.2,
    # T = 10 * 1.96 / 5.2 = 3.769231
    d = np.array([-1.0, 2.0, 0.0, 4.0, 1.0, 3.0, -1.0, 2.0, 0.0, 4.0])
    res = giacomini_white(d, np.zeros(10), instruments=np.ones(10))
    assert res.statistic == pytest.approx(10 * 1.96 / 5.2)
    assert res.p_value == pytest.approx(float(stats.chi2.sf(10 * 1.96 / 5.2, 1)))
    assert res.details["dof"] == 1.0


def test_gw_multistep_uses_rectangular_hac_of_uncentred_moments() -> None:
    rng = np.random.default_rng(8)
    n, h = 180, 3
    d = _ma(rng, n, h - 1) + 0.1
    inst = np.column_stack([np.ones(n), rng.standard_normal(n)])
    z = inst * d[:, None]
    omega = z.T @ z / n
    for j in range(1, h):
        g = z[j:].T @ z[:-j] / n
        omega += g + g.T
    zbar = z.mean(axis=0)
    expected = n * zbar @ np.linalg.inv(omega) @ zbar
    res = giacomini_white(d, np.zeros(n), instruments=inst, horizon=h)
    assert res.statistic == pytest.approx(expected)
    assert res.details["bartlett_fallback"] == 0.0
    assert res.details["zbar_0"] == pytest.approx(zbar[0])
    # the default at horizon h lags the differential by h
    default = giacomini_white(d, np.zeros(n), horizon=h)
    explicit = giacomini_white(
        d[h:], np.zeros(n - h), instruments=np.column_stack([np.ones(n - h), d[:-h]]), horizon=h
    )
    assert default.n_obs == n - h
    assert default.statistic == pytest.approx(explicit.statistic)


def test_gw_bartlett_fallback() -> None:
    # Alternating differential: uncentred rectangular long-run variance is negative at h = 2.
    d = 0.1 + np.tile([1.0, -1.0], 10)
    res = giacomini_white(d, np.zeros(20), instruments=np.ones(20), horizon=2)
    assert res.details["bartlett_fallback"] == 1.0
    # Omega_Bartlett = mean(d^2) + 2 * 0.5 * (1/n) sum d_t d_{t-1}
    omega = np.mean(d**2) + float(d[1:] @ d[:-1]) / 20
    assert res.statistic == pytest.approx(20 * 0.1**2 / omega)


def test_gw_swap_invariance_and_detects_predictable_differential() -> None:
    rng = np.random.default_rng(9)
    n = 400
    d = np.empty(n)
    d[0] = rng.standard_normal()
    for t in range(1, n):  # zero mean but predictable from its own lag
        d[t] = 0.5 * d[t - 1] + rng.standard_normal()
    base = 1.0 + rng.random(n)
    ab = giacomini_white(base + d, base)
    ba = giacomini_white(base, base + d)
    assert ab.statistic == pytest.approx(ba.statistic)
    assert ab.estimate == pytest.approx(-ba.estimate)
    assert ab.p_value < 1e-6


def test_gw_errors() -> None:
    rng = np.random.default_rng(10)
    a, b = rng.standard_normal(60), rng.standard_normal(60)
    with pytest.raises(StatsInputError):
        giacomini_white(a, b[:-1])
    with pytest.raises(StatsInputError):
        giacomini_white(a[:8], b[:8])
    with pytest.raises(StatsInputError):
        giacomini_white(a, b, instruments=np.ones((59, 1)))
    with pytest.raises(StatsInputError, match="singular"):
        giacomini_white(a, b, instruments=np.ones((60, 2)))  # collinear instruments
    with pytest.raises(StatsInputError, match="constant"):
        giacomini_white(a, a + 1.0)
    inst = np.ones((60, 1))
    inst[5, 0] = np.nan
    with pytest.raises(StatsInputError):
        giacomini_white(a, b, instruments=inst)
    with pytest.raises(StatsInputError):
        giacomini_white(a, b, horizon=0)


# -------------------------------------------------------------------- Model confidence set


def _mcs_losses(seed: int, t: int = 300) -> np.ndarray:
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((t, 1))
    return (common + rng.standard_normal((t, 6))) ** 2 + np.array([0.0, 0.0, 0.1, 0.3, 0.8, 2.0])


@pytest.mark.parametrize(("arch_method", "statistic"), [("r", "range"), ("max", "max")])
def test_mcs_core_matches_arch_exactly_on_the_same_bootstrap_indices(
    arch_method: str, statistic: str
) -> None:
    losses = _mcs_losses(0)
    ref = MCS(losses, 0.10, reps=400, block_size=6, method=arch_method, seed=123)  # type: ignore[arg-type]
    ref._testing = True  # pyright: ignore[reportPrivateUsage]  # keep the indices arch drew
    ref.compute()
    indices = np.asarray(ref._bootstrap_indices, dtype=np.int64)  # pyright: ignore[reportPrivateUsage]
    p_values, order = _mcs_from_indices(losses, indices, statistic)  # type: ignore[arg-type]
    ref_p = ref.pvalues["Pvalue"]
    assert np.allclose(p_values, [ref_p.loc[i] for i in range(6)], atol=1e-12)
    assert order == [int(i) for i in ref_p.index]
    assert {int(str(i)) for i in ref.included} == set(np.flatnonzero(p_values >= 0.10).tolist())


@pytest.mark.parametrize(("arch_method", "statistic"), [("r", "range"), ("max", "max")])
def test_mcs_agrees_with_arch_within_monte_carlo_error(arch_method: str, statistic: str) -> None:
    # Different random streams, same data, bootstrap and block: p-values agree up to
    # Monte-Carlo error. Each p has s.e. <= sqrt(.25/3000) = 0.009; tolerance ~ 4 s.e. of a gap.
    losses = _mcs_losses(1)
    ref = MCS(losses, 0.10, reps=3000, block_size=6, method=arch_method, seed=5)  # type: ignore[arg-type]
    ref.compute()
    res = model_confidence_set(
        losses,
        alpha=0.10,
        n_boot=3000,
        block=6,
        statistic=statistic,  # type: ignore[arg-type]
        seed=5,
    )
    ref_p = np.array([ref.pvalues["Pvalue"].loc[i] for i in range(6)])
    assert np.max(np.abs(res.p_values - ref_p)) < 0.05
    # clear-cut members: the two worst models are out and the two best are in, in both
    for worst in (4, 5):
        assert worst not in res.included
        assert worst not in ref.included
    for best in (0, 1):
        assert best in res.included
        assert best in ref.included


def test_mcs_result_structure_and_determinism() -> None:
    losses = _mcs_losses(2)
    res = model_confidence_set(losses, seed=11)
    again = model_confidence_set(losses, seed=11)
    other = model_confidence_set(losses, seed=12)
    assert isinstance(res, MCSResult)
    assert np.array_equal(res.p_values, again.p_values)
    assert res.elimination_order == again.elimination_order
    assert not np.array_equal(res.p_values, other.p_values)
    assert sorted(res.elimination_order) == list(range(6))
    assert res.p_values[res.elimination_order[-1]] == 1.0
    # MCS p-values are non-decreasing along the elimination order
    along = res.p_values[list(res.elimination_order)]
    assert np.all(np.diff(along) >= 0)
    assert res.included == tuple(np.flatnonzero(res.p_values >= res.alpha).tolist())
    assert res.elimination_order[0] == 5  # the worst model goes first
    assert res.block == max(2, round(300 ** (1 / 3)))  # documented default: 7
    assert res.block == 7.0
    assert (res.n_obs, res.n_boot, res.seed, res.statistic) == (300, 1000, 11, "range")
    # a stricter alpha (smaller) can only enlarge the set
    wide = model_confidence_set(losses, alpha=0.01, seed=11)
    assert set(res.included) <= set(wide.included)


@pytest.mark.parametrize("statistic", ["range", "max"])
def test_mcs_invariant_to_column_permutation(statistic: str) -> None:
    losses = _mcs_losses(3)
    perm = np.array([3, 0, 5, 1, 4, 2])
    base = model_confidence_set(losses, statistic=statistic, seed=4)  # type: ignore[arg-type]
    permuted = model_confidence_set(losses[:, perm], statistic=statistic, seed=4)  # type: ignore[arg-type]
    # column j of the permuted panel is original model perm[j]
    assert np.allclose(permuted.p_values, base.p_values[perm], atol=1e-12)
    assert [int(perm[j]) for j in permuted.elimination_order] == list(base.elimination_order)
    assert sorted(int(perm[j]) for j in permuted.included) == list(base.included)


@pytest.mark.parametrize("statistic", ["range", "max"])
def test_mcs_clear_cut_case_and_shift_scale_invariance(statistic: str) -> None:
    rng = np.random.default_rng(5)
    losses = rng.standard_normal((250, 4)) ** 2 + np.array([0.0, 1.5, 1.5, 3.0])
    res = model_confidence_set(losses, statistic=statistic, seed=1)  # type: ignore[arg-type]
    assert res.included == (0,)
    assert res.elimination_order[-1] == 0
    transformed = model_confidence_set(
        5.0 + 3.0 * losses,
        statistic=statistic,  # type: ignore[arg-type]
        seed=1,
    )
    assert np.allclose(transformed.p_values, res.p_values, atol=1e-12)


def test_mcs_errors() -> None:
    rng = np.random.default_rng(6)
    losses = rng.standard_normal((50, 3)) ** 2
    with pytest.raises(StatsInputError):
        model_confidence_set(losses[:, :1], seed=0)
    with pytest.raises(StatsInputError):
        model_confidence_set(losses[:, 0], seed=0)
    with pytest.raises(StatsInputError):
        model_confidence_set(losses[:9], seed=0)
    bad = losses.copy()
    bad[4, 1] = np.nan
    with pytest.raises(StatsInputError):
        model_confidence_set(bad, seed=0)
    with pytest.raises(StatsInputError):
        model_confidence_set(losses, alpha=0.0, seed=0)
    with pytest.raises(StatsInputError):
        model_confidence_set(losses, n_boot=10, seed=0)
    with pytest.raises(StatsInputError):
        model_confidence_set(losses, block=0.5, seed=0)
    with pytest.raises(StatsInputError):
        model_confidence_set(losses, block=51, seed=0)
    with pytest.raises(StatsInputError):
        model_confidence_set(losses, statistic="sq", seed=0)  # type: ignore[arg-type]
    dup = np.column_stack([losses, losses[:, 0] + 0.25])  # constant differential
    with pytest.raises(StatsInputError, match="constant"):
        model_confidence_set(dup, seed=0)
