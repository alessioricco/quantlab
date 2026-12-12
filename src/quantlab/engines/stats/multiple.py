# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Multiple-testing corrections and data-snooping tests for the best of many strategies.

Sources
-------
- Bonferroni: Dunn, O. J. (1961), "Multiple Comparisons Among Means", Journal of the
  American Statistical Association 56(293), 52-64.
- Šidák, Z. (1967), "Rectangular Confidence Regions for the Means of Multivariate Normal
  Distributions", Journal of the American Statistical Association 62(318), 626-633.
- Holm, S. (1979), "A Simple Sequentially Rejective Multiple Test Procedure",
  Scandinavian Journal of Statistics 6(2), 65-70.
- Benjamini, Y. and Hochberg, Y. (1995), "Controlling the False Discovery Rate: A
  Practical and Powerful Approach to Multiple Testing", Journal of the Royal Statistical
  Society B 57(1), 289-300.
- Benjamini, Y. and Yekutieli, D. (2001), "The Control of the False Discovery Rate in
  Multiple Testing under Dependency", Annals of Statistics 29(4), 1165-1188.
- White, H. (2000), "A Reality Check for Data Snooping", Econometrica 68(5), 1097-1126.
- Hansen, P. R. (2005), "A Test for Superior Predictive Ability", Journal of Business &
  Economic Statistics 23(4), 365-380.
- Harvey, C. R., Liu, Y. and Zhu, H. (2016), "... and the Cross-Section of Expected
  Returns", Review of Financial Studies 29(1), 5-68.

Reality check and SPA
---------------------
Input is ``excess[t, k]``: the performance of strategy ``k`` in period ``t`` relative to
the benchmark (for example the excess return, or benchmark loss minus model loss). Null
hypothesis for both: no strategy beats the benchmark, ``max_k E[excess_k] <= 0``.

- Reality check (White): statistic ``V = max_k sqrt(T) mean_k``; bootstrap distribution
  ``V*_b = max_k sqrt(T) (mean*_{k,b} - mean_k)``.
- SPA (Hansen): statistic ``T_SPA = max(0, max_k sqrt(T) mean_k / omega_k)`` with
  ``omega_k^2`` the stationary-bootstrap variance of ``sqrt(T) mean_k`` in closed form;
  bootstrap distribution ``max(0, max_k sqrt(T) (mean*_{k,b} - g_k) / omega*_{k,b})``
  with the recentring ``g_k = mean_k`` (upper, least favourable), ``g_k = max(mean_k, 0)``
  (lower), or ``g_k = mean_k * 1{sqrt(T) mean_k / omega_k >= -sqrt(2 log log T)}``
  (consistent).

  Studentisation inside the bootstrap. Hansen's paper divides every resample by the
  full-sample ``omega_k`` (``studentize="full_sample"``). That ignores the sampling
  noise of ``omega_k`` in the observed statistic. In development simulations under the
  least-favourable null (all means zero, T = 500, 1000 replications, automatic block
  length, nominal 5%) the consistent p-value rejected 6.4% of the time for 50 IID
  strategies, 9.8% for 20 AR(1) strategies with phi = 0.3 and 13.9% with phi = 0.5 and
  unequal variances. The default here, ``studentize="resample"``, recomputes ``omega``
  from each resample with the same formula (the bootstrap-t principle; this is also what
  ``arch.bootstrap.SPA`` does), which gave 6.4%, 7.4% and 7.4% in the same designs (500
  replications). It costs ``O(n_boot * T * K)`` memory-bounded work instead of a matrix
  product. The residual over-rejection under dependence comes from the downward bias of
  block-bootstrap variances with a finite block and affects the reality check as well
  (7.1% and 8.2% in the two AR designs).

P-values are ``(1 + #{stat*_b >= stat}) / (n_boot + 1)``. The papers use the plain
fraction ``#{stat*_b > stat} / n_boot``; the version here differs by at most
``1/(n_boot+1)`` plus ties, is never exactly zero and is (slightly) conservative.

Known limitations
-----------------
- The reality check is not studentised and uses the least-favourable recentring, so
  adding many poor or very noisy strategies lowers its power (Hansen's motivation). The
  SPA consistent p-value mitigates this; the lower p-value is not a valid test on its
  own and is reported as a bound.
- Both tests cover exactly the strategies in ``excess``. Strategies tried and left out
  are not accounted for.
- Asymptotic validity needs weak dependence and a block length that grows with ``T``.
- Memory is ``O(n_boot * T)`` for the index array.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantlab.engines.stats.bootstrap import resolve_block, stationary_bootstrap_lrv
from quantlab.engines.stats.hac import as_2d
from quantlab.engines.stats.resample import stationary_bootstrap_indices
from quantlab.engines.stats.types import StatsInputError, TestResult

FloatArray = NDArray[np.float64]
SPAStudentize = Literal["resample", "full_sample"]

# Upper bound on the elements of the [K, chunk, T] resample array held at one time.
_CHUNK_ELEMENTS = 2_000_000


def _check_pvals(pvals: ArrayLike) -> FloatArray:
    p = np.asarray(pvals, dtype=np.float64)
    if p.ndim != 1 or p.shape[0] < 1:
        raise StatsInputError("pvals must be a non-empty 1-D array")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise StatsInputError("p-values must be finite and in [0, 1]")
    return p


def bonferroni(pvals: ArrayLike) -> FloatArray:
    """Bonferroni-adjusted p-values ``min(1, m p)``; controls the family-wise error rate."""
    p = _check_pvals(pvals)
    return np.minimum(1.0, p * p.shape[0])


def holm(pvals: ArrayLike) -> FloatArray:
    """Holm step-down adjusted p-values; controls FWER under any dependence."""
    p = _check_pvals(pvals)
    m = p.shape[0]
    order = np.argsort(p, kind="stable")
    adj_sorted = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out = np.empty(m, dtype=np.float64)
    out[order] = np.minimum(1.0, adj_sorted)
    return out


def _step_up(p: FloatArray, scale: float) -> FloatArray:
    m = p.shape[0]
    order = np.argsort(p, kind="stable")
    ranked = p[order] * scale * m / np.arange(1, m + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m, dtype=np.float64)
    out[order] = np.minimum(1.0, adj_sorted)
    return out


def benjamini_hochberg(pvals: ArrayLike) -> FloatArray:
    """Benjamini-Hochberg adjusted p-values (q-values of the step-up procedure).

    Rejecting hypotheses with adjusted p-value <= q controls the false discovery rate at
    ``q * m0/m`` for independent (or positively regression dependent) test statistics.
    """
    return _step_up(_check_pvals(pvals), 1.0)


def benjamini_yekutieli(pvals: ArrayLike) -> FloatArray:
    """Benjamini-Yekutieli adjusted p-values; FDR control under arbitrary dependence.

    The BH adjustment multiplied by ``sum_{i=1..m} 1/i``.
    """
    p = _check_pvals(pvals)
    return _step_up(p, float(np.sum(1.0 / np.arange(1, p.shape[0] + 1))))


def _check_single(p: float, n_trials: int) -> None:
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise StatsInputError("p must be in [0, 1]")
    if isinstance(n_trials, bool) or int(n_trials) != n_trials or n_trials < 1:
        raise StatsInputError("n_trials must be a positive integer")


def bonferroni_adjust(p: float, n_trials: int) -> float:
    """Bonferroni adjustment of one p-value for a family of ``n_trials`` tests."""
    _check_single(p, n_trials)
    return min(1.0, p * n_trials)


def sidak_adjust(p: float, n_trials: int) -> float:
    """Šidák adjustment ``1 - (1 - p)^n_trials``; exact for independent tests."""
    _check_single(p, n_trials)
    if p >= 1.0:
        return 1.0
    return float(-math.expm1(n_trials * math.log1p(-p)))


def _bootstrap_means(x: FloatArray, block: float, n_boot: int, seed: int) -> FloatArray:
    """``[n_boot, K]`` column means of stationary-bootstrap resamples of ``x`` (``[T, K]``).

    Uses the count of each row in each resample so no ``[n_boot, T, K]`` array is built.
    """
    n = x.shape[0]
    idx = stationary_bootstrap_indices(n, block, n_boot, np.random.default_rng(seed))
    flat = (idx + (np.arange(n_boot, dtype=np.int64) * n)[:, None]).ravel()
    counts = np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n).astype(np.float64)
    return counts @ x / n


def _check_n_boot(n_boot: int) -> None:
    if isinstance(n_boot, bool) or int(n_boot) != n_boot or n_boot < 1:
        raise StatsInputError("n_boot must be a positive integer")


def reality_check(
    excess: ArrayLike, *, n_boot: int = 2000, block: float | None = None, seed: int
) -> TestResult:
    """White's (2000) reality check for data snooping.

    ``excess`` is ``[T, K]`` performance relative to the benchmark. Null hypothesis: no
    strategy has positive expected excess performance. ``estimate`` is the best sample
    mean, ``statistic`` is ``sqrt(T)`` times it, and the p-value is the share of
    stationary-bootstrap resamples (``+1`` corrected) in which the recentred maximum is
    at least the observed maximum. No confidence interval is defined for this test;
    ``ci_low`` and ``ci_high`` are NaN and ``confidence`` is NaN.

    ``block=None`` uses the mean of the per-column automatic block lengths. Columns that
    are constant are allowed (they contribute nothing to the bootstrap maximum) unless
    every column is constant.
    """
    _check_n_boot(n_boot)
    x = as_2d(excess, min_obs=4, name="excess", allow_constant=True)
    if np.all(np.ptp(x, axis=0) == 0.0):
        raise StatsInputError("every column of excess is constant")
    n, k = x.shape
    b = resolve_block(x, block)
    means = x.mean(axis=0)
    root_n = math.sqrt(n)
    stat = root_n * float(means.max())
    boot = root_n * (_bootstrap_means(x, b, n_boot, seed) - means).max(axis=1)
    # Tolerance guards the comparison against rounding in the matrix product.
    tol = 1e-12 * max(1.0, abs(stat))
    p = (1.0 + float(np.sum(boot >= stat - tol))) / (n_boot + 1.0)
    return TestResult(
        method="white_reality_check",
        estimate=float(means.max()),
        statistic=stat,
        p_value=p,
        ci_low=math.nan,
        ci_high=math.nan,
        confidence=math.nan,
        alternative="greater",
        n_obs=n,
        details={
            "best_index": float(np.argmax(means)),
            "n_strategies": float(k),
            "block": b,
            "n_boot": float(n_boot),
        },
    )


@dataclass(frozen=True)
class SPAResult:
    """Hansen (2005) SPA test outcome.

    ``p_consistent`` is the test's p-value. ``p_lower <= p_consistent <= p_upper``;
    ``p_upper`` is the least-favourable (studentised reality check) p-value and
    ``p_lower`` is a lower bound, not a valid p-value by itself. ``best_index`` is the
    column with the largest studentised mean.
    """

    statistic: float
    p_consistent: float
    p_lower: float
    p_upper: float
    best_index: int
    n_obs: int
    n_strategies: int
    block: float
    n_boot: int
    studentize: str


def spa_test(
    excess: ArrayLike,
    *,
    n_boot: int = 2000,
    block: float | None = None,
    studentize: SPAStudentize = "resample",
    seed: int,
) -> SPAResult:
    """Hansen's (2005) test for superior predictive ability.

    ``excess`` is ``[T, K]`` performance relative to the benchmark (so, for losses,
    benchmark loss minus model loss). Null hypothesis: no strategy has positive expected
    excess performance. Each p-value is the share of stationary-bootstrap resamples
    (``+1`` corrected) whose studentised, recentred maximum is at least the observed
    studentised maximum; the three differ in the recentring (module docstring).

    ``studentize="resample"`` (default) recomputes ``omega_k`` inside every resample;
    ``"full_sample"`` holds it at the full-sample value as in Hansen's paper, which is
    faster but over-rejects under serial dependence (module docstring).

    Every column must be non-constant (a strategy identical to the benchmark cannot be
    studentised).
    """
    _check_n_boot(n_boot)
    if studentize not in ("resample", "full_sample"):
        raise StatsInputError(f"studentize must be 'resample' or 'full_sample', got {studentize!r}")
    x = as_2d(excess, min_obs=4, name="excess")
    n, k = x.shape
    b = resolve_block(x, block)
    means = x.mean(axis=0)
    xt = np.ascontiguousarray(x.T)
    omega = np.sqrt(stationary_bootstrap_lrv(xt, b))
    if np.any(omega <= 0.0):
        raise StatsInputError("a column of excess has zero long-run variance")
    root_n = math.sqrt(n)
    t_k = root_n * means / omega
    stat = max(0.0, float(t_k.max()))
    threshold = -math.sqrt(2.0 * math.log(math.log(n)))
    names = ("lower", "consistent", "upper")
    recentre = np.stack(
        [np.maximum(means, 0.0), np.where(t_k >= threshold, means, 0.0), means]
    )  # [3, K]

    boot = np.empty((3, n_boot), dtype=np.float64)
    if studentize == "full_sample":
        boot_means = _bootstrap_means(x, b, n_boot, seed)
        for j in range(3):
            boot[j] = (root_n * (boot_means - recentre[j]) / omega).max(axis=1)
    else:
        idx = stationary_bootstrap_indices(n, b, n_boot, np.random.default_rng(seed))
        chunk = max(1, _CHUNK_ELEMENTS // (n * k))
        for start in range(0, n_boot, chunk):
            xb = xt[:, idx[start : start + chunk]]  # [K, c, T]
            omega_b = np.sqrt(stationary_bootstrap_lrv(xb, b))
            # A column that is constant within a resample has no standard error there;
            # fall back to its full-sample value (as arch does).
            omega_b = np.where(omega_b > 1e-12 * omega[:, None], omega_b, omega[:, None])
            mean_b = xb.mean(axis=-1)
            for j in range(3):
                boot[j, start : start + chunk] = (
                    root_n * (mean_b - recentre[j][:, None]) / omega_b
                ).max(axis=0)
    boot = np.maximum(boot, 0.0)
    tol = 1e-12 * max(1.0, stat)
    pvals = {
        name: (1.0 + float(np.sum(boot[j] >= stat - tol))) / (n_boot + 1.0)
        for j, name in enumerate(names)
    }
    return SPAResult(
        statistic=stat,
        p_consistent=pvals["consistent"],
        p_lower=pvals["lower"],
        p_upper=pvals["upper"],
        best_index=int(np.argmax(t_k)),
        n_obs=n,
        n_strategies=k,
        block=b,
        n_boot=n_boot,
        studentize=studentize,
    )


def effective_number_of_trials(returns_tk: ArrayLike) -> float:
    """Approximate number of independent trials among ``K`` correlated strategies.

    ``N_eff = K / (1 + (K - 1) rho_bar)`` clipped to ``[1, K]``, with ``rho_bar`` the
    average off-diagonal sample correlation of the columns of ``returns_tk`` (``[T, K]``).

    Derivation: the variance of the equal-weighted mean of ``K`` unit-variance variables
    with average pairwise correlation ``rho_bar`` is ``(1 + (K - 1) rho_bar) / K``, the
    variance of the mean of ``N_eff`` independent ones (the "design effect" of Kish, L.
    (1965), *Survey Sampling*, Wiley). This is a heuristic for use as ``n_trials`` in the
    deflated Sharpe ratio or a Šidák correction, not a theorem about maxima: it is exact
    at ``rho_bar = 0`` (``K``) and ``rho_bar = 1`` (1), and for negative average
    correlation it is capped at ``K``. Clustered correlation structures can make it too
    small or too large; when in doubt use ``K``, which is conservative.
    """
    x = as_2d(returns_tk, min_obs=3, name="returns_tk")
    k = x.shape[1]
    if k == 1:
        return 1.0
    corr = np.corrcoef(x, rowvar=False)
    rho_bar = (float(corr.sum()) - k) / (k * (k - 1))
    denom = 1.0 + (k - 1) * rho_bar
    if denom <= 0.0:
        return float(k)
    return float(min(float(k), max(1.0, k / denom)))


def harvey_liu_zhu_hurdle() -> float:
    """t-statistic hurdle of 3.0 for a newly proposed return predictor.

    Harvey, Liu and Zhu (2016) argue that, given the number of factors already tried in
    the literature, a new factor should clear a t-statistic of about 3.0 rather than the
    conventional 2.0. This is a default threshold, not a computed correction.
    """
    return 3.0
