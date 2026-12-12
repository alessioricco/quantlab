# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Calibration diagnostics for distributional, interval and probability forecasts.

Sources
-------
- Diebold, F. X., Gunther, T. A. and Tay, A. S. (1998), "Evaluating Density Forecasts with
  Applications to Financial Risk Management", International Economic Review 39(4),
  863-883: if the predictive distributions are correct, the probability integral
  transforms (PIT) of one-step-ahead forecasts are i.i.d. uniform on [0, 1].
- Kupiec, P. H. (1995), "Techniques for Verifying the Accuracy of Risk Measurement
  Models", Journal of Derivatives 3(2), 73-84: likelihood-ratio test of unconditional
  coverage.
- Wilson, E. B. (1927), "Probable Inference, the Law of Succession, and Statistical
  Inference", Journal of the American Statistical Association 22(158), 209-212: the score
  interval for a binomial proportion.
- Murphy, A. H. (1973), "A New Vector Partition of the Probability Score", Journal of
  Applied Meteorology 12(4), 595-600: Brier score = reliability - resolution + uncertainty.
- Patton, A. J. (2011), "Volatility Forecast Comparison Using Imperfect Volatility
  Proxies", Journal of Econometrics 160(1), 246-256: QLIKE, robust to a conditionally
  unbiased noisy variance proxy (used by :func:`volatility_track_record`).

Limitations common to the tests here: they treat observations as **independent**. That is
appropriate for one-step-ahead forecasts under the null of correct specification, and not
for overlapping multi-step forecasts, whose PITs and interval hits are serially dependent
by construction; on such data these tests over-reject. They test unconditional
calibration only: a forecaster can pass while being wrong in every regime in offsetting
ways.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special, stats

from quantlab.engines.forecast.scoring import as_1d, as_binary, as_probability, like
from quantlab.engines.stats.types import StatsInputError, TestResult

FloatArray = NDArray[np.float64]


def pit_values_normal(y: ArrayLike, mu: ArrayLike, sigma: ArrayLike) -> FloatArray:
    """Probability integral transforms ``Phi((y - mu) / sigma)`` of normal forecasts."""
    ya = as_1d("y", y)
    ma = like("mu", mu, ya)
    sa = like("sigma", sigma, ya)
    if np.any(sa <= 0.0):
        raise StatsInputError("sigma must be strictly positive")
    return np.asarray(special.ndtr((ya - ma) / sa), dtype=np.float64)


def pit_values_quantiles(y: ArrayLike, quantiles: ArrayLike, levels: ArrayLike) -> FloatArray:
    """PIT values of quantile forecasts: the forecast CDF at ``y``, piecewise linear
    through the points ``(quantiles[i, k], levels[k])``.

    Outside the outermost quantiles the tail shape is unknown, so a value below the
    lowest quantile gets half the lower tail's mass (``levels[0] / 2``) and one above
    the highest gets ``1 - (1 - levels[-1]) / 2``. With bins whose edges are among the
    levels (the default 5%-step levels with 10 bins) a uniformity test then counts the
    same thing as counting outcomes between consecutive forecast quantiles, so the
    interpolation does not affect it. ``quantiles`` must be non-decreasing in each row.
    """
    ya = as_1d("y", y)
    lv = as_1d("levels", levels)
    qa = np.asarray(quantiles, dtype=np.float64)
    if qa.shape != (ya.shape[0], lv.shape[0]):
        raise StatsInputError(f"quantiles must have shape ({ya.shape[0]}, {lv.shape[0]})")
    if not bool(np.all(np.isfinite(qa))) or bool(np.any(np.diff(qa, axis=1) < 0.0)):
        raise StatsInputError("quantiles must be finite and non-decreasing in each row")
    k = (qa <= ya[:, None]).sum(axis=1)  # number of forecast quantiles at or below y
    out = np.empty_like(ya)
    below, above = k == 0, k == lv.shape[0]
    out[below] = lv[0] / 2.0
    out[above] = 1.0 - (1.0 - lv[-1]) / 2.0
    mid = ~(below | above)
    if bool(mid.any()):
        i = np.flatnonzero(mid)
        lo_q, hi_q = qa[i, k[i] - 1], qa[i, k[i]]
        lo_l, hi_l = lv[k[i] - 1], lv[k[i]]
        span = hi_q - lo_q
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(span > 0.0, (ya[i] - lo_q) / span, 0.5)
        out[i] = lo_l + frac * (hi_l - lo_l)
    return out


def quantile_track_record(
    y: ArrayLike,
    quantiles: ArrayLike,
    levels: ArrayLike,
    *,
    step: int = 1,
    independent: ArrayLike | None = None,
) -> dict[str, Any]:
    """How quantile forecasts did against outcomes: ``y`` [n] and ``quantiles`` [n, Q] in
    time order, one row per forecast.

    On all rows: the share of outcomes at or below each forecast quantile (it should equal
    the level), the share inside each central interval the levels contain (pairs
    ``(a, 1 - a)``), the share beyond the outermost quantiles, and the mean quantile score.

    Overlapping outcomes (a ``h``-bar target forecast every bar) are not independent, so
    the tests use only every ``step``-th row (``step = h`` gives outcomes that do not
    overlap): for each central interval, its coverage with the Wilson interval and
    Kupiec's test (:func:`interval_coverage`), and the count of outcomes beyond the
    outermost quantiles. With few independent rows these intervals are wide, and say so.
    ``independent`` (a boolean mask over the rows) names the independent rows explicitly
    instead, for forecasts made at irregular times. Rows with a missing outcome or
    forecast are dropped first.
    """
    from quantlab.engines.forecast.scoring import quantile_score

    lv = as_1d("levels", levels)
    ya = np.asarray(y, dtype=np.float64).ravel()
    qa = np.asarray(quantiles, dtype=np.float64)
    if qa.shape != (ya.shape[0], lv.shape[0]):
        raise StatsInputError(f"quantiles must have shape ({ya.shape[0]}, {lv.shape[0]})")
    if step < 1:
        raise StatsInputError("step must be at least 1")
    ok = np.isfinite(ya) & np.isfinite(qa).all(axis=1)
    ind: NDArray[np.bool_] | None = None
    if independent is not None:
        ind = np.asarray(independent, dtype=bool).ravel()
        if ind.shape != ya.shape:
            raise StatsInputError("independent must be one flag per row")
        ind = ind[ok]
    ya, qa = ya[ok], qa[ok]
    n = int(ya.shape[0])
    sub = np.flatnonzero(ind) if ind is not None else np.arange(0, n, step)
    out: dict[str, Any] = {"n": n, "n_independent": int(sub.shape[0]), "step": step}
    if n == 0:
        return out
    out["hit_rate"] = {f"{lev:g}": float(np.mean(ya <= qa[:, k])) for k, lev in enumerate(lv)}
    out["below_lowest"] = float(np.mean(ya < qa[:, 0]))
    out["above_highest"] = float(np.mean(ya > qa[:, -1]))
    out["below_lowest_independent"] = int(np.sum(ya[sub] < qa[sub, 0]))
    out["above_highest_independent"] = int(np.sum(ya[sub] > qa[sub, -1]))
    out["quantile_score"] = float(np.mean(quantile_score(ya, qa, lv)))
    intervals: dict[str, Any] = {}
    for i, lo in enumerate(lv):
        j = int(np.argmin(np.abs(lv - (1.0 - lo))))
        if lo >= 0.5 or abs(lv[j] - (1.0 - lo)) > 1e-9:
            continue
        nominal = round(float(lv[j] - lo), 6)
        inside = (ya >= qa[:, i]) & (ya <= qa[:, j])
        entry: dict[str, Any] = {"nominal": nominal, "coverage": float(np.mean(inside))}
        if sub.shape[0] >= 2:
            t = interval_coverage(ya[sub], qa[sub, i], qa[sub, j], nominal)
            entry.update(
                coverage_independent=float(t.estimate),
                ci_low=float(t.ci_low),
                ci_high=float(t.ci_high),
                kupiec_p=float(t.p_value),
            )
        intervals[f"{nominal:g}"] = entry
    out["intervals"] = intervals
    return out


VOLATILITY_BANDS = (float(2.0 * stats.norm.cdf(1.0) - 1.0), 0.9)  # one sd, and 90%


def volatility_track_record(
    realised_var: ArrayLike,
    forecast_var: ArrayLike,
    outcome_return: ArrayLike,
    *,
    independent: ArrayLike | None = None,
    bands: tuple[float, ...] = VOLATILITY_BANDS,
) -> dict[str, Any]:
    """How variance forecasts of an ``h``-bar horizon did against outcomes, one row per
    forecast in time order: ``realised_var`` is the realised variance over the horizon
    (sum of squared bar returns, the target the forecast was trained on), ``forecast_var``
    the forecast of it, ``outcome_return`` the compounded ``h``-bar return.

    Reported on all rows:

    * ``variance_ratio``: sum of realised over sum of forecast variance (1 = right size
      on average; 2 = realised twice the forecast). Shape-free: it assumes nothing about
      the distribution of returns. ``volatility_ratio`` is its square root.
    * ``qlike``: mean QLIKE loss (Patton 2011), over rows with a positive realised
      variance (``qlike_rows`` says how many; a zero proxy has no logarithm).
    * ``intervals``: for each band (default one standard deviation, 68.3%, and 90%), the
      share of outcomes with ``|return| <= z * sqrt(forecast_var)``, ``z`` the normal
      quantile of the band. This reads the variance as a normal distribution of the
      ``h``-bar return with mean zero: with fat-tailed returns, a correct variance covers
      *more* than 68.3% within one standard deviation and close to 90% within the 90%
      band, so read the ratio first.

    Overlapping outcomes are not independent. ``independent`` (one flag per row) names
    rows whose outcomes do not overlap; on them the ratio is repeated
    (``variance_ratio_independent``) and each band gets its Wilson interval and Kupiec
    test (:func:`interval_coverage`). Without it every row is taken as independent. Rows
    with a missing value are dropped first (forecasts that have not matured).
    """
    from quantlab.engines.forecast.scoring import qlike

    ya = np.asarray(realised_var, dtype=np.float64).ravel()
    fa = np.asarray(forecast_var, dtype=np.float64).ravel()
    ra = np.asarray(outcome_return, dtype=np.float64).ravel()
    if not (ya.shape == fa.shape == ra.shape):
        raise StatsInputError("realised_var, forecast_var and outcome_return need the same length")
    ok = np.isfinite(ya) & np.isfinite(fa) & np.isfinite(ra)
    ind = np.ones(ya.shape, dtype=bool)
    if independent is not None:
        ind = np.asarray(independent, dtype=bool).ravel()
        if ind.shape != ya.shape:
            raise StatsInputError("independent must be one flag per row")
    ya, fa, ra, ind = ya[ok], fa[ok], ra[ok], ind[ok]
    if np.any(fa <= 0.0):
        raise StatsInputError("forecast_var must be strictly positive")
    if np.any(ya < 0.0):
        raise StatsInputError("realised_var cannot be negative")
    n = int(ya.shape[0])
    sub = np.flatnonzero(ind)
    out: dict[str, Any] = {"n": n, "n_independent": int(sub.shape[0])}
    if n == 0:
        return out
    ratio = float(ya.sum() / fa.sum())
    out["variance_ratio"] = ratio
    out["volatility_ratio"] = float(np.sqrt(ratio))
    if sub.shape[0]:
        out["variance_ratio_independent"] = float(ya[sub].sum() / fa[sub].sum())
    pos = ya > 0.0
    out["qlike_rows"] = int(pos.sum())
    out["qlike"] = float(np.mean(qlike(ya[pos], fa[pos]))) if pos.any() else float("nan")
    sd = np.sqrt(fa)
    intervals: dict[str, Any] = {}
    for nominal in bands:
        z = float(stats.norm.ppf(0.5 + nominal / 2.0))
        inside = np.abs(ra) <= z * sd
        entry: dict[str, Any] = {
            "nominal": float(nominal),
            "z": z,
            "coverage": float(inside.mean()),
        }
        if sub.shape[0] >= 2:
            t = interval_coverage(ra[sub], -z * sd[sub], z * sd[sub], float(nominal))
            entry.update(
                coverage_independent=float(t.estimate),
                ci_low=float(t.ci_low),
                ci_high=float(t.ci_high),
                kupiec_p=float(t.p_value),
            )
        intervals[f"{nominal:.3g}"] = entry
    out["intervals"] = intervals
    return out


def pit_uniformity_test(pit: ArrayLike, *, bins: int = 10) -> TestResult:
    """Pearson chi-square test that PIT values are uniform on [0, 1].

    Null hypothesis: the PIT values are independent draws from U(0, 1), i.e. the
    predictive distributions are (unconditionally) calibrated. The unit interval is cut
    into ``bins`` equal-width cells; the statistic is ``sum (O_k - E)**2 / E`` with
    ``E = n / bins`` and is referred to chi-square with ``bins - 1`` degrees of freedom
    (no parameters are estimated from the PITs). The p-value is the probability, under the
    null, of a histogram at least this uneven; a small value indicates miscalibration
    (U-shape: forecasts too narrow; hump: too wide; slope: biased).

    ``estimate`` is the largest absolute deviation of a cell's relative frequency from
    ``1 / bins``. No confidence interval is defined for this omnibus test: ``ci_low`` and
    ``ci_high`` are NaN by design.

    Limitations: assumes independent PITs (see module docstring), so use on one-step
    forecasts; a histogram test has no power against miscalibration that leaves the cell
    frequencies unchanged (for example serial dependence in the PITs); requires an
    expected count of at least 5 per cell and raises ``StatsInputError`` otherwise. If the
    forecast parameters were estimated on the same observations being tested, the test is
    conservative; with out-of-sample forecasts this does not arise.
    """
    u = as_1d("pit", pit)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise StatsInputError("pit values must lie in [0, 1]")
    if bins < 2:
        raise StatsInputError("bins must be at least 2")
    n = u.shape[0]
    expected = n / bins
    if expected < 5.0:
        raise StatsInputError(
            f"expected count per bin is {expected:.2f} < 5; use fewer bins or more data"
        )
    cell = np.minimum((u * bins).astype(np.int64), bins - 1)
    observed = np.bincount(cell, minlength=bins).astype(np.float64)
    statistic = float(np.sum((observed - expected) ** 2) / expected)
    dof = bins - 1
    p_value = float(stats.chi2.sf(statistic, dof))
    return TestResult(
        method="PIT uniformity chi-square test",
        estimate=float(np.max(np.abs(observed / n - 1.0 / bins))),
        statistic=statistic,
        p_value=p_value,
        ci_low=float("nan"),
        ci_high=float("nan"),
        confidence=0.95,
        alternative="two-sided",
        n_obs=n,
        details={"bins": float(bins), "dof": float(dof), "expected_per_bin": expected},
    )


def interval_coverage(
    y: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    nominal: float,
    *,
    confidence: float = 0.95,
) -> TestResult:
    """Empirical coverage of prediction intervals with Kupiec's unconditional-coverage test.

    A hit is ``lower <= y <= upper``. ``estimate`` is the hit frequency; ``ci_low`` and
    ``ci_high`` are the Wilson (1927) score interval for the true coverage at level
    ``confidence``.

    Null hypothesis: hits are independent Bernoulli(``nominal``). The statistic is
    Kupiec's (1995) likelihood ratio

        ``LR = -2 [ x log(p) + (n - x) log(1 - p) - x log(c) - (n - x) log(1 - c) ]``

    with ``x`` hits out of ``n``, ``p = nominal`` and ``c = x / n`` (terms with a zero count
    are zero), referred to chi-square(1). The p-value is the probability under the null of
    a coverage at least this far, in likelihood terms, from nominal; the test is two-sided
    (rejects both under- and over-coverage).

    Limitations: unconditional only (clustered misses are not detected: that needs a
    conditional-coverage test); assumes independent hits, so use on one-step forecasts;
    the chi-square reference is asymptotic and the statistic is discrete, so the actual
    size differs from nominal when ``n * min(p, 1 - p)`` is small; power is low for small
    ``n``.
    """
    if not (0.0 < nominal < 1.0):
        raise StatsInputError("nominal coverage must lie strictly between 0 and 1")
    if not (0.0 < confidence < 1.0):
        raise StatsInputError("confidence must lie strictly between 0 and 1")
    ya = as_1d("y", y)
    lo = like("lower", lower, ya)
    hi = like("upper", upper, ya)
    if np.any(lo > hi):
        raise StatsInputError("lower must not exceed upper")
    n = ya.shape[0]
    if n < 2:
        raise StatsInputError("need at least 2 observations")
    hits = float(np.sum((ya >= lo) & (ya <= hi)))
    cover = hits / n
    misses = n - hits
    loglik_null = special.xlogy(hits, nominal) + special.xlog1py(misses, -nominal)
    loglik_alt = special.xlogy(hits, cover) + special.xlog1py(misses, -cover)
    statistic = max(float(-2.0 * (loglik_null - loglik_alt)), 0.0)
    p_value = float(stats.chi2.sf(statistic, 1))
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    denom = 1.0 + z * z / n
    centre = (cover + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(cover * (1.0 - cover) / n + z * z / (4.0 * n * n)) / denom
    return TestResult(
        method="Interval coverage (Wilson interval, Kupiec LR test)",
        estimate=cover,
        statistic=statistic,
        p_value=p_value,
        ci_low=max(float(centre - half), 0.0),
        ci_high=min(float(centre + half), 1.0),
        confidence=confidence,
        alternative="two-sided",
        n_obs=n,
        details={"nominal": nominal, "hits": hits},
    )


@dataclass(frozen=True)
class ReliabilityCurve:
    """Reliability diagram data and Murphy (1973) decomposition of the Brier score.

    Arrays have one entry per **non-empty** bin, in increasing order of probability.
    ``reliability - resolution + uncertainty`` equals ``brier`` exactly when all forecasts
    in a bin are equal; otherwise the gap, ``within_bin``, is the part of the score due to
    forecast variation inside bins: ``brier == reliability - resolution + uncertainty +
    within_bin`` always holds.
    """

    bin_centres: FloatArray
    mean_predicted: FloatArray
    observed_frequency: FloatArray
    counts: NDArray[np.int64]
    reliability: float
    resolution: float
    uncertainty: float
    brier: float
    within_bin: float
    n_obs: int


def reliability_curve(outcome01: ArrayLike, prob: ArrayLike, *, bins: int = 10) -> ReliabilityCurve:
    """Reliability curve for probability forecasts of a binary event.

    Forecasts are grouped into ``bins`` equal-width cells on [0, 1] (a forecast exactly on
    an interior edge falls in the lower cell, as in scikit-learn's ``calibration_curve``).
    For each non-empty cell the curve reports the mean forecast and the observed event
    frequency; a calibrated forecaster has them equal up to sampling noise.

    Murphy decomposition with cell counts ``n_k``, cell mean forecasts ``p_k``, cell event
    frequencies ``o_k`` and base rate ``o``:

    - reliability = ``sum n_k (p_k - o_k)**2 / n`` (lower is better, 0 = calibrated),
    - resolution = ``sum n_k (o_k - o)**2 / n`` (higher is better),
    - uncertainty = ``o (1 - o)`` (a property of the outcomes alone).

    Limitations: cell frequencies from few observations are noisy (check ``counts``); the
    reliability term is biased upwards in finite samples, so a calibrated forecaster shows
    a small positive value; the decomposition depends on the binning.
    """
    oa = as_binary("outcome01", outcome01)
    pa = as_probability("prob", prob, oa)
    if bins < 1:
        raise StatsInputError("bins must be at least 1")
    n = oa.shape[0]
    edges = np.linspace(0.0, 1.0, bins + 1)
    cell = np.searchsorted(edges[1:-1], pa, side="left")
    counts_all = np.bincount(cell, minlength=bins)
    sum_p = np.bincount(cell, weights=pa, minlength=bins)
    sum_o = np.bincount(cell, weights=oa, minlength=bins)
    keep = counts_all > 0
    counts = counts_all[keep].astype(np.int64)
    mean_p = sum_p[keep] / counts
    freq = sum_o[keep] / counts
    base = float(np.mean(oa))
    reliability = float(np.sum(counts * (mean_p - freq) ** 2) / n)
    resolution = float(np.sum(counts * (freq - base) ** 2) / n)
    uncertainty = base * (1.0 - base)
    brier = float(np.mean((pa - oa) ** 2))
    centres = 0.5 * (edges[:-1] + edges[1:])
    return ReliabilityCurve(
        bin_centres=centres[keep],
        mean_predicted=mean_p,
        observed_frequency=freq,
        counts=counts,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        brier=brier,
        within_bin=brier - (reliability - resolution + uncertainty),
        n_obs=n,
    )
