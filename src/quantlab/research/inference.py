# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The registered primary test: one metric, one test, computed the same way on
exploration and on holdout data.

Forecast hypotheses (``forecast_skill``)
----------------------------------------
Inputs are the per-period cross-sectional mean losses of the candidate model and of the
benchmark on the registered score, as the forecast driver computes them, restricted to
the periods where both are defined. With ``d_t = loss_benchmark_t - loss_model_t``:

* **Estimate.** ``skill = 1 - mean(loss_model) / mean(loss_benchmark)``, which equals
  ``mean(d) / mean(loss_benchmark)``.
* **Test** (the p-value), on the loss differential, one-sided "the model is better"
  (``E[d] > 0``): either ``diebold_mariano`` (Diebold and Mariano 1995 with the
  Harvey-Leybourne-Newbold 1997 correction, ``horizon`` from the spec; implemented and
  cited in ``quantlab.engines.stats.forecast_tests``) or ``stationary_bootstrap`` (the
  studentised stationary bootstrap of the mean of ``d``, Politis and Romano 1994, in
  ``quantlab.engines.stats.bootstrap``).
* **Confidence interval**, of the skill itself: the equal-tailed percentile interval of
  the stationary-bootstrap distribution of the ratio statistic, resampling the pair
  (model loss, benchmark loss) jointly so that their dependence is preserved
  (``bootstrap.bootstrap_statistic`` on a ``[T, 2]`` input). The percentile interval is
  used because it respects the range of a ratio (skill <= 1) and needs no standard
  error for the ratio; it is first-order accurate only (Hall 1992).
* **The two can disagree at the margin.** The p-value comes from the registered test of
  the differential and the interval from the ratio bootstrap. They are different
  procedures answering nearly the same question, so a p-value just below the
  significance level can sit beside an interval that just includes zero, or the
  reverse. The verdict rules use the registered test; the interval is descriptive (and
  is the "exploration confidence interval" of the weak-confirmation rule).
* **Block length.** Both bootstraps use the automatic expected block length for the
  differential, raised to at least twice the horizon when the horizon exceeds one:
  overlapping h-bar targets make the losses MA(h-1) by construction.
* **Standard error for the minimum detectable effect.** The Newey-West standard error of
  ``mean(d)`` (lags: the automatic rule, at least ``horizon - 1``) divided by the
  benchmark's mean loss, i.e. converted to skill units treating the denominator as
  fixed. This ignores the sampling error of the benchmark's mean loss, which is second
  order when the skill is small.

Strategy metric ``net_sharpe_difference``
-----------------------------------------
The annualised Sharpe ratio of the strategy minus the baseline's, tested with the
Ledoit and Wolf (2008) HAC delta-method test on the paired net returns
(``engines.stats.sharpe.sharpe_difference_test``; see its module for the kernel and the
small-sample caveats). Estimate, interval and standard error are the per-period figures
times ``sqrt(periods_per_year)``; the p-value is unchanged by that scaling. ADR 0013.

Squared-error loss of a variance forecast needs eight finite moments of returns for any
of this to hold; registration refuses that combination (see ``domain.hypothesis``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.engines.stats import bootstrap, hac, sharpe
from quantlab.engines.stats.forecast_tests import diebold_mariano
from quantlab.engines.stats.power import analytic_mde
from quantlab.engines.stats.types import StatsInputError

FloatArray = NDArray[np.float64]
CONFIDENCE = 0.95
N_BOOT = 2000


@dataclass(frozen=True)
class PrimaryResult:
    """All values in the units of the primary metric: annualised for strategy metrics,
    skill (a dimensionless share of the benchmark's mean loss) for ``forecast_skill``."""

    method: str
    estimate: float
    ci_low: float
    ci_high: float
    statistic: float
    p_value: float
    se: float  # standard error used for the minimum-detectable-effect estimate
    n_obs: int


def point_estimate(
    spec: HypothesisSpec, strat: FloatArray, base: FloatArray | None, ppy: float
) -> float:
    """The primary metric alone (used for subperiods and robustness variants)."""
    if spec.primary_metric == "net_sharpe":
        sd = float(strat.std(ddof=1))
        return float(strat.mean() / sd * np.sqrt(ppy)) if sd > 0 else 0.0
    assert base is not None
    if spec.primary_metric == "net_sharpe_difference":
        # Divisor T, as in the Ledoit-Wolf test, so the estimate matches the test's.
        sa, sb = float(strat.std(ddof=0)), float(base.std(ddof=0))
        if sa <= 0 or sb <= 0:
            return 0.0
        return float((strat.mean() / sa - base.mean() / sb) * np.sqrt(ppy))
    if spec.primary_metric == "net_mean_excess_return":
        return float((strat - base).mean() * ppy)
    x = np.column_stack([np.ones_like(base), base])
    return float(np.linalg.lstsq(x, strat, rcond=None)[0][0] * ppy)


def primary_test(
    spec: HypothesisSpec, strat: FloatArray, base: FloatArray | None, ppy: float, *, seed: int
) -> PrimaryResult:
    """Run the registered test. The null is "no effect in the claimed direction" (effect
    <= 0 for ``alternative='greater'``); the minimum effect is applied to the point
    estimate separately by the verdict rules."""
    alt = spec.alternative
    n = int(strat.size)
    if spec.primary_metric == "net_sharpe":
        r = bootstrap.sharpe_ci(
            strat, periods_per_year=ppy, n_boot=N_BOOT, confidence=CONFIDENCE, seed=seed
        )
        est, lo, hi, stat = r.estimate, r.ci_low, r.ci_high, r.statistic
        p = r.p_value if alt == "greater" else 1.0 - r.p_value
        se = sharpe.sharpe_se(strat, method="opdyke") * np.sqrt(ppy)
        return PrimaryResult(r.method, est, lo, hi, stat, float(p), float(se), n)
    assert base is not None
    if spec.primary_metric == "net_sharpe_difference":
        r = sharpe.sharpe_difference_test(strat, base, alternative=alt, confidence=CONFIDENCE)
        root = float(np.sqrt(ppy))
        return PrimaryResult(
            r.method,
            r.estimate * root,
            r.ci_low * root,
            r.ci_high * root,
            r.statistic,
            r.p_value,
            float(r.details["se"]) * root,
            n,
        )
    if spec.primary_metric == "net_mean_excess_return":
        d = strat - base
        if spec.test == "stationary_bootstrap":
            r = bootstrap.mean_test(
                d, null=0.0, alternative=alt, n_boot=N_BOOT, confidence=CONFIDENCE, seed=seed
            )
        else:
            r = hac.mean_test(d, null=0.0, alternative=alt, confidence=CONFIDENCE)
        se = float(np.sqrt(hac.long_run_variance(d) / n)) * ppy
        return PrimaryResult(
            r.method,
            r.estimate * ppy,
            r.ci_low * ppy,
            r.ci_high * ppy,
            r.statistic,
            r.p_value,
            se,
            n,
        )
    ols = hac.hac_ols(strat, base)
    alpha, se_a = float(ols.params[0]), float(ols.se[0])
    t = alpha / se_a
    z = float(norm.ppf(0.5 + CONFIDENCE / 2.0))
    return PrimaryResult(
        "hac_ols_alpha",
        alpha * ppy,
        (alpha - z * se_a) * ppy,
        (alpha + z * se_a) * ppy,
        t,
        hac.normal_p_value(t, alt),
        se_a * ppy,
        n,
    )


def paired_losses(
    model_loss: FloatArray, benchmark_loss: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """The two per-period loss series on the periods where both are defined."""
    a = np.asarray(model_loss, dtype=np.float64)
    b = np.asarray(benchmark_loss, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise StatsInputError("the model and benchmark loss series must be 1-D and equally long")
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def forecast_skill(model_loss: FloatArray, benchmark_loss: FloatArray) -> float:
    """``1 - mean(model loss) / mean(benchmark loss)``; positive = the model is better."""
    bench = float(np.mean(benchmark_loss)) if benchmark_loss.size else float("nan")
    if not (np.isfinite(bench) and bench > 0.0):
        raise StatsInputError(
            "the benchmark's mean loss is not positive, so relative skill is undefined"
        )
    return 1.0 - float(np.mean(model_loss)) / bench


def forecast_block(differential: FloatArray, horizon: int) -> float:
    """Expected block length for bootstrapping per-period losses: the automatic length
    for the differential, at least ``2 * horizon`` when the horizon exceeds one."""
    block = bootstrap.resolve_block(differential, None)
    if horizon > 1:
        block = max(block, 2.0 * horizon)
    return float(min(block, differential.size))


def forecast_loss_se(series: FloatArray, horizon: int) -> float:
    """Newey-West standard error of the mean of a per-period loss series (or loss
    differential), with at least ``horizon - 1`` lags."""
    n = int(series.size)
    lags = min(n - 1, max(hac.auto_lags(n), horizon - 1))
    return float(np.sqrt(hac.long_run_variance(series, lags) / n))


def _skill_of_rows(pair: FloatArray) -> float:
    bench = float(pair[:, 1].mean())
    return 1.0 - float(pair[:, 0].mean()) / bench if bench > 0.0 else float("nan")


def forecast_primary_test(
    spec: HypothesisSpec,
    model_loss: FloatArray,
    benchmark_loss: FloatArray,
    horizon: int,
    *,
    seed: int,
) -> PrimaryResult:
    """The registered test of a forecast hypothesis (see the module docstring). Inputs
    are already paired (:func:`paired_losses`). The null is "the model's expected loss is
    not lower than the benchmark's"."""
    n = int(model_loss.size)
    estimate = forecast_skill(model_loss, benchmark_loss)
    d = benchmark_loss - model_loss
    block = forecast_block(d, horizon)
    if spec.test == "diebold_mariano":
        r = diebold_mariano(
            benchmark_loss,
            model_loss,
            horizon=horizon,
            alternative="greater",
            confidence=CONFIDENCE,
        )
        method = "diebold_mariano_hln"
    else:
        r = bootstrap.mean_test(
            d,
            null=0.0,
            alternative="greater",
            n_boot=N_BOOT,
            block=block,
            confidence=CONFIDENCE,
            seed=seed,
        )
        method = r.method
    _, draws = bootstrap.bootstrap_statistic(
        np.column_stack([model_loss, benchmark_loss]),
        _skill_of_rows,
        n_boot=N_BOOT,
        block=block,
        seed=seed,
    )
    tail = (1.0 - CONFIDENCE) / 2.0
    lo, hi = (float(q) for q in np.quantile(draws, [tail, 1.0 - tail]))
    se = forecast_loss_se(d, horizon) / float(benchmark_loss.mean())
    return PrimaryResult(method, estimate, lo, hi, float(r.statistic), float(r.p_value), se, n)


def minimum_detectable_effect(se: float, *, alpha: float, power: float) -> float:
    """Smallest true effect the test would detect with the given power at level ``alpha``
    (normal approximation with the HAC standard error; one-sided)."""
    return float(analytic_mde(se, alpha=alpha, power=power, alternative="greater"))


def directional(value: float, alternative: str) -> float:
    """The value in the claimed direction (positive = as claimed)."""
    return value if alternative == "greater" else -value
