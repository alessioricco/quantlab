"""The registered primary test: one metric, one test, computed the same way on
exploration and on holdout data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.engines.stats import bootstrap, hac, sharpe
from quantlab.engines.stats.power import analytic_mde

FloatArray = NDArray[np.float64]
CONFIDENCE = 0.95
N_BOOT = 2000


@dataclass(frozen=True)
class PrimaryResult:
    """All values annualised, in the units of the primary metric."""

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


def minimum_detectable_effect(se: float, *, alpha: float, power: float) -> float:
    """Smallest true effect the test would detect with the given power at level ``alpha``
    (normal approximation with the HAC standard error; one-sided)."""
    return float(analytic_mde(se, alpha=alpha, power=power, alternative="greater"))


def directional(value: float, alternative: str) -> float:
    """The value in the claimed direction (positive = as claimed)."""
    return value if alternative == "greater" else -value
