# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Calibration diagnostics: hand-computed values and reference implementations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from sklearn.calibration import calibration_curve
from statsmodels.stats.proportion import proportion_confint

from quantlab.engines.forecast.calibration import (
    interval_coverage,
    pit_uniformity_test,
    pit_values_normal,
    reliability_curve,
)
from quantlab.engines.forecast.scoring import brier_score, mean_score
from quantlab.engines.stats.types import StatsInputError


def test_pit_values_normal_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    y, mu = rng.standard_normal(30), rng.standard_normal(30)
    sigma = rng.uniform(0.5, 2.0, 30)
    assert np.allclose(pit_values_normal(y, mu, sigma), stats.norm.cdf(y, mu, sigma))
    assert pit_values_normal(np.array([0.0]), 0.0, 1.0)[0] == pytest.approx(0.5)
    with pytest.raises(StatsInputError):
        pit_values_normal(y, mu, 0.0)


def test_pit_uniformity_hand_computed() -> None:
    # 20 values, 2 bins, expected 10 each; observed 14 and 6:
    # chi2 = (14-10)^2/10 + (6-10)^2/10 = 1.6 + 1.6 = 3.2 with 1 degree of freedom.
    pit = np.concatenate([np.full(14, 0.25), np.full(6, 0.75)])
    res = pit_uniformity_test(pit, bins=2)
    assert res.statistic == pytest.approx(3.2)
    assert res.p_value == pytest.approx(float(stats.chi2.sf(3.2, 1)))
    assert res.details["dof"] == 1.0
    assert res.estimate == pytest.approx(0.2)  # |14/20 - 1/2|
    assert res.n_obs == 20


def test_pit_uniformity_matches_scipy_chisquare_and_handles_endpoints() -> None:
    rng = np.random.default_rng(1)
    pit = rng.beta(1.3, 1.0, 400)
    pit[:2] = (0.0, 1.0)  # endpoints belong to the first and last bins
    res = pit_uniformity_test(pit, bins=8)
    counts, _ = np.histogram(pit, bins=8, range=(0.0, 1.0))
    ref = stats.chisquare(counts)
    assert res.statistic == pytest.approx(float(ref.statistic))
    assert res.p_value == pytest.approx(float(ref.pvalue))


def test_pit_uniformity_errors() -> None:
    with pytest.raises(StatsInputError):
        pit_uniformity_test(np.linspace(0, 1, 40), bins=10)  # expected 4 per bin
    with pytest.raises(StatsInputError):
        pit_uniformity_test(np.array([0.1] * 30 + [1.2] * 30), bins=2)
    with pytest.raises(StatsInputError):
        pit_uniformity_test(np.full(50, 0.5), bins=1)
    with pytest.raises(StatsInputError):
        pit_uniformity_test(np.array([0.5, np.nan] * 30), bins=2)


def test_interval_coverage_hand_computed() -> None:
    # 100 observations, 85 inside [-1, 1]; nominal 0.9.
    y = np.concatenate([np.zeros(85), np.full(15, 2.0)])
    res = interval_coverage(y, -1.0, 1.0, 0.9)
    assert res.estimate == pytest.approx(0.85)
    # Kupiec: LR = -2 * [85 ln(0.9/0.85) + 15 ln(0.1/0.15)]
    #            = -2 * [85 * 0.0571584 + 15 * (-0.4054651)] = -2 * (4.858466 - 6.081977) = 2.447
    lr = -2.0 * (85 * np.log(0.9 / 0.85) + 15 * np.log(0.1 / 0.15))
    assert lr == pytest.approx(2.447, abs=1e-3)
    assert res.statistic == pytest.approx(lr)
    assert res.p_value == pytest.approx(float(stats.chi2.sf(lr, 1)))
    lo, hi = proportion_confint(85, 100, alpha=0.05, method="wilson")
    assert res.ci_low == pytest.approx(lo)
    assert res.ci_high == pytest.approx(hi)
    assert res.details["hits"] == 85.0
    # the same LR from the binomial likelihoods
    ll = stats.binom.logpmf(85, 100, 0.9) - stats.binom.logpmf(85, 100, 0.85)
    assert res.statistic == pytest.approx(-2.0 * ll)


def test_interval_coverage_boundaries_count_and_extremes_are_finite() -> None:
    y = np.array([0.0, 1.0, 2.0, 3.0])
    res = interval_coverage(y, 1.0, 2.0, 0.5)  # 1.0 and 2.0 are inside (closed interval)
    assert res.estimate == pytest.approx(0.5)
    assert res.statistic == pytest.approx(0.0)
    assert res.p_value == pytest.approx(1.0)
    # all hits: LR = -2 n ln(p) = -2 * 50 * ln(0.9)
    res_all = interval_coverage(np.zeros(50), -1.0, 1.0, 0.9)
    assert res_all.statistic == pytest.approx(-100 * np.log(0.9))
    assert res_all.ci_high == pytest.approx(1.0)
    assert 0.0 < res_all.ci_low < 1.0
    # no hits: LR = -2 n ln(1 - p)
    res_none = interval_coverage(np.full(50, 5.0), -1.0, 1.0, 0.9)
    assert res_none.statistic == pytest.approx(-100 * np.log(0.1))
    assert res_none.p_value < 1e-10


def test_interval_coverage_errors() -> None:
    y = np.zeros(10)
    with pytest.raises(StatsInputError):
        interval_coverage(y, -1.0, 1.0, 1.0)
    with pytest.raises(StatsInputError):
        interval_coverage(y, 1.0, -1.0, 0.9)
    with pytest.raises(StatsInputError):
        interval_coverage(y, np.zeros(9), np.ones(9), 0.9)
    with pytest.raises(StatsInputError):
        interval_coverage(np.zeros(1), -1.0, 1.0, 0.9)
    with pytest.raises(StatsInputError):
        interval_coverage(y, -1.0, 1.0, 0.9, confidence=1.0)


def test_reliability_curve_hand_computed_murphy_decomposition() -> None:
    # Forecast 0.2 five times with one event; forecast 0.8 five times with three events.
    prob = np.array([0.2] * 5 + [0.8] * 5)
    out = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0], dtype=float)
    rc = reliability_curve(out, prob, bins=5)
    assert np.allclose(rc.mean_predicted, [0.2, 0.8])
    assert np.allclose(rc.observed_frequency, [0.2, 0.6])
    assert rc.counts.tolist() == [5, 5]
    assert np.allclose(rc.bin_centres, [0.1, 0.7])  # 0.2 on an edge falls in the lower bin
    # base rate 4/10.
    # reliability = [5 * (0.2-0.2)^2 + 5 * (0.8-0.6)^2] / 10 = 0.02
    # resolution  = [5 * (0.2-0.4)^2 + 5 * (0.6-0.4)^2] / 10 = 0.04
    # uncertainty = 0.4 * 0.6 = 0.24;  Brier = 0.02 - 0.04 + 0.24 = 0.22
    assert rc.reliability == pytest.approx(0.02)
    assert rc.resolution == pytest.approx(0.04)
    assert rc.uncertainty == pytest.approx(0.24)
    assert rc.brier == pytest.approx(0.22)
    assert rc.brier == pytest.approx(mean_score(brier_score(out, prob)))
    assert rc.within_bin == pytest.approx(0.0, abs=1e-15)
    assert rc.n_obs == 10


def test_reliability_curve_matches_sklearn_and_identity_holds() -> None:
    rng = np.random.default_rng(2)
    prob = rng.beta(2.0, 2.0, 3000)
    prob[:3] = (0.0, 1.0, 0.3)
    out = (rng.random(3000) < prob**1.3).astype(float)
    rc = reliability_curve(out, prob, bins=10)
    frac_pos, mean_pred = calibration_curve(out, prob, n_bins=10, strategy="uniform")
    assert np.allclose(rc.observed_frequency, frac_pos)
    assert np.allclose(rc.mean_predicted, mean_pred)
    assert int(rc.counts.sum()) == 3000
    assert rc.brier == pytest.approx(
        rc.reliability - rc.resolution + rc.uncertainty + rc.within_bin, abs=1e-14
    )
    assert abs(rc.within_bin) < 0.01  # small with ten bins


def test_reliability_calibrated_vs_miscalibrated() -> None:
    rng = np.random.default_rng(3)
    p_true = rng.uniform(0.0, 1.0, 50_000)
    out = (rng.random(50_000) < p_true).astype(float)
    good = reliability_curve(out, p_true)
    overconfident = reliability_curve(out, np.clip(0.5 + 1.6 * (p_true - 0.5), 0, 1))
    assert good.reliability < 0.0005
    assert overconfident.reliability > 10 * good.reliability
    assert np.max(np.abs(good.mean_predicted - good.observed_frequency)) < 0.03
    # empty bins are dropped
    sparse = reliability_curve(out, np.where(p_true > 0.5, 0.95, 0.05))
    assert sparse.counts.shape == (2,)


def test_reliability_errors() -> None:
    with pytest.raises(StatsInputError):
        reliability_curve(np.array([0.0, 1.0]), np.array([0.5]))
    with pytest.raises(StatsInputError):
        reliability_curve(np.array([0.0, 0.5]), np.array([0.5, 0.5]))
    with pytest.raises(StatsInputError):
        reliability_curve(np.array([0.0, 1.0]), np.array([0.5, 1.1]))
    with pytest.raises(StatsInputError):
        reliability_curve(np.array([0.0, 1.0]), np.array([0.5, 0.5]), bins=0)


# ------------------------------------------------------------ PIT of quantile forecasts


def test_pit_of_quantile_forecasts_by_hand_and_calibration() -> None:
    from scipy.stats import norm

    from quantlab.engines.forecast.calibration import pit_uniformity_test, pit_values_quantiles

    levels = np.array([0.1, 0.5, 0.9])
    q = np.array([[-1.0, 0.0, 1.0]] * 5)
    y = np.array([-2.0, -0.5, 0.0, 0.5, 3.0])
    # Below the lowest: half the 10% tail; between: linear; above: 1 - half the tail.
    np.testing.assert_allclose(pit_values_quantiles(y, q, levels), [0.05, 0.3, 0.5, 0.7, 0.95])
    # Correct normal quantiles at 5% steps: PIT uniform (test size near nominal);
    # quantiles half as wide: U-shaped, rejected.
    lv = np.arange(1, 20) / 20.0
    rng = np.random.default_rng(3)
    p_ok, p_narrow = [], []
    for _ in range(200):
        yy = rng.standard_normal(500)
        true_q = np.tile(norm.ppf(lv), (500, 1))
        p_ok.append(pit_uniformity_test(pit_values_quantiles(yy, true_q, lv)).p_value)
        p_narrow.append(pit_uniformity_test(pit_values_quantiles(yy, 0.5 * true_q, lv)).p_value)
    assert abs(np.mean(np.array(p_ok) < 0.05) - 0.05) < 0.04
    assert np.mean(np.array(p_narrow) < 0.05) > 0.99


# ------------------------------------------------------------- track record of quantiles


def test_quantile_track_record_by_hand() -> None:
    from quantlab.engines.forecast.calibration import quantile_track_record

    levels = [0.05, 0.1, 0.5, 0.9, 0.95]
    q = np.tile([-2.0, -1.0, 0.0, 1.0, 2.0], (6, 1))
    y = np.array([-3.0, -1.5, -0.5, 0.5, 1.5, np.nan])  # last row: no outcome, dropped
    r = quantile_track_record(y, q, levels, step=2)
    assert (r["n"], r["n_independent"], r["step"]) == (5, 3, 2)
    assert r["hit_rate"] == {"0.05": 0.2, "0.1": 0.4, "0.5": 0.6, "0.9": 0.8, "0.95": 1.0}
    assert r["below_lowest"] == pytest.approx(0.2)
    assert r["above_highest"] == 0.0
    # independent rows 0, 2, 4: y = -3, -0.5, 1.5
    assert (r["below_lowest_independent"], r["above_highest_independent"]) == (1, 0)
    assert set(r["intervals"]) == {"0.9", "0.8"}
    assert r["intervals"]["0.8"]["coverage"] == pytest.approx(0.4)  # -0.5, 0.5
    assert r["intervals"]["0.9"]["coverage"] == pytest.approx(0.8)  # all but -3
    assert r["intervals"]["0.8"]["coverage_independent"] == pytest.approx(1 / 3)
    assert r["intervals"]["0.8"]["ci_low"] < 1 / 3 < r["intervals"]["0.8"]["ci_high"]
    with pytest.raises(StatsInputError):
        quantile_track_record(y, q, levels, step=0)
    assert quantile_track_record([], np.empty((0, 5)), levels)["n"] == 0


def test_quantile_track_record_with_an_explicit_independent_set() -> None:
    from quantlab.engines.forecast.calibration import quantile_track_record

    levels = [0.1, 0.5, 0.9]
    q = np.tile([-1.0, 0.0, 1.0], (4, 1))
    y = np.array([2.0, 0.0, np.nan, -2.0])
    r = quantile_track_record(y, q, levels, independent=[True, False, True, True])
    # Row 2 has no outcome and is dropped with its flag: independent rows are 0 and 3.
    assert (r["n"], r["n_independent"]) == (3, 2)
    assert (r["above_highest_independent"], r["below_lowest_independent"]) == (1, 1)
    with pytest.raises(StatsInputError, match="one flag per row"):
        quantile_track_record(y, q, levels, independent=[True])


# --------------------------------------------------------------- volatility track record


def test_volatility_track_record_by_hand() -> None:
    from quantlab.engines.forecast.calibration import volatility_track_record

    # Two forecasts of variance 0.02; realised 0.04 and 0.01; h-bar returns +10% and -30%.
    rec = volatility_track_record([0.04, 0.01], [0.02, 0.02], [0.10, -0.30])
    assert rec["n"] == 2
    assert rec["n_independent"] == 2
    assert rec["variance_ratio"] == pytest.approx(0.05 / 0.04)  # sum realised / sum forecast
    assert rec["volatility_ratio"] == pytest.approx((0.05 / 0.04) ** 0.5)
    # QLIKE y/h - log(y/h) - 1: (2 - ln 2 - 1 + 0.5 - ln 0.5 - 1) / 2 = 0.25
    assert rec["qlike"] == pytest.approx(0.25)
    one_sd = rec["intervals"]["0.683"]
    assert one_sd["nominal"] == pytest.approx(0.682689, abs=1e-6)  # +/- one standard deviation
    assert one_sd["coverage"] == 0.5  # |0.10| <= sqrt(0.02) = 0.141; |0.30| is not
    ninety = rec["intervals"]["0.9"]
    assert ninety["coverage"] == 0.5  # 1.645 * 0.141 = 0.233
    assert "coverage_independent" in ninety


def test_volatility_track_record_uses_the_independent_subset_for_tests() -> None:
    from quantlab.engines.forecast.calibration import volatility_track_record

    y = [0.04, 0.01, 0.02, 0.02]
    f = [0.02] * 4
    r = [0.10, -0.30, 0.0, 0.05]
    rec = volatility_track_record(y, f, r, independent=[True, False, True, True])
    assert rec["n"] == 4
    assert rec["n_independent"] == 3
    assert rec["variance_ratio_independent"] == pytest.approx((0.04 + 0.02 + 0.02) / 0.06)
    assert rec["intervals"]["0.683"]["coverage_independent"] == pytest.approx(1.0)
    # A zero realised variance has no QLIKE (log 0): that row is left out and counted.
    rec0 = volatility_track_record([0.0, 0.02], [0.02, 0.02], [0.0, 0.1])
    assert rec0["qlike_rows"] == 1
    assert rec0["qlike"] == pytest.approx(0.0)


def test_volatility_track_record_refuses_bad_input() -> None:
    from quantlab.engines.forecast.calibration import volatility_track_record

    with pytest.raises(StatsInputError, match="same length"):
        volatility_track_record([0.01], [0.01, 0.02], [0.1])
    with pytest.raises(StatsInputError, match="strictly positive"):
        volatility_track_record([0.01], [0.0], [0.1])
    rec = volatility_track_record([float("nan")], [0.01], [0.1])  # not matured: dropped
    assert rec == {"n": 0, "n_independent": 0}
