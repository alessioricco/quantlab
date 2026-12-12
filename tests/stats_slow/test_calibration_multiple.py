# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Multiple-testing behaviour: data snooping, family-wise and false-discovery control (slow)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps
from stats_sim import ar1, assert_rate, tolerance

from quantlab.engines.stats import multiple as mt
from quantlab.engines.stats import sharpe

ALPHA = 0.05


def test_best_of_many_noise_strategies_fools_the_naive_test_but_not_the_adjusted_ones() -> None:
    # K = 50 independent strategies with zero true Sharpe ratio, T = 250 periods. Pick
    # the best by in-sample Sharpe ratio, as a researcher would.
    n_rep, t, k, n_boot = 1000, 250, 50, 199
    rng = np.random.default_rng(401)
    naive = dsr = rc = spa = spa_upper = bonf = holm_any = 0
    for i in range(n_rep):
        x = rng.standard_normal((t, k))
        srs = x.mean(axis=0) / x.std(axis=0, ddof=1)
        best = x[:, int(np.argmax(srs))]
        p_all = np.array([sharpe.sharpe_test(x[:, j]).p_value for j in range(k)])
        naive += p_all.min() < ALPHA  # the best strategy's own one-sided test
        bonf += mt.bonferroni(p_all).min() < ALPHA
        holm_any += mt.holm(p_all).min() < ALPHA
        dsr += sharpe.deflated_sharpe_from_trials(best, srs) > 1 - ALPHA
        rc += mt.reality_check(x, n_boot=n_boot, seed=4_010_000 + i).p_value < ALPHA
        res = mt.spa_test(x, n_boot=n_boot, seed=4_010_000 + i)
        spa += res.p_consistent < ALPHA
        spa_upper += res.p_upper < ALPHA
    # Unadjusted: P(at least one of 50 independent 5% tests rejects) = 1 - 0.95^50 = 92%.
    assert_rate(naive / n_rep, 1 - 0.95**k, n_rep, "naive test on the best strategy")
    # Adjusted: at most the nominal rate (plus Monte-Carlo tolerance).
    limit = ALPHA + tolerance(ALPHA, n_rep)
    assert bonf / n_rep <= limit
    assert holm_any / n_rep <= limit
    assert dsr / n_rep <= limit
    assert rc / n_rep <= limit
    assert spa / n_rep <= limit
    assert spa_upper / n_rep <= spa / n_rep
    # All means are exactly zero (the least favourable null), so the bootstrap tests
    # should be close to the nominal level, not merely below it.
    assert_rate(rc / n_rep, ALPHA, n_rep, "reality check size")
    assert_rate(spa / n_rep, ALPHA, n_rep, "SPA size")
    # Bonferroni over independent tests: 1 - (1 - 0.05/50)^50 = 4.9%.
    assert_rate(bonf / n_rep, 1 - (1 - ALPHA / k) ** k, n_rep, "Bonferroni family-wise error")


def test_one_real_strategy_among_noise_is_still_detected() -> None:
    # 49 noise strategies and one with a per-period Sharpe ratio of 0.3 (t-statistic
    # about 4.7 on 250 periods; 4.8 annualised on daily data, deliberately strong).
    n_rep, t, k, n_boot = 300, 250, 50, 199
    rng = np.random.default_rng(402)
    rc = spa = dsr = bonf = picked = 0
    for i in range(n_rep):
        x = rng.standard_normal((t, k))
        x[:, 7] += 0.3
        srs = x.mean(axis=0) / x.std(axis=0, ddof=1)
        best = int(np.argmax(srs))
        picked += best == 7
        p_all = np.array([sharpe.sharpe_test(x[:, j]).p_value for j in range(k)])
        bonf += mt.bonferroni(p_all)[7] < ALPHA
        dsr += sharpe.deflated_sharpe_from_trials(x[:, best], srs) > 1 - ALPHA
        rc += mt.reality_check(x, n_boot=n_boot, seed=4_020_000 + i).p_value < ALPHA
        spa += mt.spa_test(x, n_boot=n_boot, seed=4_020_000 + i).p_consistent < ALPHA
    assert picked / n_rep > 0.95
    assert rc / n_rep > 0.8
    assert spa / n_rep > 0.8
    assert bonf / n_rep > 0.8
    # The deflated Sharpe ratio is conservative, and the real strategy inflates the
    # cross-trial dispersion it is deflated by. Predicted power: trial Sharpe variance
    # = 1/250 + 0.3^2 * 49 / 50^2 = 0.00576 (std 0.076); SR_0 = 0.076 * 2.28 = 0.173;
    # DSR > 0.95 needs SR_hat > 0.173 + 1.645 * 1.02 / sqrt(249) = 0.279, and
    # SR_hat ~ N(0.3, 0.065^2), so power = Phi((0.3 - 0.279) / 0.065) = 0.63.
    assert_rate(dsr / n_rep, 0.63, n_rep, "deflated Sharpe power")


def test_spa_keeps_power_when_poor_noisy_strategies_are_added_and_reality_check_loses_it() -> None:
    # Hansen's (2005) motivation: one good strategy (Sharpe 0.2 per period, t = 3.2 on
    # 250 periods) plus 30 poor, very volatile ones (mean -1, standard deviation 5, so
    # t = -3.2, well below the recentring threshold -sqrt(2 log log 250) = -1.85).
    # Reality check: its bootstrap maximum is driven by the volatile strategies, of order
    # 5 * 2 = 10 against a statistic of 3.2, so it almost never rejects. SPA: studentised,
    # and a poor strategy is recentred only if its t-statistic lands above -1.85
    # (probability Phi(-1.31) = 10%, about 3 of the 30), so the critical value is that of
    # the maximum of about 4 statistics, roughly 2.3, and power is about
    # Phi(3.16 - 2.3) = 0.8. The assertion leaves room for that rough calculation.
    n_rep, t, n_boot = 300, 250, 199
    rng = np.random.default_rng(403)
    rc = spa = 0
    for i in range(n_rep):
        x = np.column_stack(
            [rng.standard_normal(t) + 0.2, 5.0 * rng.standard_normal((t, 30)) - 1.0]
        )
        rc += mt.reality_check(x, n_boot=n_boot, seed=4_030_000 + i).p_value < ALPHA
        spa += mt.spa_test(x, n_boot=n_boot, seed=4_030_000 + i).p_consistent < ALPHA
    assert spa / n_rep > 0.65
    assert rc / n_rep < 0.05


def test_spa_resample_studentisation_is_better_calibrated_under_serial_dependence() -> None:
    # Least favourable null (all means zero), 10 AR(1) strategies with phi = 0.5 and
    # unequal variances, T = 200. Holding omega at its full-sample value (Hansen's
    # original) ignores the noise in omega and over-rejects; recomputing it in each
    # resample (the default) rejects less often on the same data and resamples. Neither
    # is exact under dependence (module docstring), so only the ordering and the failure
    # of the full-sample variant are asserted.
    n_rep, t, k, n_boot = 400, 200, 10, 199
    rng = np.random.default_rng(404)
    scale = np.linspace(0.5, 3.0, k)
    full = resample = 0
    for i in range(n_rep):
        x = (ar1((k, t), 0.5, rng) * scale[:, None]).T
        full += (
            mt.spa_test(x, n_boot=n_boot, studentize="full_sample", seed=4_040_000 + i).p_consistent
            < ALPHA
        )
        resample += (
            mt.spa_test(x, n_boot=n_boot, studentize="resample", seed=4_040_000 + i).p_consistent
            < ALPHA
        )
    assert full / n_rep > ALPHA + tolerance(ALPHA, n_rep)
    assert resample / n_rep < full / n_rep - 0.02


def _false_discovery_proportions(
    adjust, z: np.ndarray, is_null: np.ndarray, q: float
) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[no-untyped-def]
    fdp = np.empty(z.shape[0])
    any_false = np.empty(z.shape[0], dtype=bool)
    for i, row in enumerate(z):
        reject = adjust(sps.norm.sf(row)) <= q
        false = int(np.sum(reject & is_null))
        fdp[i] = false / max(1, int(reject.sum()))
        any_false[i] = false > 0
    return fdp, any_false


def test_fdr_and_fwer_control_under_independence() -> None:
    # m = 200 one-sided z-tests, 160 true nulls, 40 alternatives with mean 3;
    # independent. Benjamini-Hochberg at q = 0.10 controls FDR at exactly
    # q * m0 / m = 0.08 for independent continuous p-values (their main theorem, with
    # equality shown by Benjamini and Yekutieli 2001). The standard error of the mean
    # false-discovery proportion is estimated from the simulation.
    n_rep, m, m0, q = 2000, 200, 160, 0.10
    rng = np.random.default_rng(405)
    is_null = np.arange(m) < m0
    z = rng.standard_normal((n_rep, m)) + np.where(is_null, 0.0, 3.0)

    fdp_bh, _ = _false_discovery_proportions(mt.benjamini_hochberg, z, is_null, q)
    se = float(fdp_bh.std(ddof=1)) / math.sqrt(n_rep)
    assert abs(float(fdp_bh.mean()) - q * m0 / m) <= 4 * se
    assert float(fdp_bh.mean()) <= q

    fdp_by, _ = _false_discovery_proportions(mt.benjamini_yekutieli, z, is_null, q)
    assert float(fdp_by.mean()) <= float(fdp_bh.mean())

    # Unadjusted testing at 10% has a far larger share of false discoveries:
    # expected false = 16, expected true = 40 * Phi(3 - 1.28) = 38.3 -> about 29%.
    fdp_raw, any_raw = _false_discovery_proportions(lambda p: p, z, is_null, q)
    assert float(fdp_raw.mean()) > 0.25
    assert float(any_raw.mean()) > 0.99

    # Holm and Bonferroni control the probability of any false rejection.
    for adjust in (mt.holm, mt.bonferroni):
        _, any_false = _false_discovery_proportions(adjust, z, is_null, q)
        assert float(any_false.mean()) <= q + tolerance(q, n_rep)


def test_benjamini_yekutieli_controls_fdr_under_dependence() -> None:
    # Equicorrelated test statistics (rho = 0.5): a common factor moves all of them.
    n_rep, m, m0, q = 2000, 200, 160, 0.10
    rng = np.random.default_rng(406)
    is_null = np.arange(m) < m0
    common = rng.standard_normal((n_rep, 1))
    z = math.sqrt(0.5) * common + math.sqrt(0.5) * rng.standard_normal((n_rep, m))
    z = z + np.where(is_null, 0.0, 3.0)
    fdp_by, _ = _false_discovery_proportions(mt.benjamini_yekutieli, z, is_null, q)
    se = float(fdp_by.std(ddof=1)) / math.sqrt(n_rep)
    assert float(fdp_by.mean()) <= q * m0 / m + 4 * se
    # Positive equicorrelation is positive regression dependence, under which BH is
    # also valid (Benjamini and Yekutieli 2001).
    fdp_bh, _ = _false_discovery_proportions(mt.benjamini_hochberg, z, is_null, q)
    se_bh = float(fdp_bh.std(ddof=1)) / math.sqrt(n_rep)
    assert float(fdp_bh.mean()) <= q * m0 / m + 4 * se_bh
