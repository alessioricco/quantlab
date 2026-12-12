# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Monte Carlo standard errors and the common simulation result."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quantlab.domain.errors import SpecError
from quantlab.engines.simulate import result as rs


def test_mean_se_matches_brute_force_repetition() -> None:
    # 4000 independent experiments of n = 200 exponential draws. The reported standard
    # error of each experiment's mean must agree with the standard deviation of the
    # 4000 means, which is 1/sqrt(200) = 0.0707 exactly for a unit exponential.
    x = np.random.default_rng(11).exponential(1.0, size=(4000, 200))
    brute = x.mean(axis=1).std(ddof=1)
    reported = np.mean([rs.mean_se(row) for row in x])
    assert brute == pytest.approx(1 / math.sqrt(200), rel=0.04)  # sd of an sd: ~1.1%
    assert reported == pytest.approx(brute, rel=0.04)


@pytest.mark.parametrize("q", [0.05, 0.25, 0.5, 0.95])
def test_quantile_se_matches_brute_force_repetition(q: float) -> None:
    # 3000 experiments of n = 400 normal draws. Asymptotic truth for the sd of the sample
    # q-quantile is sqrt(q(1-q)/n) / pdf(quantile). The order-statistic estimate from a
    # single experiment is noisy, so its average over experiments is compared with the
    # brute-force standard deviation of the 3000 sample quantiles (tolerance 6%).
    from scipy import stats as sps

    x = np.random.default_rng(12).standard_normal((3000, 400))
    brute = np.quantile(x, q, axis=1).std(ddof=1)
    theory = math.sqrt(q * (1 - q) / 400) / sps.norm.pdf(sps.norm.ppf(q))
    reported = np.mean([rs.quantile_se(row, q) for row in x])
    assert brute == pytest.approx(theory, rel=0.06)
    assert reported == pytest.approx(brute, rel=0.06)


def test_proportion_se_matches_brute_force_repetition() -> None:
    # 5000 experiments of n = 300 Bernoulli(0.2): sd of the proportion is
    # sqrt(0.2 * 0.8 / 300) = 0.02309.
    hits = np.random.default_rng(13).random((5000, 300)) < 0.2
    assert rs.proportion_se(0.2, 300) == pytest.approx(0.0230940, abs=1e-6)
    assert hits.mean(axis=1).std(ddof=1) == pytest.approx(rs.proportion_se(0.2, 300), rel=0.04)


def test_simulated_p_value_hand_check() -> None:
    # Null draws 1..9, observed 7.5: two draws (8, 9) are >= 7.5.
    # p = (1 + 2) / (9 + 1) = 0.3; raw proportion 2/9, se = sqrt((2/9)(7/9)/9) = 0.13858.
    p, se = rs.simulated_p_value(np.arange(1.0, 10.0), 7.5)
    assert p == pytest.approx(0.3)
    assert se == pytest.approx(math.sqrt((2 / 9) * (7 / 9) / 9))
    # An observed value beyond every draw gives 1/(n+1), never zero.
    assert rs.simulated_p_value(np.arange(1.0, 10.0), 100.0)[0] == pytest.approx(0.1)


def test_describe_and_summary_layout() -> None:
    draws = np.arange(1.0, 102.0)  # 1..101: mean 51, median 51, sd sqrt(101*102/12)
    res = rs.build_result(
        "demo", seed=7, draws={"x": draws}, quantiles=(0.05, 0.5, 0.975), extras={"k": 2.0}
    )
    s = res.summary()
    assert s["seed"] == 7.0
    assert s["n_paths"] == 101.0
    assert s["k"] == 2.0
    assert s["x_mean"] == pytest.approx(51.0)
    assert s["x_std"] == pytest.approx(math.sqrt(101 * 102 / 12))
    assert s["x_mean_mcse"] == pytest.approx(math.sqrt(101 * 102 / 12) / math.sqrt(101))
    assert s["x_q50"] == pytest.approx(51.0)
    assert s["x_q05"] == pytest.approx(6.0)  # 1 + 0.05 * 100
    assert s["x_q97.5"] == pytest.approx(98.5)
    assert {"x_q05_mcse", "x_q50_mcse", "x_q97.5_mcse"} <= set(s)
    assert all(isinstance(v, float) for v in s.values())
    assert not res.draws["x"].flags.writeable


def test_quantile_se_at_a_clipped_tail_is_finite_and_positive() -> None:
    # n = 20, q = 0.99: q + sqrt(q(1-q)/n) = 1.012 is clipped to 1.
    x = np.random.default_rng(1).standard_normal(20)
    assert 0 < rs.quantile_se(x, 0.99) < np.ptp(x)


def test_input_errors() -> None:
    with pytest.raises(SpecError):
        rs.describe("x", np.array([1.0]))
    with pytest.raises(SpecError, match="non-finite"):
        rs.describe("x", np.array([1.0, np.nan, 2.0]))
    with pytest.raises(SpecError):
        rs.quantile_se(np.arange(5.0), 1.0)
    with pytest.raises(SpecError):
        rs.mean_se(np.array([1.0]))
    with pytest.raises(SpecError):
        rs.build_result("demo", seed=1, draws={"a": np.zeros(3), "b": np.zeros(4)})
    with pytest.raises(SpecError):
        rs.path_seeds(-1, 3)
    with pytest.raises(SpecError):
        rs.path_seeds(1, 0)
    with pytest.raises(SpecError):
        rs.resolve_paths(3, [0, 3])
    with pytest.raises(SpecError):
        rs.resolve_paths(3, [1, 1])
    with pytest.raises(SpecError):
        rs.proportion_se(0.5, 0)


def test_path_streams_do_not_depend_on_the_number_of_paths() -> None:
    a = [np.random.default_rng(s).random() for s in rs.path_seeds(5, 3)]
    b = [np.random.default_rng(s).random() for s in rs.path_seeds(5, 10)]
    assert a == b[:3]
    assert len(set(b)) == 10
