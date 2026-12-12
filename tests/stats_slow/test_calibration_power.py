# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Simulation-based power and minimum detectable effect against normal theory (slow)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from stats_sim import ar1, tolerance

from quantlab.engines.stats import hac
from quantlab.engines.stats import power as pw

ALPHA = 0.05


def _simulate(n: int, phi: float):  # type: ignore[no-untyped-def]
    def simulate(effect: float, rng: np.random.Generator) -> np.ndarray:
        return ar1((n,), phi, rng) + effect

    return simulate


def _test(x: np.ndarray) -> float:
    return hac.mean_test(x, alternative="greater").p_value


def test_simulated_power_of_the_hac_mean_test_matches_normal_theory_and_rises() -> None:
    n_sim = 2000
    effects = [0.0, 0.05, 0.1, 0.15, 0.2]
    by_n = {}
    for n in (200, 800):
        sim = pw.power_by_simulation(
            _test, _simulate(n, 0.0), effects=effects, alpha=ALPHA, n_sim=n_sim, seed=601
        )
        for effect, rate in sim.items():
            expected = pw.analytic_power(effect, 1 / math.sqrt(n), alpha=ALPHA)
            assert abs(rate - expected) <= tolerance(expected, n_sim), (n, effect, rate, expected)
        rates = list(sim.values())
        assert rates == sorted(rates)
        by_n[n] = sim
    assert all(by_n[800][e] > by_n[200][e] for e in effects[1:])


def test_minimum_detectable_effect_matches_the_analytic_value_and_shrinks_with_n() -> None:
    n_sim = 2000
    found = {}
    for n in (200, 800):
        analytic = pw.analytic_mde(1 / math.sqrt(n), alpha=ALPHA, power=0.8)
        step = analytic / 10
        grid = [step * i for i in range(1, 21)]  # the analytic value is grid point 10
        res = pw.minimum_detectable_effect(
            _test, _simulate(n, 0.0), effects=grid, alpha=ALPHA, power=0.8, n_sim=n_sim, seed=602
        )
        assert res.effect is not None
        # Monte-Carlo error of 4 SE in power (0.036) moves the crossing by less than
        # 0.036 / (dPower/dEffect) = 0.036 / (0.28 / se) = 0.13 se = 0.5 grid steps.
        assert abs(res.effect - analytic) <= step + 1e-12
        assert res.mc_se <= 0.01
        assert len(res.evaluated) <= 6
        found[n] = res.effect
    assert found[800] < found[200]
    # se halves when n quadruples; grid resolution is 10% of the MDE.
    assert found[800] / found[200] == pytest.approx(0.5, abs=0.1)


def test_mde_is_larger_under_positive_serial_correlation() -> None:
    # AR(1) with phi = 0.3 and unit variance: the standard error of the mean is larger by
    # sqrt((1 + phi) / (1 - phi)) = 1.36, and so is the detectable effect.
    n, n_sim = 800, 1000
    se = math.sqrt(1.3 / 0.7 / n)
    analytic = pw.analytic_mde(se, alpha=ALPHA, power=0.8)
    grid = [analytic * f for f in (0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6)]
    res = pw.minimum_detectable_effect(
        _test, _simulate(n, 0.3), effects=grid, alpha=ALPHA, power=0.8, n_sim=n_sim, seed=603
    )
    iid = pw.analytic_mde(1 / math.sqrt(n), alpha=ALPHA, power=0.8)
    assert res.effect is not None
    assert res.effect > iid
    assert abs(res.effect - analytic) <= 0.2 * analytic + 1e-12
