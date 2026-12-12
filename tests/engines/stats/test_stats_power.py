# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Power: closed-form values, a z-test with known analytic power, search behaviour."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps

from quantlab.engines.stats import power as pw
from quantlab.engines.stats.types import StatsInputError


def _simulate(n: int):  # type: ignore[no-untyped-def]
    def simulate(effect: float, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal(n) + effect

    return simulate


def _z_test(x: np.ndarray) -> float:
    """One-sided z-test of mean <= 0 with known unit variance."""
    return float(sps.norm.sf(x.mean() * math.sqrt(len(x))))


def test_analytic_mde_closed_form() -> None:
    # z_0.95 = 1.644854, z_0.80 = 0.841621, z_0.975 = 1.959964.
    assert pw.analytic_mde(1.0, alpha=0.05) == pytest.approx(1.644854 + 0.841621, abs=1e-5)
    assert pw.analytic_mde(0.5, alpha=0.05, alternative="less") == pytest.approx(
        0.5 * 2.486475, abs=1e-5
    )
    assert pw.analytic_mde(1.0, alpha=0.05, alternative="two-sided") == pytest.approx(
        1.959964 + 0.841621, abs=1e-5
    )
    assert pw.analytic_mde(1.0, alpha=0.05, power=0.5) == pytest.approx(1.644854, abs=1e-5)
    assert pw.analytic_mde(2.0, alpha=0.01, power=0.9) == pytest.approx(
        2 * (2.326348 + 1.281552), abs=1e-5
    )


def test_analytic_power_inverts_the_mde_and_equals_alpha_at_zero() -> None:
    for alpha, power in [(0.05, 0.8), (0.01, 0.9), (0.10, 0.6)]:
        mde = pw.analytic_mde(0.3, alpha=alpha, power=power)
        assert pw.analytic_power(mde, 0.3, alpha=alpha) == pytest.approx(power, abs=1e-12)
        assert pw.analytic_power(-mde, 0.3, alpha=alpha, alternative="less") == pytest.approx(power)
        assert pw.analytic_power(0.0, 0.3, alpha=alpha) == pytest.approx(alpha)
        assert pw.analytic_power(0.0, 0.3, alpha=alpha, alternative="two-sided") == pytest.approx(
            alpha
        )
        mde2 = pw.analytic_mde(0.3, alpha=alpha, power=power, alternative="two-sided")
        # The two-sided MDE ignores the far tail, which adds a negligible amount of power.
        assert pw.analytic_power(mde2, 0.3, alpha=alpha, alternative="two-sided") == pytest.approx(
            power, abs=2e-3
        )


def test_simulated_power_matches_the_analytic_z_test_power() -> None:
    n, n_sim, alpha = 50, 4000, 0.05
    effects = [0.0, 0.1, 0.25, 0.4, 0.6]
    sim = pw.power_by_simulation(
        _z_test, _simulate(n), effects=effects, alpha=alpha, n_sim=n_sim, seed=1
    )
    assert list(sim) == effects
    for effect, rate in sim.items():
        expected = pw.analytic_power(effect, 1 / math.sqrt(n), alpha=alpha)
        tolerance = 4 * math.sqrt(expected * (1 - expected) / n_sim)
        assert abs(rate - expected) <= tolerance
    assert list(sim.values()) == sorted(sim.values())


def test_power_by_simulation_is_deterministic_and_independent_of_the_grid() -> None:
    kw = {"alpha": 0.05, "n_sim": 300}
    a = pw.power_by_simulation(_z_test, _simulate(30), effects=[0.1, 0.3, 0.5], seed=2, **kw)
    b = pw.power_by_simulation(_z_test, _simulate(30), effects=[0.1, 0.3, 0.5], seed=2, **kw)
    c = pw.power_by_simulation(_z_test, _simulate(30), effects=[0.5, 0.1], seed=2, **kw)
    d = pw.power_by_simulation(_z_test, _simulate(30), effects=[0.1, 0.3, 0.5], seed=3, **kw)
    assert a == b
    assert c == {0.5: a[0.5], 0.1: a[0.1]}  # same effect, same seed -> same stream
    assert a != d


def test_rejection_is_strictly_below_alpha() -> None:
    always = pw.power_by_simulation(
        lambda data: data,
        lambda effect, rng: effect,
        effects=[0.049, 0.05, 0.2],
        alpha=0.05,
        n_sim=10,
        seed=0,
    )
    assert always == {0.049: 1.0, 0.05: 0.0, 0.2: 0.0}


def test_minimum_detectable_effect_on_a_grid() -> None:
    n, n_sim, alpha = 50, 2000, 0.05
    grid = [round(0.05 * i, 2) for i in range(0, 17)]  # 0.00 .. 0.80
    full = pw.power_by_simulation(
        _z_test, _simulate(n), effects=grid, alpha=alpha, n_sim=n_sim, seed=4
    )
    res = pw.minimum_detectable_effect(
        _z_test, _simulate(n), effects=grid, alpha=alpha, power=0.8, n_sim=n_sim, seed=4
    )
    smallest = min(e for e, r in full.items() if r >= 0.8)
    assert res.effect == smallest
    assert res.power == full[smallest]
    assert res.mc_se == pytest.approx(math.sqrt(res.power * (1 - res.power) / n_sim))
    assert all(full[e] == r for e, r in res.evaluated.items())
    assert len(res.evaluated) <= 6 < len(grid)  # bisection, not a full scan
    # Analytic MDE = 2.4865 / sqrt(50) = 0.3516: the grid answer is the next point up.
    analytic = pw.analytic_mde(1 / math.sqrt(n), alpha=alpha, power=0.8)
    assert analytic == pytest.approx(0.3516, abs=1e-4)
    assert res.effect == 0.4 or res.effect == 0.35
    assert res.effect >= analytic - 0.05
    assert (res.target_power, res.alpha, res.n_sim) == (0.8, alpha, n_sim)


def test_minimum_detectable_effect_reports_when_the_grid_is_under_powered() -> None:
    res = pw.minimum_detectable_effect(
        _z_test, _simulate(20), effects=[0.0, 0.05, 0.1], alpha=0.05, power=0.8, n_sim=200, seed=5
    )
    assert res.effect is None
    assert res.power < 0.8
    assert list(res.evaluated) == [0.1]


def test_input_errors() -> None:
    sim, test = _simulate(10), _z_test
    with pytest.raises(StatsInputError, match="se"):
        pw.analytic_mde(0.0, alpha=0.05)
    with pytest.raises(StatsInputError, match="alpha"):
        pw.analytic_mde(1.0, alpha=0.0)
    with pytest.raises(StatsInputError, match="power"):
        pw.analytic_mde(1.0, alpha=0.05, power=1.0)
    with pytest.raises(StatsInputError, match="alternative"):
        pw.analytic_mde(1.0, alpha=0.05, alternative="both")  # type: ignore[arg-type]
    with pytest.raises(StatsInputError, match="n_sim"):
        pw.power_by_simulation(test, sim, effects=[0.1], alpha=0.05, n_sim=0, seed=0)
    with pytest.raises(StatsInputError, match="effects"):
        pw.power_by_simulation(test, sim, effects=[], alpha=0.05, n_sim=5, seed=0)
    with pytest.raises(StatsInputError, match="distinct"):
        pw.power_by_simulation(test, sim, effects=[0.1, 0.1], alpha=0.05, n_sim=5, seed=0)
    with pytest.raises(StatsInputError, match="seed"):
        pw.power_by_simulation(test, sim, effects=[0.1], alpha=0.05, n_sim=5, seed=-1)
    with pytest.raises(StatsInputError, match="invalid p-value"):
        pw.power_by_simulation(
            lambda d: float("nan"), sim, effects=[0.1], alpha=0.05, n_sim=5, seed=0
        )
    with pytest.raises(StatsInputError, match="increasing"):
        pw.minimum_detectable_effect(test, sim, effects=[0.2, 0.1], alpha=0.05, n_sim=5, seed=0)
