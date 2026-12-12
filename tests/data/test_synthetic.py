# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Synthetic worlds: reproducible by seed, valid on ingest, and true to their stated truth."""

from __future__ import annotations

import numpy as np
import pytest

from quantlab.data.store import DataStore
from quantlab.data.synthetic import worlds as w

GENERATORS = [
    lambda s: w.iid_world(seed=s, n_days=150),
    lambda s: w.iid_world(seed=s, n_days=150, dist="t", calendar="daily"),
    lambda s: w.garch_world(seed=s, n_days=150),
    lambda s: w.factor_world(seed=s, n_days=150, n_assets=8),
    lambda s: w.planted_signal_world(seed=s, n_days=150, n_assets=8),
    lambda s: w.regime_world(seed=s, n_days=150),
    lambda s: w.survivorship_world(seed=s, n_days=150, n_assets=30, vol=0.06),
    lambda s: w.survivorship_world(seed=s, n_days=150, n_assets=30, vol=0.06, survivors_only=True),
    lambda s: w.leaky_world(seed=s, n_days=150),
    lambda s: w.revised_macro_world(seed=s, n_periods=36),
    lambda s: w.microstructure_world(seed=s, n_days=150, stale_prob=0.05),
]


@pytest.mark.parametrize("gen", GENERATORS)
def test_generators_are_deterministic_valid_and_flagged_synthetic(gen, store: DataStore) -> None:
    a, b, c = gen(11), gen(11), gen(12)
    for name in a.tables:
        assert a.tables[name].equals(b.tables[name])
    assert any(not a.tables[n].equals(c.tables[n]) for n in a.tables)
    manifest = a.write(store)  # passes ingest validation
    card = store.card(a.card.dataset_id)
    assert card.synthetic
    assert card.ground_truth is not None
    assert card.ground_truth["seed"] == 11
    assert manifest.adapter == "synthetic"


def test_fat_tailed_iid_has_unit_scaled_variance_and_excess_kurtosis() -> None:
    r = w.iid_world(seed=1, n_days=20000, n_assets=5, vol=0.01, dist="t", df=5.0).arrays["ret"]
    assert r.std() == pytest.approx(0.01, rel=0.05)
    z = (r - r.mean()) / r.std()
    assert (z**4).mean() > 4.0  # normal would be 3


def test_garch_world_matches_its_unconditional_variance_and_clusters() -> None:
    world = w.garch_world(seed=2, n_days=20000, n_assets=4)
    r = world.arrays["ret"]
    t = world.truth
    assert r.var() == pytest.approx(t["omega"] / (1 - t["alpha"] - t["beta"]), rel=0.15)
    sq = r**2 - (r**2).mean(axis=0)
    ac1 = (sq[1:] * sq[:-1]).mean() / (sq**2).mean()
    assert ac1 > 0.05  # squared returns are autocorrelated
    rc = r - r.mean(axis=0)
    assert abs((rc[1:] * rc[:-1]).mean() / (rc**2).mean()) < 0.02  # returns are not
    with pytest.raises(ValueError):
        w.garch_world(seed=1, alpha=0.5, beta=0.6)


def test_planted_signal_has_the_stated_information_coefficient() -> None:
    world = w.planted_signal_world(seed=3, n_days=3000, n_assets=40, ic=0.08, half_life=3.0)
    s, r = world.arrays["signal"], world.arrays["ret"]
    ic = np.corrcoef(s[:-1].ravel(), r[1:].ravel())[0, 1]
    assert ic == pytest.approx(0.08, abs=0.01)
    phi = np.corrcoef(s[:-1].ravel(), s[1:].ravel())[0, 1]
    assert phi == pytest.approx(0.5 ** (1 / 3.0), abs=0.01)
    # The signal is persistent, so today's value correlates with today's return only
    # through yesterday's value (ic * phi); it carries no information about the future
    # beyond the stated one-bar IC.
    assert np.corrcoef(s.ravel(), r.ravel())[0, 1] == pytest.approx(0.08 * phi, abs=0.01)
    assert abs(np.corrcoef(s[:-2].ravel(), r[2:].ravel())[0, 1] - 0.08 * phi) < 0.01
    null = w.planted_signal_world(seed=3, n_days=3000, n_assets=40, ic=0.0)
    assert (
        abs(np.corrcoef(null.arrays["signal"][:-1].ravel(), null.arrays["ret"][1:].ravel())[0, 1])
        < 0.01
    )


def test_factor_world_recovers_premia_by_regression() -> None:
    world = w.factor_world(seed=4, n_days=4000, n_assets=60)
    f = world.arrays["factors"]
    assert f.mean(axis=0) == pytest.approx(world.truth["premia"], abs=4 * 0.008 / np.sqrt(4000))
    beta_hat = np.linalg.lstsq(
        f - f.mean(0), world.arrays["ret"] - world.arrays["ret"].mean(0), rcond=None
    )[0].T
    assert beta_hat == pytest.approx(world.arrays["loadings"], abs=0.15)


def test_regime_world_states_differ_in_mean_and_volatility() -> None:
    world = w.regime_world(seed=5, n_days=8000)
    r, state = world.arrays["ret"], world.arrays["state"]
    assert r[state == 0].mean() > r[state == 1].mean()
    assert r[state == 1].std() > 1.5 * r[state == 0].std()
    assert 0.05 < (state == 1).mean() < 0.6


def test_survivors_only_variant_shows_the_bias_the_full_world_does_not() -> None:
    full = w.survivorship_world(seed=6, n_assets=400, n_days=1000, vol=0.03)
    died = full.arrays["died"]
    ret = full.arrays["ret"]
    assert 0.2 < died.mean() < 0.9
    # Truth: every asset has zero drift. Conditioning on survival manufactures a positive mean.
    se = 0.03 / np.sqrt(ret.size)
    assert abs(ret.mean()) < 4 * se
    assert ret[:, ~died].mean() > 4 * 0.03 / np.sqrt(ret[:, ~died].size)
    only = w.survivorship_world(seed=6, n_assets=400, n_days=1000, vol=0.03, survivors_only=True)
    assert only.tables["bars"]["instrument_id"].n_unique() == int((~died).sum())
    assert not only.card.survivorship_free
    assert full.card.survivorship_free
    assert any("survivorship" in line for line in only.card.limitations())


def test_microstructure_bounce_induces_the_roll_autocorrelation() -> None:
    world = w.microstructure_world(seed=7, n_days=30000, n_assets=4, vol=0.005, spread=0.01)
    r = world.arrays["ret"][1:]
    rc = r - r.mean(axis=0)
    ac1 = (rc[1:] * rc[:-1]).mean() / (rc**2).mean()
    assert ac1 == pytest.approx(world.truth["implied_autocorrelation"], abs=0.02)
    assert ac1 < -0.2
