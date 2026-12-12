# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Bootstrap histories: determinism, what is preserved, what is destroyed, the ledger."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError
from simkit import equal_weight_spec, factor_panel, feature_spec, signal_panel

from quantlab.data.pit import synthetic_panel
from quantlab.domain.errors import LedgerError, SpecError
from quantlab.domain.specs import TrialTicket
from quantlab.engines.backtest.engine import run_backtest
from quantlab.engines.simulate import bootstrap_worlds as bw
from quantlab.engines.simulate.panels import dollar_volume
from quantlab.engines.simulate.result import path_seeds

SPEC = feature_spec()


def test_reproducible_by_seed_and_seed_matters() -> None:
    panel = signal_panel(n_days=150, ic=0.1, seed=1)
    a = bw.bootstrap_backtest(panel, SPEC, n_paths=12, block=10, seed=5)
    b = bw.bootstrap_backtest(panel, SPEC, n_paths=12, block=10, seed=5)
    c = bw.bootstrap_backtest(panel, SPEC, n_paths=12, block=10, seed=6)
    assert a.summary() == b.summary()
    for name in bw.BOOTSTRAP_METRICS:
        assert np.array_equal(a.draws[name], b.draws[name])
    assert not np.array_equal(a.draws["net_sharpe"], c.draws["net_sharpe"])
    assert a.seed == 5
    assert a.n_paths == 12


def test_independent_of_path_order_and_chunking() -> None:
    # Reverse order, and two unequal chunks computed last-first: every path's metrics
    # must be bit-identical to the single ordered run.
    panel = signal_panel(n_days=150, ic=0.1, seed=1)
    kw = {"n_paths": 12, "block": 8.0, "seed": 9}
    full = bw.bootstrap_draws(panel, SPEC, **kw)
    rev = bw.bootstrap_draws(panel, SPEC, paths=range(11, -1, -1), **kw)
    late = bw.bootstrap_draws(panel, SPEC, paths=range(5, 12), **kw)
    early = bw.bootstrap_draws(panel, SPEC, paths=range(5), **kw)
    for name in bw.BOOTSTRAP_METRICS:
        assert np.array_equal(full[name], rev[name][::-1])
        assert np.array_equal(full[name], np.concatenate([early[name], late[name]]))
    # Asking for more paths does not change the earlier ones.
    more = bw.bootstrap_draws(panel, SPEC, n_paths=20, block=8.0, seed=9, paths=range(12))
    assert np.array_equal(full["net_sharpe"], more["net_sharpe"])
    assert np.array_equal(
        full["net_sharpe"], bw.bootstrap_backtest(panel, SPEC, **kw).draws["net_sharpe"]
    )


def test_block_one_is_the_iid_row_bootstrap() -> None:
    panel = factor_panel(n_days=300, n_assets=4, seed=2)
    rows = bw.bootstrap_indices(panel, block=1.0, seed=3, n_paths=4)
    # With block 1 every bar restarts, so each index is an independent uniform draw. The
    # generator draws the restart flags first, then the start points.
    for i, seq in enumerate(path_seeds(3, 4)):
        rng = np.random.default_rng(seq)
        rng.random((1, 300))
        assert np.array_equal(rows[i], rng.integers(0, 300, size=(1, 300))[0])
    # Consecutive source rows follow each other only by chance (probability 1/300 each).
    adjacent = (np.diff(rows, axis=1) % 300 == 1).mean()
    assert adjacent < 0.02
    # With expected block length 20 a share 1 - 1/20 = 0.95 of steps continues a block.
    blocks = bw.bootstrap_indices(panel, block=20.0, seed=3, n_paths=40)
    assert (np.diff(blocks, axis=1) % 300 == 1).mean() == pytest.approx(0.95, abs=0.01)
    # Every source row is drawn about equally often: 40 * 300 draws over 300 rows.
    counts = np.bincount(blocks.ravel(), minlength=300)
    assert counts.sum() == 40 * 300
    assert counts.min() > 0


def test_whole_rows_move_together() -> None:
    # Every field of a resampled bar comes from the same source bar.
    panel = signal_panel(n_days=120, ic=0.2, seed=4)
    rows = bw.bootstrap_indices(panel, block=5.0, seed=1, n_paths=1)[0]
    alt = bw.resampled_panel(panel, rows)
    assert np.array_equal(alt.raw("ret"), panel.raw("ret")[rows])
    assert np.array_equal(alt.raw("s"), panel.raw("s")[rows])
    np.testing.assert_allclose(dollar_volume(alt), dollar_volume(panel)[rows], rtol=1e-12)
    assert alt.synthetic
    assert alt.dataset == panel.dataset
    assert alt.periods_per_year == panel.periods_per_year


def test_preserves_cross_sectional_correlation_and_each_assets_moments() -> None:
    # Source: 1500 bars, 6 assets, one factor (pairwise correlations from 0.07 to 0.56).
    # Tolerances, for the average over 200 histories:
    #   correlation matrix: 0.02 absolute per entry (one history's entry has sd about
    #     (1 - rho^2) / sqrt(1500) <= 0.026, so the average of 200 has sd <= 0.002; the
    #     rest is the bootstrap's small-sample bias);
    #   mean: 4 standard errors of the average of 200 bootstrap means;
    #   variance: 2% relative.
    # A single history's correlation matrix must be within 0.12 of the source (4.5 sd).
    panel = factor_panel(n_days=1500, n_assets=6, seed=7)
    src = panel.raw("ret")
    rows = bw.bootstrap_indices(panel, block=10.0, seed=21, n_paths=200)
    corr = np.empty((200, 6, 6))
    means = np.empty((200, 6))
    variances = np.empty((200, 6))
    for k in range(200):
        r = bw.resampled_panel(panel, rows[k]).raw("ret")
        corr[k], means[k], variances[k] = np.corrcoef(r.T), r.mean(axis=0), r.var(axis=0)
    src_corr = np.corrcoef(src.T)
    assert 0.05 < src_corr[0, 1] < 0.1
    assert 0.5 < src_corr[4, 5] < 0.6
    assert np.abs(corr.mean(axis=0) - src_corr).max() < 0.02
    assert np.abs(corr - src_corr).max() < 0.12
    se_mean = means.std(axis=0, ddof=1) / np.sqrt(200)
    assert np.all(np.abs(means.mean(axis=0) - src.mean(axis=0)) < 4 * se_mean)
    np.testing.assert_allclose(variances.mean(axis=0), src.var(axis=0), rtol=0.02)


def test_planted_signal_survives_and_iid_panels_centre_on_zero() -> None:
    # The feature predicts the next bar's return; with lag_bars=0 the strategy earns it.
    # Blocks of 20 keep a share 1 - 1/20 = 95% of those one-bar links.
    spec = feature_spec(lag_bars=0)
    planted = bw.bootstrap_backtest(
        signal_panel(n_days=400, ic=0.1, seed=11), spec, n_paths=60, block=20, seed=1
    )
    p = planted.metrics["net_ann_return"]
    assert p.mean > 10 * p.mean_se
    assert p.quantiles[0.05] > 0  # positive in at least 95% of histories
    assert planted.metrics["net_sharpe"].mean > 0.5 * planted.extras["observed_net_sharpe"]

    # I.i.d. returns and an unrelated feature. With blocks, the histories of ONE panel
    # inherit about 95% of that panel's own chance outcome, so their centre is that chance
    # value (a draw around zero with the sampling standard deviation), not zero. The
    # property is therefore checked across 12 independent i.i.d. panels: the centres
    # average to zero within 4 standard errors, and each is far below the planted centre.
    centres = []
    for seed in range(40, 52):
        noise = bw.bootstrap_backtest(
            signal_panel(n_days=200, ic=0.0, seed=seed), spec, n_paths=20, block=20, seed=seed
        )
        centres.append(noise.metrics["net_sharpe"].mean)
    se = np.std(centres, ddof=1) / np.sqrt(len(centres))
    assert abs(np.mean(centres)) < 4 * se
    assert planted.metrics["net_sharpe"].mean > 2 * max(centres)


def test_iid_row_bootstrap_destroys_a_one_bar_link() -> None:
    # block=1 breaks every link between a bar and the next, so even the planted panel's
    # strategy earns nothing on average: the mean is zero within 4 Monte Carlo standard
    # errors, while the same strategy on the source history has a large Sharpe ratio. The
    # same holds, trivially, for an i.i.d. panel: one panel suffices here because nothing
    # of the source's chance outcome survives.
    spec = feature_spec(lag_bars=0)
    iid = bw.bootstrap_backtest(
        signal_panel(n_days=300, ic=0.0, seed=12), spec, n_paths=80, block=1, seed=2
    )
    assert abs(iid.metrics["net_ann_return"].mean) < 4 * iid.metrics["net_ann_return"].mean_se
    res = bw.bootstrap_backtest(
        signal_panel(n_days=400, ic=0.1, seed=11), spec, n_paths=80, block=1, seed=2
    )
    m = res.metrics["net_ann_return"]
    assert abs(m.mean) < 4 * m.mean_se
    assert res.extras["observed_net_sharpe"] > 3.0


def test_observed_metrics_equal_a_plain_backtest_of_the_source() -> None:
    panel = signal_panel(n_days=150, ic=0.1, seed=1)
    res = bw.bootstrap_backtest(panel, SPEC, n_paths=4, block=5, seed=1)
    direct = run_backtest(panel, SPEC).summary()
    for name in bw.BOOTSTRAP_METRICS:
        assert res.extras[f"observed_{name}"] == pytest.approx(direct[name], rel=1e-9, abs=1e-12)
    assert res.extras["block"] == 5.0
    assert res.extras["block_automatic"] == 0.0
    assert any("destroyed" in label for label in res.labels)


def test_automatic_block_follows_the_dependence_in_the_panel() -> None:
    iid = factor_panel(n_days=600, n_assets=4, seed=3)
    assert 1.0 <= bw.automatic_block(iid) < 4.0
    persistent = signal_panel(n_days=600, n_assets=4, ic=0.0, seed=3, phi=0.9)
    assert bw.automatic_block(persistent) > 2 * bw.automatic_block(iid)
    res = bw.bootstrap_backtest(persistent, SPEC, n_paths=3, seed=1)
    assert res.extras["block"] == bw.automatic_block(persistent)
    assert res.extras["block_automatic"] == 1.0
    with pytest.raises(SpecError, match="automatic block"):
        bw.automatic_block(synthetic_panel(np.full((8, 2), 0.01)))


def test_leading_bar_without_returns_is_not_resampled() -> None:
    # A loaded panel's first bar has no return. It must not reappear inside histories.
    src = signal_panel(n_days=100, ic=0.0, seed=5)
    ret = np.array(src.raw("ret"))
    ret[0] = np.nan
    panel = synthetic_panel(ret, features={"s": src.raw("s")}, first_index=3)
    rows = bw.bootstrap_indices(panel, block=4.0, seed=1, n_paths=5)
    assert rows.shape == (5, 99)
    assert rows.min() >= 1
    alt = bw.resampled_panel(panel, rows[0])
    assert np.isfinite(alt.raw("ret")).all()
    assert alt.first_index == 2  # the evaluation period keeps its 97 bars
    assert alt.n_times - alt.first_index == panel.n_times - panel.first_index
    with pytest.raises(SpecError, match="no returns"):
        bw.bootstrap_indices(synthetic_panel(np.full((5, 2), np.nan)), block=2.0, seed=1, n_paths=2)


def test_real_panel_needs_a_recorded_ticket() -> None:
    real = replace(signal_panel(n_days=120, ic=0.0, seed=1), synthetic=False)
    with pytest.raises(LedgerError):
        bw.bootstrap_backtest(real, SPEC, n_paths=3, block=5, seed=1)
    with pytest.raises(LedgerError):
        bw.bootstrap_draws(real, SPEC, n_paths=3, block=5.0, seed=1)
    with pytest.raises(LedgerError):
        bw.bootstrap_backtest(real, SPEC, n_paths=3, block=5, seed=1, ticket=TrialTicket())
    res = bw.bootstrap_backtest(
        real, SPEC, n_paths=3, block=5, seed=1, ticket=TrialTicket(trial_id=1, spec_hash="x")
    )
    assert res.n_paths == 3


def test_panel_with_late_arriving_bars_is_refused() -> None:
    panel = signal_panel(n_days=120, ic=0.0, seed=1)
    late = np.arange(120, dtype=np.int32)
    late[50] = 51  # bar 50 becomes knowable only at decision 51
    with pytest.raises(SpecError, match="knowable"):
        bw.bootstrap_backtest(
            replace(panel, _row_visible={"ret": late}), SPEC, n_paths=3, block=5, seed=1
        )


def test_spec_validation() -> None:
    panel = signal_panel(n_days=120, ic=0.0, seed=1)
    with pytest.raises(ValidationError):
        bw.bootstrap_backtest(panel, SPEC, n_paths=1, block=5, seed=1)
    with pytest.raises(ValidationError):
        bw.bootstrap_backtest(panel, SPEC, n_paths=5, block=0.5, seed=1)
    with pytest.raises(ValidationError):
        bw.bootstrap_backtest(panel, SPEC, n_paths=5, block=5, seed=-1)
    with pytest.raises(ValidationError):
        bw.bootstrap_backtest(panel, SPEC, n_paths=5, block=5, seed=1, quantiles=(0.5, 0.1))
    with pytest.raises(SpecError, match="dataset"):
        bw.bootstrap_backtest(
            panel, SPEC.model_copy(update={"dataset": "other"}), n_paths=5, block=5, seed=1
        )
    with pytest.raises(SpecError, match="too short"):
        bw.bootstrap_backtest(
            synthetic_panel(np.zeros((12, 2)) + 0.01, first_index=11),
            equal_weight_spec(),
            n_paths=3,
            block=2,
            seed=1,
        )
