# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The forecast-to-trading bridge: the ``forecast`` signal and rule ``vol_target``.

Known answers for the rule, bit-for-bit agreement of the signal with the forecast
engine's walk-forward, the perturbation test through a whole backtest, fresh state per
run, the dead band, parameter checking, spec hashes, and a recorded trial.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from researchkit import exploration_period, make_ctx, planted

from quantlab.data.pit import synthetic_panel
from quantlab.domain.errors import SpecError
from quantlab.domain.specs import BacktestSpec, PortfolioSpec
from quantlab.engines.backtest import signals
from quantlab.engines.backtest.engine import run_backtest
from quantlab.engines.backtest.portfolio import target_weights
from quantlab.engines.forecast.driver import run_forecast_eval
from quantlab.models import registry
from quantlab.research.forecast_signal import ForecastScorer, forecast_setup, to_score
from quantlab.research.ledger import Ledger
from quantlab.research.runner import run_backtest_trial


def garch_like(seed: int, t: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ret = np.empty((t, n))
    s2 = np.full(n, 1e-4)
    for i in range(t):
        ret[i] = np.sqrt(s2) * rng.standard_normal(n) + 2e-4
        s2 = 5e-6 + 0.1 * ret[i] ** 2 + 0.85 * s2
    return ret


def bt_spec(signal_params: dict[str, Any], **portfolio: Any) -> BacktestSpec:
    pf: dict[str, Any] = {"rule": "vol_target", "target_vol": 0.1, "gross_exposure": 2.0}
    pf.update(portfolio)
    return BacktestSpec(
        dataset="memory",
        period={"start": "2000-01-01", "end": "2030-01-01"},  # type: ignore[arg-type]
        signal={"name": "forecast", "params": signal_params},  # type: ignore[arg-type]
        portfolio=pf,  # type: ignore[arg-type]
        costs={"commission_bps": 1.0, "half_spread_bps": 2.0},  # type: ignore[arg-type]
    )


VOL = {"model": "ewma", "target": "realised_variance", "min_train": 60, "refit_every": 20}


# ----------------------------------------------------------------------- rule vol_target


def test_vol_target_weights_by_hand() -> None:
    panel = synthetic_panel(np.zeros((5, 4)))
    view = panel.view(4)
    vol = np.array([0.2, 0.4, np.nan, 0.0])
    spec = PortfolioSpec(rule="vol_target", target_vol=0.1, gross_exposure=1.0)
    # Two instruments with a volatility: 0.1 / (2 * 0.2) and 0.1 / (2 * 0.4); no rescaling up.
    np.testing.assert_allclose(target_weights(vol, spec, view), [0.25, 0.125, 0.0, 0.0])
    # Above the leverage cap the weights are scaled down to it, keeping their ratio.
    big = PortfolioSpec(rule="vol_target", target_vol=0.6, gross_exposure=1.0)
    np.testing.assert_allclose(target_weights(vol, big, view), [2 / 3, 1 / 3, 0.0, 0.0])
    capped = PortfolioSpec(rule="vol_target", target_vol=0.6, gross_exposure=1.0, max_weight=0.5)
    np.testing.assert_allclose(target_weights(vol, capped, view), [0.5, 1 / 3, 0.0, 0.0])
    none = np.full(4, np.nan)
    np.testing.assert_array_equal(target_weights(none, spec, view), np.zeros(4))


def test_vol_target_spec_rules_and_unchanged_hashes() -> None:
    with pytest.raises(ValidationError, match="needs target_vol"):
        PortfolioSpec(rule="vol_target")
    with pytest.raises(ValidationError, match="only to rule 'vol_target'"):
        PortfolioSpec(rule="sign", target_vol=0.1)
    with pytest.raises(ValidationError, match="does not apply"):
        PortfolioSpec(rule="vol_target", target_vol=0.1, vol_scale_lookback=20)
    # Computed on main before target_vol existed: existing specs keep their identity.
    old = BacktestSpec(
        dataset="d",
        period={"start": "2010-01-01", "end": "2020-01-01"},  # type: ignore[arg-type]
        signal={"name": "momentum", "params": {"lookback": 60}},  # type: ignore[arg-type]
        portfolio={"rule": "sign", "vol_scale_lookback": 20},  # type: ignore[arg-type]
        costs={"commission_bps": 1, "half_spread_bps": 2},  # type: ignore[arg-type]
    )
    assert old.spec_hash() == "4bc8a939578a9d574ed646f83b89e60f7146515e3899af195209dcda2e7acbc3"
    assert "target_vol" not in old.model_dump()


# ----------------------------------------------------------------------- the signal


@pytest.mark.parametrize(
    "params",
    [
        {"model": "ewma", "target": "realised_variance", "horizon": 1},
        {"model": "garch11", "target": "realised_variance", "horizon": 5, "model.min_obs": 100},
        {
            "model": "gbm",
            "target": "direction",
            "horizon": 1,
            "model.max_iter": 15,
            "model.min_samples_leaf": 10,
            "model.min_rows": 50,
        },
        {"model": "har", "target": "realised_variance", "window": "rolling", "rolling_size": 150},
    ],
    ids=["ewma", "garch-h5", "gbm-direction", "har-rolling"],
)
def test_signal_forecasts_equal_the_forecast_engine_bit_for_bit(params: dict[str, Any]) -> None:
    full = {"min_train": 150, "refit_every": 25, **params}
    panel = synthetic_panel(garch_like(3, 400, 3))
    spec, key = forecast_setup(full)
    engine_spec = spec.model_copy(update={"dataset": panel.dataset})
    res = run_forecast_eval(panel, engine_spec, registry.build_all(engine_spec))
    scorer = ForecastScorer(full)
    ours = np.array([scorer.forecast(panel.view(t)) for t in range(panel.n_times)])
    np.testing.assert_array_equal(ours[res.decision_index], res.forecasts[key])
    assert np.isfinite(res.forecasts[key]).mean() > 0.9
    assert np.isnan(ours[: int(res.decision_index[0])]).all()  # nothing before enough history


def test_no_score_before_a_cut_changes_when_later_data_changes() -> None:
    """docs/09-testing.md perturbation test, through a whole backtest with the bridge."""
    t_all, cut = 360, 250
    base = garch_like(5, t_all, 3)
    other = base.copy()
    other[cut + 1 :] = garch_like(77, t_all - cut - 1, 3) * 4.0
    spec = bt_spec({**VOL, "model": "garch11", "model.min_obs": 100, "min_train": 120})
    a = run_backtest(synthetic_panel(base), spec, keep_weights=True)
    b = run_backtest(synthetic_panel(other), spec, keep_weights=True)
    assert a.weights is not None
    assert b.weights is not None
    upto = slice(0, cut - synthetic_panel(base).first_index + 1)
    np.testing.assert_array_equal(a.weights[upto], b.weights[upto])
    assert np.abs(a.weights[upto]).sum() > 0  # the strategy did trade before the cut
    assert not np.array_equal(a.weights, b.weights)


def test_each_run_starts_with_fresh_state() -> None:
    p1, p2 = synthetic_panel(garch_like(1, 300, 2)), synthetic_panel(garch_like(2, 300, 2))
    spec = bt_spec(VOL)
    alone = run_backtest(p2, spec)
    run_backtest(p1, spec)
    after = run_backtest(p2, spec)
    np.testing.assert_array_equal(alone.net, after.net)


def test_exposure_falls_when_forecast_volatility_rises() -> None:
    calm = 0.005 * np.random.default_rng(4).standard_normal((300, 1))
    storm = calm.copy()
    storm[200:] *= 6.0
    spec = bt_spec({**VOL, "min_train": 60, "refit_every": 5}, target_vol=0.1, gross_exposure=5.0)
    res = run_backtest(synthetic_panel(storm), spec, keep_weights=True)
    assert res.weights is not None
    w = res.weights[:, 0]
    assert w[150:195].mean() > 3 * w[260:].mean()  # much smaller position in the storm


def test_direction_scores_and_dead_band() -> None:
    spec, _ = forecast_setup({**VOL, "target": "direction", "model": "climatology"})
    raw = np.array([0.5, 0.52, 0.47, 0.9, np.nan])
    np.testing.assert_allclose(
        to_score(raw, spec, {"deadband": 0.0}, 252), [0.0, 0.02, -0.03, 0.4, np.nan], atol=1e-12
    )
    np.testing.assert_allclose(
        to_score(raw, spec, {"deadband": 0.025}, 252), [0.0, 0.0, -0.03, 0.4, np.nan], atol=1e-12
    )
    vol_spec, _ = forecast_setup(VOL)
    # Variance 0.0004 per bar, horizon 1, 252 bars a year: 0.02 * sqrt(252) annualised.
    np.testing.assert_allclose(
        to_score(np.array([0.0004, -1.0]), vol_spec, {}, 252), [0.02 * np.sqrt(252), np.nan]
    )


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"model": "ewma", "nonsense": 1}, "no parameters"),
        ({"model": "ewma", "target": "price"}, "target must be"),
        ({"model": "ewma", "target": "direction"}, "does not forecast"),
        ({"model": "ewma", "window": "rolling"}, "rolling_size"),
        ({"model": "ewma", "model.nope": 1}, "no parameters"),
        ({"model": "gbm", "target": "direction", "deadband": 0.7}, "deadband"),
    ],
)
def test_bad_parameters_are_refused(params: dict[str, Any], match: str) -> None:
    def start() -> object:
        definition, merged = signals.resolve(bt_spec(params).signal)
        return definition.scorer(merged)

    with pytest.raises(SpecError, match=match):
        start()


def test_a_recorded_trial_and_its_hash_carries_the_model(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=500, n_assets=5)
    period = exploration_period(ctx, ds)

    def spec(**hyper: Any) -> BacktestSpec:
        return BacktestSpec(
            dataset=ds,
            period=period,  # type: ignore[arg-type]
            signal={"name": "forecast", "params": {**VOL, **hyper}},  # type: ignore[arg-type]
            portfolio={"rule": "vol_target", "target_vol": 0.1, "gross_exposure": 2.0},  # type: ignore[arg-type]
            costs={"commission_bps": 1.0, "half_spread_bps": 2.0},  # type: ignore[arg-type]
        )

    run = run_backtest_trial(ctx, spec(), family="bridge")
    assert np.isfinite(run.result.net).all()
    assert run.result.gross_exposure.max() > 0
    assert spec().spec_hash() != spec(**{"model.lam": 0.9}).spec_hash()
    run_backtest_trial(ctx, spec(**{"model.lam": 0.9}), family="bridge")
    assert Ledger(ctx.conn).family_trial_count("bridge", synthetic=True) == 2
