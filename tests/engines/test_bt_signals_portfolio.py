# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Built-in signals and portfolio rules: hand-computed answers."""

from __future__ import annotations

import numpy as np
import pytest

from quantlab.data.pit import synthetic_panel
from quantlab.domain.errors import SpecError
from quantlab.domain.specs import PortfolioSpec, SignalSpec
from quantlab.engines.backtest import signals
from quantlab.engines.backtest.portfolio import target_weights

RET = np.array(
    [
        [0.00, 0.00, 0.00],
        [0.10, -0.10, 0.02],
        [0.10, 0.10, 0.02],
        [0.00, 0.05, 0.02],
        [0.10, 0.00, 0.02],
        [-0.20, 0.00, 0.02],
    ]
)
PANEL = synthetic_panel(RET)


def _score(name: str, t: int, **params: object) -> np.ndarray:
    definition, merged = signals.resolve(SignalSpec(name=name, params=params))  # type: ignore[arg-type]
    return definition.fn(PANEL.view(t), merged)


def test_momentum_compounds_the_window_and_skips_recent_bars() -> None:
    # lookback 2, skip 1 at t=4: returns of bars 2 and 3.
    got = _score("momentum", 4, lookback=2, skip=1)
    assert got == pytest.approx([1.10 * 1.00 - 1, 1.10 * 1.05 - 1, 1.02 * 1.02 - 1])
    # Not enough history: no opinion rather than a guess.
    assert np.isnan(_score("momentum", 1, lookback=2, skip=1)).all()


def test_reversal_is_minus_the_recent_return() -> None:
    assert _score("reversal", 5, lookback=2) == pytest.approx(
        [-(1.10 * 0.80 - 1), 0.0, -(1.02 * 1.02 - 1)]
    )


def test_ma_ratio_uses_as_of_adjusted_prices() -> None:
    prices = 100 * np.cumprod(1 + RET[:, 0])
    expect = prices[3:6].mean() / prices[1:6].mean() - 1
    assert _score("ma_ratio", 5, fast=3, slow=5)[0] == pytest.approx(expect)
    with pytest.raises(SpecError, match="fast < slow"):
        _score("ma_ratio", 5, fast=5, slow=5)


def test_low_volatility_scores_calm_assets_higher() -> None:
    got = _score("low_volatility", 5, lookback=4)
    assert got[0] == pytest.approx(-np.std(RET[2:6, 0], ddof=1))
    assert got[2] == pytest.approx(0.0)
    assert got[2] > got[1] > got[0]


def test_feature_and_constant_signals() -> None:
    panel = synthetic_panel(RET, features={"x": RET * 10})
    definition, merged = signals.resolve(
        SignalSpec(name="feature", params={"name": "x", "sign": -1.0})
    )
    assert definition.fn(panel.view(1), merged) == pytest.approx([-1.0, 1.0, -0.2])
    assert definition.features(merged) == ("x",)
    assert _score("constant", 0).tolist() == [1.0, 1.0, 1.0]


def test_missing_returns_need_enough_valid_observations() -> None:
    ret = RET.copy()
    ret[2:5, 1] = np.nan
    panel = synthetic_panel(ret)
    definition, merged = signals.resolve(
        SignalSpec(name="momentum", params={"lookback": 4, "skip": 0})
    )
    got = definition.fn(panel.view(5), merged)
    assert np.isnan(got[1])  # only 1 of 4 valid, below the 80% requirement
    assert np.isfinite(got[[0, 2]]).all()


@pytest.mark.parametrize(
    ("name", "params", "message"),
    [
        ("nope", {}, "unknown signal"),
        ("momentum", {"window": 5}, "no parameters"),
        ("momentum", {"lookback": 0}, "integer >= 1"),
        ("momentum", {"lookback": 2.5}, "integer"),
        ("feature", {}, "needs a 'name'"),
    ],
)
def test_bad_signal_specs_are_rejected(name: str, params: dict, message: str) -> None:
    with pytest.raises(SpecError, match=message):
        signals.resolve(SignalSpec(name=name, params=params))


def test_transforms() -> None:
    x = np.array([3.0, np.nan, 1.0, 2.0])
    assert signals.transform(x, "none") is x
    rank = signals.transform(x, "rank")
    assert rank[[0, 2, 3]].tolist() == [0.5, -0.5, 0.0]
    assert np.isnan(rank[1])
    z = signals.transform(x, "zscore")
    assert z[[0, 2, 3]] == pytest.approx([1.0, -1.0, 0.0])
    assert signals.transform(np.array([2.0, 2.0]), "zscore").tolist() == [0.0, 0.0]
    assert np.isnan(signals.transform(np.array([np.nan]), "rank")).all()


SCORES = np.array([0.5, -1.0, np.nan, 2.0, 0.1, -0.2])
VIEW = synthetic_panel(np.zeros((3, 6))).view(2)


def test_long_short_quantile_is_dollar_neutral_and_equal_weighted() -> None:
    # 5 valid scores, quantile 0.4 -> 2 names a side; gross 1 -> +-0.25 each.
    w = target_weights(SCORES, PortfolioSpec(rule="long_short_quantile", quantile=0.4), VIEW)
    assert w.tolist() == [0.25, -0.25, 0.0, 0.25, 0.0, -0.25]
    assert w.sum() == pytest.approx(0.0)


def test_long_only_quantile_and_gross_scaling() -> None:
    w = target_weights(
        SCORES, PortfolioSpec(rule="long_only_quantile", quantile=0.4, gross_exposure=2.0), VIEW
    )
    assert w.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


def test_rank_weighted_is_linear_in_rank() -> None:
    w = target_weights(SCORES, PortfolioSpec(rule="rank_weighted"), VIEW)
    # ranks of valid scores: -1.0->0, -0.2->1, 0.1->2, 0.5->3, 2.0->4; demeaned /6 total abs.
    assert w == pytest.approx([1 / 6, -2 / 6, 0.0, 2 / 6, 0.0, -1 / 6])


def test_signal_proportional_and_sign_rules() -> None:
    w = target_weights(SCORES, PortfolioSpec(rule="signal_proportional"), VIEW)
    assert w == pytest.approx(np.nan_to_num(SCORES) / 3.8)
    w = target_weights(SCORES, PortfolioSpec(rule="sign", gross_exposure=1.0), VIEW)
    assert w == pytest.approx([0.2, -0.2, 0.0, 0.2, 0.2, -0.2])


def test_max_weight_clips_without_reconcentrating() -> None:
    w = target_weights(SCORES, PortfolioSpec(rule="signal_proportional", max_weight=0.2), VIEW)
    assert np.abs(w).max() == pytest.approx(0.2)
    assert np.abs(w).sum() < 1.0


def test_vol_scaling_gives_calmer_assets_larger_weights() -> None:
    rng = np.random.default_rng(0)
    ret = rng.standard_normal((60, 2)) * np.array([0.01, 0.04])
    view = synthetic_panel(ret).view(59)
    w = target_weights(
        np.array([1.0, 1.0]), PortfolioSpec(rule="signal_proportional", vol_scale_lookback=50), view
    )
    vol = ret[10:].std(axis=0, ddof=1)
    assert w[0] / w[1] == pytest.approx(vol[1] / vol[0])
    assert w.sum() == pytest.approx(1.0)


def test_degenerate_cross_sections_give_no_position() -> None:
    nothing = np.full(6, np.nan)
    assert not target_weights(nothing, PortfolioSpec(rule="rank_weighted"), VIEW).any()
    one = np.array([1.0, np.nan, np.nan, np.nan, np.nan, np.nan])
    assert not target_weights(one, PortfolioSpec(rule="long_short_quantile"), VIEW).any()
    assert not target_weights(one, PortfolioSpec(rule="rank_weighted"), VIEW).any()
    assert not target_weights(np.zeros(6), PortfolioSpec(rule="signal_proportional"), VIEW).any()


def test_long_flat_holds_an_equal_slice_where_the_score_is_positive() -> None:
    # Five valid scores, so each instrument's slice is 1/5; non-positive scores leave
    # their slice in cash (zero weight) and the rest is not scaled up.
    w = target_weights(SCORES, PortfolioSpec(rule="long_flat"), VIEW)
    assert w == pytest.approx([0.2, 0.0, 0.0, 0.2, 0.2, 0.0])
    assert (w >= 0).all()


def test_long_flat_on_one_instrument_is_all_in_or_all_cash() -> None:
    one_up = np.array([0.03, np.nan, np.nan, np.nan, np.nan, np.nan])
    one_down = np.array([-0.03, np.nan, np.nan, np.nan, np.nan, np.nan])
    at_zero = np.array([0.0, np.nan, np.nan, np.nan, np.nan, np.nan])
    spec = PortfolioSpec(rule="long_flat", gross_exposure=1.0)
    assert target_weights(one_up, spec, VIEW) == pytest.approx([1.0, 0, 0, 0, 0, 0])
    assert not target_weights(one_down, spec, VIEW).any()
    assert not target_weights(at_zero, spec, VIEW).any()
    assert not target_weights(-np.abs(np.nan_to_num(SCORES)) - 1.0, spec, VIEW).any()


def test_long_flat_respects_gross_exposure_and_max_weight() -> None:
    w = target_weights(SCORES, PortfolioSpec(rule="long_flat", gross_exposure=2.0), VIEW)
    assert w == pytest.approx([0.4, 0.0, 0.0, 0.4, 0.4, 0.0])
    w = target_weights(
        SCORES, PortfolioSpec(rule="long_flat", gross_exposure=2.0, max_weight=0.3), VIEW
    )
    assert w == pytest.approx([0.3, 0.0, 0.0, 0.3, 0.3, 0.0])


def test_long_flat_refuses_vol_scaling() -> None:
    with pytest.raises(ValueError, match="vol_scale_lookback does not apply to rule 'long_flat'"):
        PortfolioSpec(rule="long_flat", vol_scale_lookback=20)


def _rsi_panel() -> object:
    # Column 0 prices 100, 110, 105, 115, 120 (changes +10, -5, +10, +5); column 1 rises
    # every bar, column 2 falls every bar, column 3 is flat.
    p0 = np.array([100.0, 110.0, 105.0, 115.0, 120.0])
    r0 = np.concatenate([[0.0], p0[1:] / p0[:-1] - 1])
    ret = np.column_stack([r0, np.full(5, 0.01), np.full(5, -0.01), np.zeros(5)])
    ret[0, :] = 0.0
    return synthetic_panel(ret)


def test_rsi_is_wilders_smoothed_index_by_hand() -> None:
    # Wilder (1978), lookback n = 2 over a warm-up of 4 changes: seed the average gain and
    # loss with the simple mean of the first n changes, then avg = (avg (n - 1) + x) / n.
    # Gains 10, 0, 10, 5 and losses 0, 5, 0, 0: seed 5 and 2.5; then 7.5 and 1.25; then
    # 6.25 and 0.625. RS = 10, RSI = 100 - 100 / 11.
    panel = _rsi_panel()
    definition, merged = signals.resolve(
        SignalSpec(name="rsi", params={"lookback": 2, "warmup": 4})
    )
    got = definition.fn(panel.view(4), merged)  # type: ignore[attr-defined]
    assert got[0] == pytest.approx(100 - 100 / 11)
    assert got[1] == pytest.approx(100.0)  # only gains
    assert got[2] == pytest.approx(0.0)  # only losses
    assert got[3] == pytest.approx(50.0)  # no change at all: neither overbought nor oversold
    # One bar short of the warm-up: no opinion rather than a guess.
    assert np.isnan(definition.fn(panel.view(3), merged)).all()  # type: ignore[attr-defined]
    assert definition.lookback(merged) == 5


def test_rsi_defaults_and_bad_parameters() -> None:
    definition, merged = signals.resolve(SignalSpec(name="rsi", params={}))
    assert merged == {"lookback": 14, "warmup": 140}
    with pytest.raises(SpecError, match="warmup"):
        definition.fn(PANEL.view(5), {"lookback": 14, "warmup": 10})


def test_long_flat_with_a_threshold_holds_only_below_or_above_it() -> None:
    rsi = np.array([80.0, 60.0, np.nan, 70.0])
    below = PortfolioSpec(rule="long_flat", threshold=70.0, hold_when="below")
    w = target_weights(rsi, below, VIEW4)
    assert w == pytest.approx([0.0, 1 / 3, 0.0, 0.0])  # 70 exactly is not below
    above = PortfolioSpec(rule="long_flat", threshold=70.0, hold_when="above")
    assert target_weights(rsi, above, VIEW4) == pytest.approx([1 / 3, 0.0, 0.0, 0.0])
    # Without them the rule is unchanged (above zero), and so is its serialised form.
    plain = PortfolioSpec(rule="long_flat")
    assert "threshold" not in plain.model_dump()
    assert "hold_when" not in plain.model_dump()
    with pytest.raises(ValueError, match="only to rule 'long_flat'"):
        PortfolioSpec(rule="sign", threshold=1.0)
    with pytest.raises(ValueError, match="only to rule 'long_flat'"):
        PortfolioSpec(rule="sign", hold_when="below")


VIEW4 = synthetic_panel(np.zeros((3, 4))).view(2)


def test_rsi_at_t_ignores_everything_after_t() -> None:
    rng = np.random.default_rng(7)
    ret = rng.normal(0.0, 0.01, (60, 3))
    changed = ret.copy()
    changed[41:] = rng.normal(0.0, 0.05, (19, 3))  # a different future
    definition, merged = signals.resolve(
        SignalSpec(name="rsi", params={"lookback": 5, "warmup": 30})
    )
    a = definition.fn(synthetic_panel(ret).view(40), merged)
    b = definition.fn(synthetic_panel(changed).view(40), merged)
    assert np.isfinite(a).all()
    assert a == pytest.approx(b)


def test_feature_percentile_ranks_today_against_its_own_past() -> None:
    # Values known on each bar: 1, 3, 2, 5, 4, 3. On the last bar today's 3 sits above
    # 1 and 2, level with one earlier 3 and itself, below 4 and 5: mid-rank
    # (2 + 0.5 * 2) / 6 = 0.5. With a window of 3 bars the past is 5, 4, 3: (0 + 0.5) / 3.
    cape = np.array([[1.0], [3.0], [2.0], [5.0], [4.0], [3.0]])
    panel = synthetic_panel(np.zeros((6, 1)), features={"CAPE": cape})
    definition, merged = signals.resolve(
        SignalSpec(name="feature_percentile", params={"name": "CAPE", "window": 100, "min_obs": 3})
    )
    assert definition.fn(panel.view(5), merged)[0] == pytest.approx(0.5)
    short = {**merged, "window": 3}
    assert definition.fn(panel.view(5), short)[0] == pytest.approx(0.5 / 3)
    # Too little history: no opinion. The highest value so far scores near 1.
    assert np.isnan(definition.fn(panel.view(1), merged)).all()
    assert definition.fn(panel.view(3), merged)[0] == pytest.approx(3.5 / 4)
    assert definition.features(merged) == ("CAPE",)
    assert definition.lookback(merged) == 100  # history to preload: the whole window


def test_feature_percentile_at_t_ignores_everything_after_t() -> None:
    rng = np.random.default_rng(3)
    a = rng.normal(size=(50, 2))
    b = a.copy()
    b[31:] = rng.normal(size=(19, 2)) * 10
    params = {"name": "X", "window": 1000, "min_obs": 5}
    definition, merged = signals.resolve(SignalSpec(name="feature_percentile", params=params))
    sa = definition.fn(synthetic_panel(np.zeros((50, 2)), features={"X": a}).view(30), merged)
    sb = definition.fn(synthetic_panel(np.zeros((50, 2)), features={"X": b}).view(30), merged)
    assert np.isfinite(sa).all()
    assert sa == pytest.approx(sb)


def test_feature_percentile_needs_a_feature_name() -> None:
    with pytest.raises(SpecError, match="needs a 'name'"):
        signals.resolve(SignalSpec(name="feature_percentile", params={}))


def test_ma_ratio_on_a_named_field_uses_that_series_not_the_bars() -> None:
    # Bars flat, a feature PRICE rising 1, 2, ..., 6: the average of the last 3 over the
    # last 5 at t = 5 is (4 + 5 + 6) / 3 / ((2 + 3 + 4 + 5 + 6) / 5) - 1.
    price = np.arange(1.0, 7.0).reshape(6, 1)
    panel = synthetic_panel(np.zeros((6, 1)), features={"PRICE": price})
    definition, merged = signals.resolve(
        SignalSpec(name="ma_ratio", params={"fast": 3, "slow": 5, "field": "PRICE"})
    )
    assert definition.features(merged) == ("PRICE",)
    assert definition.fn(panel.view(5), merged)[0] == pytest.approx(5.0 / 4.0 - 1)
    # Without it, the bars (flat here) are used, and the spec is as before.
    plain, merged_plain = signals.resolve(
        SignalSpec(name="ma_ratio", params={"fast": 3, "slow": 5})
    )
    assert "field" not in merged_plain
    assert plain.fn(panel.view(5), merged_plain)[0] == pytest.approx(0.0)
