# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Realised-target construction: hand-worked values and the timing of each target."""

from __future__ import annotations

import numpy as np
import pytest

from quantlab.domain.errors import SpecError
from quantlab.engines.forecast.targets import realised_target, target_end_index, trailing_target

RET = np.array([[0.10], [-0.05], [0.02], [0.00], [0.03]])
NAN = float("nan")


def test_two_bar_targets_by_hand() -> None:
    # Decision t uses bars t+1 and t+2.
    #   return:   t=0: 0.95 * 1.02 - 1 = -0.031 ; t=1: 1.02 * 1.00 - 1 = 0.02 ; t=2: 1.00 * 1.03 - 1 = 0.03
    #   variance: t=0: 0.0025 + 0.0004 = 0.0029 ; t=1: 0.0004 + 0 = 0.0004 ; t=2: 0 + 0.0009 = 0.0009
    #   direction: 0, 1, 1.   Decisions 3 and 4 have no complete window: NaN.
    np.testing.assert_allclose(
        realised_target(RET, "return", 2)[:, 0], [-0.031, 0.02, 0.03, NAN, NAN], atol=1e-15
    )
    np.testing.assert_allclose(
        realised_target(RET, "realised_variance", 2)[:, 0],
        [0.0029, 0.0004, 0.0009, NAN, NAN],
        atol=1e-18,
    )
    np.testing.assert_array_equal(
        realised_target(RET, "direction", 2)[:, 0], [0.0, 1.0, 1.0, NAN, NAN]
    )


def test_one_bar_targets_are_the_next_bar() -> None:
    np.testing.assert_array_equal(realised_target(RET, "return", 1)[:-1, 0], RET[1:, 0])
    assert np.isnan(realised_target(RET, "return", 1)[-1, 0])
    # A zero return is not "up": direction is 1 only for a strictly positive return.
    np.testing.assert_array_equal(
        realised_target(RET, "direction", 1)[:, 0], [0.0, 1.0, 0.0, 1.0, NAN]
    )


def test_trailing_target_is_the_realised_target_h_bars_earlier() -> None:
    # trailing[t] covers bars t-h+1..t: at t=1, 1.10 * 0.95 - 1 = 0.045.
    tr = trailing_target(RET, "return", 2)[:, 0]
    np.testing.assert_allclose(tr, [NAN, 0.045, -0.031, 0.02, 0.03], atol=1e-15)
    for target in ("return", "realised_variance", "direction"):
        for h in (1, 2, 3):
            a = trailing_target(RET, target, h)
            b = realised_target(RET, target, h)
            np.testing.assert_array_equal(a[h:], b[:-h])
            assert np.isnan(a[: h - 1]).all()
            assert np.isnan(b[-h:]).all()


def test_target_uses_exactly_bars_t_plus_1_to_t_plus_h() -> None:
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.01, (30, 2))
    h, t = 3, 10
    base = realised_target(ret, "realised_variance", h)[t]
    for row in range(30):
        bumped = ret.copy()
        bumped[row] += 0.5
        changed = not np.array_equal(realised_target(bumped, "realised_variance", h)[t], base)
        assert changed == (t + 1 <= row <= target_end_index(t, h))


def test_missing_bar_makes_every_target_touching_it_nan() -> None:
    ret = RET.copy()
    ret[2, 0] = np.nan
    out = realised_target(ret, "return", 2)[:, 0]
    assert np.isnan(out[0])
    assert np.isnan(out[1])
    assert out[2] == pytest.approx(0.03)  # window (3,4)
    d = realised_target(ret, "direction", 2)[:, 0]
    assert np.isnan(d[0])
    assert d[2] == 1.0


def test_short_inputs_and_bad_arguments() -> None:
    assert np.isnan(realised_target(RET[:2], "return", 2)).all()
    assert np.isnan(realised_target(RET[:1], "return", 3)).all()
    assert np.isnan(trailing_target(RET[:1], "return", 3)).all()
    with pytest.raises(SpecError):
        realised_target(RET, "volatility", 1)
    with pytest.raises(SpecError):
        realised_target(RET, "return", 0)
    with pytest.raises(SpecError):
        realised_target(RET[:, 0], "return", 1)
