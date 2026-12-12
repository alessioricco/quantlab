# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Realised forecast targets, built from the panel's point-in-time bar returns.

Timing (the whole look-ahead argument rests on this)
----------------------------------------------------
Row ``t`` of the return matrix is the simple return of bar ``t`` (previous valid close to
the close of bar ``t``). A forecast made at decision time ``t`` (after the close of bar
``t``) with horizon ``h`` targets **bars ``t+1`` to ``t+h`` inclusive**:

* ``return``:            ``prod_{k=1..h} (1 + ret[t+k]) - 1`` (compounded simple return);
* ``realised_variance``: ``sum_{k=1..h} ret[t+k]**2`` (not demeaned; with one return per
  bar this is the standard, noisy but conditionally unbiased, proxy for the integrated
  variance over the horizon; Andersen and Bollerslev 1998);
* ``direction``:         ``1.0`` if the h-bar compounded return is ``> 0``, else ``0.0``.

The target for decision ``t`` therefore **becomes known only at decision time ``t+h``**.
:func:`realised_target` returns it in row ``t`` (the last ``h`` rows are NaN: not yet
realised). :func:`trailing_target` returns in row ``t`` the same quantity over bars
``t-h+1 .. t``, i.e. the most recent target value that is already known at ``t``
(``trailing[t] == realised[t-h]``).

Applied to the full panel (``panel.raw("ret")``) :func:`realised_target` is engine-side
accounting. Applied by a model to the window it reads from a ``PITView`` at fit time
``t_fit``, it can only produce labels whose window ends at or before ``t_fit``: the
label of decision ``s`` exists only for ``s + h <= t_fit``.

Missing bars. A NaN return means "no bar"; nothing is forward-filled. A target whose
window contains a missing bar is NaN and is not scored.

Source for the variance proxy: Andersen, T. G. and Bollerslev, T. (1998), "Answering the
Skeptics: Yes, Standard Volatility Models Do Provide Accurate Forecasts", International
Economic Review 39(4), 885-905.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from quantlab.domain.errors import SpecError

FloatArray = NDArray[np.float64]
TARGETS = ("return", "realised_variance", "direction", "return_quantiles")


def _window_values(ret: FloatArray, target: str, horizon: int) -> FloatArray:
    """Target value of every complete ``horizon``-row window: entry ``k`` covers rows
    ``k .. k+horizon-1``. Shape ``[T - horizon + 1, N]`` (empty if ``T < horizon``)."""
    if target not in TARGETS:
        raise SpecError(f"unknown target '{target}'; expected one of {TARGETS}")
    if horizon < 1:
        raise SpecError("horizon must be >= 1")
    if ret.ndim != 2:
        raise SpecError("ret must be a [T, N] array")
    t, n = ret.shape
    if t < horizon:
        return np.empty((0, n), dtype=np.float64)
    win = sliding_window_view(ret, horizon, axis=0)  # [T-h+1, N, h]
    if target == "realised_variance":
        return np.asarray((win * win).sum(axis=-1), dtype=np.float64)
    if horizon == 1:
        compounded = np.array(win[..., 0], dtype=np.float64)  # exactly the bar return
    else:
        compounded = np.asarray((1.0 + win).prod(axis=-1) - 1.0, dtype=np.float64)
    if target in ("return", "return_quantiles"):  # a quantile forecast is of the h-bar return
        return compounded
    return np.where(np.isfinite(compounded), (compounded > 0.0).astype(np.float64), np.nan)


def realised_target(ret: FloatArray, target: str, horizon: int) -> FloatArray:
    """``[T, N]``: row ``t`` is the target over rows ``t+1 .. t+horizon``; NaN where the
    window runs past the end of ``ret`` or contains a missing bar."""
    vals = _window_values(np.asarray(ret, dtype=np.float64), target, horizon)
    t, n = ret.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if vals.shape[0] > 1:
        out[: vals.shape[0] - 1] = vals[1:]
    return out


def trailing_target(ret: FloatArray, target: str, horizon: int) -> FloatArray:
    """``[T, N]``: row ``t`` is the target over rows ``t-horizon+1 .. t`` (already known
    at decision ``t``); NaN for the first ``horizon - 1`` rows or with a missing bar."""
    vals = _window_values(np.asarray(ret, dtype=np.float64), target, horizon)
    t, n = ret.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if vals.shape[0] > 0:
        out[horizon - 1 :] = vals
    return out


def target_end_index(decision_index: int, horizon: int) -> int:
    """Index of the last bar used by the target of ``decision_index``; the target is
    known at that decision time and not before."""
    return decision_index + horizon
