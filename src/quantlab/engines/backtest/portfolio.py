# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Portfolio construction: scores to target weights (fractions of net asset value)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.specs import PortfolioSpec

FloatArray = NDArray[np.float64]


def _vol_target(vol: FloatArray, spec: PortfolioSpec) -> FloatArray:
    """Long ``target_vol / (k * vol_i)`` in each instrument with a positive forecast
    volatility; scaled down (never up) to ``gross_exposure``, then clipped to
    ``max_weight``. A non-positive or missing volatility gets no position."""
    assert spec.target_vol is not None
    w = np.zeros(vol.shape[0])
    ok = np.isfinite(vol) & (vol > 0)
    k = int(ok.sum())
    if k == 0:
        return w
    w[ok] = spec.target_vol / (k * vol[ok])
    gross = float(w.sum())
    if gross > spec.gross_exposure:
        w *= spec.gross_exposure / gross
    if spec.max_weight is not None:
        w = np.minimum(w, spec.max_weight)
    return w


def _long_flat(scores: FloatArray, spec: PortfolioSpec) -> FloatArray:
    """A fixed slice ``gross_exposure / k`` per instrument with a score (``k`` of them),
    long when the score is strictly above ``threshold`` (default 0; strictly below with
    ``hold_when='below'``), cash (zero) otherwise; then clipped to
    ``max_weight``. Cash from an out-of-market slice is not given to the others, so the
    rule times exposure instead of concentrating it."""
    w = np.zeros(scores.shape[0])
    valid = np.isfinite(scores)
    k = int(valid.sum())
    if k == 0:
        return w
    level = 0.0 if spec.threshold is None else spec.threshold
    x = np.where(valid, scores, level)
    hold = x < level if spec.hold_when == "below" else x > level
    w[valid & hold] = spec.gross_exposure / k
    if spec.max_weight is not None:
        w = np.minimum(w, spec.max_weight)
    return w


def target_weights(scores: FloatArray, spec: PortfolioSpec, view: PITView) -> FloatArray:
    """Target weights for one decision. Instruments with a NaN score get zero.

    Weights are scaled so that the sum of absolute weights equals ``gross_exposure``
    (long-short rules are dollar-neutral), except under ``vol_target``, where exposure
    follows the forecast volatility and ``gross_exposure`` is only a cap. ``max_weight`` then clips each name without
    renormalising, so a binding cap reduces gross exposure rather than concentrating the
    excess elsewhere.
    """
    n = scores.shape[0]
    w = np.zeros(n)
    valid = np.isfinite(scores)
    k = int(valid.sum())
    if k == 0:
        return w
    idx = np.nonzero(valid)[0]
    x = scores[idx]
    order = np.argsort(x, kind="stable")  # ascending; ties broken by instrument order

    if spec.rule in ("long_short_quantile", "long_only_quantile"):
        side = max(1, int(np.floor(spec.quantile * k)))
        if spec.rule == "long_short_quantile":
            if k < 2:
                return w
            side = min(side, k // 2)
            w[idx[order[-side:]]] = 1.0 / side
            w[idx[order[:side]]] = -1.0 / side
        else:
            w[idx[order[-side:]]] = 1.0 / side
    elif spec.rule == "rank_weighted":
        if k < 2:
            return w
        ranks = np.empty(k)
        ranks[order] = np.arange(k, dtype=np.float64)
        w[idx] = ranks - ranks.mean()
    elif spec.rule == "signal_proportional":
        w[idx] = x
    elif spec.rule == "sign":
        w[idx] = np.sign(x)
    elif spec.rule == "vol_target":
        return _vol_target(scores, spec)
    elif spec.rule == "long_flat":
        return _long_flat(scores, spec)

    if spec.vol_scale_lookback is not None:
        r = view.returns(spec.vol_scale_lookback)
        with np.errstate(invalid="ignore"):
            vol = np.nanstd(r, axis=0, ddof=1) if r.shape[0] >= 2 else np.full(n, np.nan)
        ok = np.isfinite(vol) & (vol > 0)
        w = np.where(ok, w / np.where(ok, vol, 1.0), 0.0)

    gross = np.abs(w).sum()
    if gross <= 0:
        return np.zeros(n)
    w = w * (spec.gross_exposure / gross)
    if spec.max_weight is not None:
        w = np.clip(w, -spec.max_weight, spec.max_weight)
    return w
