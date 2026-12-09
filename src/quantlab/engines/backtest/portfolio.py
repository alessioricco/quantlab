"""Portfolio construction: scores to target weights (fractions of net asset value)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.specs import PortfolioSpec

FloatArray = NDArray[np.float64]


def target_weights(scores: FloatArray, spec: PortfolioSpec, view: PITView) -> FloatArray:
    """Target weights for one decision. Instruments with a NaN score get zero.

    Weights are scaled so that the sum of absolute weights equals ``gross_exposure``
    (long-short rules are dollar-neutral). ``max_weight`` then clips each name without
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
