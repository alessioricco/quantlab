# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Built-in signals: functions from a point-in-time view to one score per instrument.

A signal sees only a :class:`~quantlab.data.pit.PITView`, so it cannot look ahead. NaN
means "no opinion" (not enough history); such instruments get no position.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.errors import SpecError
from quantlab.domain.specs import ParamValue, SignalSpec

FloatArray = NDArray[np.float64]
Params = Mapping[str, ParamValue]
MIN_OBS_FRACTION = 0.8  # a window needs this share of valid returns to produce a score


Scorer = Callable[[PITView, Params], FloatArray]


@dataclass(frozen=True)
class SignalDef:
    """A signal: ``fn(view, params)`` gives one score per instrument.

    ``start``, when set, makes the signal stateful within one backtest: the engine calls
    ``start(params)`` once per run and uses the scorer it returns for every decision of
    that run, in time order, so no state is shared between runs (a forecast signal fits
    its model at refit dates and predicts in between). ``open_prefixes`` lists parameter
    name prefixes accepted besides ``defaults`` (``model.`` for a model's
    hyperparameters).
    """

    fn: Scorer
    lookback: Callable[[Params], int]  # bars of history needed before the first score
    features: Callable[[Params], tuple[str, ...]]
    defaults: dict[str, ParamValue]
    description: str
    start: Callable[[Params], Scorer] | None = None
    open_prefixes: tuple[str, ...] = ()

    def scorer(self, params: Params) -> Scorer:
        """The function to score one run's decisions with (fresh state if stateful)."""
        return self.start(params) if self.start is not None else self.fn


def _int(params: Params, key: str, minimum: int = 1) -> int:
    v = params[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or int(v) < minimum:
        raise SpecError(f"signal parameter '{key}' must be an integer >= {minimum}, got {v!r}")
    return int(v)


def _compound(window: FloatArray) -> FloatArray:
    """Compounded return over a window; NaN where too few observations are valid."""
    valid = np.isfinite(window)
    enough = valid.sum(axis=0) >= max(1, int(np.ceil(MIN_OBS_FRACTION * window.shape[0])))
    out = np.prod(1.0 + np.where(valid, window, 0.0), axis=0) - 1.0
    return np.where(enough, out, np.nan)


def _momentum(view: PITView, p: Params) -> FloatArray:
    lookback, skip = _int(p, "lookback"), _int(p, "skip", 0)
    w = view.returns(lookback + skip)
    if w.shape[0] < lookback + skip:
        return np.full(w.shape[1], np.nan)
    return _compound(w[:lookback])


def _reversal(view: PITView, p: Params) -> FloatArray:
    lookback = _int(p, "lookback")
    w = view.returns(lookback)
    if w.shape[0] < lookback:
        return np.full(w.shape[1], np.nan)
    return -_compound(w)


def _ma_ratio(view: PITView, p: Params) -> FloatArray:
    fast, slow = _int(p, "fast"), _int(p, "slow")
    if fast >= slow:
        raise SpecError("ma_ratio needs fast < slow")
    field = p.get("field")
    prices = view.prices(slow) if field is None else view.window(str(field), slow)
    if prices.shape[0] < slow or not np.isfinite(prices).any():
        return np.full(prices.shape[1], np.nan)
    enough = np.isfinite(prices).sum(axis=0) >= int(np.ceil(MIN_OBS_FRACTION * slow))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.nanmean(prices[-fast:], axis=0) / np.nanmean(prices, axis=0) - 1.0
    return np.where(enough, out, np.nan)


def _rsi(view: PITView, p: Params) -> FloatArray:
    """Wilder's Relative Strength Index (Wilder, J. W. 1978, *New Concepts in Technical
    Trading Systems*): with price changes over the last ``warmup`` bars, the average gain
    and loss are seeded with the simple mean of the first ``lookback`` changes and then
    smoothed as ``avg = (avg * (lookback - 1) + x) / lookback``; ``RSI = 100 - 100 / (1 +
    gain / loss)``. Only gains gives 100, only losses 0, no change at all 50.

    Wilder's recursion runs from the start of the data; here it runs over a fixed window
    of ``warmup`` changes so a score depends only on recent, point-in-time prices. The
    seed's weight after the window is ``((lookback - 1) / lookback) ** (warmup -
    lookback)``: about 1e-4 at the default 14 over 140. A window with a missing price
    gives no opinion."""
    n, warm = _int(p, "lookback", 2), _int(p, "warmup", 2)
    if warm < n:
        raise SpecError("rsi needs warmup >= lookback")
    prices = view.prices(warm + 1)
    k = prices.shape[1]
    if prices.shape[0] < warm + 1:
        return np.full(k, np.nan)
    d = np.diff(prices, axis=0)
    ok = np.isfinite(d).all(axis=0)
    d = np.where(np.isfinite(d), d, 0.0)
    gain, loss = np.maximum(d, 0.0), np.maximum(-d, 0.0)
    ag, al = gain[:n].mean(axis=0), loss[:n].mean(axis=0)
    for t in range(n, warm):
        ag = (ag * (n - 1) + gain[t]) / n
        al = (al * (n - 1) + loss[t]) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        rsi = np.where(al > 0, 100.0 - 100.0 / (1.0 + ag / al), np.where(ag > 0, 100.0, 50.0))
    return np.where(ok, rsi, np.nan)


def _low_volatility(view: PITView, p: Params) -> FloatArray:
    lookback = _int(p, "lookback", 2)
    w = view.returns(lookback)
    if w.shape[0] < lookback:
        return np.full(w.shape[1], np.nan)
    enough = np.isfinite(w).sum(axis=0) >= max(2, int(np.ceil(MIN_OBS_FRACTION * lookback)))
    with np.errstate(invalid="ignore"):
        vol = np.nanstd(np.where(enough, w, np.nan), axis=0, ddof=1)
    return -vol


def _feature(view: PITView, p: Params) -> FloatArray:
    sign = float(p.get("sign", 1.0))
    return sign * view.latest(str(p["name"]))


def _feature_percentile(view: PITView, p: Params) -> FloatArray:
    """Where the latest known value of feature ``name`` sits among its values over the
    last ``window`` bars, each as known on its own bar: the mid-rank share ``(below + 0.5 *
    equal) / n`` in (0, 1), counting the current value. A window longer than the data
    makes it "all values known so far". No opinion with fewer than ``min_obs`` known
    values. With a monthly feature on daily bars every month's value appears once per
    day it was current, so the share is weighted by time."""
    window, min_obs = _int(p, "window"), _int(p, "min_obs")
    w = view.window(str(p["name"]), window)
    now = w[-1]
    valid = np.isfinite(w)
    n = valid.sum(axis=0)
    with np.errstate(invalid="ignore"):
        below = (valid & (w < now)).sum(axis=0)
        equal = (valid & (w == now)).sum(axis=0)
    ok = np.isfinite(now) & (n >= min_obs)
    return np.where(ok, (below + 0.5 * equal) / np.maximum(n, 1), np.nan)


def _constant(view: PITView, p: Params) -> FloatArray:
    return np.where(np.isfinite(view.latest("close")), 1.0, np.nan)


SIGNALS: dict[str, SignalDef] = {
    "momentum": SignalDef(
        _momentum,
        lambda p: _int(p, "lookback") + _int(p, "skip", 0),
        lambda p: (),
        {"lookback": 252, "skip": 21},
        "Compounded return over `lookback` bars ending `skip` bars ago.",
    ),
    "reversal": SignalDef(
        _reversal,
        lambda p: _int(p, "lookback"),
        lambda p: (),
        {"lookback": 5},
        "Minus the compounded return over the last `lookback` bars.",
    ),
    "ma_ratio": SignalDef(
        _ma_ratio,
        lambda p: _int(p, "slow"),
        lambda p: (str(p["field"]),) if p.get("field") is not None else (),
        {"fast": 20, "slow": 100},
        "Fast over slow moving average of as-of adjusted closes (or of feature `field`, "
        "if given), minus one.",
    ),
    "rsi": SignalDef(
        _rsi,
        lambda p: _int(p, "warmup", 2) + 1,
        lambda p: (),
        {"lookback": 14, "warmup": 140},
        "Wilder's Relative Strength Index (0 to 100) over `lookback` bars, smoothed over "
        "the last `warmup` price changes; above 70 is the textbook 'overbought'.",
    ),
    "low_volatility": SignalDef(
        _low_volatility,
        lambda p: _int(p, "lookback", 2),
        lambda p: (),
        {"lookback": 60},
        "Minus the standard deviation of returns over `lookback` bars.",
    ),
    "feature": SignalDef(
        _feature,
        lambda p: 1,
        lambda p: (str(p["name"]),),
        {"sign": 1.0},
        "The latest known value of a dataset feature `name`, times `sign`.",
    ),
    "feature_percentile": SignalDef(
        _feature_percentile,
        lambda p: _int(p, "window"),
        lambda p: (str(p["name"]),),
        {"window": 25200, "min_obs": 2520},
        "Where the latest known value of feature `name` sits among its values over the last "
        "`window` bars (0 to 1, mid-rank); needs `min_obs` known values.",
    ),
    "constant": SignalDef(
        _constant,
        lambda p: 1,
        lambda p: (),
        {},
        "One for every instrument with a price: the buy-and-hold baseline.",
    ),
}


_EXTRA: ContextVar[Mapping[str, SignalDef]] = ContextVar("extra_signals", default={})  # noqa: B039

#: Signals defined by higher layers (which may import models), registered by name at
#: import time. This package knows nothing of where they come from.
_PROVIDED: dict[str, SignalDef] = {}


def provide(name: str, definition: SignalDef) -> None:
    """Register a signal defined outside this package (``forecast``, by the research
    layer). A built-in name cannot be replaced."""
    if name in SIGNALS:
        raise ValueError(f"'{name}' is a built-in signal")
    _PROVIDED[name] = definition


def available() -> list[str]:
    return sorted({*SIGNALS, *_PROVIDED})


@contextmanager
def use_signals(extra: Mapping[str, SignalDef]) -> Iterator[None]:
    """Make additional signal definitions resolvable for the duration of the block.

    This is how a sandboxed custom signal (``custom:<hash>``) is offered to the engine:
    the definition is a proxy whose calls go to the sandbox process, so no model-written
    code is ever imported here. The engines package itself knows nothing of the sandbox.
    """
    token = _EXTRA.set({**_EXTRA.get(), **extra})
    try:
        yield
    finally:
        _EXTRA.reset(token)


#: Signals that read a dataset feature named by their ``name`` parameter.
NAMED_FEATURE_SIGNALS = ("feature", "feature_percentile")
#: Optional parameters without a default (left out of the merged parameters when unset,
#: so specs written before they existed keep their hashes).
OPTIONAL_PARAMS: dict[str, set[str]] = {"ma_ratio": {"field"}}


def resolve(spec: SignalSpec) -> tuple[SignalDef, dict[str, ParamValue]]:
    """Look up a signal and merge its defaults with the spec's parameters."""
    definition = SIGNALS.get(spec.name) or _PROVIDED.get(spec.name) or _EXTRA.get().get(spec.name)
    if definition is None:
        raise SpecError(f"unknown signal '{spec.name}'; available: {available()}")
    params = {**definition.defaults, **spec.params}
    unknown = (
        {
            k
            for k in set(spec.params) - set(definition.defaults)
            if not (definition.open_prefixes and k.startswith(definition.open_prefixes))
        }
        - ({"name"} if spec.name in NAMED_FEATURE_SIGNALS else set())
        - OPTIONAL_PARAMS.get(spec.name, set())
    )
    if unknown:
        raise SpecError(f"signal '{spec.name}' has no parameters {sorted(unknown)}")
    if spec.name in NAMED_FEATURE_SIGNALS and "name" not in params:
        raise SpecError(f"signal '{spec.name}' needs a 'name' parameter")
    definition.lookback(params)  # validates parameter types early
    return definition, params


def transform(scores: FloatArray, kind: str) -> FloatArray:
    """Cross-sectional transform applied to valid scores."""
    if kind == "none":
        return scores
    valid = np.isfinite(scores)
    out = np.full_like(scores, np.nan)
    k = int(valid.sum())
    if k == 0:
        return out
    x = scores[valid]
    if kind == "rank":
        order = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(np.float64)
        out[valid] = (order - (k - 1) / 2.0) / max(k - 1, 1)
    elif kind == "zscore":
        sd = x.std(ddof=1) if k > 1 else 0.0
        out[valid] = (x - x.mean()) / sd if sd > 0 else 0.0
    else:
        raise SpecError(f"unknown transform '{kind}'")
    return out
