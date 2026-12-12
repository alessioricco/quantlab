# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The point-in-time API: the only way research code reads market data (decision D3).

Two guarantees are enforced here, structurally rather than by care:

1. **No look-ahead.** A value is visible only once the simulated clock has passed its
   ``knowledge_time``. Signal and model code receives a :class:`PITView` bound to one
   decision time; it cannot advance the clock or see later rows.
2. **The lockbox.** Every read is checked against the dataset's holdout boundary, which
   is read from the store, never supplied by the caller. Exploration scope cannot touch
   the holdout range; only a scope object issued by ``quantlab.research.lockbox`` can.

For speed an engine loads one pre-materialised :class:`Panel` for a whole experiment and
exposes it to signal code through per-date views. The perturbation test in
``tests/data`` verifies that changing data knowable only after time T never changes
anything visible at or before T.

Timing convention. Bar ``t`` has ``event_time`` equal to the bar end (session close). The
decision time for index ``t`` is ``event_time[t] + decision_delay``; a bar is visible at
decision ``t`` iff its ``knowledge_time <= decision_time[t]``.

Returns. ``ret[t]`` is the simple total return from the previous valid close to bar ``t``:
``(close[t] * split_ratio[t] + dividend[t]) / prev_close - 1``. It uses only corporate
actions effective on bar ``t``, so it is point-in-time by construction. Adjusted price
levels are derived from it as of the view's own date (never using later actions).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from quantlab.data.store import DataStore
from quantlab.domain.errors import LockboxViolation, SpecError
from quantlab.domain.timeutil import ensure_utc, from_us, to_us

log = logging.getLogger("quantlab.data.pit")

FloatArray = NDArray[np.float64]
BAR_FIELDS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class Clock:
    """Simulated time, timezone-aware UTC."""

    now: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "now", ensure_utc(self.now))


class AccessScope:
    """Exploration scope: any read reaching the holdout range is refused.

    The only subclass that permits holdout reads lives in ``quantlab.research.lockbox``
    and is constructed from a single-use token; a static test checks nothing else
    subclasses this.
    """

    name = "exploration"

    def authorise(self, dataset: str, holdout_start: datetime, end: datetime) -> None:
        if end >= holdout_start:
            log.warning(
                "lockbox violation: dataset=%s end=%s holdout_start=%s", dataset, end, holdout_start
            )
            raise LockboxViolation(
                f"read of '{dataset}' up to {end.isoformat()} touches the holdout range, which starts "
                f"{holdout_start.isoformat()}. Exploration code cannot read it; a holdout evaluation "
                "needs a registered, promising hypothesis and the user's explicit one-shot approval."
            )


EXPLORATION = AccessScope()


@dataclass(frozen=True)
class Panel:
    """A dense ``[T, N]`` panel of point-in-time data for one experiment.

    Signal and model code never receives a ``Panel``; it receives ``panel.view(t)``.
    Engines use :meth:`raw` for accounting (realised returns, volumes), which is the
    trusted side of the boundary.
    """

    dataset: str
    snapshot: str
    synthetic: bool
    periods_per_year: float
    scope: str
    times: NDArray[np.int64]  # event times, microseconds since epoch
    decision_times: NDArray[np.int64]
    instruments: tuple[str, ...]
    first_index: int  # index of the first bar inside the requested period (after lookback rows)
    _fields: dict[str, FloatArray] = field(repr=False)
    _visible_from: dict[str, NDArray[np.int32]] = field(repr=False)
    _row_visible: dict[str, NDArray[np.int32]] = field(repr=False)

    @property
    def n_times(self) -> int:
        return len(self.times)

    @property
    def n_instruments(self) -> int:
        return len(self.instruments)

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(self._fields)

    def time_at(self, t: int) -> datetime:
        return from_us(int(self.times[t]))

    def raw(self, name: str) -> FloatArray:
        """Full read-only array, for engine accounting only (not for signals or models)."""
        return self._fields[name]

    def view(self, t: int) -> PITView:
        if not 0 <= t < self.n_times:
            raise IndexError(f"decision index {t} outside panel of length {self.n_times}")
        return PITView(self, t)


class PITView:
    """What signal and model code sees: the panel as knowable at one decision time."""

    __slots__ = ("__panel", "__t")

    def __init__(self, panel: Panel, t: int) -> None:
        self.__panel = panel
        self.__t = t

    @property
    def clock(self) -> Clock:
        return Clock(from_us(int(self.__panel.decision_times[self.__t])))

    @property
    def index(self) -> int:
        return self.__t

    @property
    def instruments(self) -> tuple[str, ...]:
        return self.__panel.instruments

    @property
    def periods_per_year(self) -> float:
        return self.__panel.periods_per_year

    def has_field(self, name: str) -> bool:
        return name in self.__panel._fields

    def window(self, name: str, lookback: int) -> FloatArray:
        """The last ``lookback`` rows of a field up to and including the current bar, as
        known now. Values not yet knowable are NaN. Shape ``[min(lookback, t+1), N]``."""
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        p, t = self.__panel, self.__t
        try:
            arr = p._fields[name]
        except KeyError:
            raise SpecError(
                f"field '{name}' is not in the panel; available: {sorted(p._fields)}"
            ) from None
        lo = max(0, t - lookback + 1)
        out = arr[lo : t + 1]
        row_vis = p._row_visible.get(name)
        if row_vis is None or bool((row_vis[lo : t + 1] <= t).all()):
            return out  # base arrays are read-only, so this view is too
        masked = out.copy()
        masked[p._visible_from[name][lo : t + 1] > t] = np.nan
        masked.setflags(write=False)
        return masked

    def latest(self, name: str) -> FloatArray:
        return self.window(name, 1)[-1]

    def returns(self, lookback: int) -> FloatArray:
        return self.window("ret", lookback)

    def prices(self, lookback: int, *, adjust: bool = True) -> FloatArray:
        """Close prices. With ``adjust=True`` earlier prices are adjusted for the corporate
        actions that took effect up to the current bar, and for none after it."""
        close = self.window("close", lookback)
        if not adjust:
            return close
        factor = np.nan_to_num(self.window("adj_factor", lookback), nan=1.0)
        # Price at row s is divided by the product of factors on rows s+1..t.
        cum = np.cumprod(factor[::-1], axis=0)[::-1]
        later = np.vstack([cum[1:], np.ones((1, cum.shape[1]))])
        out = close / later
        out.setflags(write=False)
        return out

    def members(self, universe_id: str) -> NDArray[np.bool_]:
        """Membership of a point-in-time universe as known now."""
        return self.latest(f"member:{universe_id}") > 0.5


def _ffill_rows(a: FloatArray) -> FloatArray:
    """Forward-fill NaNs down each column."""
    valid = np.isfinite(a)
    idx = np.where(valid, np.arange(a.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = np.take_along_axis(a, idx, axis=0)
    out[~np.maximum.accumulate(valid, axis=0)] = np.nan
    return out


def _us(series: pl.Series) -> NDArray[np.int64]:
    return series.dt.epoch("us").to_numpy().astype(np.int64)


def load_panel(
    store: DataStore,
    dataset: str,
    *,
    start: datetime,
    end: datetime,
    snapshot: str | None = None,
    instruments: tuple[str, ...] | list[str] | None = None,
    features: tuple[str, ...] | list[str] = (),
    universes: tuple[str, ...] | list[str] = (),
    lookback_bars: int = 0,
    decision_delay: timedelta = timedelta(hours=1),
    scope: AccessScope = EXPLORATION,
) -> Panel:
    """Materialise the panel for ``[start, end]`` (inclusive), plus ``lookback_bars``
    earlier sessions for signal warm-up.

    Raises :class:`LockboxViolation` if ``end`` reaches the dataset's holdout range and
    ``scope`` does not carry a valid holdout token.
    """
    start, end = ensure_utc(start), ensure_utc(end)
    if end < start:
        raise SpecError("period end is before its start")
    snap = snapshot or store.latest_snapshot(dataset)
    scope.authorise(dataset, store.holdout_start(dataset), end)
    card = store.card(dataset, snap)
    if not store.has_table(dataset, snap, "bars"):
        raise SpecError(f"dataset '{dataset}' has no bars table")

    lf = store._scan(dataset, snap, "bars").filter(pl.col("event_time") <= end)
    if instruments is not None:
        lf = lf.filter(pl.col("instrument_id").is_in(list(instruments)))
    bars = lf.collect()
    names = tuple(sorted(bars["instrument_id"].unique().to_list()))
    if instruments is not None:
        missing = sorted(set(instruments) - set(names))
        if missing:
            raise SpecError(
                f"instruments not in dataset '{dataset}' by {end.isoformat()}: {missing}"
            )
    if bars.height == 0:
        raise SpecError(f"no bars in '{dataset}' up to {end.isoformat()}")
    n = len(names)
    times_us = np.unique(_us(bars["event_time"]))
    t_all = len(times_us)
    i0_period = int(np.searchsorted(times_us, to_us(start), side="left"))
    if i0_period >= t_all:
        raise SpecError(f"no bars in '{dataset}' inside the requested period")
    delay_us = int(decision_delay / timedelta(microseconds=1))
    if delay_us < 0:
        raise SpecError("decision_delay must be non-negative")
    decision_us = times_us + delay_us
    if t_all > 1 and bool((decision_us[:-1] >= times_us[1:]).any()):
        raise SpecError("decision_delay is longer than the bar interval")

    code = {name: i for i, name in enumerate(names)}
    ii = bars["instrument_id"].replace_strict(code, return_dtype=pl.Int32).to_numpy()
    ti = np.searchsorted(times_us, _us(bars["event_time"]))

    def dense(values: NDArray[np.float64], fill: float = np.nan) -> FloatArray:
        out = np.full((t_all, n), fill, dtype=np.float64)
        out[ti, ii] = values
        return out

    fields: dict[str, FloatArray] = {
        name: dense(bars[name].to_numpy().astype(np.float64)) for name in BAR_FIELDS
    }
    flagged = (bars["flag_suspect_return"] | bars["flag_stale"]).to_numpy().astype(np.float64)
    fields["flagged"] = dense(flagged, 0.0)

    # Visibility: first decision index at which each bar is knowable. Cells with no bar
    # hold NaN anyway, so they are marked visible at their own row.
    kt = np.full((t_all, n), 0, dtype=np.int64)
    kt[ti, ii] = _us(bars["knowledge_time"])
    vis = np.searchsorted(decision_us, kt.ravel(), side="left").reshape(t_all, n).astype(np.int32)
    vis = np.maximum(vis, np.arange(t_all, dtype=np.int32)[:, None])

    # Corporate actions effective on each bar.
    split = np.ones((t_all, n))
    dividend = np.zeros((t_all, n))
    delist = np.full((t_all, n), np.nan)
    if store.has_table(dataset, snap, "corporate_actions"):
        ca = (
            store._scan(dataset, snap, "corporate_actions")
            .filter((pl.col("ex_date") <= end) & pl.col("instrument_id").is_in(list(names)))
            .collect()
        )
        if ca.height:
            ci = ca["instrument_id"].replace_strict(code, return_dtype=pl.Int32).to_numpy()
            ct = np.searchsorted(times_us, _us(ca["ex_date"]), side="left")
            kind = ca["kind"].to_numpy()
            val = ca["value"].to_numpy().astype(np.float64)
            ok = ct < t_all
            for k, target in (("split", split), ("dividend", dividend), ("delisting", delist)):
                m = ok & (kind == k)
                target[ct[m], ci[m]] = val[m]

    close = fields["close"]
    prev = np.vstack([np.full((1, n), np.nan), _ffill_rows(close)[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = (close * split + dividend) / prev - 1.0
        adj = np.where(np.isfinite(close) & np.isfinite(prev), (1.0 + ret) * prev / close, 1.0)
    is_delist = np.isfinite(delist) & np.isfinite(prev) & ~np.isfinite(close)
    ret = np.where(is_delist, delist - 1.0, ret)
    fields["ret"] = ret
    fields["adj_factor"] = adj
    fields["delist"] = is_delist.astype(np.float64)

    visible_from: dict[str, NDArray[np.int32]] = {}
    for name in (*BAR_FIELDS, "flagged", "ret", "adj_factor"):
        visible_from[name] = vis

    # Features: the latest value (by event time) known at each decision time.
    if features:
        if not store.has_table(dataset, snap, "features"):
            raise SpecError(f"dataset '{dataset}' has no features table")
        feats = (
            store._scan(dataset, snap, "features")
            .filter(
                pl.col("item").is_in(list(features))
                & pl.col("instrument_id").is_in(list(names))
                & (pl.col("knowledge_time") <= from_us(int(decision_us[-1])))
            )
            .sort(["item", "instrument_id", "knowledge_time", "event_time"])
            .with_columns(_latest=pl.col("event_time").cum_max().over(["item", "instrument_id"]))
            .filter(pl.col("event_time") >= pl.col("_latest"))
            .collect()
        )
        found = set(feats["item"].unique().to_list())
        absent = sorted(set(features) - found)
        if absent:
            raise SpecError(f"features not in dataset '{dataset}': {absent}")
        for item in features:
            out = np.full((t_all, n), np.nan)
            sub = feats.filter(pl.col("item") == item)
            for (inst,), g in sub.partition_by("instrument_id", as_dict=True).items():
                k = _us(g["knowledge_time"])
                v = g["value"].to_numpy()
                pos = np.searchsorted(k, decision_us, side="right") - 1
                col = np.where(pos >= 0, v[np.maximum(pos, 0)], np.nan)
                out[:, code[str(inst)]] = col
            fields[item] = out

    for uid in universes:
        if not store.has_table(dataset, snap, "universe_membership"):
            raise SpecError(f"dataset '{dataset}' has no universe_membership table")
        mem = (
            store._scan(dataset, snap, "universe_membership")
            .filter((pl.col("universe_id") == uid) & pl.col("instrument_id").is_in(list(names)))
            .collect()
        )
        if mem.height == 0:
            raise SpecError(f"universe '{uid}' not in dataset '{dataset}'")
        out = np.zeros((t_all, n))
        a = np.searchsorted(times_us, _us(mem["start"]), side="left")
        k = np.searchsorted(decision_us, _us(mem["knowledge_time"]), side="left")
        ends = mem["end"].dt.epoch("us").to_list()
        mi = mem["instrument_id"].replace_strict(code, return_dtype=pl.Int32).to_numpy()
        for r in range(mem.height):
            b = t_all if ends[r] is None else int(np.searchsorted(times_us, ends[r], side="left"))
            out[max(int(a[r]), int(k[r])) : b, mi[r]] = 1.0
        fields[f"member:{uid}"] = out

    i0 = max(0, i0_period - lookback_bars)
    sliced = {name: np.ascontiguousarray(arr[i0:]) for name, arr in fields.items()}
    for arr in sliced.values():
        arr.setflags(write=False)
    vis_s = np.maximum(vis[i0:] - i0, 0).astype(np.int32)
    vis_s.setflags(write=False)
    row_vis = vis_s.max(axis=1).astype(np.int32)
    return Panel(
        dataset=dataset,
        snapshot=snap,
        synthetic=card.synthetic,
        periods_per_year=card.periods_per_year,
        scope=scope.name,
        times=times_us[i0:],
        decision_times=decision_us[i0:],
        instruments=names,
        first_index=i0_period - i0,
        _fields=sliced,
        _visible_from={name: vis_s for name in visible_from},
        _row_visible={name: row_vis for name in visible_from},
    )


def macro_asof(
    store: DataStore,
    dataset: str,
    clock: Clock,
    *,
    series: tuple[str, ...] | list[str] | None = None,
    snapshot: str | None = None,
    scope: AccessScope = EXPLORATION,
) -> pl.DataFrame:
    """Macro series as known at ``clock``: for each (series, reference period) the latest
    vintage published by then. Revisions published later are invisible."""
    scope.authorise(dataset, store.holdout_start(dataset), clock.now)
    lf = store._scan(dataset, snapshot, "macro").filter(pl.col("knowledge_time") <= clock.now)
    if series is not None:
        lf = lf.filter(pl.col("series_id").is_in(list(series)))
    return (
        lf.sort(["series_id", "event_time", "knowledge_time"])
        .group_by(["series_id", "event_time"], maintain_order=True)
        .last()
        .collect()
    )


def synthetic_panel(
    ret: FloatArray,
    *,
    volume: FloatArray | None = None,
    features: dict[str, FloatArray] | None = None,
    periods_per_year: float = 252.0,
    dataset: str = "memory",
    first_index: int = 0,
    base_price: float = 100.0,
) -> Panel:
    """An in-memory panel built directly from a ``[T, N]`` return matrix.

    For simulation and tests (bootstrap histories, Monte Carlo paths, property-based
    tests) where writing a snapshot per path would be wasteful. The panel is always
    marked synthetic; data from the store can only be loaded with :func:`load_panel`.
    Row ``t`` of a feature is treated as knowable at decision ``t``. NaN returns mean
    "no bar".
    """
    ret = np.asarray(ret, dtype=np.float64)
    if ret.ndim != 2:
        raise SpecError("ret must be a [T, N] array")
    t, n = ret.shape
    have = np.isfinite(ret)
    growth = np.cumprod(1.0 + np.where(have, ret, 0.0), axis=0)
    close = np.where(have, base_price * growth, np.nan)
    vol = np.full((t, n), 1e6) if volume is None else np.asarray(volume, dtype=np.float64)
    fields: dict[str, FloatArray] = {
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": np.where(have, vol, np.nan),
        "ret": ret,
        "adj_factor": np.ones((t, n)),
        "flagged": np.zeros((t, n)),
        "delist": np.zeros((t, n)),
    }
    for name, values in (features or {}).items():
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (t, n):
            raise SpecError(f"feature '{name}' must have shape {(t, n)}")
        fields[name] = arr
    fields = {k: np.array(v, dtype=np.float64) for k, v in fields.items()}
    for arr in fields.values():
        arr.setflags(write=False)
    day_us = 86_400_000_000
    times = np.arange(t, dtype=np.int64) * day_us + 946_684_800_000_000 + 21 * 3_600_000_000
    return Panel(
        dataset=dataset,
        snapshot="memory",
        synthetic=True,
        periods_per_year=periods_per_year,
        scope="synthetic",
        times=times,
        decision_times=times + 3_600_000_000,
        instruments=tuple(f"A{i:04d}" for i in range(n)),
        first_index=first_index,
        _fields=fields,
        _visible_from={},
        _row_visible={},
    )
