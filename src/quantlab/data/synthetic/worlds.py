# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Synthetic markets with known truth (docs/03-methodology.md, "Synthetic data first").

Each generator returns a :class:`SyntheticWorld`: tables in the standard schemas, a data
card flagged ``synthetic=True`` and a ground-truth record. Everything is driven by an
explicit seed. These worlds are what the test-suite runs on, and what a user can run any
experiment against to see whether a method can find an effect of a given size, or how
easily noise is overfit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from quantlab.data import schemas
from quantlab.data.card import DataCard
from quantlab.data.store import DataStore, Manifest

FloatArray = NDArray[np.float64]
Calendar = Literal["business", "daily"]
MARGIN = timedelta(minutes=15)
_US_DAY = 86_400_000_000


@dataclass
class SyntheticWorld:
    card: DataCard
    tables: dict[str, pl.DataFrame]
    truth: dict[str, Any]
    arrays: dict[str, NDArray[Any]] = field(default_factory=dict)  # ground truth, never stored

    def write(self, store: DataStore) -> Manifest:
        return store.write_snapshot(
            self.card, self.tables, adapter="synthetic", source_params=self.card.ground_truth or {}
        )


def session_times(
    n_days: int, *, start: str = "2000-01-03", calendar: Calendar = "business"
) -> NDArray[np.int64]:
    """Session close times (21:00 UTC) as microseconds since the epoch."""
    first = np.datetime64(start, "D")
    if calendar == "business":
        first = np.busday_offset(first, 0, roll="forward")
        days = np.busday_offset(first, np.arange(n_days))
    else:
        days = first + np.arange(n_days)
    return days.astype("datetime64[us]").astype(np.int64) + 21 * 3_600_000_000


def _ts(us: NDArray[np.int64]) -> pl.Series:
    return pl.Series(us, dtype=pl.Int64).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")


def _names(n: int, prefix: str = "A") -> list[str]:
    return [f"{prefix}{i:04d}" for i in range(n)]


def bars_from_returns(
    times: NDArray[np.int64],
    names: list[str],
    ret: FloatArray,
    rng: np.random.Generator,
    *,
    alive: NDArray[np.bool_] | None = None,
    close: FloatArray | None = None,
    volume: FloatArray | None = None,
    base_price: float = 100.0,
) -> pl.DataFrame:
    """Build a bars table whose close-to-close returns equal ``ret`` (or use ``close``)."""
    t, n = ret.shape
    if close is None:
        close = base_price * np.cumprod(1.0 + ret, axis=0)
    prev = np.vstack([close[:1] / (1.0 + ret[:1]), close[:-1]])
    wiggle = np.abs(rng.normal(0.0, 0.002, size=(2, t, n)))
    high = np.maximum(prev, close) * (1.0 + wiggle[0])
    low = np.minimum(prev, close) * (1.0 - wiggle[1])
    if volume is None:
        volume = np.exp(rng.normal(np.log(1e6), 0.5, size=(t, n)))
    mask = np.ones((t, n), dtype=bool) if alive is None else alive
    ti, ii = np.nonzero(mask)
    ev = times[ti]
    return pl.DataFrame(
        {
            "instrument_id": pl.Series(np.array(names)[ii], dtype=pl.String),
            "event_time": _ts(ev),
            "open": prev[ti, ii],
            "high": high[ti, ii],
            "low": low[ti, ii],
            "close": close[ti, ii],
            "volume": volume[ti, ii],
            "knowledge_time": _ts(ev + int(MARGIN / timedelta(microseconds=1))),
        },
        schema=schemas.BARS,
    )


def _feature_frame(
    times: NDArray[np.int64],
    names: list[str],
    item: str,
    values: FloatArray,
    knowledge: NDArray[np.int64],
) -> pl.DataFrame:
    t, n = values.shape
    ti, ii = np.nonzero(np.isfinite(values))
    kt = np.broadcast_to(knowledge[:, None], (t, n)) if knowledge.ndim == 1 else knowledge
    return pl.DataFrame(
        {
            "instrument_id": pl.Series(np.array(names)[ii], dtype=pl.String),
            "event_time": _ts(times[ti]),
            "item": pl.Series([item] * len(ti), dtype=pl.String),
            "value": values[ti, ii],
            "knowledge_time": _ts(kt[ti, ii]),
        },
        schema=schemas.FEATURES,
    )


def _card(
    dataset_id: str, description: str, calendar: Calendar, truth: dict[str, Any], **kw: Any
) -> DataCard:
    return DataCard(
        dataset_id=dataset_id,
        description=description,
        source="quantlab synthetic generator",
        licence="generated; no restrictions",
        asset_class="synthetic",
        periods_per_year=252.0 if calendar == "business" else 365.0,
        knowledge_time_rule="bar close plus 15 minutes (set by the generator)",
        knowledge_time_assumed=False,
        survivorship_free=kw.pop("survivorship_free", True),
        synthetic=True,
        ground_truth=truth,
        **kw,
    )


def iid_world(
    *,
    n_assets: int = 20,
    n_days: int = 1500,
    vol: float = 0.01,
    mean: float = 0.0,
    dist: Literal["normal", "t"] = "normal",
    df: float = 4.0,
    seed: int,
    dataset_id: str = "syn_iid",
    calendar: Calendar = "business",
) -> SyntheticWorld:
    """The null: independent returns with constant mean. Nothing to find."""
    rng = np.random.default_rng(seed)
    if dist == "normal":
        z = rng.standard_normal((n_days, n_assets))
    else:
        z = rng.standard_t(df, size=(n_days, n_assets)) / np.sqrt(df / (df - 2.0))
    ret = mean + vol * z
    times, names = session_times(n_days, calendar=calendar), _names(n_assets)
    truth = {
        "generator": "iid",
        "seed": seed,
        "mean": mean,
        "vol": vol,
        "dist": dist,
        "predictable": False,
    }
    card = _card(dataset_id, "Independent returns; no predictability.", calendar, truth)
    return SyntheticWorld(
        card, {"bars": bars_from_returns(times, names, ret, rng)}, truth, {"ret": ret}
    )


def garch_world(
    *,
    n_assets: int = 5,
    n_days: int = 3000,
    omega: float = 2e-6,
    alpha: float = 0.08,
    beta: float = 0.90,
    seed: int,
    dataset_id: str = "syn_garch",
    calendar: Calendar = "business",
) -> SyntheticWorld:
    """GARCH(1,1) volatility clustering with zero conditional mean: volatility is
    forecastable, returns are not."""
    if alpha + beta >= 1:
        raise ValueError("alpha + beta must be < 1 for a stationary GARCH(1,1)")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_days, n_assets))
    sigma2 = np.empty((n_days, n_assets))
    ret = np.empty((n_days, n_assets))
    sigma2[0] = omega / (1 - alpha - beta)
    ret[0] = np.sqrt(sigma2[0]) * z[0]
    for t in range(1, n_days):
        sigma2[t] = omega + alpha * ret[t - 1] ** 2 + beta * sigma2[t - 1]
        ret[t] = np.sqrt(sigma2[t]) * z[t]
    times, names = session_times(n_days, calendar=calendar), _names(n_assets)
    truth = {
        "generator": "garch11",
        "seed": seed,
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "mean_predictable": False,
        "vol_predictable": True,
    }
    card = _card(
        dataset_id, "GARCH(1,1) returns; volatility clusters, mean is zero.", calendar, truth
    )
    return SyntheticWorld(
        card,
        {"bars": bars_from_returns(times, names, ret, rng)},
        truth,
        {"ret": ret, "sigma2": sigma2},
    )


def factor_world(
    *,
    n_assets: int = 50,
    n_days: int = 1500,
    premia: tuple[float, ...] = (0.0004, 0.0002, 0.0),
    factor_vol: float = 0.008,
    idio_vol: float = 0.015,
    seed: int,
    dataset_id: str = "syn_factor",
    calendar: Calendar = "business",
) -> SyntheticWorld:
    """Linear factor model with known loadings and premia. Loadings are published as
    features ``beta_k``; factor returns as macro series ``factor_k``."""
    rng = np.random.default_rng(seed)
    k = len(premia)
    loadings = rng.normal(0.0, 1.0, size=(n_assets, k))
    f = np.asarray(premia) + factor_vol * rng.standard_normal((n_days, k))
    ret = f @ loadings.T + idio_vol * rng.standard_normal((n_days, n_assets))
    times, names = session_times(n_days, calendar=calendar), _names(n_assets)
    margin = int(MARGIN / timedelta(microseconds=1))
    feats = [
        _feature_frame(times[:1], names, f"beta_{j}", loadings[None, :, j], times[:1] + margin)
        for j in range(k)
    ]
    macro = pl.DataFrame(
        {
            "series_id": pl.Series(
                np.repeat([f"factor_{j}" for j in range(k)], n_days), dtype=pl.String
            ),
            "event_time": _ts(np.tile(times, k)),
            "value": f.T.ravel(),
            "knowledge_time": _ts(np.tile(times + margin, k)),
        },
        schema=schemas.MACRO,
    )
    truth = {
        "generator": "factor",
        "seed": seed,
        "premia": list(premia),
        "factor_vol": factor_vol,
        "idio_vol": idio_vol,
    }
    card = _card(dataset_id, "Linear factor model with known loadings and premia.", calendar, truth)
    tables = {
        "bars": bars_from_returns(times, names, ret, rng),
        "features": pl.concat(feats),
        "macro": macro,
    }
    return SyntheticWorld(card, tables, truth, {"ret": ret, "loadings": loadings, "factors": f})


def planted_signal_world(
    *,
    n_assets: int = 50,
    n_days: int = 1500,
    ic: float = 0.05,
    half_life: float = 5.0,
    vol: float = 0.01,
    seed: int,
    dataset_id: str = "syn_planted",
    calendar: Calendar = "business",
) -> SyntheticWorld:
    """A feature ``signal`` known at the close of day t predicts the return of day t+1
    with cross-sectional correlation ``ic``; the signal decays with the given half-life.

    ``ret[t+1, i] = vol * (ic * s[t, i] + sqrt(1 - ic^2) * eps)`` with ``s`` standard
    normal. ``ic = 0`` gives a world where the feature is pure noise.
    """
    if not -1 < ic < 1:
        raise ValueError("ic must be in (-1, 1)")
    rng = np.random.default_rng(seed)
    phi = 0.5 ** (1.0 / half_life) if half_life > 0 else 0.0
    s = np.empty((n_days, n_assets))
    s[0] = rng.standard_normal(n_assets)
    innov = np.sqrt(1 - phi**2) * rng.standard_normal((n_days, n_assets))
    for t in range(1, n_days):
        s[t] = phi * s[t - 1] + innov[t]
    eps = rng.standard_normal((n_days, n_assets))
    ret = vol * np.sqrt(1 - ic**2) * eps
    ret[1:] += vol * ic * s[:-1]
    times, names = session_times(n_days, calendar=calendar), _names(n_assets)
    margin = int(MARGIN / timedelta(microseconds=1))
    truth = {
        "generator": "planted_signal",
        "seed": seed,
        "ic": ic,
        "half_life": half_life,
        "vol": vol,
        "feature": "signal",
        "horizon_bars": 1,
    }
    card = _card(
        dataset_id, f"Feature 'signal' predicts next-bar returns with IC {ic:g}.", calendar, truth
    )
    tables = {
        "bars": bars_from_returns(times, names, ret, rng),
        "features": _feature_frame(times, names, "signal", s, times + margin),
    }
    return SyntheticWorld(card, tables, truth, {"ret": ret, "signal": s})


def regime_world(
    *,
    n_assets: int = 10,
    n_days: int = 3000,
    mu: tuple[float, float] = (0.0006, -0.0012),
    vol: tuple[float, float] = (0.008, 0.020),
    p_stay: tuple[float, float] = (0.99, 0.97),
    seed: int,
    dataset_id: str = "syn_regime",
    calendar: Calendar = "business",
) -> SyntheticWorld:
    """Two-state Markov regime shared by all assets: drift and volatility switch together."""
    rng = np.random.default_rng(seed)
    state = np.zeros(n_days, dtype=np.int64)
    u = rng.random(n_days)
    for t in range(1, n_days):
        state[t] = state[t - 1] if u[t] < p_stay[state[t - 1]] else 1 - state[t - 1]
    m, v = np.asarray(mu)[state], np.asarray(vol)[state]
    ret = m[:, None] + v[:, None] * rng.standard_normal((n_days, n_assets))
    times, names = session_times(n_days, calendar=calendar), _names(n_assets)
    truth = {
        "generator": "regime",
        "seed": seed,
        "mu": list(mu),
        "vol": list(vol),
        "p_stay": list(p_stay),
    }
    card = _card(dataset_id, "Two-regime drift and volatility; non-stationary.", calendar, truth)
    return SyntheticWorld(
        card,
        {"bars": bars_from_returns(times, names, ret, rng)},
        truth,
        {"ret": ret, "state": state},
    )


def survivorship_world(
    *,
    n_assets: int = 200,
    n_days: int = 1500,
    vol: float = 0.03,
    death_level: float = 0.4,
    recovery: float = 1.0,
    survivors_only: bool = False,
    seed: int,
    dataset_id: str | None = None,
    calendar: Calendar = "business",
) -> SyntheticWorld:
    """Zero-drift assets that are delisted once their price falls below ``death_level``
    times the starting price.

    The full world includes the dead (bars up to death, then a delisting action paying
    ``recovery`` times the last close) and a point-in-time universe ``listed``. With the
    default ``recovery=1`` a holder is paid out at the last price, so the true expected
    return of every asset is exactly zero. With ``survivors_only=True`` the dead are
    omitted entirely, as free data sources do; any positive average return in that
    variant is pure selection bias.
    """
    rng = np.random.default_rng(seed)
    ret = vol * rng.standard_normal((n_days, n_assets))
    price = np.cumprod(1.0 + ret, axis=0)
    below = price < death_level
    died = below.any(axis=0)
    death_idx = np.where(died, below.argmax(axis=0), n_days)  # last traded bar
    alive = np.arange(n_days)[:, None] <= death_idx[None, :]
    times, names = session_times(n_days, calendar=calendar), _names(n_assets)
    keep = ~died if survivors_only else np.ones(n_assets, dtype=bool)
    kept_names = [nm for nm, k in zip(names, keep, strict=True) if k]
    bars = bars_from_returns(times, kept_names, ret[:, keep], rng, alive=alive[:, keep])
    tables: dict[str, pl.DataFrame] = {"bars": bars}
    margin = int(MARGIN / timedelta(microseconds=1))
    if not survivors_only:
        dead = np.nonzero(died & (death_idx < n_days - 1))[0]
        ex = times[death_idx[dead] + 1]
        tables["corporate_actions"] = pl.DataFrame(
            {
                "instrument_id": pl.Series(np.array(names)[dead], dtype=pl.String),
                "ex_date": _ts(ex),
                "kind": pl.Series(["delisting"] * len(dead), dtype=pl.String),
                "value": np.full(len(dead), recovery),
                "knowledge_time": _ts(ex),
            },
            schema=schemas.CORPORATE_ACTIONS,
        )
        end_us = [
            int(times[i + 1]) if d and i < n_days - 1 else None
            for i, d in zip(death_idx, died, strict=True)
        ]
        tables["universe_membership"] = pl.DataFrame(
            {
                "universe_id": pl.Series(["listed"] * n_assets, dtype=pl.String),
                "instrument_id": pl.Series(names, dtype=pl.String),
                "start": _ts(np.full(n_assets, times[0])),
                "end": pl.Series(end_us, dtype=pl.Int64)
                .cast(pl.Datetime("us"))
                .dt.replace_time_zone("UTC"),
                "knowledge_time": _ts(np.full(n_assets, times[0] + margin)),
            },
            schema=schemas.UNIVERSE_MEMBERSHIP,
        )
    truth = {
        "generator": "survivorship",
        "seed": seed,
        "true_mean_return": 0.0,
        "vol": vol,
        "death_level": death_level,
        "recovery": recovery,
        "survivors_only": survivors_only,
        "n_dead": int(died.sum()),
    }
    did = dataset_id or ("syn_survivors_only" if survivors_only else "syn_survivorship")
    card = _card(
        did,
        "Zero-drift assets delisted after large losses"
        + (" (dead names omitted)." if survivors_only else "."),
        calendar,
        truth,
        survivorship_free=not survivors_only,
        survivorship_note="dead instruments were removed by the generator"
        if survivors_only
        else "",
    )
    return SyntheticWorld(card, tables, truth, {"ret": ret, "died": died, "death_idx": death_idx})


def leaky_world(
    *,
    n_assets: int = 20,
    n_days: int = 800,
    vol: float = 0.01,
    seed: int,
    dataset_id: str = "syn_leaky",
    calendar: Calendar = "business",
) -> SyntheticWorld:
    """Independent returns plus a feature ``leak`` whose value for day t is the return of
    day t+1. Its ``knowledge_time`` is, correctly, after the close of day t+1, so through
    the point-in-time API it is worthless; read naively by event time it is a perfect
    forecast. A strategy that earns on it proves the point-in-time layer is broken."""
    rng = np.random.default_rng(seed)
    ret = vol * rng.standard_normal((n_days, n_assets))
    times, names = session_times(n_days, calendar=calendar), _names(n_assets)
    margin = int(MARGIN / timedelta(microseconds=1))
    leak = np.full((n_days, n_assets), np.nan)
    leak[:-1] = ret[1:]
    knowledge = np.empty(n_days, dtype=np.int64)
    knowledge[:-1] = times[1:] + margin
    knowledge[-1] = times[-1] + _US_DAY + margin
    truth = {"generator": "leaky", "seed": seed, "feature": "leak", "predictable": False}
    card = _card(
        dataset_id,
        "Null world with a future-encoding feature knowable only later.",
        calendar,
        truth,
    )
    tables = {
        "bars": bars_from_returns(times, names, ret, rng),
        "features": _feature_frame(times, names, "leak", leak, knowledge),
    }
    return SyntheticWorld(card, tables, truth, {"ret": ret})


def revised_macro_world(
    *,
    n_periods: int = 120,
    first_lag_days: int = 30,
    revision_lag_days: int = 90,
    revision_vol: float = 0.3,
    seed: int,
    dataset_id: str = "syn_macro",
) -> SyntheticWorld:
    """A monthly series published ``first_lag_days`` after the reference period and
    revised once ``revision_lag_days`` after it."""
    rng = np.random.default_rng(seed)
    months = np.datetime64("2000-01", "M") + np.arange(n_periods + 1)
    ends = (
        (months[1:].astype("datetime64[D]") - np.timedelta64(1, "D"))
        .astype("datetime64[us]")
        .astype(np.int64)
    )
    first = 2.0 + rng.standard_normal(n_periods)
    revised = first + revision_vol * rng.standard_normal(n_periods)
    macro = pl.DataFrame(
        {
            "series_id": pl.Series(["growth"] * (2 * n_periods), dtype=pl.String),
            "event_time": _ts(np.concatenate([ends, ends])),
            "value": np.concatenate([first, revised]),
            "knowledge_time": _ts(
                np.concatenate(
                    [ends + first_lag_days * _US_DAY, ends + revision_lag_days * _US_DAY]
                )
            ),
        },
        schema=schemas.MACRO,
    )
    truth = {
        "generator": "revised_macro",
        "seed": seed,
        "first_lag_days": first_lag_days,
        "revision_lag_days": revision_lag_days,
    }
    card = DataCard(
        dataset_id=dataset_id,
        description="Monthly macro series with first prints and one revision.",
        source="quantlab synthetic generator",
        licence="generated; no restrictions",
        asset_class="macro",
        frequency="1mo",
        periods_per_year=12.0,
        knowledge_time_rule="release time set by the generator",
        knowledge_time_assumed=False,
        survivorship_free=True,
        synthetic=True,
        ground_truth=truth,
    )
    return SyntheticWorld(
        card, {"macro": macro}, truth, {"first": first, "revised": revised, "ends": ends}
    )


def microstructure_world(
    *,
    n_assets: int = 10,
    n_days: int = 2000,
    vol: float = 0.01,
    spread: float = 0.004,
    stale_prob: float = 0.0,
    seed: int,
    dataset_id: str = "syn_micro",
    calendar: Calendar = "business",
) -> SyntheticWorld:
    """Efficient prices observed with bid-ask bounce (and optionally stale closes).

    Closes are ``m * (1 + q * spread / 2)`` with ``q = +-1`` at random, which induces
    negative first-order autocorrelation of about ``-(s^2/4) / (vol^2 + s^2/2)`` in
    observed returns (Roll, 1984): a "reversal" that cannot be traded once the spread is
    paid.
    """
    rng = np.random.default_rng(seed)
    m = 100.0 * np.cumprod(1.0 + vol * rng.standard_normal((n_days, n_assets)), axis=0)
    q = rng.choice(np.array([-1.0, 1.0]), size=(n_days, n_assets))
    close = m * (1.0 + q * spread / 2.0)
    volume = np.exp(rng.normal(np.log(1e6), 0.5, size=(n_days, n_assets)))
    if stale_prob > 0:
        stale = rng.random((n_days, n_assets)) < stale_prob
        stale[0] = False
        for t in range(1, n_days):
            close[t] = np.where(stale[t], close[t - 1], close[t])
    ret = np.vstack([np.zeros((1, n_assets)), close[1:] / close[:-1] - 1.0])
    times, names = session_times(n_days, calendar=calendar), _names(n_assets)
    rho = -(spread**2 / 4.0) / (vol**2 + spread**2 / 2.0)
    truth = {
        "generator": "microstructure",
        "seed": seed,
        "vol": vol,
        "spread": spread,
        "stale_prob": stale_prob,
        "implied_autocorrelation": rho,
        "tradable_edge": False,
    }
    card = _card(dataset_id, "Efficient prices observed with bid-ask bounce.", calendar, truth)
    bars = bars_from_returns(times, names, ret, rng, close=close, volume=volume)
    return SyntheticWorld(card, {"bars": bars}, truth, {"ret": ret, "mid": m})
