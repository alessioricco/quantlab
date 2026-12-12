# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Backtest engine: point-in-time signal -> target weights -> execution -> costs -> returns.

Written in-house so the timing and accounting guarantees can be owned and tested
(docs/05-engines.md):

* **Timing.** A decision at bar ``t`` sees only what was knowable then (it gets a
  ``PITView``) and is executed at the close of bar ``t + lag_bars``; with the default lag
  of one it first earns the return of bar ``t + 2``.
* **Accounting.** Dollar positions and cash are tracked explicitly, and every bar
  satisfies ``nav[t] = nav[t-1] + pnl[t] - costs[t]`` exactly.
* **Missing prices.** An instrument without a price on a bar cannot be traded on it; its
  position is carried at the last valid mark and the bar is counted in ``carried``.
* **Costs** are mandatory inputs: commission, half-spread, square-root market impact,
  short borrow and financing of leverage.
* **The ledger.** Real (non-synthetic) data cannot be run without a recorded trial ticket.

The engine is deterministic: it uses no randomness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import AccessScope, Panel, PITView, load_panel
from quantlab.data.store import DataStore
from quantlab.domain.errors import LedgerError, SpecError
from quantlab.domain.specs import UNRECORDED, BacktestSpec, TrialTicket
from quantlab.engines.backtest import metrics, signals
from quantlab.engines.backtest.portfolio import target_weights

FloatArray = NDArray[np.float64]
COST_COMPONENTS = ("commission", "spread", "impact", "borrow", "financing")


@dataclass
class BacktestResult:
    """Per-period series (one entry per bar of the requested period) and labels."""

    spec_hash: str
    dataset: str
    snapshot: str
    scope: str
    synthetic: bool
    periods_per_year: float
    times: NDArray[np.int64]
    gross: FloatArray  # pnl / previous nav
    net: FloatArray  # nav / previous nav - 1
    nav: FloatArray
    pnl: FloatArray
    turnover: FloatArray  # traded value / nav
    costs: dict[str, FloatArray]  # dollars, by component
    gross_exposure: FloatArray
    net_exposure: FloatArray
    n_positions: FloatArray
    carried: FloatArray  # positions held through a bar with no price
    unfilled: FloatArray  # order value not filled because of the participation cap, / nav
    capital: float
    labels: list[str] = field(default_factory=list)
    weights: FloatArray | None = None  # [T, N] end-of-bar weights, if requested
    instruments: tuple[str, ...] = ()

    @property
    def total_costs(self) -> FloatArray:
        return np.sum([self.costs[c] for c in COST_COMPONENTS], axis=0)

    def summary(self) -> dict[str, float]:
        ppy = self.periods_per_year
        out = {f"net_{k}": v for k, v in metrics.summarise(self.net, ppy).items()}
        g = metrics.summarise(self.gross, ppy)
        out.update(gross_ann_return=g.get("ann_return", 0.0), gross_sharpe=g.get("sharpe", 0.0))
        nav_prev = np.concatenate([[self.capital], self.nav[:-1]])
        for c in COST_COMPONENTS:
            out[f"cost_{c}_ann"] = float((self.costs[c] / nav_prev).mean() * ppy)
        out["cost_total_ann"] = float((self.total_costs / nav_prev).mean() * ppy)
        turn = float(self.turnover.mean())
        out["turnover_ann"] = turn * ppy
        out["avg_gross_exposure"] = float(self.gross_exposure.mean())
        out["avg_net_exposure"] = float(self.net_exposure.mean())
        out["avg_positions"] = float(self.n_positions.mean())
        # One-way turnover of a fully invested book is half the two-way traded value.
        out["avg_holding_period_bars"] = (
            (2.0 * out["avg_gross_exposure"] / turn) if turn > 0 else float("inf")
        )
        out["carried_position_bars"] = float(self.carried.sum())
        out["unfilled_ann"] = float(self.unfilled.mean() * ppy)
        cap = capacity_estimate(self)
        if cap is not None:
            out["capacity_estimate"] = cap
        return out


def capacity_estimate(result: BacktestResult) -> float | None:
    """Capital at which market-impact cost erases half of the return net of all other costs.

    Under the square-root model impact cost as a fraction of capital grows with the
    square root of capital, so with impact rate ``i0`` at the tested capital ``K0`` and
    net-of-other-costs return ``a``: ``K* = K0 * (a / (2 * i0))^2``. This is a first-order
    estimate: it ignores the participation cap and the way capital compounds along the
    path. Returns ``None`` when there is no impact cost in the spec or nothing to erase.
    """
    nav_prev = np.concatenate([[result.capital], result.nav[:-1]])
    impact = float((result.costs["impact"] / nav_prev).mean())
    ex_impact = float(result.net.mean()) + impact
    if impact <= 0 or ex_impact <= 0:
        return None
    return float(result.capital * (ex_impact / (2.0 * impact)) ** 2)


def required_lookback(spec: BacktestSpec) -> int:
    definition, params = signals.resolve(spec.signal)
    need = definition.lookback(params)
    if spec.portfolio.vol_scale_lookback:
        need = max(need, spec.portfolio.vol_scale_lookback)
    if spec.universe.top_n_dollar_volume:
        need = max(need, spec.universe.liquidity_lookback)
    need = max(need, spec.execution.adv_lookback, spec.costs.impact_vol_lookback)
    return need + 1  # one more bar so the first return in the window exists


def load_panel_for(store: DataStore, spec: BacktestSpec, scope: AccessScope) -> Panel:
    """Load exactly the data a spec needs, through the point-in-time API."""
    definition, params = signals.resolve(spec.signal)
    return load_panel(
        store,
        spec.dataset,
        snapshot=spec.snapshot,
        start=spec.period.start,
        end=spec.period.end,
        instruments=spec.universe.instruments,
        features=definition.features(params),
        universes=(spec.universe.universe_id,) if spec.universe.universe_id else (),
        lookback_bars=required_lookback(spec),
        decision_delay=timedelta(minutes=spec.execution.decision_delay_minutes),
        scope=scope,
    )


def _trailing_mean(x: FloatArray, window: int) -> FloatArray:
    """Mean of the ``window`` rows strictly before each row, ignoring NaN (NaN if none)."""
    valid = np.isfinite(x)
    csum = np.cumsum(np.where(valid, x, 0.0), axis=0)
    ccnt = np.cumsum(valid, axis=0).astype(np.float64)
    zero = np.zeros((1, x.shape[1]))
    csum, ccnt = np.vstack([zero, csum]), np.vstack([zero, ccnt])
    t = x.shape[0]
    hi = np.arange(t)
    lo = np.maximum(hi - window, 0)
    s, c = csum[hi] - csum[lo], ccnt[hi] - ccnt[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / c, np.nan)


def _eligible(view: PITView, spec: BacktestSpec) -> NDArray[np.bool_]:
    u = spec.universe
    close = view.latest("close")
    ok = np.isfinite(close)
    if u.universe_id:
        ok &= view.members(u.universe_id)
    if u.min_price is not None:
        ok &= close >= u.min_price
    if spec.exclude_flagged:
        ok &= view.latest("flagged") < 0.5
    if u.top_n_dollar_volume is not None:
        dv = view.window("close", u.liquidity_lookback) * view.window(
            "volume", u.liquidity_lookback
        )
        with np.errstate(invalid="ignore"):
            med = np.where(
                np.isfinite(dv).any(axis=0),
                np.nanmedian(np.where(np.isfinite(dv), dv, np.nan), axis=0),
                np.nan,
            )
        med = np.where(ok, med, np.nan)
        k = int(np.isfinite(med).sum())
        if k > u.top_n_dollar_volume:
            cutoff = np.sort(med[np.isfinite(med)])[-u.top_n_dollar_volume]
            ok &= med >= cutoff
        else:
            ok &= np.isfinite(med)
    return ok


def run_backtest(
    panel: Panel,
    spec: BacktestSpec,
    *,
    ticket: TrialTicket = UNRECORDED,
    keep_weights: bool = False,
) -> BacktestResult:
    """Execute a backtest spec on a pre-loaded panel.

    Raises :class:`LedgerError` if the panel holds real data and ``ticket`` is not a
    recorded trial: there is no way to run real data off the books.
    """
    if not panel.synthetic and not ticket.recorded:
        raise LedgerError(
            "refusing to run a backtest on real data without a trial-ledger entry; "
            "use quantlab.research to run experiments"
        )
    if panel.dataset != spec.dataset:
        raise SpecError(f"panel is for dataset '{panel.dataset}', spec is for '{spec.dataset}'")
    definition, params = signals.resolve(spec.signal)
    score = definition.scorer(params)  # fresh state for this run if the signal has any
    ex, costs = spec.execution, spec.costs
    t_all, n = panel.n_times, panel.n_instruments
    first = panel.first_index
    ppy = panel.periods_per_year

    ret = panel.raw("ret")
    close = panel.raw("close")
    delist = panel.raw("delist") > 0.5
    dollar_volume = close * panel.raw("volume")
    adv = _trailing_mean(dollar_volume, ex.adv_lookback)
    adv = np.where(np.isfinite(adv), adv, dollar_volume)  # first bars: fall back to the bar itself
    need_liquidity = costs.impact_coeff > 0 or ex.participation_cap is not None
    if costs.impact_coeff > 0:
        mean1 = _trailing_mean(ret, costs.impact_vol_lookback)
        mean2 = _trailing_mean(ret * ret, costs.impact_vol_lookback)
        with np.errstate(invalid="ignore"):
            sigma = np.sqrt(np.maximum(mean2 - mean1 * mean1, 0.0))
        sigma = np.where(np.isfinite(sigma), sigma, 0.0)
    else:
        sigma = np.zeros((t_all, n))

    rate_trade = (costs.commission_bps, costs.half_spread_bps)
    borrow_rate = costs.borrow_bps_annual / 1e4 / ppy
    fin_rate = costs.financing_bps_annual / 1e4 / ppy

    m = t_all - first
    out_gross, out_net, out_nav, out_pnl = (np.zeros(m) for _ in range(4))
    out_turn, out_gexp, out_nexp, out_npos, out_carried, out_unfilled = (
        np.zeros(m) for _ in range(6)
    )
    out_costs = {c: np.zeros(m) for c in COST_COMPONENTS}
    out_w = np.zeros((m, n)) if keep_weights else None

    pos = np.zeros(n)
    cash = float(spec.capital)
    nav = float(spec.capital)
    scheduled: dict[int, FloatArray] = {}
    active_target: FloatArray | None = None  # target still being worked (unfilled remainder)

    for t in range(first, t_all):
        k = t - first
        nav_prev = nav
        # 1. Mark to market over (t-1, t]. No price => carried at the last mark.
        r = ret[t]
        have = np.isfinite(r)
        held = pos != 0.0
        out_carried[k] = float((held & ~have).sum())
        r0 = np.where(have, r, 0.0)
        pnl = float(pos @ r0)
        short_value = float(-np.minimum(pos, 0.0).sum())
        long_value = float(np.maximum(pos, 0.0).sum())
        pos = pos * (1.0 + r0)
        if delist[t].any():  # delisted holdings settle into cash at the delisting value
            cash += float(pos[delist[t]].sum())
            pos = np.where(delist[t], 0.0, pos)
        # 2. Holding costs on the positions carried through the bar.
        borrow = short_value * borrow_rate
        financing = max(0.0, long_value - nav_prev) * fin_rate
        cash -= borrow + financing
        nav_pre = float(pos.sum()) + cash

        # 3. Decide (after the close of t), then execute whatever is due at this close.
        if (t - first) % spec.rebalance_every == 0:
            view = panel.view(t)
            scores = signals.transform(score(view, params), spec.signal.transform)
            scores = np.where(_eligible(view, spec), scores, np.nan)
            scheduled[t + ex.lag_bars] = target_weights(scores, spec.portfolio, view)
        if t in scheduled:
            active_target = scheduled.pop(t)

        commission = spread = impact = 0.0
        traded = unfilled_value = 0.0
        if active_target is not None and nav_pre > 0:
            tradable = np.isfinite(close[t])
            if need_liquidity:
                tradable &= np.isfinite(adv[t]) & (adv[t] > 0)
            desired = active_target * nav_pre
            trade = np.where(tradable, desired - pos, 0.0)
            if ex.participation_cap is not None:
                limit = np.where(tradable, ex.participation_cap * adv[t], 0.0)
                capped = np.clip(trade, -limit, limit)
                unfilled_value = float(np.abs(trade - capped).sum())
                trade = capped
            abs_trade = np.abs(trade)
            traded = float(abs_trade.sum())
            if traded > 0:
                commission = traded * rate_trade[0] / 1e4
                spread = traded * rate_trade[1] / 1e4
                if costs.impact_coeff > 0:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        part = np.where(abs_trade > 0, abs_trade / adv[t], 0.0)
                    impact = float(
                        (costs.impact_coeff * sigma[t] * np.sqrt(part) * abs_trade).sum()
                    )
                pos = pos + trade
                cash -= float(trade.sum()) + commission + spread + impact
            if not (ex.carry_unfilled and unfilled_value > 0):
                active_target = None  # filled (or remainder dropped): nothing left to work

        nav = float(pos.sum()) + cash
        out_pnl[k], out_nav[k] = pnl, nav
        out_gross[k] = pnl / nav_prev
        out_net[k] = nav / nav_prev - 1.0
        out_turn[k] = traded / nav_pre if nav_pre > 0 else 0.0
        out_unfilled[k] = unfilled_value / nav_pre if nav_pre > 0 else 0.0
        for name, value in zip(
            COST_COMPONENTS, (commission, spread, impact, borrow, financing), strict=True
        ):
            out_costs[name][k] = value
        if nav > 0:
            out_gexp[k] = float(np.abs(pos).sum()) / nav
            out_nexp[k] = float(pos.sum()) / nav
        out_npos[k] = float((pos != 0.0).sum())
        if out_w is not None and nav > 0:
            out_w[k] = pos / nav
        if nav <= 0:
            break  # ruined: the remaining bars stay at zero return with zero nav

    labels: list[str] = []
    if costs.is_zero:
        labels.append("GROSS: zero costs; cannot support a verdict")
    if ex.lag_bars == 0:
        labels.append("OPTIMISTIC: executes at the same close the signal used")
    if panel.scope != "exploration":
        labels.append(f"scope: {panel.scope}")
    return BacktestResult(
        spec_hash=spec.spec_hash(),
        dataset=panel.dataset,
        snapshot=panel.snapshot,
        scope=panel.scope,
        synthetic=panel.synthetic,
        periods_per_year=ppy,
        times=panel.times[first:],
        gross=out_gross,
        net=out_net,
        nav=out_nav,
        pnl=out_pnl,
        turnover=out_turn,
        costs=out_costs,
        gross_exposure=out_gexp,
        net_exposure=out_nexp,
        n_positions=out_npos,
        carried=out_carried,
        unfilled=out_unfilled,
        capital=float(spec.capital),
        labels=labels,
        weights=out_w,
        instruments=panel.instruments,
    )
