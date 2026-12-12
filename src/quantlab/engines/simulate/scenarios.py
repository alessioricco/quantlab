# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Scenario and stress: run a strategy on a deliberately altered history.

Shocks are applied to the panel's returns (or dollar volume, or the strategy's costs) in
the order listed in the :class:`ScenarioSpec`; the backtest then runs on the altered
panel through the point-in-time API. A scenario is a "what if", not evidence: its result
says how the strategy's accounting responds to the stated change, holding the strategy's
decisions rule fixed. Signals are recomputed on the shocked data, so a return shock also
changes what a price-based signal sees.

Transformations (``W`` is the window, all statistics are over the valid returns of each
instrument inside ``W``; missing returns stay missing):

* **Level**: ``r' = r + shift`` in ``W`` for the chosen instruments. The mean return in
  the window moves by exactly ``shift``; variances and correlations are unchanged.
* **Volatility**: ``r' = m_i + k (r - m_i)`` with ``m_i`` instrument ``i``'s mean in
  ``W``. Standard deviations are multiplied by ``k``; means and correlations are
  unchanged.
* **Correlation**: with ``d_i = r_i - m_i`` and ``c_t`` the cross-sectional mean of the
  ``d_i`` on bar ``t``, form the blend ``b_i = (1 - w) d_i + w c_t``, centre it, and
  rescale it to instrument ``i``'s original standard deviation ``s_i``:
  ``r'_i = m_i + s_i * (b_i - mean(b_i)) / sd(b_i)``. Every instrument keeps its mean and
  variance in ``W`` exactly; every instrument now carries a larger share of the common
  component, so pairwise correlations rise with ``w`` (``w = 0`` changes nothing,
  ``w = 1`` makes all instruments perfectly correlated). The common component is the
  equal-weighted average move, not an estimated factor.
* **Liquidity**: dollar volume in ``W`` is multiplied by ``volume_multiplier``. This
  matters only to a spec with market impact or a participation cap.
* **Cost**: every cost parameter of the strategy is multiplied (``CostSpec.scaled``),
  which is how a spread shock is expressed; it has no window.

**Replay** runs the strategy on a window of the panel's own (shocked) history alone,
starting from flat with the spec's capital, with as many earlier bars as the spec needs
for warm-up (fewer if the window starts near the beginning of the panel).

Results. ``before`` is the strategy on the whole unshocked history; ``after`` is the
scenario. When a scenario has both shocks and a replay window, ``window_before`` is the
unshocked replay window, so the effect of the shocks can be separated from the effect of
looking at that episode. All three run on rebuilt panels (see ``simulate.panels`` for
what a rebuild keeps), so they are comparable with each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import Panel
from quantlab.domain.errors import SpecError
from quantlab.domain.simulation import (
    CorrelationShock,
    CostShock,
    LevelShock,
    LiquidityShock,
    ScenarioSpec,
    VolatilityShock,
)
from quantlab.domain.specs import UNRECORDED, BacktestSpec, TrialTicket
from quantlab.engines.backtest.engine import required_lookback, run_backtest
from quantlab.engines.simulate.panels import (
    check_source_panel,
    dollar_volume,
    feature_names,
    rebuild_panel,
    resolve_window,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ScenarioResult:
    """Backtest summaries without and with the scenario."""

    name: str
    before: dict[str, float]  # whole history, no shocks
    after: dict[str, float]  # the scenario
    window_before: dict[str, float] | None  # the replay window without shocks, if both
    n_bars_before: int
    n_bars_after: int
    labels: list[str] = field(default_factory=list)

    def delta(self) -> dict[str, float]:
        """``after - before`` for every summary entry present in both."""
        return {k: self.after[k] - v for k, v in self.before.items() if k in self.after}


def _columns(panel: Panel, instruments: tuple[str, ...] | None) -> NDArray[np.int64]:
    if instruments is None:
        return np.arange(panel.n_instruments, dtype=np.int64)
    index = {name: i for i, name in enumerate(panel.instruments)}
    missing = sorted(set(instruments) - set(index))
    if missing:
        raise SpecError(f"instruments not in the panel: {missing}")
    return np.array([index[name] for name in instruments], dtype=np.int64)


def _window_stats(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Per-column mean and standard deviation (``ddof=0``) over valid entries; a column
    with no valid entry gets mean 0 and deviation 0."""
    valid = np.isfinite(x)
    count = np.maximum(valid.sum(axis=0), 1)
    mean = np.where(valid, x, 0.0).sum(axis=0) / count
    dev = np.where(valid, x - mean, 0.0)
    return mean, np.sqrt((dev * dev).sum(axis=0) / count)


def apply_level_shock(
    ret: FloatArray, shift: float, lo: int, hi: int, columns: NDArray[np.int64] | None = None
) -> FloatArray:
    """``ret`` with ``shift`` added to rows ``[lo, hi)`` of the chosen columns."""
    out = np.array(ret, dtype=np.float64)
    cols = np.arange(out.shape[1]) if columns is None else columns
    out[lo:hi, cols] = out[lo:hi, cols] + shift
    return out


def apply_volatility_shock(
    ret: FloatArray,
    multiplier: float,
    lo: int,
    hi: int,
    columns: NDArray[np.int64] | None = None,
) -> FloatArray:
    """``ret`` with deviations from each column's window mean scaled by ``multiplier``."""
    out = np.array(ret, dtype=np.float64)
    cols = np.arange(out.shape[1]) if columns is None else columns
    x = out[lo:hi, cols]
    mean, _ = _window_stats(x)
    out[lo:hi, cols] = mean + multiplier * (x - mean)
    return out


def apply_correlation_shock(ret: FloatArray, weight: float, lo: int, hi: int) -> FloatArray:
    """``ret`` with rows ``[lo, hi)`` blended towards the cross-sectional mean, each
    column keeping its window mean and variance (formula in the module docstring)."""
    if not 0.0 <= weight <= 1.0:
        raise SpecError("correlation weight must lie in [0, 1]")
    out = np.array(ret, dtype=np.float64)
    x = out[lo:hi]
    if x.shape[1] < 2:
        raise SpecError("a correlation shock needs at least two instruments")
    valid = np.isfinite(x)
    mean, sd = _window_stats(x)
    dev = np.where(valid, x - mean, 0.0)
    common = dev.sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    blend = np.where(valid, (1.0 - weight) * dev + weight * common[:, None], np.nan)
    blend_mean, blend_sd = _window_stats(blend)
    if bool(((blend_sd <= 0) & (sd > 0)).any()):
        raise SpecError(
            "correlation shock: the blended series of an instrument is constant in the window, "
            "so its variance cannot be preserved"
        )
    scale = np.divide(sd, blend_sd, out=np.zeros_like(sd), where=blend_sd > 0)
    out[lo:hi] = mean + scale * (blend - blend_mean)
    return out


def shocked_inputs(
    panel: Panel, spec: BacktestSpec, scenario: ScenarioSpec
) -> tuple[FloatArray, FloatArray, BacktestSpec]:
    """Returns, dollar volume and strategy spec after the scenario's shocks."""
    ret = np.array(panel.raw("ret"), dtype=np.float64)
    volume = np.array(dollar_volume(panel), dtype=np.float64)
    for shock in scenario.shocks:
        if isinstance(shock, CostShock):
            spec = spec.model_copy(update={"costs": spec.costs.scaled(shock.multiplier)})
            continue
        lo, hi = resolve_window(panel, shock.window)
        if isinstance(shock, LevelShock):
            ret = apply_level_shock(ret, shock.shift, lo, hi, _columns(panel, shock.instruments))
        elif isinstance(shock, VolatilityShock):
            ret = apply_volatility_shock(
                ret, shock.multiplier, lo, hi, _columns(panel, shock.instruments)
            )
        elif isinstance(shock, CorrelationShock):
            ret = apply_correlation_shock(ret, shock.weight, lo, hi)
        elif isinstance(shock, LiquidityShock):
            volume[lo:hi] = volume[lo:hi] * shock.volume_multiplier
    return ret, volume, spec


def _run(
    panel: Panel,
    spec: BacktestSpec,
    ret: FloatArray,
    volume: FloatArray,
    rows: tuple[int, int] | None,
) -> tuple[dict[str, float], int]:
    """Backtest on a rebuilt panel: the whole history, or the replay rows ``[lo, hi)``
    preceded by the warm-up the spec needs."""
    if rows is None:
        start, stop, first = 0, panel.n_times, panel.first_index
    else:
        lo, stop = rows
        start = max(0, lo - required_lookback(spec))
        first = lo - start
    sl = slice(start, stop)
    rebuilt = rebuild_panel(
        panel,
        ret[sl],
        volume[sl],
        {name: panel.raw(name)[sl] for name in feature_names(panel)},
        panel.raw("flagged")[sl],
        first_index=first,
    )
    return run_backtest(rebuilt, spec).summary(), stop - start - first


def run_scenario(
    panel: Panel,
    spec: BacktestSpec,
    scenario: ScenarioSpec,
    *,
    ticket: TrialTicket = UNRECORDED,
) -> ScenarioResult:
    """Run ``spec`` on the panel's history without and with ``scenario``.

    Raises :class:`LedgerError` if ``panel`` holds real data and ``ticket`` is not a
    recorded trial.
    """
    check_source_panel(panel, ticket, f"scenario '{scenario.name}'")
    if panel.dataset != spec.dataset:
        raise SpecError(f"panel is for dataset '{panel.dataset}', spec is for '{spec.dataset}'")
    base_ret = np.array(panel.raw("ret"), dtype=np.float64)
    base_volume = np.array(dollar_volume(panel), dtype=np.float64)
    ret, volume, shocked_spec = shocked_inputs(panel, spec, scenario)
    rows = resolve_window(panel, scenario.replay) if scenario.replay is not None else None
    if rows is not None and rows[1] - rows[0] < 2:
        raise SpecError("a replay window needs at least 2 bars")

    before, n_before = _run(panel, spec, base_ret, base_volume, None)
    after, n_after = _run(panel, shocked_spec, ret, volume, rows)
    window_before: dict[str, float] | None = None
    if rows is not None and scenario.shocks:
        window_before, _ = _run(panel, spec, base_ret, base_volume, rows)
    labels = [f"SCENARIO '{scenario.name}': a what-if on altered data, not evidence"]
    if rows is not None:
        labels.append(f"replay of rows [{rows[0]}, {rows[1]}) of the panel")
    labels.extend(f"shock: {shock.kind}" for shock in scenario.shocks)
    return ScenarioResult(
        name=scenario.name,
        before=before,
        after=after,
        window_before=window_before,
        n_bars_before=n_before,
        n_bars_after=n_after,
        labels=labels,
    )
