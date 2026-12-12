# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Bootstrap histories: alternative pasts resampled from an observed panel.

Source: Politis, D. N. and Romano, J. P. (1994), "The Stationary Bootstrap", Journal of
the American Statistical Association 89(428), 1303-1313 (index generation is in
``quantlab.engines.stats.resample``). Automatic block lengths: Politis and White (2004)
with the Patton, Politis and White (2009) correction (``stats.bootstrap``).

Whole rows (dates) are resampled, in blocks of geometric length: every instrument's
return, dollar volume and features on a source date move together. This keeps

* the cross-section: correlations between instruments, and the link between a feature
  and the same bar's (and, inside a block, the following bars') returns;
* serial dependence up to roughly the block length.

It destroys

* **any dependence longer than a block.** A signal that works through an effect ``h``
  bars after it is observed survives a block join only if both bars fall in the same
  block; with expected block length ``b`` a share of about ``(1 - 1/b)^h`` of such links
  survives. The distribution of a real effect across bootstrap histories is therefore
  shrunk towards zero by about that factor, and a strategy built on a 12-month lookback
  is mostly noise on histories resampled with 20-bar blocks. Choose ``block`` at least a
  few times the horizon of the dependence the strategy uses;
* exact dates: calendar effects, named episodes and the true order of regimes.

Blocks must also be much shorter than the sample. The spread of a metric across block
bootstrap histories understates its sampling spread by a share of order ``block / T``
(with 160 bars and blocks of 25 the calibration suite measured a spread 22% too small
and a 90% interval covering 79%). The two requirements - several times the strategy's
horizon, a small fraction of the sample - cannot both be met for slow strategies on
short histories; the result's ``observed_*`` extras next to the bootstrap means show how
much of the effect survived.

What it is for: asking how much a strategy's metrics would vary across histories that
share this panel's cross-sectional and short-run structure - how wide is the range of
Sharpe ratios or drawdowns one history could have shown. It is not a hypothesis test and
its spread is not a substitute for the confidence interval of the registered primary
test.

Automatic block length. For each instrument take the largest of the Politis-White
lengths of its returns, of its absolute returns (volatility clustering, which returns
alone miss) and of each of its features (a persistent feature needs long blocks to stay
persistent); series with fewer than 11 valid values or no variation are skipped. The
panel's block is the arithmetic mean over instruments. As in
``stats.bootstrap.resolve_block`` this is a documented compromise, not an optimality
result: one length must serve all columns because rows are resampled jointly. The rule
knows nothing about the strategy's own horizon, so pass ``block`` explicitly for slow
signals.

Leading rows with no return at all (the first bar of a loaded panel) are dropped from
the pool; the evaluation period keeps its length and the warm-up shrinks by those rows.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import Panel
from quantlab.domain.errors import SpecError
from quantlab.domain.simulation import DEFAULT_QUANTILES, BootstrapSpec
from quantlab.domain.specs import UNRECORDED, BacktestSpec, TrialTicket
from quantlab.engines.backtest.engine import run_backtest
from quantlab.engines.simulate.panels import (
    check_source_panel,
    dollar_volume,
    feature_names,
    rebuild_panel,
)
from quantlab.engines.simulate.result import (
    SimulationResult,
    build_result,
    path_seeds,
    resolve_paths,
)
from quantlab.engines.stats.bootstrap import optimal_block_length
from quantlab.engines.stats.resample import stationary_bootstrap_indices

FloatArray = NDArray[np.float64]
_MIN_OBS_BLOCK = 11

#: Backtest summary entries whose distribution across histories is reported.
BOOTSTRAP_METRICS: tuple[str, ...] = (
    "net_sharpe",
    "net_ann_return",
    "net_ann_volatility",
    "net_max_drawdown",
    "net_max_drawdown_duration",
    "net_total_return",
    "gross_sharpe",
    "gross_ann_return",
    "cost_total_ann",
    "turnover_ann",
)


def _pool_start(ret: FloatArray) -> int:
    """Index of the first row holding at least one return."""
    any_ret = np.isfinite(ret).any(axis=1)
    if not bool(any_ret.any()):
        raise SpecError("the panel holds no returns to resample")
    return int(np.argmax(any_ret))


def automatic_block(panel: Panel) -> float:
    """The automatic expected block length for a panel (rule in the module docstring)."""
    start = _pool_start(panel.raw("ret"))
    ret = panel.raw("ret")[start:]
    series = [ret, np.abs(ret)]
    series.extend(
        panel.raw(name)[start:] for name in feature_names(panel) if not name.startswith("member:")
    )
    lengths: list[float] = []
    for j in range(ret.shape[1]):
        per_series: list[float] = []
        for values in series:
            x = values[:, j]
            x = x[np.isfinite(x)]
            if x.shape[0] >= _MIN_OBS_BLOCK and float(np.ptp(x)) > 0.0:
                per_series.append(optimal_block_length(x))
        if per_series:
            lengths.append(max(per_series))
    if not lengths:
        raise SpecError(
            f"automatic block length needs an instrument with at least {_MIN_OBS_BLOCK} "
            "valid, non-constant returns; pass block explicitly"
        )
    return float(np.mean(lengths))


def bootstrap_indices(
    panel: Panel,
    *,
    block: float,
    seed: int,
    n_paths: int,
    paths: Sequence[int] | None = None,
) -> NDArray[np.int64]:
    """Source-row indices of each requested bootstrap history, ``[len(paths), T_pool]``.

    Path ``i`` uses the ``i``-th child stream of the run seed, so its indices are the
    same whatever other paths are computed with it.
    """
    start = _pool_start(panel.raw("ret"))
    n = panel.n_times - start
    seeds = path_seeds(seed, n_paths)
    ids = resolve_paths(n_paths, paths)
    out = np.empty((len(ids), n), dtype=np.int64)
    for k, i in enumerate(ids):
        rng = np.random.default_rng(seeds[i])
        out[k] = start + stationary_bootstrap_indices(n, block, 1, rng)[0]
    return out


def resampled_panel(panel: Panel, rows: NDArray[np.int64]) -> Panel:
    """The alternative history made of the given source rows, as a point-in-time panel."""
    start = _pool_start(panel.raw("ret"))
    return rebuild_panel(
        panel,
        panel.raw("ret")[rows],
        dollar_volume(panel)[rows],
        {name: panel.raw(name)[rows] for name in feature_names(panel)},
        panel.raw("flagged")[rows],
        first_index=max(0, panel.first_index - start),
    )


def _metrics(panel: Panel, spec: BacktestSpec) -> dict[str, float]:
    summary = run_backtest(panel, spec).summary()
    missing = [m for m in BOOTSTRAP_METRICS if m not in summary]
    if missing:
        raise SpecError(f"the backtest is too short to summarise (no {missing[0]})")
    return {m: summary[m] for m in BOOTSTRAP_METRICS}


def bootstrap_draws(
    panel: Panel,
    spec: BacktestSpec,
    *,
    n_paths: int,
    block: float,
    seed: int,
    paths: Sequence[int] | None = None,
    ticket: TrialTicket = UNRECORDED,
) -> dict[str, FloatArray]:
    """Backtest metrics on the requested bootstrap histories (all of them by default).

    This is the unit of work a worker would run: ``paths`` may be any subset of
    ``range(n_paths)`` in any order, and entry ``k`` of each returned array belongs to
    path ``paths[k]``. Results for a path are bit-identical however the paths are split.
    """
    check_source_panel(panel, ticket, "a bootstrap of histories")
    rows = bootstrap_indices(panel, block=block, seed=seed, n_paths=n_paths, paths=paths)
    out = {m: np.empty(rows.shape[0]) for m in BOOTSTRAP_METRICS}
    for k in range(rows.shape[0]):
        for name, value in _metrics(resampled_panel(panel, rows[k]), spec).items():
            out[name][k] = value
    return out


def bootstrap_backtest(
    panel: Panel,
    spec: BacktestSpec,
    *,
    n_paths: int,
    block: float | None = None,
    seed: int,
    ticket: TrialTicket = UNRECORDED,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> SimulationResult:
    """Distribution of a strategy's metrics across bootstrap histories of ``panel``.

    Each of ``n_paths`` histories is a stationary block bootstrap of the panel's rows
    (expected block length ``block``, automatic when ``None``); the backtest ``spec`` is
    run on each through the point-in-time API. The result reports, for every metric in
    :data:`BOOTSTRAP_METRICS`, the mean, standard deviation and quantiles across
    histories with their Monte Carlo standard errors, and in ``extras`` the block length
    used and the same metrics on the un-resampled history (``observed_*``).

    A row bootstrap destroys every dependence longer than a block (so the distribution of
    a real effect is shrunk towards zero, by about ``(1 - 1/block)^h`` for an effect at
    horizon ``h``) and all exact dates; see the module docstring for what it is for.

    Raises :class:`LedgerError` if ``panel`` holds real data and ``ticket`` is not a
    recorded trial.
    """
    sim = BootstrapSpec(n_paths=n_paths, seed=seed, block=block, quantiles=tuple(quantiles))
    check_source_panel(panel, ticket, "a bootstrap of histories")
    if panel.dataset != spec.dataset:
        raise SpecError(f"panel is for dataset '{panel.dataset}', spec is for '{spec.dataset}'")
    used = float(sim.block) if sim.block is not None else automatic_block(panel)
    draws = bootstrap_draws(
        panel, spec, n_paths=sim.n_paths, block=used, seed=sim.seed, ticket=ticket
    )
    start = _pool_start(panel.raw("ret"))
    observed = _metrics(
        resampled_panel(panel, np.arange(start, panel.n_times, dtype=np.int64)), spec
    )
    extras = {"block": used, "block_automatic": float(sim.block is None)}
    extras.update({f"observed_{name}": value for name, value in observed.items()})
    return build_result(
        sim.kind,
        seed=sim.seed,
        draws=draws,
        quantiles=sim.quantiles,
        extras=extras,
        labels=[
            f"bootstrap histories: dependence beyond about {used:.1f} bars and exact dates "
            "are destroyed",
            "Monte Carlo standard errors measure resampling noise only",
        ],
    )
