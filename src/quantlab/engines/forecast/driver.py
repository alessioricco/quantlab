# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Walk-forward forecast evaluation (docs/05-engines.md, "Forecast evaluation engine").

The driver owns the clock. For each model it walks the decision times of the period in
order; every ``refit_every`` decision times it calls ``fit`` with a point-in-time view
bound to that time, and at every decision time it calls ``predict`` with a view bound
to that time. Realised targets are built from the panel on the engine side and are only
used for scoring.

Timing
------
* Decision index ``t`` forecasts the target over bars ``t+1 .. t+h``.
* A fit at ``t_fit`` receives ``panel.view(t_fit)``. The last label it can build is the
  one of decision ``t_fit - h`` (window ends at ``t_fit``), so the gap between the last
  training label and the fit equals the horizon and labels never overlap the forecast.
* The evaluation sample is the decision times ``t0 .. T-1-h`` where
  ``t0 = max(first bar of the period, history needed - 1)`` and ``history needed`` is
  the largest of ``scheme.min_train`` and every model's ``min_history``. All models
  share it. Decision times whose target is not realised inside the panel are not
  evaluated.

Scoring and comparison
----------------------
* A cell (decision time, instrument) is scored only where the realised target is finite
  **and every model produced a forecast**, so all models are compared on the same cells.
  For QLIKE, cells with a non-positive realised variance are also dropped (the loss is
  undefined there); the count is reported in ``labels``.
* Per-period losses are cross-sectional means over the scored cells. Comparison tests
  run on these series, which keeps cross-sectional dependence out of the variance
  estimate.
* Each model is compared with the benchmark by the Diebold-Mariano test with the
  Harvey-Leybourne-Newbold correction and ``horizon = h`` (overlapping h-bar targets
  make the loss differential MA(h-1)). ``dm_p_better`` is the one-sided p-value of
  "the model has lower expected loss than the benchmark".
* When the benchmark is nested in the model (``Forecaster.nests``) and squared error is
  scored, the Clark-West MSPE-adjusted test is also reported, because Diebold-Mariano
  is undersized for nested models. With several instruments the Clark-West adjusted
  differential is computed per cell and averaged cross-sectionally per period.
* The model confidence set of Hansen, Lunde and Nason is computed across all models for
  each score, with the stationary-bootstrap block at least twice the horizon.
* For return targets the out-of-sample R-squared of Campbell and Thompson against the
  benchmark is reported, pooled over scored cells. It is descriptive; significance comes
  from the tests.

The statistics are implemented in ``quantlab.engines.stats.forecast_tests`` and
``quantlab.engines.forecast.scoring``, which cite their sources. None of these tests
corrects for the number of specifications tried: that is the trial ledger's job, and
each spec run on real data is one counted trial.

Hyperparameter tuning. A model with a ``search`` in the spec arrives here as a
``TunedForecaster`` (``quantlab.engines.forecast.tuning``): its ``fit`` chooses among the
grid's configurations by cross-validation inside the training window of the view it is
given, then fits the winner. The driver treats it as any other forecaster, so the
forecasts it scores never feed back into a choice; it only records what was chosen at
each refit (``ForecastResult.tuning``). A tuned model is one model in every comparison.

The ledger. Real (non-synthetic) data cannot be evaluated without a recorded trial
ticket. Determinism: results depend only on the panel, the spec and the forecasters'
parameters; models are processed in sorted key order and each receives a seed derived
from ``spec.seed`` and its key.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import Panel
from quantlab.domain.errors import LedgerError, SpecError
from quantlab.domain.forecast import ForecastSpec
from quantlab.domain.specs import UNRECORDED, TrialTicket
from quantlab.engines.forecast import scoring
from quantlab.engines.forecast.calibration import (
    interval_coverage,
    pit_uniformity_test,
    pit_values_quantiles,
)
from quantlab.engines.forecast.interface import Forecaster, ForecastError
from quantlab.engines.forecast.targets import realised_target
from quantlab.engines.forecast.tuning import TunedForecaster, TunedState, TuningRecord
from quantlab.engines.stats.forecast_tests import (
    clark_west_from_differential,
    diebold_mariano,
    model_confidence_set,
)
from quantlab.engines.stats.types import StatsInputError

FloatArray = NDArray[np.float64]
_NAN = float("nan")


class NothingToScore(SpecError):
    """No (decision, instrument) cell has a forecast from every model and a realised
    target, so nothing can be compared."""


@dataclass(frozen=True)
class Comparison:
    """One model on one score, against the benchmark. NaN where a statistic does not
    apply or could not be computed (``notes`` says why)."""

    model: str
    score: str
    n_periods: int
    mean_loss: float
    benchmark_loss: float
    loss_diff: float  # mean(model loss - benchmark loss); negative = model better
    skill: float  # 1 - mean_loss / benchmark_loss; positive = model better
    diff_ci_low: float  # 95% interval for loss_diff (same standard error as the DM test)
    diff_ci_high: float
    dm_stat: float
    dm_p: float  # two-sided
    dm_p_better: float  # one-sided: the model has lower expected loss than the benchmark
    cw_stat: float  # Clark-West, only when the benchmark is nested in the model (mse)
    cw_p: float  # one-sided: the larger model has lower population MSPE
    mcs_p: float  # model confidence set p-value across all models
    in_mcs: bool
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.__dict__)
        out["notes"] = list(self.notes)
        return out


@dataclass
class ForecastResult:
    """Forecasts, realised targets, losses and comparisons of one walk-forward run.

    Arrays have one row per evaluated decision time (``times`` are the bar-end event
    times, microseconds since the epoch) and one column per instrument.
    """

    spec_hash: str
    dataset: str
    snapshot: str
    scope: str
    synthetic: bool
    periods_per_year: float
    target: str
    horizon: int
    benchmark: str
    models: tuple[str, ...]  # sorted
    scores: tuple[str, ...]
    instruments: tuple[str, ...]
    times: NDArray[np.int64]
    decision_index: NDArray[np.int64]  # row of the panel each decision was made at
    fit_index: NDArray[np.int64]  # panel rows at which models were (re)fitted
    forecasts: dict[str, FloatArray]  # model -> [T, N] ([T, N, Q] for return_quantiles)
    realised: FloatArray  # [T, N]
    losses: dict[str, dict[str, FloatArray]]  # score -> model -> [T] (NaN: nothing scored)
    scored_cells: dict[str, int]  # score -> number of cells scored
    coverage: dict[str, float]  # model -> share of realised cells it forecast
    comparisons: list[Comparison]
    oos_r2: dict[str, float]  # model -> R2_OS vs the benchmark (return targets only)
    labels: list[str] = field(default_factory=list)
    #: tuned model -> configuration chosen and cross-validation losses at each refit
    #: (rows follow ``fit_index``). Empty when no model of the spec carries a search.
    tuning: dict[str, TuningRecord] = field(default_factory=dict)
    #: return_quantiles only: model -> calibration of its quantile forecasts on the
    #: scored cells (hit rate per level, coverage of the outer central interval with
    #: Kupiec's test, PIT uniformity). Pooled over instruments and decision times.
    quantile_calibration: dict[str, dict[str, Any]] = field(default_factory=dict)

    def comparison(self, model: str, score: str) -> Comparison:
        for c in self.comparisons:
            if c.model == model and c.score == score:
                return c
        raise KeyError(f"no comparison for model '{model}' and score '{score}'")

    def summary(self) -> dict[str, float]:
        out: dict[str, float] = {
            "n_periods": float(len(self.times)),
            "n_instruments": float(len(self.instruments)),
            "n_refits": float(len(self.fit_index)),
            "horizon": float(self.horizon),
        }
        for score, n in self.scored_cells.items():
            out[f"{score}.scored_cells"] = float(n)
        for model, cov in self.coverage.items():
            out[f"{model}.coverage"] = cov
        for model, cal in self.quantile_calibration.items():
            out[f"{model}.interval_coverage"] = float(cal["interval_coverage"])
            out[f"{model}.interval_nominal"] = float(cal["interval_nominal"])
            out[f"{model}.interval_kupiec_p"] = float(cal["interval_kupiec_p"])
            out[f"{model}.pit_uniformity_p"] = float(cal["pit_uniformity_p"])
        for c in self.comparisons:
            base = f"{c.model}.{c.score}"
            out[base] = c.mean_loss
            out[f"{base}.mcs_p"] = c.mcs_p
            out[f"{base}.in_mcs"] = float(c.in_mcs)
            if c.model == self.benchmark:
                continue
            out[f"{base}.skill"] = c.skill
            out[f"{base}.loss_diff"] = c.loss_diff
            out[f"{base}.dm_stat"] = c.dm_stat
            out[f"{base}.dm_p"] = c.dm_p
            out[f"{base}.dm_p_better"] = c.dm_p_better
            if np.isfinite(c.cw_stat):
                out[f"{base}.cw_stat"] = c.cw_stat
                out[f"{base}.cw_p"] = c.cw_p
        for model, r2 in self.oos_r2.items():
            out[f"{model}.oos_r2"] = r2
        for model, record in self.tuning.items():
            out.update(record.summary(model))
        return out


def derive_seed(seed: int, key: str) -> int:
    """A per-model seed that depends only on the spec seed and the model key."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def forecast_at(
    panel: Panel, spec: ForecastSpec, key: str, model: Forecaster, t: int
) -> FloatArray:
    """One model's forecast made at decision row ``t`` of ``panel``: fitted on what is
    visible at ``t`` (the scheme's training window) and predicted there, with the
    per-model seed the walk-forward driver uses. Nothing is scored. Shape ``(N,)``, or
    ``(N, Q)`` for quantiles; NaN where the model has no forecast."""
    if not 0 <= t < panel.n_times:
        raise SpecError(f"decision row {t} is outside the panel")
    need = model.min_history(spec)
    if t + 1 < need:
        raise SpecError(f"model '{key}' needs {need} bars of history; {t + 1} are available")
    view = panel.view(t)
    state = model.fit(view, spec, derive_seed(spec.seed, key))
    return _check_forecast(key, spec, model.predict(view, state), panel.n_instruments, t)


def required_history(spec: ForecastSpec, forecasters: dict[str, Forecaster]) -> int:
    """Bars of history needed before the first evaluated decision time."""
    return max([spec.scheme.min_train, *(f.min_history(spec) for f in forecasters.values())])


def _shape(spec: ForecastSpec, n: int) -> tuple[int, ...]:
    """Shape of one decision's forecast: ``(N,)``, or ``(N, Q)`` for quantiles."""
    if spec.target == "return_quantiles":
        assert spec.quantile_levels is not None
        return (n, len(spec.quantile_levels))
    return (n,)


def _check_forecast(key: str, spec: ForecastSpec, out: Any, n: int, t: int) -> FloatArray:
    arr = np.asarray(out, dtype=np.float64)
    want = _shape(spec, n)
    if arr.shape != want:
        raise ForecastError(
            f"model '{key}' returned shape {arr.shape} at decision index {t}, expected {want}"
        )
    if spec.target == "return_quantiles":
        some, every = np.isfinite(arr).any(axis=1), np.isfinite(arr).all(axis=1)
        if bool((some & ~every).any()) or bool(np.isinf(arr).any()):
            raise ForecastError(
                f"model '{key}' returned an incomplete or infinite quantile set at decision "
                f"index {t}; give every level or none (NaN)"
            )
        if bool((np.diff(arr[every], axis=1) < 0.0).any()):
            raise ForecastError(
                f"model '{key}' returned crossing quantiles at decision index {t}; quantiles "
                "must not decrease with the level"
            )
        return arr
    if bool(np.isinf(arr).any()):
        raise ForecastError(f"model '{key}' returned an infinite forecast at decision index {t}")
    ok = arr[np.isfinite(arr)]
    if spec.target == "realised_variance" and bool((ok <= 0.0).any()):
        raise ForecastError(
            f"model '{key}' returned a non-positive variance forecast at decision index {t}; "
            "return NaN where the model has no usable forecast"
        )
    if spec.target == "direction" and bool(((ok < 0.0) | (ok > 1.0)).any()):
        raise ForecastError(
            f"model '{key}' returned a probability outside [0, 1] at decision index {t}"
        )
    return arr


def _cell_losses(
    score: str, y: FloatArray, f: FloatArray, levels: tuple[float, ...] | None = None
) -> FloatArray:
    try:
        return scoring.cell_losses(score, y, f, levels=levels)
    except StatsInputError as exc:
        raise SpecError(str(exc)) from exc


def _period_mean(cells: FloatArray, mask: NDArray[np.bool_]) -> FloatArray:
    """Cross-sectional mean of ``cells`` over ``mask`` per row; NaN for empty rows."""
    count = mask.sum(axis=1)
    total = np.where(mask, cells, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def clark_west_panel(
    realised: FloatArray,
    f_small: FloatArray,
    f_large: FloatArray,
    mask: NDArray[np.bool_],
    horizon: int,
) -> tuple[float, float]:
    """Clark-West statistic and one-sided p-value for ``[T, N]`` forecasts.

    The MSPE-adjusted differential of Clark and West (2007, eq. 2.1),
    ``f = (y - f_small)**2 - [(y - f_large)**2 - (f_small - f_large)**2]``, is computed per
    cell and averaged over the scored instruments of each period; the test is the
    t-ratio of that series on a constant
    (:func:`quantlab.engines.stats.forecast_tests.clark_west_from_differential`). With one
    instrument this reduces to the ordinary test (a unit test checks it).
    """
    adj = (realised - f_small) ** 2 - ((realised - f_large) ** 2 - (f_small - f_large) ** 2)
    d = _period_mean(adj, mask)
    d = d[np.isfinite(d)]
    res = clark_west_from_differential(d, horizon=horizon)
    return res.statistic, res.p_value


def run_forecast_eval(
    panel: Panel,
    spec: ForecastSpec,
    forecasters: dict[str, Forecaster],
    *,
    ticket: TrialTicket = UNRECORDED,
) -> ForecastResult:
    """Walk every forecaster forward over the panel and compare them with the benchmark.

    ``forecasters`` maps each model key of the spec (``ModelRef.key``) to a built model.
    Raises :class:`LedgerError` if the panel holds real data and ``ticket`` is not a
    recorded trial: there is no way to evaluate on real data off the books.
    """
    if not panel.synthetic and not ticket.recorded:
        raise LedgerError(
            "refusing to run a forecast evaluation on real data without a trial-ledger entry; "
            "use quantlab.research to run experiments"
        )
    if panel.dataset != spec.dataset:
        raise SpecError(f"panel is for dataset '{panel.dataset}', spec is for '{spec.dataset}'")
    keys = tuple(sorted(forecasters))
    if set(keys) != set(spec.model_keys):
        raise SpecError(
            f"forecasters {list(keys)} do not match the spec's models {sorted(spec.model_keys)}"
        )
    for key in keys:
        if spec.target not in forecasters[key].supported_targets:
            raise SpecError(f"model '{key}' does not forecast target '{spec.target}'")
    bench = spec.benchmark
    if not forecasters[bench].is_baseline:
        raise SpecError(f"benchmark '{bench}' is not a baseline model")

    h, n = spec.horizon, panel.n_instruments
    need = required_history(spec, forecasters)
    t0 = max(panel.first_index, need - 1)
    t_last = panel.n_times - 1 - h
    if t_last < t0:
        raise SpecError(
            f"no decision time can be evaluated: the models need {need} bars of history and the "
            f"horizon is {h}, but the panel has {panel.n_times} bars with the period starting at "
            f"row {panel.first_index}"
        )
    idx = np.arange(t0, t_last + 1, dtype=np.int64)
    n_t = len(idx)
    realised = np.array(realised_target(panel.raw("ret"), spec.target, h)[idx])
    labels: list[str] = []
    if t0 > panel.first_index:
        labels.append(f"warm-up: first {t0 - panel.first_index} bars of the period not evaluated")
    if h > 1:
        labels.append(f"overlapping {h}-bar targets: tests use horizon={h}")

    # ---------------------------------------------------------------- walk-forward
    refit = spec.scheme.refit_every
    fit_index = idx[::refit].copy()
    forecasts: dict[str, FloatArray] = {}
    tuning: dict[str, TuningRecord] = {}
    for key in keys:
        model = forecasters[key]
        seed = derive_seed(spec.seed, key)
        out = np.full((n_t, *_shape(spec, n)), np.nan)
        state: Any = None
        tuned: list[TunedState] = []
        for j in range(n_t):
            t = int(idx[j])
            view = panel.view(t)
            if j % refit == 0:
                state = model.fit(view, spec, seed)
                if isinstance(state, TunedState):
                    tuned.append(state)
            out[j] = _check_forecast(key, spec, model.predict(view, state), n, t)
        forecasts[key] = out
        if isinstance(model, TunedForecaster):
            # A record of choices already made; nothing below feeds back into them.
            tuning[key] = TuningRecord.collect(model, spec, tuned)
            labels.extend(tuning[key].labels(key))

    # --------------------------------------------------------------------- scoring
    have_y = np.isfinite(realised)
    have_f = np.ones_like(have_y)
    coverage: dict[str, float] = {}
    n_y = int(have_y.sum())
    if n_y == 0:
        raise SpecError("no realised target is available in the evaluation sample")
    for key in keys:
        ok = np.isfinite(forecasts[key])
        if ok.ndim == 3:  # quantiles: a cell is forecast when every level is
            ok = ok.all(axis=-1)
        coverage[key] = float((ok & have_y).sum() / n_y)
        have_f &= ok
    common = have_y & have_f
    if int(common.sum()) < n_y:
        labels.append(
            f"common sample: {n_y - int(common.sum())} of {n_y} cells dropped because at least "
            "one model had no forecast"
        )
    losses: dict[str, dict[str, FloatArray]] = {}
    masks: dict[str, NDArray[np.bool_]] = {}
    scored_cells: dict[str, int] = {}
    for score in spec.scoring:
        mask = common.copy()
        if score == "qlike":
            mask &= np.where(have_y, realised, 1.0) > 0.0
            dropped = int(common.sum() - mask.sum())
            if dropped:
                labels.append(f"qlike: {dropped} cells with zero realised variance not scored")
        if not bool(mask.any()):
            raise NothingToScore(
                f"no cell can be scored with '{score}': no decision has a realised target and a "
                "forecast from every model"
            )
        masks[score] = mask
        scored_cells[score] = int(mask.sum())
        losses[score] = {}
        for key in keys:
            cells = np.full((n_t, n), np.nan)
            cells[mask] = _cell_losses(
                score, realised[mask], forecasts[key][mask], spec.quantile_levels
            )
            losses[score][key] = _period_mean(cells, mask)

    # ----------------------------------------------------------------- comparisons
    comparisons: list[Comparison] = []
    for score in spec.scoring:
        mask = masks[score]
        rows = mask.any(axis=1)
        series = {key: losses[score][key][rows] for key in keys}
        n_rows = int(rows.sum())
        mcs_p: dict[str, float] = dict.fromkeys(keys, _NAN)
        in_mcs: dict[str, bool] = dict.fromkeys(keys, False)
        mcs_note = ""
        if len(keys) >= 2:
            block = float(min(n_rows, max(2, round(n_rows ** (1.0 / 3.0)), 2 * h)))
            try:
                mcs = model_confidence_set(
                    np.column_stack([series[key] for key in keys]),
                    alpha=spec.mcs_alpha,
                    n_boot=spec.mcs_n_boot,
                    block=block,
                    seed=derive_seed(spec.seed, f"mcs:{score}"),
                )
                for i, key in enumerate(keys):
                    mcs_p[key] = float(mcs.p_values[i])
                    in_mcs[key] = i in mcs.included
            except StatsInputError as exc:
                mcs_note = f"model confidence set not computed: {exc}"
        else:
            mcs_note = "model confidence set needs at least two models"
        bench_mean = float(series[bench].mean())
        for key in keys:
            mean = float(series[key].mean())
            notes: list[str] = [mcs_note] if mcs_note else []
            vals: dict[str, float] = dict.fromkeys(
                ("ci_low", "ci_high", "dm_stat", "dm_p", "dm_p_better", "cw_stat", "cw_p"), _NAN
            )
            if key != bench:
                try:
                    two = diebold_mariano(series[key], series[bench], horizon=h)
                    one = diebold_mariano(series[key], series[bench], horizon=h, alternative="less")
                    vals["ci_low"], vals["ci_high"] = two.ci_low, two.ci_high
                    vals["dm_stat"], vals["dm_p"] = two.statistic, two.p_value
                    vals["dm_p_better"] = one.p_value
                    if two.details.get("bartlett_fallback", 0.0) > 0:
                        notes.append("Diebold-Mariano used the Bartlett-kernel fallback")
                except StatsInputError as exc:
                    notes.append(f"Diebold-Mariano not computed: {exc}")
                if bench in forecasters[key].nests:
                    notes.append(
                        "benchmark is nested in this model: Diebold-Mariano is undersized, "
                        "use Clark-West"
                    )
                    if score == "mse":
                        try:
                            stat, p = clark_west_panel(
                                realised, forecasts[bench], forecasts[key], mask, h
                            )
                            vals["cw_stat"], vals["cw_p"] = stat, p
                        except StatsInputError as exc:
                            notes.append(f"Clark-West not computed: {exc}")
            comparisons.append(
                Comparison(
                    model=key,
                    score=score,
                    n_periods=n_rows,
                    mean_loss=mean,
                    benchmark_loss=bench_mean,
                    loss_diff=mean - bench_mean,
                    skill=1.0 - mean / bench_mean if bench_mean > 0 else _NAN,
                    diff_ci_low=vals["ci_low"],
                    diff_ci_high=vals["ci_high"],
                    dm_stat=vals["dm_stat"],
                    dm_p=vals["dm_p"],
                    dm_p_better=vals["dm_p_better"],
                    cw_stat=vals["cw_stat"],
                    cw_p=vals["cw_p"],
                    mcs_p=mcs_p[key],
                    in_mcs=in_mcs[key],
                    notes=tuple(notes),
                )
            )

    oos: dict[str, float] = {}
    if spec.target == "return":
        y = realised[common]
        for key in keys:
            if key == bench:
                continue
            try:
                oos[key] = scoring.oos_r2(y, forecasts[key][common], forecasts[bench][common])
            except StatsInputError:
                oos[key] = _NAN

    quantile_calibration: dict[str, dict[str, Any]] = {}
    if spec.target == "return_quantiles":
        assert spec.quantile_levels is not None
        levels = np.asarray(spec.quantile_levels)
        y = realised[common]
        for key in keys:
            quantile_calibration[key] = _quantile_calibration(y, forecasts[key][common], levels)
        labels.append(
            "quantile calibration is pooled over instruments and decision times"
            + (f"; overlapping {h}-bar outcomes make its tests optimistic" if h > 1 else "")
        )

    return ForecastResult(
        spec_hash=spec.spec_hash(),
        dataset=panel.dataset,
        snapshot=panel.snapshot,
        scope=panel.scope,
        synthetic=panel.synthetic,
        periods_per_year=panel.periods_per_year,
        target=spec.target,
        horizon=h,
        benchmark=bench,
        models=keys,
        scores=tuple(spec.scoring),
        instruments=panel.instruments,
        times=panel.times[idx].copy(),
        decision_index=idx,
        fit_index=fit_index,
        forecasts=forecasts,
        realised=realised,
        losses=losses,
        scored_cells=scored_cells,
        coverage=coverage,
        comparisons=comparisons,
        oos_r2=oos,
        labels=labels,
        tuning=tuning,
        quantile_calibration=quantile_calibration,
    )


def _quantile_calibration(y: FloatArray, q: FloatArray, levels: FloatArray) -> dict[str, Any]:
    """Calibration of quantile forecasts ``q`` ([cells, Q]) of outcomes ``y``."""
    hit = {f"{lv:g}": float(np.mean(y <= q[:, k])) for k, lv in enumerate(levels)}
    nominal = float(levels[-1] - levels[0])
    try:
        cov = interval_coverage(y, q[:, 0], q[:, -1], nominal)
        cover, kupiec = float(cov.estimate), float(cov.p_value)
    except StatsInputError:
        cover, kupiec = _NAN, _NAN
    try:
        pit_p = float(pit_uniformity_test(pit_values_quantiles(y, q, levels)).p_value)
    except StatsInputError:
        pit_p = _NAN
    return {
        "hit_rate": hit,
        "interval_nominal": nominal,
        "interval_coverage": cover,
        "interval_kupiec_p": kupiec,
        "pit_uniformity_p": pit_p,
    }
