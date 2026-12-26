# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Live forecasts: the frozen model of an evaluated forecast hypothesis, fitted on all of
its dataset's data, forecasting the dates after the last observation.

The rules are those of docs/adr/0010-live-forecasts.md:

* **Only a model from an evaluated hypothesis.** The hypothesis must be a forecast
  hypothesis with an exploration verdict (any verdict), its experiment unchanged since
  that evaluation. The forecast carries that verdict, and the holdout verdict if any.
* **A separate, recorded access path.** Data is read through a :class:`LiveScope`, never
  through exploration code. Each use writes a row of the ``live_forecast`` table *before*
  any data is read and closes it afterwards, failed or not. That table is not the trial
  ledger, so a live forecast is counted in no family's trial count.
* **The exposure is recorded.** When the read reaches the holdout range, every hypothesis
  of the family on that dataset that has not spent its holdout gets a
  ``holdout_exposed_live`` event (once), and a later holdout check says so.
* **No looking back.** The only output is a forecast made at the last observation, for
  outcomes after it. There is no date argument, and nothing here scores, compares or
  shows past forecasts against outcomes.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np
from scipy import stats

from quantlab.clock import utc_now
from quantlab.data.pit import load_panel
from quantlab.domain.errors import LifecycleError, SpecError
from quantlab.domain.forecast import ModelRef
from quantlab.domain.timeutil import from_us, parse_utc
from quantlab.domain.verdicts import HypothesisStatus
from quantlab.engines.forecast.calibration import (
    VOLATILITY_BANDS,
    pit_values_quantiles,
    quantile_track_record,
    volatility_track_record,
)
from quantlab.engines.forecast.driver import forecast_at, required_history
from quantlab.engines.forecast.interface import Forecaster
from quantlab.engines.forecast.targets import realised_target
from quantlab.models import registry
from quantlab.research import lockbox
from quantlab.research.context import ResearchContext
from quantlab.research.hypotheses import Hypothesis, HypothesisRegistry
from quantlab.research.ledger import code_version

EXPOSURE_EVENT = "holdout_exposed_live"
_EVALUATED = (HypothesisStatus.EVALUATED, HypothesisStatus.HOLDOUT_SPENT)


@dataclass
class LiveForecast:
    """One live forecast. ``forecasts`` holds, per instrument, what the target asks for:
    the expected h-bar return (``return``), the h-bar variance and its annualised
    volatility (``realised_variance``), the probability of a rise (``direction``), or
    the return quantiles and the price levels they imply (``return_quantiles``)."""

    live_id: int
    hypothesis_id: str
    family: str
    dataset: str
    snapshot: str
    model: str
    target: str
    horizon: int
    last_observation: str
    made_at: str
    exploration_verdict: str
    holdout_verdict: str | None
    forecasts: dict[str, dict[str, Any]]
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check(h: Hypothesis) -> None:
    spec = h.spec
    if spec.kind != "forecast" or spec.model is None:
        raise LifecycleError(
            f"{h.hypothesis_id} is a strategy hypothesis; live forecasts come only from "
            "forecast hypotheses"
        )
    if h.status not in _EVALUATED or h.evaluation is None or h.verdict is None:
        raise LifecycleError(
            f"{h.hypothesis_id} is '{h.status}'; a live forecast needs a hypothesis with an "
            "exploration verdict (register it and evaluate it first)"
        )
    if h.frozen_experiment_hash != spec.experiment_hash():
        raise LifecycleError(
            f"the experiment of {h.hypothesis_id} no longer matches the configuration frozen "
            "at its evaluation"
        )


def _mark_exposure(
    ctx: ResearchContext, h: Hypothesis, dataset: str, live_id: int, *, label: str | None = None
) -> None:
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    detail = f"{label or f'live forecast L{live_id}'} read the holdout range of '{dataset}'"
    for other in registry.list():
        if (
            other.family == h.family
            and other.spec.experiment.dataset == dataset
            and other.status is not HypothesisStatus.HOLDOUT_SPENT
            and not any(e["event"] == EXPOSURE_EVENT for e in registry.events(other.hypothesis_id))
        ):
            registry._event(other.hypothesis_id, EXPOSURE_EVENT, detail)


def exposure_note(ctx: ResearchContext, hypothesis_id: str) -> str | None:
    """The sentence a holdout evaluation and a report carry when the holdout range was read
    for live forecasting before the check; None if it never was."""
    for e in HypothesisRegistry(ctx.conn, ctx.store).events(hypothesis_id):
        if e["event"] == EXPOSURE_EVENT:
            return (
                f"the holdout range was read for live forecasting on {e['at'][:10]}, before "
                "this check (docs/adr/0010-live-forecasts.md); the check is weaker for it"
            )
    return None


def _translate(
    target: str, values: Any, levels: tuple[float, ...] | None, close: float, ppy: float, h: int
) -> dict[str, Any]:
    def num(x: float) -> float | None:
        return float(x) if math.isfinite(x) else None

    if target == "return_quantiles":
        assert levels is not None
        q = [num(float(v)) for v in values]
        return {
            "last_close": num(close),
            "quantiles": {f"{lv:g}": v for lv, v in zip(levels, q, strict=True)},
            "price_quantiles": {
                f"{lv:g}": (close * (1.0 + v) if v is not None and math.isfinite(close) else None)
                for lv, v in zip(levels, q, strict=True)
            },
        }
    v = float(values)
    if target == "direction":
        return {"last_close": num(close), "probability_up": num(v)}
    if target == "realised_variance":
        vol = math.sqrt(v * ppy / h) if math.isfinite(v) and v >= 0 else float("nan")
        return {"variance": num(v), "annualised_volatility": num(vol)}
    return {"last_close": num(close), "expected_return": num(v)}


def live_forecast(
    ctx: ResearchContext, hypothesis_id: str, *, initiator: str, model: str | None = None
) -> LiveForecast:
    """Forecast the outcomes after the last observation with a hypothesis's frozen model.

    ``model`` is the hypothesis's candidate (the default) or its benchmark, both part of
    the frozen configuration: when the candidate was not shown to beat the benchmark, the
    benchmark's forecast is the one the evidence supports.

    There is deliberately no date argument: the forecast is made at the last observation
    of the dataset's latest snapshot, so it can never be a value for a date that has
    already been observed, inside the holdout range or anywhere else.
    """
    h = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id)
    _check(h)
    assert h.evaluation is not None
    assert h.verdict is not None
    explo_verdict = str(h.evaluation.get("verdict", h.verdict.value))
    spec = h.spec
    exp = spec.forecast
    assert spec.model is not None
    key = model or spec.model
    if key not in (spec.model, exp.benchmark):
        raise SpecError(
            f"a live forecast uses the hypothesis's candidate '{spec.model}' or its benchmark "
            f"'{exp.benchmark}', not '{key}'"
        )
    ref = next(r for r in exp.models if r.key == key)
    snapshot = ctx.store.latest_snapshot(exp.dataset)
    card = ctx.store.card(exp.dataset, snapshot)
    last = parse_utc(card.coverage["last"])
    holdout_start = ctx.store.holdout_start(exp.dataset)
    made_at = utc_now().isoformat()
    cur = ctx.conn.execute(
        "INSERT INTO live_forecast(made_at, hypothesis_id, family, dataset, snapshot,"
        " experiment_hash, model, target, horizon, last_observation, code_version, seed,"
        " status, initiator) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'started',?)",
        (
            made_at,
            hypothesis_id,
            h.family,
            exp.dataset,
            snapshot,
            spec.experiment_hash(),
            key,
            exp.target,
            exp.horizon,
            last.isoformat(),
            code_version(),
            exp.seed,
            initiator,
        ),
    )
    live_id = cur.lastrowid
    assert live_id is not None
    if last >= holdout_start:
        _mark_exposure(ctx, h, exp.dataset, live_id)
        lockbox._log(
            ctx,
            "live_read",
            dataset=exp.dataset,
            hypothesis_id=hypothesis_id,
            detail=f"L{live_id}",
        )
    scope = lockbox.LiveScope(exp.dataset)
    try:
        forecaster = _build(ref, exp.target)
        panel = load_panel(
            ctx.store,
            exp.dataset,
            snapshot=snapshot,
            start=exp.period.start,
            end=last + timedelta(seconds=1),
            instruments=exp.instruments,
            lookback_bars=required_history(exp, {key: forecaster}),
            scope=scope,
        )
        t = panel.n_times - 1
        values = forecast_at(panel, exp, key, forecaster, t)
        close = panel.raw("close")[t]
        forecasts = {
            inst: _translate(
                exp.target,
                values[i],
                exp.quantile_levels,
                float(close[i]),
                panel.periods_per_year,
                exp.horizon,
            )
            for i, inst in enumerate(panel.instruments)
        }
        as_of = from_us(int(panel.times[t])).isoformat()
    except Exception as exc:
        ctx.conn.execute(
            "UPDATE live_forecast SET status='failed', finished_at=?, error=? WHERE live_id=?",
            (utc_now().isoformat(), f"{type(exc).__name__}: {exc}", live_id),
        )
        raise
    finally:
        scope.close()
    notes = [
        f"made at the last observation ({as_of}) for the next {exp.horizon} bars; "
        "a research forecast, not investment advice",
    ]
    if exp.target in ("direction", "return_quantiles", "return"):
        notes.append("prices are the last close times one plus the forecast return")
    if last >= holdout_start:
        notes.append(
            "fitted on data that includes the holdout range; this exposure is recorded for "
            f"family '{h.family}' (ADR 0010)"
        )
    ctx.conn.execute(
        "UPDATE live_forecast SET status='finished', finished_at=?, forecast=? WHERE live_id=?",
        (utc_now().isoformat(), json.dumps(forecasts), live_id),
    )
    holdout_verdict = (h.holdout or {}).get("verdict")
    return LiveForecast(
        live_id=live_id,
        hypothesis_id=hypothesis_id,
        family=h.family,
        dataset=exp.dataset,
        snapshot=snapshot,
        model=key,
        target=exp.target,
        horizon=exp.horizon,
        last_observation=as_of,
        made_at=made_at,
        exploration_verdict=explo_verdict,
        holdout_verdict=str(holdout_verdict) if holdout_verdict else None,
        forecasts=forecasts,
        notes=notes,
    )


def _build(ref: ModelRef, target: str) -> Forecaster:
    model = registry.build(ref)
    if target not in model.supported_targets:
        raise SpecError(f"model '{ref.name}' does not forecast target '{target}'")
    return model


def list_live(ctx: ResearchContext, hypothesis_id: str | None = None) -> list[dict[str, Any]]:
    """The live-forecast ledger, newest first. It lists forecasts as made; it does not
    compare them with outcomes."""
    sql = "SELECT * FROM live_forecast"
    args: tuple[Any, ...] = ()
    if hypothesis_id is not None:
        sql += " WHERE hypothesis_id=?"
        args = (hypothesis_id,)
    rows = ctx.conn.execute(sql + " ORDER BY live_id DESC", args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["forecast"] = json.loads(d["forecast"]) if d["forecast"] else None
        out.append(d)
    return out


def track_record(
    ctx: ResearchContext, hypothesis_id: str, *, model: str | None = None
) -> dict[str, Any]:
    """How a hypothesis's live forecasts did once their outcomes became known: the
    "honest record of their own" of ADR 0010, for quantile (range) and volatility
    (``realised_variance``) forecasts.

    Each live forecast was made at its last observation, before any of its outcome
    existed. A forecast has matured when the ``horizon`` bars after its last observation
    are in the data; its outcome is the compounded return over those bars, read through
    a :class:`LiveScope` from the dataset's latest snapshot (the same convention as the
    walk-forward driver). Forecasts made more than once from the same last observation
    count once (the earliest). The independent set is chosen greedily in time: a matured
    forecast joins it when its last observation is at least ``horizon`` bars after the
    previous member's, so their outcomes do not overlap. The summary is
    :func:`quantlab.engines.forecast.calibration.quantile_track_record` for quantiles, and
    :func:`~quantlab.engines.forecast.calibration.volatility_track_record` for volatility
    (outcome: the realised variance over the horizon, the target the model was trained
    on, and the compounded return for the bands). Nothing is fitted, chosen or recorded
    as a trial; each read is a ``live_scored`` lockbox event.
    """
    h = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id)
    if h.spec.kind != "forecast":
        raise SpecError(
            f"{hypothesis_id} is a strategy hypothesis; live forecasts and their track record "
            "belong to forecast hypotheses"
        )
    exp = h.spec.forecast
    if exp.target not in ("return_quantiles", "realised_variance"):
        raise SpecError(
            f"{hypothesis_id} forecasts '{exp.target}'; the live track record covers quantile "
            "(range) and volatility forecasts"
        )
    volatility = exp.target == "realised_variance"
    levels = np.asarray(exp.quantile_levels or (), dtype=np.float64)
    keys = [f"{lv:g}" for lv in levels]
    made = [r for r in reversed(list_live(ctx, hypothesis_id)) if r["status"] == "finished"]
    if model is not None:
        made = [r for r in made if r["model"] == model]
    first: dict[tuple[str, str], dict[str, Any]] = {}
    for r in made:  # oldest first, so the earliest of duplicates is kept
        first.setdefault((r["model"], r["last_observation"]), r)
    unique = sorted(first.values(), key=lambda r: (r["model"], r["last_observation"]))
    out: dict[str, Any] = {
        "hypothesis_id": hypothesis_id,
        "dataset": exp.dataset,
        "horizon": exp.horizon,
        "kind": "volatility" if volatility else "quantile",
        "levels": [float(x) for x in levels],
        "n_made": len(made),
        "n_distinct": len(unique),
        "models": {},
    }
    if not unique:
        return out
    snapshot = ctx.store.latest_snapshot(exp.dataset)
    last = parse_utc(ctx.store.card(exp.dataset, snapshot).coverage["last"])
    start = min(parse_utc(r["last_observation"]) for r in unique) - timedelta(days=7)
    lockbox._log(ctx, "live_scored", dataset=exp.dataset, hypothesis_id=hypothesis_id)
    scope = lockbox.LiveScope(exp.dataset)
    try:
        panel = load_panel(
            ctx.store,
            exp.dataset,
            snapshot=snapshot,
            start=start,
            end=last + timedelta(seconds=1),
            instruments=exp.instruments,
            scope=scope,
        )
    finally:
        scope.close()
    realised = realised_target(panel.raw("ret"), exp.target, exp.horizon)
    returns = realised_target(panel.raw("ret"), "return", exp.horizon) if volatility else realised
    ppy = panel.periods_per_year
    row_of = {int(t): i for i, t in enumerate(panel.times)}
    inst_col = {name: i for i, name in enumerate(panel.instruments)}
    step_days = 365.0 / panel.periods_per_year
    for m in sorted({r["model"] for r in unique}):
        ys: list[float] = []
        qs: list[list[float]] = []
        fv: list[float] = []  # volatility: forecast variances
        rs: list[float] = []  # volatility: h-bar returns
        flags: list[bool] = []
        listing: list[dict[str, Any]] = []
        last_member: dict[str, int] = {}
        for r in (x for x in unique if x["model"] == m):
            t_obs = parse_utc(r["last_observation"])
            row = row_of.get(int(t_obs.timestamp() * 1_000_000))
            for inst, f in (r["forecast"] or {}).items():
                y = ret_h = float("nan")
                if row is not None and inst in inst_col:
                    y = float(realised[row, inst_col[inst]])
                    ret_h = float(returns[row, inst_col[inst]])
                if volatility:
                    var_f = f.get("variance")
                    q: list[Any] = []
                    matured = (
                        math.isfinite(y)
                        and math.isfinite(ret_h)
                        and isinstance(var_f, (int, float))
                        and var_f > 0
                    )
                else:
                    var_f = None
                    q = [f["quantiles"].get(k) for k in keys]
                    matured = math.isfinite(y) and all(v is not None for v in q)
                item: dict[str, Any] = {
                    "live_id": r["live_id"],
                    "instrument": inst,
                    "last_observation": r["last_observation"][:10],
                    "matures_about": (t_obs + timedelta(days=exp.horizon * step_days))
                    .date()
                    .isoformat(),
                    "matured": matured,
                }
                if matured and volatility:
                    assert isinstance(var_f, (int, float))
                    sd = math.sqrt(var_f)
                    item["outcome"] = ret_h
                    item["realised_variance"] = y
                    item["forecast_volatility"] = math.sqrt(var_f * ppy / exp.horizon)
                    item["realised_volatility"] = math.sqrt(y * ppy / exp.horizon)
                    item["variance_ratio"] = y / var_f
                    item["inside"] = {
                        f"{b:.3g}": abs(ret_h) <= float(stats.norm.ppf(0.5 + b / 2)) * sd
                        for b in VOLATILITY_BANDS
                    }
                elif matured:
                    qv = np.asarray(q, dtype=np.float64)
                    item["outcome"] = y
                    item["pit"] = float(pit_values_quantiles([y], qv[None, :], levels)[0])
                    item["inside"] = {
                        f"{levels[-1 - j] - levels[j]:g}": bool(qv[j] <= y <= qv[-1 - j])
                        for j in range(len(levels) // 2)
                    }
                if matured:
                    assert row is not None
                    done = from_us(int(panel.times[row + exp.horizon]))
                    item["outcome_on"] = done.date().isoformat()
                    prev = last_member.get(inst)
                    independent = prev is None or row - prev >= exp.horizon
                    if independent:
                        last_member[inst] = row
                    item["independent"] = independent
                    ys.append(y)
                    flags.append(independent)
                    if volatility:
                        fv.append(float(var_f))  # type: ignore[arg-type]
                        rs.append(ret_h)
                    else:
                        qs.append([float(v) for v in q])
                listing.append(item)
        if not ys:
            summary: dict[str, Any] = {"n": 0, "n_independent": 0}
        elif volatility:
            summary = volatility_track_record(ys, fv, rs, independent=np.asarray(flags))
        else:
            summary = quantile_track_record(
                np.asarray(ys), np.asarray(qs), levels, independent=np.asarray(flags)
            )
        pending = [x for x in listing if not x["matured"]]
        out["models"][m] = {
            "summary": summary,
            "n_matured": sum(1 for x in listing if x["matured"]),
            "n_pending": len(pending),
            "next_maturity": min((x["matures_about"] for x in pending), default=None),
            "forecasts": listing,
        }
    return out


__all__ = [
    "EXPOSURE_EVENT",
    "LiveForecast",
    "exposure_note",
    "list_live",
    "live_forecast",
    "track_record",
]
