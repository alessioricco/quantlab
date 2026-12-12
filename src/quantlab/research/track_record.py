# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""How a recorded run's quantile forecasts did, period by period.

A descriptive review of a finished, recorded forecast-evaluation run: its stored forecasts
and outcomes are re-read and summarised by calendar year with
:func:`quantlab.engines.forecast.calibration.quantile_track_record`. Nothing is fitted,
selected or re-run, so no trial is spent; the run's own data scope applies (an
exploration run holds no holdout data). The same summary is meant for the record of
live forecasts once their outcomes are known.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from quantlab.domain.errors import SpecError
from quantlab.domain.timeutil import from_us
from quantlab.engines.forecast.calibration import quantile_track_record
from quantlab.research.context import ResearchContext
from quantlab.research.forecast_runner import load_forecast_result


def calibration_by_year(
    ctx: ResearchContext, trial_id: int, model: str | None = None
) -> dict[str, Any]:
    """``{"trial_id", "target", "horizon", "levels", "models": {model: [rows]}}`` where
    each row is one calendar year of decision times (and a last row, ``"all"``) with the
    fields of :func:`quantile_track_record`. Each instrument is summarised separately
    and pooled in the rows; the independent subset takes every ``horizon``-th decision
    of each instrument within the year."""
    result = load_forecast_result(ctx, trial_id)
    if result.target != "return_quantiles":
        raise SpecError(
            f"run T{trial_id:06d} forecasts '{result.target}'; this review is for quantile forecasts"
        )
    spec = ctx.conn.execute("SELECT spec FROM trial WHERE trial_id=?", (trial_id,)).fetchone()
    levels = json.loads(spec["spec"]).get("quantile_levels") if spec else None
    if not levels:
        raise SpecError(f"run T{trial_id:06d} has no recorded quantile levels")
    lv = np.asarray(levels, dtype=np.float64)
    models = [model] if model else list(result.models)
    for m in models:
        if m not in result.forecasts:
            raise SpecError(f"run T{trial_id:06d} has no model '{m}' (has {list(result.models)})")
    years = np.array([from_us(int(t)).year for t in result.times])
    out: dict[str, Any] = {
        "trial_id": trial_id,
        "target": result.target,
        "horizon": result.horizon,
        "levels": [float(x) for x in lv],
        "instruments": list(result.instruments),
        "models": {},
    }
    groups = [(str(y), years == y) for y in sorted(set(years.tolist()))]
    groups.append(("all", np.ones_like(years, dtype=bool)))
    for m in models:
        rows = []
        for label, mask in groups:
            ys, qs = [], []
            for i in range(len(result.instruments)):
                ys.append(result.realised[mask, i])
                qs.append(result.forecasts[m][mask, i, :])
            # Pool instruments by concatenating their independent subsets: summarise each
            # instrument's rows with the same step, then combine the counts.
            parts = [
                quantile_track_record(y, q, lv, step=result.horizon)
                for y, q in zip(ys, qs, strict=True)
            ]
            row = _pool(parts) if len(parts) > 1 else parts[0]
            row["period"] = label
            rows.append(row)
        out["models"][m] = rows
    return out


def _pool(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Pooled view of several instruments' summaries (counts added, rates weighted)."""
    n = sum(p["n"] for p in parts)
    out: dict[str, Any] = {
        "n": n,
        "n_independent": sum(p["n_independent"] for p in parts),
        "step": parts[0]["step"],
        "pooled_instruments": len(parts),
    }
    if n == 0:
        return out
    live = [p for p in parts if p["n"]]

    def wmean(key: str) -> float:
        return float(sum(p[key] * p["n"] for p in live) / n)

    out["hit_rate"] = {
        k: float(sum(p["hit_rate"][k] * p["n"] for p in live) / n) for k in live[0]["hit_rate"]
    }
    for key in ("below_lowest", "above_highest", "quantile_score"):
        out[key] = wmean(key)
    for key in ("below_lowest_independent", "above_highest_independent"):
        out[key] = sum(p[key] for p in live)
    out["intervals"] = {
        k: {
            "nominal": live[0]["intervals"][k]["nominal"],
            "coverage": float(sum(p["intervals"][k]["coverage"] * p["n"] for p in live) / n),
        }
        for k in live[0]["intervals"]
    }
    return out
