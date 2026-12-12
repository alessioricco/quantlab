# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The advance power estimate of a forecast hypothesis against the one its evaluation
measures (ADR 0012), on a GARCH world, at short and long horizons (slow).

The advance figure must not run the candidate, so it can only approximate the standard
error of the benchmark-minus-candidate loss differential. The benchmark-only stand-in
it used before overstated it by about nine times at a 1-day horizon on real data; the
reference pairs (benchmark against two fixed stand-in models, the more cautious figure)
must land between 0.67 and 2.5 times the measured figure at every horizon tested here,
and never further from it than the old proxy. Seeds 3 and 11 gave 0.9 to 2.5 times.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from researchkit import forecast_experiment, forecast_hypothesis, garch, make_ctx

from quantlab.research.evaluate import estimate_power, evaluate
from quantlab.research.hypotheses import HypothesisRegistry

CASES = [
    # (target, horizon, benchmark, candidate, score)
    ("return_quantiles", 1, "historical_quantiles", "fhs_ewma", "quantile_score"),
    ("return_quantiles", 5, "historical_quantiles", "fhs_ewma", "quantile_score"),
    ("return_quantiles", 20, "historical_quantiles", "fhs_ewma", "quantile_score"),
    ("realised_variance", 5, "random_walk", "har", "qlike"),
    ("realised_variance", 20, "random_walk", "har", "qlike"),
    ("realised_variance", 20, "random_walk", "ewma", "qlike"),
]


@pytest.mark.parametrize(("target", "horizon", "bench", "cand", "score"), CASES)
def test_the_advance_estimate_is_close_to_the_measured_one(
    tmp_path: Path, target: str, horizon: int, bench: str, cand: str, score: str
) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=3000, n_assets=2)
    extra: dict[str, object] = {}
    if target == "return_quantiles":
        extra["forecast_type"] = "quantile"
    exp = forecast_experiment(
        ctx,
        ds,
        target=target,
        horizon=horizon,
        benchmark=bench,
        models=[{"name": bench}, {"name": cand}],
        scheme={"min_train": 300, "refit_every": 50},
        **extra,
    )
    spec = forecast_hypothesis(
        ctx,
        ds,
        family=f"power-{target.replace('_', '-')}-{horizon}",
        experiment=exp,
        model=cand,
        score=score,
        minimum_effect=0.01,
        title=f"{cand} beats {bench}",
        claim=f"{cand} has a {score} at least 1% lower than {bench}.",
    )
    before = estimate_power(ctx, spec)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(spec)
    registry.register(hid, user_confirmed=True)
    measured = evaluate(ctx, hid).minimum_detectable_effect
    ratio = before["minimum_detectable_effect"] / measured
    old = before["minimum_detectable_effect_benchmark_only"] / measured
    assert len(before["power_references"]) == 2
    assert 0.67 <= ratio <= 2.5, (ratio, old, before, measured)
    # The reference pair is never further from the measured figure than the old proxy.
    assert abs(ratio - 1.0) <= abs(old - 1.0) + 0.05, (ratio, old)
