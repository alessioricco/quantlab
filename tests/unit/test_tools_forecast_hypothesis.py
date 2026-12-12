# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""A forecast hypothesis through the tool layer (the path the agent and MCP clients use)."""

from __future__ import annotations

from pathlib import Path

from researchkit import forecast_experiment, forecast_hypothesis, garch, make_ctx

from quantlab.tools.core import approve_holdout_request, build_registry

REG = build_registry()


def test_forecast_hypothesis_idea_to_verdict_through_tools(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    spec = forecast_hypothesis(ctx, ds).model_dump(mode="json")

    def call(name: str, **args: object) -> dict:
        return REG.call(ctx, name, args, initiator="mcp:test-client")

    assert call("hypothesis_validate", spec=spec)["valid"] is True
    hid = call("hypothesis_draft", spec=spec)["hypothesis_id"]
    assert call("hypothesis_register", hypothesis_id=hid)["ok"] is False  # needs the user's yes
    assert call("hypothesis_register", hypothesis_id=hid, confirm=True)["status"] == "registered"
    power = call("experiment_estimate_power", hypothesis_id=hid)
    assert power["ok"], power
    assert power["minimum_detectable_effect"] > 0

    # A forecast variant is accepted, counted, and reported by model with its benchmark.
    variant = forecast_experiment(ctx, ds, seed=9).model_dump(mode="json")
    out = call("experiment_run_variant", hypothesis_id=hid, spec=variant)
    assert out["ok"], out
    assert out["comparisons"]
    assert all("skill" in c for c in out["comparisons"])
    # A backtest spec is the wrong kind of variant for a forecast hypothesis.
    wrong = {
        "dataset": ds,
        "period": variant["period"],
        "signal": {"name": "constant"},
        "portfolio": {"rule": "signal_proportional"},
        "costs": {"commission_bps": 1, "half_spread_bps": 1},
    }
    assert call("experiment_run_variant", hypothesis_id=hid, spec=wrong)["ok"] is False

    ev = call("hypothesis_evaluate", hypothesis_id=hid)
    assert ev["ok"], ev
    assert ev["evaluation"]["metric"] == "forecast_skill"
    assert ev["evaluation"]["kind"] == "forecast"
    assert ev["evaluation"]["n_trials"] >= 2  # the variant's candidate and the hypothesis's own
    assert ev["verdict"] == "promising"

    req = call("holdout_request", hypothesis_id=hid)
    assert req["status"] == "pending"
    assert call("hypothesis_get", hypothesis_id=hid)["holdout"] is None  # no tool can spend it
    done = approve_holdout_request(ctx, req["request_id"])
    assert done["holdout"]["verdict"] in ("supported", "inconclusive", "not supported")
    report = call("report_render", hypothesis_id=hid)["report_markdown"]
    for i in range(1, 10):
        assert f"## {i}. " in report
    assert "forecast_skill" in report
    assert "not economic value" in report or "statistical skill" in report
