# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Simulation tools: closed schemas, bounded inputs, one counted look per spec, and
structured errors (docs/06-agent.md; docs/adr/0003-trial-counting.md)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from researchkit import experiment, make_ctx, planted
from toydata import make_bars, make_card

from quantlab.domain.specs import PortfolioSpec, SignalSpec
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger
from quantlab.tools import simulation_tools
from quantlab.tools.core import build_registry
from quantlab.tools.registry import ToolRegistry

NAMES = [
    "simulate_bootstrap",
    "simulate_cost_sweep",
    "simulate_family_overfitting",
    "simulate_monte_carlo",
    "simulate_overfitting",
    "simulate_scenario",
]


def fresh() -> ToolRegistry:
    registry = ToolRegistry()
    simulation_tools.register(registry)
    return registry


REG = fresh()


def setup(tmp_path: Path) -> tuple[ResearchContext, dict[str, Any]]:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, ic=0.08, n_days=320, n_assets=8)
    return ctx, experiment(ctx, ds).model_dump(mode="json")


def call(ctx: ResearchContext, name: str, **args: Any) -> dict[str, Any]:
    out = REG.call(ctx, name, args, initiator="mcp:test-client")
    json.dumps(out, allow_nan=False)  # every result is plain JSON, no NaN or infinity
    return out


def test_tools_register_with_closed_schemas_and_honest_descriptions() -> None:
    assert REG.names() == NAMES
    schemas = {s["name"]: s for s in REG.schemas(mcp_only=True)}
    assert sorted(schemas) == NAMES
    for name, s in schemas.items():
        assert len(s["description"]) > 80
        assert "Caveat" in s["description"]
        assert s["input_schema"].get("additionalProperties") is False
        text = json.dumps(s["input_schema"]).lower()
        for banned in ("path", "sql", "url", "command", "file"):
            assert f'"{banned}"' not in text, (name, banned)
    effects = {name: (s["side_effect"], s["cost"]) for name, s in schemas.items()}
    assert effects["simulate_overfitting"] == ("read", "instant")
    assert effects["simulate_family_overfitting"] == ("read", "instant")
    for name in ("simulate_bootstrap", "simulate_scenario", "simulate_cost_sweep"):
        assert effects[name] == ("spend-trial", "job")
        assert "costs one trial if the spec is new in the family" in schemas[name]["description"]
    assert effects["simulate_monte_carlo"] == ("spend-trial", "job")
    assert "costs no trial" in schemas["simulate_overfitting"]["description"]
    assert "shrinks real effects" in schemas["simulate_bootstrap"]["description"]
    assert "Monte Carlo standard errors" in schemas["simulate_monte_carlo"]["description"]
    # Path counts are bounded in the schema a calling model sees.
    for name in NAMES:
        if name in ("simulate_scenario", "simulate_cost_sweep"):
            continue
        assert schemas[name]["input_schema"]["properties"]["n_paths"]["maximum"] == 5000

    with pytest.raises(ValueError, match="already registered"):
        simulation_tools.register(REG)


def test_tools_sit_beside_the_core_tools_without_clashing() -> None:
    core = build_registry()
    if "simulate_bootstrap" not in core.names():
        simulation_tools.register(core)  # raises on any name clash
    assert set(NAMES) <= set(core.names())
    for s in core.schemas(mcp_only=True):
        if s["name"] in NAMES:
            assert s["input_schema"].get("additionalProperties") is False


def test_pure_overfitting_demonstration_needs_no_data(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    out = call(
        ctx,
        "simulate_overfitting",
        n_trials=20,
        n_obs=500,
        observed_sharpe=1.3,
        n_paths=300,
        seed=1,
    )
    assert out["ok"] is True
    assert out["simulation"] == "overfitting_null"
    m = out["metrics"]["max_sharpe"]
    assert m["max_sharpe_mean"] > 0.8  # the best of 20 skill-less backtests looks good
    assert 0 < m["max_sharpe_mean_mcse"] < 0.1
    assert out["extras"]["analytical_expected_max"] == pytest.approx(m["max_sharpe_mean"], abs=0.2)
    assert out["extras"]["p_value"] > 0.3  # a Sharpe of 1.3 is unremarkable among 20
    assert out["extras"]["p_value_mcse"] > 0
    assert "disclaimer" in out
    assert Ledger(ctx.conn).list() == []
    assert (
        call(ctx, "simulate_overfitting", n_trials=20, n_obs=500, n_paths=300, seed=1)["metrics"]
        == out["metrics"]
    )  # seeded


def test_each_data_tool_end_to_end_costs_one_trial_in_total(tmp_path: Path) -> None:
    ctx, spec = setup(tmp_path)
    ledger = Ledger(ctx.conn)

    boot = call(ctx, "simulate_bootstrap", spec=spec, family="sim", n_paths=6, block=5, seed=1)
    assert boot["ok"] is True, boot
    assert boot["reused"] is False
    assert boot["trial_counted_now"] is True
    assert boot["family_trials"] == 1
    assert boot["run_id"] == f"T{boot['trial_id']:06d}"
    assert boot["scope"] == "exploration"
    assert boot["n_paths"] == 6
    assert boot["metrics"]["net_sharpe"]["net_sharpe_mean_mcse"] > 0
    assert "observed_net_sharpe" in boot["extras"]
    assert boot["synthetic"] is True
    assert boot["limitations"] == ctx.store.card("syn_planted").limitations()
    assert "not investment advice" in boot["disclaimer"]
    row = ledger.get(boot["trial_id"])
    assert (row["status"], row["initiator"]) == ("finished", "mcp:test-client")

    scenario = call(
        ctx,
        "simulate_scenario",
        spec=spec,
        family="sim",
        scenario={
            "name": "cost-and-vol",
            "shocks": [
                {"kind": "volatility", "multiplier": 2.0, "window": {"start": 20, "end": 120}},
                {"kind": "cost", "multiplier": 4.0},
            ],
        },
    )
    assert scenario["ok"] is True, scenario
    assert scenario["trial_id"] == boot["trial_id"]
    assert scenario["reused"] is True
    assert scenario["trial_counted_now"] is False
    assert scenario["after"]["cost_total_ann"] > scenario["before"]["cost_total_ann"]
    assert scenario["delta"]["net_ann_return"] == pytest.approx(
        scenario["after"]["net_ann_return"] - scenario["before"]["net_ann_return"]
    )
    assert scenario["limitations"] == boot["limitations"]

    sweep = call(
        ctx, "simulate_cost_sweep", spec=spec, family="sim", cost_multiples=[0, 1, 50, 400]
    )
    assert sweep["ok"] is True, sweep
    assert sweep["trial_id"] == boot["trial_id"]
    assert [r["cost_multiple"] for r in sweep["table"]] == [0.0, 1.0, 50.0, 400.0]
    net = [r["net_ann_return"] for r in sweep["table"]]
    assert net == sorted(net, reverse=True)
    (be,) = sweep["break_even"]
    assert be["status"] == "crossed"
    assert 1.0 < be["cost_multiple"] < 400.0
    assert any("capital has no effect" in s for s in sweep["labels"])

    mc = call(
        ctx,
        "simulate_monte_carlo",
        spec=spec,
        family="sim",
        process="student_t",
        horizon=60,
        n_paths=200,
        seed=2,
    )
    assert mc["ok"] is True, mc
    assert mc["trial_id"] == boot["trial_id"]
    assert mc["process"]["kind"] == "student_t"
    assert mc["horizon"] == 60
    assert "net returns" in mc["fitted_to"]
    assert mc["metrics"]["max_drawdown"]["max_drawdown_q95_mcse"] >= 0
    assert mc["metrics"]["terminal_return"]["terminal_return_mean_mcse"] > 0
    assert any("only as good as that model" in s for s in mc["labels"])

    # Four simulations of one spec: one look, one counted trial, one ledger row.
    assert ledger.family_trial_count("sim", synthetic=True) == 1
    assert len(ledger.list(family="sim")) == 1
    assert mc["family_trials"] == 1

    # The family's own null reads the stored trial and records nothing.
    fam = call(
        ctx, "simulate_family_overfitting", family="sim", synthetic=True, n_paths=200, seed=3
    )
    assert fam["ok"] is True, fam
    assert (fam["family_trials"], fam["trials_used"]) == (1, 1)
    assert fam["used_trial_ids"] == [boot["trial_id"]]
    assert fam["observed_trial_id"] == boot["trial_id"]
    assert fam["trial_counted_now"] is False
    assert 0 < fam["extras"]["p_value"] <= 1
    assert any("single trial" in s for s in fam["labels"])
    assert len(ledger.list(family="sim")) == 1


def test_real_data_results_carry_the_dataset_caveats(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    rng = np.random.default_rng(5)
    closes: dict[str, list[float | None]] = {
        name: [float(v) for v in 50.0 * np.cumprod(1.0 + 0.01 * rng.standard_normal(260))]
        for name in ("A", "B", "C", "D")
    }
    card = make_card(
        "real", synthetic=False, survivorship_free=False, known_issues=["toy vendor: no delistings"]
    )
    ctx.store.write_snapshot(card, {"bars": make_bars(closes)}, adapter="t")
    spec = experiment(
        ctx,
        "real",
        SignalSpec(name="reversal", params={"lookback": 2}),
        portfolio=PortfolioSpec(rule="signal_proportional"),
    ).model_dump(mode="json")

    sweep = call(ctx, "simulate_cost_sweep", spec=spec, family="real-sim", cost_multiples=[0, 1])
    assert sweep["ok"] is True, sweep
    assert sweep["synthetic"] is False
    assert sweep["family_trials"] == 1
    assert any("not survivorship-free" in line for line in sweep["limitations"])
    assert "toy vendor: no delistings" in sweep["limitations"]
    row = Ledger(ctx.conn).get(sweep["trial_id"])
    assert (row["synthetic"], row["status"]) == (0, "finished")

    fam = call(ctx, "simulate_family_overfitting", family="real-sim", n_paths=100, seed=1)
    assert fam["ok"] is True, fam
    assert fam["synthetic"] is False
    assert "real: toy vendor: no delistings" in fam["limitations"]
    assert Ledger(ctx.conn).family_trial_count("real-sim", synthetic=False) == 1


def test_errors_come_back_structured(tmp_path: Path) -> None:
    ctx, spec = setup(tmp_path)
    ledger = Ledger(ctx.conn)

    def problems(name: str, **args: Any) -> set[str]:
        out = call(ctx, name, **args)
        assert out["error"] == "invalid_arguments", out
        return {p["field"] for p in out["problems"]}

    # Bounds, closed schemas, and nothing recorded for a call that never started.
    assert problems("simulate_bootstrap", spec=spec, family="sim", n_paths=5001) == {"n_paths"}
    assert problems("simulate_bootstrap", spec=spec, family="Not A Family") == {"family"}
    assert problems("simulate_bootstrap", spec=spec, family="sim", data_file="x.parquet") == {
        "data_file"
    }
    assert problems("simulate_monte_carlo", spec=spec, family="sim", process="levy") == {"process"}
    assert problems("simulate_monte_carlo", spec=spec, family="sim", horizon=10**6) == {"horizon"}
    assert problems("simulate_cost_sweep", spec=spec, family="sim", cost_multiples=[2, 1]) == {
        "cost_multiples"
    }
    assert problems(
        "simulate_cost_sweep", spec=spec, family="sim", cost_multiples=list(range(13))
    ) == {"cost_multiples"}
    assert problems("simulate_scenario", spec=spec, family="sim", scenario={"name": "x"}) == {
        "scenario"
    }
    assert problems("simulate_overfitting", n_trials=2000, n_obs=20000, n_paths=5000) == {""}
    assert problems("simulate_overfitting", n_trials=0, n_obs=500) == {"n_trials"}
    assert problems("simulate_family_overfitting", family="sim", method="magic") == {"method"}
    assert ledger.list() == []

    # The holdout cannot be reached; the attempt is in the ledger as failed.
    beyond = {**spec, "period": {"start": "2000-01-01", "end": "2030-01-01"}}
    for name, extra in (
        ("simulate_bootstrap", {"n_paths": 4}),
        ("simulate_cost_sweep", {}),
        ("simulate_monte_carlo", {"n_paths": 4, "horizon": 5}),
        (
            "simulate_scenario",
            {"scenario": {"name": "c", "shocks": [{"kind": "cost", "multiplier": 2}]}},
        ),
    ):
        out = call(ctx, name, spec=beyond, family="peek", **extra)
        assert out["ok"] is False
        assert out["error"] == "LockboxViolation", out
        assert "holdout" in out["message"]
    rows = ledger.list(family="peek")
    assert [r["status"] for r in rows] == ["failed"] * 4

    # Engine-level refusals are structured too.
    out = call(ctx, "simulate_monte_carlo", spec=spec, family="sim", process="garch11", horizon=5)
    assert out["ok"] is True or out["error"] == "SpecError"
    out = call(ctx, "simulate_family_overfitting", family="nobody")
    assert out["error"] == "SpecError"
    assert "no finished real-data" in out["message"]
    out = call(ctx, "simulate_bootstrap", spec={**spec, "dataset": "ghost"}, family="sim")
    assert out["ok"] is False
    assert out["error"] in ("not_found", "SpecError", "DataValidationError")
