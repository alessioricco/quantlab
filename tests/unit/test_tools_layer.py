# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The tool layer: validation, confirmations, and that no tool can spend the holdout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from researchkit import experiment, hypothesis, make_ctx, planted

from quantlab.domain.errors import LifecycleError
from quantlab.tools.core import approve_holdout_request, build_registry

REG = build_registry()


def test_every_tool_has_a_closed_schema_and_a_useful_description() -> None:
    schemas = REG.schemas(mcp_only=True)
    assert [s["name"] for s in schemas] == REG.names()
    assert len(schemas) == 36  # 32 + model custom x2, forecast_live, forecast_track_record
    for s in schemas:
        assert len(s["description"]) > 30
        assert s["input_schema"].get("additionalProperties") is False
        text = json.dumps(s["input_schema"]).lower()
        for banned in ("path", "sql", "url", "command"):  # tools never take these from a model
            if (s["name"], banned) == ("knowledge_ingest", "url"):
                continue  # the one exception: checked against the source allow-list first
            assert f'"{banned}"' not in text
    by_effect = {s["name"]: s["side_effect"] for s in schemas}
    assert by_effect["holdout_request"] == "spend-holdout"
    assert by_effect["hypothesis_evaluate"] == "spend-trial"
    assert by_effect["forecast_live"] == "write-record"
    with pytest.raises(ValueError, match="already registered"):
        REG.register(REG.get("data_list"))


def test_errors_come_back_structured_instead_of_raising(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    assert REG.call(ctx, "nope", {})["error"] == "unknown_tool"
    bad = REG.call(
        ctx, "hypothesis_register", {"hypothesis_id": "H-1", "confirm": "maybe", "extra": 1}
    )
    assert bad["error"] == "invalid_arguments"
    assert {p["field"] for p in bad["problems"]} == {"confirm", "extra"}
    assert REG.call(ctx, "hypothesis_get", {"hypothesis_id": "H-0"})["error"] == "not_found"
    assert REG.call(ctx, "data_card", {"dataset": "ghost"})["error"] == "not_found"
    assert REG.call(ctx, "run_get", {"trial_id": 0})["error"] == "invalid_arguments"


def test_idea_to_verdict_through_tools_with_confirmations_and_out_of_band_holdout(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path, family_soft_cap=2)
    ds = planted(ctx, ic=0.08, n_days=900, n_assets=30)
    spec = hypothesis(ctx, ds, robustness_plan=("subperiods",)).model_dump(mode="json")

    def call(name: str, **args: object) -> dict:
        return REG.call(ctx, name, args, initiator="mcp:test-client")

    assert call("data_list")["datasets"][0]["dataset"] == ds
    assert call("data_card", dataset=ds)["card"]["synthetic"] is True
    assert call("hypothesis_validate", spec=spec) == {"ok": True, "valid": True, "problems": []}
    hid = call("hypothesis_draft", spec=spec)["hypothesis_id"]

    # Registration does not happen on an agent's own momentum.
    refused = call("hypothesis_register", hypothesis_id=hid)
    assert refused["ok"] is False
    assert "confirmation" in refused["message"]
    assert call("hypothesis_register", hypothesis_id=hid, confirm=True)["status"] == "registered"
    assert call("experiment_estimate_power", hypothesis_id=hid)["likely_inconclusive"] == 0.0

    def variant(seed: int, **extra: object) -> dict:
        return call(
            "experiment_run_variant",
            hypothesis_id=hid,
            spec=experiment(ctx, ds, seed=seed).model_dump(mode="json"),
            **extra,
        )

    assert variant(1)["family_trials"] == 1
    assert variant(2)["family_trials"] == 2
    stopped = variant(3)
    assert stopped["needs_confirmation"] is True  # the soft cap asks instead of grinding on
    assert variant(3, confirm=True)["family_trials"] == 3

    ev = call("hypothesis_evaluate", hypothesis_id=hid)
    assert ev["verdict"] == "promising"
    assert ev["evaluation"]["n_trials"] == 4
    assert "not investment advice" in ev["disclaimer"]

    # No tool can execute the holdout. The request waits for the user.
    req = call("holdout_request", hypothesis_id=hid)
    assert req["status"] == "pending"
    assert "quantlab holdout approve" in req["message"]
    assert call("hypothesis_get", hypothesis_id=hid)["holdout"] is None
    assert call("system_status")["pending_holdout_requests"] == 1
    assert not any(
        t["scope"] == "holdout" for t in ctx.conn.execute("SELECT scope FROM trial").fetchall()
    )

    done = approve_holdout_request(ctx, req["request_id"])
    assert done["holdout"]["verdict"] == "supported"
    with pytest.raises(LifecycleError, match="already approved"):
        approve_holdout_request(ctx, req["request_id"])
    row = ctx.conn.execute("SELECT initiator FROM trial WHERE scope='holdout' LIMIT 1").fetchone()
    assert row["initiator"] == "approved:mcp:test-client"

    fam = call("family_summary", family="planted-signal", synthetic=True)
    assert fam["distinct_trials"] == 4
    assert fam["holdout_evaluations"] == 1
    assert fam["synthetic"] is True
    # Asked for the real-data count of a synthetic family: the result says which data it
    # counted and points at the other count, so a 0 is not read as "no trials".
    real = call("family_summary", family="planted-signal")
    assert real["synthetic"] is False
    assert real["distinct_trials"] == 0
    assert real["other_data_trials"] == 4
    assert "synthetic=true" in real["note"]
    assert "note" not in fam
    run = call("run_get", trial_id=ev["evaluation"]["trial_id"])
    assert run["status"] == "finished"
    assert run["code_version"]
    assert "**Verdict: supported**" in call("report_render", hypothesis_id=hid)["report_markdown"]
    assert call("hypothesis_list")["hypotheses"][0]["verdict"] == "supported"
    peek = experiment(ctx, ds, period={"start": "2000-01-01", "end": "2030-01-01"}).model_dump(
        mode="json"
    )
    blocked = call("experiment_run_backtest", spec=peek, family="peek")
    assert blocked["error"] == "LockboxViolation"
    ok = call(
        "experiment_run_backtest", spec=experiment(ctx, ds).model_dump(mode="json"), family="adhoc"
    )
    assert ok["family_trials"] == 1


def test_rejected_request_spends_nothing(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=400, n_assets=8)
    hid = REG.call(ctx, "hypothesis_draft", {"spec": hypothesis(ctx, ds).model_dump(mode="json")})[
        "hypothesis_id"
    ]
    req = REG.call(ctx, "holdout_request", {"hypothesis_id": hid})
    assert approve_holdout_request(ctx, req["request_id"], approve=False)["status"] == "rejected"
    with pytest.raises(KeyError):
        approve_holdout_request(ctx, 999)
    # Approving a request for a hypothesis that is not eligible is still refused by the lockbox.
    req2 = REG.call(ctx, "holdout_request", {"hypothesis_id": hid})
    with pytest.raises(LifecycleError, match="refused"):
        approve_holdout_request(ctx, req2["request_id"])


def test_forecast_evaluation_through_the_tool_layer(tmp_path: Path) -> None:
    from quantlab.data.synthetic import worlds

    ctx = make_ctx(tmp_path)
    worlds.garch_world(seed=3, n_days=900, n_assets=2).write(ctx.store)
    boundary = ctx.store.holdout_start("syn_garch").date().isoformat()
    spec = {
        "dataset": "syn_garch",
        "period": {"start": "2000-01-01", "end": boundary},
        "target": "realised_variance",
        "horizon": 5,
        "benchmark": "random_walk",
        "models": [{"name": "random_walk"}, {"name": "ewma"}],
        "scheme": {"min_train": 300, "refit_every": 50},
    }
    out = REG.call(ctx, "experiment_run_forecast_eval", {"spec": spec, "family": "vol"})
    assert out["ok"], out
    assert out["family_trials"] == 1
    ewma = next(c for c in out["comparisons"] if c["model"] == "ewma" and c["score"] == "qlike")
    assert ewma["skill"] > 0  # volatility clusters in this world, so smoothing beats "last week"
    names = {m["id"] for m in REG.call(ctx, "model_list", {})["models"]}
    assert {"random_walk", "ewma", "garch11", "zero"} <= names
    no_baseline = {
        **spec,
        "models": [{"name": "gbm"}, {"name": "ewma"}],
        "benchmark": "gbm",
    }
    assert (
        REG.call(ctx, "experiment_run_forecast_eval", {"spec": no_baseline, "family": "vol"})[
            "error"
        ]
        == "invalid_arguments"
    )
    peek = {**spec, "period": {"start": "2000-01-01", "end": "2030-01-01"}}
    assert (
        REG.call(ctx, "experiment_run_forecast_eval", {"spec": peek, "family": "vol"})["error"]
        == "LockboxViolation"
    )
