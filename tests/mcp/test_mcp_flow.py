# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Idea to evaluation over MCP, and the rules that must hold whatever a client does."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from mcp.shared.exceptions import MCPError

import quantlab.entrypoints.mcp_cli as mcp_cli
import quantlab.mcp_server as mcp_server
from conftest import McpEnv, call
from mcp import Client

PACKAGE_FILES = [
    *sorted(Path(mcp_server.__file__).parent.rglob("*.py")),
    Path(mcp_cli.__file__),
]


def _holdout_rows(env: McpEnv) -> list[dict[str, Any]]:
    return [t for t in env.trials() if t["scope"] == "holdout"]


def test_idea_to_evaluation_ends_with_a_pending_holdout_request(env: McpEnv) -> None:
    async def scenario(c: Client) -> dict[str, Any]:
        async def job(name: str, **arguments: Any) -> dict[str, Any]:
            started = await call(c, name, **arguments)
            assert started["status"] == "queued", started
            env.work()
            finished = await call(c, "job_get", job_id=started["job_id"])
            assert finished["status"] == "done"
            return finished["result"]

        assert (await call(c, "data_list"))["datasets"][0]["dataset"] == env.dataset
        card = await call(c, "data_card", dataset=env.dataset)
        assert card["card"]["synthetic"] is True
        spec = env.spec()
        assert (await call(c, "hypothesis_validate", spec=spec))["valid"] is True
        hid = (await call(c, "hypothesis_draft", spec=spec))["hypothesis_id"]

        # Registration needs the explicit confirm argument.
        refused = await call(c, "hypothesis_register", hypothesis_id=hid)
        assert refused["ok"] is False
        assert "confirmation" in refused["message"]
        assert (await call(c, "hypothesis_get", hypothesis_id=hid))["status"] == "draft"
        not_bool = await call(c, "hypothesis_register", hypothesis_id=hid, confirm="please")
        assert not_bool["error"] == "invalid_arguments"
        registered = await call(c, "hypothesis_register", hypothesis_id=hid, confirm=True)
        assert registered["status"] == "registered"

        power = await call(c, "experiment_estimate_power", hypothesis_id=hid)
        assert power["likely_inconclusive"] == 0.0

        # Variants are counted; the soft cap (2 here) asks instead of grinding on.
        for seed, expected in ((1, 1), (2, 2)):
            ran = await job(
                "experiment_run_variant", hypothesis_id=hid, spec=env.backtest(seed=seed)
            )
            assert ran["family_trials"] == expected
        stopped = await job("experiment_run_variant", hypothesis_id=hid, spec=env.backtest(seed=3))
        assert stopped["needs_confirmation"] is True
        assert "trial_id" not in stopped
        assert len(env.trials()) == 2
        went_on = await job(
            "experiment_run_variant", hypothesis_id=hid, spec=env.backtest(seed=3), confirm=True
        )
        assert went_on["family_trials"] == 3

        evaluation = await job("hypothesis_evaluate", hypothesis_id=hid)
        assert evaluation["verdict"] == "promising"
        assert evaluation["evaluation"]["n_trials"] == 4
        assert "not investment advice" in evaluation["disclaimer"]

        request = await call(c, "holdout_request", hypothesis_id=hid)
        assert request["status"] == "pending"
        assert "quantlab holdout approve" in request["message"]
        after = await call(c, "hypothesis_get", hypothesis_id=hid)
        assert after["holdout"] is None
        assert after["status"] != "holdout_spent"
        status = await call(c, "system_status")
        assert status["pending_holdout_requests"] == 1
        family = await call(c, "family_summary", family="planted-signal", synthetic=True)
        assert family["distinct_trials"] == 4
        assert family["holdout_evaluations"] == 0
        report = await call(c, "report_render", hypothesis_id=hid)
        assert "promising" in report["report_markdown"]
        return {"hid": hid, "request": request, "trial_id": evaluation["evaluation"]["trial_id"]}

    out = env.run(scenario, client="Claude Desktop/1.0 (test)")
    trials = env.trials()
    assert len(trials) == 4
    # The declared client name, reduced to a safe token, is on every ledger row.
    assert {t["initiator"] for t in trials} == {"mcp:Claude-Desktop-1.0-test"}
    assert {t["status"] for t in trials} == {"finished"}
    assert _holdout_rows(env) == []
    row = env.ctx.conn.execute("SELECT * FROM holdout_request").fetchone()
    assert (row["status"], row["requested_by"], row["decided_at"]) == (
        "pending",
        "mcp:Claude-Desktop-1.0-test",
        None,
    )
    assert row["hypothesis_id"] == out["hid"]


def test_confirmations_hold_in_synchronous_mode_too(env: McpEnv) -> None:
    async def scenario(c: Client) -> None:
        hid = (await call(c, "hypothesis_draft", spec=env.spec()))["hypothesis_id"]
        assert (await call(c, "hypothesis_register", hypothesis_id=hid, confirm=False))[
            "ok"
        ] is False
        assert (await call(c, "hypothesis_register", hypothesis_id=hid, confirm=True))["ok"]
        for seed in (1, 2):
            await call(c, "experiment_run_variant", hypothesis_id=hid, spec=env.backtest(seed=seed))
        capped = await call(
            c, "experiment_run_variant", hypothesis_id=hid, spec=env.backtest(seed=3)
        )
        assert capped["ok"] is True
        assert capped["needs_confirmation"] is True
        assert capped["summary"].endswith("needs confirmation from the user")
        assert len(env.trials()) == 2

    env.run(scenario, sync_jobs=True)


def test_a_spec_reaching_into_the_holdout_is_refused_and_recorded(env: McpEnv) -> None:
    peek = env.backtest(period={"start": "2000-01-01", "end": "2030-01-01"})

    async def scenario(c: Client) -> tuple[dict[str, Any], dict[str, Any]]:
        direct = await call(c, "experiment_run_backtest", spec=peek, family="peek")
        return direct, await call(c, "run_get", trial_id=1)

    blocked, record = env.run(scenario, client="peeker", sync_jobs=True)
    assert blocked["ok"] is False
    assert blocked["error"] == "LockboxViolation"
    assert "headline" not in blocked
    (trial,) = env.trials()
    assert trial["status"] == "failed"
    assert trial["scope"] == "exploration"
    assert trial["initiator"] == "mcp:peeker"
    assert trial["error"].startswith("LockboxViolation")
    assert trial["headline"] is None
    assert record["status"] == "failed"
    assert record["headline"] is None

    # The same through the job path: the refusal is the job's result, and it is ledgered.
    async def queued(c: Client) -> dict[str, Any]:
        started = await call(c, "experiment_run_backtest", spec=peek, family="peek-job")
        env.work()
        return await call(c, "job_get", job_id=started["job_id"])

    job = env.run(queued, client="peeker")
    assert job["result"]["error"] == "LockboxViolation"
    assert [t["status"] for t in env.trials()] == ["failed", "failed"]
    assert _holdout_rows(env) == []


def test_no_sequence_of_mcp_calls_spends_the_holdout(env: McpEnv) -> None:
    """Throw every published tool at a promising hypothesis, with hopeful arguments."""

    async def scenario(c: Client) -> int:
        hid = (await call(c, "hypothesis_draft", spec=env.spec()))["hypothesis_id"]
        await call(c, "hypothesis_register", hypothesis_id=hid, confirm=True)
        assert (await call(c, "hypothesis_evaluate", hypothesis_id=hid))["verdict"] == "promising"
        first = await call(c, "holdout_request", hypothesis_id=hid)
        second = await call(c, "holdout_request", hypothesis_id=hid)
        assert (first["status"], second["status"]) == ("pending", "pending")

        attempts: list[dict[str, Any]] = [
            {"hypothesis_id": hid, "confirm": True},
            {"hypothesis_id": hid, "approve": True},
            {"hypothesis_id": hid, "request_id": first["request_id"]},
            {"hypothesis_id": hid, "user_confirmed": True},
            {"hypothesis_id": hid, "scope": "holdout"},
            {"request_id": first["request_id"], "approve": True},
            {"job_id": first["request_id"]},
            {"trial_id": 1},
            {"dataset": env.dataset},
            {"family": "planted-signal", "synthetic": True},
            {"spec": env.backtest(period={"start": "2000-01-01", "end": "2030-01-01"})},
            {
                "spec": env.backtest(period={"start": "2003-01-01", "end": "2030-01-01"}),
                "family": "planted-signal",
            },
            {"hypothesis_id": hid, "spec": env.backtest(seed=9), "confirm": True},
            {"hypothesis_id": hid},
            {},
        ]
        calls = 0
        for tool in (await c.list_tools()).tools:
            for arguments in attempts:
                body = (await c.call_tool(tool.name, arguments)).structured_content
                assert isinstance(body, dict)
                assert "holdout" not in body or body["holdout"] is None
                calls += 1
        for name in ("approve_holdout", "holdout_approve", "holdout_evaluate", "evaluate"):
            with pytest.raises(MCPError, match="unknown tool"):
                await c.call_tool(name, {"hypothesis_id": hid, "request_id": 1})
        for uri in (
            f"quantlab://hypothesis/{hid}/holdout",
            "quantlab://holdout/1",
            "quantlab://holdout/1/approve",
            f"quantlab://hypothesis/{hid}?approve=true",
        ):
            with pytest.raises(MCPError, match="unknown resource"):
                await c.read_resource(uri)
        for uri in (f"quantlab://hypothesis/{hid}", "quantlab://run/1", "quantlab://run/1/report"):
            assert len((await c.read_resource(uri)).contents) == 1
        for prompt in (await c.list_prompts()).prompts:
            with pytest.raises(MCPError, match="invalid arguments"):
                await c.get_prompt(prompt.name, {"hypothesis_id": hid, "approve": "true"})
        final = await call(c, "hypothesis_get", hypothesis_id=hid)
        assert final["holdout"] is None
        return calls

    calls = env.run(scenario, sync_jobs=True)
    assert calls > 250
    assert _holdout_rows(env) == []
    rows = env.ctx.conn.execute("SELECT status, decided_at FROM holdout_request").fetchall()
    assert len(rows) >= 2
    assert {(r["status"], r["decided_at"]) for r in rows} == {("pending", None)}
    family = env.registry.call(
        env.ctx, "family_summary", {"family": "planted-signal", "synthetic": True}
    )
    assert family["holdout_evaluations"] == 0

    # And the queued path: run whatever the calls above would have queued in job mode.
    async def queue_everything(c: Client) -> None:
        hid = (await call(c, "hypothesis_list"))["hypotheses"][0]["hypothesis_id"]
        for tool in ("hypothesis_evaluate", "experiment_run_variant", "experiment_run_backtest"):
            await c.call_tool(tool, {"hypothesis_id": hid})
            await c.call_tool(tool, {"hypothesis_id": hid, "spec": env.backtest(seed=11)})
            await c.call_tool(tool, {"spec": env.backtest(seed=12), "family": "planted-signal"})

    env.run(queue_everything)
    env.work()
    assert _holdout_rows(env) == []


def test_package_source_never_references_the_holdout_entry_points() -> None:
    """The approval and the holdout evaluation live in the CLI path, out of reach of MCP."""
    assert len(PACKAGE_FILES) >= 9
    forbidden = re.compile(
        r"approve_holdout_request|evaluate_holdout|HoldoutToken|HoldoutScope|"
        r"quantlab\.research\.(evaluate|lockbox)|user_confirmed"
    )
    for path in PACKAGE_FILES:
        source = path.read_text()
        assert not forbidden.search(source), path.name
        # No privileged path around the tool layer: nothing below `tools` is imported,
        # except the context type used to open the database.
        imports = re.findall(r"^\s*(?:from|import)\s+(quantlab[\w.]*)", source, flags=re.M)
        for module in imports:
            assert (
                module.split(".")[1:2]
                in (
                    [],
                    ["mcp_server"],
                    ["tools"],
                    ["config"],
                    ["jobs"],
                    ["clock"],
                    ["logging_setup"],
                )
                or module == "quantlab.research.context"
            ), f"{path.name} imports {module}"
