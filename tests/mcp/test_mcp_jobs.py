# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The job pattern: long tools return a job ID; a worker runs them through the registry."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from conftest import McpEnv, call
from mcp import Client
from quantlab.jobs import queue
from quantlab.mcp_server.jobs import JOB_KIND, run_pending_jobs, worker_loop


def test_a_long_tool_returns_a_job_that_is_polled_to_completion(env: McpEnv) -> None:
    async def scenario(c: Client) -> dict[str, Any]:
        started = await call(c, "experiment_run_backtest", spec=env.backtest(), family="jobs")
        assert started["status"] == "queued"
        assert "job_get" in started["next"]
        assert "headline" not in started
        job_id = started["job_id"]
        assert env.trials() == []  # nothing has run yet

        waiting = await call(c, "job_get", job_id=job_id)
        assert waiting["status"] == "queued"
        assert "result" not in waiting

        polls = 0
        status = waiting
        while status["status"] not in ("done", "failed", "cancelled"):
            assert env.work() == [job_id]  # the worker picks it up between polls
            status = await call(c, "job_get", job_id=job_id)
            polls += 1
            assert polls < 5
        listing = await call(c, "job_list", status="done")
        assert [j["job_id"] for j in listing["jobs"]] == [job_id]
        assert "result" not in listing["jobs"][0]
        assert listing["queue"] == {"done": 1}
        return status

    done = env.run(scenario, client="job-client")
    assert done["status"] == "done"
    assert done["succeeded"] is True
    assert done["tool"] == "experiment_run_backtest"
    assert done["initiator"] == "mcp:job-client"
    (trial,) = env.trials()
    assert done["trial_id"] == done["result"]["trial_id"] == trial["trial_id"]
    assert trial["status"] == "finished"
    assert trial["initiator"] == "mcp:job-client"  # the worker keeps the caller's identity
    assert done["result"]["family_trials"] == 1
    assert done["started_at"] <= done["finished_at"]


def test_synchronous_mode_returns_the_result_in_the_call(env: McpEnv) -> None:
    async def scenario(c: Client) -> dict[str, Any]:
        return await call(c, "experiment_run_backtest", spec=env.backtest(), family="sync")

    out = env.run(scenario, sync_jobs=True)
    assert "job_id" not in out
    assert out["trial_id"] == env.trials()[0]["trial_id"]
    assert queue.counts(env.ctx.conn) == {}


def test_invalid_arguments_are_refused_at_once_and_never_queued(env: McpEnv) -> None:
    async def scenario(c: Client) -> dict[str, Any]:
        return await call(c, "experiment_run_backtest", spec={"dataset": 1}, family="Bad Family")

    out = env.run(scenario)
    assert out["error"] == "invalid_arguments"
    assert {p["field"] for p in out["problems"]} >= {"family"}
    assert queue.counts(env.ctx.conn) == {}
    assert env.trials() == []


def test_cancel_only_reaches_queued_jobs(env: McpEnv) -> None:
    async def scenario(c: Client) -> None:
        first = await call(c, "experiment_run_backtest", spec=env.backtest(), family="cancel")
        second = await call(
            c, "experiment_run_backtest", spec=env.backtest(seed=2), family="cancel"
        )
        gone = await call(c, "job_cancel", job_id=first["job_id"])
        assert gone["cancelled"] is True
        assert gone["status"] == "cancelled"
        assert env.work() == [second["job_id"]]
        late = await call(c, "job_cancel", job_id=second["job_id"])
        assert late["cancelled"] is False
        assert late["status"] == "done"
        assert "trial ledger" in late["note"]
        assert (await call(c, "job_get", job_id=first["job_id"]))["status"] == "cancelled"
        assert (await call(c, "job_get", job_id=99))["error"] == "not_found"
        assert (await call(c, "job_cancel", job_id=99))["error"] == "not_found"
        assert (await call(c, "job_get", job_id=0))["error"] == "invalid_arguments"
        assert (await call(c, "job_list", limit=1000))["error"] == "invalid_arguments"
        assert (await call(c, "job_list", status="exploded"))["error"] == "invalid_arguments"
        listing = await call(c, "job_list", limit=1)
        assert [j["job_id"] for j in listing["jobs"]] == [second["job_id"]]

    env.run(scenario)
    assert len(env.trials()) == 1  # the cancelled job never ran


def test_a_refusal_inside_a_job_is_a_finished_job_with_a_structured_error(env: McpEnv) -> None:
    async def scenario(c: Client) -> dict[str, Any]:
        started = await call(c, "hypothesis_evaluate", hypothesis_id="H-0000-0000")
        env.work()
        return await call(c, "job_get", job_id=started["job_id"])

    job = env.run(scenario)
    assert job["status"] == "done"
    assert job["succeeded"] is False
    assert job["trial_id"] is None
    assert job["result"]["error"] == "not_found"
    assert job["untrusted_text"] == ["result"]


def test_the_worker_runs_only_job_tools_and_other_kinds_are_invisible(env: McpEnv) -> None:
    conn = env.ctx.conn
    # Rows that did not come from the server: a job row is not a way to reach other tools.
    sneaky = queue.enqueue(
        conn,
        JOB_KIND,
        {"tool": "hypothesis_register", "arguments": {"hypothesis_id": "H-1", "confirm": True}},
    )
    request = queue.enqueue(
        conn,
        JOB_KIND,
        {"tool": "holdout_request", "arguments": {"hypothesis_id": "H-1"}, "initiator": "x"},
    )
    foreign = queue.enqueue(conn, "some_other_kind", {"anything": 1})
    seen: list[dict[str, Any]] = []

    def other(payload: dict[str, Any]) -> dict[str, Any]:
        seen.append(payload)
        return {"handled": True}

    assert run_pending_jobs(env.ctx, env.registry, extra_handlers={"some_other_kind": other}) == [
        sneaky,
        request,
        foreign,
    ]
    assert seen == [{"anything": 1}]
    for job_id in (sneaky, request):
        row = queue.get(conn, job_id)
        assert row is not None
        assert json.loads(row["result"])["error"] == "not_a_job_tool"

    async def scenario(c: Client) -> None:
        assert (await call(c, "job_get", job_id=foreign))["error"] == "not_found"
        assert (await call(c, "job_cancel", job_id=foreign))["error"] == "not_found"
        listed = [j["job_id"] for j in (await call(c, "job_list"))["jobs"]]
        assert listed == [request, sneaky]

    env.run(scenario)
    assert conn.execute("SELECT COUNT(*) AS n FROM holdout_request").fetchone()["n"] == 0


def test_max_jobs_bounds_one_worker_pass(env: McpEnv) -> None:
    async def scenario(c: Client) -> None:
        for seed in (1, 2, 3):
            await call(c, "experiment_run_backtest", spec=env.backtest(seed=seed), family="many")

    env.run(scenario)
    assert run_pending_jobs(env.ctx, env.registry, max_jobs=2) == [1, 2]
    assert queue.counts(env.ctx.conn) == {"done": 2, "queued": 1}
    assert env.work() == [3]
    assert env.work() == []


def test_background_worker_thread_uses_its_own_connection(env: McpEnv) -> None:
    stop = threading.Event()
    thread = threading.Thread(
        target=worker_loop,
        args=(env.ctx.settings, env.registry, stop),
        kwargs={"poll_seconds": 0.02},
        daemon=True,
    )

    async def scenario(c: Client) -> dict[str, Any]:
        started = await call(c, "experiment_run_backtest", spec=env.backtest(), family="bg")
        thread.start()
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            job = await call(c, "job_get", job_id=started["job_id"])
            if job["status"] in ("done", "failed"):
                return job
            time.sleep(0.02)
        raise AssertionError("the background worker did not finish the job")

    try:
        job = env.run(scenario)
    finally:
        stop.set()
        thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert job["status"] == "done"
    assert job["succeeded"] is True
    assert env.trials()[0]["status"] == "finished"
