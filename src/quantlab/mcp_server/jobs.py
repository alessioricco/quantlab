# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The job pattern over ``quantlab.jobs.queue`` (docs/08-mcp.md, decision D9).

A long tool call is stored as a queued job holding the tool name, its arguments and the
initiator. The worker executes it later **through the same registry call** as any other
client of the tool layer, so validation, the trial ledger and the lockbox apply unchanged,
and stores the tool's result dict on the job row. Nothing here runs research code itself.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from quantlab.config import Settings
from quantlab.jobs import queue
from quantlab.research.context import ResearchContext
from quantlab.tools.registry import ToolRegistry

log = logging.getLogger("quantlab.mcp.jobs")

JOB_KIND = "mcp_tool_call"
JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobIn(_In):
    job_id: int = Field(ge=1, description="the job_id returned when the job was started")


class JobListIn(_In):
    status: JobStatus | None = Field(default=None, description="only jobs in this state")
    limit: int = Field(default=20, ge=1, le=100)


def job_tool_names(registry: ToolRegistry) -> frozenset[str]:
    """Tools the registry marks as long-running and exposes over MCP."""
    return frozenset(s["name"] for s in registry.schemas(mcp_only=True) if s["cost"] == "job")


def submit(
    ctx: ResearchContext, name: str, arguments: dict[str, Any], initiator: str
) -> dict[str, Any]:
    job_id = queue.enqueue(
        ctx.conn, JOB_KIND, {"tool": name, "arguments": arguments, "initiator": initiator}
    )
    log.info("job=%s queued tool=%s initiator=%s", job_id, name, initiator)
    return {
        "ok": True,
        "job_id": job_id,
        "tool": name,
        "status": "queued",
        "next": "poll job_get with this job_id until status is done, failed or cancelled",
    }


def run_pending_jobs(
    ctx: ResearchContext,
    registry: ToolRegistry,
    *,
    max_jobs: int | None = None,
    extra_handlers: dict[str, queue.Handler] | None = None,
) -> list[int]:
    """Worker entry: execute queued tool calls until the queue is empty.

    Returns the IDs of the jobs processed. A job whose tool refuses (lockbox, lifecycle,
    validation) still finishes as ``done`` with the structured refusal as its result; a
    job is ``failed`` only if the worker itself raised.
    """
    allowed = job_tool_names(registry)

    def handle(payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload["tool"])
        if name not in allowed:  # a job row is not a way to reach any other tool
            return {"ok": False, "error": "not_a_job_tool", "tool": name}
        return registry.call(ctx, name, payload["arguments"], initiator=str(payload["initiator"]))

    handlers: dict[str, queue.Handler] = {**(extra_handlers or {}), JOB_KIND: handle}
    done: list[int] = []
    while max_jobs is None or len(done) < max_jobs:
        job_id = queue.run_one(ctx.conn, handlers)
        if job_id is None:
            break
        done.append(job_id)
    return done


def _trial_id(result: Any) -> int | None:
    if not isinstance(result, dict):
        return None
    for holder in (result, result.get("evaluation")):
        if isinstance(holder, dict) and isinstance(holder.get("trial_id"), int):
            return holder["trial_id"]
    return None


def view(row: dict[str, Any]) -> dict[str, Any]:
    payload = json.loads(row["payload"]) if row["kind"] == JOB_KIND else {}
    out: dict[str, Any] = {
        "job_id": row["job_id"],
        "tool": payload.get("tool"),
        "initiator": payload.get("initiator"),
        "status": row["status"],
        "created_at": row["created_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }
    if row["status"] == "done" and row["result"] is not None:
        result = json.loads(row["result"])
        out["succeeded"] = bool(isinstance(result, dict) and result.get("ok"))
        out["trial_id"] = _trial_id(result)
        out["result"] = result
    if row["error"]:
        out["error"] = row["error"]
    return out


def job_get(ctx: ResearchContext, args: JobIn) -> dict[str, Any]:
    row = queue.get(ctx.conn, args.job_id)
    if row is None or row["kind"] != JOB_KIND:
        return {"ok": False, "error": "not_found", "message": f"no job {args.job_id}"}
    return {"ok": True, **view(row)}


def job_list(ctx: ResearchContext, args: JobListIn) -> dict[str, Any]:
    # The queue module has no listing function; this is a fixed, parameterised read.
    rows = ctx.conn.execute(
        "SELECT * FROM job WHERE kind = ? AND (? IS NULL OR status = ?) "
        "ORDER BY job_id DESC LIMIT ?",
        (JOB_KIND, args.status, args.status, args.limit),
    ).fetchall()
    jobs = []
    for row in rows:
        item = view(dict(row))
        item.pop("result", None)  # job_get returns the result; the list stays small
        jobs.append(item)
    return {"ok": True, "jobs": jobs, "queue": queue.counts(ctx.conn)}


def job_cancel(ctx: ResearchContext, args: JobIn) -> dict[str, Any]:
    row = queue.get(ctx.conn, args.job_id)
    if row is None or row["kind"] != JOB_KIND:
        return {"ok": False, "error": "not_found", "message": f"no job {args.job_id}"}
    cancelled = queue.cancel(ctx.conn, args.job_id)
    after = queue.get(ctx.conn, args.job_id) or row
    return {
        "ok": True,
        "job_id": args.job_id,
        "cancelled": cancelled,
        "status": after["status"],
        "note": None
        if cancelled
        else "only a queued job can be cancelled; a started run is already in the trial ledger",
    }


def worker_loop(
    settings: Settings,
    registry: ToolRegistry,
    stop: threading.Event,
    *,
    poll_seconds: float = 1.0,
) -> None:
    """Run queued jobs until ``stop`` is set. Opens its own context: one database
    connection per thread. Used by ``quantlab mcp`` (background thread) and by the
    stand-alone worker command."""
    ctx = ResearchContext.open(settings)
    try:
        while not stop.is_set():
            try:
                run_pending_jobs(ctx, registry)
            except Exception:
                log.exception("job worker error; continuing")
            stop.wait(poll_seconds)
    finally:
        ctx.conn.close()
