# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""`quantlab agent`: budget, model-call log and prompt purge."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from quantlab import metadb
from quantlab.agent.store import AgentStore, ensure_schema
from quantlab.config import Settings
from quantlab.entrypoints.cli import app


def test_budget_log_and_purge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()

    def run(*args: str, ok: bool = True, **kw: str) -> str:
        res = runner.invoke(app, list(args), **kw)
        assert (res.exit_code == 0) is ok, res.output
        return " ".join(res.output.split())

    assert "no conversations yet" in run("agent", "budget")
    assert "no model calls recorded" in run("agent", "log")

    settings = Settings()
    conn = metadb.connect(settings.meta_path)
    ensure_schema(conn)
    store = AgentStore(conn)
    cid = store.new_conversation()
    for cost in (0.25, 0.5):
        store.log_model_call(
            cid,
            task="orchestration",
            model="test-model",
            local=False,
            input_tokens=1000,
            output_tokens=200,
            cost_usd=cost,
            latency_ms=12.0,
            prompt=[{"role": "user", "content": "SECRET-PROMPT"}],
            response={"text": "ok"},
        )
    conn.close()

    out = run("agent", "budget")
    assert "today: $0.7500 of $10.00 daily cap" in out
    assert cid in out
    log = run("agent", "log")
    assert "test-model" in log
    assert "SECRET-PROMPT" not in log  # the log shows accounting, never prompt text
    assert "test-model" in run("agent", "log", "--conversation", cid)

    res = runner.invoke(app, ["agent", "purge-prompts"], input="n\n")
    assert res.exit_code == 1  # declined: nothing deleted
    assert "deleted 2 stored prompt record(s)" in run("agent", "purge-prompts", "--yes")
    assert "deleted 0 stored prompt record(s)" in run("agent", "purge-prompts", "--yes")
    assert "today: $0.7500" in run("agent", "budget")  # accounting survives the purge
