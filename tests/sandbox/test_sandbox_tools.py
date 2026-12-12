# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The sandbox tools: registration, listing, and ledgered ad hoc analysis."""

from __future__ import annotations

from pathlib import Path

import pytest
from researchkit import make_ctx, planted
from sandboxkit import REVERSAL

from quantlab.data.synthetic import worlds
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger
from quantlab.tools import sandbox_tools
from quantlab.tools.registry import ToolRegistry

REG = ToolRegistry()
sandbox_tools.register(REG)

MEANS = "m = view.returns(100000)\ntable('stats', {'inst': list(view.instruments), 'mean': m.mean(axis=0)})\nprint('bars', m.shape[0])"


@pytest.fixture(autouse=True)
def _opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANTLAB_SANDBOX_ALLOW_REDUCED", "true")


def _real_dataset(ctx: ResearchContext, dataset_id: str = "realish") -> str:
    """A dataset whose card says it is NOT synthetic (the numbers are still generated)."""
    world = worlds.planted_signal_world(seed=4, n_days=300, n_assets=5, dataset_id=dataset_id)
    card = world.card.model_copy(update={"synthetic": False, "ground_truth": None})
    ctx.store.write_snapshot(card, world.tables, adapter="test")
    return dataset_id


def _trials(ctx: ResearchContext) -> list[dict]:
    return sorted(Ledger(ctx.conn).list(family="adhoc"), key=lambda r: r["trial_id"])


def test_tool_schemas_are_closed_and_described() -> None:
    assert REG.names() == [
        "model_list_custom",
        "model_register_custom",
        "sandbox_run_analysis",
        "signal_list_custom",
        "signal_register_custom",
    ]
    effects = {s["name"]: s["side_effect"] for s in REG.schemas()}
    assert effects == {
        "model_list_custom": "read",
        "model_register_custom": "write-record",
        "sandbox_run_analysis": "spend-trial",
        "signal_list_custom": "read",
        "signal_register_custom": "write-record",
    }
    for s in REG.schemas(mcp_only=True):
        assert len(s["description"]) > 30
        assert s["input_schema"].get("additionalProperties") is False
        for banned in ("path", "sql", "url", "command"):
            assert banned not in s["input_schema"]["properties"]


def test_register_and_list_custom_signals(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    out = REG.call(ctx, "signal_register_custom", {"name": "my_reversal", "source": REVERSAL})
    assert out["ok"], out
    assert out["usable"] is True
    assert out["created"] is True
    assert out["reference"] == f"custom:{out['code_hash']}"
    assert all(c["passed"] for c in out["checks"])
    again = REG.call(ctx, "signal_register_custom", {"name": "my_reversal", "source": REVERSAL})
    assert (again["code_hash"], again["created"]) == (out["code_hash"], False)

    bad = REG.call(
        ctx,
        "signal_register_custom",
        {"name": "leaky", "source": "import os\ndef signal(view, params):\n    return 1\n"},
    )
    assert bad["ok"]  # the attempt is on record
    assert bad["usable"] is False
    assert bad["checks"][0]["name"] == "static"
    assert "import of 'os' is not allowed" in bad["checks"][0]["detail"]

    listed = REG.call(ctx, "signal_list_custom", {})
    assert {s["name"]: s["usable"] for s in listed["signals"]} == {
        "my_reversal": True,
        "leaky": False,
    }
    assert listed["sandbox"]["isolation_level"] in ("container", "reduced")
    assert Ledger(ctx.conn).list() == []  # conformance uses synthetic data: no trial is spent

    invalid = REG.call(ctx, "signal_register_custom", {"name": "Bad Name", "source": REVERSAL})
    assert invalid["error"] == "invalid_arguments"


def test_every_analysis_on_real_data_is_an_adhoc_trial(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    dataset = _real_dataset(ctx)
    out = REG.call(
        ctx, "sandbox_run_analysis", {"dataset": dataset, "source": MEANS}, initiator="agent"
    )
    assert out["ok"], out
    assert (out["family"], out["synthetic"], out["scope"]) == ("adhoc", False, "exploration")
    assert out["tables"][0]["columns"] == ["inst", "mean"]
    assert len(out["tables"][0]["rows"]) == 5
    row = Ledger(ctx.conn).get(out["trial_id"])
    assert (row["kind"], row["family"], row["status"]) == ("adhoc", "adhoc", "finished")
    assert (row["synthetic"], row["scope"], row["initiator"]) == (0, "exploration", "agent")
    assert row["headline"]["tables"] == ["stats"]
    assert "view.returns" in row["spec"]  # the code that ran is in the record

    # The same code again is another execution (another row) but not another distinct trial;
    # different code is.
    REG.call(ctx, "sandbox_run_analysis", {"dataset": dataset, "source": MEANS})
    third = REG.call(
        ctx, "sandbox_run_analysis", {"dataset": dataset, "source": "print(view.latest('close'))"}
    )
    assert len(_trials(ctx)) == 3
    assert third["adhoc_trials_in_family"] == 2
    assert Ledger(ctx.conn).family_trial_count("adhoc", synthetic=False) == 2
    assert Ledger(ctx.conn).family_trial_count("adhoc", synthetic=True) == 0


def test_the_ledger_row_is_written_before_the_code_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    dataset = _real_dataset(ctx)
    seen: list[list[tuple[str, str]]] = []

    def spy(source: str, panel: object, **kw: object) -> object:
        seen.append([(r["kind"], r["status"]) for r in _trials(ctx)])
        raise RuntimeError("stop here")

    monkeypatch.setattr(sandbox_tools, "run_analysis", spy)
    with pytest.raises(RuntimeError):
        REG.call(ctx, "sandbox_run_analysis", {"dataset": dataset, "source": MEANS})
    assert seen == [[("adhoc", "started")]]  # on the books before execution
    assert [(r["status"], r["error"]) for r in _trials(ctx)] == [
        ("failed", "RuntimeError: stop here")
    ]


def test_failed_analyses_are_recorded_too(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    dataset = _real_dataset(ctx)
    out = REG.call(ctx, "sandbox_run_analysis", {"dataset": dataset, "source": "x = 1 / 0"})
    assert (out["ok"], out["error"]) == (False, "SandboxCodeError")
    assert "ZeroDivisionError" in out["message"]
    (row,) = _trials(ctx)
    assert row["status"] == "failed"
    assert "ZeroDivisionError" in row["error"]
    assert Ledger(ctx.conn).family_trial_count("adhoc", synthetic=False) == 1  # still counts


def test_analysis_on_synthetic_data_is_recorded_as_synthetic(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    dataset = planted(ctx, n_days=300, n_assets=5)
    out = REG.call(ctx, "sandbox_run_analysis", {"dataset": dataset, "source": MEANS})
    assert out["ok"], out
    assert out["synthetic"] is True
    (row,) = _trials(ctx)
    assert (row["kind"], row["synthetic"], row["status"]) == ("adhoc", 1, "finished")
    assert Ledger(ctx.conn).family_trial_count("adhoc", synthetic=False) == 0


def test_the_holdout_is_unreachable_from_analysis_code(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    dataset = _real_dataset(ctx)
    boundary = ctx.store.holdout_start(dataset)
    # Default period: everything before the holdout, and not one bar more.
    out = REG.call(
        ctx,
        "sandbox_run_analysis",
        {
            "dataset": dataset,
            "source": "print(view.returns(10**6).shape[0], view.clock.now.isoformat())",
        },
    )
    bars, last = out["text"].split()
    assert int(bars) < 300
    assert last < boundary.isoformat()
    # Asking for a period that reaches the holdout is refused by the lockbox; the attempt is
    # on the ledger and no code ran.
    reach = REG.call(
        ctx,
        "sandbox_run_analysis",
        {
            "dataset": dataset,
            "source": MEANS,
            "period": {"start": "2000-01-01", "end": "2100-01-01"},
        },
    )
    assert (reach["ok"], reach["error"]) == (False, "LockboxViolation")
    assert "tables" not in reach
    rows = _trials(ctx)
    assert [r["status"] for r in rows] == ["finished", "failed"]
    assert "LockboxViolation" in rows[1]["error"]
    assert all(r["scope"] == "exploration" for r in rows)
    assert "holdout" not in sandbox_tools.AnalysisIn.model_json_schema()["properties"]


def test_rejected_code_and_missing_opt_in_run_nothing_and_spend_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    dataset = _real_dataset(ctx)
    bad = REG.call(ctx, "sandbox_run_analysis", {"dataset": dataset, "source": "import socket"})
    assert (bad["ok"], bad["error"]) == (False, "SandboxRejected")
    assert "import of 'socket' is not allowed" in bad["message"]

    monkeypatch.setenv("QUANTLAB_SANDBOX_ALLOW_REDUCED", "false")
    monkeypatch.setattr("quantlab.sandbox.runner.probe_container", lambda *_: (False, "no daemon"))
    off = REG.call(ctx, "sandbox_run_analysis", {"dataset": dataset, "source": MEANS})
    assert (off["ok"], off["error"]) == (False, "SandboxUnavailable")
    assert "QUANTLAB_SANDBOX_ALLOW_REDUCED=true" in off["message"]
    reg = REG.call(ctx, "signal_register_custom", {"name": "r", "source": REVERSAL})
    assert reg["error"] == "SandboxUnavailable"
    assert _trials(ctx) == []  # nothing ran, nothing was seen: no trial
