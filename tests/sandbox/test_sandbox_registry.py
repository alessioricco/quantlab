# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Custom signals are stored by content hash with their conformance result, and an engine
runs them only through a sandbox session."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
from researchkit import make_ctx
from sandboxkit import REVERSAL

from quantlab.data.pit import Panel, synthetic_panel
from quantlab.domain.errors import SpecError
from quantlab.domain.specs import BacktestSpec, CostSpec, PortfolioSpec, SignalSpec
from quantlab.engines.backtest import signals as builtin_signals
from quantlab.engines.backtest.engine import run_backtest
from quantlab.sandbox import store
from quantlab.sandbox.registry import (
    custom_signal_def,
    open_custom_signal,
    register_custom_signal,
)
from quantlab.sandbox.settings import SandboxSettings
from quantlab.sandbox.signals import SandboxedSignal

NAN_ONLY = "import numpy as np\ndef signal(view, params):\n    return np.full(len(view.instruments), np.nan)\n"


def test_hash_is_of_the_content() -> None:
    a = store.code_hash(REVERSAL)
    assert a == store.code_hash(REVERSAL.replace("\n", "\r\n") + "\n\n")  # same code
    assert a == store.code_hash(REVERSAL.replace("import math\n", "import math   \n"))
    assert a != store.code_hash(REVERSAL.replace("0.8", "0.9"))  # different code
    assert a != store.code_hash(REVERSAL, "analysis/v1")
    assert store.parse_reference(f"custom:{a}") == a
    assert store.parse_reference("momentum") is None
    assert store.parse_reference("custom:xyz") is None


def test_registration_is_idempotent_and_records_conformance(
    tmp_path: Path, settings: SandboxSettings
) -> None:
    ctx = make_ctx(tmp_path)
    record, created = register_custom_signal(ctx.conn, "my_reversal", REVERSAL, settings=settings)
    assert created
    assert record.passed
    assert record.code_hash == store.code_hash(REVERSAL)
    assert record.reference == f"custom:{record.code_hash}"
    assert record.isolation_level in ("container", "reduced")
    assert record.conformance["passed"] is True
    assert {c["name"] for c in record.conformance["checks"]} >= {"deterministic", "no_lookahead"}
    assert record.summary()["defaults"] == {"lookback": 5}

    again, created_again = register_custom_signal(
        ctx.conn, "another_name", REVERSAL + "\n", settings=settings
    )
    assert not created_again
    assert again == record  # same hash: the existing record, nothing re-run, name unchanged
    assert [r.code_hash for r in store.list_all(ctx.conn)] == [record.code_hash]

    # Never deleted, never changed.
    with pytest.raises(sqlite3.IntegrityError, match="never deleted"):
        ctx.conn.execute("DELETE FROM custom_signal")
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        ctx.conn.execute("UPDATE custom_signal SET passed=1")


def test_a_failed_conformance_is_recorded_but_not_usable(
    tmp_path: Path, settings: SandboxSettings
) -> None:
    ctx = make_ctx(tmp_path)
    record, created = register_custom_signal(ctx.conn, "broken", NAN_ONLY, settings=settings)
    assert created
    assert not record.passed
    assert store.get(ctx.conn, record.code_hash) == record  # on record ...
    assert record.summary()["usable"] is False
    with (  # ... but it cannot be opened for an engine
        pytest.raises(SpecError, match="failed conformance \\(not_all_nan"),
        open_custom_signal(ctx.conn, record.code_hash, settings=settings),
    ):
        pass
    same, created_again = register_custom_signal(ctx.conn, "broken", NAN_ONLY, settings=settings)
    assert (same.passed, created_again) == (False, False)  # registering again does not launder it
    with (
        pytest.raises(SpecError, match="no custom signal with hash"),
        open_custom_signal(ctx.conn, "0" * 64, settings=settings),
    ):
        pass


def _spec(signal_name: str) -> BacktestSpec:
    return BacktestSpec(
        dataset="memory",
        period={"start": "2000-01-01", "end": "2001-01-01"},  # type: ignore[arg-type]
        signal=SignalSpec(name=signal_name, params={"lookback": 5}),
        portfolio=PortfolioSpec(rule="long_short_quantile", quantile=0.3),
        costs=CostSpec(commission_bps=1.0, half_spread_bps=2.0),
    )


def test_engine_runs_a_custom_signal_through_the_sandbox(
    tmp_path: Path,
    settings: SandboxSettings,
    level: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backtest with ``custom:<hash>`` equals the same backtest with the built-in signal.

    The registry hook does not exist yet (signals.py is not ours to edit), so the test
    places the proxy ``SignalDef`` under the custom name for the duration of the run, which
    is what the hook will do. Only the proxy enters this process, never the code.
    """
    ctx = make_ctx(tmp_path)
    record, _ = register_custom_signal(
        ctx.conn, "my_reversal", REVERSAL, settings=settings, level=level
    )  # type: ignore[arg-type]
    rng = np.random.default_rng(9)
    panel: Panel = synthetic_panel(0.01 * rng.standard_normal((90, 10)), first_index=6)
    expected = run_backtest(panel, _spec("reversal"))

    with open_custom_signal(ctx.conn, record.code_hash, settings=settings, level=level) as session:  # type: ignore[arg-type]
        definition = custom_signal_def(record.code_hash, session)
        assert isinstance(definition.fn, SandboxedSignal)
        assert definition.defaults == {"lookback": 5}
        assert definition.lookback({"lookback": 7}) == 7  # asked of the sandbox
        monkeypatch.setitem(builtin_signals.SIGNALS, record.reference, definition)
        got = run_backtest(panel, _spec(record.reference))
        with pytest.raises(SpecError, match="does not hold the requested"):
            custom_signal_def("f" * 64, session)
    assert not session._session.alive  # the child is gone when the context closes

    np.testing.assert_array_equal(got.nav, expected.nav)
    np.testing.assert_array_equal(got.turnover, expected.turnover)
    assert got.spec_hash != expected.spec_hash  # the code hash is part of the spec's identity
