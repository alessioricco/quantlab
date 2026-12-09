"""Registering custom signals and opening them for use by an engine.

Registration runs the conformance suite and stores the code by content hash with the
result. A signal that failed is recorded and cannot be opened. Opening yields a live
sandbox session; :func:`custom_signal_def` wraps it as a ``SignalDef`` so the backtest
engine can call it like a built-in signal while the code stays in the sandbox.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from quantlab.domain.errors import SpecError
from quantlab.engines.backtest.signals import SignalDef
from quantlab.sandbox import store
from quantlab.sandbox.conformance import ConformanceReport, run_conformance
from quantlab.sandbox.runner import IsolationLevel
from quantlab.sandbox.settings import SandboxSettings
from quantlab.sandbox.signals import SandboxedSignal, SignalSession
from quantlab.sandbox.store import CustomSignalRecord


def register_custom_signal(
    conn: sqlite3.Connection,
    name: str,
    source: str,
    *,
    settings: SandboxSettings | None = None,
    level: IsolationLevel | None = None,
) -> tuple[CustomSignalRecord, bool]:
    """Run conformance and store the result. Returns ``(record, created)``.

    Idempotent: the same code has the same hash, and a hash already on record is returned
    as it is, pass or fail, without running anything. A failed signal stays failed; fix
    the code (which changes the hash) and register again.
    """
    digest = store.code_hash(source)
    existing = store.get(conn, digest)
    if existing is not None:
        return existing, False
    report: ConformanceReport = run_conformance(source, settings=settings, level=level)
    record = store.insert(
        conn,
        digest=digest,
        name=name,
        source=source,
        passed=report.passed,
        conformance=report.as_dict(),
        isolation_level=report.isolation_level,
    )
    return record, True


def usable_record(conn: sqlite3.Connection, code_hash: str) -> CustomSignalRecord:
    record = store.get(conn, code_hash)
    if record is None:
        raise SpecError(
            f"no custom signal with hash {code_hash}; register it with signal_register_custom"
        )
    if not record.passed:
        failed = next((c for c in record.conformance.get("checks", []) if not c.get("passed")), {})
        raise SpecError(
            f"custom signal {code_hash[:12]} failed conformance ({failed.get('name', 'unknown')}: "
            f"{failed.get('detail', '')}) and cannot be used"
        )
    return record


@contextmanager
def open_custom_signal(
    conn: sqlite3.Connection,
    code_hash: str,
    *,
    settings: SandboxSettings | None = None,
    level: IsolationLevel | None = None,
) -> Iterator[SignalSession]:
    """A live sandbox session for a registered, conforming custom signal. Keep it open for
    the whole backtest; it is closed (and the child killed) on exit."""
    record = usable_record(conn, code_hash)
    session = SignalSession(
        record.source, settings=settings, level=level, code_hash=record.code_hash
    )
    with session:
        yield session


def custom_signal_def(code_hash: str, session: SignalSession) -> SignalDef:
    """The ``SignalDef`` an engine uses for ``custom:<code_hash>``: every call, including
    the lookback query, goes to the sandbox session."""
    if session.code_hash != code_hash:
        raise SpecError("the sandbox session does not hold the requested custom signal")
    features = session.features
    return SignalDef(
        fn=SandboxedSignal(session),
        lookback=session.lookback,
        features=lambda params: features,
        defaults=dict(session.defaults),
        description=session.description or f"custom signal {code_hash[:12]}",
    )
