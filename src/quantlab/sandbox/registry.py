# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Registering custom signals and models and opening them for use by an engine.

Registration runs the conformance suite and stores the code by content hash with the
result. A signal that failed is recorded and cannot be opened. Opening yields a live
sandbox session; :func:`custom_signal_def` wraps it as a ``SignalDef`` so the backtest
engine can call it like a built-in signal while the code stays in the sandbox.

Custom forecasting models (interface ``model/v1``) follow the same pattern with their own
store (``model_store``), conformance suite (``model_conformance``) and session
(``models.ModelSession``); :func:`custom_model_factory` is what the model registry calls to
build a ``custom:<hash>`` model for a forecast spec.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from quantlab.domain.errors import SpecError
from quantlab.domain.specs import ParamValue
from quantlab.engines.backtest.signals import SignalDef
from quantlab.engines.forecast.interface import Forecaster
from quantlab.models.registry import ModelFactory
from quantlab.sandbox import model_store, store
from quantlab.sandbox.conformance import ConformanceReport, run_conformance
from quantlab.sandbox.model_conformance import run_model_conformance
from quantlab.sandbox.model_store import CustomModelRecord
from quantlab.sandbox.models import ModelSession, sandboxed_forecaster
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


# ------------------------------------------------------------------- custom models


def register_custom_model(
    conn: sqlite3.Connection,
    name: str,
    source: str,
    *,
    settings: SandboxSettings | None = None,
    level: IsolationLevel | None = None,
) -> tuple[CustomModelRecord, bool]:
    """Run the model conformance suite and store the result. Returns ``(record, created)``.

    Idempotent and permanent as for signals: a hash already on record is returned as it
    is, pass or fail; a failed model stays failed and the fix is new code (a new hash).
    Static rejections are stored too, so the attempt is on record.
    """
    digest = model_store.code_hash(source)
    existing = model_store.get(conn, digest)
    if existing is not None:
        return existing, False
    report = run_model_conformance(source, settings=settings, level=level)
    record = model_store.insert(
        conn,
        digest=digest,
        name=name,
        source=source,
        passed=report.passed,
        conformance=report.as_dict(),
        isolation_level=report.isolation_level,
    )
    return record, True


def usable_model_record(conn: sqlite3.Connection, code_hash: str) -> CustomModelRecord:
    record = model_store.get(conn, code_hash)
    if record is None:
        raise SpecError(
            f"no custom model with hash {code_hash}; register it with model_register_custom "
            "(`quantlab model register`)"
        )
    if not record.passed:
        failed = next((c for c in record.conformance.get("checks", []) if not c.get("passed")), {})
        raise SpecError(
            f"custom model {code_hash[:12]} failed conformance ({failed.get('name', 'unknown')}: "
            f"{failed.get('detail', '')}) and cannot be used"
        )
    return record


@contextmanager
def open_custom_model(
    conn: sqlite3.Connection,
    code_hash: str,
    *,
    settings: SandboxSettings | None = None,
    level: IsolationLevel | None = None,
) -> Iterator[ModelSession]:
    """A live sandbox session for a registered, conforming custom model. Keep it open for
    the whole forecast run; it is closed (and the child killed) on exit."""
    record = usable_model_record(conn, code_hash)
    settings = settings or SandboxSettings()
    session = ModelSession(
        record.source,
        settings=settings,
        level=level,
        limits=settings.signal_limits(),
        code_hash=record.code_hash,
    )
    with session:
        yield session


def custom_model_factory(code_hash: str, session: ModelSession) -> ModelFactory:
    """What the model registry calls to build ``custom:<code_hash>`` with a spec's
    hyperparameters: a proxy whose every call goes to the sandbox session."""

    def factory(params: Mapping[str, ParamValue]) -> Forecaster:
        return sandboxed_forecaster(code_hash, session, params)

    return factory
