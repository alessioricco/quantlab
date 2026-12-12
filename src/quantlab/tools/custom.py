# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Making sandboxed custom code resolvable for the duration of a run.

Shared by every tool and command that executes a spec, so that a spec naming
``custom:<hash>`` works the same everywhere. Custom code never runs in this process: the
definitions installed here are proxies whose calls go to a sandbox session.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.backtest import signals
from quantlab.models import registry as model_registry
from quantlab.models.registry import ModelFactory
from quantlab.research.context import ResearchContext
from quantlab.sandbox import store as sandbox_store
from quantlab.sandbox.registry import (
    custom_model_factory,
    custom_signal_def,
    open_custom_model,
    open_custom_signal,
)


@contextmanager
def custom_signals(ctx: ResearchContext, *specs: object) -> Iterator[None]:
    """Open a sandbox session for every ``custom:<hash>`` signal (backtest specs) and model
    (forecast specs) the specs reference, and make each resolvable while the block runs.
    One session per piece of code, shared by every reference to it. Custom code never runs
    in this process."""
    with ExitStack() as stack:
        extra: dict[str, Any] = {}
        models: dict[str, ModelFactory] = {}
        for spec in specs:
            signal = getattr(spec, "signal", None)  # forecast specs have no signal
            if signal is not None and signal.name not in extra:
                digest = sandbox_store.parse_reference(signal.name)
                if digest is not None:
                    session = stack.enter_context(open_custom_signal(ctx.conn, digest))
                    extra[signal.name] = custom_signal_def(digest, session)
            if isinstance(spec, ForecastSpec):
                for ref in spec.models:
                    digest = sandbox_store.parse_reference(ref.name)
                    if digest is None or ref.name in models:
                        continue
                    model_session = stack.enter_context(open_custom_model(ctx.conn, digest))
                    models[ref.name] = custom_model_factory(digest, model_session)
        if extra:
            stack.enter_context(signals.use_signals(extra))
        if models:
            stack.enter_context(model_registry.use_models(models))
        yield
