"""Making sandboxed custom code resolvable for the duration of a run.

Shared by every tool and command that executes a spec, so that a spec naming
``custom:<hash>`` works the same everywhere. Custom code never runs in this process: the
definitions installed here are proxies whose calls go to a sandbox session.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from quantlab.engines.backtest import signals
from quantlab.research.context import ResearchContext
from quantlab.sandbox import store as sandbox_store
from quantlab.sandbox.registry import custom_signal_def, open_custom_signal


@contextmanager
def custom_signals(ctx: ResearchContext, *specs: object) -> Iterator[None]:
    """Open a sandbox session for every ``custom:<hash>`` signal the specs reference and
    make it resolvable while the block runs. Custom code never runs in this process."""
    with ExitStack() as stack:
        extra: dict[str, Any] = {}
        for spec in specs:
            signal = getattr(spec, "signal", None)  # forecast specs have no signal
            if signal is None or signal.name in extra:
                continue
            digest = sandbox_store.parse_reference(signal.name)
            if digest is not None:
                session = stack.enter_context(open_custom_signal(ctx.conn, digest))
                extra[signal.name] = custom_signal_def(digest, session)
        if extra:
            stack.enter_context(signals.use_signals(extra))
        yield
