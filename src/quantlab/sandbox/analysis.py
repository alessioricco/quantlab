# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Free-form analysis code in the sandbox: small tables and captured text come back.

The code runs at top level with three names bound: ``view`` (the point-in-time client at
the LAST decision of the panel the host loaded), ``np`` and ``table(name, columns)``. The
host loads the panel; when it is loaded in exploration scope nothing in or after the
holdout range is in it, so there is nothing beyond the boundary to serve.

This module does not touch the trial ledger. On real data the caller must record the
execution first (``quantlab.tools.sandbox_tools`` does); eyeballing many cuts of the data
is multiple testing too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quantlab.data.pit import Panel
from quantlab.sandbox import protocol
from quantlab.sandbox.errors import SandboxProtocolError
from quantlab.sandbox.runner import IsolationLevel, SandboxSession
from quantlab.sandbox.settings import SandboxLimits, SandboxSettings

MAX_CELL_CHARS = 200


@dataclass(frozen=True)
class AnalysisResult:
    tables: list[dict[str, Any]]  # {"name", "columns": [...], "rows": [[...], ...]}
    text: str
    text_truncated: bool
    isolation_level: str


def _validated_tables(raw: Any, limits: SandboxLimits) -> list[dict[str, Any]]:
    """Tables from the child are untrusted: re-check every bound the child was told."""
    if not isinstance(raw, list) or len(raw) > limits.max_tables:
        raise SandboxProtocolError("the sandbox returned too many tables or a malformed list")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise SandboxProtocolError("the sandbox returned a malformed table")
        name, columns, rows = item.get("name"), item.get("columns"), item.get("rows")
        if (
            not isinstance(name, str)
            or not isinstance(columns, list)
            or not isinstance(rows, list)
            or len(columns) > limits.max_cols
            or len(rows) > limits.max_rows
            or not all(isinstance(c, str) for c in columns)
        ):
            raise SandboxProtocolError("the sandbox returned a table outside the size limits")
        clean: list[list[Any]] = []
        for row in rows:
            if not isinstance(row, list) or len(row) != len(columns):
                raise SandboxProtocolError("the sandbox returned a ragged table")
            cells: list[Any] = []
            for cell in row:
                if cell is None or isinstance(cell, (bool, int, float)):
                    cells.append(cell)
                elif isinstance(cell, str):
                    cells.append(cell[:MAX_CELL_CHARS])
                else:
                    raise SandboxProtocolError("the sandbox returned a non-scalar table cell")
            clean.append(cells)
        out.append({"name": name[:80], "columns": [c[:80] for c in columns], "rows": clean})
    return out


def run_analysis(
    source: str,
    panel: Panel,
    *,
    settings: SandboxSettings | None = None,
    level: IsolationLevel | None = None,
    limits: SandboxLimits | None = None,
    precheck: bool = True,
) -> AnalysisResult:
    """Execute ``source`` once in a fresh sandbox against ``panel``."""
    session = SandboxSession(
        source, "analysis", settings=settings, level=level, limits=limits, precheck=precheck
    )
    view = panel.view(panel.n_times - 1)
    with session:
        reply = session.request({"op": "run", "meta": protocol.view_meta(view)}, view=view)
    text = str(reply.get("text", ""))[: session.limits.max_text_chars]
    return AnalysisResult(
        tables=_validated_tables(reply.get("tables", []), session.limits),
        text=text,
        text_truncated=bool(reply.get("text_truncated"))
        or len(str(reply.get("text", ""))) > len(text),
        isolation_level=session.level,
    )
