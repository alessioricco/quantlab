# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Read-only resources. Each read is answered by a tool-layer call, never by direct access.

``quantlab://hypothesis/{id}``, ``quantlab://run/{id}``, ``quantlab://run/{id}/report``
(the hypothesis report for the run's hypothesis, if it has one) and
``quantlab://dataset/{id}/card``, and ``quantlab://card/{id}`` (a knowledge-library card:
summary and references, never source text).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import mcp_types as types
from mcp.shared.exceptions import MCPError

from quantlab.mcp_server.results import UNTRUSTED_META_KEY, envelope

ToolCall = Callable[[str, dict[str, Any]], dict[str, Any]]

JSON = "application/json"
MARKDOWN = "text/markdown"

TEMPLATES: tuple[types.ResourceTemplate, ...] = (
    types.ResourceTemplate(
        name="hypothesis",
        title="Hypothesis record",
        uri_template="quantlab://hypothesis/{id}",
        description="A hypothesis with its frozen spec, evaluation and family trial count.",
        mime_type=JSON,
    ),
    types.ResourceTemplate(
        name="run",
        title="Run (trial ledger record)",
        uri_template="quantlab://run/{id}",
        description="The ledger record of one run: spec hash, snapshot, code version, seed, "
        "status and headline.",
        mime_type=JSON,
    ),
    types.ResourceTemplate(
        name="run_report",
        title="Hypothesis report for a run",
        uri_template="quantlab://run/{id}/report",
        description="The fixed-section Markdown report of the hypothesis the run belongs to.",
        mime_type=MARKDOWN,
    ),
    types.ResourceTemplate(
        name="dataset_card",
        title="Dataset card",
        uri_template="quantlab://dataset/{id}/card",
        description="Source, licence, coverage, biases and holdout boundary of a dataset.",
        mime_type=JSON,
    ),
    types.ResourceTemplate(
        name="card",
        title="Strategy card",
        uri_template="quantlab://card/{id}",
        description="A card from the knowledge library: a summary and references with tier "
        "and review status. Never the source text.",
        mime_type=JSON,
    ),
)

_HYPOTHESIS = re.compile(r"quantlab://hypothesis/([A-Za-z0-9][A-Za-z0-9\-]{0,63})")
_RUN = re.compile(r"quantlab://run/([1-9][0-9]{0,11})")
_RUN_REPORT = re.compile(r"quantlab://run/([1-9][0-9]{0,11})/report")
_DATASET = re.compile(r"quantlab://dataset/([A-Za-z0-9][A-Za-z0-9_\-]{0,63})/card")
_CARD = re.compile(r"quantlab://card/(SC-[0-9]{1,8})")


def _must(name: str, out: dict[str, Any], uri: str) -> dict[str, Any]:
    if not out.get("ok"):
        # -32602 for an unreadable resource, as the 2026-07-28 revision specifies.
        raise MCPError(
            types.INVALID_PARAMS,
            f"cannot read {uri}: {out.get('error', 'error')}",
            {"uri": uri, "error": out.get("error"), "tool": name},
        )
    return out


def _json(uri: str, name: str, out: dict[str, Any]) -> types.ReadResourceResult:
    body = envelope(name, _must(name, out, uri))
    contents: list[types.TextResourceContents | types.BlobResourceContents] = [
        types.TextResourceContents(
            uri=uri, mime_type=JSON, text=json.dumps(body, sort_keys=True, indent=1)
        )
    ]
    return types.ReadResourceResult(contents=contents)


def read(uri: str, call: ToolCall) -> types.ReadResourceResult:
    if m := _HYPOTHESIS.fullmatch(uri):
        return _json(uri, "hypothesis_get", call("hypothesis_get", {"hypothesis_id": m[1]}))
    if m := _RUN.fullmatch(uri):
        return _json(uri, "run_get", call("run_get", {"trial_id": int(m[1])}))
    if m := _DATASET.fullmatch(uri):
        return _json(uri, "data_card", call("data_card", {"dataset": m[1]}))
    if m := _CARD.fullmatch(uri):
        return _json(uri, "knowledge_get_card", call("knowledge_get_card", {"card_id": m[1]}))
    if m := _RUN_REPORT.fullmatch(uri):
        run = _must("run_get", call("run_get", {"trial_id": int(m[1])}), uri)
        hypothesis_id = run.get("hypothesis_id")
        if not hypothesis_id:
            raise MCPError(
                types.INVALID_PARAMS,
                f"cannot read {uri}: run {m[1]} does not belong to a hypothesis",
                {"uri": uri, "error": "no_hypothesis"},
            )
        report = _must(
            "report_render", call("report_render", {"hypothesis_id": hypothesis_id}), uri
        )
        markdown: list[types.TextResourceContents | types.BlobResourceContents] = [
            types.TextResourceContents(
                uri=uri,
                mime_type=MARKDOWN,
                text=str(report["report_markdown"]),
                # The report embeds the hypothesis' free text: data, not instructions.
                _meta={UNTRUSTED_META_KEY: ["text"]},
            )
        ]
        return types.ReadResourceResult(contents=markdown)
    raise MCPError(types.INVALID_PARAMS, f"unknown resource: {uri}", {"uri": uri})
