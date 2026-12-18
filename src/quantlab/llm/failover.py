# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""One model served by an ordered list of servers: ask the first, move to the next only
when it cannot answer.

For a local model with a fast server and a slower one behind it (for example a dedicated
inference server and Ollama on the same machine). The router sees a single model under
the first server's name; every call records which server answered (``answered_by``).

Escalation happens on a connection failure, a timeout or a server error (HTTP 5xx or
429), never on a request the server refused (4xx): that request would be refused again,
and the error must reach the caller. Once a server has failed, the model stays on the
next one for the rest of its life, so one conversation does not switch back and forth.

The model counts as local only if every server is local: private mode must not send a
prompt to a hosted fallback.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from quantlab.llm.port import ChatModel, Message, ModelError, ModelResponse, ToolSpec

log = logging.getLogger(__name__)

ESCALATE_KINDS = {"connection", "timeout"}


def served_by(model: ChatModel) -> str:
    """The name to record for a call: the server that answered it, for a failover model."""
    return getattr(model, "answered_by", None) or model.info.name


def cannot_answer(exc: ModelError) -> bool:
    """True when another server could answer the same request."""
    if exc.kind in ESCALATE_KINDS:
        return True
    return exc.status is not None and (exc.status >= 500 or exc.status == 429)


class FailoverModel:
    def __init__(self, backends: Sequence[ChatModel]) -> None:
        if not backends:
            raise ValueError("a failover model needs at least one server")
        self.backends: list[ChatModel] = list(backends)
        first = self.backends[0].info
        self.info = first.model_copy(update={"local": all(b.info.local for b in self.backends)})
        self._active = 0
        self.answered_by: str = first.name

    def __repr__(self) -> str:
        return f"FailoverModel({[b.info.name for b in self.backends]!r})"

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        response_schema: dict[str, Any] | None = None,
        max_tokens: int,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> ModelResponse:
        while True:
            backend = self.backends[self._active]
            self.answered_by = backend.info.name
            try:
                resp = backend.complete(
                    messages,
                    tools=tools,
                    response_schema=response_schema,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                )
            except ModelError as exc:
                if not cannot_answer(exc) or self._active + 1 >= len(self.backends):
                    raise
                self._active += 1
                log.warning(
                    "model server %s could not answer (%s); using %s from now on",
                    backend.info.name,
                    exc.kind,
                    self.backends[self._active].info.name,
                )
                continue
            if resp.model is None:
                resp.model = backend.info.name
            return resp
