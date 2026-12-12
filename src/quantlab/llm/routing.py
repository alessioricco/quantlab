# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Model routing by task type (docs/02-architecture.md D8, docs/06-agent.md "Routing").

A table maps each task type to an ordered list of model names. A model is eligible for
a task only if its capabilities (probe results when the probes ran, otherwise what was
declared) allow it. Private mode removes every non-local model. When nothing is left,
``NoModelAvailable`` says exactly why: the agent states the limitation instead of
degrading silently.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, get_args

from quantlab.llm.port import ChatModel, ModelInfo

TaskType = Literal[
    "orchestration", "sceptic_review", "review", "extraction", "summarisation", "code"
]
TASKS: tuple[TaskType, ...] = get_args(TaskType)


class NoModelAvailable(Exception):
    def __init__(self, task: str, reasons: list[str], *, private: bool) -> None:
        self.task = task
        self.reasons = reasons
        self.private = private
        super().__init__(self.explain())

    def explain(self) -> str:
        head = f"No model is available for {self.task.replace('_', ' ')}"
        if self.private:
            head += " in private mode (only local models may be used)"
        if not self.reasons:
            return head + ": no model is configured."
        return head + ": " + "; ".join(self.reasons) + "."


def ineligible_reason(info: ModelInfo, task: TaskType) -> str | None:
    """Why ``info`` cannot do ``task``, or ``None`` if it can."""
    if task == "orchestration":
        if info.can_orchestrate():
            return None
        if info.probes.ran:
            failed = [p for p in ("tool_call", "refrains", "two_step") if p in info.probes.failed()]
            return f"failed tool-calling probes ({', '.join(failed) or 'not run'})"
        return "does not support tool calling"
    if task in ("sceptic_review", "review", "extraction"):
        if info.can_structure():
            return None
        return (
            "failed the JSON-schema probe"
            if info.probes.json_schema is False
            else "does not support schema-constrained output"
        )
    if task == "code":
        return None if info.can_code() else "failed the coding probe"
    return None  # summarisation needs plain text only


def default_table(models: Mapping[str, ChatModel]) -> dict[TaskType, list[str]]:
    """Strongest models first for orchestration and the sceptic (different ones where
    possible); cheapest first for extraction and summarisation. "Strongest" is taken as
    the order in which models were configured; cost breaks the tie for the cheap tasks."""
    names = list(models)
    cheap = sorted(
        names,
        key=lambda n: (
            models[n].info.cost_per_input_token + models[n].info.cost_per_output_token,
            names.index(n),
        ),
    )
    sceptic = names[1:] + names[:1] if len(names) > 1 else list(names)
    return {
        "orchestration": list(names),
        "sceptic_review": sceptic,
        "review": list(names),
        "extraction": list(cheap),
        "summarisation": list(cheap),
        "code": list(names),
    }


class Router:
    def __init__(
        self,
        models: Mapping[str, ChatModel],
        table: Mapping[str, Sequence[str]] | None = None,
        *,
        private: bool = False,
    ) -> None:
        self.models: dict[str, ChatModel] = dict(models)
        base = default_table(self.models)
        if table:
            for task, names in table.items():
                if task not in TASKS:
                    raise ValueError(f"unknown task type '{task}' in routing table")
                base[task] = list(names)  # type: ignore[index]
        self.table: dict[TaskType, list[str]] = base
        self.private = private

    def _screen(self, task: TaskType) -> tuple[list[ChatModel], list[str]]:
        ok: list[ChatModel] = []
        reasons: list[str] = []
        for name in self.table.get(task, []):
            model = self.models.get(name)
            if model is None:
                reasons.append(f"{name}: not configured")
                continue
            if self.private and not model.info.local:
                reasons.append(f"{name}: hosted, removed by private mode")
                continue
            why = ineligible_reason(model.info, task)
            if why:
                reasons.append(f"{name}: {why}")
                continue
            ok.append(model)
        return ok, reasons

    def candidates(self, task: TaskType) -> list[ChatModel]:
        return self._screen(task)[0]

    def pick(self, task: TaskType, *, avoid: str | None = None) -> ChatModel:
        """First eligible model. With ``avoid``, prefer a model with a different name
        (used to route the sceptic away from the orchestrator) but fall back to it."""
        ok, reasons = self._screen(task)
        if not ok:
            raise NoModelAvailable(task, reasons, private=self.private)
        if avoid is not None:
            for m in ok:
                if m.info.name != avoid:
                    return m
        return ok[0]

    def available(self, task: TaskType) -> bool:
        return bool(self._screen(task)[0])

    def describe(self) -> dict[str, object]:
        """For ``/status`` and ``/model``: what each task is routed to and why not."""
        tasks: dict[str, object] = {}
        for task in TASKS:
            ok, reasons = self._screen(task)
            tasks[task] = {"models": [m.info.name for m in ok], "excluded": reasons}
        return {
            "private": self.private,
            "models": {
                n: {
                    "local": m.info.local,
                    "provider": m.info.provider,
                    "context_window": m.info.context_window,
                    "tool_protocol": m.info.tool_protocol,
                    "probed": m.info.probes.ran,
                    "failed_probes": m.info.probes.failed(),
                    "note": "JSON fallback tool protocol: slower and less reliable"
                    if m.info.tool_protocol == "json_fallback"
                    else "",
                }
                for n, m in self.models.items()
            },
            "tasks": tasks,
        }
