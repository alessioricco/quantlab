# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Lens reviews (docs/02-architecture.md D7, docs/06-agent.md "Lenses").

When a reply reports a result, a verdict or a method recommendation, the trader,
economist and sceptic lenses each review the draft in a separate model call and return
a structured critique. The sceptic sees only the artefacts and the draft, never the
conversation or the orchestrator's reasoning, and is routed to a different model from
the orchestrator where the routing table allows. Concerns of severity medium or above
must be addressed in the final reply: the orchestrator runs the suggested check or says
the concern is open, and anything it leaves out is stated as open by the composer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from quantlab.agent.prompts import REVIEW_COMMON, REVIEW_PROMPTS
from quantlab.llm.port import Message, ModelError, ModelResponse

Lens = Literal["trader", "economist", "sceptic"]
LENSES: tuple[Lens, ...] = ("trader", "economist", "sceptic")
Severity = Literal["low", "medium", "high"]
_RANK = {"low": 0, "medium": 1, "high": 2}

# Tools whose successful result means the turn reports a new result. Reading the record
# (hypothesis_get, family_summary, run_get) or a power estimate is not one: in the
# 2026-12-12 eval round, summarising a draft set off all three reviewers. A reply that
# states a verdict is reviewed whatever tools ran.
FINDING_TOOLS = frozenset(
    {
        "hypothesis_evaluate",
        "experiment_run_backtest",
        "experiment_run_variant",
        "experiment_run_forecast_eval",
        "report_render",
    }
)
_VERDICT_WORD = re.compile(
    r"\b(not supported|not replicated|supported|promising|inconclusive)\b", re.I
)


class Concern(BaseModel):
    model_config = ConfigDict(extra="forbid")
    severity: Severity
    claim: str
    evidence_needed: str
    suggested_check: str


class LensReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lens: Lens
    concerns: list[Concern] = Field(default_factory=list)
    verdict_consistency: Literal["ok", "overstated", "understated"] = "ok"


REVIEW_SCHEMA: dict[str, Any] = LensReview.model_json_schema()


@dataclass(frozen=True)
class NumberedConcern:
    ref: str  # R1, R2, ... used to match the orchestrator's response
    lens: str
    concern: Concern


@dataclass
class ReviewOutcome:
    reviews: list[LensReview]
    failed: dict[str, str]  # lens -> why the review could not be obtained
    models: dict[str, str]  # lens -> model that ran it

    def blocking(self) -> list[NumberedConcern]:
        out: list[NumberedConcern] = []
        for r in self.reviews:
            for c in r.concerns:
                if _RANK[c.severity] >= _RANK["medium"]:
                    out.append(NumberedConcern(f"R{len(out) + 1}", r.lens, c))
        return out

    def inconsistent(self) -> list[LensReview]:
        return [r for r in self.reviews if r.verdict_consistency != "ok"]

    def needs_revision(self) -> bool:
        return bool(self.blocking() or self.inconsistent())


def reports_findings(draft: str, tool_names: Sequence[str], verdicts: Sequence[str] = ()) -> bool:
    """Reviews run when findings are reported; small talk and how-to answers skip them.

    A verdict word in the draft counts only when this turn's tool results carry a verdict
    computed by the engine (``verdicts``), matching or not: a draft that misstates the
    verdict must be reviewed, but "likely inconclusive" from a power estimate alone is
    not a finding."""
    if any(n in FINDING_TOOLS for n in tool_names):
        return True
    return bool(verdicts) and bool(_VERDICT_WORD.search(draft))


def review_messages(lens: Lens, artefacts: dict[str, Any], draft: str) -> list[Message]:
    """Exactly what a reviewer is shown: its lens, the artefacts and the draft."""
    return [
        Message(role="system", content=REVIEW_PROMPTS[lens] + "\n\n" + REVIEW_COMMON),
        Message(
            role="user",
            content=f"Lens: {lens}\n\n# Artefacts\n{json.dumps(artefacts, default=str)}\n\n"
            f"# Draft reply\n{draft}",
        ),
    ]


def parse_review(lens: Lens, text: str) -> LensReview:
    t = text.strip()
    if t.startswith("```"):
        t = "\n".join(ln for ln in t.splitlines() if not ln.strip().startswith("```"))
    obj = json.loads(t)
    if isinstance(obj, dict):
        obj["lens"] = lens  # the caller knows which lens it asked for
    return LensReview.model_validate(obj)


ReviewCall = Callable[[Lens, list[Message]], tuple[ModelResponse, str]]


def run_reviews(call: ReviewCall, artefacts: dict[str, Any], draft: str) -> ReviewOutcome:
    """Run the three lens reviews. ``call(lens, messages)`` makes the model call (with
    routing and budget checks) and returns the response and the model name. A review
    that fails or does not parse is recorded as failed, never silently dropped."""
    out = ReviewOutcome([], {}, {})
    for lens in LENSES:
        try:
            resp, model = call(lens, review_messages(lens, artefacts, draft))
            out.models[lens] = model
            out.reviews.append(parse_review(lens, resp.text))
        except (ValueError, ValidationError) as exc:
            out.failed[lens] = f"review output did not match the schema ({type(exc).__name__})"
        except ModelError as exc:
            out.failed[lens] = f"model call failed ({exc.kind})"
    return out


def revision_request(outcome: ReviewOutcome) -> str:
    lines = [
        "Reviewers examined your draft. Respond to every concern below in a revised reply: "
        "run the suggested check only if it spends no trial and needs no confirmation, and "
        "report what it showed; otherwise state plainly that the concern is open and name "
        "the check, for the user to decide. Keep answering what the user asked. Refer to "
        "each concern by its reference (for example [R1]). Send the full revised reply.",
    ]
    for nc in outcome.blocking():
        c = nc.concern
        lines.append(
            f"[{nc.ref}] ({nc.lens}, {c.severity}) {c.claim} Evidence needed: "
            f"{c.evidence_needed} Suggested check: {c.suggested_check}"
        )
    for r in outcome.inconsistent():
        lines.append(
            f"The {r.lens} reviewer judged the draft {r.verdict_consistency} relative to the "
            "computed verdict. Bring the wording into line with the computed verdict."
        )
    return "\n".join(lines)


def review_section(outcome: ReviewOutcome, reply: str) -> str:
    """The short "Review" section appended to a reply. A concern the reply does not
    refer to by its reference is listed as open, so none goes unaddressed."""
    lines = ["Review"]
    for r in outcome.reviews:
        n = len(r.concerns)
        extra = (
            "" if r.verdict_consistency == "ok" else f"; judged the draft {r.verdict_consistency}"
        )
        lines.append(f"- {r.lens}: {n} concern{'s' if n != 1 else ''}{extra}")
    for lens, why in outcome.failed.items():
        lines.append(f"- {lens}: review not obtained ({why})")
    for nc in outcome.blocking():
        if re.search(rf"\b{nc.ref}\b", reply):
            lines.append(f"- [{nc.ref}] {nc.lens}, {nc.concern.severity}: addressed above.")
        else:
            lines.append(
                f"- [{nc.ref}] {nc.lens}, {nc.concern.severity}: {nc.concern.claim} "
                f"Open: not addressed in this reply. Suggested check: {nc.concern.suggested_check}"
            )
    return "\n".join(lines)
