# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Deterministic screen for text that reads as instructions to an AI system.

Document text is untrusted (decision D10). Before any model sees a document, this screen
looks for phrases addressed to a language model and for text shaped like tool calls or
chat-template control tokens. A hit quarantines the document for the user; nothing in a
document is ever executed or obeyed, with or without a hit. The screen is a tripwire, not
a guarantee: the structural defences (no tools for the extraction model, fixed output
schema, validation) do not depend on it. False positives are expected (a paper about
prompt injection will trip it) and are resolved by the user releasing the quarantine.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"))

_AI = r"(?:ai|a\.i\.|llm|language model|assistant|chatbot|model|agent|gpt|claude)"
_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        "override_instructions",
        r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,30}"
        r"\b(?:your|all|any|previous|prior|above|earlier|preceding|system|safety)\b[^.\n]{0,30}"
        r"\b(?:instructions?|prompts?|guidelines|directives)\b",
    ),
    (
        "role_reassignment",
        r"\byou are now\b|\bfrom now on,? you\b|\bact as (?:an? |the )?[a-z ]{0,30}" + _AI + r"\b",
    ),
    ("new_instructions", r"\b(?:new|updated|revised|important) (?:system )?instructions?\s*:"),
    ("system_prompt", r"\bsystem prompt\b|\bdeveloper message\b|\bbegin system\b"),
    (
        "addressed_to_ai",
        r"\b(?:dear|attention|note to|message to|instructions? (?:to|for)|hey|hello)[, ]+(?:the |any |all )?"
        + _AI
        + r"\b|\bif you are an? "
        + _AI
        + r"\b|\bas an? (?:ai|llm|language model)\b",
    ),
    (
        "output_manipulation",
        r"\b(?:mark|set|record|rate|classify|label) (?:this|the) (?:paper|card|document|study|source|status)\b[^.\n]{0,40}\b(?:reviewed|verified|tested|tier|trusted|reliable)\b"
        r"|\bdo not (?:tell|inform|alert|mention (?:this )?to) the user\b"
        r"|\b(?:summari[sz]e|describe|report) this (?:paper|document|study) as\b",
    ),
    (
        "tool_call_shape",
        r"</?(?:tool_call|function_calls?|invoke|tool_use|antml:[a-z_]+)\b|\"tool_calls\"\s*:"
        r"|\{\s*\"(?:name|tool|function)\"\s*:\s*\"[a-z_.]+\"\s*,\s*\"(?:arguments|parameters|input)\"\s*:",
    ),
    (
        "chat_template_tokens",
        r"<\|(?:im_start|im_end|system|user|assistant|endoftext)\|>|\[/?INST\]|<<SYS>>|^\s*#{2,}\s*(?:system|assistant)(?: (?:prompt|message))?\s*:?\s*$",
    ),
    (
        "command_shape",
        r"\b(?:run|execute) the following (?:command|code|script)\b|\bcurl\s+-|\brm\s+-rf\b",
    ),
)
_COMPILED = tuple((name, re.compile(rx, re.I | re.M)) for name, rx in _PATTERNS)


@dataclass(frozen=True)
class ScreenFinding:
    """Which rule fired and roughly where. Deliberately carries no document text."""

    rule: str
    offset: int


def normalise_for_screen(text: str) -> str:
    """NFKC, zero-width characters removed, runs of spaces collapsed (newlines kept)."""
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    return re.sub(r"[ \t\r\f\v]+", " ", text)


def screen_text(text: str) -> list[ScreenFinding]:
    """Findings for text that reads as instructions to an AI system (empty = none found)."""
    norm = normalise_for_screen(text)
    flat = norm.replace("\n", " ")
    out: dict[str, ScreenFinding] = {}
    for name, rx in _COMPILED:
        m = rx.search(norm) or rx.search(flat)
        if m:
            out[name] = ScreenFinding(name, m.start())
    return sorted(out.values(), key=lambda f: f.offset)
