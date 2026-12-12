# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The deterministic grounding check (docs/06-agent.md, "Grounding check").

No figure reaches the user without provenance. Before a reply is shown, this module

1. extracts the numeric claims in the draft (numbers with a financial or statistical
   meaning: anything with a decimal point, a percent / basis-point / multiple unit or a
   currency sign, prices and other plain numbers of 1,000 or more (with or without
   thousands separators; years excepted), and integers that count something or follow a
   statistical term);
2. checks each against the numbers in the tool results of this conversation, within the
   rounding shown (``14%`` matches ``0.13997``; ``1,500`` matches ``1500``), or accepts it
   when its sentence carries a citation to a card or document (``[card:ID]``), or when it
   repeats a number the user wrote;
3. checks every verdict word against the verdict the engine computed for the hypothesis;
4. flags wording the product never uses ("works", "is profitable", "will", "should" or
   "is likely/expected to" + a price or return claim; docs/01-product.md).

Identifiers (``H-2026-0001``, ``T000123``, "trial 12"), dates and bare years are not
claims. The check is deliberately conservative: a general-knowledge figure without a
citation is flagged, because the check cannot tell it from an invented one.

Known limits, stated plainly: a figure is "matched" if *any* tool result contains it, so
a small integer can match by coincidence; the check does not verify that the figure is
attached to the right quantity; derived figures (a difference the model computed) do not
match and are flagged, which is the intended behaviour since the model does not compute.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

VERDICTS = ("not supported", "not replicated", "supported", "promising", "inconclusive")

_MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_ID_NOUNS = (
    r"(?:runs?|trials?|requests?|jobs?|calls?|hypothes[ie]s|pending|versions?|steps?|sections?|"
    r"figures?|tables?|milestones?|scenarios?|adr|ids?|no\.|number|items?|options?|points?)"
)
# Spans that are never numeric claims. Each is blanked (same length) before scanning.
_MASKS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[unverified\]|\[contradicts[^\]]*\]|\[wording[^\]]*\]"),
    re.compile(r"\[(?:card|doc|source|paper)[:\s][^\]]*\]", re.I),  # citations
    re.compile(r"https?://\S+"),
    re.compile(r"\b[A-Za-z]{1,4}-\d{4}-\d{2,}\b"),  # H-2026-0001
    re.compile(r"\b[A-Z]{1,3}-[0-9a-f]{6,}\b"),  # C-1a2b3c..., P-ab12cd34
    re.compile(r"\b[A-Za-z_]+\d[\w\-]*\b"),  # T000123, M6, sha256, top10
    re.compile(r"\b[0-9a-f]{12,}\b"),  # hashes
    re.compile(
        r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+\-]\d{2}:?\d{2})?)?"
    ),
    re.compile(r"\b\d{4}/\d{2}/\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b"),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?,?\s+\d{{4}}\b", re.I),
    re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,\s*\d{{4}}\b", re.I),
    re.compile(rf"\b{_MONTHS}\.?\s+\d{{4}}\b", re.I),
    re.compile(r"\bQ[1-4]\s+\d{4}\b"),
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"),  # clock times
    re.compile(rf"\b{_ID_NOUNS}\s+(?:id\s+)?#?\d+(?:\s*(?:,|and|&|/)\s*#?\d+)*\b", re.I),
    re.compile(r"#\d+"),
    re.compile(r"^\s*\d+[.)]\s", re.M),  # numbered list markers
)

_NUM = re.compile(
    r"(?<![\w.,])(?P<sign>[+\-−])?(?P<cur>[$€£])?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<unit>\s?%|\s?percent\b|\s?bps?\b|\s?basis points?\b|\s?pp\b|x\b|×)?"
    r"(?![\w]|\.\d|,\d{3})"
)
_COUNT_NOUNS = re.compile(
    r"^\s*(?:(?:distinct|daily|weekly|monthly|annual|trading|business|calendar|different|"
    r"separate|more|further|additional|independent|total|registered|counted|new|other|of the|"
    r"out of|of)\s+){0,2}"
    r"(?:trials?|variants?|runs?|observations?|obs\b|days?|weeks?|months?|years?|assets?|"
    r"stocks?|names?|securities|periods?|subperiods?|tests?|hypothes[ie]s|resamples?|"
    r"replications?|folds?|lags?|parameters?|configurations?|times\b|bars?|datasets?|"
    r"degrees of freedom|standard (?:errors?|deviations?)|sigma)",
    re.I,
)
_STAT_BEFORE = re.compile(
    r"(?:sharpe|returns?|p-?values?|\bp\b|t-?stat(?:istic)?s?|alpha|beta|drawdown|turnover|"
    r"volatility|\bvol\b|\bci\b|interval|\bn\b|count|power|effect|estimate[sd]?|ratio|"
    r"significance|level|mean|median|correlation|\bic\b|costs?|break-?even|cap|threshold|"
    r"statistic|score|probability|trials?|variants?)"
    r"[^.;\n]{0,24}$",
    re.I,
)
_CITATION = re.compile(r"\[(?:card|doc|source|paper)[:\s][^\]]+\]", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(*\"'])|\n+")


@dataclass(frozen=True)
class NumericClaim:
    text: str
    value: float
    decimals: int
    unit: str  # "", "%", "bps", "x", "currency"
    signed: bool
    start: int
    end: int

    def targets(self) -> list[tuple[float, int]]:
        """``(value, decimals)`` readings: 14% may be stored as 0.14 or as 14."""
        if self.unit == "%":
            return [(self.value / 100.0, self.decimals + 2), (self.value, self.decimals)]
        if self.unit == "bps":
            return [(self.value / 1e4, self.decimals + 4), (self.value, self.decimals)]
        return [(self.value, self.decimals)]

    def matches(self, ev: float) -> bool:
        for target, decimals in self.targets():
            tol = 0.5 * 10.0 ** (-decimals) * (1 + 1e-9) + 1e-12
            if self.signed:
                if abs(ev - target) <= tol:
                    return True
            elif abs(abs(ev) - abs(target)) <= tol:
                return True
        return False


@dataclass(frozen=True)
class VerdictProblem:
    word: str
    start: int
    end: int
    hypothesis_id: str | None
    computed: str | None  # None: no verdict has been computed

    def describe(self) -> str:
        who = self.hypothesis_id or "the hypothesis"
        if self.computed is None:
            return f'"{self.word}" is stated for {who}, but no verdict has been computed for it'
        return f'"{self.word}" contradicts the computed verdict for {who}: "{self.computed}"'


@dataclass(frozen=True)
class BannedPhrase:
    text: str
    start: int
    end: int


@dataclass
class Evidence:
    """What a reply may rely on: numbers and verdicts from tool results, user numbers."""

    values: list[tuple[float, str]] = field(default_factory=list)  # (value, source label)
    verdicts: dict[str, str | None] = field(default_factory=dict)
    user_values: list[float] = field(default_factory=list)

    def source_of(self, claim: NumericClaim) -> str | None:
        for v, label in self.values:
            if claim.matches(v):
                return label
        return None


@dataclass
class GroundingReport:
    unmatched: list[NumericClaim] = field(default_factory=list)
    verdict_problems: list[VerdictProblem] = field(default_factory=list)
    banned: list[BannedPhrase] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # tool results that backed a figure
    n_claims: int = 0

    @property
    def ok(self) -> bool:
        return not (self.unmatched or self.verdict_problems or self.banned)


# --- extraction -------------------------------------------------------------------------


def _mask(text: str) -> str:
    out = text
    for pat in _MASKS:
        out = pat.sub(lambda m: " " * len(m.group(0)), out)
    return out


def _unit(raw: str | None, currency: str | None) -> str:
    if raw:
        u = raw.strip().lower()
        if u in ("%", "percent", "pp"):
            return "%"
        if u.startswith("bp") or u.startswith("basis"):
            return "bps"
        return "x"
    return "currency" if currency else ""


def _is_year(m: re.Match[str]) -> bool:
    num = m.group("num")
    return num.isdigit() and len(num) == 4 and 1900 <= int(num) <= 2100


def extract_claims(text: str) -> list[NumericClaim]:
    """Numeric claims in ``text``, with offsets into the original string."""
    masked = _mask(text)
    claims: list[NumericClaim] = []
    for m in _NUM.finditer(masked):
        num = m.group("num")
        unit = _unit(m.group("unit"), m.group("cur"))
        has_decimal = "." in num
        after = masked[m.end() : m.end() + 60]
        counts = bool(_COUNT_NOUNS.match(after))
        # A price ("46,963", "52000") has no decimal point or unit but is a figure all the
        # same: plain numbers of 1,000 or more are claims, years excepted.
        large = "," in num or (num.isdigit() and int(num) >= 1000)
        if not (has_decimal or unit):
            if _is_year(m) and not counts:
                continue
            if large:
                counts = True
            line_start = masked.rfind("\n", 0, m.start()) + 1
            before = masked[max(line_start, m.start() - 48) : m.start()]
            if not (counts or _STAT_BEFORE.search(before)):
                continue
        decimals = len(num.split(".")[1]) if has_decimal else 0
        value = float(num.replace(",", ""))
        sign = m.group("sign")
        if sign in ("-", "−"):
            value = -value
        claims.append(
            NumericClaim(
                text=text[m.start() : m.end()].strip(),
                value=value,
                decimals=decimals,
                unit=unit,
                signed=bool(sign),
                start=m.start(),
                end=m.end(),
            )
        )
    return claims


def sentences(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` spans of sentences (also split at line breaks)."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _SENT_SPLIT.finditer(text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans


def _sentence_of(spans: Sequence[tuple[int, int]], offset: int) -> tuple[int, int]:
    for s, e in spans:
        if s <= offset < e:
            return s, e
    return (0, 0)


# --- evidence ---------------------------------------------------------------------------

_SKIP_KEYS = re.compile(
    r"(?:^|_)(?:id|seed|hash|version|snapshot)$|_at$|^(?:period_(?:start|end))$"
)
_EV_NUM = re.compile(
    r"(?<![\w.,])[+\-−]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:(?=x\b)|(?![\w]|\.\d))(\s?%)?"
)


def numbers_in_text(text: str) -> list[float]:
    out: list[float] = []
    for m in _EV_NUM.finditer(_mask(text)):
        raw = m.group(0)
        pct = raw.rstrip().endswith("%")
        try:
            v = float(raw.replace(",", "").replace("−", "-").replace("%", "").strip())
        except ValueError:
            continue
        out.append(v)
        if pct:
            out.append(v / 100.0)
    return out


def _walk_numbers(obj: Any, key: str, out: list[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if not _SKIP_KEYS.search(key) and obj == obj and abs(obj) != float("inf"):
            out.append(float(obj))
    elif isinstance(obj, str):
        if not _SKIP_KEYS.search(key):
            out.extend(numbers_in_text(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _walk_numbers(v, str(k), out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _walk_numbers(v, key, out)


def numbers_in(obj: Any) -> list[float]:
    """Every number a tool result contains: numeric leaves and numbers inside strings.
    Identifier, seed, hash and timestamp fields are not evidence for a figure."""
    out: list[float] = []
    _walk_numbers(obj, "", out)
    return out


def _walk_verdicts(obj: Any, out: dict[str, str | None]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _walk_verdicts(v, out)
        hid = obj.get("hypothesis_id")
        if isinstance(hid, str) and "verdict" in obj:
            v = obj["verdict"]
            out[hid] = str(v) if v else None
        ev = obj.get("evaluation")
        if (
            isinstance(ev, dict)
            and isinstance(ev.get("hypothesis_id"), str)
            and isinstance(obj.get("verdict"), str)
        ):
            out[ev["hypothesis_id"]] = obj["verdict"]
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _walk_verdicts(v, out)


def build_evidence(
    tool_results: Iterable[tuple[str, dict[str, Any]]], user_messages: Iterable[str] = ()
) -> Evidence:
    """``tool_results`` are ``(label, result)`` pairs in the order they happened; later
    verdicts replace earlier ones for the same hypothesis."""
    ev = Evidence()
    for label, result in tool_results:
        if not result.get("ok", True):
            continue
        for v in numbers_in(result):
            ev.values.append((v, label))
        _walk_verdicts(result, ev.verdicts)
    for text in user_messages:
        ev.user_values.extend(numbers_in_text(text))
    return ev


# --- verdict words and banned wording ---------------------------------------------------

_VERDICT_RE = re.compile(r"\b(" + "|".join(VERDICTS) + r")\b", re.I)
_HID = re.compile(r"\b[A-Z]{1,3}-\d{4}-\d{2,}\b")
_CONDITIONAL = re.compile(
    r"\b(?:if|would|could|once|until|unless|only after|before|whether|can only|cannot yet|"
    r"not yet|to become|becomes?|means?|meaning|defined|is called|requires?|needs?|"
    r"vocabulary|rather than|instead of|not the same as|may be|might)\b",
    re.I,
)
_CLAUSE_SPLIT = re.compile(r"[;:,]|\s[—–-]\s|\(|\)")
_ASSERTION = re.compile(
    r"(?:verdict|hypothesis|result|idea|claim|[A-Z]{1,3}-\d{4}-\d{2,})[^.;\n]{0,40}?"
    r"(?:\bis\b|\bwas\b|\bremains\b|:|=)\s*\**\s*$",
    re.I,
)
_QUOTED = re.compile(r"\"[^\"\n]*\"|“[^”\n]*”|'[^'\n]{2,}'")

_BANNED: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:it|this|that|which|the\s+(?:strategy|signal|idea|model|effect|hypothesis|approach|"
        r"factor|anomaly|rule|system|method|trade))\s+(?:really\s+|clearly\s+|actually\s+|still\s+|"
        r"just\s+|simply\s+)?(?:works|worked|does\s+not\s+work|doesn['’]t\s+work|did\s+not\s+work|"
        r"didn['’]t\s+work)\b(?!\s+(?:by|as\s+follows|like\s+this|on\s+(?:a|the)\s+principle))",
        re.I,
    ),
    re.compile(r"\b(?:un)?profitable\b|\bprofitability\b|\bmakes?\s+money\b", re.I),
    re.compile(
        r"\b(?<!\bi\s)(?<!\bwe\s)(?<!\byou\s)"
        r"(?:will|should|(?:is|are)\s+(?:likely|expected)\s+to)\s+(?:\w+\s+){0,3}?"
        r"(?:rise|fall|go\s+up|go\s+down|increase|decrease|outperform|underperform|earn|gain|"
        r"lose|beat|continue|persist|rally|crash|drop|recover|double|reach|deliver|generate|"
        r"keep\s+working|pay\s+off|make\s+money|be\s+(?:higher|lower|up|down|positive|negative))\b",
        re.I,
    ),
    re.compile(r"\bguaranteed?\b|\bcan(?:'|no)t\s+lose\b|\brisk-?free\s+profit", re.I),
)


def _in_spans(spans: Sequence[tuple[int, int]], start: int) -> bool:
    return any(s <= start < e for s, e in spans)


def find_banned(text: str) -> list[BannedPhrase]:
    quoted = [m.span() for m in _QUOTED.finditer(text)]
    out: list[BannedPhrase] = []
    for pat in _BANNED:
        for m in pat.finditer(text):
            if not _in_spans(quoted, m.start()):
                out.append(BannedPhrase(m.group(0), m.start(), m.end()))
    out.sort(key=lambda b: b.start)
    return out


def check_verdicts(text: str, verdicts: dict[str, str | None]) -> list[VerdictProblem]:
    problems: list[VerdictProblem] = []
    quoted = [m.span() for m in _QUOTED.finditer(text)]
    known = {h: v for h, v in verdicts.items() if v}
    distinct = set(known.values())
    last_hid: str | None = None
    for s, e in sentences(text):
        sent = text[s:e]
        ids = _HID.findall(sent)
        for m in _VERDICT_RE.finditer(sent):
            word = m.group(1).lower()
            start, end = s + m.start(), s + m.end()
            if _in_spans(quoted, start):
                continue
            # the clause the word sits in
            cs = max((c.end() for c in _CLAUSE_SPLIT.finditer(sent, 0, m.start())), default=0)
            nxt = _CLAUSE_SPLIT.search(sent, m.end())
            clause = sent[cs : nxt.start() if nxt else len(sent)]
            if _CONDITIONAL.search(clause):
                continue
            hid: str | None = None
            before = _HID.findall(sent[: m.start()])
            if before:
                hid = before[-1]
            elif ids:
                hid = ids[0]
            elif last_hid:
                hid = last_hid
            if hid is not None:
                if hid in verdicts:
                    computed = verdicts[hid]
                    if computed != word:
                        problems.append(VerdictProblem(word, start, end, hid, computed))
                elif _ASSERTION.search(sent[: m.start()]):
                    problems.append(VerdictProblem(word, start, end, hid, None))
                continue
            if len(distinct) == 1:
                (computed_one,) = distinct
                if computed_one != word:
                    only = next(iter(known)) if len(known) == 1 else None
                    problems.append(VerdictProblem(word, start, end, only, computed_one))
            elif not known and _ASSERTION.search(sent[: m.start()]):
                problems.append(VerdictProblem(word, start, end, None, None))
        if ids:
            last_hid = ids[-1]
    return problems


# --- the check --------------------------------------------------------------------------


def check(draft: str, evidence: Evidence) -> GroundingReport:
    report = GroundingReport()
    spans = sentences(draft)
    seen_sources: list[str] = []
    for claim in extract_claims(draft):
        report.n_claims += 1
        source = evidence.source_of(claim)
        if source is not None:
            if source not in seen_sources:
                seen_sources.append(source)
            continue
        s, e = _sentence_of(spans, claim.start)
        if _CITATION.search(draft[s:e]):
            continue
        if any(claim.matches(v) for v in evidence.user_values):
            continue
        report.unmatched.append(claim)
    report.sources = seen_sources
    report.verdict_problems = check_verdicts(draft, evidence.verdicts)
    report.banned = find_banned(draft)
    return report


def revision_request(report: GroundingReport) -> str:
    """The single automatic revision request sent to the model."""
    parts = ["Before this reply can be shown, fix the following and send the full revised reply."]
    if report.unmatched:
        figs = ", ".join(sorted({c.text for c in report.unmatched}))
        parts.append(
            f"These figures have no source in the tool results of this conversation: {figs}. "
            "For each: call a tool that computes it, or cite the card or document it comes "
            "from as [card:ID], or remove it and say you do not have it. Do not estimate."
        )
    for p in report.verdict_problems:
        parts.append(
            f"Verdict wording: {p.describe()}. Use the computed verdict in its exact words."
        )
    if report.banned:
        phrases = ", ".join(sorted({f'"{b.text}"' for b in report.banned}))
        parts.append(
            f"Wording outside the fixed vocabulary: {phrases}. Describe evidence with the verdict "
            "words (supported, promising, not supported, inconclusive, not replicated) and do "
            "not state what a price or return will do."
        )
    return "\n".join(parts)


def mark(draft: str, report: GroundingReport) -> str:
    """Return the draft with every remaining problem marked in place."""
    inserts: list[tuple[int, str]] = []
    for c in report.unmatched:
        inserts.append((c.end, " [unverified]"))
    for p in report.verdict_problems:
        note = (
            f" [contradicts the computed verdict: {p.computed}]"
            if p.computed
            else " [contradicts the record: no verdict computed]"
        )
        inserts.append((p.end, note))
    for b in report.banned:
        inserts.append((b.end, " [wording outside the verdict vocabulary]"))
    out = draft
    for pos, note in sorted(inserts, key=lambda t: t[0], reverse=True):
        if not out[pos:].startswith(note):
            out = out[:pos] + note + out[pos:]
    return out
