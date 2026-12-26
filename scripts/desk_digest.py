# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""One Telegram message summarising a routine's answers (used by scripts/desk_daily.sh).

    .venv/bin/python scripts/desk_digest.py [--model NAME [--url URL]]
        [--claude-model claude-opus-5-5] [--look-back] [--html-out FILE] FOLDER...

Each FOLDER is a desk report folder (its answer.json). The message, in Markdown, is a
header and a footer written by code (asset, date, where the report files are) around an
executive summary. The summary is written by, in order:

1. a local model (``--model``; Ollama's OpenAI-compatible endpoint, loopback URLs only);
2. Claude (``--claude-model``, key in ANTHROPIC_API_KEY), only when the local model is
   unreachable or failed, so the answers leave the machine only then;
3. code, from each answer's headline lines, when neither gave a usable summary.

A model's summary is used only if it passes quantlab's grounding check: every figure
appears in that day's answers, verdict words match the computed verdicts, and
forecasting wording ("will reach", "should reach") is refused. A local summary that
fails the check goes to code, not to Claude.

With ``--look-back``, a section after the summary sets each question's newest forecast
whose outcome is known (last day, last week, last month) beside what happened. Code
writes it from the recorded live forecasts; no model sees or words it.

Markdown goes to stdout; ``--html-out`` also writes it rendered for Telegram's HTML
parse mode. One line saying who wrote the summary goes to stderr. The trust details
(verdicts, intervals, data caveats) stay in the report files.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from quantlab.agent import grounding
from quantlab.research.lookback import LookBack

Writer = Callable[[str, str], str]  # (system prompt, user prompt) -> Markdown text
Post = Callable[[str, dict[str, Any]], str]
LIMIT = 4000  # Telegram allows 4096 characters
TRUST = "**How much to trust this**"
SYSTEM = (
    "You write the executive summary of a daily market research digest for a Telegram "
    "message. Use ONLY figures that appear in the answers, copied exactly as written "
    "(same rounding, same units, same thousands separators). Do not compute, round, add "
    "or infer any number. Do not predict, advise, or say whether anything works or will "
    "happen; report the estimates as estimates. Format in Markdown: one line per "
    "question, starting with a short bold label such as **Tomorrow:** followed by its "
    "key figures. Use only **bold**; no headings, tables, links, code or emojis. At most "
    "8 lines, no introduction and no closing remark."
)
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


# --------------------------------------------------------------------------- writers


def check_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname not in LOCAL_HOSTS:
        raise ValueError(f"only a local model is accepted (127.0.0.1 or localhost), not {url!r}")


def _httpx_post(url: str, payload: dict[str, Any]) -> str:
    import httpx

    resp = httpx.post(url, json=payload, timeout=600.0)
    resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"]["content"] or "")


def local_writer(model: str, url: str, post: Post = _httpx_post) -> Writer:
    """A model on this machine, through an OpenAI-compatible endpoint (Ollama)."""
    check_url(url)

    def write(system: str, user: str) -> str:
        payload = {
            "model": model,
            "temperature": 0,
            "reasoning_effort": "low",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        return post(url.rstrip("/") + "/chat/completions", payload)

    return write


def claude_writer(model: str, api_key: str) -> Writer:
    """Claude over the Messages API, through quantlab's own adapter (ADR 0005)."""
    from quantlab.llm.anthropic import AnthropicModel
    from quantlab.llm.port import Message, ModelInfo

    client = AnthropicModel(
        ModelInfo(name=model, provider="anthropic", context_window=1_000_000),
        api_key=api_key,
        effort="low",  # a short summary; thinking stays on (it cannot be turned off)
        cache=False,
    )

    def write(system: str, user: str) -> str:
        resp = client.complete(
            [Message(role="system", content=system), Message(role="user", content=user)],
            max_tokens=4000,
        )
        if resp.stop_reason != "end":
            raise RuntimeError(f"stopped: {resp.raw_stop_reason or resp.stop_reason}")
        return resp.text

    return write


# --------------------------------------------------------------------------- answers


def load(folders: Sequence[Path]) -> list[dict[str, Any]]:
    answers = []
    for folder in folders:
        data = json.loads((Path(folder) / "answer.json").read_text(encoding="utf-8"))
        data["_folder"] = str(folder)
        answers.append(data)
    return answers


def _question(a: dict[str, Any]) -> str:
    q = a.get("question")
    return str(q.get("text") if isinstance(q, dict) else q or "")


def _headline(a: dict[str, Any]) -> str:
    """The answer's figures, without the trust section."""
    return str(a.get("answer", "")).split(TRUST)[0].strip()


def _live(a: dict[str, Any]) -> str:
    live = a.get("live") or {}
    lid = live.get("live_id") if isinstance(live, dict) else None
    if lid is None or lid == "":
        return ""
    return f"L{lid}" if str(lid).isdigit() else str(lid)  # the record stores 11 for L11


def evidence(answers: Sequence[dict[str, Any]]) -> grounding.Evidence:
    """The figures and verdicts the summary may use: those of the day's answers."""
    ev = grounding.build_evidence(
        [
            (
                f"desk:{a.get('hypothesis_id')}",
                {"figures": a.get("figures") or {}, "live": a.get("live") or {}},
            )
            for a in answers
        ],
        [_question(a) for a in answers],
    )
    for a in answers:
        for v in grounding.numbers_in_text(str(a.get("answer", ""))):
            ev.values.append((v, f"desk:{a.get('hypothesis_id')}"))
        if a.get("verdict"):
            ev.verdicts[str(a.get("hypothesis_id"))] = str(a["verdict"])
    return ev


def code_summary(answers: Sequence[dict[str, Any]]) -> str:
    blocks = []
    for a in answers:
        lines = [ln for ln in _headline(a).splitlines() if ln.startswith("- ")]
        live = f" ({_live(a)})" if _live(a) else ""
        blocks.append(f"**{_question(a)}**{live}\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def _problems(report: grounding.GroundingReport) -> str:
    items = [c.text for c in report.unmatched]
    items += [p.describe() for p in report.verdict_problems]
    items += [f'"{b.text}"' for b in report.banned]
    return "; ".join(items)


def _header(answers: Sequence[dict[str, Any]]) -> str:
    assets: list[str] = []
    for a in answers:
        name = str(a.get("instrument") or "")
        for quote in ("USDT", "USDC", "-USD", "USD"):
            if name.endswith(quote) and len(name) > len(quote):
                name = name[: -len(quote)]
                break
        if name and name not in assets:
            assets.append(name)
    who = f"{'/'.join(assets)} desk" if assets else "desk"
    return f"**quantlab: {who}, {datetime.now(UTC).date().isoformat()}**"


def _footer(answers: Sequence[dict[str, Any]]) -> str:
    lives = ", ".join(x for x in (_live(a) for a in answers) if x)
    where = str(Path(answers[0]["_folder"]).parent) if answers else "the desk folder"
    return (
        f"How far to trust each figure: the report folders in {where}"
        + (f" (live forecasts {lives})" if lives else "")
        + ". Research estimates from past data, not investment advice."
    )


# --------------------------------------------------------------------------- look back

_PERIODS = {1: "Last day", 7: "Last week", 30: "Last month"}


def look_back_line(days: int, back: LookBack) -> str:
    """One question's newest known outcome beside its forecast, in fixed words."""
    label = _PERIODS.get(days, f"Last {days} days")
    if back.kind == "volatility":
        label += ", volatility"
    f = back.latest
    if f is None:
        due = f"; the first is due about {back.first_due}" if back.first_due else ""
        return f"- **{label}**: no outcome yet{due}."
    head = f"- **{label}** ({f.made_from} to {f.outcome_on}): forecast "
    if f.forecast_volatility is not None and f.realised_volatility is not None:
        was, said = f"{f.realised_volatility:.1%}", f"{f.forecast_volatility:.1%}"
        side = "higher" if f.realised_volatility > f.forecast_volatility else "lower"
        return head + f"{said} a year; it was {was}, {'the same' if was == said else side}."
    assert f.low is not None
    assert f.high is not None
    assert f.outcome_price is not None
    if f.inside:
        where = "inside"
    else:
        where = "below the range" if f.outcome_price < f.low else "above the range"
    return head + (
        f"range {_price(f.low)} to {_price(f.high)}; closed at {_price(f.outcome_price)}, "
        f"{where}. So far {back.n_inside} of {back.n} inside (80% expected)."
    )


def _price(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.4g}"


def look_back_lines(answers: Sequence[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """``(lines, problems)``. A look-back that cannot be read is said in the message and
    never stops it."""
    from quantlab.config import get_settings
    from quantlab.research.context import ResearchContext
    from quantlab.research.lookback import look_back

    lines: list[str] = []
    problems: list[str] = []
    ctx: ResearchContext | None = None
    for a in answers:
        try:
            ctx = ctx or ResearchContext.open(get_settings())
            back = look_back(ctx, a["hypothesis_id"], a["instrument"], a["model_used"])
            lines.append(look_back_line(int(a["question"]["horizon_days"]), back))
        except Exception as exc:
            problems.append(f"{a.get('hypothesis_id')}: {type(exc).__name__}: {exc}")
    if problems:
        lines.append(f"- {len(problems)} of {len(answers)} could not be read; see the log.")
    return lines, problems


# --------------------------------------------------------------------------- compose


def _try(
    name: str, writer: Writer, user: str, ev: grounding.Evidence
) -> tuple[str | None, str | None, str | None]:
    """``(summary, failure to fall back on, failure to report)``: a model that could not
    be reached or errored gives the first kind; a summary that failed the check, the
    second."""
    try:
        draft = writer(SYSTEM, user).strip()
    except Exception as exc:  # transport, HTTP, decoding or refusal: try the next writer
        return None, str(exc) or type(exc).__name__, None
    if not draft:
        return None, f"{name} returned nothing", None
    report = grounding.check(draft, ev)
    if not report.ok:
        return None, None, f"{name}'s summary failed the figure check: {_problems(report)}"
    return draft, None, None


def compose(
    folders: Sequence[Path],
    *,
    local: Writer | None,
    claude: Writer | None,
    look_back: Sequence[str] = (),
) -> tuple[str, str]:
    """``(Markdown message, who wrote the summary)``."""
    answers = load(folders)
    user = "\n\n".join(f"QUESTION: {_question(a)}\nANSWER:\n{_headline(a)}" for a in answers)
    ev = evidence(answers)
    summary: str | None = None
    if local is None and claude is None:
        how = "code (no model configured)"
    else:
        down: str | None = None
        how = ""
        if local is not None:
            summary, down, failed = _try("the local model", local, user, ev)
            if summary:
                how = "local model (figures checked)"
            elif failed:
                how = f"code ({failed})"
        if summary is None and not how:  # the local model is unreachable or absent
            why = f"the local model was not reachable: {down}" if local else "no local model"
            if claude is None:
                how = f"code ({why})"
            else:
                summary, cdown, cfailed = _try("Claude", claude, user, ev)
                if summary:
                    how = f"Claude (figures checked; {why})"
                elif cfailed:
                    how = f"code ({cfailed})"
                else:
                    how = f"code ({why}; Claude failed: {cdown})"
    body = summary or code_summary(answers)
    tail = _footer(answers)
    if look_back:
        tail = "**How past forecasts did**\n" + "\n".join(look_back) + f"\n\n{tail}"
    msg = f"{_header(answers)}\n\n{body}\n\n{tail}"
    if len(msg) > LIMIT:
        cut = LIMIT - len(tail) - len(_header(answers)) - 20
        msg = f"{_header(answers)}\n\n{body[:cut].rstrip()}\n(cut)\n\n{tail}"
    return msg, how


# --------------------------------------------------------------------------- Telegram

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<![\w*])[*_]([^*_\n]+)[*_](?![\w*])")


def to_telegram_html(markdown: str) -> str:
    """The small Markdown subset used here (bold, italics, bullets, headings) for
    Telegram's HTML parse mode. Everything is escaped first, so the text cannot carry
    tags of its own."""
    out = []
    for line in markdown.splitlines():
        text = html.escape(line, quote=False)
        heading = re.match(r"#{1,6}\s+(.*)", text)
        if heading:
            text = f"**{heading.group(1)}**"
        bullet = re.match(r"\s*[-*]\s+(.*)", text)
        if bullet:
            text = "• " + bullet.group(1)
        text = _BOLD.sub(r"<b>\1</b>", text)
        text = _ITALIC.sub(r"<i>\1</i>", text)
        out.append(text)
    return "\n".join(out)


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model", default="", help="local model, e.g. qwen4:35b-a3b-q4_K_M")
    parser.add_argument("--url", default="http://127.0.0.1:11434/v1", help="its local URL")
    parser.add_argument(
        "--claude-model", default="", help="Claude fallback, e.g. claude-opus-5-5 (needs ANTHROPIC_API_KEY)"
    )
    parser.add_argument(
        "--look-back", action="store_true", help="add how past forecasts did (reads the record)"
    )
    parser.add_argument("--html-out", type=Path, help="also write the message as Telegram HTML")
    parser.add_argument("folders", nargs="*", type=Path)
    args = parser.parse_args(argv)
    if not args.folders:
        print("desk_digest.py: give at least one report folder", file=sys.stderr)
        return 2
    try:
        local = local_writer(args.model, args.url) if args.model else None
    except ValueError as exc:
        print(f"desk_digest.py: {exc}", file=sys.stderr)
        return 1
    claude = None
    if args.claude_model:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if key:
            claude = claude_writer(args.claude_model, key)
        else:
            print("digest: Claude fallback off: no ANTHROPIC_API_KEY", file=sys.stderr)
    try:
        lines: list[str] = []
        if args.look_back:
            lines, problems = look_back_lines(load(args.folders))
            for p in problems:
                print(f"look-back: {p}", file=sys.stderr)
        msg, how = compose(args.folders, local=local, claude=claude, look_back=lines)
    except (OSError, ValueError, KeyError) as exc:
        print(f"desk_digest.py: {exc}", file=sys.stderr)
        return 1
    print(msg)
    if args.html_out:
        args.html_out.write_text(to_telegram_html(msg) + "\n", encoding="utf-8")
    print(f"digest: {how}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
