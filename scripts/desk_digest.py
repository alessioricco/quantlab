# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""One Telegram message summarising a routine's answers (used by scripts/desk_daily.sh).

    .venv/bin/python scripts/desk_digest.py [--model NAME --url http://127.0.0.1:11434/v1] FOLDER...

Each FOLDER is a desk report folder (its answer.json). The message is:
- a header and a footer written by code (asset, date, where the report files are);
- an executive summary in between. A local model writes it (Ollama's OpenAI-compatible
  endpoint; only loopback URLs are accepted, so nothing leaves the machine) if its text
  passes quantlab's grounding check: every figure must appear in that day's answers,
  verdict words must match the computed verdicts, and forecasting wording ("works",
  "will reach") is refused. Otherwise, or without a model, code writes it from each
  answer's headline lines.

The message goes to stdout; one line saying how it was written goes to stderr. The
trust details (verdicts, intervals, data caveats) stay in the report files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from quantlab.agent import grounding

Post = Callable[[str, dict[str, Any]], str]
LIMIT = 4000  # Telegram allows 4096 characters
TRUST = "**How much to trust this**"
SYSTEM = (
    "You write the executive summary of a daily market research digest for a Telegram "
    "message. Use ONLY figures that appear in the answers, copied exactly as written "
    "(same rounding, same units, same thousands separators). Do not compute, round, add "
    "or infer any number. Do not predict, advise, or say whether anything works or will "
    "happen; report the estimates as estimates. No emojis, no markdown. Plain text, at "
    "most 8 short lines: one line per question with its key figures."
)
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def check_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname not in LOCAL_HOSTS:
        raise ValueError(f"only a local model is accepted (127.0.0.1 or localhost), not {url!r}")


def _httpx_post(url: str, payload: dict[str, Any]) -> str:
    import httpx

    resp = httpx.post(url, json=payload, timeout=600.0)
    resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"]["content"] or "")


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
    """The answer's figures, without the trust section, as plain text."""
    return str(a.get("answer", "")).split(TRUST)[0].replace("**", "").strip()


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
            (f"desk:{a.get('hypothesis_id')}", {"figures": a.get("figures") or {}, "live": a.get("live") or {}})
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
        blocks.append(f"{_question(a)}{live}\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def model_summary(answers: Sequence[dict[str, Any]], model: str, url: str, post: Post) -> str:
    check_url(url)
    user = "\n\n".join(f"QUESTION: {_question(a)}\nANSWER:\n{_headline(a)}" for a in answers)
    payload = {
        "model": model,
        "temperature": 0,
        "reasoning_effort": "low",
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
    }
    return post(url.rstrip("/") + "/chat/completions", payload).strip()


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
    who = "/".join(assets) if assets else "quantlab"
    return f"{who} desk, {datetime.now(UTC).date().isoformat()}"


def _footer(answers: Sequence[dict[str, Any]]) -> str:
    lives = ", ".join(x for x in (_live(a) for a in answers) if x)
    where = str(Path(answers[0]["_folder"]).parent) if answers else "the desk folder"
    return (
        f"How far to trust each figure: the report folders in {where}"
        + (f" (live forecasts {lives})" if lives else "")
        + ". Research estimates from past data, not investment advice."
    )


def compose(folders: Sequence[Path], *, model: str, url: str, post: Post = _httpx_post) -> tuple[str, str]:
    """``(message, how it was written)``."""
    answers = load(folders)
    summary = ""
    if not model:
        how = "code (no model configured)"
    else:
        try:
            draft = model_summary(answers, model, url, post)
        except ValueError:
            raise
        except Exception as exc:  # any transport or decoding failure: fall back
            how = f"code (the model was not reachable: {exc})"
        else:
            report = grounding.check(draft, evidence(answers))
            if not draft:
                how = "code (the model returned nothing)"
            elif report.ok:
                summary, how = draft, f"model {model} (figures checked)"
            else:
                how = f"code (the model's summary failed the figure check: {_problems(report)})"
    if not summary:
        summary = code_summary(answers)
    msg = f"{_header(answers)}\n\n{summary}\n\n{_footer(answers)}"
    if len(msg) > LIMIT:
        cut = LIMIT - len(_footer(answers)) - 40
        msg = f"{_header(answers)}\n\n{summary[:cut].rstrip()}\n(cut)\n\n{_footer(answers)}"
    return msg, how


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="", help="a local model name, e.g. qwen4:35b-a3b-q4_K_M")
    parser.add_argument("--url", default="http://127.0.0.1:11434/v1", help="its OpenAI-compatible base URL")
    parser.add_argument("folders", nargs="*", type=Path)
    args = parser.parse_args(argv)
    if not args.folders:
        print("desk_digest.py: give at least one report folder", file=sys.stderr)
        return 2
    try:
        msg, how = compose(args.folders, model=args.model, url=args.url)
    except (OSError, ValueError, KeyError) as exc:
        print(f"desk_digest.py: {exc}", file=sys.stderr)
        return 1
    print(msg)
    print(f"digest: {how}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
