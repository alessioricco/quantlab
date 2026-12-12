# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Build the manual's web page from docs/manual.md (standard library only).

    python3 docs/site/build.py            # writes site/index.html
    make manual                           # the same

docs/manual.md is the source of truth; this script and docs/site/shell.html (styles, the
opening chart, the lifecycle diagram) only present it. The page is deployed to GitHub
Pages by .github/workflows/pages.yml and must never be edited by hand. Repository-relative
links become plain text on the page; http(s) links stay links. A ```mermaid block is
replaced by the hand-drawn lifecycle diagram in the shell.
"""

import html
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "manual.md"
SHELL = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "site" / "shell.html"
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "site" / "index.html"

md = SRC.read_text()


def slug(text: str) -> str:
    t = re.sub(r"[^\w\- ]", "", text.lower())
    return t.strip().replace(" ", "-")


def inline(text: str) -> str:
    out = []
    for i, part in enumerate(re.split(r"(`[^`]+`)", text)):
        if i % 2:
            out.append(f"<code>{html.escape(part[1:-1])}</code>")
            continue
        s = html.escape(part, quote=False)

        def link(m: re.Match) -> str:
            label, url = m.group(1), html.unescape(m.group(2))
            if url.startswith("http"):
                return f'<a href="{html.escape(url)}">{label}</a>'
            return label  # repository-relative links mean nothing on this page

        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<em>\1</em>", s)
        out.append(s)
    return "".join(out)


lines = md.split("\n")
# Drop the title block and the contents list: the page shell carries both.
start = lines.index("## 1. The ten-minute story")
intro_start = lines.index("## Before anything else: what this is for")
contents = lines.index("## Contents")
body_lines = lines[intro_start:contents] + lines[start:]

toc = []
html_out: list[str] = []
i = 0
para: list[str] = []


def flush() -> None:
    if para:
        html_out.append(f"<p>{inline(' '.join(para))}</p>")
        para.clear()


LIFECYCLE = "<!--LIFECYCLE-->"
while i < len(body_lines):
    line = body_lines[i]
    if line.startswith("```"):
        flush()
        lang = line[3:].strip()
        block = []
        i += 1
        while not body_lines[i].startswith("```"):
            block.append(body_lines[i])
            i += 1
        i += 1
        if lang == "mermaid":
            html_out.append(LIFECYCLE)
            continue
        code = html.escape("\n".join(block))
        copy = lang in ("bash", "yaml", "json")
        btn = '<button class="copy" type="button">Copy</button>' if copy else ""
        html_out.append(f'<div class="code {lang or "text"}">{btn}<pre><code>{code}</code></pre></div>')
        continue
    if line.startswith("## ") or line.startswith("### "):
        flush()
        level = 2 if line.startswith("## ") else 3
        text = line[level + 1 :].strip()
        ident = slug(text)
        if level == 2:
            short = re.sub(r"^\d+\.\s*", "", text)
            if not text.startswith("Before"):
                toc.append((ident, short))
            html_out.append(f'<h2 id="{ident}">{inline(text)}</h2>')
        else:
            html_out.append(f'<h3 id="{ident}">{inline(text)}</h3>')
        i += 1
        continue
    if line.strip() == "---":
        flush()
        i += 1
        continue
    if line.startswith("|"):
        flush()
        rows = []
        while i < len(body_lines) and body_lines[i].startswith("|"):
            rows.append([c.strip() for c in body_lines[i].strip().strip("|").split("|")])
            i += 1
        head, data = rows[0], rows[2:]
        th = "".join(f"<th>{inline(c)}</th>" for c in head)
        trs = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in data)
        html_out.append(f'<div class="scroll"><table class="stack"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>')
        continue
    if line.startswith("> "):
        flush()
        quote = []
        while i < len(body_lines) and body_lines[i].startswith(">"):
            quote.append(body_lines[i].lstrip("> ").strip())
            i += 1
        html_out.append(f'<aside class="note">{inline(" ".join(quote))}</aside>')
        continue
    m_ul = re.match(r"^- (.*)", line)
    m_ol = re.match(r"^\d+\. (.*)", line)
    if m_ul or m_ol:
        flush()
        tag = "ul" if m_ul else "ol"
        items = []
        pat = r"^- (.*)" if m_ul else r"^\d+\. (.*)"
        while i < len(body_lines) and re.match(pat, body_lines[i]):
            items.append(re.match(pat, body_lines[i]).group(1))
            i += 1
        lis = "".join(f"<li>{inline(t)}</li>" for t in items)
        html_out.append(f"<{tag}>{lis}</{tag}>")
        continue
    if not line.strip():
        flush()
        i += 1
        continue
    if line.startswith("*") and line.endswith("*") and not line.startswith("**"):
        flush()
        html_out.append(f'<p class="closing">{inline(line.strip("*"))}</p>')
        i += 1
        continue
    para.append(line.strip())
    i += 1
flush()

nav = "".join(f'<a href="#{a}">{html.escape(t)}</a>' for a, t in toc)
shell = SHELL.read_text()
lifecycle = shell.split("<!--LIFECYCLE-START-->")[1].split("<!--LIFECYCLE-END-->")[0]
page = shell.split("<!--LIFECYCLE-START-->")[0] + shell.split("<!--LIFECYCLE-END-->")[1]
body = "\n".join(html_out).replace(LIFECYCLE, lifecycle)


def commit() -> str:
    sha = os.environ.get("GITHUB_SHA", "")
    if not sha:
        try:
            sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            sha = "unknown"
    return html.escape(sha[:12])


page = (
    page.replace("<!--NAV-->", nav).replace("<!--BODY-->", body).replace("<!--COMMIT-->", commit())
)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(page)
print(f"{len(page)} bytes, {len(toc)} sections")
