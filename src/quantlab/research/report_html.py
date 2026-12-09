"""HTML export of a hypothesis report with figures drawn from stored run series.

Self-contained: one file, inline CSS and inline SVG, no scripts and no external
resources. The text is the same fixed-section report as the Markdown export; figures
show exploration (and holdout, once spent) cumulative net returns against the baseline.
"""

from __future__ import annotations

import contextlib
import html
import re

import numpy as np
from numpy.typing import NDArray

from quantlab.domain.timeutil import from_us
from quantlab.research.context import ResearchContext
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.report import render_report
from quantlab.research.runner import load_result

FloatArray = NDArray[np.float64]
W, H, PAD = 760, 260, 44
CSS = """
body{font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
h1{font-size:1.5rem}h2{font-size:1.15rem;border-bottom:1px solid #ddd;padding-bottom:.2rem;margin-top:1.6rem}
code{background:#f3f3f3;padding:0 .25rem;border-radius:3px;font-size:.9em}
figure{margin:1rem 0}figcaption{font-size:.85rem;color:#555}
.legend span{display:inline-block;margin-right:1rem}.sw{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:4px}
"""


def _inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)


def markdown_to_html(md: str) -> str:
    """The small Markdown subset the report uses: headings, bullet lists, paragraphs."""
    out: list[str] = []
    in_list = False
    for line in md.splitlines():
        is_item = line.startswith("- ")
        if in_list and not is_item:
            out.append("</ul>")
            in_list = False
        if line.startswith("## "):
            out.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{_inline(line[2:])}</h1>")
        elif is_item:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(line[2:])}</li>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def line_chart(times: NDArray[np.int64], series: dict[str, FloatArray], *, title: str) -> str:
    """Cumulative-return line chart as inline SVG (log scale of growth of 1)."""
    colours = ["#1f5fa8", "#b8860b", "#666666"]
    curves = {
        k: np.log(np.maximum(np.cumprod(1.0 + v), 1e-12)) for k, v in series.items() if v.size
    }
    if not curves:
        return ""
    lo = min(float(c.min()) for c in curves.values())
    hi = max(float(c.max()) for c in curves.values())
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = (hi - lo) or 1.0
    n = max(c.size for c in curves.values())

    def x(i: int) -> float:
        return PAD + (W - 2 * PAD) * i / max(n - 1, 1)

    def y(v: float) -> float:
        return H - PAD - (H - 2 * PAD) * (v - lo) / span

    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{html.escape(title)}">',
        f'<rect x="{PAD}" y="{PAD}" width="{W - 2 * PAD}" height="{H - 2 * PAD}" fill="none" stroke="#ccc"/>',
        f'<line x1="{PAD}" x2="{W - PAD}" y1="{y(0.0):.1f}" y2="{y(0.0):.1f}" stroke="#999" stroke-dasharray="3 3"/>',
    ]
    for tick in np.linspace(lo, hi, 5):
        parts.append(
            f'<text x="{PAD - 6}" y="{y(float(tick)) + 4:.1f}" font-size="11" text-anchor="end" fill="#555">'
            f"{np.expm1(tick) * 100:+.0f}%</text>"
        )
    if times.size:
        for frac in (0.0, 0.5, 1.0):
            i = int(frac * (times.size - 1))
            parts.append(
                f'<text x="{x(i):.1f}" y="{H - PAD + 16}" font-size="11" text-anchor="middle" fill="#555">'
                f"{from_us(int(times[i])).date().isoformat()}</text>"
            )
    for (_name, c), colour in zip(curves.items(), colours, strict=False):
        step = max(1, c.size // 700)
        pts = " ".join(f"{x(i):.1f},{y(float(c[i])):.1f}" for i in range(0, c.size, step))
        parts.append(f'<polyline fill="none" stroke="{colour}" stroke-width="1.6" points="{pts}"/>')
    parts.append("</svg>")
    legend = "".join(
        f'<span><i class="sw" style="background:{colour}"></i>{html.escape(name)}</span>'
        for name, colour in zip(curves, colours, strict=False)
    )
    return (
        f'<figure>{"".join(parts)}<div class="legend">{legend}</div>'
        f"<figcaption>{html.escape(title)}. Cumulative net return, log scale.</figcaption></figure>"
    )


def _figure(ctx: ResearchContext, trial_id: int, baseline_id: int | None, title: str) -> str:
    try:
        run = load_result(ctx, trial_id)
    except FileNotFoundError:
        return ""
    series = {"strategy (net)": run.net}
    if baseline_id is not None:
        with contextlib.suppress(FileNotFoundError):
            series["baseline (net)"] = load_result(ctx, baseline_id).net
    return line_chart(run.times, series, title=title)


def render_html(ctx: ResearchContext, hypothesis_id: str) -> str:
    h = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id)
    body = markdown_to_html(render_report(ctx, hypothesis_id))
    figures = ""
    if h.evaluation:
        figures += _figure(
            ctx, h.evaluation["trial_id"], h.evaluation["baseline_trial_id"], "Exploration period"
        )
    if h.holdout:
        figures += _figure(
            ctx, h.holdout["trial_id"], h.holdout["baseline_trial_id"], "Holdout period"
        )
    marker = "<h2>5."
    if figures and marker in body:
        body = body.replace(marker, figures + marker, 1)
    title = html.escape(f"{hypothesis_id}: {h.spec.title}")
    return (
        f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
        f"<style>{CSS}</style></head><body>\n{body}\n</body></html>\n"
    )
