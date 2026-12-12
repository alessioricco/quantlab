# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""M11: backup and restore reproduce a stored run exactly; HTML reports carry every section."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from researchkit import hypothesis, make_ctx, planted

from quantlab.backup import backup, restore
from quantlab.config import Settings
from quantlab.research.context import ResearchContext
from quantlab.research.evaluate import evaluate, evaluate_holdout
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger
from quantlab.research.report import render_report
from quantlab.research.report_html import line_chart, markdown_to_html, render_html
from quantlab.research.runner import load_result, run_backtest_trial


def _finished(tmp_path: Path) -> tuple[ResearchContext, str]:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, ic=0.08, n_days=900, n_assets=30)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(hypothesis(ctx, ds, robustness_plan=("subperiods",)))
    registry.register(hid, user_confirmed=True)
    evaluate(ctx, hid)
    evaluate_holdout(ctx, hid, user_confirmed=True)
    return ctx, hid


def test_restore_onto_a_clean_home_reproduces_a_stored_run_exactly(tmp_path: Path) -> None:
    ctx, hid = _finished(tmp_path)
    original_report = render_report(ctx, hid)
    h = HypothesisRegistry(ctx.conn, ctx.store).get(hid)
    assert h.evaluation is not None
    trial_id = h.evaluation["trial_id"]
    stored = load_result(ctx, trial_id)

    manifest = backup(ctx.settings, tmp_path / "bk")
    assert manifest["files"] > 5
    with pytest.raises(FileExistsError, match="not empty"):
        backup(ctx.settings, tmp_path / "bk")

    clean = Settings(home=tmp_path / "elsewhere")
    out = restore(tmp_path / "bk", clean)
    assert out["snapshots_verified"] == 1
    ctx2 = ResearchContext.open(clean)
    assert render_report(ctx2, hid) == original_report
    assert np.array_equal(load_result(ctx2, trial_id).net, stored.net)
    # Re-running the recorded spec against the restored snapshot gives identical numbers.
    spec = HypothesisRegistry(ctx2.conn, ctx2.store).get(hid).spec.experiment
    rerun = run_backtest_trial(
        ctx2, spec.model_copy(update={"snapshot": stored.snapshot}), family="repro", reuse=False
    )
    assert np.array_equal(rerun.result.net, stored.net)
    assert rerun.result.summary() == stored.summary()
    # The restored ledger is still append-only and nothing was lost.
    assert len(Ledger(ctx2.conn).list(limit=500)) == len(Ledger(ctx.conn).list(limit=500)) + 1
    with pytest.raises(FileExistsError, match="never overwrites"):
        restore(tmp_path / "bk", clean)
    with pytest.raises(FileNotFoundError, match="not a quantlab backup"):
        restore(tmp_path / "nothing-here", Settings(home=tmp_path / "third"))


def test_restore_refuses_a_tampered_snapshot(tmp_path: Path) -> None:
    import polars as pl

    ctx, _ = _finished(tmp_path)
    backup(ctx.settings, tmp_path / "bk")
    bars = next((tmp_path / "bk" / "data").rglob("bars.parquet"))
    pl.read_parquet(bars).with_columns(close=pl.col("close") * 1.001).write_parquet(bars)
    with pytest.raises(OSError, match="failed verification"):
        restore(tmp_path / "bk", Settings(home=tmp_path / "elsewhere"))


def test_html_report_has_every_section_figures_and_no_active_content(tmp_path: Path) -> None:
    ctx, hid = _finished(tmp_path)
    page = render_html(ctx, hid)
    for i in range(1, 10):
        assert f"<h2>{i}. " in page
    assert page.count("<svg") == 2  # exploration and holdout
    assert "Holdout period" in page
    assert "not investment advice" in page
    assert "<script" not in page.lower()
    assert "http://" not in page
    assert "https://" not in page
    assert "<strong>Verdict: supported</strong>" in page


def test_markdown_subset_and_chart_helpers() -> None:
    out = markdown_to_html("# T\n\ntext with `code` and **bold** & <b>\n- one\n- two\n## S")
    assert out.splitlines() == [
        "<h1>T</h1>",
        "<p>text with <code>code</code> and <strong>bold</strong> &amp; &lt;b&gt;</p>",
        "<ul>",
        "<li>one</li>",
        "<li>two</li>",
        "</ul>",
        "<h2>S</h2>",
    ]
    times = np.arange(5, dtype=np.int64) * 86_400_000_000
    svg = line_chart(times, {"a": np.array([0.1, -0.05, 0.02, 0.0, 0.03])}, title="x<y")
    assert svg.startswith("<figure><svg")
    assert "x&lt;y" in svg
    assert "1970-01-05" in svg
    assert line_chart(times, {"a": np.array([])}, title="empty") == ""
