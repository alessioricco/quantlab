# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The year-by-year review of a recorded quantile-forecast run."""

from __future__ import annotations

from pathlib import Path

import pytest
from researchkit import forecast_experiment, garch, make_ctx

from quantlab.domain.errors import SpecError
from quantlab.research.forecast_runner import run_forecast_trial
from quantlab.research.ledger import Ledger
from quantlab.research.track_record import calibration_by_year


def test_review_by_year_reads_the_stored_run_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_assets=2)
    exp = forecast_experiment(
        ctx,
        ds,
        target="return_quantiles",
        forecast_type="quantile",
        quantile_levels=[0.05, 0.1, 0.5, 0.9, 0.95],
        horizon=5,
        benchmark="historical_quantiles",
        models=[{"name": "historical_quantiles"}, {"name": "fhs_ewma", "params": {"min_obs": 100}}],
        scheme={"min_train": 300, "refit_every": 50},
    )
    run = run_forecast_trial(ctx, exp, family="f")
    before = Ledger(ctx.conn).list(limit=1000)
    review = calibration_by_year(ctx, run.trial_id)
    assert Ledger(ctx.conn).list(limit=1000) == before  # no trial written
    assert review["horizon"] == 5
    assert set(review["models"]) == {"historical_quantiles", "fhs_ewma"}
    rows = review["models"]["fhs_ewma"]
    assert rows[-1]["period"] == "all"
    years = [r["period"] for r in rows[:-1]]
    assert years == sorted(years)
    assert sum(r["n"] for r in rows[:-1]) == rows[-1]["n"]
    assert rows[-1]["pooled_instruments"] == 2
    assert 0.6 < rows[-1]["intervals"]["0.9"]["coverage"] <= 1.0
    only = calibration_by_year(ctx, run.trial_id, "fhs_ewma")
    assert list(only["models"]) == ["fhs_ewma"]
    with pytest.raises(SpecError, match="no model 'gbm'"):
        calibration_by_year(ctx, run.trial_id, "gbm")
    variance = run_forecast_trial(ctx, forecast_experiment(ctx, ds), family="f")
    with pytest.raises(SpecError, match="quantile forecasts"):
        calibration_by_year(ctx, variance.trial_id)

    from typer.testing import CliRunner

    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    res = CliRunner().invoke(app, ["calibration", f"T{run.trial_id:06d}", "--model", "fhs_ewma"])
    assert res.exit_code == 0, res.output
    text = " ".join(res.output.split())
    assert "5-bar horizon" in text
    assert "Wilson interval" in text
    assert CliRunner().invoke(app, ["calibration", "nope"]).exit_code != 0
