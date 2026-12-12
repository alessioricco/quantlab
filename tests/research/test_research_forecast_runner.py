# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Forecast evaluations on the books: ledger, reuse, family count, lockbox, artefacts."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from researchkit import exploration_period, make_ctx, planted
from toydata import make_bars, make_card

from quantlab.data.pit import load_panel
from quantlab.domain.errors import LedgerError, LockboxViolation, SpecError
from quantlab.domain.forecast import ForecastSpec
from quantlab.engines.forecast.driver import run_forecast_eval
from quantlab.models import registry
from quantlab.research import forecast_runner
from quantlab.research.context import ResearchContext
from quantlab.research.forecast_runner import load_forecast_result, run_forecast_trial
from quantlab.research.ledger import Ledger


def make_spec(ctx: ResearchContext, dataset: str, **kw: Any) -> ForecastSpec:
    base: dict[str, Any] = {
        "dataset": dataset,
        "period": exploration_period(ctx, dataset),
        "target": "return",
        "models": [{"name": "zero"}, {"name": "historical_mean"}, {"name": "ar1"}],
        "benchmark": "zero",
        "scheme": {"min_train": 60, "refit_every": 20},
        "mcs_n_boot": 100,
    }
    base.update(kw)
    return ForecastSpec(**base)


def test_trial_is_recorded_before_the_engine_runs_and_closed_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=4)
    ledger = Ledger(ctx.conn)
    seen: list[tuple[str, str]] = []
    real = forecast_runner.run_forecast_eval

    def spy(panel: Any, spec: Any, forecasters: Any, **kw: Any) -> Any:
        row = ledger.get(kw["ticket"].trial_id)
        seen.append((row["status"], row["kind"]))
        assert kw["ticket"].spec_hash == spec.spec_hash()
        return real(panel, spec, forecasters, **kw)

    monkeypatch.setattr(forecast_runner, "run_forecast_eval", spy)
    run = run_forecast_trial(ctx, make_spec(ctx, ds), family="f", hypothesis_id=None)
    assert seen == [("started", "forecast")]
    assert not run.reused
    row = ledger.get(run.trial_id)
    assert row["status"] == "finished"
    assert row["kind"] == "forecast"
    assert row["family"] == "f"
    assert row["synthetic"] == 1
    assert row["scope"] == "exploration"
    assert row["spec_hash"] == run.spec.spec_hash() == run.result.spec_hash
    assert run.spec.snapshot == ctx.store.latest_snapshot(ds) == row["snapshot"]
    assert ForecastSpec.model_validate_json(row["spec"]) == run.spec
    head = row["headline"]
    assert head["benchmark"] == "zero"
    assert head["n_periods"] == len(run.result.times)
    c = run.result.comparison("ar1", "mse")
    assert head["mean_loss"]["ar1.mse"] == pytest.approx(c.mean_loss)
    assert head["dm_p_better"]["ar1.mse"] == pytest.approx(c.dm_p_better)

    # Artefacts: results.json + series.npz under the trial directory, loadable as a result.
    d = ctx.artefacts / f"T{run.trial_id:06d}"
    meta = json.loads((d / "results.json").read_text())
    assert meta["kind"] == "forecast"
    assert meta["summary"]["ar1.mse"] == pytest.approx(c.mean_loss)
    stored = load_forecast_result(ctx, run.trial_id)
    assert stored.models == run.result.models
    assert stored.labels == run.result.labels
    np.testing.assert_array_equal(stored.times, run.result.times)
    np.testing.assert_array_equal(stored.realised, run.result.realised)
    for m in stored.models:
        np.testing.assert_array_equal(stored.forecasts[m], run.result.forecasts[m])
        np.testing.assert_array_equal(stored.losses["mse"][m], run.result.losses["mse"][m])
    assert repr(stored.comparisons) == repr(run.result.comparisons)
    assert repr(stored.summary()) == repr(run.result.summary())


def test_panel_is_loaded_with_the_history_the_models_need(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=400, n_assets=3)
    end = exploration_period(ctx, ds)["end"]
    # The period starts 150 business days into the data: the 60 bars of history come from
    # before it, so the first decision is the first bar of the period (no warm-up loss).
    spec = make_spec(ctx, ds, period={"start": "2000-08-01", "end": end})
    run = run_forecast_trial(ctx, spec, family="f")
    assert not any("warm-up" in s for s in run.result.labels)
    first = run.result.times[0]
    panel = load_panel(ctx.store, ds, start=spec.period.start, end=spec.period.end)
    assert first == panel.times[panel.first_index]
    assert int(run.result.decision_index[0]) == 60  # exactly the lookback that was needed
    # From the start of the data there is nothing earlier: the first 59 bars are warm-up.
    cold = run_forecast_trial(ctx, make_spec(ctx, ds), family="f")
    assert "warm-up: first 59 bars of the period not evaluated" in cold.result.labels
    # Every evaluated target ends before the holdout boundary.
    boundary_us = int(ctx.store.holdout_start(ds).timestamp() * 1e6)
    assert int(cold.result.times[-1]) < boundary_us


def test_failed_and_cancelled_runs_stay_in_the_ledger_and_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=4)
    ledger = Ledger(ctx.conn)
    # A model that does not exist: the attempt is on the record.
    bad = make_spec(ctx, ds, models=[{"name": "zero"}, {"name": "crystal_ball"}])
    with pytest.raises(SpecError, match="unknown model"):
        run_forecast_trial(ctx, bad, family="f")

    def boom(*a: object, **k: object) -> None:
        raise RuntimeError("driver exploded")

    monkeypatch.setattr(forecast_runner, "run_forecast_eval", boom)
    with pytest.raises(RuntimeError):
        run_forecast_trial(ctx, make_spec(ctx, ds), family="f")

    def interrupt(*a: object, **k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(forecast_runner, "run_forecast_eval", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_forecast_trial(ctx, make_spec(ctx, ds, seed=1), family="f")

    rows = sorted(ledger.list(family="f"), key=lambda r: r["trial_id"])
    assert [r["status"] for r in rows] == ["failed", "failed", "cancelled"]
    assert [r["kind"] for r in rows] == ["forecast"] * 3
    assert "unknown model 'crystal_ball'" in rows[0]["error"]
    assert "driver exploded" in rows[1]["error"]
    assert ledger.stale() == []
    assert ledger.family_trial_count("f", synthetic=True) == 3
    # A failed run is not reused: the same spec runs again once the engine works.
    monkeypatch.undo()
    again = run_forecast_trial(ctx, make_spec(ctx, ds), family="f")
    assert not again.reused
    assert ledger.family_trial_count("f", synthetic=True) == 3  # same spec hash as the failure


def test_reuse_is_scoped_to_the_family_and_each_spec_is_one_counted_trial(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=4)
    ledger = Ledger(ctx.conn)
    a = run_forecast_trial(ctx, make_spec(ctx, ds), family="f")
    b = run_forecast_trial(ctx, make_spec(ctx, ds), family="f")
    assert b.reused
    assert b.trial_id == a.trial_id
    np.testing.assert_array_equal(b.result.forecasts["ar1"], a.result.forecasts["ar1"])
    assert len(ledger.list(family="f")) == 1
    forced = run_forecast_trial(ctx, make_spec(ctx, ds), family="f", reuse=False)
    assert forced.trial_id != a.trial_id
    # Re-running reproduces the stored numbers exactly.
    assert repr(forced.result.summary()) == repr(a.result.summary())
    assert ledger.family_trial_count("f", synthetic=True) == 1
    # Any change to the spec is another trial: horizon, a hyperparameter, the model list.
    run_forecast_trial(ctx, make_spec(ctx, ds, horizon=2), family="f")
    run_forecast_trial(
        ctx,
        make_spec(ctx, ds, models=[{"name": "zero"}, {"name": "ar1", "params": {"min_obs": 40}}]),
        family="f",
    )
    run_forecast_trial(
        ctx, make_spec(ctx, ds, models=[{"name": "zero"}, {"name": "ar1"}]), family="f"
    )
    assert ledger.family_trial_count("f", synthetic=True) == 4
    # A spec already run in another family is recorded again where it is tried now.
    other = run_forecast_trial(ctx, make_spec(ctx, ds), family="g")
    assert not other.reused
    assert ledger.family_trial_count("g", synthetic=True) == 1
    assert ledger.family_trial_count("f", synthetic=False) == 0
    assert {r["initiator"] for r in ledger.list(family="f")} == {"user"}
    agent = run_forecast_trial(ctx, make_spec(ctx, ds, seed=9), family="g", initiator="agent")
    assert ledger.get(agent.trial_id)["initiator"] == "agent"


def test_exploration_runs_cannot_reach_the_holdout_and_the_attempt_is_recorded(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=4)
    boundary = ctx.store.holdout_start(ds)
    peek = make_spec(
        ctx,
        ds,
        period={"start": "2000-01-01", "end": (boundary + timedelta(days=30)).date().isoformat()},
    )
    with pytest.raises(LockboxViolation):
        run_forecast_trial(ctx, peek, family="f")
    row = Ledger(ctx.conn).list(family="f")[0]
    assert row["status"] == "failed"
    assert "LockboxViolation" in row["error"]
    assert not (ctx.artefacts / f"T{row['trial_id']:06d}").exists()


def test_real_data_runs_only_through_the_ledger(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    rng = np.random.default_rng(0)
    closes: dict[str, list[float | None]] = {
        name: list(100 * np.cumprod(1 + rng.normal(0, 0.01, 120))) for name in ("A", "B")
    }
    ctx.store.write_snapshot(
        make_card("real", synthetic=False), {"bars": make_bars(closes)}, adapter="t"
    )
    spec = make_spec(
        ctx,
        "real",
        period={"start": "2019-01-01", "end": ctx.store.holdout_start("real").date().isoformat()},
        models=[{"name": "zero"}, {"name": "historical_mean"}],
        scheme={"min_train": 30, "refit_every": 10},
    )
    run = run_forecast_trial(ctx, spec, family="f")
    assert not run.result.synthetic
    ledger = Ledger(ctx.conn)
    assert ledger.get(run.trial_id)["synthetic"] == 0
    assert ledger.family_trial_count("f", synthetic=False) == 1
    assert ledger.family_trial_count("f", synthetic=True) == 0
    # The same panel handed straight to the engine is refused.
    panel = load_panel(ctx.store, "real", start=spec.period.start, end=spec.period.end)
    with pytest.raises(LedgerError):
        run_forecast_eval(panel, run.spec, registry.build_all(run.spec))


def test_a_tuned_spec_is_one_counted_trial_its_grid_is_in_the_hash_and_choices_are_stored(
    tmp_path: Path,
) -> None:
    """docs/05-engines.md, "Hyperparameters": every tuned configuration run on data is a
    ledger trial, the spec records the search, and the run records what was chosen at
    each refit. A tuned model is one selection opportunity (ADR 0003, tuning addendum)."""
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=3)
    ledger = Ledger(ctx.conn)
    gbm = {"max_iter": 10, "min_samples_leaf": 10, "min_rows": 40}

    def tuned(grid: dict[str, list[Any]]) -> ForecastSpec:
        return make_spec(
            ctx,
            ds,
            models=[{"name": "zero"}, {"name": "gbm", "params": gbm, "search": {"grid": grid}}],
        )

    run = run_forecast_trial(ctx, tuned({"max_depth": [1, 2, 3]}), family="t")
    row = ledger.get(run.trial_id)
    stored_spec = ForecastSpec.model_validate_json(row["spec"])
    search = stored_spec.models[1].search
    assert search is not None
    assert search.grid == {"max_depth": (1, 2, 3)}
    assert search.score == "mse"
    assert search.embargo == 1
    rec = run.result.tuning["gbm"]
    assert len(rec.chosen) == len(run.result.fit_index)
    assert np.isfinite(rec.cv_loss).all()

    stored = load_forecast_result(ctx, run.trial_id)
    back = stored.tuning["gbm"]
    np.testing.assert_array_equal(back.chosen, rec.chosen)
    np.testing.assert_array_equal(back.cv_loss, rec.cv_loss)
    assert back.configs == rec.configs
    assert repr(stored.summary()) == repr(run.result.summary())
    meta = json.loads((ctx.artefacts / f"T{run.trial_id:06d}" / "results.json").read_text())
    assert meta["tuning"]["gbm"]["configs"] == [
        {"max_depth": 1},
        {"max_depth": 2},
        {"max_depth": 3},
    ]

    # The grid of three configurations is one trial and one selection opportunity.
    assert ledger.family_trial_count("t", synthetic=True) == 1
    assert ledger.family_selection_opportunities("t", synthetic=True) == (1, 1)
    # The same search again is reused; another grid is another counted trial.
    assert run_forecast_trial(ctx, tuned({"max_depth": [1, 2, 3]}), family="t").reused
    run_forecast_trial(ctx, tuned({"max_depth": [1, 4]}), family="t")
    assert ledger.family_trial_count("t", synthetic=True) == 2
    assert ledger.family_selection_opportunities("t", synthetic=True) == (2, 2)


def test_runs_stored_before_tuning_existed_still_load(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=3)
    run = run_forecast_trial(ctx, make_spec(ctx, ds), family="f")
    path = ctx.artefacts / f"T{run.trial_id:06d}" / "results.json"
    meta = json.loads(path.read_text())
    assert meta.pop("tuning") == {}
    path.write_text(json.dumps(meta))
    assert load_forecast_result(ctx, run.trial_id).tuning == {}
