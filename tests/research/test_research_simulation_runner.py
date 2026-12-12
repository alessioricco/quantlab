# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Simulations through the research layer: counted once, on the books, holdout unreachable
(docs/adr/0003-trial-counting.md; docs/05-engines.md, "Simulation engine")."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from researchkit import experiment, make_ctx, planted
from toydata import make_bars, make_card

from quantlab.data.pit import EXPLORATION
from quantlab.data.synthetic import worlds
from quantlab.domain.errors import LedgerError, LockboxViolation, SpecError
from quantlab.domain.simulation import (
    CostShock,
    IIDNormalProcess,
    ScenarioSpec,
    SweepSpec,
    VolatilityShock,
)
from quantlab.domain.specs import BacktestSpec, CostSpec, PortfolioSpec, SignalSpec
from quantlab.engines.backtest.engine import load_panel_for
from quantlab.engines.simulate.scenarios import run_scenario
from quantlab.research import simulation_runner as sr
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger
from quantlab.research.runner import load_result, run_backtest_trial

SCENARIO = ScenarioSpec(
    name="stress", shocks=(VolatilityShock(multiplier=2.0), CostShock(multiplier=3.0))
)
FREE = CostSpec(commission_bps=0.0, half_spread_bps=0.0)


def small(ctx: ResearchContext, **kw: Any) -> BacktestSpec:
    return experiment(ctx, planted(ctx, n_days=320, n_assets=8), **kw)


# ------------------------------------------------------------------- the counted look


def test_the_look_is_recorded_before_the_simulation_and_counted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    spec = small(ctx)
    ledger = Ledger(ctx.conn)
    seen: list[tuple[str, int]] = []
    real = sr.bootstrap_backtest

    def spy(panel: Any, s: Any, **kw: Any) -> Any:
        # When the simulation engine starts, the underlying trial is already in the
        # ledger and closed, and the engine is handed that trial's ticket.
        row = ledger.get(kw["ticket"].trial_id)
        seen.append((row["status"], row["trial_id"]))
        assert kw["ticket"].spec_hash == row["spec_hash"]
        return real(panel, s, **kw)

    monkeypatch.setattr(sr, "bootstrap_backtest", spy)
    first = sr.run_bootstrap_trial(ctx, spec, family="f", n_paths=6, block=5.0, seed=1)
    assert seen == [("finished", first.trial_id)]
    assert not first.reused
    row = ledger.get(first.trial_id)
    assert (row["kind"], row["scope"], row["family"]) == ("backtest", "exploration", "f")
    assert ledger.family_trial_count("f", synthetic=True) == 1

    # A second look at the same spec in the same family reuses the trial.
    again = sr.run_bootstrap_trial(ctx, spec, family="f", n_paths=6, block=5.0, seed=1)
    assert again.reused
    assert again.trial_id == first.trial_id
    assert again.artefact == first.artefact
    assert np.array_equal(again.result.draws["net_sharpe"], first.result.draws["net_sharpe"])

    # Every other simulation of that spec is derived from the same trial: still one.
    assert sr.run_scenario_trial(ctx, spec, SCENARIO, family="f").trial_id == first.trial_id
    assert sr.run_sweep_trial(ctx, spec, family="f").trial_id == first.trial_id
    mc = sr.run_monte_carlo_fit(ctx, spec, "iid_normal", family="f", horizon=20, n_paths=50, seed=0)
    assert mc.trial_id == first.trial_id
    assert mc.reused
    assert ledger.family_trial_count("f", synthetic=True) == 1
    assert len(ledger.list(family="f")) == 1

    # A trial that was run as an ordinary backtest is the same look.
    plain = run_backtest_trial(ctx, spec, family="f")
    assert plain.trial_id == first.trial_id

    # Reuse is scoped to the family (ADR 0003, item 5): elsewhere it is a new trial.
    other = sr.run_sweep_trial(ctx, spec, family="g")
    assert not other.reused
    assert other.trial_id != first.trial_id
    assert ledger.family_trial_count("g", synthetic=True) == 1

    # A different spec is a different look.
    changed = spec.model_copy(update={"portfolio": PortfolioSpec(rule="rank_weighted")})
    assert not sr.run_scenario_trial(ctx, changed, SCENARIO, family="f").reused
    assert ledger.family_trial_count("f", synthetic=True) == 2


def test_the_holdout_is_unreachable_and_the_attempt_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    spec = small(ctx, period={"start": "2000-01-01", "end": "2030-01-01"})
    ledger = Ledger(ctx.conn)

    def never(*a: object, **k: object) -> None:
        raise AssertionError("a simulation engine ran although the look was refused")

    for name in (
        "bootstrap_backtest",
        "run_scenario",
        "cost_capacity_sweep",
        "fit_process",
        "monte_carlo",
    ):
        monkeypatch.setattr(sr, name, never)

    with pytest.raises(LockboxViolation):
        sr.run_bootstrap_trial(ctx, spec, family="h", n_paths=4, seed=0)
    with pytest.raises(LockboxViolation):
        sr.run_scenario_trial(ctx, spec, SCENARIO, family="h")
    with pytest.raises(LockboxViolation):
        sr.run_sweep_trial(ctx, spec, family="h")
    with pytest.raises(LockboxViolation):
        sr.run_monte_carlo_fit(ctx, spec, "iid_normal", family="h", horizon=10, n_paths=4, seed=0)

    rows = ledger.list(family="h")
    assert len(rows) == 4  # every refused attempt stays on the books
    assert {r["status"] for r in rows} == {"failed"}
    assert all("LockboxViolation" in r["error"] for r in rows)
    assert ledger.family_trial_count("h", synthetic=True) == 1  # one spec was tried
    assert not list(ctx.artefacts.rglob("simulation-*.json"))


def test_a_failed_simulation_leaves_the_recorded_look_in_place(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    spec = small(ctx)
    bad = ScenarioSpec(name="nobody", shocks=(VolatilityShock(multiplier=2.0, instruments=("?",)),))
    with pytest.raises(SpecError, match="not in the panel"):
        sr.run_scenario_trial(ctx, spec, bad, family="f")
    (row,) = Ledger(ctx.conn).list(family="f")
    assert row["status"] == "finished"  # the look happened and is counted
    assert not list(ctx.artefacts.rglob("simulation-*.json"))


# --------------------------------------------------------------------------- real data


def real_dataset(ctx: ResearchContext) -> None:
    rng = np.random.default_rng(5)
    closes: dict[str, list[float | None]] = {
        name: [float(v) for v in 50.0 * np.cumprod(1.0 + 0.01 * rng.standard_normal(260))]
        for name in ("A", "B", "C", "D")
    }
    ctx.store.write_snapshot(
        make_card("real", synthetic=False), {"bars": make_bars(closes)}, adapter="t"
    )


def real_spec(ctx: ResearchContext, **kw: Any) -> BacktestSpec:
    return experiment(
        ctx,
        "real",
        SignalSpec(name="reversal", params={"lookback": 2}),
        portfolio=PortfolioSpec(rule="signal_proportional"),
        **kw,
    )


def test_real_data_runs_only_through_the_recorded_ticket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    real_dataset(ctx)
    spec = real_spec(ctx)
    ledger = Ledger(ctx.conn)

    # The engines themselves refuse this panel without a ticket...
    resolved = spec.model_copy(update={"snapshot": ctx.store.latest_snapshot("real")})
    panel = load_panel_for(ctx.store, resolved, EXPLORATION)
    assert not panel.synthetic
    with pytest.raises(LedgerError):
        run_scenario(panel, resolved, SCENARIO)
    assert ledger.list(family="real-f") == []

    # ...and the research layer supplies one, from a row marked as real data.
    fits: list[dict[str, Any]] = []
    real_fit = sr.fit_process

    def spy(returns: Any, kind: Any, **kw: Any) -> Any:
        fits.append(kw)
        return real_fit(returns, kind, **kw)

    monkeypatch.setattr(sr, "fit_process", spy)
    scenario = sr.run_scenario_trial(ctx, spec, SCENARIO, family="real-f")
    assert not scenario.synthetic
    assert not scenario.reused
    row = ledger.get(scenario.trial_id)
    assert (row["synthetic"], row["status"], row["scope"]) == (0, "finished", "exploration")
    assert scenario.result.after["cost_total_ann"] > scenario.result.before["cost_total_ann"]

    sweep = sr.run_sweep_trial(
        ctx, spec, SweepSpec(cost_multiples=(0.0, 1.0, 5.0)), family="real-f"
    )
    boot = sr.run_bootstrap_trial(ctx, spec, family="real-f", n_paths=5, block=4.0, seed=2)
    mc = sr.run_monte_carlo_fit(
        ctx, spec, "iid_normal", family="real-f", horizon=30, n_paths=40, seed=3
    )
    assert {sweep.trial_id, boot.trial_id, mc.trial_id} == {scenario.trial_id}
    assert sweep.reused
    assert boot.reused
    assert mc.reused
    assert len(sweep.result.table) == 3
    assert boot.result.n_paths == 5

    # Whether the series is synthetic comes from the recorded result, and the fit runs
    # under the recorded trial's ticket.
    assert [k["synthetic"] for k in fits] == [False]
    assert fits[0]["ticket"].trial_id == scenario.trial_id

    assert ledger.family_trial_count("real-f", synthetic=False) == 1
    assert ledger.family_trial_count("real-f", synthetic=True) == 0
    assert json.loads(mc.artefact.read_text())["synthetic"] is False

    # The holdout of real data is as closed as that of synthetic data.
    beyond = real_spec(ctx, period={"start": "2019-01-01", "end": "2021-06-01"})
    with pytest.raises(LockboxViolation):
        sr.run_sweep_trial(ctx, beyond, family="real-f")
    assert ledger.list(family="real-f")[0]["status"] == "failed"


# --------------------------------------------------------------------------- artefacts


def test_each_simulation_is_stored_next_to_its_trial(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    spec = small(ctx)
    scenario = sr.run_scenario_trial(ctx, spec, SCENARIO, family="f")
    sweep = sr.run_sweep_trial(ctx, spec, SweepSpec(cost_multiples=(0.0, 1.0)), family="f")
    boot = sr.run_bootstrap_trial(ctx, spec, family="f", n_paths=5, block=5.0, seed=4)
    mc = sr.run_monte_carlo_fit(ctx, spec, "iid_normal", family="f", horizon=15, n_paths=30, seed=4)

    folder = ctx.artefacts / f"T{scenario.trial_id:06d}"
    for run, kind in ((scenario, "scenario"), (sweep, "sweep"), (boot, "bootstrap")):
        assert run.artefact.parent == folder
        assert re.fullmatch(rf"simulation-{kind}-[0-9a-f]{{12}}\.json", run.artefact.name)
        doc = json.loads(run.artefact.read_text())
        assert doc["trial_id"] == scenario.trial_id
        assert doc["kind"] == kind
        assert doc["scope"] == "exploration"
        assert doc["spec_hash"] == run.spec.spec_hash()
        assert doc["simulation_hash"].startswith(run.artefact.stem.rsplit("-", 1)[1])
    assert (folder / "series.npz").exists()  # the trial's own result is untouched

    doc = json.loads(scenario.artefact.read_text())
    assert doc["simulation"]["name"] == "stress"
    assert doc["outcome"]["after"]["net_sharpe"] == pytest.approx(
        scenario.result.after["net_sharpe"]
    )
    doc = json.loads(sweep.artefact.read_text())
    assert [r["cost_multiple"] for r in doc["outcome"]["table"]] == [0.0, 1.0]
    doc = json.loads(boot.artefact.read_text())
    assert doc["simulation"] == {
        "kind": "bootstrap_histories",
        "n_paths": 5,
        "seed": 4,
        "block": 5.0,
        "quantiles": [0.05, 0.25, 0.5, 0.75, 0.95],
    }
    assert "net_sharpe_mean_mcse" in doc["outcome"]["metrics"]["net_sharpe"]
    doc = json.loads(mc.artefact.read_text())
    assert doc["outcome"]["process"]["kind"] == "iid_normal"
    assert "terminal_return_q05_mcse" in doc["outcome"]["metrics"]["terminal_return"]

    # A different simulation of the same trial sits beside the first one.
    other = sr.run_bootstrap_trial(ctx, spec, family="f", n_paths=5, block=5.0, seed=9)
    assert other.artefact != boot.artefact
    assert other.artefact.parent == folder


# ------------------------------------------------------------------------- Monte Carlo


def test_monte_carlo_is_fitted_to_the_recorded_net_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    spec = small(ctx)
    captured: list[tuple[np.ndarray, dict[str, Any]]] = []
    real = sr.fit_process

    def spy(returns: Any, kind: Any, **kw: Any) -> Any:
        captured.append((np.array(returns), kw))
        return real(returns, kind, **kw)

    monkeypatch.setattr(sr, "fit_process", spy)
    run = sr.run_monte_carlo_fit(
        ctx, spec, "iid_normal", family="mc", horizon=40, n_paths=200, seed=7
    )
    stored = load_result(ctx, run.trial_id)
    ((fitted, kw),) = captured
    assert np.array_equal(fitted, stored.net)
    assert not np.array_equal(fitted, stored.gross)  # net of costs, not gross
    assert kw["synthetic"] is True
    assert kw["ticket"].trial_id == run.trial_id

    fit = run.result
    assert isinstance(fit.process, IIDNormalProcess)
    assert fit.process.mean == pytest.approx(float(stored.net.mean()))
    assert fit.process.std == pytest.approx(float(stored.net.std(ddof=1)))
    assert fit.n_obs_fitted == stored.net.shape[0]
    assert fit.periods_per_year == stored.periods_per_year
    assert set(fit.simulation.metrics) == {
        "terminal_return",
        "max_drawdown",
        "max_time_under_water",
        "frac_time_under_water",
    }
    assert fit.simulation.n_paths == 200
    assert fit.simulation.metrics["terminal_return"].mean_se > 0
    assert fit.simulation.extras["horizon"] == 40.0

    # Seeded: the same request reproduces the draws; another seed does not.
    same = sr.run_monte_carlo_fit(
        ctx, spec, "iid_normal", family="mc", horizon=40, n_paths=200, seed=7
    )
    assert np.array_equal(
        same.result.simulation.draws["terminal_return"], fit.simulation.draws["terminal_return"]
    )
    assert same.artefact == run.artefact
    moved = sr.run_monte_carlo_fit(
        ctx, spec, "iid_normal", family="mc", horizon=40, n_paths=200, seed=8
    )
    assert not np.array_equal(
        moved.result.simulation.draws["terminal_return"], fit.simulation.draws["terminal_return"]
    )

    # Too short a record for the process is refused, with the look still counted.
    with pytest.raises(SpecError, match="at least 100 observations"):
        sr.run_monte_carlo_fit(
            ctx,
            experiment(ctx, spec.dataset, period={"start": "2000-01-01", "end": "2000-03-01"}),
            "garch11",
            family="mc",
            horizon=10,
            n_paths=10,
            seed=0,
        )


# ---------------------------------------------------------- the family's overfitting null

NOISE_VARIANTS = (
    SignalSpec(name="reversal", params={"lookback": 2}),
    SignalSpec(name="reversal", params={"lookback": 5}),
    SignalSpec(name="momentum", params={"lookback": 10}),
    SignalSpec(name="momentum", params={"lookback": 20}),
    SignalSpec(name="ma_ratio", params={"fast": 3, "slow": 15}),
    SignalSpec(name="low_volatility", params={"lookback": 20}),
)


def run_family(ctx: ResearchContext, dataset: str, family: str) -> list[int]:
    # warmup aligns every variant on the same decision dates whatever its lookback
    return [
        run_backtest_trial(
            ctx,
            experiment(
                ctx, dataset, signal, costs=FREE, portfolio=PortfolioSpec(rule="rank_weighted")
            ),
            family=family,
        ).trial_id
        for signal in NOISE_VARIANTS
    ]


def test_family_null_places_a_noise_family_unremarkably(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    worlds.iid_world(seed=21, n_days=500, n_assets=12, dataset_id="syn_noise").write(ctx.store)
    ids = run_family(ctx, "syn_noise", "noise")
    ledger = Ledger(ctx.conn)
    before = len(ledger.list(family="noise"))

    out = sr.overfitting_from_family(ctx, "noise", synthetic=True, n_paths=400, seed=3)
    assert len(ledger.list(family="noise")) == before  # nothing new was run or recorded
    assert out.n_counted == len(ids)
    assert out.n_used == len(ids)
    assert out.used_trial_ids == tuple(ids)
    assert out.skipped == {}
    assert out.observed_trial_id == out.best_trial_id
    stored = load_result(ctx, out.best_trial_id)
    assert out.observed_sharpe == pytest.approx(stored.summary()["net_sharpe"], rel=1e-6)
    assert out.n_obs == stored.net.shape[0]
    # The best of six skill-less variants is what the best of six looks like by luck.
    assert out.result.extras["p_value"] > 0.10
    assert out.result.extras["p_value_mcse"] > 0
    assert out.result.extras["n_trials"] == float(len(ids))
    assert any(f"{len(ids)} of the family's {len(ids)} counted trials" in s for s in out.labels)

    # The sign-flip null agrees in substance, and a named trial can be placed instead.
    flip = sr.overfitting_from_family(
        ctx, "noise", synthetic=True, n_paths=400, seed=3, method="sign_flip"
    )
    assert flip.result.extras["p_value"] > 0.10
    worst = min(ids, key=lambda t: load_result(ctx, t).summary()["net_sharpe"])
    named = sr.overfitting_from_family(
        ctx, "noise", synthetic=True, n_paths=400, seed=3, observed_trial_id=worst
    )
    assert named.observed_trial_id == worst
    assert named.best_trial_id == out.best_trial_id
    assert named.result.extras["p_value"] > out.result.extras["p_value"]

    with pytest.raises(SpecError, match="no finished real-data"):
        sr.overfitting_from_family(ctx, "noise", synthetic=False, n_paths=50, seed=0)
    with pytest.raises(SpecError, match="cannot be placed"):
        sr.overfitting_from_family(
            ctx, "noise", synthetic=True, n_paths=50, seed=0, observed_trial_id=99999
        )


def test_family_null_flags_a_planted_effect_and_reports_what_it_left_out(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, ic=0.10, n_days=500, n_assets=12)
    ids = run_family(ctx, ds, "planted")
    real = run_backtest_trial(
        ctx,
        experiment(ctx, ds, costs=FREE, portfolio=PortfolioSpec(rule="rank_weighted")),
        family="planted",
    )
    out = sr.overfitting_from_family(ctx, "planted", synthetic=True, n_paths=400, seed=3)
    assert out.best_trial_id == real.trial_id
    assert out.n_used == len(ids) + 1
    assert out.result.extras["p_value"] < 0.02
    assert out.result.extras["observed_percentile"] > 0.98
    assert out.result.extras["observed_sharpe"] > out.result.metrics["max_sharpe"].quantiles[0.95]

    # Trials that cannot enter the null are named, and a shortfall against the family's
    # count is stated, because it makes the null too lenient.
    shorter = run_backtest_trial(
        ctx,
        experiment(ctx, ds, costs=FREE, period={"start": "2000-01-01", "end": "2000-12-01"}),
        family="planted",
    )
    with pytest.raises(LockboxViolation):
        run_backtest_trial(
            ctx,
            experiment(ctx, ds, costs=FREE, period={"start": "2000-01-01", "end": "2030-01-01"}),
            family="planted",
        )
    again = sr.overfitting_from_family(ctx, "planted", synthetic=True, n_paths=200, seed=3)
    assert again.n_counted == len(ids) + 3  # the failed attempt counts as a spec tried
    assert again.n_finished == len(ids) + 2
    assert again.n_used == len(ids) + 1
    assert again.skipped == {shorter.trial_id: "different observation dates from the trials used"}
    assert any("p-value is too small" in s for s in again.labels)
    assert not any("p-value is too small" in s for s in out.labels)
