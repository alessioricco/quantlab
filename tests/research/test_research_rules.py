# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Ledger, lockbox, registration and verdict rules (docs/09-testing.md, research layer)."""

from __future__ import annotations

import sqlite3
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from researchkit import COSTS, baseline, experiment, hypothesis, make_ctx, planted
from toydata import make_bars, make_card

from quantlab.data.pit import AccessScope
from quantlab.domain.errors import LifecycleError, LockboxViolation, SpecError
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.specs import CostSpec, ExecutionSpec, SignalSpec
from quantlab.domain.verdicts import HypothesisStatus, Verdict
from quantlab.engines.backtest.engine import load_panel_for
from quantlab.research import lockbox, runner
from quantlab.research.evaluate import evaluate, evaluate_holdout, run_variant
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger, code_version
from quantlab.research.runner import load_result, run_backtest_trial
from quantlab.research.verdict import (
    ExplorationFacts,
    HoldoutFacts,
    exploration_verdict,
    final_verdict,
)

# ------------------------------------------------------------------------------- ledger


def test_trial_is_recorded_before_the_engine_runs_and_closed_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    ledger = Ledger(ctx.conn)
    seen: list[str] = []
    real = runner.run_backtest

    def spy(panel, spec, **kw):  # type: ignore[no-untyped-def]
        seen.append(ledger.get(kw["ticket"].trial_id)["status"])
        return real(panel, spec, **kw)

    monkeypatch.setattr(runner, "run_backtest", spy)
    run = run_backtest_trial(ctx, experiment(ctx, ds), family="f")
    assert seen == ["started"]
    row = ledger.get(run.trial_id)
    assert row["status"] == "finished"
    assert row["synthetic"] == 1
    assert row["scope"] == "exploration"
    assert row["code_version"] == code_version()
    assert row["headline"]["net_sharpe"] == pytest.approx(run.result.summary()["net_sharpe"])
    assert np.array_equal(load_result(ctx, run.trial_id).net, run.result.net)


def test_failed_cancelled_and_crashed_runs_stay_in_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    ledger = Ledger(ctx.conn)

    def boom(*a: object, **k: object) -> None:
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(runner, "run_backtest", boom)
    with pytest.raises(RuntimeError):
        run_backtest_trial(ctx, experiment(ctx, ds), family="f")

    def interrupt(*a: object, **k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "run_backtest", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_backtest_trial(ctx, experiment(ctx, ds, seed=1), family="f")

    def die(*a: object, **k: object) -> None:
        raise SystemExit(1)  # the process dies without a chance to close the row

    monkeypatch.setattr(runner, "run_backtest", die)
    with pytest.raises(SystemExit):
        run_backtest_trial(ctx, experiment(ctx, ds, seed=2), family="f")

    rows = sorted(ledger.list(family="f"), key=lambda r: r["trial_id"])
    assert [r["status"] for r in rows] == ["failed", "cancelled", "started"]
    assert "engine exploded" in rows[0]["error"]
    assert [r["trial_id"] for r in ledger.stale()] == [rows[2]["trial_id"]]
    # Attempts count even when they fail: the count is of specs executed, not of successes.
    assert ledger.family_trial_count("f", synthetic=True) == 3


def test_family_count_is_distinct_specs_and_excludes_baselines_robustness_and_other_data(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    ledger = Ledger(ctx.conn)
    a = run_backtest_trial(ctx, experiment(ctx, ds), family="f")
    b = run_backtest_trial(ctx, experiment(ctx, ds), family="f")
    assert b.reused
    assert b.trial_id == a.trial_id
    forced = run_backtest_trial(ctx, experiment(ctx, ds), family="f", reuse=False)
    assert forced.trial_id != a.trial_id
    assert np.array_equal(
        forced.result.net, a.result.net
    )  # re-running reproduces the stored numbers
    run_backtest_trial(ctx, experiment(ctx, ds, seed=5), family="f")
    run_backtest_trial(ctx, baseline(ctx, ds), family="f", kind="baseline")
    run_backtest_trial(ctx, experiment(ctx, ds, seed=6), family="f", kind="robustness")
    run_backtest_trial(ctx, experiment(ctx, ds, seed=7), family="other")
    assert ledger.family_trial_count("f", synthetic=True) == 2
    # A spec already run elsewhere (as an uncounted check, or in another family) is not
    # returned from cache: trying it here is recorded here.
    promoted = run_backtest_trial(ctx, experiment(ctx, ds, seed=6), family="f")
    assert not promoted.reused
    borrowed = run_backtest_trial(ctx, experiment(ctx, ds, seed=7), family="f")
    assert not borrowed.reused
    assert ledger.family_trial_count("f", synthetic=True) == 4
    assert ledger.family_trial_count("other", synthetic=True) == 1
    assert ledger.family_trial_count("f", synthetic=False) == 0
    # Real data is counted separately from synthetic.
    closes: dict[str, list[float | None]] = {
        "A": [float(10 + i % 7) for i in range(60)],
        "B": [float(20 + i % 5) for i in range(60)],
    }
    ctx.store.write_snapshot(
        make_card("real", synthetic=False), {"bars": make_bars(closes)}, adapter="t"
    )
    real_spec = experiment(
        ctx,
        "real",
        SignalSpec(name="reversal", params={"lookback": 2}),
        period={"start": "2019-01-01", "end": "2020-02-10"},
    )
    r = run_backtest_trial(ctx, real_spec, family="f")
    assert not r.result.synthetic
    assert ledger.family_trial_count("f", synthetic=False) == 1
    assert ledger.family_trial_count("f", synthetic=True) == 4


def test_ledger_rows_cannot_be_deleted_or_rewritten(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    run = run_backtest_trial(ctx, experiment(ctx, ds), family="f")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        ctx.conn.execute("DELETE FROM trial WHERE trial_id=?", (run.trial_id,))
    with pytest.raises(sqlite3.IntegrityError, match="cannot be modified"):
        ctx.conn.execute("UPDATE trial SET headline='{}' WHERE trial_id=?", (run.trial_id,))
    ticket = Ledger(ctx.conn).start(
        kind="backtest",
        spec_json="{}",
        spec_hash="h",
        family="f",
        hypothesis_id=None,
        dataset=ds,
        snapshot="s",
        synthetic=True,
        scope="exploration",
        period=experiment(ctx, ds).period,
        seed=0,
        initiator="t",
    )
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        ctx.conn.execute("UPDATE trial SET family='g' WHERE trial_id=?", (ticket.trial_id,))
    with pytest.raises(KeyError):
        Ledger(ctx.conn).get(99999)


# ------------------------------------------------------------------------------- lockbox


def test_exploration_runs_cannot_reach_the_holdout_and_the_attempt_is_recorded(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    boundary = ctx.store.holdout_start(ds)
    peek = experiment(
        ctx,
        ds,
        period={"start": "2000-01-01", "end": (boundary + timedelta(days=30)).date().isoformat()},
    )
    with pytest.raises(LockboxViolation):
        run_backtest_trial(ctx, peek, family="f")
    row = Ledger(ctx.conn).list(family="f")[0]
    assert row["status"] == "failed"
    assert "LockboxViolation" in row["error"]
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    problems = registry.problems(
        hypothesis(ctx, ds, experiment=peek, baseline=baseline(ctx, ds).with_period(peek.period))
    )
    assert any("holdout" in p for p in problems)


def _promising(tmp_path: Path) -> tuple:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, ic=0.08, n_days=900, n_assets=30)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(hypothesis(ctx, ds, robustness_plan=()))
    registry.register(hid, user_confirmed=True)
    assert evaluate(ctx, hid).verdict is Verdict.PROMISING
    return ctx, ds, registry, hid


def test_token_needs_every_condition(tmp_path: Path) -> None:
    ctx, ds, registry, hid = _promising(tmp_path)
    # 1. no user confirmation
    with pytest.raises(LifecycleError, match="explicit confirmation"):
        lockbox.open_lockbox(ctx, hid, user_confirmed=False)
    # 2. not evaluated
    other = registry.draft(hypothesis(ctx, ds, robustness_plan=(), title="A second idea"))
    with pytest.raises(LifecycleError, match="not registered and evaluated"):
        lockbox.open_lockbox(ctx, other, user_confirmed=True)
    registry.register(other, user_confirmed=True)
    with pytest.raises(LifecycleError, match="not registered and evaluated"):
        lockbox.open_lockbox(ctx, other, user_confirmed=True)
    # 3. evaluated but not promising
    ctx.conn.execute(
        "UPDATE hypothesis SET status='evaluated', verdict='inconclusive' WHERE hypothesis_id=?",
        (other,),
    )
    with pytest.raises(LifecycleError, match="only a promising"):
        lockbox.open_lockbox(ctx, other, user_confirmed=True)
    # 4. frozen configuration no longer matches
    ctx.conn.execute(
        "UPDATE hypothesis SET verdict='promising', frozen_experiment_hash='stale' WHERE hypothesis_id=?",
        (other,),
    )
    with pytest.raises(LifecycleError, match="no longer matches"):
        lockbox.open_lockbox(ctx, other, user_confirmed=True)
    # All conditions met: one token, never a second.
    token = lockbox.open_lockbox(ctx, hid, user_confirmed=True)
    with pytest.raises(LifecycleError, match="already issued"):
        lockbox.open_lockbox(ctx, hid, user_confirmed=True)
    assert token.dataset == ds
    logged = [e["event"] for e in lockbox.events(ctx)]
    assert logged.count("refused") == 6
    assert logged.count("token_issued") == 1


def test_token_works_once_for_one_dataset_and_the_scope_dies_with_the_session(
    tmp_path: Path,
) -> None:
    ctx, ds, _registry, hid = _promising(tmp_path)
    planted(ctx, dataset_id="other_world", n_days=300, n_assets=5)
    token = lockbox.open_lockbox(ctx, hid, user_confirmed=True)
    boundary = ctx.store.holdout_start(ds)
    spec = experiment(ctx, ds, period={"start": boundary.isoformat(), "end": "2099-01-01"})
    with lockbox.holdout_session(ctx, token) as scope:
        panel = load_panel_for(ctx.store, spec, scope)
        assert panel.scope == "holdout"
        assert panel.time_at(panel.first_index) >= boundary
        with pytest.raises(LockboxViolation, match="is for dataset"):
            load_panel_for(ctx.store, spec.model_copy(update={"dataset": "other_world"}), scope)
    with pytest.raises(LockboxViolation, match="session has ended"):
        load_panel_for(ctx.store, spec, scope)
    with (
        pytest.raises(LockboxViolation, match="already been used"),
        lockbox.holdout_session(ctx, token),
    ):
        pass
    forged = lockbox.HoldoutToken("made-up", hid, ds, token.experiment_hash)
    with pytest.raises(LockboxViolation, match="unknown"), lockbox.holdout_session(ctx, forged):
        pass
    with pytest.raises(sqlite3.IntegrityError):
        ctx.conn.execute("DELETE FROM holdout_token")


def test_only_research_defines_a_scope_that_opens_the_holdout() -> None:
    import ast

    src = Path(lockbox.__file__).resolve().parents[1]
    offenders = []
    for path in sorted(src.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ClassDef) and any(
                getattr(b, "id", getattr(b, "attr", "")) == "AccessScope" for b in node.bases
            ):
                offenders.append((path.relative_to(src).as_posix(), node.name))
    assert sorted(offenders) == [
        ("research/lockbox.py", "HoldoutScope"),
        ("research/lockbox.py", "LiveScope"),
    ]
    assert issubclass(lockbox.HoldoutScope, AccessScope)
    assert issubclass(lockbox.LiveScope, AccessScope)


def test_holdout_result_is_recorded_even_when_it_disappoints(tmp_path: Path) -> None:
    """A world whose effect exists only in the exploration period: promising, then refuted."""
    from quantlab.data.synthetic import worlds

    ctx = make_ctx(tmp_path)
    world = worlds.planted_signal_world(
        seed=3, ic=0.08, n_days=900, n_assets=30, dataset_id="syn_break"
    )
    world.write(ctx.store)
    boundary = ctx.store.holdout_start("syn_break")
    # Replace the feature with noise from the holdout boundary onward (a structural break).
    import polars as pl

    rng = np.random.default_rng(0)
    feats = world.tables["features"]
    noise = pl.Series(rng.standard_normal(feats.height))
    feats = feats.with_columns(
        value=pl.when(pl.col("event_time") >= boundary).then(noise).otherwise(pl.col("value"))
    )
    ctx.store.write_snapshot(world.card, {**world.tables, "features": feats}, adapter="t")
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(hypothesis(ctx, "syn_break", robustness_plan=()))
    registry.register(hid, user_confirmed=True)
    assert evaluate(ctx, hid).verdict is Verdict.PROMISING
    ho = evaluate_holdout(ctx, hid, user_confirmed=True)
    assert ho.verdict in (Verdict.NOT_SUPPORTED, Verdict.INCONCLUSIVE)
    assert not ho.rejects
    h = registry.get(hid)
    assert h.status is HypothesisStatus.HOLDOUT_SPENT
    assert h.holdout is not None
    assert lockbox.exposure(ctx, family=h.family, dataset="syn_break") == {
        "family": 1,
        "dataset": 1,
    }
    with pytest.raises(sqlite3.IntegrityError, match="never rewritten"):
        ctx.conn.execute("UPDATE hypothesis SET holdout='{}' WHERE hypothesis_id=?", (hid,))


def test_moving_the_boundary_is_logged_confirmed_and_marks_open_hypotheses(tmp_path: Path) -> None:
    ctx, ds, registry, hid = _promising(tmp_path)
    old = ctx.store.holdout_start(ds)
    with pytest.raises(LifecycleError, match="confirmation"):
        lockbox.advance_boundary(ctx, ds, old + timedelta(days=30), user_confirmed=False)
    affected = lockbox.advance_boundary(ctx, ds, old + timedelta(days=30), user_confirmed=True)
    assert affected == [hid]
    assert ctx.store.holdout_start(ds) == old + timedelta(days=30)
    assert "boundary_advanced" in [e["event"] for e in lockbox.events(ctx)]
    assert "holdout_partly_exposed" in [e["event"] for e in registry.events(hid)]
    with pytest.raises(ValueError):
        lockbox.advance_boundary(ctx, ds, old, user_confirmed=True)


# --------------------------------------------------------------------------- registration


def test_registered_hypothesis_is_frozen_and_changes_become_linked_hypotheses(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    spec = hypothesis(ctx, ds)
    hid = registry.draft(spec)
    registry.revise_draft(hid, spec.model_copy(update={"minimum_effect": 0.03}))
    assert registry.get(hid).spec.minimum_effect == 0.03
    registry.register(hid, user_confirmed=True)
    with pytest.raises(LifecycleError, match="only drafts"):
        registry.revise_draft(hid, spec)
    with pytest.raises(LifecycleError, match="only a draft"):
        registry.register(hid, user_confirmed=True)
    changed = spec.model_copy(update={"primary_metric": "net_alpha", "test": "hac"})
    with pytest.raises(sqlite3.IntegrityError, match="frozen"):
        ctx.conn.execute(
            "UPDATE hypothesis SET spec=? WHERE hypothesis_id=?", (changed.model_dump_json(), hid)
        )
    with pytest.raises(sqlite3.IntegrityError, match="never deleted"):
        ctx.conn.execute("DELETE FROM hypothesis WHERE hypothesis_id=?", (hid,))
    new_id = registry.amend(hid, changed)
    assert registry.get(new_id).parent_id == hid
    assert registry.get(new_id).status is HypothesisStatus.DRAFT
    with pytest.raises(SpecError, match="same family"):
        registry.amend(hid, changed.model_copy(update={"family": "elsewhere"}))
    registry.abandon(new_id, "superseded")
    assert registry.get(new_id).status is HypothesisStatus.ABANDONED
    assert registry.get(new_id).abandoned_reason == "superseded"
    with pytest.raises(LifecycleError):
        registry.abandon(new_id, "again")
    assert [h.hypothesis_id for h in registry.list(family="planted-signal")] == [hid, new_id]
    assert [e["event"] for e in registry.events(hid)] == [
        "drafted",
        "draft_revised",
        "registered",
        "amended_by",
    ]
    with pytest.raises(LifecycleError, match="register the idea first"):
        run_variant(ctx, new_id, experiment(ctx, ds))


def test_spec_validator_rejects_incoherent_or_vague_hypotheses(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=300, n_assets=8)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    good = hypothesis(ctx, ds)
    assert registry.problems(good) == []
    with pytest.raises(ValueError, match="not defined for metric"):
        hypothesis(ctx, ds, primary_metric="net_sharpe", test="hac")
    with pytest.raises(ValueError, match="relative to a baseline"):
        hypothesis(ctx, ds, baseline=None)
    with pytest.raises(ValueError, match="relative to a baseline"):
        hypothesis(ctx, ds, primary_metric="net_sharpe_difference", test="hac", baseline=None)
    with pytest.raises(ValueError, match="not defined for metric 'net_sharpe_difference'"):
        hypothesis(ctx, ds, primary_metric="net_sharpe_difference", test="stationary_bootstrap")
    with pytest.raises(ValueError, match="same dataset"):
        hypothesis(
            ctx, ds, baseline=baseline(ctx, ds).model_copy(update={"seed": 0, "dataset": "x"})
        )
    with pytest.raises(ValueError):
        hypothesis(ctx, ds, minimum_effect=0.0)
    with pytest.raises(ValueError, match="twice"):
        hypothesis(ctx, ds, robustness_plan=("subperiods", "subperiods"))
    with pytest.raises(ValueError):
        HypothesisSpec.model_validate({**good.model_dump(), "secondary_test": "another"})

    def problems(**kw: object) -> str:
        return " | ".join(registry.problems(hypothesis(ctx, ds, **kw)))

    gross = experiment(ctx, ds, costs=CostSpec(commission_bps=0, half_spread_bps=0))
    assert "zero costs" in problems(experiment=gross)
    assert "optimistic" in problems(
        experiment=experiment(ctx, ds, execution=ExecutionSpec(lag_bars=0))
    )
    assert "without a quantity" in problems(
        claim="This signal works and is profitable on liquid assets."
    )
    assert "replication_differences" in problems(published_claim=True)
    assert "not in the store" in problems(
        experiment=experiment(ctx, ds).model_copy(update={"dataset": "ghost"}),
        baseline=baseline(ctx, ds).model_copy(update={"dataset": "ghost"}),
    )
    hid = registry.draft(hypothesis(ctx, ds, experiment=gross))
    with pytest.raises(SpecError, match="cannot register"):
        registry.register(hid, user_confirmed=True)
    assert COSTS.scaled(2).half_spread_bps == 2.0


# ------------------------------------------------------------------------------- verdicts

T, F = True, False
EXPLORATION_TABLE = [
    # rejects, exceeds, power, net, robustness_failed, data_problem -> verdict
    (T, T, T, T, (), None, Verdict.PROMISING),
    (T, T, F, T, (), None, Verdict.PROMISING),
    (T, F, T, T, (), None, Verdict.NOT_SUPPORTED),  # significant but too small to matter
    (T, T, T, T, ("subperiods",), None, Verdict.NOT_SUPPORTED),
    (F, T, T, T, (), None, Verdict.NOT_SUPPORTED),  # no rejection with adequate power
    (F, F, T, T, (), None, Verdict.NOT_SUPPORTED),
    (F, T, F, T, (), None, Verdict.INCONCLUSIVE),  # could not have told
    (F, F, F, T, ("cost_stress",), None, Verdict.INCONCLUSIVE),
    (T, T, T, F, (), None, Verdict.INCONCLUSIVE),  # gross results support nothing
    (T, T, T, T, (), "constant series", Verdict.INCONCLUSIVE),
]


@pytest.mark.parametrize(
    ("rejects", "exceeds", "power", "net", "failed", "problem", "expected"), EXPLORATION_TABLE
)
def test_exploration_verdict_table(rejects, exceeds, power, net, failed, problem, expected) -> None:  # type: ignore[no-untyped-def]
    d = exploration_verdict(ExplorationFacts(rejects, exceeds, power, net, failed, problem))
    assert d.verdict is expected
    assert d.reasons
    assert d.verdict is not Verdict.SUPPORTED  # exploration alone never supports


HOLDOUT_TABLE = [
    # same_sign, exceeds, rejects, power, inside_ci -> verdict, weak
    (T, T, T, T, T, Verdict.SUPPORTED, F),
    (T, T, T, F, F, Verdict.SUPPORTED, F),
    (T, T, F, F, T, Verdict.SUPPORTED, T),  # low power, consistent estimate: weak confirmation
    (T, T, F, F, F, Verdict.INCONCLUSIVE, F),
    (T, T, F, T, T, Verdict.NOT_SUPPORTED, F),  # had the power and still did not reject
    (T, F, T, T, T, Verdict.NOT_SUPPORTED, F),  # below the minimum effect
    (F, F, F, T, F, Verdict.NOT_SUPPORTED, F),  # wrong sign
    (F, F, F, F, T, Verdict.NOT_SUPPORTED, F),
]


@pytest.mark.parametrize(
    ("same", "exceeds", "rejects", "power", "inside", "expected", "weak"), HOLDOUT_TABLE
)
def test_final_verdict_table(same, exceeds, rejects, power, inside, expected, weak) -> None:  # type: ignore[no-untyped-def]
    facts = HoldoutFacts(same, exceeds, rejects, power, inside)
    d = final_verdict(Verdict.PROMISING, facts)
    assert d.verdict is expected
    assert d.weak_confirmation is weak
    published = final_verdict(Verdict.PROMISING, facts, published_claim=True)
    assert published.verdict is (
        Verdict.NOT_REPLICATED if expected is Verdict.NOT_SUPPORTED else expected
    )


def test_holdout_never_rescues_a_hypothesis_that_was_not_promising() -> None:
    great = HoldoutFacts(T, T, T, T, T)
    for v in (Verdict.NOT_SUPPORTED, Verdict.INCONCLUSIVE):
        assert final_verdict(v, great).verdict is v
    assert final_verdict(Verdict.PROMISING, None).verdict is Verdict.PROMISING
    assert (
        final_verdict(Verdict.NOT_SUPPORTED, None, published_claim=True).verdict
        is Verdict.NOT_REPLICATED
    )


def test_power_estimate_never_runs_the_strategy_or_spends_a_trial(tmp_path: Path) -> None:
    from quantlab.research.evaluate import estimate_power

    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=600, n_assets=10)
    ledger = Ledger(ctx.conn)
    sharpe_spec = hypothesis(
        ctx,
        ds,
        primary_metric="net_sharpe",
        baseline=None,
        baseline_description="zero (cash)",
        minimum_effect=0.5,
    )
    out = estimate_power(ctx, sharpe_spec)
    assert ledger.list() == []  # nothing was executed
    n = out["n_obs"]
    assert out["minimum_detectable_effect"] == pytest.approx(
        (1.6449 + 0.8416) * np.sqrt(252.0 / n), rel=1e-3
    )
    assert out["likely_inconclusive"] == 1.0
    excess = estimate_power(ctx, hypothesis(ctx, ds))
    assert [t["kind"] for t in ledger.list()] == ["baseline"]
    assert ledger.family_trial_count("planted-signal", synthetic=True) == 0
    # More trials in the family raise the bar, so the detectable effect grows.
    assert (
        estimate_power(ctx, hypothesis(ctx, ds), extra_trials=20)["minimum_detectable_effect"]
        > excess["minimum_detectable_effect"]
    )


def test_sharpe_difference_power_runs_only_the_baseline_at_stated_correlations(
    tmp_path: Path,
) -> None:
    # Memmel (2003): Var(SR_a - SR_b) = (2 - 2 rho + (SR_a^2 + SR_b^2 - 2 SR_a SR_b rho^2) / 2) / T
    # per period, taken at SR_a = SR_b = the baseline's Sharpe ratio (the null).
    from quantlab.research.evaluate import estimate_power

    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=600, n_assets=10)
    ledger = Ledger(ctx.conn)
    spec = hypothesis(
        ctx, ds, primary_metric="net_sharpe_difference", test="hac", minimum_effect=0.1
    )
    out = estimate_power(ctx, spec)
    assert [t["kind"] for t in ledger.list()] == ["baseline"]  # the strategy never ran
    assert ledger.family_trial_count("planted-signal", synthetic=True) == 0
    n, ppy, z = out["n_obs"], 252.0, 1.6449 + 0.8416
    sr = out["baseline_sharpe_per_period"]

    def mde(rho: float) -> float:
        return z * float(np.sqrt((2 - 2 * rho + sr**2 * (1 - rho**2)) / n * ppy))

    assert out["assumed_correlation"] == 0.0
    assert out["minimum_detectable_effect"] == pytest.approx(mde(0.0), rel=1e-3)
    by_rho = out["minimum_detectable_effect_by_correlation"]
    assert set(by_rho) == {"0.5", "0.8", "0.9"}
    for rho, value in by_rho.items():
        assert value == pytest.approx(mde(float(rho)), rel=1e-3)
    assert by_rho["0.9"] < by_rho["0.8"] < by_rho["0.5"] < out["minimum_detectable_effect"]
    assert out["likely_inconclusive"] == float(out["minimum_detectable_effect"] > 0.1)
