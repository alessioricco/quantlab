# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Forecast hypotheses get the same lifecycle as strategy hypotheses: draft, register,
power, evaluate on exploration data, one-shot holdout, verdict, report. Exercised on
worlds where the truth is known (docs/09-testing.md)."""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from researchkit import (
    experiment,
    forecast_experiment,
    forecast_hypothesis,
    garch,
    hypothesis,
    iid,
    make_ctx,
    planted,
)

from quantlab.domain.errors import LifecycleError, LockboxViolation, SpecError
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.verdicts import HypothesisStatus, Verdict
from quantlab.research import forecast_runner
from quantlab.research.evaluate import (
    Evaluation,
    SoftCapReached,
    estimate_power,
    evaluate,
    evaluate_holdout,
    run_variant,
)
from quantlab.research.forecast_evaluate import selection_count
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.inference import (
    forecast_loss_se,
    forecast_primary_test,
    forecast_skill,
    minimum_detectable_effect,
    paired_losses,
)
from quantlab.research.ledger import Ledger, selection_opportunities
from quantlab.research.report import render_report
from quantlab.research.report_html import render_html
from quantlab.research.robustness import forecast_subperiods

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
SECTIONS = [
    "Hypothesis as registered",
    "Data",
    "Method",
    "Result",
    "Secondary metrics and baseline",
    "Robustness",
    "Lens reviews",
    "Verdict and what would change it",
    "Reproduction",
]


def _has_all_sections(report: str) -> None:
    for i, title in enumerate(SECTIONS, start=1):
        assert f"## {i}. {title}" in report


# --------------------------------------------------------------------- backward compatibility

# Computed with the code as it was BEFORE forecast hypotheses existed (commit 8e41913).
PLANTED_SPEC_HASH = "3abe9f91c46a370e6123f060eaee2267d55ccd1d15cb346e5f8c24233885a934"
PLANTED_EXPERIMENT_HASH = "3123c7a439558d162ca563ca6fdd4fd2cbdde3f14cebc52d5779372de59e83a6"


def test_existing_strategy_hypotheses_load_dump_and_hash_exactly_as_before() -> None:
    spec = HypothesisSpec.model_validate(
        yaml.safe_load((EXAMPLES / "planted_hypothesis.yaml").read_text())
    )
    assert spec.kind == "strategy"
    assert spec.spec_hash() == PLANTED_SPEC_HASH
    assert spec.experiment_hash() == PLANTED_EXPERIMENT_HASH
    # The stored form (the `hypothesis.spec` column, frozen by a trigger once registered)
    # carries none of the forecast-only fields and survives a round trip byte for byte.
    stored = spec.model_dump_json()
    assert set(json.loads(stored)) == {
        "family",
        "title",
        "claim",
        "rationale",
        "source_cards",
        "kind",
        "experiment",
        "baseline",
        "baseline_description",
        "primary_metric",
        "test",
        "alternative",
        "significance",
        "minimum_effect",
        "multiple_testing",
        "trial_count",
        "secondary_metrics",
        "robustness_plan",
        "kill_criteria",
        "published_claim",
        "replication_differences",
    }
    again = HypothesisSpec.model_validate_json(stored)
    assert again == spec
    assert again.model_dump_json() == stored
    assert again.spec_hash() == PLANTED_SPEC_HASH


def test_evaluations_stored_before_forecast_hypotheses_still_load(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=400, n_assets=10)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(hypothesis(ctx, ds, robustness_plan=()))
    registry.register(hid, user_confirmed=True)
    ev = evaluate(ctx, hid)
    assert ev.kind == "strategy"
    old = ev.model_dump(mode="json")
    for added in ("kind", "n_trial_specs", "trial_count_rule"):
        old.pop(added)
    assert Evaluation.model_validate(old).estimate == ev.estimate


# ------------------------------------------------------------------------ the spec validator


def _doc(ctx: Any, ds: str, **kw: object) -> dict[str, Any]:
    return {**json.loads(forecast_hypothesis(ctx, ds).model_dump_json()), **kw}


def test_forecast_spec_names_one_model_one_proper_score_and_its_own_checks(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=400)
    spec = forecast_hypothesis(ctx, ds)
    assert (spec.kind, spec.model, spec.score) == ("forecast", "ewma", "qlike")
    assert spec.baseline is None
    assert spec.robustness_plan == ("subperiods",)  # the forecast default
    assert spec.secondary_metrics == ("mse",)  # the experiment's other scores
    assert HypothesisSpec.model_validate_json(spec.model_dump_json()) == spec

    doc = _doc(ctx, ds)
    # The score defaults to QLIKE for a variance target, to the first rule otherwise.
    assert HypothesisSpec.model_validate({**doc, "score": None}).score == "qlike"
    exp = doc["experiment"]

    def bad(match: str, **kw: object) -> None:
        with pytest.raises(ValidationError, match=match):
            HypothesisSpec.model_validate({**doc, **kw})

    bad("names one model", model=None)
    bad("not one of the experiment's models", model="garch11")
    bad("candidate must differ", model="random_walk")
    bad("not among the experiment's scoring rules", score="mae")  # not proper for variance
    bad("not among the experiment's scoring rules", experiment={**exp, "scoring": ["mse"]})
    bad("add 'qlike'", score=None, experiment={**exp, "scoring": ["mse"]})
    bad("not proper for target", experiment={**exp, "scoring": ["mae"]})
    bad("no separate baseline", baseline=json.loads(experiment(ctx, ds).model_dump_json()))
    bad("'forecast_skill'", primary_metric="net_sharpe", test="stationary_bootstrap")
    bad("not defined for metric 'forecast_skill'", test="hac")
    bad("alternative must be 'greater'", alternative="less")
    bad("skill units", minimum_effect=1.5)
    bad("other scoring rules", secondary_metrics=["net_sharpe"])
    # Strategy-only robustness checks are rejected for a forecast hypothesis...
    for check in ("cost_stress", "parameter_neighbourhood", "exclude_flagged"):
        bad("are for strategy hypotheses", robustness_plan=["subperiods", check])
    # ...and a strategy hypothesis cannot plan forecast checks or forecast fields.
    for check in ("refit_frequency", "window"):
        with pytest.raises(ValidationError, match="are for forecast hypotheses"):
            hypothesis(ctx, ds, robustness_plan=("subperiods", check))
    with pytest.raises(ValidationError, match="belong to forecast hypotheses"):
        hypothesis(ctx, ds, model="ewma")
    with pytest.raises(ValidationError, match="is for forecast hypotheses"):
        hypothesis(ctx, ds, primary_metric="forecast_skill", test="diebold_mariano")
    with pytest.raises(ValidationError):  # a forecast experiment needs kind: forecast
        hypothesis(ctx, ds, experiment=forecast_experiment(ctx, ds))
    # Both tests are accepted for the skill metric.
    assert HypothesisSpec.model_validate({**doc, "test": "stationary_bootstrap"}).test
    # A different model or score is a different frozen configuration.
    other = HypothesisSpec.model_validate({**doc, "score": "mse", "secondary_metrics": ["qlike"]})
    assert other.experiment_hash() != spec.experiment_hash()


def test_registration_needs_two_models_a_reliable_score_and_a_period_before_the_holdout(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=400)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    assert registry.problems(forecast_hypothesis(ctx, ds)) == []

    three = forecast_experiment(
        ctx, ds, models=[{"name": "random_walk"}, {"name": "ewma"}, {"name": "historical_mean"}]
    )
    hid = registry.draft(forecast_hypothesis(ctx, ds, experiment=three))  # drafting is allowed
    with pytest.raises(SpecError, match=r"exactly two.*quantlab forecast"):
        registry.register(hid, user_confirmed=True)
    assert registry.get(hid).status is HypothesisStatus.DRAFT

    mse = forecast_hypothesis(ctx, ds, score="mse", secondary_metrics=("qlike",))
    problems = registry.problems(mse)
    assert len(problems) == 1
    assert "heavy-tailed" in problems[0]
    assert "qlike" in problems[0]
    # Squared error is fine for a return target, where it is the natural score.
    returns = forecast_experiment(
        ctx, ds, target="return", benchmark="zero", models=[{"name": "zero"}, {"name": "ar1"}]
    )
    assert (
        registry.problems(
            forecast_hypothesis(ctx, ds, experiment=returns, model="ar1", score="mse")
        )
        == []
    )

    boundary = ctx.store.holdout_start(ds)
    peek = forecast_experiment(
        ctx, ds, period={"start": "2000-01-01", "end": (boundary + timedelta(days=30)).isoformat()}
    )
    assert any(
        "holdout" in p for p in registry.problems(forecast_hypothesis(ctx, ds, experiment=peek))
    )
    vague = forecast_hypothesis(ctx, ds, claim="EWMA works better than the random walk.")
    assert any("without a quantity" in p for p in registry.problems(vague))


def test_registered_forecast_hypothesis_is_frozen_and_amendments_are_linked(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=400)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    spec = forecast_hypothesis(ctx, ds)
    hid = registry.draft(spec)
    with pytest.raises(LifecycleError, match="confirmation"):
        registry.register(hid, user_confirmed=False)
    registry.register(hid, user_confirmed=True)
    stored = registry.get(hid)
    assert stored.spec == spec
    assert stored.spec_hash == spec.spec_hash()
    changed = HypothesisSpec.model_validate({**_doc(ctx, ds), "minimum_effect": 0.01})
    with pytest.raises(LifecycleError, match="only drafts"):
        registry.revise_draft(hid, changed)
    with pytest.raises(sqlite3.IntegrityError, match="frozen"):
        ctx.conn.execute(
            "UPDATE hypothesis SET spec=? WHERE hypothesis_id=?", (changed.model_dump_json(), hid)
        )
    new_id = registry.amend(hid, changed)
    assert registry.get(new_id).parent_id == hid
    assert registry.get(new_id).status is HypothesisStatus.DRAFT
    assert registry.get(hid).spec.minimum_effect == 0.15


def test_the_example_file_is_a_registrable_forecast_hypothesis(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    garch(ctx, n_days=3000, n_assets=5)  # `quantlab data synth garch --seed 3`
    spec = HypothesisSpec.model_validate(
        yaml.safe_load((EXAMPLES / "garch_forecast_hypothesis.yaml").read_text())
    )
    assert (spec.kind, spec.model, spec.score) == ("forecast", "ewma", "qlike")
    assert spec.robustness_plan == ("subperiods", "refit_frequency", "window")
    assert HypothesisRegistry(ctx.conn, ctx.store).problems(spec) == []


# ---------------------------------------------------------------------------- trial counting


def test_selection_opportunities_of_a_stored_spec() -> None:
    def spec(models: list[dict[str, Any]], benchmark: str = "zero") -> str:
        return json.dumps({"kind": "forecast", "models": models, "benchmark": benchmark})

    assert selection_opportunities(spec([{"name": "zero"}, {"name": "ar1"}])) == 1
    assert (
        selection_opportunities(
            spec(
                [
                    {"name": "zero"},
                    {"name": "ar1", "label": "a"},
                    {"name": "ar1", "label": "b"},
                    {"name": "historical_mean", "label": None},
                ]
            )
        )
        == 3
    )
    # The benchmark is recognised by its label when it has one.
    assert (
        selection_opportunities(
            spec([{"name": "zero", "label": "naive"}, {"name": "ar1"}], "naive")
        )
        == 1
    )
    assert selection_opportunities(spec([{"name": "zero"}])) == 1  # never below one
    assert selection_opportunities(json.dumps({"kind": "backtest"})) == 1
    assert selection_opportunities("not json") == 1


# -------------------------------------------------------------------------------- end to end


def test_true_volatility_skill_is_supported_through_the_whole_lifecycle(tmp_path: Path) -> None:
    """GARCH world: EWMA really does beat last week's realised variance on QLIKE."""
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    spec = forecast_hypothesis(ctx, ds, robustness_plan=("subperiods", "refit_frequency", "window"))

    power = estimate_power(ctx, spec)
    assert power["likely_inconclusive"] == 0.0
    assert power["minimum_detectable_effect"] < spec.minimum_effect

    hid = registry.draft(spec)
    registry.register(hid, user_confirmed=True)

    ev = evaluate(ctx, hid)
    assert ev.verdict is Verdict.PROMISING
    assert (ev.kind, ev.metric, ev.method) == ("forecast", "forecast_skill", "diebold_mariano_hln")
    assert (ev.n_trials, ev.n_trial_specs, ev.n_trials_used) == (1, 1, 1)
    assert ev.baseline_trial_id is None
    assert ev.rejects
    assert ev.exceeds_minimum
    assert ev.power_adequate
    assert 0.15 < ev.ci_low < ev.estimate < ev.ci_high < 1.0
    # The estimate is the driver's own skill figure for that model and score.
    run = forecast_runner.load_forecast_result(ctx, ev.trial_id)
    c = run.comparison("ewma", "qlike")
    assert ev.estimate == pytest.approx(c.skill, rel=1e-12)
    assert ev.p_value == pytest.approx(c.dm_p_better, rel=1e-9)
    assert ev.secondary["qlike.mean_loss.ewma"] == pytest.approx(c.mean_loss)
    assert ev.secondary["qlike.mean_loss.random_walk"] == pytest.approx(c.benchmark_loss)
    assert ev.secondary["mse.skill"] == pytest.approx(run.comparison("ewma", "mse").skill)
    assert [r["name"] for r in ev.robustness] == ["subperiods", "refit_frequency", "window"]
    assert all(r["passed"] for r in ev.robustness)
    assert any("not economic value" in label for label in ev.labels)
    # Robustness re-runs are on the books but are not selection opportunities.
    ledger = Ledger(ctx.conn)
    kinds = [t["kind"] for t in reversed(ledger.list(hypothesis_id=hid))]
    assert kinds == ["forecast", "robustness", "robustness", "robustness"]
    assert selection_count(ctx, spec.family, synthetic=True) == (1, 1)
    with pytest.raises(LifecycleError, match="only a registered"):
        evaluate(ctx, hid)  # one-shot

    # The holdout stays shut without the user's say-so, then opens exactly once.
    with pytest.raises(LifecycleError, match="confirmation"):
        evaluate_holdout(ctx, hid, user_confirmed=False)
    assert [t["scope"] for t in ledger.list(hypothesis_id=hid)].count("holdout") == 0
    ho = evaluate_holdout(ctx, hid, user_confirmed=True)
    assert ho.verdict is Verdict.SUPPORTED
    assert ho.kind == "forecast"
    assert ho.same_sign
    assert ho.rejects
    assert ho.exceeds_minimum
    assert not ho.weak_confirmation
    assert ho.period_start[:10] == ctx.store.holdout_start(ds).date().isoformat()
    row = ledger.get(ho.trial_id)
    assert (row["scope"], row["kind"], row["status"]) == ("holdout", "forecast", "finished")
    with pytest.raises(LifecycleError, match="already been spent"):
        evaluate_holdout(ctx, hid, user_confirmed=True)
    assert [t["scope"] for t in ledger.list(hypothesis_id=hid)].count("holdout") == 1

    h = registry.get(hid)
    assert h.status is HypothesisStatus.HOLDOUT_SPENT
    assert h.verdict is Verdict.SUPPORTED
    report = render_report(ctx, hid)
    _has_all_sections(report)
    assert "**Verdict: supported**" in report
    assert "not investment advice" in report
    assert "Target: `realised_variance` over a horizon of 5 bar(s)" in report
    assert "Score: `qlike` (registered)" in report
    assert "refit every 50 decision time(s)" in report
    assert "Family trial count: 1 selection opportunities from 1 distinct spec(s)" in report
    assert "How trials were counted: sum over the family's distinct counted specs" in report
    assert "Minimum detectable skill" in report
    assert "can disagree at the margin" in report
    assert "not a statement of economic value" in report
    assert "annualised" not in report
    assert f"T{ev.trial_id:06d}" in report
    assert f"T{ho.trial_id:06d}" in report
    assert ledger.stale() == []

    page = render_html(ctx, hid)
    assert page.count("<svg") == 2  # exploration and holdout
    assert page.count("Cumulative loss differential (benchmark minus model)") == 2
    assert "Cumulative net return" not in page
    assert "<script" not in page
    for i, title in enumerate(SECTIONS, start=1):
        assert f"<h2>{i}. {title}" in page


def test_no_return_predictability_with_variants_is_not_supported_and_every_model_is_counted(
    tmp_path: Path,
) -> None:
    """i.i.d. world: an AR(1) cannot beat the zero forecast of returns. Several specs are
    tried on the way; each candidate model in each of them is a counted opportunity."""
    ctx = make_ctx(tmp_path)
    ds = iid(ctx)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    ledger = Ledger(ctx.conn)

    def returns(**kw: object) -> Any:
        base: dict[str, object] = {
            "target": "return",
            "horizon": 1,
            "benchmark": "zero",
            "models": [{"name": "zero"}, {"name": "ar1"}],
        }
        return forecast_experiment(ctx, ds, **{**base, **kw})

    spec = forecast_hypothesis(
        ctx,
        ds,
        family="iid-returns",
        title="AR(1) beats the zero return forecast",
        claim="An AR(1) forecast of next-day returns has a mean squared error at least 2% lower than forecasting zero.",
        experiment=returns(),
        model="ar1",
        score="mse",
        baseline_description="zero: no predictability",
        minimum_effect=0.02,
    )
    before = estimate_power(ctx, spec)
    hid = registry.draft(spec)
    registry.register(hid, user_confirmed=True)

    with pytest.raises(LifecycleError, match="its variants are forecast specs"):
        run_variant(ctx, hid, experiment(ctx, ds))
    two = returns(models=[{"name": "zero"}, {"name": "historical_mean"}, {"name": "ar1"}])
    three = returns(
        models=[
            {"name": "zero"},
            {"name": "historical_mean"},
            {"name": "ar1", "label": "ar1_slow", "params": {"min_obs": 90}},
            {"name": "ar1", "label": "ar1_fast", "params": {"min_obs": 40}},
        ]
    )
    one = returns(horizon=2)
    for variant in (two, three, one):
        assert not run_variant(ctx, hid, variant).reused
    assert run_variant(ctx, hid, two).reused  # an identical spec adds nothing
    assert registry.get(hid).status is HypothesisStatus.EXPLORING
    assert ledger.family_trial_count("iid-returns", synthetic=True) == 3
    assert selection_count(ctx, "iid-returns", synthetic=True) == (3, 2 + 3 + 1)

    ev = evaluate(ctx, hid)
    # The hypothesis's own spec (benchmark + one candidate) is the fourth spec and the
    # seventh opportunity; the benchmark-only power probe is a baseline row, not counted.
    assert ev.n_trial_specs == 4
    assert ev.n_trials == 2 + 3 + 1 + 1 == 7
    assert ev.n_trials_used == 7
    assert ev.p_adjusted == pytest.approx(min(1.0, ev.p_value * 7))
    assert ev.n_trials_effective is not None
    assert 1.0 <= ev.n_trials_effective <= 7.0
    assert not ev.rejects
    # Why "not supported" and not "inconclusive": a 2% skill was detectable. The loss
    # differential between an AR(1) with a coefficient near zero and the zero forecast
    # is tiny, so the test is sharp even after dividing alpha by seven.
    assert ev.minimum_detectable_effect < spec.minimum_effect
    assert ev.power_adequate
    assert ev.verdict is Verdict.NOT_SUPPORTED
    assert ev.reasons == [
        "the primary test did not reject, and it had adequate power to detect the minimum effect"
    ]
    assert ev.ci_high < spec.minimum_effect
    # The benchmark-only advance figure was the pessimistic one here, as documented.
    assert before["minimum_detectable_effect_benchmark_only"] > ev.minimum_detectable_effect
    assert any("nested" in label for label in ev.labels)
    assert "clark_west_p" in ev.supplementary
    with pytest.raises(LifecycleError, match="only a promising"):
        evaluate_holdout(ctx, hid, user_confirmed=True)
    with pytest.raises(LifecycleError, match="between registration and evaluation"):
        run_variant(ctx, hid, returns(horizon=3))
    report = render_report(ctx, hid)
    _has_all_sections(report)
    assert "**Verdict: not supported**" in report
    assert "Family trial count: 7 selection opportunities from 4 distinct spec(s)" in report
    assert "(bonferroni, 7 trials)" in report
    assert render_html(ctx, hid).count("<svg") == 1


def test_effective_trial_count_never_drops_opportunities_it_cannot_compare(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=900)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(forecast_hypothesis(ctx, ds, trial_count="effective", minimum_effect=0.05))
    registry.register(hid, user_confirmed=True)
    run_variant(
        ctx,
        hid,
        forecast_experiment(
            ctx,
            ds,
            models=[
                {"name": "random_walk"},
                {"name": "ewma"},
                {"name": "ewma", "label": "ewma_fast", "params": {"lam": 0.9}},
            ],
        ),
    )
    run_variant(ctx, hid, forecast_experiment(ctx, ds, horizon=10))  # another sample length
    ev = evaluate(ctx, hid)
    assert ev.n_trials == 2 + 1 + 1
    # Three comparable differentials (two EWMAs, and the registered EWMA again) are highly
    # correlated and shrink towards one; the horizon-10 candidate is added back whole.
    assert ev.n_trials_effective is not None
    assert 2.0 <= ev.n_trials_effective < 3.0
    assert ev.n_trials_used == 3


def test_soft_cap_applies_to_forecast_variants(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path, family_soft_cap=2)
    ds = garch(ctx, n_days=500)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(forecast_hypothesis(ctx, ds))
    registry.register(hid, user_confirmed=True)
    run_variant(ctx, hid, forecast_experiment(ctx, ds, horizon=2))
    run_variant(ctx, hid, forecast_experiment(ctx, ds, horizon=3))
    with pytest.raises(SoftCapReached, match="soft cap"):
        run_variant(ctx, hid, forecast_experiment(ctx, ds, horizon=4))
    assert not run_variant(
        ctx, hid, forecast_experiment(ctx, ds, horizon=4), confirm_over_cap=True
    ).reused
    assert run_variant(ctx, hid, forecast_experiment(ctx, ds, horizon=2)).reused  # not new


# ----------------------------------------------------------------------------------- lockbox


def test_forecast_variant_reaching_into_the_holdout_is_refused_and_recorded(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=500)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(forecast_hypothesis(ctx, ds))
    registry.register(hid, user_confirmed=True)
    boundary = ctx.store.holdout_start(ds)
    peek = forecast_experiment(
        ctx, ds, period={"start": "2000-01-01", "end": (boundary + timedelta(days=30)).isoformat()}
    )
    with pytest.raises(LockboxViolation):
        run_variant(ctx, hid, peek)
    row = Ledger(ctx.conn).list(hypothesis_id=hid)[0]
    assert (row["status"], row["kind"], row["scope"]) == ("failed", "forecast", "exploration")
    assert "LockboxViolation" in row["error"]
    assert not (ctx.artefacts / f"T{row['trial_id']:06d}" / "series.npz").exists()
    # The attempt is a counted trial: the count is of what was tried.
    assert selection_count(ctx, "garch-vol", synthetic=True) == (1, 1)
    # A hypothesis that is not promising never gets a token, confirmed or not.
    with pytest.raises(LifecycleError, match="not registered and evaluated"):
        evaluate_holdout(ctx, hid, user_confirmed=True)


# ------------------------------------------------------------------------------------- power


def test_power_estimate_never_runs_the_candidate_and_spends_no_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=900)
    ledger = Ledger(ctx.conn)
    walked: list[list[str]] = []
    real = forecast_runner.run_forecast_eval

    def spy(panel: Any, spec: Any, forecasters: Any, **kw: Any) -> Any:
        walked.append(sorted(forecasters))
        return real(panel, spec, forecasters, **kw)

    monkeypatch.setattr(forecast_runner, "run_forecast_eval", spy)
    spec = forecast_hypothesis(ctx, ds)  # ewma (candidate) against random_walk
    out = estimate_power(ctx, spec)
    # The benchmark and a fixed stand-in (ADR 0012) are walked; the candidate never is.
    assert walked == [["ar1", "garch11", "random_walk"]]
    assert out["power_references"] == ["garch11", "ar1"]
    rows = ledger.list()
    assert [(t["kind"], t["status"], t["hypothesis_id"]) for t in rows] == [
        ("baseline", "finished", None)
    ]
    assert [m["name"] for m in json.loads(rows[0]["spec"])["models"]] == [
        "random_walk",
        "garch11",
        "ar1",
    ]
    assert ledger.family_trial_count("garch-vol", synthetic=True) == 0
    assert selection_count(ctx, "garch-vol", synthetic=True) == (0, 0)
    assert out["family_trials_assumed"] == 1.0
    assert out["minimum_effect"] == 0.15
    # The estimate: Newey-West standard error of each benchmark-minus-stand-in loss
    # differential over the benchmark's mean loss, the larger one, in the one-sided
    # normal formula.
    losses = forecast_runner.load_forecast_result(ctx, rows[0]["trial_id"]).losses["qlike"]
    se = 0.0
    for name in ("garch11", "ar1"):  # the larger, more cautious of the two
        ref, bench = paired_losses(losses[name], losses["random_walk"])
        se = max(se, forecast_loss_se(bench - ref, spec.forecast.horizon) / float(bench.mean()))
    assert out["minimum_detectable_effect"] == pytest.approx(
        minimum_detectable_effect(se, alpha=0.05, power=ctx.settings.target_power)
    )
    # The old benchmark-only figure is still reported, for comparison.
    lone = losses["random_walk"][np.isfinite(losses["random_walk"])]
    assert out["minimum_detectable_effect_benchmark_only"] > (1.6449 + 0.8416) * float(
        lone.std() / np.sqrt(lone.size) / lone.mean()
    )
    # Nothing about how the stand-in scored is returned: only the spread of the gap.
    assert set(out) == {
        "minimum_detectable_effect",
        "minimum_detectable_effect_benchmark_only",
        "power_references",
        "minimum_effect",
        "n_obs",
        "family_trials_assumed",
        "adjusted_significance",
        "likely_inconclusive",
    }
    # More selection opportunities in the family raise the bar.
    assert (
        estimate_power(ctx, spec, extra_trials=20)["minimum_detectable_effect"]
        > out["minimum_detectable_effect"]
    )
    assert (
        estimate_power(ctx, spec)["minimum_detectable_effect"] == out["minimum_detectable_effect"]
    )
    assert [t["kind"] for t in ledger.list()] == ["baseline"]  # reused, not re-run


def test_power_stand_ins_are_real_models_for_their_target_and_skip_the_pair() -> None:
    from quantlab.models.registry import MODELS
    from quantlab.research.forecast_evaluate import POWER_REFERENCES, power_references

    for target, names in POWER_REFERENCES.items():
        for name in names:
            assert target in MODELS[name].supported_targets, (target, name)
    assert set(POWER_REFERENCES) == {"return", "realised_variance", "direction", "return_quantiles"}

    def exp(target: str, bench: str, cand: str) -> Any:
        return SimpleNamespace(
            target=target,
            benchmark=bench,
            models=(SimpleNamespace(key=bench, name=bench), SimpleNamespace(key=cand, name=cand)),
        )

    assert power_references(exp("realised_variance", "random_walk", "har"), "har") == (
        "ewma",
        "garch11",
    )
    assert power_references(exp("realised_variance", "random_walk", "ewma"), "ewma") == (
        "garch11",
        "ar1",
    )
    q = exp("return_quantiles", "historical_quantiles", "fhs_ewma")
    assert power_references(q, "fhs_ewma") == ("gaussian_ewma", "gaussian_garch")
    assert power_references(exp("direction", "climatology", "gbm"), "gbm") == ()


def test_power_falls_back_to_the_benchmark_alone_without_a_stand_in(tmp_path: Path) -> None:
    from quantlab.research.forecast_evaluate import POWER_REFERENCES

    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=900)
    spec = forecast_hypothesis(ctx, ds)
    saved = dict(POWER_REFERENCES)
    POWER_REFERENCES["realised_variance"] = ("ewma", "random_walk")  # both taken
    try:
        out = estimate_power(ctx, spec)
    finally:
        POWER_REFERENCES.clear()
        POWER_REFERENCES.update(saved)
    assert out["power_references"] == []
    assert out["minimum_detectable_effect"] == out["minimum_detectable_effect_benchmark_only"]


# --------------------------------------------------------------- the interval for the skill


def test_skill_statistics_on_known_loss_series() -> None:
    model = np.array([1.0, np.nan, 2.0, 3.0])
    bench = np.array([2.0, 5.0, np.nan, 6.0])
    la, lb = paired_losses(model, bench)
    assert la.tolist() == [1.0, 3.0]
    assert lb.tolist() == [2.0, 6.0]
    assert forecast_skill(la, lb) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="not positive"):
        forecast_skill(np.array([1.0]), np.array([0.0]))
    # Skill confined to one third of the sample fails the subperiod check.
    good = np.r_[np.full(10, 0.5), np.full(20, 1.2)]
    out = forecast_subperiods(good, np.ones(30))
    assert not out.passed
    assert out.detail["right_sign"] == 1
    assert forecast_subperiods(np.full(30, 0.9), np.ones(30)).passed


def test_skill_interval_covers_a_known_skill_at_roughly_the_nominal_rate(tmp_path: Path) -> None:
    """Returns are i.i.d. N(mu, sigma^2). Forecasting the true mean against forecasting
    zero has expected squared errors sigma^2 and sigma^2 + mu^2, so the true skill is
    exactly mu^2 / (sigma^2 + mu^2). Over 40 independent samples a 95% interval should
    miss about twice; more than six misses has probability about 0.3% if coverage is
    95%, so that is the bar. (Measured when written: 39 of 40 here, and 288 of 300 in a
    longer run, with misses split evenly between the two sides.)"""
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=300)
    spec = forecast_hypothesis(ctx, ds)
    mu, sigma, n, n_assets = 0.004, 0.01, 500, 4
    truth = mu**2 / (sigma**2 + mu**2)
    covered, significant = 0, 0
    for seed in range(40):
        r = mu + sigma * np.random.default_rng(1000 + seed).standard_normal((n, n_assets))
        la, lb = ((r - mu) ** 2).mean(axis=1), (r**2).mean(axis=1)
        res = forecast_primary_test(spec, la, lb, 1, seed=seed)
        assert res.estimate == pytest.approx(forecast_skill(la, lb))
        assert res.ci_low < res.estimate < res.ci_high
        covered += res.ci_low <= truth <= res.ci_high
        significant += res.p_value < 0.05
    assert covered >= 34
    assert significant >= 38  # a 14% skill with 2000 cells is not a marginal case


def test_skill_interval_on_a_world_with_a_known_mean(tmp_path: Path) -> None:
    """Through the whole pipeline: i.i.d. returns with mean 0.4% a day and volatility 1%,
    historical mean against the zero forecast. With the mean known the skill would be
    mu^2 / (sigma^2 + mu^2) = 0.138; estimating the mean on n_train observations costs a
    share of about 1 / n_train of the model's loss, and n_train is at least the 100 bars
    of ``min_train``, so the skill being estimated lies in [0.138 - 0.01, 0.138]. The
    interval must overlap that band."""
    ctx = make_ctx(tmp_path)
    ds = iid(ctx, mean=0.004, n_days=1500, n_assets=4, seed=17)
    exp = forecast_experiment(
        ctx,
        ds,
        target="return",
        horizon=1,
        benchmark="zero",
        models=[{"name": "zero"}, {"name": "historical_mean"}],
    )
    spec = forecast_hypothesis(
        ctx,
        ds,
        family="iid-mean",
        claim="The historical mean has a mean squared error at least 5% lower than the zero forecast.",
        experiment=exp,
        model="historical_mean",
        score="mse",
        test="stationary_bootstrap",
        minimum_effect=0.05,
    )
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(spec)
    registry.register(hid, user_confirmed=True)
    ev = evaluate(ctx, hid)
    truth, tolerance = 0.004**2 / (0.01**2 + 0.004**2), 0.01
    assert ev.method == "stationary_bootstrap_t_mean"
    assert ev.ci_low <= truth
    assert ev.ci_high >= truth - tolerance
    assert ev.ci_high - ev.ci_low < 0.08  # and it is informative
    assert ev.verdict is Verdict.PROMISING


@pytest.mark.slow
@pytest.mark.parametrize("test", ["diebold_mariano", "stationary_bootstrap"])
def test_calibration_of_the_skill_test_and_interval_under_the_null(
    tmp_path: Path, test: str
) -> None:
    """Two equally bad forecasts (independent noise of the same size around zero) of an
    i.i.d. target: the true skill is zero. Over 400 samples the one-sided 5% test should
    reject about 5% of the time and the 95% interval should cover zero about 95% of the
    time. With 400 samples the standard error of either rate is about 1.1 points; the
    bands below are roughly three standard errors wide. (Measured when written, 300
    samples: rejection 6.3% for Diebold-Mariano and 6.7% for the bootstrap, coverage
    93.3%.) Not collected by `make test-stats`, which runs tests/stats_slow only: run it
    with `pytest -m slow tests/research/test_research_forecast_hypothesis.py`."""
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=300)
    spec = forecast_hypothesis(ctx, ds, test=test)
    n_sim, n, n_assets = 400, 500, 4
    rejected, covered = 0, 0
    for seed in range(n_sim):
        rng = np.random.default_rng(9000 + seed)
        y = 0.01 * rng.standard_normal((n, n_assets))
        f_model = 0.003 * rng.standard_normal((n, n_assets))
        f_bench = 0.003 * rng.standard_normal((n, n_assets))
        la, lb = ((y - f_model) ** 2).mean(axis=1), ((y - f_bench) ** 2).mean(axis=1)
        res = forecast_primary_test(spec, la, lb, 1, seed=seed)
        rejected += res.p_value < 0.05
        covered += res.ci_low <= 0.0 <= res.ci_high
    assert 0.02 <= rejected / n_sim <= 0.085
    assert 0.915 <= covered / n_sim <= 0.985


def test_a_quantile_forecast_hypothesis_runs_its_whole_lifecycle(tmp_path: Path) -> None:
    """Distribution forecasts through power, registration, evaluation and storage: on a
    GARCH world, filtered historical simulation beats the historical quantiles."""
    from researchkit import forecast_experiment, forecast_hypothesis, garch

    from quantlab.research.forecast_runner import load_forecast_result

    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    exp = forecast_experiment(
        ctx,
        ds,
        target="return_quantiles",
        forecast_type="quantile",
        horizon=1,
        benchmark="historical_quantiles",
        models=[{"name": "historical_quantiles"}, {"name": "fhs_ewma", "params": {"min_obs": 100}}],
        scheme={"min_train": 300, "refit_every": 50},
    )
    spec = forecast_hypothesis(
        ctx,
        ds,
        experiment=exp,
        model="fhs_ewma",
        score="quantile_score",
        minimum_effect=0.02,
        title="FHS quantiles beat historical quantiles",
        claim="Filtered historical simulation has a quantile score at least 2% lower than historical quantiles.",
    )
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(spec)
    assert registry.problems(spec) == []
    power = estimate_power(ctx, spec)
    assert power["minimum_detectable_effect"] > 0
    registry.register(hid, user_confirmed=True)
    ev = evaluate(ctx, hid)
    assert ev.metric == "forecast_skill"
    # Volatility is forecastable here, so the skill is positive and detected; its size
    # (about 1% on this world) is below the 2% claimed, and the verdict says so.
    assert ev.estimate > 0.0, ev.estimate
    assert ev.rejects
    assert ev.verdict.value == "not supported"
    assert any("below the minimum effect" in r for r in ev.reasons)
    stored = load_forecast_result(ctx, ev.trial_id)
    cal = stored.quantile_calibration["fhs_ewma"]
    assert 0.8 < cal["interval_coverage"] < 1.0
    assert stored.forecasts["fhs_ewma"].ndim == 3
