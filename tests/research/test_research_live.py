# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Live forecasts (docs/adr/0010-live-forecasts.md): who may ask, what is recorded, what
is exposed, and that nothing here can look back."""

from __future__ import annotations

import inspect
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from researchkit import (
    forecast_experiment,
    forecast_hypothesis,
    garch,
    hypothesis,
    make_ctx,
    planted,
)

from quantlab.data.pit import AccessScope, load_panel
from quantlab.domain.errors import LifecycleError, LockboxViolation, SpecError
from quantlab.domain.timeutil import parse_utc
from quantlab.domain.verdicts import Verdict
from quantlab.research import live, lockbox
from quantlab.research.evaluate import evaluate, evaluate_holdout
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger
from quantlab.research.lookback import look_back


def _evaluated(ctx: Any, ds: str, **kw: Any) -> str:
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(forecast_hypothesis(ctx, ds, **kw))
    registry.register(hid, user_confirmed=True)
    evaluate(ctx, hid)
    return hid


def test_only_an_evaluated_forecast_hypothesis_may_forecast(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(forecast_hypothesis(ctx, ds))
    with pytest.raises(LifecycleError, match="exploration verdict"):
        live.live_forecast(ctx, hid, initiator="test")
    registry.register(hid, user_confirmed=True)
    with pytest.raises(LifecycleError, match="exploration verdict"):
        live.live_forecast(ctx, hid, initiator="test")
    sds = planted(ctx)
    sid = registry.draft(hypothesis(ctx, sds))
    with pytest.raises(LifecycleError, match="strategy hypothesis"):
        live.live_forecast(ctx, sid, initiator="test")
    # Refusals read no data and leave no record.
    assert live.list_live(ctx) == []


def test_live_forecast_is_recorded_exposes_the_holdout_and_is_not_a_trial(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    hid = _evaluated(ctx, ds)
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    # A sibling in the same family and dataset, and one in another family.
    sib = registry.draft(forecast_hypothesis(ctx, ds, title="sibling"))
    other = registry.draft(forecast_hypothesis(ctx, ds, family="elsewhere", title="other"))
    ledger = Ledger(ctx.conn)
    trials_before = ledger.list(limit=1000)
    count_before = ledger.family_trial_count("garch-vol", synthetic=True)

    fc = live.live_forecast(ctx, hid, initiator="test")

    # The forecast: made at the dataset's last observation, after the holdout start.
    last = parse_utc(ctx.store.card(ds).coverage["last"])
    assert parse_utc(fc.last_observation) == last
    assert last >= ctx.store.holdout_start(ds)
    assert (fc.model, fc.target, fc.horizon) == ("ewma", "realised_variance", 5)
    assert fc.exploration_verdict == registry.get(hid).verdict.value  # type: ignore[union-attr]
    assert fc.holdout_verdict is None
    bench = live.live_forecast(ctx, hid, initiator="test", model="random_walk")
    assert bench.model == "random_walk"
    with pytest.raises(SpecError, match="candidate 'ewma' or its benchmark"):
        live.live_forecast(ctx, hid, initiator="test", model="garch11")
    assert len(fc.forecasts) == 3  # the garch world has three instruments
    for f in fc.forecasts.values():
        assert f["variance"] > 0
        assert f["annualised_volatility"] == pytest.approx(
            np.sqrt(f["variance"] * 252 / 5), rel=0.05
        )
    # No score, loss or outcome anywhere in what comes back.
    text = str(fc.as_dict()).lower()
    for word in ("loss", "skill", "score", "realised_value", "outcome"):
        assert word not in text
    assert any("not investment advice" in n for n in fc.notes)

    # Recorded in the live ledger, not the trial ledger; trial counts unchanged.
    rows = live.list_live(ctx, hid)
    assert [r["status"] for r in rows] == ["finished", "finished"]  # the refusal left none
    assert rows[-1]["forecast"] == fc.forecasts
    assert ledger.list(limit=1000) == trials_before
    assert ledger.family_trial_count("garch-vol", synthetic=True) == count_before

    # Exposure marked once per hypothesis of the family on that dataset.
    def marks(h: str) -> int:
        return sum(e["event"] == live.EXPOSURE_EVENT for e in registry.events(h))

    assert (marks(hid), marks(sib), marks(other)) == (1, 1, 0)
    live.live_forecast(ctx, hid, initiator="test")
    assert (marks(hid), marks(sib)) == (1, 1)
    assert len(live.list_live(ctx, hid)) == 3
    reads = [e for e in lockbox.events(ctx) if e["event"] == "live_read"]
    assert len(reads) == 3
    assert live.exposure_note(ctx, hid) is not None
    assert live.exposure_note(ctx, other) is None

    # The live ledger is append-only.
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        ctx.conn.execute("DELETE FROM live_forecast")
    with pytest.raises(sqlite3.DatabaseError, match="cannot be modified"):
        ctx.conn.execute("UPDATE live_forecast SET forecast='{}'")


def test_a_later_holdout_check_states_the_exposure(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    hid = _evaluated(ctx, ds)
    assert HypothesisRegistry(ctx.conn, ctx.store).get(hid).verdict is Verdict.PROMISING
    live.live_forecast(ctx, hid, initiator="test")
    ho = evaluate_holdout(ctx, hid, user_confirmed=True)
    assert any("read for live forecasting" in r for r in ho.reasons)
    # After the holdout, a live forecast carries both verdicts.
    fc = live.live_forecast(ctx, hid, initiator="test")
    assert fc.holdout_verdict == ho.verdict.value


def test_quantile_forecast_gives_price_levels(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    exp = forecast_experiment(
        ctx,
        ds,
        target="return_quantiles",
        forecast_type="quantile",
        quantile_levels=[0.1, 0.5, 0.9],
        horizon=5,
        benchmark="historical_quantiles",
        models=[{"name": "historical_quantiles"}, {"name": "fhs_ewma", "params": {"min_obs": 100}}],
        scheme={"min_train": 300, "refit_every": 50},
    )
    hid = _evaluated(
        ctx,
        ds,
        experiment=exp,
        model="fhs_ewma",
        score="quantile_score",
        minimum_effect=0.005,
        title="FHS quantiles",
        claim="FHS has a quantile score at least 0.5% lower than historical quantiles.",
    )
    fc = live.live_forecast(ctx, hid, initiator="test")
    for f in fc.forecasts.values():
        q = [f["quantiles"][k] for k in ("0.1", "0.5", "0.9")]
        assert q[0] < q[1] < q[2]
        for k, v in f["quantiles"].items():
            assert f["price_quantiles"][k] == pytest.approx(f["last_close"] * (1 + v))


def test_failure_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    hid = _evaluated(ctx, ds)

    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("model fell over")

    monkeypatch.setattr(live, "forecast_at", boom)
    with pytest.raises(RuntimeError):
        live.live_forecast(ctx, hid, initiator="test")
    row = live.list_live(ctx, hid)[0]
    assert row["status"] == "failed"
    assert "model fell over" in row["error"]


def test_no_way_to_ask_about_a_past_date() -> None:
    """The only inputs are the hypothesis and who asks: the forecast is always made at the
    last observation, for what comes after it."""
    assert list(inspect.signature(live.live_forecast).parameters) == [
        "ctx",
        "hypothesis_id",
        "initiator",
        "model",
    ]


def test_live_scope_reads_one_dataset_while_open(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    scope = lockbox.LiveScope(ds)
    assert isinstance(scope, AccessScope)
    last = parse_utc(ctx.store.card(ds).coverage["last"])
    start = ctx.store.holdout_start(ds)
    load_panel(ctx.store, ds, start=start, end=last, scope=scope)  # holdout range: allowed
    with pytest.raises(LockboxViolation, match="not 'other'"):
        scope.authorise("other", start, last)
    scope.close()
    with pytest.raises(LockboxViolation, match="ended"):
        load_panel(ctx.store, ds, start=start, end=last, scope=scope)


def test_tool_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from quantlab.entrypoints.cli import app
    from quantlab.tools.core import build_registry

    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    hid = _evaluated(ctx, ds)
    reg = build_registry()
    assert reg.get("forecast_live").side_effect == "write-record"
    out = reg.call(ctx, "forecast_live", {"hypothesis_id": hid}, initiator="mcp:test")
    assert out["live_id"] == 1
    assert out["exploration_verdict"]
    assert "not investment advice" in out["disclaimer"].lower()
    draft = HypothesisRegistry(ctx.conn, ctx.store).draft(
        forecast_hypothesis(ctx, ds, title="a draft only")
    )
    refused = reg.call(ctx, "forecast_live", {"hypothesis_id": draft})
    assert "error" in refused
    assert len(live.list_live(ctx)) == 1  # the refusal left no record

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    res = CliRunner().invoke(app, ["hypothesis", "forecast", hid])
    assert res.exit_code == 0, res.output
    text = " ".join(res.output.split())
    assert "live forecast L2" in text
    assert "exploration verdict:" in text
    assert "annualised volatility" in text
    res = CliRunner().invoke(app, ["hypothesis", "forecast", draft])
    assert res.exit_code != 0


def test_cli_lines_for_each_target() -> None:
    from quantlab.entrypoints.cli import _live_line

    q = {
        "quantiles": {"0.05": -0.1, "0.5": 0.0, "0.95": 0.12},
        "price_quantiles": {"0.05": 90.0, "0.5": 100.0, "0.95": 112.0},
        "last_close": 100.0,
    }
    assert _live_line("return_quantiles", q) == (
        "median +0.00% (100); 90% range -10.00% to +12.00% (90 to 112); last close 100"
    )
    assert _live_line("direction", {"probability_up": 0.537}) == "probability of a rise 53.7%"
    assert _live_line("realised_variance", {"annualised_volatility": 0.4}) == (
        "annualised volatility 40.0%"
    )
    assert _live_line("return", {"expected_return": None}) == "expected return n/a"


def test_track_record_scores_matured_forecasts_once_each(tmp_path: Path) -> None:
    """Forecasts made as the data grows; outcomes checked against the closes; duplicates,
    overlap and pending forecasts handled."""
    import dataclasses

    import polars as pl

    from quantlab.data.synthetic import worlds
    from quantlab.research import desk

    ctx = make_ctx(tmp_path)
    world = worlds.garch_world(seed=3, n_days=2000, n_assets=1, dataset_id="syn_live")
    bars = world.tables["bars"].sort("event_time")
    times = bars["event_time"].to_list()

    def reveal(n: int) -> None:
        cut = times[n - 1]
        dataclasses.replace(world, tables={"bars": bars.filter(pl.col("event_time") <= cut)}).write(
            ctx.store
        )

    q = desk.DeskQuestion("q", "A0000", 30)  # 21 bars on this 252-day calendar
    reveal(1900)
    a1 = desk.ask(ctx, q, confirm=lambda p: True)
    desk.ask(ctx, q, confirm=lambda p: True)  # same data again: a duplicate
    reveal(1910)
    desk.ask(ctx, q, confirm=lambda p: True)  # overlaps the first
    reveal(1940)
    desk.ask(ctx, q, confirm=lambda p: True)  # 40 bars after the first: independent
    reveal(2000)
    desk.ask(ctx, q, confirm=lambda p: True)  # at the end: pending
    model = a1.model_used
    assert model is not None

    rec = live.track_record(ctx, a1.hypothesis_id)
    assert (rec["n_made"], rec["n_distinct"], rec["horizon"]) == (5, 4, 21)
    m = rec["models"][model]
    assert (m["n_matured"], m["n_pending"]) == (3, 1)
    assert m["next_maturity"] is not None
    matured = [f for f in m["forecasts"] if f["matured"]]
    assert [f["independent"] for f in matured] == [True, False, True]
    close = bars["close"].to_numpy()
    for f, n in zip(matured, (1900, 1910, 1940), strict=True):
        assert f["outcome"] == pytest.approx(close[n - 1 + 21] / close[n - 1] - 1.0, rel=1e-9)
        assert 0.0 < f["pit"] < 1.0
    s = m["summary"]
    assert (s["n"], s["n_independent"]) == (3, 2)
    assert set(s["intervals"]) >= {"0.8", "0.9"}
    # The digest's look-back: the newest matured forecast, in prices, and the tally.
    back = look_back(ctx, a1.hypothesis_id, "A0000", model)
    assert back.latest is not None
    assert back.latest.live_id == matured[-1]["live_id"]
    assert back.latest.outcome_price == pytest.approx(close[1940 - 1 + 21], rel=1e-9)
    assert back.latest.made_from == times[1939].date().isoformat()
    assert back.latest.outcome_on == times[1939 + 21].date().isoformat()
    assert back.latest.low is not None
    assert back.latest.high is not None
    assert back.latest.low < close[1939] < back.latest.high
    assert back.latest.inside == (back.latest.low <= back.latest.outcome_price <= back.latest.high)
    assert (back.n, back.n_inside) == (
        2,
        sum(f["inside"]["0.8"] for f in matured if f["independent"]),
    )
    assert any(e["event"] == "live_scored" for e in lockbox.events(ctx))
    # Nothing was counted as a trial by scoring.
    family = HypothesisRegistry(ctx.conn, ctx.store).get(a1.hypothesis_id).family
    assert Ledger(ctx.conn).family_trial_count(family, synthetic=True) == 1
    # A point forecast of returns has no track record (yet).
    from researchkit import forecast_experiment

    ret_spec = forecast_hypothesis(
        ctx,
        garch(ctx),
        family="returns",
        experiment=forecast_experiment(
            ctx,
            "syn_garch",
            target="return",
            horizon=1,
            benchmark="zero",
            models=[{"name": "zero"}, {"name": "ar1"}],
        ),
        model="ar1",
        score="mse",
    )
    rid = HypothesisRegistry(ctx.conn, ctx.store).draft(ret_spec)
    with pytest.raises(SpecError, match="quantile \\(range\\) and volatility forecasts"):
        live.track_record(ctx, rid)
    from researchkit import hypothesis, planted

    sid = HypothesisRegistry(ctx.conn, ctx.store).draft(hypothesis(ctx, planted(ctx)))
    with pytest.raises(SpecError, match="strategy hypothesis"):
        live.track_record(ctx, sid)


def test_look_back_before_any_outcome_says_when_the_first_is_due(tmp_path: Path) -> None:
    from quantlab.data.synthetic import worlds
    from quantlab.research import desk

    ctx = make_ctx(tmp_path)
    worlds.garch_world(seed=3, n_days=2000, n_assets=1, dataset_id="syn_live").write(ctx.store)
    a = desk.ask(ctx, desk.DeskQuestion("q", "A0000", 30), confirm=lambda p: True)
    assert a.model_used is not None
    back = look_back(ctx, a.hypothesis_id, "A0000", a.model_used)
    assert back.latest is None
    assert back.first_due is not None
    assert back.n == 0


def test_volatility_track_record_scores_matured_forecasts_against_the_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The desk's volatility question, forecast as the data grows: each matured forecast
    is compared with the realised variance and return computed from the closes."""
    import dataclasses
    import math

    import polars as pl

    from quantlab.data.synthetic import worlds
    from quantlab.research import desk

    ctx = make_ctx(tmp_path)
    world = worlds.garch_world(seed=3, n_days=2000, n_assets=1, dataset_id="syn_vol")
    bars = world.tables["bars"].sort("event_time")
    times = bars["event_time"].to_list()

    def reveal(n: int) -> None:
        cut = times[n - 1]
        dataclasses.replace(world, tables={"bars": bars.filter(pl.col("event_time") <= cut)}).write(
            ctx.store
        )

    q = desk.DeskQuestion("q", "A0000", 30, kind="volatility")  # 21 bars
    reveal(1900)
    a1 = desk.ask(ctx, q, confirm=lambda p: True)
    desk.ask(ctx, q, confirm=lambda p: True)  # a duplicate
    reveal(1910)
    desk.ask(ctx, q, confirm=lambda p: True)  # overlaps the first
    reveal(1940)
    desk.ask(ctx, q, confirm=lambda p: True)  # independent
    reveal(2000)
    desk.ask(ctx, q, confirm=lambda p: True)  # pending
    model = a1.model_used
    assert model is not None

    rec = live.track_record(ctx, a1.hypothesis_id)
    assert rec["kind"] == "volatility"
    assert (rec["n_made"], rec["n_distinct"], rec["horizon"]) == (5, 4, 21)
    m = rec["models"][model]
    assert (m["n_matured"], m["n_pending"]) == (3, 1)
    matured = [f for f in m["forecasts"] if f["matured"]]
    assert [f["independent"] for f in matured] == [True, False, True]
    close = bars["close"].to_numpy()
    for f, n in zip(matured, (1900, 1910, 1940), strict=True):
        rets = [close[n - 1 + j] / close[n - 2 + j] - 1.0 for j in range(1, 22)]
        assert f["realised_variance"] == pytest.approx(sum(r * r for r in rets), rel=1e-9)
        assert f["outcome"] == pytest.approx(close[n - 1 + 21] / close[n - 1] - 1.0, rel=1e-9)
        assert f["realised_volatility"] == pytest.approx(
            math.sqrt(f["realised_variance"] * 252 / 21), rel=1e-9
        )
        assert f["forecast_volatility"] > 0
        assert f["variance_ratio"] == pytest.approx(
            f["realised_variance"] / (f["forecast_volatility"] ** 2 * 21 / 252), rel=1e-9
        )
        assert set(f["inside"]) == {"0.683", "0.9"}
    s = m["summary"]
    assert (s["n"], s["n_independent"]) == (3, 2)
    assert s["variance_ratio"] > 0
    assert set(s["intervals"]) == {"0.683", "0.9"}
    assert "coverage_independent" in s["intervals"]["0.9"]
    back = look_back(ctx, a1.hypothesis_id, "A0000", model)
    assert back.latest is not None
    assert back.latest.realised_volatility == matured[-1]["realised_volatility"]
    assert back.latest.forecast_volatility == matured[-1]["forecast_volatility"]
    assert back.latest.outcome_on == times[1939 + 21].date().isoformat()

    # The command line reads the same record.
    from typer.testing import CliRunner

    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    res = CliRunner().invoke(app, ["hypothesis", "track-record", a1.hypothesis_id])
    assert res.exit_code == 0, res.output
    text = " ".join(res.output.split())
    assert "3 matured (2 independent), 1 pending" in text
    assert "realised variance / forecast variance:" in text
    assert "inside one standard deviation:" in text
    assert "inside the 90% range:" in text
    assert "forecast volatility" in text
    assert "realised" in text
    assert "Fewer than 30 independent outcomes" in text
