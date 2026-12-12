# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The whole lifecycle from the command line with spec files, no language model (M4)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from quantlab.entrypoints.cli import app

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "planted_hypothesis.yaml"


def test_lifecycle_from_the_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()

    def run(*args: str, ok: bool = True) -> str:
        res = runner.invoke(app, list(args))
        assert (res.exit_code == 0) is ok, res.output
        return " ".join(res.output.split())

    out = run("data", "synth", "planted", "--seed", "11", "--params", '{"ic": 0.05}')
    assert "syn_planted" in out
    assert "syn_planted" in run("data", "list")
    assert "**Synthetic:** yes" in run("data", "card", "syn_planted")
    assert "unknown world" in run("data", "synth", "nope", "--seed", "1", ok=False)

    assert "valid" in run("hypothesis", "validate", str(EXAMPLE))
    hid = run("hypothesis", "draft", str(EXAMPLE)).split()[1]
    assert hid.startswith("H-")
    assert "minimum detectable effect" in run("hypothesis", "power", hid)
    # Nothing can be evaluated before registration, and registration needs a yes.
    assert "only a registered hypothesis" in run("hypothesis", "evaluate", hid, ok=False)
    res = runner.invoke(app, ["hypothesis", "register", hid], input="n\n")
    assert res.exit_code == 1
    run("hypothesis", "register", hid, "--yes")

    variant = yaml.safe_load(EXAMPLE.read_text())["experiment"]
    variant["portfolio"] = {"rule": "rank_weighted"}
    vpath = tmp_path / "variant.yaml"
    vpath.write_text(yaml.safe_dump(variant))
    assert "1 distinct trials" in run("hypothesis", "variant", hid, str(vpath))

    out = run("hypothesis", "evaluate", hid)
    assert "verdict: promising" in out
    assert "over 2 trials" in out  # the registered experiment and one variant
    res = runner.invoke(app, ["hypothesis", "holdout", hid], input="n\n")
    assert res.exit_code == 1  # declined: the holdout stays unspent
    assert "verdict: supported" in run("hypothesis", "holdout", hid, "--yes")
    assert "already been spent" in run("hypothesis", "holdout", hid, "--yes", ok=False)

    report = tmp_path / "report.md"
    run("hypothesis", "report", hid, "--out", str(report))
    assert "## 9. Reproduction" in report.read_text()
    assert "supported" in run("hypothesis", "list")
    assert "holdout" in run("trials")
    status = run("status")
    assert "holdout starts" in status
    # The status table follows the ledger's counting rule: synthetic data is not listed,
    # and baseline or robustness runs would not be counted.
    assert "planted-signal" not in status

    # Ad hoc backtests are recorded too, and a peek at the holdout is refused.
    assert "family 'adhoc-test' now has 1 distinct trials" in run(
        "backtest", str(vpath), "--family", "adhoc-test"
    )
    variant["period"]["end"] = "2030-01-01"
    vpath.write_text(yaml.safe_dump(variant))
    assert "holdout range" in run("backtest", str(vpath), "--family", "adhoc-test", ok=False)
    assert "failed" in run("trials", "--family", "adhoc-test")


def test_forecast_and_simulation_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()

    def run(*args: str, ok: bool = True) -> str:
        res = runner.invoke(app, list(args))
        assert (res.exit_code == 0) is ok, res.output
        return " ".join(res.output.split())

    run("data", "synth", "garch", "--seed", "3", "--params", '{"n_days": 900, "n_assets": 2}')
    assert "garch11" in run("models")
    spec = {
        "dataset": "syn_garch",
        "period": {"start": "2000-01-01", "end": "2002-09-01"},
        "target": "realised_variance",
        "horizon": 5,
        "benchmark": "random_walk",
        "models": [{"name": "random_walk"}, {"name": "ewma"}],
        "scheme": {"min_train": 300, "refit_every": 50},
    }
    fpath = tmp_path / "forecast.yaml"
    fpath.write_text(yaml.safe_dump(spec))
    out = run("forecast", str(fpath), "--family", "vol")
    assert "benchmark random_walk" in out
    assert "family 'vol' now has 1 distinct trials" in out
    assert "existing run returned" in run("forecast", str(fpath), "--family", "vol")
    spec["benchmark"] = "nope"
    fpath.write_text(yaml.safe_dump(spec))
    run("forecast", str(fpath), "--family", "vol", ok=False)

    out = run(
        "simulate",
        "overfit",
        "--trials",
        "20",
        "--obs",
        "500",
        "--observed-sharpe",
        "0.5",
        "--paths",
        "300",
    )
    assert "analytical_expected_max" in out
    assert "p_value" in out
    run("simulate", "overfit", "--trials", "0", "--obs", "500", ok=False)

    run(
        "data",
        "synth",
        "planted",
        "--seed",
        "11",
        "--params",
        '{"ic": 0.05, "n_days": 600, "n_assets": 20}',
    )
    bt = {
        "dataset": "syn_planted",
        "period": {"start": "2000-01-01", "end": "2001-10-01"},
        "signal": {"name": "feature", "params": {"name": "signal"}},
        "portfolio": {"rule": "long_short_quantile"},
        "costs": {"commission_bps": 0.5, "half_spread_bps": 1.0},
    }
    bpath = tmp_path / "bt.yaml"
    bpath.write_text(yaml.safe_dump(bt))
    out = run(
        "simulate", "bootstrap", str(bpath), "--family", "boot", "--paths", "20", "--seed", "1"
    )
    assert "underlying run T" in out
    assert "20 bootstrap histories" in out
    assert "boot" in run("trials", "--family", "boot")  # the look was recorded


def test_bad_input_gives_a_clear_error_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()

    def fails(*args: str) -> str:
        res = runner.invoke(app, list(args))
        assert res.exit_code == 1, res.output
        assert res.exception is None or isinstance(res.exception, SystemExit), res.exception
        return " ".join(res.output.split())

    assert "not valid JSON" in fails(
        "data", "synth", "planted", "--seed", "1", "--params", "{ic:1}"
    )
    assert "JSON object" in fails("data", "synth", "planted", "--seed", "1", "--params", "[1]")
    assert "invalid parameters" in fails(
        "data", "synth", "planted", "--seed", "1", "--params", '{"nope": 1}'
    )
    # A drafted hypothesis whose dataset does not exist yet.
    res = runner.invoke(app, ["hypothesis", "draft", str(EXAMPLE)])
    assert res.exit_code == 0, res.output
    assert "unknown dataset 'syn_planted'" in fails("hypothesis", "power", "H-2026-0001")
    assert "no hypothesis" in fails("hypothesis", "power", "H-2026-0099")


def test_models_list_shows_baselines_and_tunable_hyperparameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    res = CliRunner().invoke(app, ["models"])
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "zero [baseline]" in out
    assert "gbm [model]" in out
    assert "tunable inside training windows: weekly, monthly" in out


def test_a_draft_can_be_revised_and_a_registered_one_cannot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()
    assert runner.invoke(app, ["data", "synth", "planted", "--seed", "11"]).exit_code == 0
    assert runner.invoke(app, ["hypothesis", "draft", str(EXAMPLE)]).exit_code == 0
    revised = tmp_path / "revised.yaml"
    revised.write_text(EXAMPLE.read_text().replace("minimum_effect: 0.05", "minimum_effect: 0.04"))
    res = runner.invoke(app, ["hypothesis", "revise", "H-2026-0001", str(revised)])
    assert res.exit_code == 0, res.output
    assert "revised H-2026-0001" in res.output
    from quantlab.config import Settings
    from quantlab.research.context import ResearchContext
    from quantlab.research.hypotheses import HypothesisRegistry

    ctx = ResearchContext.open(Settings(home=tmp_path / "home"))
    reg = HypothesisRegistry(ctx.conn, ctx.store)
    assert reg.get("H-2026-0001").spec.minimum_effect == 0.04
    assert any(e["event"] == "draft_revised" for e in reg.events("H-2026-0001"))
    assert runner.invoke(app, ["hypothesis", "register", "H-2026-0001", "--yes"]).exit_code == 0
    refused = runner.invoke(app, ["hypothesis", "revise", "H-2026-0001", str(revised)])
    assert refused.exit_code == 1
    assert "only drafts can be revised" in " ".join(refused.output.split())
