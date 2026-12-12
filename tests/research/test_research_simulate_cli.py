# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""``quantlab simulate scenario | sweep | montecarlo | family-overfit`` from spec files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import typer
import yaml
from researchkit import experiment, make_ctx, planted
from toydata import make_bars, make_card
from typer.testing import CliRunner

from quantlab.domain.simulation import ScenarioSpec
from quantlab.domain.specs import BacktestSpec
from quantlab.entrypoints import simulate_cli
from quantlab.research.context import ResearchContext
from quantlab.research.ledger import Ledger

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def build_app() -> typer.Typer:
    """A stand-in for the real CLI: a root app with a ``simulate`` group that already
    has a command, to which the new commands are added."""
    app = typer.Typer(no_args_is_help=True)
    sim_app = typer.Typer(no_args_is_help=True)
    app.add_typer(sim_app, name="simulate")

    @sim_app.command("overfit")
    def overfit() -> None:
        typer.echo("existing command")

    simulate_cli.register(sim_app)
    return app


class Cli:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("COLUMNS", "200")
        self.ctx: ResearchContext = make_ctx(tmp_path)  # the same home the commands open
        self.app = build_app()
        self.runner = CliRunner()
        self.tmp = tmp_path

    def run(self, *args: str, ok: bool = True) -> str:
        res = self.runner.invoke(self.app, ["simulate", *args])
        assert (res.exit_code == 0) is ok, res.output
        return " ".join(res.output.split())

    def write(self, name: str, doc: dict[str, Any]) -> str:
        path = self.tmp / name
        path.write_text(yaml.safe_dump(doc))
        return str(path)


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cli:
    return Cli(tmp_path, monkeypatch)


def spec_doc(cli: Cli, **kw: Any) -> dict[str, Any]:
    ds = "syn_planted"
    if ds not in cli.ctx.store.list_datasets():
        planted(cli.ctx, ic=0.08, n_days=320, n_assets=8)
    return experiment(cli.ctx, ds, **kw).model_dump(mode="json", exclude={"snapshot"})


def test_commands_are_added_to_the_existing_group(cli: Cli) -> None:
    out = cli.run("--help")
    for name in ("overfit", "scenario", "sweep", "montecarlo", "family-overfit"):
        assert name in out
    assert "existing command" in cli.run("overfit")


def test_scenario_sweep_and_montecarlo_share_one_recorded_look(cli: Cli) -> None:
    ledger = Ledger(cli.ctx.conn)
    spec = cli.write("bt.yaml", spec_doc(cli))
    scenario = cli.write(
        "scenario.yaml",
        {
            "name": "cost-and-vol",
            "shocks": [
                {"kind": "volatility", "multiplier": 2.0, "window": {"start": 20, "end": 120}},
                {"kind": "cost", "multiplier": 4.0},
            ],
        },
    )

    out = cli.run("scenario", spec, scenario, "--family", "cli-sim")
    (row,) = ledger.list(family="cli-sim")
    run_id = f"T{row['trial_id']:06d}"
    assert f"underlying run {run_id} (recorded as a new trial)" in out
    assert "family 'cli-sim' now has 1 distinct trials" in out
    assert "scenario 'cost-and-vol'" in out
    for word in ("net_sharpe", "cost_total_ann", "before", "after", "change"):
        assert word in out
    assert "stored: simulation-scenario-" in out
    assert "reactions to them are not modelled" in out

    out = cli.run(
        "sweep",
        spec,
        "--family",
        "cli-sim",
        "--cost-multiples",
        "0,1,50,400",
        "--capitals",
        "1e6,1e7",
    )
    assert f"underlying run {run_id} (existing run reused, no new trial)" in out
    assert "cost and capacity sweep" in out
    assert out.count("net return reaches zero at about") == 2  # one per capital level
    assert "capital has no effect" in out
    assert "no Monte Carlo error applies" in out

    out = cli.run(
        "montecarlo",
        spec,
        "--family",
        "cli-sim",
        "--process",
        "student_t",
        "--horizon",
        "60",
        "--paths",
        "200",
        "--seed",
        "2",
    )
    assert f"underlying run {run_id} (existing run reused, no new trial)" in out
    assert "fitted student_t to" in out
    assert "df=" in out
    assert "200 paths of 60 bars, seed 2" in out
    for word in ("terminal_return", "max_drawdown", "max_time_under_water", "MC s.e."):
        assert word in out
    assert "Monte Carlo standard error (simulation noise only)" in out
    assert "only as good as that model" in out
    assert "stored: simulation-montecarlo-" in out
    assert "garch11" in cli.run("montecarlo", "--help")

    # Three simulations, one look.
    assert len(ledger.list(family="cli-sim")) == 1
    assert ledger.family_trial_count("cli-sim", synthetic=True) == 1
    assert len(list((cli.ctx.artefacts / run_id).glob("simulation-*.json"))) == 3

    # A second spec, then the family's own null from the stored results.
    other = cli.write("bt2.yaml", spec_doc(cli, portfolio={"rule": "rank_weighted"}))
    cli.run("sweep", other, "--family", "cli-sim", "--cost-multiples", "0,1")
    out = cli.run("family-overfit", "--family", "cli-sim", "--synthetic", "--paths", "200")
    assert "family 'cli-sim': 2 counted trials, 2 finished, 2 used" in out
    assert "no new trial recorded" in out
    assert "placing run T" in out
    assert "max_sharpe" in out
    assert "p_value" in out
    assert "p_value_mcse" in out
    assert "2 of the family's 2 counted trials" in out
    assert len(ledger.list(family="cli-sim")) == 2

    out = cli.run(
        "family-overfit", "--family", "cli-sim", "--synthetic", "--paths", "100", "--trial",
        str(row["trial_id"]), "--method", "sign_flip",
    )  # fmt: skip
    assert f"placing run {run_id}" in out


def test_dataset_caveats_are_printed(cli: Cli) -> None:
    rng = np.random.default_rng(5)
    closes: dict[str, list[float | None]] = {
        name: [float(v) for v in 50.0 * np.cumprod(1.0 + 0.01 * rng.standard_normal(260))]
        for name in ("A", "B", "C", "D")
    }
    card = make_card("real", synthetic=False, known_issues=["toy vendor: no delistings"])
    cli.ctx.store.write_snapshot(card, {"bars": make_bars(closes)}, adapter="t")
    doc = experiment(
        cli.ctx, "real", signal={"name": "reversal", "params": {"lookback": 2}}
    ).model_dump(mode="json", exclude={"snapshot"})
    spec = cli.write("real.yaml", doc)

    out = cli.run("sweep", spec, "--family", "real-cli", "--cost-multiples", "0,1")
    assert "caveat (real): toy vendor: no delistings" in out
    out = cli.run("montecarlo", spec, "--family", "real-cli", "--process", "iid_normal",
                  "--horizon", "20", "--paths", "50")  # fmt: skip
    assert "caveat (real): toy vendor: no delistings" in out
    out = cli.run("family-overfit", "--family", "real-cli", "--paths", "50")
    assert "caveat (real): toy vendor: no delistings" in out
    ledger = Ledger(cli.ctx.conn)
    assert ledger.family_trial_count("real-cli", synthetic=False) == 1
    assert ledger.list(family="real-cli")[0]["synthetic"] == 0


def test_refusals_exit_non_zero_and_the_holdout_stays_closed(cli: Cli) -> None:
    ledger = Ledger(cli.ctx.conn)
    good = spec_doc(cli)
    spec = cli.write("bt.yaml", good)
    scenario = cli.write("s.yaml", {"name": "c", "shocks": [{"kind": "cost", "multiplier": 2}]})

    beyond = cli.write(
        "beyond.yaml", {**good, "period": {"start": "2000-01-01", "end": "2030-01-01"}}
    )
    for args in (
        ("scenario", beyond, scenario),
        ("sweep", beyond),
        ("montecarlo", beyond, "--paths", "10"),
    ):
        assert "holdout" in cli.run(*args, "--family", "peek", ok=False)
    assert [r["status"] for r in ledger.list(family="peek")] == ["failed"] * 3

    # Bad input is refused before anything is recorded.
    cli.run("scenario", spec, scenario, ok=False)  # --family is required
    cli.run("sweep", spec, "--family", "x", "--cost-multiples", "2,1", ok=False)
    cli.run("sweep", spec, "--family", "x", "--cost-multiples", "a,b", ok=False)
    cli.run("montecarlo", spec, "--family", "x", "--process", "levy", ok=False)
    cli.run("montecarlo", spec, "--family", "x", "--paths", "1", ok=False)
    cli.run(
        "scenario", spec, cli.write("empty.yaml", {"name": "nothing"}), "--family", "x", ok=False
    )
    cli.run("scenario", spec, str(cli.tmp / "missing.yaml"), "--family", "x", ok=False)
    cli.run("family-overfit", "--family", "x", "--method", "magic", ok=False)
    assert "no finished real-data" in cli.run("family-overfit", "--family", "x", ok=False)
    assert ledger.list(family="x") == []


def test_the_example_scenario_is_valid_for_the_example_spec() -> None:
    scenario = ScenarioSpec.model_validate(
        yaml.safe_load((EXAMPLES / "scenario_vol_shock.yaml").read_text())
    )
    assert scenario.name == "vol-shock-x2"
    assert [s.kind for s in scenario.shocks] == ["volatility", "cost"]
    spec = BacktestSpec.model_validate(
        yaml.safe_load((EXAMPLES / "planted_variant.yaml").read_text())
    )
    window = scenario.shocks[0].window  # type: ignore[union-attr]
    assert window is not None
    assert spec.period.start <= window.start <= window.end <= spec.period.end  # type: ignore[operator]
