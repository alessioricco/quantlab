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

    # Ad hoc backtests are recorded too, and a peek at the holdout is refused.
    assert "family 'adhoc-test' now has 1 distinct trials" in run(
        "backtest", str(vpath), "--family", "adhoc-test"
    )
    variant["period"]["end"] = "2030-01-01"
    vpath.write_text(yaml.safe_dump(variant))
    assert "holdout range" in run("backtest", str(vpath), "--family", "adhoc-test", ok=False)
    assert "failed" in run("trials", "--family", "adhoc-test")
