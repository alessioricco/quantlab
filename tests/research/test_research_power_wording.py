# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""How a power estimate is worded when the effect of interest is below what the test can see.

"Likely inconclusive" is a statement about a true effect of the size claimed, not about
the test: a larger true effect would still be detected. On 2026-12-12 three forecast
hypotheses (H-2026-0003, -0012, -0014) were flagged "likely INCONCLUSIVE" and were then
clearly significant because their true effects were larger than the minimum detectable
one; the advance standard error was within 0.7 to 1.05 times the measured one. The
message was read as a prediction that the test would fail. These tests pin a wording
that names both sides.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from quantlab.entrypoints.cli import app
from quantlab.research.desk import Proposal

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "planted_hypothesis.yaml"


def _proposal(*, likely_inconclusive: bool) -> Proposal:
    return Proposal(
        hypothesis_id="H-2026-0001",
        family="desk-x",
        claim="a claim",
        dataset="syn_garch",
        instrument="A0001",
        horizon_bars=21,
        minimum_effect=0.01,
        minimum_detectable_effect=0.06,
        likely_inconclusive=likely_inconclusive,
        family_trials=0,
    )


def test_desk_proposal_says_a_larger_true_effect_would_still_be_detected() -> None:
    text = " ".join(_proposal(likely_inconclusive=True).text().split())
    assert "If the true improvement is about the size claimed" in text
    assert "likely to be inconclusive" in text
    assert "6.0% or more would likely be detected" in text
    assert "An inconclusive answer uses the simple benchmark" in text


def test_desk_proposal_without_the_warning_is_unchanged() -> None:
    text = _proposal(likely_inconclusive=False).text()
    assert "inconclusive" not in text


def test_cli_power_names_the_effect_that_would_be_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()

    def run(*args: str) -> str:
        res = runner.invoke(app, list(args))
        assert res.exit_code == 0, res.output
        return " ".join(res.output.split())

    run("data", "synth", "planted", "--seed", "11", "--params", '{"ic": 0.05}')
    spec = yaml.safe_load(EXAMPLE.read_text())
    spec["minimum_effect"] = 0.001  # far below what 1195 observations can detect
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(spec))
    hid = run("hypothesis", "draft", str(path)).split()[1]
    out = run("hypothesis", "power", hid)
    assert "if the true effect is about the minimum effect of interest" in out
    assert "the test is likely to be INCONCLUSIVE" in out
    assert "or more would likely be detected" in out


def test_cli_power_for_a_sharpe_difference_shows_the_correlation_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()

    def run(*args: str) -> str:
        res = runner.invoke(app, list(args))
        assert res.exit_code == 0, res.output
        return " ".join(res.output.split())

    run("data", "synth", "planted", "--seed", "11", "--params", '{"ic": 0.05}')
    spec = yaml.safe_load(EXAMPLE.read_text())
    assert spec.get("baseline") is not None
    spec.update(primary_metric="net_sharpe_difference", test="hac", minimum_effect=0.1)
    path = tmp_path / "sharpe_diff.yaml"
    path.write_text(yaml.safe_dump(spec))
    hid = run("hypothesis", "draft", str(path)).split()[1]
    out = run("hypothesis", "power", hid)
    assert "uncorrelated with the baseline's (the most cautious case)" in out
    for rho in ("0.5", "0.8", "0.9"):
        assert f"correlation {rho}:" in out
