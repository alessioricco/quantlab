# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Custom signals from the command line: register in the sandbox, then use in a spec."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from quantlab.entrypoints.cli import app
from quantlab.sandbox.runner import sandbox_status

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "signals" / "reversal5.py"


def test_register_and_backtest_a_custom_signal_from_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    runner = CliRunner()

    def run(*args: str, ok: bool = True) -> str:
        res = runner.invoke(app, list(args))
        assert (res.exit_code == 0) is ok, res.output
        return " ".join(res.output.split())

    assert "no custom signals registered" in run("signal", "list")
    if not sandbox_status().as_dict()["container_available"]:
        # Without a container the weaker level must be asked for explicitly.
        out = run("signal", "register", str(EXAMPLE), "--name", "reversal5", ok=False)
        assert "QUANTLAB_SANDBOX_ALLOW_REDUCED" in out
        monkeypatch.setenv("QUANTLAB_SANDBOX_ALLOW_REDUCED", "true")
    assert "isolation_level" in run("signal", "status")

    out = run("signal", "register", str(EXAMPLE), "--name", "reversal5")
    reference = next(word for word in out.split() if word.startswith("custom:"))
    assert "already registered" in run("signal", "register", str(EXAMPLE), "--name", "reversal5")
    assert reference in run("signal", "list")

    bad = tmp_path / "bad.py"
    bad.write_text("import os\n\ndef signal(view, params):\n    return os.listdir('/')\n")
    assert "os" in run("signal", "register", str(bad), "--name", "bad", ok=False)

    run("data", "synth", "iid", "--seed", "4", "--params", '{"n_days": 400, "n_assets": 8}')
    spec = {
        "dataset": "syn_iid",
        "period": {"start": "2000-01-01", "end": "2001-02-01"},
        "portfolio": {"rule": "long_short_quantile", "quantile": 0.25},
        "costs": {"commission_bps": 0.5, "half_spread_bps": 1.0},
    }
    custom, builtin = tmp_path / "custom.yaml", tmp_path / "builtin.yaml"
    custom.write_text(yaml.safe_dump({**spec, "signal": {"name": reference}}))
    builtin.write_text(
        yaml.safe_dump({**spec, "signal": {"name": "reversal", "params": {"lookback": 5}}})
    )
    a = run("backtest", str(custom), "--family", "custom-demo")
    b = run("backtest", str(builtin), "--family", "builtin-demo")

    def sharpe(text: str) -> str:
        words = text.split()
        return words[words.index("net_sharpe:") + 1]

    # The sandboxed signal reproduces the built-in one exactly.
    assert sharpe(a) == sharpe(b)
    missing = tmp_path / "missing.yaml"
    missing.write_text(yaml.safe_dump({**spec, "signal": {"name": "custom:" + "0" * 64}}))
    run("backtest", str(missing), "--family", "custom-demo", ok=False)
