# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""scripts/desk_daily.sh, run against a fake quantlab that records its calls."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "desk_daily.sh"

FAKE = """#!/bin/bash
echo "$*" >> "$CALLS"
if IFS= read -r line; then echo "STDIN:$line" >> "$CALLS"; fi
case "$*" in *broken*) exit 1 ;; esac
exit 0
"""


def run(
    tmp_path: Path, questions: str | None, refresh: str = "binance"
) -> tuple[int, list[str], str]:
    home = tmp_path / "home"
    (home / "desk").mkdir(parents=True, exist_ok=True)
    if questions is not None:
        (home / "desk" / "questions.txt").write_text(questions)
    fake = tmp_path / "quantlab"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    calls = tmp_path / "calls.txt"
    env = {
        **os.environ,
        "QUANTLAB_HOME": str(home),
        "QUANTLAB_BIN": str(fake),
        "QUANTLAB_DESK_REFRESH": refresh,
        "CALLS": str(calls),
    }
    res = subprocess.run([str(SCRIPT)], env=env, input="y\n", text=True, timeout=60, check=False)
    log = "".join(p.read_text() for p in sorted((home / "logs").glob("desk-daily-*.log")))
    lines = calls.read_text().splitlines() if calls.exists() else []
    return res.returncode, lines, log


def test_refreshes_then_asks_each_question_without_input(tmp_path: Path) -> None:
    code, calls, log = run(
        tmp_path, "# standing questions\nBTC above 100k in 30 days?\n\nSPY volatility next week"
    )
    assert code == 0, log
    assert calls == [
        "data binance",
        "ask BTC above 100k in 30 days? --no-model",
        "ask SPY volatility next week --no-model",
    ]  # no STDIN lines: nothing can answer a registration prompt
    assert "== done (status 0)" in log


def test_failures_are_logged_and_reported(tmp_path: Path) -> None:
    code, calls, log = run(tmp_path, "a broken question in 3 days\n", refresh="binance yahoo")
    assert code == 1
    assert calls[:2] == ["data binance", "data yahoo"]
    assert "a new hypothesis needs your yes" in log
    code, calls, log = run(tmp_path / "none", None)
    assert code == 1
    assert "no questions file" in log


def test_a_refresh_entry_can_name_its_dataset(tmp_path: Path) -> None:
    code, calls, log = run(
        tmp_path, "q in 1 day\n", refresh="binance yahoo yahoo:yahoo_crypto_daily"
    )
    assert code == 0, log
    assert calls[:3] == [
        "data binance",
        "data yahoo",
        "data yahoo --dataset-id yahoo_crypto_daily",
    ]
