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
    tmp_path: Path,
    questions: str | None,
    refresh: str = "binance",
    extra_env: dict[str, str] | None = None,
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
        **(extra_env or {}),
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


def test_a_day_already_done_is_skipped_so_extra_starts_are_harmless(tmp_path: Path) -> None:
    code, calls, _ = run(tmp_path, "q in 1 day\n")
    assert code == 0
    assert len(calls) == 2
    markers = list((tmp_path / "home" / "logs").glob("desk-daily-*.done"))
    assert len(markers) == 1
    # A second start the same UTC day (login, hourly retry) does nothing.
    code, calls, log = run(tmp_path, "q in 1 day\n")
    assert code == 0
    assert len(calls) == 2
    assert "already done today" in log
    # Forcing it runs again.
    code, calls, _ = run(tmp_path, "q in 1 day\n", extra_env={"QUANTLAB_DESK_FORCE": "1"})
    assert code == 0
    assert len(calls) == 4


def test_a_failed_refresh_leaves_the_day_open_for_a_retry(tmp_path: Path) -> None:
    code, calls, _ = run(tmp_path, "q in 1 day\n", refresh="broken")
    assert code == 1
    assert not list((tmp_path / "home" / "logs").glob("*.done"))
    code, calls, _ = run(tmp_path, "q in 1 day\n")
    assert code == 0
    assert calls[-2:] == ["data binance", "ask q in 1 day --no-model"]


def test_a_question_that_needs_a_yes_does_not_cause_hourly_repeats(tmp_path: Path) -> None:
    # The data was fresh, so retrying cannot help: the day is done, the exit still 1.
    code, _, _log = run(tmp_path, "a broken question\n")
    assert code == 1
    assert list((tmp_path / "home" / "logs").glob("*.done"))


def test_the_launchd_template_also_starts_at_login_and_retries_hourly() -> None:
    import plistlib

    plist = SCRIPT.parent / "launchd" / "com.quantlab.desk-daily.plist"
    spec = plistlib.loads(plist.read_bytes())
    assert spec["RunAtLoad"] is True
    assert spec["StartInterval"] == 3600
    assert spec["StartCalendarInterval"] == {"Hour": 7, "Minute": 0}
    assert spec["ProgramArguments"] == ["__REPO__/scripts/desk_daily.sh"]
