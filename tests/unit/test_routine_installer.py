# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""scripts/routine.sh, run against a fake launchctl and a temporary LaunchAgents folder."""

from __future__ import annotations

import os
import plistlib
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "routine.sh"

FAKE_LAUNCHCTL = """#!/bin/bash
echo "$*" >> "$LAUNCHCTL_CALLS"
case "$1" in
  print) [ -n "${LOADED:-}" ] && echo "state = not running" && echo "last exit code = 0" && exit 0; exit 113 ;;
  bootout) [ -n "${LOADED:-}" ] && exit 0; exit 3 ;;
esac
exit 0
"""


def routine(tmp_path: Path, *args: str, **env: str) -> tuple[int, str, list[str]]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "launchctl").write_text(FAKE_LAUNCHCTL)
    (bindir / "launchctl").chmod(0o755)
    calls = tmp_path / "launchctl.txt"
    home = tmp_path / "home"
    (home / "desk").mkdir(parents=True, exist_ok=True)
    full_env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "QUANTLAB_HOME": str(home),
        "QUANTLAB_LAUNCH_AGENTS": str(tmp_path / "agents"),
        "LAUNCHCTL_CALLS": str(calls),
        **env,
    }
    res = subprocess.run(
        [str(SCRIPT), *args], env=full_env, text=True, capture_output=True, timeout=60, check=False
    )
    lines = calls.read_text().splitlines() if calls.exists() else []
    return res.returncode, res.stdout + res.stderr, lines


def test_install_writes_a_launch_agent_and_loads_it(tmp_path: Path) -> None:
    (tmp_path / "home" / "desk").mkdir(parents=True)
    (tmp_path / "home" / "desk" / "questions-equities.txt").write_text("SPY volatility\n")
    code, out, calls = routine(
        tmp_path, "install", "equities", "--at", "06:30", "--refresh", "yahoo binance"
    )
    assert code == 0, out
    plist = tmp_path / "agents" / "com.quantlab.desk-equities.plist"
    spec = plistlib.loads(plist.read_bytes())
    assert spec["Label"] == "com.quantlab.desk-equities"
    assert spec["ProgramArguments"] == [str(REPO / "scripts" / "desk_daily.sh")]
    assert spec["EnvironmentVariables"] == {
        "QUANTLAB_HOME": str(tmp_path / "home"),
        "QUANTLAB_DESK_ROUTINE": "equities",
        "QUANTLAB_DESK_REFRESH": "yahoo binance",
    }
    assert spec["StartCalendarInterval"] == {"Hour": 6, "Minute": 30}
    assert spec["RunAtLoad"] is True  # after a shutdown, at login
    assert spec["StartInterval"] == 3600  # and hourly, until the day is done
    assert spec["StandardErrorPath"] == str(
        tmp_path / "home" / "logs" / "launchd-desk-equities.err"
    )
    uid = str(os.getuid())
    assert calls[-1] == f"bootstrap gui/{uid} {plist}"
    assert "installed routine 'equities'" in out


def test_the_defaults_reproduce_the_daily_routine(tmp_path: Path) -> None:
    code, out, _ = routine(tmp_path, "install", "daily")
    assert code == 0, out
    spec = plistlib.loads((tmp_path / "agents" / "com.quantlab.desk-daily.plist").read_bytes())
    assert spec["StartCalendarInterval"] == {"Hour": 7, "Minute": 0}
    assert spec["EnvironmentVariables"]["QUANTLAB_DESK_REFRESH"] == "binance"
    assert "no questions file" in out  # warned, still installed


def test_reinstalling_replaces_the_loaded_routine(tmp_path: Path) -> None:
    routine(tmp_path, "install", "daily")
    code, out, calls = routine(tmp_path, "install", "daily", "--at", "08:15", LOADED="1")
    assert code == 0, out
    uid = os.getuid()
    assert calls[-2:] == [
        f"bootout gui/{uid}/com.quantlab.desk-daily",
        f"bootstrap gui/{uid} {tmp_path / 'agents' / 'com.quantlab.desk-daily.plist'}",
    ]


def test_remove_list_status_and_run(tmp_path: Path) -> None:
    routine(tmp_path, "install", "daily")
    routine(tmp_path, "install", "equities", "--refresh", "yahoo")
    code, out, _ = routine(tmp_path, "list", LOADED="1")
    assert code == 0
    assert "daily" in out
    assert "equities" in out
    assert "07:00" in out
    code, out, _ = routine(tmp_path, "status", "daily", LOADED="1")
    assert code == 0
    assert "last exit code = 0" in out
    code, out, calls = routine(tmp_path, "run", "daily", LOADED="1")
    assert code == 0
    assert calls[-1] == f"kickstart gui/{os.getuid()}/com.quantlab.desk-daily"
    code, out, calls = routine(tmp_path, "remove", "equities", LOADED="1")
    assert code == 0
    assert not (tmp_path / "agents" / "com.quantlab.desk-equities.plist").exists()
    assert (tmp_path / "agents" / "com.quantlab.desk-daily.plist").exists()
    code, out, _ = routine(tmp_path, "status", "equities")
    assert code == 1
    assert "not installed" in out


def test_bad_input_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    for args in (
        ("install", "../x"),
        ("install", "Daily"),
        ("install", "daily", "--at", "25:00"),
        ("install", "daily", "--at", "7"),
        ("install", "daily", "--refresh", "binance; rm -rf /"),
        ("install", "daily", "--bogus"),
        ("frobnicate", "daily"),
        (),
    ):
        code, out, calls = routine(tmp_path, *args)
        assert code == 2, (args, out)
        assert calls == []
    assert not (tmp_path / "agents").exists() or not list((tmp_path / "agents").iterdir())
