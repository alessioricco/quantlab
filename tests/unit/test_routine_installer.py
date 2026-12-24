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
        "QUANTLAB_ROUTINE_BACKEND": "launchd",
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
        tmp_path,
        "install",
        "equities",
        "--at",
        "06:30",
        "--refresh",
        "fdata:yahoo_index_daily fdata:binance_spot_1d",
    )
    assert code == 0, out
    plist = tmp_path / "agents" / "com.quantlab.desk-equities.plist"
    spec = plistlib.loads(plist.read_bytes())
    assert spec["WorkingDirectory"] == str(REPO)  # so the repository's .env is read
    assert spec["Label"] == "com.quantlab.desk-equities"
    assert spec["ProgramArguments"] == [str(REPO / "scripts" / "desk_daily.sh")]
    assert spec["EnvironmentVariables"] == {
        "QUANTLAB_HOME": str(tmp_path / "home"),
        "QUANTLAB_DESK_ROUTINE": "equities",
        "QUANTLAB_DESK_REFRESH": "fdata:yahoo_index_daily fdata:binance_spot_1d",
        "QUANTLAB_DESK_NOT_BEFORE": "06:30",  # hourly starts never do the work early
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
    assert spec["EnvironmentVariables"]["QUANTLAB_DESK_REFRESH"] == "fdata:binance_spot_1d"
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
    routine(tmp_path, "install", "equities", "--refresh", "fdata:yahoo_index_daily")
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


# ------------------------------------------------------------------------------ systemd

FAKE_SYSTEMCTL = """#!/bin/bash
echo "$*" >> "$SYSTEMCTL_CALLS"
case "$*" in
  *is-active*) [ -n "${LOADED:-}" ] && echo active && exit 0; echo inactive; exit 3 ;;
  *status*) echo "quantlab-desk status"; exit 0 ;;
esac
exit 0
"""


def systemd(tmp_path: Path, *args: str, **env: str) -> tuple[int, str, list[str]]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "systemctl").write_text(FAKE_SYSTEMCTL)
    (bindir / "systemctl").chmod(0o755)
    calls = tmp_path / "systemctl.txt"
    home = tmp_path / "home"
    (home / "desk").mkdir(parents=True, exist_ok=True)
    full_env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "QUANTLAB_HOME": str(home),
        "QUANTLAB_SYSTEMD_USER_DIR": str(tmp_path / "units"),
        "QUANTLAB_ROUTINE_BACKEND": "systemd",
        "SYSTEMCTL_CALLS": str(calls),
        **env,
    }
    res = subprocess.run(
        [str(SCRIPT), *args], env=full_env, text=True, capture_output=True, timeout=60, check=False
    )
    lines = calls.read_text().splitlines() if calls.exists() else []
    return res.returncode, res.stdout + res.stderr, lines


def test_systemd_install_writes_a_service_and_an_hourly_persistent_timer(tmp_path: Path) -> None:
    code, out, calls = systemd(
        tmp_path,
        "install",
        "daily",
        "--at",
        "07:05",
        "--refresh",
        "fdata:binance_spot_1d fdata:yahoo_index_daily",
    )
    assert code == 0, out
    service = (tmp_path / "units" / "quantlab-desk-daily.service").read_text()
    timer = (tmp_path / "units" / "quantlab-desk-daily.timer").read_text()
    assert "Type=oneshot" in service
    assert f'ExecStart="{REPO / "scripts" / "desk_daily.sh"}"' in service
    assert f'Environment="QUANTLAB_HOME={tmp_path / "home"}"' in service
    assert 'Environment="QUANTLAB_DESK_ROUTINE=daily"' in service
    assert (
        'Environment="QUANTLAB_DESK_REFRESH=fdata:binance_spot_1d fdata:yahoo_index_daily"'
        in service
    )
    assert 'Environment="QUANTLAB_DESK_NOT_BEFORE=07:05"' in service
    assert f"WorkingDirectory={REPO}\n" in service  # so the repository's .env is read
    # Every hour at :05; the script does nothing before 07:05 or once the day is done.
    # Persistent: a start missed while the machine was off happens at the next boot.
    assert "OnCalendar=*-*-* *:05:00" in timer
    assert "Persistent=true" in timer
    assert "WantedBy=timers.target" in timer
    assert calls == ["--user daemon-reload", "--user enable --now quantlab-desk-daily.timer"]
    assert "installed routine 'daily'" in out


def test_systemd_list_status_run_and_remove(tmp_path: Path) -> None:
    systemd(tmp_path, "install", "daily")
    code, out, _ = systemd(tmp_path, "list", LOADED="1")
    assert code == 0
    assert "daily" in out
    assert "07:00" in out
    assert "active" in out
    code, out, _ = systemd(tmp_path, "status", "daily")
    assert code == 0
    assert "quantlab-desk status" in out
    code, _, calls = systemd(tmp_path, "run", "daily")
    assert code == 0
    assert calls[-1] == "--user start --no-block quantlab-desk-daily.service"
    code, out, calls = systemd(tmp_path, "remove", "daily")
    assert code == 0
    assert calls[-2:] == ["--user disable --now quantlab-desk-daily.timer", "--user daemon-reload"]
    assert not list((tmp_path / "units").iterdir())


def test_unit_values_that_systemd_would_misread_are_refused(tmp_path: Path) -> None:
    code, out, calls = systemd(tmp_path, "install", "daily", QUANTLAB_HOME=str(tmp_path / "a%b"))
    assert code == 2, out
    assert calls == []
