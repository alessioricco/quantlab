# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""scripts/mcp_service.sh (the MCP server as a systemd user service) and scripts/ql (run
quantlab on the operative server), against fake systemctl and ssh."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

FAKE = """#!/bin/bash
printf '%s\\n' "$*" >> "$FAKE_CALLS"
exit 0
"""


def call(tmp_path: Path, script: str, *args: str, **env: str) -> tuple[int, str, list[str]]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    for name in ("systemctl", "ssh"):
        (bindir / name).write_text(FAKE)
        (bindir / name).chmod(0o755)
    # A fake ss: the port in BUSY_PORT is taken by another program.
    (bindir / "ss").write_text(
        '#!/bin/bash\ncase "$*" in *":${BUSY_PORT:-none} "*) echo "LISTEN 0 1 127.0.0.1:$BUSY_PORT";; esac\n'
    )
    (bindir / "ss").chmod(0o755)
    calls = tmp_path / "calls.txt"
    full_env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "QUANTLAB_HOME": str(tmp_path / "home"),
        "QUANTLAB_SYSTEMD_USER_DIR": str(tmp_path / "units"),
        "FAKE_CALLS": str(calls),
        "QUANTLAB_MCP_START_WAIT": "0",
        **env,
    }
    full_env.pop("QUANTLAB_REMOTE", None) if "QUANTLAB_REMOTE" not in env else None
    res = subprocess.run(
        [str(REPO / "scripts" / script), *args],
        env=full_env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    lines = calls.read_text().splitlines() if calls.exists() else []
    return res.returncode, res.stdout + res.stderr, lines


def test_mcp_service_installs_on_loopback_with_a_private_token(tmp_path: Path) -> None:
    code, out, calls = call(tmp_path, "mcp_service.sh", "install", "--port", "8799")
    assert code == 0, out
    unit = (tmp_path / "units" / "quantlab-mcp.service").read_text()
    env_file = tmp_path / "home" / "mcp.env"
    assert f'EnvironmentFile="{env_file}"' in unit
    assert f'Environment="QUANTLAB_HOME={tmp_path / "home"}"' in unit
    assert f'ExecStart="{REPO / ".venv" / "bin" / "quantlab"}" mcp --http --port 8799' in unit
    assert "--host" not in unit  # the default, 127.0.0.1: reached through an SSH tunnel
    assert "Restart=on-failure" in unit
    assert calls == [
        "--user stop quantlab-mcp.service",
        "--user daemon-reload",
        "--user enable --now quantlab-mcp.service",
        "--user is-active --quiet quantlab-mcp.service",
    ]
    token_line = env_file.read_text().strip()
    assert token_line.startswith("QUANTLAB_MCP_HTTP_TOKEN=")
    token = token_line.split("=", 1)[1]
    assert len(token) == 64
    assert int(token, 16) >= 0
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert token not in out  # shown only on request
    # Reinstalling keeps the token, so configured clients keep working.
    call(tmp_path, "mcp_service.sh", "install")
    assert env_file.read_text().strip() == token_line
    code, out, _ = call(tmp_path, "mcp_service.sh", "token")
    assert code == 0
    assert out.strip() == token
    code, out, calls = call(tmp_path, "mcp_service.sh", "remove")
    assert code == 0
    assert calls[-2:] == ["--user disable --now quantlab-mcp.service", "--user daemon-reload"]
    assert not (tmp_path / "units" / "quantlab-mcp.service").exists()
    assert env_file.exists()  # the token stays until you delete it


def test_mcp_service_refuses_bad_input(tmp_path: Path) -> None:
    for args in (("install", "--port", "80x"), ("install", "--port", "99999"), ("bogus",), ()):
        code, _, calls = call(tmp_path, "mcp_service.sh", *args)
        assert code == 2, args
        assert calls == []


def test_ql_runs_quantlab_remotely_with_every_argument_quoted(tmp_path: Path) -> None:
    code, out, calls = call(
        tmp_path,
        "ql",
        "ask",
        "where will BTC be in a week; rm -rf ~",
        "--asset",
        "it's",
        QUANTLAB_REMOTE="dgx:~/Zettabyte/quantlab",
    )
    assert code == 0, out
    (line,) = calls
    assert line.startswith("dgx cd ~/Zettabyte/quantlab && exec .venv/bin/quantlab ask ")
    # What the remote shell receives parses back into exactly the original arguments.
    remote = line.split(" ", 1)[1]
    echoed = subprocess.run(
        [
            "bash",
            "-c",
            remote.replace("cd ~/Zettabyte/quantlab && exec .venv/bin/quantlab", "printf '%s\\n'"),
        ],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.splitlines()
    assert echoed == ["ask", "where will BTC be in a week; rm -rf ~", "--asset", "it's"]


def test_ql_needs_the_remote_named(tmp_path: Path) -> None:
    code, out, calls = call(tmp_path, "ql", "trials")
    assert code == 2
    assert "QUANTLAB_REMOTE" in out
    assert calls == []
    code, out, calls = call(tmp_path, "ql", "trials", QUANTLAB_REMOTE="dgx;evil:dir")
    assert code == 2
    assert calls == []


def test_mcp_service_refuses_a_port_another_program_uses(tmp_path: Path) -> None:
    code, out, calls = call(
        tmp_path, "mcp_service.sh", "install", "--port", "8765", BUSY_PORT="8765"
    )
    assert code == 2, out
    assert "port 8765 is in use by another program" in out
    assert "enable" not in " ".join(calls)  # nothing was started
    assert not (tmp_path / "units" / "quantlab-mcp.service").exists()
