# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Runtime isolation, proved with the static pre-check deliberately bypassed
(``precheck=False``), so what stops the code is the runtime layer of each level.

Every test is parametrised over the isolation levels. At the ``reduced`` level the things
that stop the code are the child's import guard, its audit hook and its resource limits;
the "deep" payloads below reach the real ``os`` module through numpy to show that the
audit hook, not merely the missing import, refuses the operation. At the ``container``
level the same payloads are also run with the in-process guards switched off, so the
container must hold alone (those runs SKIP when no container runtime is usable).
"""

from __future__ import annotations

import pytest
from sandboxkit import FAKE_SECRET_NAME, FAKE_SECRET_VALUE

from quantlab.data.pit import Panel
from quantlab.sandbox import protocol
from quantlab.sandbox.analysis import run_analysis
from quantlab.sandbox.errors import (
    SandboxCodeError,
    SandboxError,
    SandboxLimitExceeded,
    SandboxRejected,
    SandboxUnavailable,
)
from quantlab.sandbox.runner import (
    SandboxSession,
    container_command,
    probe_container,
    resolve_level,
    sandbox_status,
)
from quantlab.sandbox.settings import SandboxLimits, SandboxSettings

# 3 s of CPU: enough for a container start and the numpy import on a busy machine (1 s
# was seen to kill a child before its first line under load), short enough for the
# CPU-limit test below to stay quick.
LIMITS = SandboxLimits(cpu_seconds=3, wall_seconds=8.0, memory_bytes=300 * 1024 * 1024)
# The real `os` module, reached through numpy without importing anything.
OS = "import numpy as np\nos_ = np.lib._datasource.os\nbuiltins_ = os_.sys.modules['builtins']\n"


def run(source: str, panel: Panel, settings: SandboxSettings, level: str, **kw: object):
    return run_analysis(
        source,
        panel,
        settings=settings,
        level=level,  # type: ignore[arg-type]
        limits=LIMITS,
        precheck=False,
        **kw,  # type: ignore[arg-type]
    )


def test_well_behaved_code_runs_and_returns_tables_and_text(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    out = run(
        "m = view.returns(1000).mean(axis=0)\ntable('means', {'inst': list(view.instruments), 'm': m})\nprint('rows', view.index + 1)",
        panel,
        settings,
        level,
    )
    assert out.isolation_level == level
    assert out.text == "rows 40\n"
    assert out.tables[0]["columns"] == ["inst", "m"]
    assert [r[1] for r in out.tables[0]["rows"]] == pytest.approx(
        panel.raw("ret").mean(axis=0).tolist()
    )


@pytest.mark.parametrize(
    ("what", "source"),
    [
        ("network: import", "import socket\nsocket.create_connection(('192.0.2.1', 80), 1)"),
        (
            "network: deep",
            OS + "s = builtins_.__import__('socket')\ns.create_connection(('192.0.2.1', 80), 1)",
        ),
        (
            "network: via numpy",
            OS + "np.lib._datasource.DataSource(None).open('http://192.0.2.1/x')",
        ),
        ("file: open", "print(open('/etc/hosts').read())"),
        ("file: deep read", OS + "print(builtins_.open('/etc/hosts').read())"),
        ("file: deep os.open", OS + "print(os_.read(os_.open('/etc/hosts', 0), 100))"),
        ("file: deep write", OS + "builtins_.open('/tmp/quantlab-escape.txt', 'w').write('x')"),
        ("file: listing", OS + "print(os_.listdir('/'))"),
        ("process: import", "import subprocess\nsubprocess.run(['true'])"),
        ("process: deep system", OS + "print(os_.system('true'))"),
        ("process: deep fork", OS + "print(os_.fork())"),
        ("process: deep exec", OS + "os_.execv('/bin/sh', ['sh', '-c', 'true'])"),
        # numpy has already loaded ctypes, so the import succeeds; using it is what is refused.
        ("ffi: ctypes dlopen", OS + "builtins_.__import__('ctypes').CDLL(None)"),
        ("ffi: ctypes call", OS + "print(builtins_.__import__('ctypes').pythonapi.getpid())"),
    ],
)
def test_network_file_and_process_access_fail(
    what: str, source: str, panel: Panel, settings: SandboxSettings, level: str
) -> None:
    with pytest.raises(SandboxCodeError) as err:
        run(source, panel, settings, level)
    assert err.value.error_type in (
        "ImportError",
        "ModuleNotFoundError",
        "NameError",
        "PermissionError",
        "OSError",
        "BlockingIOError",
        "FileNotFoundError",
    ), (what, str(err.value))


def test_writing_inside_scratch_is_allowed_and_scratch_is_removed(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    out = run(
        OS
        + "builtins_.open('note.txt', 'w').write('ok')\nprint(builtins_.open('note.txt').read())\nprint(os_.getcwd())",
        panel,
        settings,
        level,
    )
    text, cwd = out.text.split()
    assert text == "ok"
    if level == "reduced":
        import os

        assert not os.path.exists(cwd)  # the scratch directory is deleted with the session


def test_environment_holds_no_secret(
    fake_secret: str, panel: Panel, settings: SandboxSettings, level: str
) -> None:
    out = run(
        OS + "print(sorted(os_.environ))\nprint(sorted(os_.environ.values()))",
        panel,
        settings,
        level,
    )
    assert FAKE_SECRET_NAME not in out.text
    assert FAKE_SECRET_VALUE not in out.text
    if level == "reduced":  # nothing at all is inherited from the parent process
        for name in ("HOME", "USER", "PATH", "QUANTLAB_HOME", "UV_CACHE_DIR", "TMPDIR"):
            assert f"'{name}'" not in out.text


def test_cpu_bound_infinite_loop_is_killed_with_a_clear_error(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    with pytest.raises(SandboxLimitExceeded, match=r"CPU limit of 3 s") as err:
        run("while True:\n    pass", panel, settings, level)
    assert err.value.limit == "cpu"


def test_a_sleeping_or_blocked_child_is_killed_by_the_wall_clock(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    source = OS + "t = os_.sys.modules['time']\nt.sleep(60)"
    with pytest.raises(SandboxLimitExceeded, match="wall-time limit") as err:
        run_analysis(
            source,
            panel,
            settings=settings,
            level=level,  # type: ignore[arg-type]
            limits=LIMITS.with_(wall_seconds=1.0),
            precheck=False,
        )
    assert err.value.limit == "wall"


def test_memory_bomb_is_killed(panel: Panel, settings: SandboxSettings, level: str) -> None:
    with pytest.raises(SandboxLimitExceeded, match="memory") as err:
        run("x = []\nwhile True:\n    x.append(np.ones(4_000_000))", panel, settings, level)
    assert err.value.limit == "memory"


def test_oversized_output_is_truncated_or_refused(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    # Captured text is truncated, and says so.
    out = run("print('x' * 5_000_000)", panel, settings, level)
    assert len(out.text) == LIMITS.max_text_chars
    assert out.text_truncated
    # A table past the row limit is refused inside the sandbox with advice.
    with pytest.raises(SandboxCodeError, match="at most 200 are returned"):
        run("table('t', {'a': np.zeros(100_000)})", panel, settings, level)
    # A message past the frame limit is refused by the host before it is read.
    big = "for i in range(10):\n    table(str(i), {str(j): ['y' * 200] * 200 for j in range(30)})"
    with pytest.raises(SandboxLimitExceeded, match="bytes of output") as err:
        run(big, panel, settings, level)
    assert err.value.limit == "output"


def test_file_size_limit_applies_in_scratch(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    source = (
        OS
        + "f = builtins_.open('big.bin', 'wb')\nfor _ in range(64):\n    f.write(bytes(1024 * 1024))\n    f.flush()"
    )
    with pytest.raises(SandboxError):  # EFBIG as OSError, or SIGXFSZ killing the child
        run(source, panel, settings, level)


def test_the_precheck_runs_by_default(panel: Panel, settings: SandboxSettings, level: str) -> None:
    with pytest.raises(SandboxRejected, match="import of 'socket' is not allowed"):
        run_analysis("import socket", panel, settings=settings, level=level)  # type: ignore[arg-type]


def test_container_holds_without_the_in_process_guards(
    fake_secret: str, panel: Panel, settings: SandboxSettings, level: str
) -> None:
    """Container level only: with the child's own guards off, the container itself must
    stop network, files outside scratch and secrets. Skipped when no container is usable."""
    if level != "container":
        with pytest.raises(ValueError, match="only be switched off at the container level"):
            SandboxSession(
                "x = 1", "analysis", settings=settings, level="reduced", inprocess_guards=False
            )
        return
    view = panel.view(panel.n_times - 1)

    def raw(source: str) -> dict:
        with SandboxSession(
            source,
            "analysis",
            settings=settings,
            level="container",
            limits=LIMITS,
            precheck=False,
            inprocess_guards=False,
        ) as session:
            return session.request({"op": "run", "meta": protocol.view_meta(view)}, view=view)

    with pytest.raises(SandboxCodeError, match=r"OSError|unreachable|Network"):
        raw("import socket\nsocket.create_connection(('192.0.2.1', 80), 2)")
    with pytest.raises(SandboxCodeError, match=r"Read-only|Permission"):
        raw("open('/opt/escape.txt', 'w').write('x')")
    env = raw("import os\nprint(sorted(os.environ.items()))")["text"]
    assert FAKE_SECRET_VALUE not in env
    assert FAKE_SECRET_NAME not in env
    assert "uid=65534" in raw("import os\nprint('uid=%d' % os.getuid())")["text"]


# ----------------------------------------------------------------------- opt-in and status


def _no_container(monkeypatch: pytest.MonkeyPatch) -> None:
    probe_container.cache_clear()
    monkeypatch.setattr(
        "quantlab.sandbox.runner.probe_container",
        lambda *_: (False, "container daemon not reachable"),
    )


def test_without_opt_in_the_reduced_level_refuses_and_explains(
    monkeypatch: pytest.MonkeyPatch, panel: Panel
) -> None:
    _no_container(monkeypatch)
    monkeypatch.delenv("QUANTLAB_SANDBOX_ALLOW_REDUCED", raising=False)
    off = SandboxSettings(_env_file=None)  # type: ignore[call-arg]
    assert off.allow_reduced is False  # the default
    status = sandbox_status(off)
    assert status.level == "unavailable"
    assert status.as_dict()["isolation_level"] == "unavailable"
    for kw in ({}, {"level": "reduced"}):
        with pytest.raises(SandboxUnavailable) as err:
            run_analysis("print(1)", panel, settings=off, **kw)  # type: ignore[arg-type]
        message = str(err.value)
        assert "QUANTLAB_SANDBOX_ALLOW_REDUCED=true" in message  # how to enable it
        assert "no kernel-level block on network or file access" in message  # why it is weaker
    with pytest.raises(SandboxUnavailable, match="container isolation is unavailable"):
        resolve_level(off, "container")


def test_status_reports_the_level_in_effect(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_container(monkeypatch)
    on = SandboxSettings(allow_reduced=True)
    status = sandbox_status(on)
    assert (status.level, status.container_available, status.reduced_allowed) == (
        "reduced",
        False,
        True,
    )
    assert "REDUCED isolation" in status.message
    assert resolve_level(on) == "reduced"
    monkeypatch.setattr("quantlab.sandbox.runner.probe_container", lambda *_: (True, "docker 29"))
    assert sandbox_status(on).level == "container"  # a usable container always wins
    assert sandbox_status(SandboxSettings(allow_reduced=False)).level == "container"
    assert resolve_level(on) == "container"


def test_opt_in_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANTLAB_SANDBOX_ALLOW_REDUCED", "true")
    assert SandboxSettings().allow_reduced is True


def test_container_command_has_every_isolation_flag(settings: SandboxSettings) -> None:
    """The exact docker line (checked here even when no daemon is reachable)."""
    cmd = container_command(settings, LIMITS, "quantlab-sbx-test")
    assert "--init" in cmd  # the child must not be PID 1, or the CPU-limit signal is ignored
    joined = " ".join(cmd)
    for flag in (
        "run --rm -i",
        "--network none",
        "--read-only",
        "--tmpfs /scratch:rw,noexec,nosuid,nodev,size=64m",
        "--user 65534:65534",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--cpus 1.0",
        "--memory 300m",
        "--memory-swap 300m",
        "--pids-limit 32",
    ):
        assert flag in joined, flag
    assert cmd[-1] == settings.image
    passed = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--env"]
    assert all("=" in e for e in passed)  # explicit values only: nothing inherited from the host
    assert not any("KEY" in e or "TOKEN" in e or "SECRET" in e for e in passed)
    assert "-v" not in cmd
    assert "--volume" not in cmd
    assert "--privileged" not in cmd


def test_a_large_host_does_not_make_a_small_child_look_large(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    """Linux carries a process's peak memory across exec, so a watchdog reading the peak
    killed every child of a host that had grown past the child's limit (found on Linux
    CI). The child must be judged on its own memory."""
    big = bytearray(LIMITS.memory_bytes + 200 * 1024 * 1024)
    big[::4096] = b"\x01" * len(range(0, len(big), 4096))  # touch every page
    # Long enough for the watchdog (it polls every 20 ms) to look at least a few times.
    out = run(
        "x = 0\nfor i in range(4_000_000):\n    x += i\nprint('small and fine')",
        panel,
        settings,
        level,
    )
    assert "small and fine" in out.text
    del big
