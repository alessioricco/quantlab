# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The sandbox runner: starts the child at an isolation level and drives one session.

Two isolation levels (docs/adr/0008-sandbox.md):

* ``container``: ``docker run --rm --network none --read-only --tmpfs /scratch --user
  65534 --cap-drop ALL`` with CPU, memory and process limits, from the image in
  ``sandbox/image``. This is the security boundary.
* ``reduced``: a subprocess of this interpreter with an isolated start-up (``-P -s -S -B``),
  an environment that contains no inherited variable, a fresh scratch directory as its
  working directory, ``setrlimit`` limits and in-process guards. It is weaker: there is no
  kernel-level block on the network or the filesystem. It is used only when the user has
  set ``QUANTLAB_SANDBOX_ALLOW_REDUCED=true``.

In both, the child gets no secrets and no panel: it receives the code, limits, and then
one request at a time; it reads data only by asking the host (``protocol.serve_request``).
Model-written code never runs in this process.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import shutil
import signal as signal_module
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Literal

import numpy as np

from quantlab.data.pit import PITView
from quantlab.domain.timeutil import to_us
from quantlab.sandbox import protocol
from quantlab.sandbox.errors import (
    SandboxCodeError,
    SandboxError,
    SandboxLimitExceeded,
    SandboxProtocolError,
    SandboxRejected,
    SandboxUnavailable,
)
from quantlab.sandbox.precheck import Interface, check_source
from quantlab.sandbox.settings import SandboxLimits, SandboxSettings

IsolationLevel = Literal["container", "reduced"]
Mode = Literal["signal", "analysis", "model"]

CHILD_PATH = Path(__file__).with_name("child_client.py")
IMAGE_DIR = Path(__file__).with_name("image")
EXIT_MEMORY = 86  # child_client.EXIT_MEMORY (the child file is not imported here by design)
# The complete environment of the child. Nothing is inherited from this process.
CHILD_ENV = {
    "PYTHONHASHSEED": "0",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}
REDUCED_WARNING = (
    "Reduced isolation is a subprocess with resource limits and in-process guards. Unlike a "
    "container it has no kernel-level block on network or file access, so code that defeats "
    "the Python-level guards could reach both."
)


@dataclass(frozen=True)
class SandboxStatus:
    """Which isolation level model-written code would run at right now, and why."""

    level: Literal["container", "reduced", "unavailable"]
    container_available: bool
    container_detail: str
    reduced_allowed: bool
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "isolation_level": self.level,
            "container_available": self.container_available,
            "container_detail": self.container_detail,
            "reduced_allowed": self.reduced_allowed,
            "message": self.message,
        }


CLIENT_LABEL = "quantlab.client_sha256"


def client_digest() -> str:
    """SHA-256 of the child client this host would run. The image built from it carries it
    as a label, so an image baked from an older client is detected, not silently used."""
    return hashlib.sha256(CHILD_PATH.read_bytes()).hexdigest()


@functools.lru_cache(maxsize=8)
def probe_container(docker_bin: str, image: str) -> tuple[bool, str]:
    """Is the container level usable: a reachable daemon and a built image whose client is
    the host's? Cached for the life of the process; ``probe_container.cache_clear()``
    re-checks."""
    exe = shutil.which(docker_bin)
    if exe is None:
        return False, f"'{docker_bin}' is not installed"
    try:
        info = subprocess.run(
            [exe, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"'{docker_bin} info' failed: {exc}"
    if info.returncode != 0:
        lines = (info.stderr or info.stdout).strip().splitlines()
        return False, f"container daemon not reachable: {lines[-1][:300] if lines else 'no output'}"
    try:
        inspect = subprocess.run(
            [
                exe,
                "image",
                "inspect",
                "--format",
                f'{{{{ index .Config.Labels "{CLIENT_LABEL}" }}}}',
                image,
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"'{docker_bin} image inspect' failed: {exc}"
    if inspect.returncode != 0:
        return False, (
            f"image '{image}' is not built; run `uv run python -m quantlab.sandbox.runner build`"
        )
    if inspect.stdout.strip() != client_digest():
        return False, (
            f"image '{image}' was built from a different sandbox client than this checkout's; "
            "rebuild it with `uv run python -m quantlab.sandbox.runner build`"
        )
    return True, f"docker {info.stdout.strip()}, image {image}"


def sandbox_status(settings: SandboxSettings | None = None) -> SandboxStatus:
    """The isolation level in effect. Containers are preferred whenever they are usable."""
    settings = settings or SandboxSettings()
    ok, detail = probe_container(settings.docker_bin, settings.image)
    if ok:
        return SandboxStatus(
            "container", True, detail, settings.allow_reduced, "container isolation"
        )
    if settings.allow_reduced:
        message = (
            f"REDUCED isolation (opted in; container unavailable: {detail}). {REDUCED_WARNING}"
        )
        return SandboxStatus("reduced", False, detail, True, message)
    message = (
        f"No sandbox is available: {detail}. Model-written code will not run. Either start a "
        "container runtime and build the image, or opt in to the reduced-isolation fallback by "
        f"setting QUANTLAB_SANDBOX_ALLOW_REDUCED=true. {REDUCED_WARNING}"
    )
    return SandboxStatus("unavailable", False, detail, False, message)


def resolve_level(
    settings: SandboxSettings | None = None, level: IsolationLevel | None = None
) -> IsolationLevel:
    """The level to run at, or :class:`SandboxUnavailable` saying how to get one.

    ``level`` forces a specific level (tests, diagnostics); the reduced level still needs
    the opt-in, and the container level still needs a usable container runtime.
    """
    settings = settings or SandboxSettings()
    status = sandbox_status(settings)
    if level is None:
        if status.level == "unavailable":
            raise SandboxUnavailable(status.message)
        return status.level
    if level == "container":
        if not status.container_available:
            raise SandboxUnavailable(
                f"container isolation is unavailable: {status.container_detail}"
            )
        return "container"
    if not settings.allow_reduced:
        raise SandboxUnavailable(
            "Reduced isolation has not been enabled. To allow model-written code to run without a "
            f"container set QUANTLAB_SANDBOX_ALLOW_REDUCED=true. {REDUCED_WARNING}"
        )
    return "reduced"


def build_image(settings: SandboxSettings | None = None) -> None:
    """Build the sandbox image (needs network to pull the base image and the numpy wheel)."""
    settings = settings or SandboxSettings()
    subprocess.run(
        [
            settings.docker_bin,
            "build",
            "-f",
            str(IMAGE_DIR / "Dockerfile"),
            "--build-arg",
            f"NUMPY_VERSION={np.__version__}",
            "--label",
            f"{CLIENT_LABEL}={client_digest()}",
            "-t",
            settings.image,
            str(CHILD_PATH.parent),
        ],
        check=True,
    )
    probe_container.cache_clear()


def container_command(settings: SandboxSettings, limits: SandboxLimits, name: str) -> list[str]:
    """The exact ``docker run`` line. No ``--env`` passes anything from the host; the
    variables set are the fixed, non-secret ones in :data:`CHILD_ENV`."""
    memory = f"{max(limits.memory_bytes // (1024 * 1024), 64)}m"
    cmd = [
        settings.docker_bin,
        "run",
        "--rm",
        "-i",
        # A small init as PID 1: the kernel ignores default-action signals (such as the
        # CPU-limit SIGXCPU) sent to PID 1, which would hide which limit was hit.
        "--init",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/scratch:rw,noexec,nosuid,nodev,size=64m",
        "--workdir",
        "/scratch",
        "--user",
        "65534:65534",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--cpus",
        str(limits.cpus),
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--pids-limit",
        str(limits.pids),
        "--ulimit",
        f"fsize={limits.file_bytes}",
        "--ulimit",
        "core=0",
    ]
    for key, value in CHILD_ENV.items():
        cmd += ["--env", f"{key}={value}"]
    return [*cmd, settings.image]


class SandboxSession:
    """One live child process running one piece of custom code.

    ``request`` sends a message and serves the child's data requests from ``view`` until
    the child answers. Any failure (limit, crash, protocol violation) kills the child and
    raises; the session is then dead.

    Time only moves forward inside one child. Custom code may keep module-level state
    between calls, so a child that had served decision time *t2* could otherwise answer a
    later request for an earlier time *t1* with data it cached from after *t1*: a second
    pass over the same period (another configuration of the same custom model, a
    robustness re-run, a parameter-neighbourhood variant) would see the future. When a
    request's decision time is earlier than the last one this child served, the child is
    replaced by a fresh process before the request is sent (``restarts`` counts this).
    Fitted model states held in the old child are gone with it; a walk-forward pass always
    fits before it predicts.
    """

    def __init__(
        self,
        source: str,
        mode: Mode,
        *,
        settings: SandboxSettings | None = None,
        level: IsolationLevel | None = None,
        limits: SandboxLimits | None = None,
        precheck: bool = True,
        inprocess_guards: bool = True,
        max_states: int = 32,
    ) -> None:
        self.settings = settings or SandboxSettings()
        self.level: IsolationLevel = resolve_level(self.settings, level)
        if not inprocess_guards and self.level != "container":
            raise ValueError(
                "the in-process guards can only be switched off at the container level"
            )
        if precheck:
            interface: Interface = mode
            problems = check_source(source, interface)
            if problems:
                raise SandboxRejected(problems)
        self.mode: Mode = mode
        self.limits = limits or (
            self.settings.limits() if mode == "analysis" else self.settings.signal_limits()
        )
        self._source = source
        self._guards = inprocess_guards
        self._max_states = max_states  # fitted states a model session keeps in the child
        self._proc: subprocess.Popen[bytes] | None = None
        self._scratch: str | None = None
        self._errlog: IO[bytes] | None = None
        self._container: str | None = None
        self._timed_out = False
        self._last_clock_us: int | None = None
        self.restarts = 0
        self.ready: dict[str, Any] = {}

    # ------------------------------------------------------------------ lifecycle

    def __enter__(self) -> SandboxSession:
        try:
            self.start()
        except BaseException:
            self.close()  # __exit__ is not called when __enter__ raises
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> dict[str, Any]:
        self._errlog = tempfile.TemporaryFile()  # noqa: SIM115 (closed in close())
        if self.level == "reduced":
            self._scratch = os.path.realpath(tempfile.mkdtemp(prefix="quantlab-sbx-"))
            cmd = [sys.executable, "-P", "-s", "-S", "-B", str(CHILD_PATH)]
            site_path: str | None = str(Path(np.__file__).resolve().parents[1])
            env, cwd = dict(CHILD_ENV), self._scratch
        else:
            self._container = f"quantlab-sbx-{uuid.uuid4().hex[:16]}"
            cmd = container_command(self.settings, self.limits, self._container)
            site_path = None
            # The docker CLI needs to find the daemon; the container's environment is set
            # only by the explicit --env flags above.
            env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "DOCKER_HOST")}
            cwd = None
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._errlog,
            cwd=cwd,
            env=env,
            close_fds=True,
            start_new_session=True,
        )
        assert self._proc.stdin is not None
        os.set_blocking(self._proc.stdin.fileno(), False)
        init = {
            "op": "init",
            "mode": self.mode,
            "code": self._source,
            "site_path": site_path,
            "limits": self.limits.child_view(
                no_new_processes=self.level == "reduced", cgroup_memory=self.level == "container"
            ),
            "guards": self._guards,
            "max_states": self._max_states,
            "max_text_chars": self.limits.max_text_chars,
            "max_tables": self.limits.max_tables,
            "max_rows": self.limits.max_rows,
            "max_cols": self.limits.max_cols,
        }
        self.ready = self._exchange(init, None, time.monotonic() + self.limits.wall_seconds)
        return self.ready

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    assert proc.stdin is not None
                    protocol.write_frame(
                        proc.stdin.fileno(), {"op": "shutdown"}, time.monotonic() + 0.5
                    )
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self._kill(proc)
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
        if self._errlog is not None:
            self._errlog.close()
            self._errlog = None
        if self._scratch is not None:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None

    def _kill(self, proc: subprocess.Popen[bytes]) -> None:
        if self._container is not None:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    [self.settings.docker_bin, "kill", self._container],
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal_module.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # ------------------------------------------------------------------ requests

    def request(
        self, msg: dict[str, Any], *, view: PITView | None = None, deadline: float | None = None
    ) -> dict[str, Any]:
        """Send ``msg`` and return the child's result, serving its data requests from
        ``view`` meanwhile. ``deadline`` (``time.monotonic()`` based) can only shorten the
        per-request wall limit."""
        if deadline is not None and deadline <= time.monotonic():
            self.close()
            raise SandboxLimitExceeded("budget", "the runtime budget was used up")
        if view is not None:
            now = to_us(view.clock.now)
            if self._last_clock_us is not None and now < self._last_clock_us:
                self._restart()
            self._last_clock_us = now
        limit = time.monotonic() + self.limits.wall_seconds
        return self._exchange(msg, view, limit if deadline is None else min(limit, deadline))

    def _restart(self) -> None:
        """Replace the child with a fresh process running the same code (see the class
        docstring). The new child must declare exactly what the old one did."""
        before = self.ready
        self.close()
        self._last_clock_us = None
        self.start()
        self.restarts += 1
        if self.ready != before:
            self.close()
            raise SandboxProtocolError(
                "the custom code declared something different when restarted; its top-level "
                "definitions must not depend on anything but the code itself"
            )

    def _exchange(
        self, msg: dict[str, Any], view: PITView | None, deadline: float
    ) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise SandboxProtocolError("the sandbox session is not running")
        fd_in, fd_out = proc.stdin.fileno(), proc.stdout.fileno()
        try:
            protocol.write_frame(fd_in, msg, deadline)
            while True:
                frame = protocol.read_frame(fd_out, deadline, max_bytes=self.limits.max_frame_bytes)
                op = frame.get("op")
                if op in ("result", "ready"):
                    return frame
                if op == "error":
                    raise self._code_error(frame)
                protocol.write_frame(fd_in, protocol.serve_request(view, frame), deadline)
        except TimeoutError:
            self._kill(proc)
            self.close()
            raise SandboxLimitExceeded(
                "wall",
                f"the sandboxed code did not answer within its wall-time limit "
                f"({self.limits.wall_seconds:g} s per request, or the remaining budget) and was killed",
            ) from None
        except protocol.ChildClosed:
            error = self._diagnose(proc)
            self.close()
            raise error from None
        except SandboxError as exc:
            if self.alive and not isinstance(exc, SandboxCodeError):
                self._kill(proc)
            if not self.alive:
                self.close()
            raise

    def _code_error(self, frame: dict[str, Any]) -> SandboxError:
        kind, message = str(frame.get("type", "Exception")), str(frame.get("message", ""))[:2000]
        if kind == "MemoryError":
            return SandboxLimitExceeded(
                "memory",
                f"the sandboxed code ran out of memory (limit {self.limits.memory_bytes >> 20} MiB)",
            )
        return SandboxCodeError(kind, message)

    def _diagnose(self, proc: subprocess.Popen[bytes]) -> SandboxError:
        try:
            rc = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._kill(proc)
            rc = proc.returncode
        tail = ""
        if self._errlog is not None:
            with contextlib.suppress(OSError, ValueError):
                self._errlog.seek(0)
                tail = self._errlog.read()[-2000:].decode("utf-8", "replace").strip()
        lim = self.limits
        xcpu, kill = int(signal_module.SIGXCPU), int(signal_module.SIGKILL)
        if rc in (-xcpu, 128 + xcpu):
            return SandboxLimitExceeded(
                "cpu",
                f"the sandboxed code exceeded its CPU limit of {lim.cpu_seconds} s and was killed",
            )
        if rc == EXIT_MEMORY or "QUANTLAB_SANDBOX_LIMIT memory" in tail or "MemoryError" in tail:
            return SandboxLimitExceeded(
                "memory",
                f"the sandboxed code exceeded its memory limit of {lim.memory_bytes >> 20} MiB "
                "and was killed",
            )
        if rc in (-kill, 128 + kill):
            return SandboxLimitExceeded(
                "memory",
                "the sandbox process was killed by the operating system, most likely for exceeding "
                f"its memory limit of {lim.memory_bytes >> 20} MiB (or its CPU hard limit)",
            )
        return SandboxProtocolError(
            f"the sandbox process exited unexpectedly (status {rc})" + (f": {tail}" if tail else "")
        )


def _main(argv: list[str]) -> int:
    if argv[1:] == ["build"]:
        build_image()
        return 0
    if argv[1:] in ([], ["status"]):
        for key, value in sandbox_status().as_dict().items():
            print(f"{key}: {value}")
        return 0
    print("usage: python -m quantlab.sandbox.runner [status|build]")
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
