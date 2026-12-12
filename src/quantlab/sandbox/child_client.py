# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The program that runs INSIDE the sandbox, and the point-in-time client it gives to
model-written code. A single file with no dependency on the rest of quantlab: it is copied
into the sandbox image as ``quantlab_sandbox.py`` and imports only the standard library
and numpy.

It talks to the host over its own stdin/stdout with length-prefixed JSON frames (see
``quantlab.sandbox.protocol`` for the host side). The host owns the data: every read the
custom code makes through :class:`View` is a request the host answers from its own
point-in-time view of one decision time. The request carries only a field name and a
lookback; there is no way to name a decision time, a dataset, a snapshot or a scope.

Everything in this file runs on the untrusted side. The in-process guards below (a reduced
builtins table, an import allow-list, an audit hook, resource limits) are defence in depth
and a source of clear error messages. They are not a security boundary: the container is
(docs/adr/0008-sandbox.md).
"""

from __future__ import annotations

import base64
import json
import os
import struct
import sys
from datetime import UTC, datetime, timedelta
from typing import Any

np: Any = None  # numpy, imported in _main() once sys.path is set

MAX_FRAME_IN = 256 * 1024 * 1024
MODEL_TARGETS = ("return", "realised_variance", "direction")
# Linux, reduced level: allowance added to the memory limit for RLIMIT_DATA (see
# ``memory_rlimit_plan``).
DATA_RLIMIT_ALLOWANCE = 256 * 1024 * 1024
ALLOWED_IMPORTS = ("numpy", "math", "statistics", "quantlab_sandbox")
DENIED_NUMPY = ("ctypeslib", "testing", "f2py", "distutils", "lib.npyio", "lib.format", "memmap")
REMOVED_BUILTINS = (
    "open",
    "exec",
    "eval",
    "compile",
    "input",
    "breakpoint",
    "help",
    "exit",
    "quit",
    "globals",
    "locals",
    "vars",
    "__import__",
    "__loader__",
    "__spec__",
)
# Modules whose first import is refused process-wide once the guards are installed.
DENIED_MODULES = frozenset(
    {
        "socket",
        "_socket",
        "ssl",
        "_ssl",
        "subprocess",
        "_posixsubprocess",
        "ctypes",
        "_ctypes",
        "multiprocessing",
        "_multiprocessing",
        "asyncio",
        "_asyncio",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "poplib",
        "imaplib",
        "xmlrpc",
        "socketserver",
        "select",
        "selectors",
        "pty",
        "mmap",
        "fcntl",
        "_posixshmem",
        "webbrowser",
        "pdb",
        "code",
        "runpy",
        "venv",
        "ensurepip",
        "_interpreters",
        "_interpchannels",
        "_interpqueues",
        "concurrent",
        "shutil",
        "tempfile",
        "glob",
        "pickle",
        "_pickle",
        "marshal",
        "shelve",
        "dbm",
        "sqlite3",
        "_sqlite3",
        "readline",
        "curses",
        "_curses",
    }
)
DENIED_EVENT_PREFIXES = (
    "socket.",
    "subprocess.",
    "ctypes.",
    "os.system",
    "os.exec",
    "os.fork",
    "os.posix_spawn",
    "os.spawn",
    "os.kill",
    "os.chmod",
    "os.chown",
    "os.link",
    "os.symlink",
    "os.rename",
    "os.remove",
    "os.rmdir",
    "os.mkdir",
    "os.truncate",
    "os.putenv",
    "os.unsetenv",
    "os.chdir",
    "os.chroot",
    "os.startfile",
    "os.utime",
    "os.setxattr",
    "os.getxattr",
    "os.listxattr",
    "shutil.",
    "glob.",
    "pty.",
    "mmap.",
    "fcntl.",
    "tempfile.",
    "webbrowser.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
    "resource.setrlimit",
    "resource.prlimit",
    "signal.pthread_kill",
    "sys.settrace",
    "sys.setprofile",
    "code.__new__",
    "pickle.find_class",
    "sqlite3.",
    "syslog.",
    "winreg.",
    "msvcrt.",
    "pathlib.Path.glob",
    "pathlib.Path.rglob",
)
EXIT_MEMORY = 86

_proto_in: Any = None
_proto_out: Any = None
_tables: list[dict[str, Any]] = []
_table_limits = {"max_tables": 10, "max_rows": 200, "max_cols": 30, "max_cell_chars": 200}


class SandboxDataError(Exception):
    """The host refused a data request (unknown field, or a request outside the protocol)."""


# --------------------------------------------------------------------------- framing


def _read_exact(n: int) -> bytes:
    chunks: list[bytes] = []
    while n > 0:
        chunk = _proto_in.read(n)
        if not chunk:
            os._exit(0)  # host went away
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _recv() -> dict[str, Any]:
    (length,) = struct.unpack(">I", _read_exact(4))
    if length > MAX_FRAME_IN:
        os._exit(3)
    msg = json.loads(_read_exact(length))
    if not isinstance(msg, dict):
        os._exit(3)
    return msg


def _send(msg: dict[str, Any]) -> None:
    data = json.dumps(msg, separators=(",", ":"), allow_nan=False).encode("utf-8")
    view = memoryview(struct.pack(">I", len(data)) + data)
    while view:
        written = _proto_out.write(view)
        view = view[written:]


def _request(msg: dict[str, Any]) -> dict[str, Any]:
    """One data request to the host. The host decides what, if anything, to answer."""
    _send(msg)
    reply = _recv()
    if not reply.get("ok"):
        raise SandboxDataError(str(reply.get("error", "request refused")))
    return reply


def _decode_array(obj: dict[str, Any]) -> Any:
    raw = base64.b64decode(obj["b64"])
    arr = np.frombuffer(raw, dtype="<f8").reshape(obj["shape"])  # read-only: backed by bytes
    return arr


def _encode_array(arr: Any) -> dict[str, Any]:
    return {
        "shape": list(arr.shape),
        "b64": base64.b64encode(np.ascontiguousarray(arr, dtype="<f8").tobytes()).decode("ascii"),
    }


# --------------------------------------------------------------------------- the client


def _no_wall_clock(*args: Any, **kwargs: Any) -> Any:
    raise SandboxDataError(
        "the wall clock is not available in the sandbox; the only time is the decision time, "
        "`view.clock.now` (an attribute, not a call)"
    )


class SimTime(datetime):
    """The decision time: a ``datetime`` whose wall-clock constructors are disabled.

    This closes the obvious route (``view.clock.now.now()``). It does not make the wall
    clock unreachable: numpy parses ``"now"`` and ``"today"`` in C with no hook, so the
    conformance suite still checks determinism across two wall-clock seconds."""

    __slots__ = ()
    now = classmethod(_no_wall_clock)  # type: ignore[assignment]
    today = classmethod(_no_wall_clock)  # type: ignore[assignment]
    utcnow = classmethod(_no_wall_clock)  # type: ignore[assignment]


class Clock:
    """Simulated decision time (timezone-aware UTC), as on the host's ``PITView.clock``."""

    __slots__ = ("now",)

    def __init__(self, us: int) -> None:
        self.now = SimTime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=us)

    def __repr__(self) -> str:
        return f"Clock(now={self.now.isoformat()})"


class View:
    """The panel as knowable at one decision time: the same read methods as the host's
    ``PITView``, each answered by the host. Arrays are read-only ``float64``."""

    __slots__ = ("_cache", "_meta")

    def __init__(self, meta: dict[str, Any]) -> None:
        self._meta = meta
        self._cache: dict[tuple[str, int], Any] = {}

    @property
    def clock(self) -> Clock:
        return Clock(int(self._meta["clock_us"]))

    @property
    def index(self) -> int:
        return int(self._meta["index"])

    @property
    def instruments(self) -> tuple[str, ...]:
        return tuple(self._meta["instruments"])

    @property
    def periods_per_year(self) -> float:
        return float(self._meta["periods_per_year"])

    def has_field(self, name: str) -> bool:
        return bool(_request({"op": "has_field", "name": str(name)})["value"])

    def window(self, name: str, lookback: int) -> Any:
        """The last ``lookback`` rows of a field up to and including the current bar, as
        known now. Shape ``[min(lookback, index + 1), N]``; not-yet-knowable values are NaN."""
        if isinstance(lookback, bool) or int(lookback) != lookback or int(lookback) < 1:
            raise ValueError("lookback must be an integer >= 1")
        key = (str(name), int(lookback))
        if key not in self._cache:
            reply = _request({"op": "window", "name": key[0], "lookback": key[1]})
            self._cache[key] = _decode_array(reply["array"])
        return self._cache[key]

    def latest(self, name: str) -> Any:
        return self.window(name, 1)[-1]

    def returns(self, lookback: int) -> Any:
        return self.window("ret", lookback)

    def prices(self, lookback: int, *, adjust: bool = True) -> Any:
        """Close prices; with ``adjust=True`` adjusted for corporate actions effective up to
        the current bar and for none after it (same arithmetic as the host's view)."""
        close = self.window("close", lookback)
        if not adjust:
            return close
        factor = np.nan_to_num(self.window("adj_factor", lookback), nan=1.0)
        cum = np.cumprod(factor[::-1], axis=0)[::-1]
        later = np.vstack([cum[1:], np.ones((1, cum.shape[1]))])
        out = close / later
        out.setflags(write=False)
        return out

    def universes(self) -> tuple[str, ...]:
        """Ids of the point-in-time universes this dataset has (possibly none). Use it to
        discover an id instead of hard-coding one: the conformance panel and each real
        dataset name their universes differently."""
        return tuple(self._meta.get("universes", ()))

    def members(self, universe_id: str) -> Any:
        """Boolean ``[N]``: membership of a point-in-time universe as known now."""
        known = self.universes()
        if str(universe_id) not in known:
            raise SandboxDataError(
                f"universe '{universe_id}' is not in this dataset; available universes: "
                f"{list(known)}. Discover ids with view.universes() (or take the id as a "
                "parameter) rather than hard-coding one"
            )
        return self.latest(f"member:{universe_id}") > 0.5


def table(name: str, columns: dict[str, Any]) -> None:
    """Return a small table from analysis code: ``columns`` maps a column name to a 1-D
    sequence (numbers or short strings), all of the same length."""
    lim = _table_limits
    if not isinstance(name, str) or not name or len(name) > 80:
        raise ValueError("table name must be a non-empty string of at most 80 characters")
    if not isinstance(columns, dict) or not columns:
        raise ValueError("table columns must be a non-empty dict of column name -> 1-D sequence")
    if len(_tables) >= lim["max_tables"]:
        raise ValueError(f"at most {lim['max_tables']} tables per analysis")
    if len(columns) > lim["max_cols"]:
        raise ValueError(f"at most {lim['max_cols']} columns per table")
    names: list[str] = []
    cols: list[list[Any]] = []
    for key, values in columns.items():
        arr = np.asarray(values)
        if arr.ndim != 1:
            raise ValueError(f"column '{key}' must be 1-D, got shape {arr.shape}")
        if arr.shape[0] > lim["max_rows"]:
            raise ValueError(
                f"column '{key}' has {arr.shape[0]} rows; at most {lim['max_rows']} are returned. "
                "Summarise before returning."
            )
        names.append(str(key)[:80])
        cols.append([_cell(v) for v in arr.tolist()])
    if len({len(c) for c in cols}) != 1:
        raise ValueError("all columns of a table must have the same length")
    _tables.append(
        {"name": name, "columns": names, "rows": [list(r) for r in zip(*cols, strict=True)]}
    )


def _cell(v: Any) -> Any:
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v if abs(v) < 2**53 else str(v)
    if isinstance(v, float):
        return v if v == v and v not in (float("inf"), float("-inf")) else None
    return str(v)[: _table_limits["max_cell_chars"]]


# --------------------------------------------------------------------------- guards


class _Capture:
    """Replacement for stdout/stderr: keeps the first ``limit`` characters."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.parts: list[str] = []
        self.size = 0
        self.truncated = False

    def write(self, text: Any) -> int:
        text = str(text)
        room = self.limit - self.size
        if len(text) > room:
            self.truncated = True
            text = text[: max(room, 0)]
        if text:
            self.parts.append(text)
            self.size += len(text)
        return len(text)

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False

    def take(self) -> tuple[str, bool]:
        out, flag = "".join(self.parts), self.truncated
        self.parts, self.size, self.truncated = [], 0, False
        return out, flag


def _guarded_import(
    name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0
) -> Any:
    allowed = ", ".join(ALLOWED_IMPORTS)
    if level != 0:
        raise ImportError("relative imports are not allowed in the sandbox")
    if name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of '{name}' is not allowed in the sandbox (allowed: {allowed})")
    full = [name] + [f"{name}.{item}" for item in (fromlist or ())]
    for candidate in full:
        for denied in DENIED_NUMPY:
            if candidate == f"numpy.{denied}" or candidate.startswith(f"numpy.{denied}."):
                raise ImportError(f"import of '{candidate}' is not allowed in the sandbox")
    return _real_import(name, globals, locals, fromlist, level)


def _guarded_getattr(obj: Any, name: Any, *default: Any) -> Any:
    if not isinstance(name, str) or name.startswith("_"):
        raise AttributeError("getattr on private or dunder names is not allowed in the sandbox")
    return getattr(obj, name, *default)


_real_import: Any = __import__


def _safe_builtins() -> dict[str, Any]:
    import builtins

    table_ = {k: v for k, v in vars(builtins).items() if k not in REMOVED_BUILTINS}
    table_["__import__"] = _guarded_import
    table_["getattr"] = _guarded_getattr
    return table_


def _under(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == r or path.startswith(r + os.sep) for r in roots)


def _install_audit_hook(scratch: str, read_roots: tuple[str, ...]) -> None:
    """Refuse, process-wide and irrevocably, the operating-system operations custom code
    has no business doing. An audit hook cannot be removed once added; it can still be
    bypassed by native code, which is why this is not the security boundary."""
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    realpath, fsdecode = os.path.realpath, os.fsdecode
    all_read = (*read_roots, scratch)

    def resolve(path: Any) -> str | None:
        if isinstance(path, int):
            return None
        try:
            return realpath(fsdecode(path))
        except (TypeError, ValueError):
            return None

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open":
            path, mode, flags = (*args, None, None, None)[:3]
            target = resolve(path)
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and bool(flags & write_flags)
            )
            if target is None:
                raise PermissionError("sandbox: opening a file descriptor is not allowed")
            if writing and not _under(target, (scratch,)):
                raise PermissionError(f"sandbox: writing outside the scratch directory ({target})")
            if not _under(target, all_read):
                raise PermissionError(
                    f"sandbox: file access outside the scratch directory ({target})"
                )
            return
        if event == "import":
            module, filename = str(args[0]), args[1]
            if module.split(".")[0] in DENIED_MODULES or module.startswith("_test"):
                raise ImportError(f"sandbox: import of '{module}' is not allowed")
            if filename is not None:
                target = resolve(filename)
                if target is None or not _under(target, read_roots):
                    raise ImportError(
                        f"sandbox: import of '{module}' from {filename} is not allowed"
                    )
            return
        if event in ("os.listdir", "os.scandir"):
            target = resolve(args[0] if args and args[0] is not None else ".")
            if target is None or not _under(target, all_read):
                raise PermissionError("sandbox: listing directories outside scratch is not allowed")
            return
        if event.startswith(DENIED_EVENT_PREFIXES):
            raise PermissionError(f"sandbox: operation '{event}' is not allowed")

    sys.addaudithook(hook)


def memory_rlimit_plan(memory: int, *, cgroup_memory: bool, platform: str) -> dict[str, int]:
    """Which kernel memory rlimits this process sets, and to what (bytes).

    * In a container (``cgroup_memory``): none. The memory cgroup limits resident memory.
    * Reduced level on Linux: ``RLIMIT_DATA = memory + DATA_RLIMIT_ALLOWANCE`` and **no**
      ``RLIMIT_AS``. ``RLIMIT_AS`` caps virtual address space, which is not memory: an
      interpreter with numpy loaded maps several times its resident size (shared
      libraries, malloc arenas and thread stacks reserved but untouched), the multiple
      varies with the allocator and BLAS build, and any fixed headroom would be a guess
      that either breaks imports or limits nothing. ``RLIMIT_DATA`` (Linux 4.7 and later)
      counts the heap and private writable mappings, which is what allocations made by the
      custom code grow; a request beyond it fails inside the kernel, so one huge
      allocation in a single C call raises ``MemoryError`` instead of overshooting. The
      allowance covers what the interpreter and numpy hold before custom code runs
      (writable library data, thread stacks). The resident-set watchdog remains the check
      on memory actually touched. On kernels before 4.7 ``RLIMIT_DATA`` covers only the
      ``brk`` heap and the watchdog is the effective limit.
    * Elsewhere (macOS refuses these limits; ADR 0008): the same request is made and the
      refusal ignored; the watchdog is the limit.

    Unverified on Linux as of 2026-12-09 (written on macOS; see the ADR addendum).
    """
    if cgroup_memory:
        return {}
    if platform.startswith("linux"):
        return {"RLIMIT_DATA": memory + DATA_RLIMIT_ALLOWANCE}
    return {"RLIMIT_AS": memory, "RLIMIT_DATA": memory}


def resident_bytes_reader() -> Any:
    """A function returning this process's resident memory in bytes, for the watchdog.

    On Linux it reads the *current* resident set from ``/proc/self/statm`` through a
    descriptor opened now, before the guards forbid opening files. ``ru_maxrss`` cannot be
    used there: it is a peak, and Linux carries the peak of the process that started this
    one across ``exec``. A child started by a host that had grown past the limit would be
    killed at once for memory it never used (seen on Linux CI, 2026-12-10: a fresh child
    reported 1513 MiB while using 7). Where ``/proc`` is missing (macOS) the peak is used;
    it is not inherited there.
    """
    import resource

    try:
        fd = os.open("/proc/self/statm", os.O_RDONLY)
    except OSError:
        unit = 1 if sys.platform == "darwin" else 1024
        return lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    page = os.sysconf("SC_PAGE_SIZE")

    def current() -> int:
        fields = os.pread(fd, 128, 0).split()
        return int(fields[1]) * page

    return current


def _apply_limits(limits: dict[str, Any]) -> None:
    """Resource limits on this process: kernel memory rlimits as planned by
    :func:`memory_rlimit_plan`, a watchdog thread polling the resident set size so a
    memory failure is reported clearly, and CPU, file-size, descriptor and process
    limits."""
    import resource
    import threading
    import time

    memory = int(limits["memory_bytes"])
    plan = memory_rlimit_plan(
        memory, cgroup_memory=bool(limits.get("cgroup_memory")), platform=sys.platform
    )
    for name, value in plan.items():
        res = getattr(resource, name, None)
        if res is None:
            continue
        try:  # noqa: SIM105 (the child keeps its imports minimal)
            resource.setrlimit(res, (value, value))
        except (ValueError, OSError):
            pass
    rss = resident_bytes_reader()

    def watchdog() -> None:
        while True:
            time.sleep(0.02)
            if rss() > memory:
                os.write(2, b"QUANTLAB_SANDBOX_LIMIT memory\n")
                os._exit(EXIT_MEMORY)

    threading.Thread(target=watchdog, daemon=True, name="memory-watchdog").start()

    cpu = int(limits["cpu_seconds"])
    pairs = [
        ("RLIMIT_CPU", (cpu, cpu + 1)),  # SIGXCPU at the soft limit, SIGKILL one second later
        ("RLIMIT_FSIZE", (int(limits["file_bytes"]),) * 2),
        ("RLIMIT_CORE", (0, 0)),
        ("RLIMIT_NOFILE", (int(limits["open_files"]),) * 2),
    ]
    if limits.get("no_new_processes"):
        pairs.append(("RLIMIT_NPROC", (0, 0)))
    for name, value in pairs:
        res = getattr(resource, name, None)
        if res is None:
            continue
        try:
            resource.setrlimit(res, value)
        except (ValueError, OSError) as exc:
            os.write(2, f"sandbox: could not set {name}: {exc}\n".encode())


# --------------------------------------------------------------------------- main loop


def _error(exc: BaseException) -> dict[str, Any]:
    import traceback  # already loaded by _main(), before the guards

    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<custom>"]
    where = f" (line {frames[-1].lineno})" if frames else ""
    return {
        "op": "error",
        "type": type(exc).__name__,
        "message": (str(exc) or type(exc).__name__)[:2000] + where,
    }


def _jsonable_params(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError("DEFAULTS values must be numbers, strings or booleans")


def _digest_state(obj: Any, h: Any, depth: int = 0) -> None:
    """Feed a canonical encoding of a fitted state into hash ``h``, refusing anything that
    is not plain data. Only the digest ever leaves this process."""
    if depth > 32:
        raise TypeError("the fitted state is nested too deeply")
    if obj is None:
        h.update(b"N")
    elif isinstance(obj, (bool, np.bool_)):
        h.update(b"T" if obj else b"F")
    elif isinstance(obj, int):
        h.update(b"i" + str(obj).encode() + b";")
    elif isinstance(obj, float):
        h.update(b"f" + struct.pack("<d", obj))
    elif isinstance(obj, str):
        data = obj.encode("utf-8", "surrogatepass")
        h.update(b"s" + str(len(data)).encode() + b":" + data)
    elif isinstance(obj, (np.ndarray, np.generic)):
        arr = np.asarray(obj)
        if arr.dtype.kind not in "biuf":
            raise TypeError(
                f"arrays in the fitted state must be numeric or boolean, found dtype {arr.dtype}"
            )
        h.update(b"a" + str(arr.dtype).encode() + str(arr.shape).encode() + b":")
        h.update(np.ascontiguousarray(arr).tobytes())
    elif isinstance(obj, (list, tuple)):
        h.update((b"[" if isinstance(obj, list) else b"(") + str(len(obj)).encode() + b":")
        for item in obj:
            _digest_state(item, h, depth + 1)
    elif isinstance(obj, dict):
        if not all(isinstance(k, str) for k in obj):
            raise TypeError("dict keys in the fitted state must be strings")
        h.update(b"{" + str(len(obj)).encode() + b":")
        for key in sorted(obj):
            _digest_state(key, h, depth + 1)
            _digest_state(obj[key], h, depth + 1)
    else:
        raise TypeError(
            "the fitted state must be plain data (None, bool, int, float, str, numpy arrays, "
            f"and lists, tuples or dicts of these); found a {type(obj).__name__}"
        )


def _array_reply(out: Any) -> dict[str, Any]:
    """Describe what custom code returned; the array itself only if it could be valid."""
    if not isinstance(out, np.ndarray):
        return {"op": "result", "type": type(out).__name__}
    reply: dict[str, Any] = {
        "op": "result",
        "type": "ndarray",
        "dtype": str(out.dtype),
        "shape": list(out.shape),
    }
    if out.dtype == np.float64 and out.ndim == 1 and out.size <= 1_000_000:
        reply["array"] = _encode_array(out)
    return reply


def _frozen_spec(spec: Any, proxy: Any) -> Any:
    """The forecast spec as custom model code sees it: a read-only mapping."""
    if not isinstance(spec, dict):
        raise TypeError("spec must be an object")
    inner = {k: proxy(dict(v)) if isinstance(v, dict) else v for k, v in spec.items()}
    return proxy(inner)


def _state_id(msg: dict[str, Any]) -> int:
    value = msg.get("state")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError("state handle must be a non-negative integer")
    return value


def _main() -> None:
    global np, _proto_in, _proto_out
    _proto_in = os.fdopen(os.dup(0), "rb", buffering=0)
    _proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    devnull = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull, 0)
    os.dup2(devnull, 1)
    os.close(devnull)

    init = _recv()
    if init.get("site_path"):
        sys.path.append(str(init["site_path"]))
    else:
        import site

        site.main()
    import hashlib
    import math
    import statistics
    import traceback
    from types import MappingProxyType

    import numpy

    np = numpy
    import numpy.fft
    import numpy.linalg
    import numpy.random  # pre-imported so custom code does not trigger lazy loads

    sys.modules.setdefault("quantlab_sandbox", sys.modules[__name__])
    capture = _Capture(int(init.get("max_text_chars", 20000)))
    sys.stdout = capture  # type: ignore[assignment]
    sys.stderr = capture  # type: ignore[assignment]
    for key in _table_limits:
        if key in init:
            _table_limits[key] = int(init[key])

    scratch = os.path.realpath(os.getcwd())
    mode = init["mode"]
    try:
        code = compile(init["code"], "<custom>", "exec")
    except SyntaxError as exc:
        _send({"op": "error", "type": "SyntaxError", "message": f"{exc.msg} (line {exc.lineno})"})
        return
    _apply_limits(init["limits"])
    if init.get("guards", True):
        roots = tuple(
            os.path.realpath(p)
            for p in (
                os.path.dirname(os.__file__),
                os.path.dirname(os.path.dirname(numpy.__file__)),
            )
        )
        _install_audit_hook(scratch, roots)
        builtins_table: Any = _safe_builtins()
    else:
        import builtins as builtins_table  # container-level tests: the container must hold alone

    namespace: dict[str, Any] = {"__builtins__": builtins_table, "__name__": "custom"}
    del math, statistics, traceback

    if mode == "signal":
        try:
            exec(code, namespace)
            fn = namespace.get("signal")
            if not callable(fn):
                raise TypeError("the code must define a function `signal(view, params)`")
            defaults = namespace.get("DEFAULTS", {})
            if not isinstance(defaults, dict):
                raise TypeError("DEFAULTS must be a dict of parameter name -> default value")
            defaults = {str(k): _jsonable_params(v) for k, v in defaults.items()}
            features = namespace.get("FEATURES", ())
            if isinstance(features, str) or not all(isinstance(f, str) for f in features):
                raise TypeError("FEATURES must be a tuple of feature names")
            doc = namespace.get("__doc__") or fn.__doc__ or ""
        except BaseException as exc:
            _send(_error(exc))
            return
        _send(
            {
                "op": "ready",
                "defaults": defaults,
                "features": [str(f) for f in features],
                "description": str(doc).strip()[:500],
            }
        )
    elif mode == "model":
        try:
            exec(code, namespace)
            if not callable(namespace.get("fit")) or not callable(namespace.get("predict")):
                raise TypeError(
                    "the code must define `fit(view, spec, seed)` and `predict(view, state)`"
                )
            targets = namespace.get("TARGETS", MODEL_TARGETS)
            if isinstance(targets, str) or not all(isinstance(t, str) for t in targets):
                raise TypeError("TARGETS must be a tuple of target names")
            defaults = namespace.get("DEFAULTS", {})
            if not isinstance(defaults, dict):
                raise TypeError("DEFAULTS must be a dict of parameter name -> default value")
            defaults = {str(k): _jsonable_params(v) for k, v in defaults.items()}
            doc = namespace.get("__doc__") or ""
        except BaseException as exc:
            _send(_error(exc))
            return
        _send(
            {
                "op": "ready",
                "targets": [str(t) for t in targets],
                "defaults": defaults,
                "description": str(doc).strip()[:500],
            }
        )
    else:
        _send({"op": "ready"})

    # Fitted states of a custom model, by the handle the host chose. They never leave this
    # process: the host gets a digest. The oldest is dropped beyond ``max_states``.
    states: dict[int, Any] = {}
    max_states = max(1, int(init.get("max_states", 32)))

    while True:
        msg = _recv()
        op = msg.get("op")
        if op == "shutdown":
            return
        try:
            reply: dict[str, Any]
            if op == "call" and mode == "signal":
                reply = _array_reply(namespace["signal"](View(msg["meta"]), dict(msg["params"])))
            elif op == "fit" and mode == "model":
                handle = _state_id(msg)
                seed = msg.get("seed")
                if isinstance(seed, bool) or not isinstance(seed, int):
                    raise TypeError("seed must be an integer")
                state = namespace["fit"](
                    View(msg["meta"]), _frozen_spec(msg.get("spec"), MappingProxyType), seed
                )
                digest = hashlib.sha256()
                _digest_state(state, digest)
                states.pop(handle, None)
                states[handle] = state
                while len(states) > max_states:
                    del states[next(iter(states))]
                reply = {"op": "result", "digest": digest.hexdigest()}
            elif op == "predict" and mode == "model":
                handle = _state_id(msg)
                if handle not in states:
                    raise SandboxDataError(
                        f"no fitted state with handle {handle} in this session (states are "
                        f"per session, and only the {max_states} most recent fits are kept)"
                    )
                reply = _array_reply(namespace["predict"](View(msg["meta"]), states[handle]))
            elif op == "min_history" and mode == "model":
                spec = _frozen_spec(msg.get("spec"), MappingProxyType)
                fn = namespace.get("min_history")
                value = fn(spec) if callable(fn) else namespace.get("MIN_HISTORY", 1)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError("min_history must be an integer number of bars")
                reply = {"op": "result", "value": value}
            elif op == "lookback" and mode == "signal":
                params = dict(msg["params"])
                fn = namespace.get("lookback")
                value = fn(params) if callable(fn) else namespace.get("LOOKBACK", 1)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError("lookback must be an integer number of bars")
                reply = {"op": "result", "value": value}
            elif op == "run" and mode == "analysis":
                _tables.clear()
                capture.take()
                scope = dict(namespace, view=View(msg["meta"]), np=np, table=table)
                exec(code, scope)
                text, truncated = capture.take()
                reply = {
                    "op": "result",
                    "tables": list(_tables),
                    "text": text,
                    "text_truncated": truncated,
                }
            else:
                reply = {"op": "error", "type": "ProtocolError", "message": f"unknown op {op!r}"}
        except BaseException as exc:
            reply = _error(exc)
        _send(reply)


if __name__ == "__main__":
    try:
        _main()
    except BaseException as exc:  # last resort: say why on the real stderr, then die
        os.write(2, f"sandbox child failed: {type(exc).__name__}: {exc}\n".encode()[:2000])
        os._exit(1)
