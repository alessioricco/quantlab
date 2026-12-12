# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Host side of the sandbox wire protocol.

Frames are a 4-byte big-endian length followed by UTF-8 JSON, over the child's stdin and
stdout pipes (pipes work with ``--network none``; no socket is involved). Arrays travel as
``{"shape": [...], "b64": base64 of little-endian float64}``.

Everything arriving from the child is untrusted input: frame sizes are bounded, JSON is
type-checked, and a data request may contain only a field name and a lookback.
:func:`serve_request` answers it from the host's own ``PITView``; the child has no field
with which to name a decision time, a dataset, a snapshot or a scope, and any extra field
is refused rather than ignored, so an attempt is visible.
"""

from __future__ import annotations

import base64
import json
import os
import select
import struct
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.errors import QuantlabError
from quantlab.domain.timeutil import to_us
from quantlab.sandbox.errors import SandboxLimitExceeded, SandboxProtocolError

FloatArray = NDArray[np.float64]
MAX_LOOKBACK = 10_000_000
MAX_NAME = 200


class ChildClosed(SandboxProtocolError):
    """The child closed its end of the pipe (it exited or was killed)."""


def encode_array(arr: FloatArray) -> dict[str, Any]:
    data = np.ascontiguousarray(arr, dtype="<f8").tobytes()
    return {"shape": list(arr.shape), "b64": base64.b64encode(data).decode("ascii")}


def decode_array(obj: Any, *, max_elements: int) -> FloatArray:
    """Decode an array sent by the child, checking it is what it claims to be."""
    if not isinstance(obj, dict) or not isinstance(obj.get("b64"), str):
        raise SandboxProtocolError("malformed array from the sandbox")
    shape = obj.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) > 2
        or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in shape)
    ):
        raise SandboxProtocolError("malformed array shape from the sandbox")
    count = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if count > max_elements:
        raise SandboxProtocolError("array from the sandbox is larger than allowed")
    try:
        raw = base64.b64decode(obj["b64"], validate=True)
    except ValueError as exc:
        raise SandboxProtocolError("malformed array encoding from the sandbox") from exc
    if len(raw) != count * 8:
        raise SandboxProtocolError("array from the sandbox does not match its declared shape")
    return np.frombuffer(raw, dtype="<f8").astype(np.float64).reshape(shape)


def _wait(fd: int, deadline: float, *, write: bool) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    ready = (
        select.select([], [fd], [], remaining) if write else select.select([fd], [], [], remaining)
    )
    if not (ready[1] if write else ready[0]):
        raise TimeoutError


def write_frame(fd: int, msg: dict[str, Any], deadline: float) -> None:
    """Send one frame. ``fd`` must be non-blocking, so a child that stops reading cannot
    hang the host past ``deadline``."""
    data = json.dumps(msg, separators=(",", ":"), allow_nan=False).encode("utf-8")
    view = memoryview(struct.pack(">I", len(data)) + data)
    while view:
        _wait(fd, deadline, write=True)
        try:
            written = os.write(fd, view[: 1 << 16])
        except BlockingIOError:
            continue
        except (BrokenPipeError, OSError) as exc:
            raise ChildClosed("the sandbox process closed its input") from exc
        view = view[written:]


def _read_exact(fd: int, n: int, deadline: float) -> bytes:
    chunks: list[bytes] = []
    while n > 0:
        _wait(fd, deadline, write=False)
        chunk = os.read(fd, min(n, 1 << 20))
        if not chunk:
            raise ChildClosed("the sandbox process exited")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def read_frame(fd: int, deadline: float, *, max_bytes: int) -> dict[str, Any]:
    """Read one frame, refusing any larger than ``max_bytes`` before reading its body."""
    (length,) = struct.unpack(">I", _read_exact(fd, 4, deadline))
    if length > max_bytes:
        raise SandboxLimitExceeded(
            "output",
            f"the sandboxed code produced {length} bytes of output in one message; the limit is "
            f"{max_bytes}. Return a summary instead of raw data.",
        )
    try:
        msg = json.loads(_read_exact(fd, length, deadline))
    except ValueError as exc:
        raise SandboxProtocolError("the sandbox sent a frame that is not valid JSON") from exc
    if not isinstance(msg, dict):
        raise SandboxProtocolError("the sandbox sent a frame that is not a JSON object")
    return msg


MEMBER_PREFIX = "member:"


def universe_ids(view: PITView) -> list[str]:
    """Ids of the point-in-time universes in the view's panel (its ``member:<id>``
    fields), sorted. Field names are not data: listing them moves no clock.

    ``PITView`` has no public listing of field names, so this reads the panel through the
    view's private attribute. Host-side code is on the trusted side of the boundary; a
    public ``PITView.field_names`` would be cleaner (suggested to the owner of ``data/``).
    """
    names = getattr(view, "field_names", None)
    if names is None:
        names = getattr(view, "_PITView__panel").field_names  # noqa: B009 (name-mangled)
    return sorted(n[len(MEMBER_PREFIX) :] for n in names if n.startswith(MEMBER_PREFIX))


def view_meta(view: PITView) -> dict[str, Any]:
    """What the child is told about the decision it is asked to make."""
    return {
        "index": view.index,
        "clock_us": to_us(view.clock.now),
        "instruments": list(view.instruments),
        "periods_per_year": view.periods_per_year,
        "universes": universe_ids(view),
    }


def _refuse(reason: str) -> dict[str, Any]:
    return {"ok": False, "error": f"refused: {reason}"}


def serve_request(view: PITView | None, msg: dict[str, Any]) -> dict[str, Any]:
    """Answer one data request from the child out of the host's view, or refuse it.

    The view is bound to one decision time by the host. Clock, scope and lockbox were
    enforced when its panel was loaded, exactly as for built-in signals.
    """
    op = msg.get("op")
    if op not in ("window", "has_field"):
        return _refuse(f"unknown request {op!r}")
    if view is None:
        return _refuse("no data is available outside a decision")
    name = msg.get("name")
    if not isinstance(name, str) or not 0 < len(name) <= MAX_NAME:
        return _refuse("field name must be a short string")
    allowed = {"op", "name", "lookback"} if op == "window" else {"op", "name"}
    extra = sorted(set(msg) - allowed)
    if extra:
        return _refuse(
            f"unexpected field(s) {extra}; sandboxed code cannot choose the decision time, "
            "dataset, snapshot or scope"
        )
    if op == "has_field":
        return {"ok": True, "value": view.has_field(name)}
    lookback = msg.get("lookback")
    if (
        isinstance(lookback, bool)
        or not isinstance(lookback, int)
        or not 1 <= lookback <= MAX_LOOKBACK
    ):
        return _refuse("lookback must be an integer >= 1")
    try:
        window = view.window(name, lookback)
    except (QuantlabError, ValueError) as exc:
        return _refuse(str(exc))
    return {"ok": True, "array": encode_array(window)}
