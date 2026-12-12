# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Custom signals executed in the sandbox, behind the built-in signal contract.

A :class:`SignalSession` owns one live sandbox child holding one piece of custom code.
:class:`SandboxedSignal` is the callable an engine uses: ``(view, params) -> scores[N]``,
exactly like a built-in signal, except that each call is a round trip to the child, which
reads data only by asking this process to serve it from the very ``view`` the engine
passed in. The custom code is never imported or executed in this process.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.specs import ParamValue
from quantlab.sandbox import protocol
from quantlab.sandbox.errors import SandboxContractError
from quantlab.sandbox.runner import IsolationLevel, SandboxSession
from quantlab.sandbox.settings import SandboxLimits, SandboxSettings

FloatArray = NDArray[np.float64]
Params = Mapping[str, ParamValue]
MAX_LOOKBACK_BARS = 100_000
CONTRACT = (
    "`signal(view, params)` must return a numpy float64 array with one score per instrument "
    "(shape [N]); NaN means no opinion"
)


class SignalSession:
    """A running sandbox child for one custom signal. Use as a context manager."""

    def __init__(
        self,
        source: str,
        *,
        settings: SandboxSettings | None = None,
        level: IsolationLevel | None = None,
        limits: SandboxLimits | None = None,
        precheck: bool = True,
        code_hash: str | None = None,
    ) -> None:
        self._session = SandboxSession(
            source, "signal", settings=settings, level=level, limits=limits, precheck=precheck
        )
        self.code_hash = code_hash
        self.defaults: dict[str, ParamValue] = {}
        self.features: tuple[str, ...] = ()
        self.description = ""

    @property
    def level(self) -> IsolationLevel:
        return self._session.level

    def __enter__(self) -> SignalSession:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        try:
            ready = self._session.start()
            defaults, features = ready.get("defaults"), ready.get("features")
            if not isinstance(defaults, dict) or not all(
                isinstance(k, str) and isinstance(v, (bool, int, float, str))
                for k, v in defaults.items()
            ):
                raise SandboxContractError("DEFAULTS must map parameter names to plain values")
            if (
                not isinstance(features, list)
                or len(features) > 50
                or not all(isinstance(f, str) and 0 < len(f) <= 200 for f in features)
            ):
                raise SandboxContractError("FEATURES must be a short tuple of feature names")
        except BaseException:
            self._session.close()
            raise
        self.defaults = dict(defaults)
        self.features = tuple(features)
        self.description = str(ready.get("description", ""))[:500]

    def close(self) -> None:
        self._session.close()

    def lookback(self, params: Params) -> int:
        """Bars of history the signal needs, asked of the code in the sandbox."""
        value = self._session.request({"op": "lookback", "params": dict(params)}).get("value")
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= MAX_LOOKBACK_BARS
        ):
            raise SandboxContractError(
                f"lookback must be an integer between 1 and {MAX_LOOKBACK_BARS}, got {value!r}"
            )
        return value

    def scores(self, view: PITView, params: Params, *, deadline: float | None = None) -> FloatArray:
        """One score per instrument for the decision ``view`` is bound to."""
        n = len(view.instruments)
        msg: dict[str, Any] = {
            "op": "call",
            "params": dict(params),
            "meta": protocol.view_meta(view),
        }
        reply = self._session.request(msg, view=view, deadline=deadline)
        kind, dtype, shape = reply.get("type"), reply.get("dtype"), reply.get("shape")
        if kind != "ndarray":
            raise SandboxContractError(f"{CONTRACT}; it returned a {str(kind)[:80]}")
        if dtype != "float64":
            raise SandboxContractError(f"{CONTRACT}; it returned dtype {str(dtype)[:40]}")
        if shape != [n]:
            raise SandboxContractError(f"{CONTRACT}; it returned shape {shape} for N={n}")
        out = protocol.decode_array(reply.get("array"), max_elements=n)
        if out.shape != (n,):
            raise SandboxContractError(f"{CONTRACT}; the array does not match its declared shape")
        if bool(np.isinf(out).any()):
            raise SandboxContractError(f"{CONTRACT}; it returned infinite scores")
        return out


class SandboxedSignal:
    """A callable with the built-in signal contract that proxies to a sandbox session."""

    def __init__(self, session: SignalSession) -> None:
        self.session = session

    def __call__(self, view: PITView, params: Params) -> FloatArray:
        return self.session.scores(view, params)
