# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Custom forecasting models executed in the sandbox, behind the engine's ``Forecaster``.

Interface ``model/v1`` (what the model-written code defines)::

    fit(view, spec, seed) -> state
    predict(view, state)  -> float64 numpy array, shape [N]   (NaN = no forecast)

    TARGETS     = ("realised_variance",)   # optional; default: all three targets
    DEFAULTS    = {"lam": 0.94}            # optional hyperparameters, read as spec["params"]
    MIN_HISTORY = 21                       # optional; or min_history(spec) -> int

* ``view`` is the sandbox point-in-time client, the same one custom signals get. Every
  read is served by this process from the engine's own ``PITView`` for that decision
  time. The request has no field for an index, a dataset, a snapshot or a scope.
* ``spec`` is a small read-only mapping: ``target``, ``horizon``, ``forecast_type``,
  ``window``, ``rolling_size``, ``min_train``, ``refit_every``, ``gap`` and ``params``
  (``DEFAULTS`` overlaid with the spec's hyperparameters). It is not the ``ForecastSpec``:
  the model learns nothing about the dataset, the period or the other models.
* ``state`` must be plain data: ``None``, booleans, numbers, strings, numeric numpy arrays,
  and lists, tuples or dicts (string keys) of these.

**Fitted state never crosses the pipe.** ``fit`` runs in the child and its result stays
there, filed under a number this process chose. This process keeps a
:class:`FittedHandle`: that number, the session it belongs to, and a SHA-256 digest of the
state computed by the client (the conformance suite compares digests; nothing can be
reconstructed from one). So the host never unpickles or otherwise interprets an object
built by untrusted code, and a state cannot be replayed into another session. The child
keeps the ``MAX_STATES`` most recent fits of a session; the walk-forward driver uses one
at a time.

One :class:`ModelSession` is one live sandbox child holding one model for one run.
:class:`SandboxedForecaster` is what the engine sees. The custom code is never imported or
executed in this process.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.errors import SpecError
from quantlab.domain.forecast import ForecastSpec
from quantlab.domain.specs import ParamValue
from quantlab.engines.forecast.interface import Forecaster
from quantlab.sandbox import protocol
from quantlab.sandbox.errors import SandboxContractError
from quantlab.sandbox.runner import IsolationLevel, SandboxSession
from quantlab.sandbox.settings import SandboxLimits, SandboxSettings

FloatArray = NDArray[np.float64]
SpecView = dict[str, Any]

TARGETS = ("return", "realised_variance", "direction")
MAX_MIN_HISTORY = 100_000
MAX_STATES = 32
CONTRACT = (
    "`predict(view, state)` must return a numpy float64 array with one forecast per "
    "instrument (shape [N]); NaN means no forecast"
)


def make_spec_view(
    target: str,
    horizon: int,
    *,
    params: Mapping[str, ParamValue],
    window: str = "expanding",
    rolling_size: int | None = None,
    min_train: int = 252,
    refit_every: int = 21,
) -> SpecView:
    """The read-only ``spec`` mapping a custom model receives."""
    return {
        "target": target,
        "horizon": horizon,
        "forecast_type": "probability" if target == "direction" else "point",
        "window": window,
        "rolling_size": rolling_size,
        "min_train": min_train,
        "refit_every": refit_every,
        "gap": horizon,
        "params": dict(params),
    }


def spec_view(spec: ForecastSpec, params: Mapping[str, ParamValue]) -> SpecView:
    """``make_spec_view`` for an engine ``ForecastSpec``: the fields a model may know."""
    return make_spec_view(
        spec.target,
        spec.horizon,
        params=params,
        window=spec.scheme.window,
        rolling_size=spec.scheme.rolling_size,
        min_train=spec.scheme.min_train,
        refit_every=spec.scheme.refit_every,
    )


@dataclass(frozen=True)
class FittedHandle:
    """What the host keeps of a fit: an opaque reference to state held in the child."""

    session: str  # token of the session that holds the state
    state_id: int
    digest: str  # SHA-256 of the state, computed in the child
    target: str
    fit_index: int


class ModelSession:
    """A running sandbox child for one custom model. Use as a context manager."""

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
            source,
            "model",
            settings=settings,
            level=level,
            limits=limits,
            precheck=precheck,
            max_states=MAX_STATES,
        )
        self.code_hash = code_hash
        self.token = uuid.uuid4().hex
        self._next_state = 0
        self.targets: frozenset[str] = frozenset()
        self.defaults: dict[str, ParamValue] = {}
        self.description = ""

    @property
    def level(self) -> IsolationLevel:
        return self._session.level

    def __enter__(self) -> ModelSession:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        try:
            ready = self._session.start()
            targets, defaults = ready.get("targets"), ready.get("defaults")
            if (
                not isinstance(targets, list)
                or not targets
                or len(set(targets)) != len(targets)
                or not all(isinstance(t, str) and t in TARGETS for t in targets)
            ):
                raise SandboxContractError(
                    f"TARGETS must be a non-empty tuple of distinct names from {list(TARGETS)}, "
                    f"got {str(targets)[:200]}"
                )
            if not isinstance(defaults, dict) or not all(
                isinstance(k, str) and isinstance(v, (bool, int, float, str))
                for k, v in defaults.items()
            ):
                raise SandboxContractError("DEFAULTS must map parameter names to plain values")
        except BaseException:
            self._session.close()
            raise
        self.targets = frozenset(targets)
        self.defaults = dict(defaults)
        self.description = str(ready.get("description", ""))[:500]

    def close(self) -> None:
        self._session.close()

    def params(self, given: Mapping[str, ParamValue]) -> dict[str, ParamValue]:
        """``DEFAULTS`` overlaid with a spec's hyperparameters, which must be declared and
        of the declared type."""
        unknown = sorted(set(given) - set(self.defaults))
        if unknown:
            raise SpecError(
                f"custom model has no parameters {unknown}; it takes {sorted(self.defaults)}"
            )
        for key, value in given.items():
            want = type(self.defaults[key])
            ok = (
                isinstance(value, (int, float)) and not isinstance(value, bool)
                if want in (int, float)
                else isinstance(value, want)
            )
            if not ok or (want is int and not isinstance(value, int)):
                raise SpecError(
                    f"parameter '{key}' of the custom model must be {want.__name__}, got {value!r}"
                )
        return {**self.defaults, **given}

    def min_history(self, spec: SpecView) -> int:
        """Bars of history the model needs, asked of the code in the sandbox."""
        value = self._session.request({"op": "min_history", "spec": spec}).get("value")
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= MAX_MIN_HISTORY
        ):
            raise SandboxContractError(
                f"min_history must be an integer between 1 and {MAX_MIN_HISTORY}, got {value!r}"
            )
        return value

    def fit(
        self, view: PITView, spec: SpecView, seed: int, *, deadline: float | None = None
    ) -> FittedHandle:
        """Fit at the decision ``view`` is bound to. The state stays in the child."""
        target = spec.get("target")
        if target not in self.targets:
            raise SpecError(
                f"custom model does not forecast target '{target}' "
                f"(it declares {sorted(self.targets)})"
            )
        state_id = self._next_state
        self._next_state += 1
        msg: dict[str, Any] = {
            "op": "fit",
            "meta": protocol.view_meta(view),
            "spec": spec,
            "seed": int(seed),
            "state": state_id,
        }
        reply = self._session.request(msg, view=view, deadline=deadline)
        digest = reply.get("digest")
        if not isinstance(digest, str) or len(digest) != 64:
            raise SandboxContractError("the sandbox did not acknowledge the fit")
        return FittedHandle(self.token, state_id, digest, str(target), view.index)

    def predict(
        self, view: PITView, handle: FittedHandle, *, deadline: float | None = None
    ) -> FloatArray:
        """One forecast per instrument for the decision ``view`` is bound to."""
        if not isinstance(handle, FittedHandle) or handle.session != self.token:
            raise SandboxContractError(
                "the fitted state does not belong to this sandbox session: a state exists only "
                "inside the session that fitted it"
            )
        n = len(view.instruments)
        msg: dict[str, Any] = {
            "op": "predict",
            "meta": protocol.view_meta(view),
            "state": handle.state_id,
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
            raise SandboxContractError(f"{CONTRACT}; it returned an infinite forecast")
        ok = out[np.isfinite(out)]
        if handle.target == "realised_variance" and bool((ok <= 0.0).any()):
            raise SandboxContractError(
                "a variance forecast must be strictly positive; return NaN where the model has "
                f"no usable forecast (decision index {view.index})"
            )
        if handle.target == "direction" and bool(((ok < 0.0) | (ok > 1.0)).any()):
            raise SandboxContractError(
                "a direction forecast is a probability and must lie in [0, 1] "
                f"(decision index {view.index})"
            )
        return out


class SandboxedForecaster(Forecaster):
    """The engine-side proxy for one configuration of a custom model: ``fit`` and
    ``predict`` are round trips to the sandbox session, and the "state" the engine carries
    between them is a :class:`FittedHandle`. Build it with :func:`sandboxed_forecaster`,
    which sets ``name`` (``custom:<hash>``) and ``supported_targets`` from the session."""

    is_baseline: ClassVar[bool] = False

    def __init__(self, session: ModelSession, params: Mapping[str, ParamValue]) -> None:
        self.session = session
        self.params = session.params(params)

    def min_history(self, spec: ForecastSpec) -> int:
        return self.session.min_history(spec_view(spec, self.params))

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> FittedHandle:
        return self.session.fit(view, spec_view(spec, self.params), seed)

    def predict(self, view: PITView, state: Any) -> FloatArray:
        return self.session.predict(view, state)


def sandboxed_forecaster(
    code_hash: str, session: ModelSession, params: Mapping[str, ParamValue] | None = None
) -> SandboxedForecaster:
    """The ``Forecaster`` an engine uses for ``custom:<code_hash>`` with these
    hyperparameters. Several may share one session (one per ``ModelRef``)."""
    if session.code_hash != code_hash:
        raise SpecError("the sandbox session does not hold the requested custom model")
    cls = type(
        "SandboxedForecaster",
        (SandboxedForecaster,),
        {
            "name": f"custom:{code_hash}",
            "description": session.description or f"custom model {code_hash[:12]}",
            "supported_targets": frozenset(session.targets),
        },
    )
    return cls(session, params or {})
