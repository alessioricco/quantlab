# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Conformance suite for custom forecasting models (interface ``model/v1``).

The suite runs the candidate through the engine's own walk-forward driver
(``quantlab.engines.forecast.driver.run_forecast_eval``), behind the same proxy a real
forecast run uses (:class:`~quantlab.sandbox.models.SandboxedForecaster`), on a small
synthetic panel. What passes here is therefore the code path a run will take, not an
imitation of it.

Checks, in order (the first failure stops the suite):

1. ``static``: the pre-check for interface ``model`` (``fit(view, spec, seed)`` and
   ``predict(view, state)`` defined, no forbidden imports, attributes or wall-clock
   spellings).
2. ``loads``: the code starts in the sandbox and declares usable ``TARGETS``,
   ``DEFAULTS`` and a history length (``MIN_HISTORY`` or ``min_history(spec)``) no longer
   than the suite supports.
3. ``executes``: for every declared target, a walk-forward run at the default parameters
   (horizon 2, a refit every ``REFIT`` decisions) finishes; the fitted state is plain data.
4. ``output_contract``: every forecast is a float64 array of shape ``[N]``, finite or NaN,
   strictly positive for a variance, inside ``[0, 1]`` for a direction probability.
5. ``not_all_nan``: the model forecasts something for every declared target.
6. ``deterministic``: a fresh process, started in a later wall-clock second, gives
   bit-identical forecasts (catches unseeded randomness and the wall clock).
7. ``no_lookahead``: the perturbation test. All returns after a cut are replaced and the
   run repeated; forecasts at every decision up to the cut must be bit-identical. The cut
   leaves refits on both sides, so state fitted before the cut and state fitted after it
   are both exercised.
8. ``runtime_budget``: the whole suite fits in ``model_conformance_budget_seconds``.

One warning, which does not fail: ``ignores the data`` (as for signals): forecasts after
the cut identical on both panels.

Limits: default parameters only; a small panel without missing bars; nothing here says
whether the model forecasts well. That is what an evaluation against a benchmark is for.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import Panel
from quantlab.domain.errors import QuantlabError
from quantlab.domain.forecast import ForecastSpec, ModelRef
from quantlab.engines.forecast.driver import NothingToScore, run_forecast_eval
from quantlab.engines.forecast.interface import Forecaster, ForecastError
from quantlab.models import registry as model_registry
from quantlab.sandbox import model_store
from quantlab.sandbox.conformance import (
    N_ASSETS,
    SEED,
    Check,
    default_panel,
    wait_for_next_wall_second,
)
from quantlab.sandbox.errors import (
    SandboxCodeError,
    SandboxContractError,
    SandboxError,
    SandboxLimitExceeded,
)
from quantlab.sandbox.models import ModelSession, make_spec_view, sandboxed_forecaster
from quantlab.sandbox.precheck import check_source
from quantlab.sandbox.runner import IsolationLevel, resolve_level
from quantlab.sandbox.settings import SandboxSettings

FloatArray = NDArray[np.float64]
PanelBuilder = Callable[[FloatArray, tuple[str, ...]], Panel]

HORIZON = 2
REFIT = 10
MIN_TRAIN = 30
EVALUATED = 80  # decisions evaluated per target
MAX_CONFORMANCE_HISTORY = 1500
BENCHMARK = {"return": "zero", "realised_variance": "random_walk", "direction": "climatology"}
IGNORES_DATA = (
    "ignores the data: forecasts after bar {cut} are bit-identical on two panels with the same "
    "dates and different data; confirm this is what you meant"
)


@dataclass(frozen=True)
class ModelConformanceReport:
    passed: bool
    checks: tuple[Check, ...]
    isolation_level: str
    targets: tuple[str, ...] = ()
    defaults: dict[str, Any] = field(default_factory=dict)
    min_history: dict[str, int] = field(default_factory=dict)
    description: str = ""
    seconds: float = 0.0
    warnings: tuple[str, ...] = ()

    @property
    def failure(self) -> Check | None:
        return next((c for c in self.checks if not c.passed), None)

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail} for c in self.checks
            ],
            "isolation_level": self.isolation_level,
            "targets": list(self.targets),
            "defaults": dict(self.defaults),
            "min_history": dict(self.min_history),
            "description": self.description,
            "seconds": round(self.seconds, 3),
            "warnings": list(self.warnings),
        }


def conformance_spec(target: str, reference: str, min_train: int) -> ForecastSpec:
    return ForecastSpec(
        dataset="conformance",
        period={"start": "1970-01-01", "end": "2100-01-01"},  # type: ignore[arg-type]
        target=target,  # type: ignore[arg-type]
        horizon=HORIZON,
        forecast_type="probability" if target == "direction" else "point",  # type: ignore[arg-type]
        models=(ModelRef(name=BENCHMARK[target]), ModelRef(name=reference)),
        benchmark=BENCHMARK[target],
        scheme={"min_train": min_train, "refit_every": REFIT},  # type: ignore[arg-type]
        mcs_n_boot=100,
        seed=SEED,
    )


def model_forecasts(
    session: ModelSession, code_hash: str, panel: Panel, specs: dict[str, ForecastSpec]
) -> dict[str, FloatArray]:
    """The candidate's forecasts ``[decisions, N]`` for each target, from the driver."""
    out: dict[str, FloatArray] = {}
    for target, spec in specs.items():
        bench, custom = spec.models
        forecasters: dict[str, Forecaster] = {
            bench.key: model_registry.build(bench),
            custom.key: sandboxed_forecaster(code_hash, session),
        }
        result = run_forecast_eval(panel, spec, forecasters)
        out[target] = result.forecasts[custom.key]
    return out


def _same(a: dict[str, FloatArray], b: dict[str, FloatArray], rows: slice | None = None) -> bool:
    for k in a:
        x, y = (a[k], b[k]) if rows is None else (a[k][rows], b[k][rows])
        if x.shape != y.shape or not bool(np.array_equal(x, y, equal_nan=True)):
            return False
    return True


def run_model_conformance(
    source: str,
    *,
    settings: SandboxSettings | None = None,
    level: IsolationLevel | None = None,
    panel_builder: PanelBuilder | None = None,
    budget_seconds: float | None = None,
) -> ModelConformanceReport:
    """Run the suite. Raises :class:`SandboxUnavailable` if no isolation level may be used;
    every other outcome, including a rejected candidate, is a report."""
    settings = settings or SandboxSettings()
    used = resolve_level(settings, level)
    build = panel_builder or default_panel
    budget = settings.model_conformance_budget_seconds if budget_seconds is None else budget_seconds
    began = time.monotonic()
    deadline = began + budget
    digest = model_store.code_hash(source)
    reference = f"custom:{digest}"
    checks: list[Check] = []
    warnings: list[str] = []
    meta: dict[str, Any] = {"targets": (), "defaults": {}, "min_history": {}, "description": ""}

    def report() -> ModelConformanceReport:
        return ModelConformanceReport(
            passed=bool(checks) and all(c.passed for c in checks),
            checks=tuple(checks),
            isolation_level=used,
            targets=tuple(meta["targets"]),
            defaults=dict(meta["defaults"]),
            min_history=dict(meta["min_history"]),
            description=meta["description"],
            seconds=time.monotonic() - began,
            warnings=tuple(warnings),
        )

    def fail(name: str, detail: str) -> ModelConformanceReport:
        checks.append(Check(name, False, detail))
        return report()

    def over_budget() -> bool:
        return time.monotonic() > deadline

    def classify(exc: Exception) -> ModelConformanceReport:
        if isinstance(exc, SandboxLimitExceeded):
            if exc.limit in ("wall", "budget", "cpu"):
                return fail("runtime_budget", f"exceeded the runtime budget of {budget:g} s: {exc}")
            return fail("resource_limits", str(exc))
        if isinstance(exc, SandboxContractError):
            return fail("output_contract", str(exc))
        if isinstance(exc, SandboxCodeError):
            return fail(
                "executes",
                f"{exc} (a model must cope with a short history by returning NaN, and its "
                "fitted state must be plain data)",
            )
        if isinstance(exc, NothingToScore):
            return fail(
                "not_all_nan",
                f"the model never forecasts anything that can be scored ({exc})",
            )
        if isinstance(exc, ForecastError):  # the driver's own checks on shape, sign, range
            return fail("output_contract", str(exc))
        if isinstance(exc, (SandboxError, QuantlabError)):
            return fail("executes", str(exc))
        raise exc

    problems = check_source(source, "model")
    if problems:
        return fail("static", "; ".join(problems))
    checks.append(Check("static", True, "pre-check passed"))

    limits = settings.signal_limits().with_(
        cpu_seconds=max(2, int(budget) + 1), wall_seconds=min(settings.wall_seconds, budget)
    )

    def session() -> ModelSession:
        return ModelSession(
            source, settings=settings, level=used, limits=limits, precheck=False, code_hash=digest
        )

    first = session()
    try:
        first.start()
    except (SandboxContractError, SandboxCodeError) as exc:
        return fail("loads", str(exc))
    except Exception as exc:  # classified, or re-raised
        return classify(exc)
    try:
        with contextlib.closing(first):
            try:
                targets = tuple(sorted(first.targets))
                meta.update(
                    targets=targets, defaults=dict(first.defaults), description=first.description
                )
                params = first.params({})
                history: dict[str, int] = {}
                for target in targets:
                    history[target] = first.min_history(
                        make_spec_view(target, HORIZON, params=params)
                    )
            except (SandboxContractError, SandboxCodeError) as exc:
                return fail("loads", str(exc))
            meta["min_history"] = history
            longest = max(history.values())
            if longest > MAX_CONFORMANCE_HISTORY:
                return fail(
                    "loads",
                    f"min_history {longest} is longer than the conformance suite supports "
                    f"({MAX_CONFORMANCE_HISTORY})",
                )
            checks.append(Check("loads", True, f"targets {list(targets)}, min_history {history}"))

            min_train = max(MIN_TRAIN, longest)
            n_bars = min_train + EVALUATED + HORIZON
            first_decision = min_train - 1
            # Leave three refits before the cut and at least two after it.
            cut = first_decision + 3 * REFIT + REFIT // 2
            rng = np.random.default_rng(SEED)
            ret = 0.01 * rng.standard_normal((n_bars, N_ASSETS))
            perturbed = ret.copy()
            perturbed[cut + 1 :] = 0.03 * rng.standard_normal((n_bars - cut - 1, N_ASSETS)) + 0.01
            base_panel, other_panel = build(ret, ()), build(perturbed, ())
            specs = {t: conformance_spec(t, reference, min_train) for t in targets}
            base = model_forecasts(first, digest, base_panel, specs)
            base_second = int(time.time())
        if over_budget():
            return fail("runtime_budget", f"the first run alone took longer than {budget:g} s")
        checks.append(
            Check(
                "executes",
                True,
                f"{EVALUATED + 1} decisions per target on a {N_ASSETS}-asset panel, refit every "
                f"{REFIT}",
            )
        )
        checks.append(
            Check(
                "output_contract",
                True,
                "float64 forecasts of shape [N], in range for each target, at every decision",
            )
        )
        empty = [t for t, f in base.items() if not bool(np.isfinite(f).any())]
        if empty:
            return fail(
                "not_all_nan",
                f"every forecast was NaN for target(s) {empty}: the model never forecasts them",
            )
        checks.append(Check("not_all_nan", True, "finite forecasts for every declared target"))

        with session() as third:
            moved = model_forecasts(third, digest, other_panel, specs)
        wait_for_next_wall_second(base_second, deadline)
        with session() as second:
            again = model_forecasts(second, digest, base_panel, specs)
        if over_budget():
            return fail("runtime_budget", f"the suite took longer than {budget:g} s")
        if not _same(base, again):
            return fail(
                "deterministic",
                "two runs on identical data gave different forecasts; remove unseeded randomness "
                "(use the seed `fit` receives) and any dependence on the wall clock",
            )
        checks.append(Check("deterministic", True, "two fresh processes agree bit for bit"))
        # Row j of a forecast array is decision first_decision + j.
        upto = slice(0, cut - first_decision + 1)
        if not _same(base, moved, upto):
            target = next(t for t in base if not _same({t: base[t]}, {t: moved[t]}, upto))
            a, b = base[target][upto], moved[target][upto]
            row = np.all((a == b) | (np.isnan(a) & np.isnan(b)), axis=1)
            bad = first_decision + int(np.flatnonzero(~row)[0])
            return fail(
                "no_lookahead",
                f"changing data after bar {cut} changed the '{target}' forecast at bar {bad}: the "
                "model uses information that was not available at decision time",
            )
        checks.append(
            Check("no_lookahead", True, f"forecasts up to bar {cut} unchanged by later data")
        )
        after = slice(cut - first_decision + 1, None)
        if _same(base, moved, after):
            warnings.append(IGNORES_DATA.format(cut=cut))
    except Exception as exc:  # classified, or re-raised
        return classify(exc)
    checks.append(
        Check("runtime_budget", True, f"{time.monotonic() - began:.2f} s of {budget:g} s")
    )
    return report()
