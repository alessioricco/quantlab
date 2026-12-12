# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Conformance suite for custom signals. Everything here runs the candidate in the sandbox
on synthetic data; nothing touches real data, so nothing is a trial.

Checks, in order (the first failure stops the suite):

1. ``static``: the pre-check accepts the code.
2. ``loads``: it starts in the sandbox, defines ``signal`` and valid metadata.
3. ``executes`` / ``output_contract``: at every decision of a synthetic panel, including
   the first bars where history is short, it returns float64 scores of shape ``[N]``.
4. ``runtime_budget``: all runs finish inside the budget.
5. ``not_all_nan``: it has an opinion at least once after its lookback.
6. ``deterministic``: a second, fresh process, started in a later wall-clock second, gives
   bit-identical scores (catches unseeded randomness and use of the wall clock).
7. ``no_lookahead``: the perturbation test. All data after a cut is replaced and the signal
   re-run; scores at every decision up to the cut must be bit-identical.

One warning, which does not fail the suite: ``ignores the data``. The perturbed panel has
the same dates as the base panel and different data after the cut. A candidate whose
output after the cut is bit-identical on both does not read the data there: it is a
constant, or a function of the calendar date alone. Calendar effects are legitimate
hypotheses, so this is recorded in the report (``warnings``) for the person registering
the code to confirm, not refused.

The wall clock. The pre-check refuses the spellings that read it (``.now()`` calls,
``today``/``utcnow``, ``datetime64``, the date strings "now" and "today") and the client's
clock object disables its own wall-clock constructors. That is not a proof that no wall
clock is reachable: numpy resolves "now" in C with no hook, and a string built at run time
passes any static check (``tests/sandbox/test_sandbox_conformance.py`` keeps such a
candidate and shows this suite rejects it). So the repeat run for check 6 is still started
in a later wall-clock second than the first.

Universe membership. The panel carries one point-in-time universe, ``CONFORMANCE_UNIVERSE``
(instruments join and leave, and one membership depends on past returns), so a signal that
uses ``view.members(...)`` can be tested. Real datasets name their universes differently:
custom code must discover the id with ``view.universes()`` or take it as a parameter. A
hard-coded id that the panel does not have fails ``executes`` with a message saying so.

On check 7. The sandbox client cannot serve a row later than the decision, so a custom
signal cannot look ahead by indexing. The perturbation test therefore guards the whole
chain (host serving, client, candidate) rather than the candidate's arithmetic alone: it
fails if future information reaches the scores by any route, including a feature that was
mis-stamped upstream or a defect in the sandbox itself.

Limits of the suite: it runs the default parameters only, on a small panel with no missing
bars. It shows the code honours the contract; it says
nothing about whether the signal is any good.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import Panel, synthetic_panel
from quantlab.sandbox.errors import (
    SandboxCodeError,
    SandboxContractError,
    SandboxError,
    SandboxLimitExceeded,
)
from quantlab.sandbox.precheck import check_source
from quantlab.sandbox.runner import IsolationLevel, resolve_level
from quantlab.sandbox.settings import SandboxSettings
from quantlab.sandbox.signals import SignalSession

FloatArray = NDArray[np.float64]
PanelBuilder = Callable[[FloatArray, tuple[str, ...]], Panel]

N_ASSETS = 6
MIN_BARS = 72
MAX_CONFORMANCE_LOOKBACK = 1500
SEED = 20261209
#: Id of the point-in-time universe in the conformance panel (field ``member:main``).
CONFORMANCE_UNIVERSE = "main"
IGNORES_DATA = (
    "ignores the data: the output after bar {cut} is bit-identical on two panels with the same "
    "dates and different data, so it is a constant or a function of the calendar date alone. "
    "Calendar effects are legitimate hypotheses; confirm this is what you meant"
)


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ConformanceReport:
    passed: bool
    checks: tuple[Check, ...]
    isolation_level: str
    defaults: dict[str, Any]
    features: tuple[str, ...]
    description: str
    lookback: int | None
    seconds: float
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
            "defaults": self.defaults,
            "features": list(self.features),
            "description": self.description,
            "lookback": self.lookback,
            "seconds": round(self.seconds, 3),
            "warnings": list(self.warnings),
        }


def conformance_membership(ret: FloatArray) -> FloatArray:
    """Membership ``[T, N]`` (1.0 / 0.0) of the conformance universe; row ``t`` depends on
    returns up to ``t`` only. Instrument 0 joins after the first eighth of the panel,
    instrument 1 leaves after three quarters, instrument 2 is a member while its return
    over the last five bars is not below the cross-sectional median (so it joins and leaves
    with the data, and differently once the data are perturbed); the rest are always in."""
    n_bars, n = ret.shape
    member = np.ones((n_bars, n))
    if n >= 1:
        member[: max(1, n_bars // 8), 0] = 0.0
    if n >= 2:
        member[(3 * n_bars) // 4 :, 1] = 0.0
    if n >= 3:
        padded = np.vstack([np.zeros((4, n)), np.nan_to_num(ret)])
        trailing = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0).sum(axis=-1)
        member[:, 2] = (trailing[:, 2] >= np.median(trailing, axis=1)).astype(np.float64)
    return member


def default_panel(ret: FloatArray, features: tuple[str, ...]) -> Panel:
    """A synthetic panel whose features are causal (row t depends on returns up to t only),
    with the point-in-time universe ``CONFORMANCE_UNIVERSE``."""
    rng = np.random.default_rng(SEED + 1)
    noise = rng.standard_normal((len(features), *ret.shape))
    feats = {name: 50.0 * ret + noise[i] for i, name in enumerate(features)}
    feats[f"member:{CONFORMANCE_UNIVERSE}"] = conformance_membership(ret)
    return synthetic_panel(ret, features=feats, dataset="conformance")


def wait_for_next_wall_second(since_second: int, deadline: float) -> None:
    """Return once the wall clock shows a later second than ``since_second`` (or at the
    deadline). numpy's "now" ticks once a second; see the module docstring for why a wall
    clock must still be assumed reachable."""
    while int(time.time()) == since_second and time.monotonic() < deadline:
        time.sleep(0.02)


def signal_scores(
    session: SignalSession,
    panel: Panel,
    params: dict[str, Any],
    *,
    deadline: float | None = None,
) -> FloatArray:
    """Scores ``[T, N]`` of a sandboxed signal at every decision of a panel."""
    out = np.full((panel.n_times, panel.n_instruments), np.nan)
    for t in range(panel.n_times):
        out[t] = session.scores(panel.view(t), params, deadline=deadline)
    return out


def _same(a: FloatArray, b: FloatArray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))


def run_conformance(
    source: str,
    *,
    settings: SandboxSettings | None = None,
    level: IsolationLevel | None = None,
    panel_builder: PanelBuilder | None = None,
    budget_seconds: float | None = None,
) -> ConformanceReport:
    """Run the suite. Raises :class:`SandboxUnavailable` if no isolation level may be used;
    every other outcome, including a rejected candidate, is a report."""
    settings = settings or SandboxSettings()
    used = resolve_level(settings, level)
    build = panel_builder or default_panel
    budget = settings.conformance_budget_seconds if budget_seconds is None else budget_seconds
    began = time.monotonic()
    deadline = began + budget
    checks: list[Check] = []
    warnings: list[str] = []
    meta: dict[str, Any] = {"defaults": {}, "features": (), "description": "", "lookback": None}

    def report() -> ConformanceReport:
        return ConformanceReport(
            passed=all(c.passed for c in checks),
            checks=tuple(checks),
            isolation_level=used,
            defaults=meta["defaults"],
            features=meta["features"],
            description=meta["description"],
            lookback=meta["lookback"],
            seconds=time.monotonic() - began,
            warnings=tuple(warnings),
        )

    def fail(name: str, detail: str) -> ConformanceReport:
        checks.append(Check(name, False, detail))
        return report()

    def classify(exc: SandboxError) -> ConformanceReport:
        if isinstance(exc, SandboxLimitExceeded):
            if exc.limit in ("wall", "budget", "cpu"):
                return fail("runtime_budget", f"exceeded the runtime budget of {budget:g} s: {exc}")
            return fail("resource_limits", str(exc))
        if isinstance(exc, SandboxContractError):
            return fail("output_contract", str(exc))
        if isinstance(exc, SandboxCodeError):
            return fail(
                "executes",
                f"{exc} (a signal must also cope with the first bars, where the window is "
                "shorter than its lookback, by returning NaN)",
            )
        return fail("executes", str(exc))

    problems = check_source(source, "signal")
    if problems:
        return fail("static", "; ".join(problems))
    checks.append(Check("static", True, "pre-check passed"))

    limits = settings.signal_limits().with_(
        cpu_seconds=max(2, int(budget) + 1), wall_seconds=min(settings.wall_seconds, budget)
    )

    def session() -> SignalSession:
        return SignalSession(source, settings=settings, level=used, limits=limits, precheck=False)

    try:
        with session() as first:
            meta.update(
                defaults=dict(first.defaults),
                features=first.features,
                description=first.description,
            )
            params = dict(first.defaults)
            lookback = first.lookback(params)
            meta["lookback"] = lookback
            if lookback > MAX_CONFORMANCE_LOOKBACK:
                return fail(
                    "loads",
                    f"default lookback {lookback} is longer than the conformance suite supports "
                    f"({MAX_CONFORMANCE_LOOKBACK})",
                )
            checks.append(
                Check("loads", True, f"lookback {lookback}, features {list(first.features)}")
            )

            n_bars = max(MIN_BARS, 2 * lookback + 32)
            cut = lookback + (n_bars - lookback) // 2
            rng = np.random.default_rng(SEED)
            ret = 0.01 * rng.standard_normal((n_bars, N_ASSETS))
            perturbed = ret.copy()
            perturbed[cut + 1 :] = 0.03 * rng.standard_normal((n_bars - cut - 1, N_ASSETS)) + 0.01
            base_panel, other_panel = build(ret, first.features), build(perturbed, first.features)
            base = signal_scores(first, base_panel, params, deadline=deadline)
            base_second = int(time.time())
        checks.append(Check("executes", True, f"{n_bars} decisions on a {N_ASSETS}-asset panel"))
        checks.append(
            Check("output_contract", True, "float64 scores of shape [N] at every decision")
        )

        if not bool(np.isfinite(base[lookback:]).any()):
            return fail(
                "not_all_nan",
                "every score was NaN, even after the lookback: the signal never has an opinion",
            )
        checks.append(Check("not_all_nan", True, "finite scores after the lookback"))

        with session() as third:
            moved = signal_scores(third, other_panel, params, deadline=deadline)
        wait_for_next_wall_second(base_second, deadline)
        with session() as second:
            again = signal_scores(second, base_panel, params, deadline=deadline)
        if not _same(base, again):
            return fail(
                "deterministic",
                "two runs on identical data gave different scores; remove unseeded randomness "
                "and any dependence on wall-clock time or iteration order of sets",
            )
        checks.append(Check("deterministic", True, "two fresh processes agree bit for bit"))
        if not _same(base[: cut + 1], moved[: cut + 1]):
            same_row = np.all((base == moved) | (np.isnan(base) & np.isnan(moved)), axis=1)
            bad = int(np.flatnonzero(~same_row)[0])
            return fail(
                "no_lookahead",
                f"changing data after bar {cut} changed the scores at bar {bad}: the signal uses "
                "information that was not available at decision time",
            )
        checks.append(
            Check("no_lookahead", True, f"scores up to bar {cut} unchanged by later data")
        )
        if _same(base[cut + 1 :], moved[cut + 1 :]):
            warnings.append(IGNORES_DATA.format(cut=cut))
    except SandboxError as exc:
        return classify(exc)
    checks.append(
        Check("runtime_budget", True, f"{time.monotonic() - began:.2f} s of {budget:g} s")
    )
    return report()
