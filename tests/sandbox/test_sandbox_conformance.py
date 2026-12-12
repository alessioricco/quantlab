# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The conformance suite for custom signals.

Three tests below are about look-ahead, and each catches a different failure:

* ``test_lookahead_through_an_indexing_mistake_fails_loudly``: the classic bug, code that
  indexes one row past "today". Through the sandbox client there is no such row, so the
  bug cannot leak; it raises, and conformance rejects the signal (check ``executes``).
* ``test_perturbation_probe_rejects_a_signal_fed_future_data``: the perturbation test
  itself. Because the client cannot serve future rows, the only way future information can
  reach a sandboxed signal is from outside the candidate's own indexing: data stamped as
  known too early, or a defect in the serving chain. The test plants exactly that (a
  feature carrying tomorrow's return, mis-stamped as known today) and shows the probe
  catches a signal that uses it (check ``no_lookahead``).
* ``test_leaky_feature_with_honest_knowledge_time_earns_nothing``: the same
  future-encoding feature, this time stored with its honest knowledge time and read
  through ``load_panel``. The signal that reads it gets only what was knowable, so it
  cannot cheat: its scores are yesterday's news and carry no information about tomorrow.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from researchkit import make_ctx
from sandboxkit import FEATURE_SIGNAL, REVERSAL

from quantlab.data.pit import EXPLORATION, Panel, load_panel, synthetic_panel
from quantlab.data.synthetic.worlds import leaky_world
from quantlab.domain.timeutil import parse_utc
from quantlab.engines.backtest.signals import SIGNALS
from quantlab.sandbox.conformance import run_conformance, signal_scores
from quantlab.sandbox.errors import SandboxUnavailable
from quantlab.sandbox.settings import SandboxSettings
from quantlab.sandbox.signals import SignalSession


def _signal(body: str, header: str = "") -> str:
    lines = "\n".join("    " + line for line in body.strip().splitlines())
    return f"import numpy as np\n{header}\ndef signal(view, params):\n{lines}\n"


def _failed(report) -> tuple[str, str]:
    assert not report.passed
    assert report.failure is not None
    return report.failure.name, report.failure.detail


def test_accepts_a_correct_signal_equal_to_the_builtin_reversal(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    report = run_conformance(REVERSAL, settings=settings, level=level)  # type: ignore[arg-type]
    assert report.passed, report.as_dict()
    assert [c.name for c in report.checks] == [
        "static",
        "loads",
        "executes",
        "output_contract",
        "not_all_nan",
        "deterministic",
        "no_lookahead",
        "runtime_budget",
    ]
    assert report.isolation_level == level
    assert (report.defaults, report.lookback, report.features) == ({"lookback": 5}, 5, ())
    assert report.description.startswith("Minus the compounded return")
    # Same scores, bit for bit, as the built-in signal on the same panel.
    builtin = SIGNALS["reversal"].fn
    with SignalSession(REVERSAL, settings=settings, level=level) as s:  # type: ignore[arg-type]
        custom = signal_scores(s, panel, {"lookback": 5})
    expected = np.array([builtin(panel.view(t), {"lookback": 5}) for t in range(panel.n_times)])
    np.testing.assert_array_equal(custom, expected)
    assert np.isnan(custom[:4]).all()
    assert np.isfinite(custom[4:]).all()


def test_lookahead_through_an_indexing_mistake_fails_loudly(settings: SandboxSettings) -> None:
    # Meant "the return after today": on a full array that is row index+1. The window ends
    # at today, so the row does not exist.
    source = _signal("w = view.window('ret', 10_000)\nreturn w[view.index + 1]")
    name, detail = _failed(run_conformance(source, settings=settings))
    assert name == "executes"
    assert "IndexError" in detail


def test_perturbation_probe_rejects_a_signal_fed_future_data(settings: SandboxSettings) -> None:
    def mis_stamped(ret: np.ndarray, features: tuple[str, ...]) -> Panel:
        fwd = np.vstack([ret[1:], np.zeros((1, ret.shape[1]))])  # row t holds the return of t+1
        return synthetic_panel(ret, features={"fwd_ret": fwd})  # ... and is "known" at t

    source = FEATURE_SIGNAL.format(name="fwd_ret")
    name, detail = _failed(run_conformance(source, settings=settings, panel_builder=mis_stamped))
    assert name == "no_lookahead"
    assert "not available at decision time" in detail
    # The same code on a causal feature passes: the probe objects to the leak, not the code.
    assert run_conformance(source, settings=settings).passed


def test_leaky_feature_with_honest_knowledge_time_earns_nothing(
    tmp_path: Path, settings: SandboxSettings, level: str
) -> None:
    ctx = make_ctx(tmp_path)
    world = leaky_world(seed=3, n_assets=8, n_days=260)
    world.write(ctx.store)
    end = ctx.store.holdout_start("syn_leaky").date().isoformat()
    panel = load_panel(
        ctx.store,
        "syn_leaky",
        start=parse_utc("2000-01-01"),
        end=parse_utc(end),
        features=["leak"],
        scope=EXPLORATION,
    )
    ret = world.arrays["ret"][: panel.n_times + 1]
    with SignalSession(FEATURE_SIGNAL.format(name="leak"), settings=settings, level=level) as s:  # type: ignore[arg-type]
        scores = signal_scores(s, panel, {})
    t = np.arange(1, panel.n_times - 1)
    # What the sandboxed signal saw at t is the return of day t: already history.
    np.testing.assert_allclose(scores[t], ret[t])
    # Read naively by event time the feature IS tomorrow's return (a perfect forecast) ...
    assert not np.allclose(scores[t], ret[t + 1])
    # ... but what the signal actually got says nothing about it.
    ic = np.corrcoef(scores[t].ravel(), ret[t + 1].ravel())[0, 1]
    assert abs(ic) < 0.08, ic


@pytest.mark.parametrize(
    ("label", "source"),
    [
        (
            "unseeded rng",
            _signal("return np.random.default_rng().standard_normal(len(view.instruments))"),
        ),
        (
            # A wall-clock read that no static check can see: the string is built at run
            # time and numpy resolves it in C.
            "wall clock built at run time",
            _signal(
                "now = np.array('no' + 'w', dtype='M8[ns]').astype('int64')\nreturn np.full(len(view.instruments), float(now % 1_000_000_007))"
            ),
        ),
    ],
)
def test_rejects_non_determinism(label: str, source: str, settings: SandboxSettings) -> None:
    name, detail = _failed(run_conformance(source, settings=settings))
    assert name == "deterministic", (label, detail)
    assert "unseeded randomness" in detail


@pytest.mark.parametrize(
    "line",
    [
        "now = np.datetime64('now', 'ns').astype('int64')",
        "now = np.array('today', dtype='M8[D]').astype('int64')",
        "now = view.clock.now.now()",
    ],
)
def test_wall_clock_spellings_are_refused_before_anything_runs(
    line: str, settings: SandboxSettings
) -> None:
    source = _signal(f"{line}\nreturn np.zeros(len(view.instruments))")
    name, detail = _failed(run_conformance(source, settings=settings))
    assert name == "static", detail
    assert "wall clock" in detail


def test_seeded_randomness_is_accepted(settings: SandboxSettings) -> None:
    source = _signal(
        "return view.latest('ret') + 1e-6 * np.random.default_rng(7).standard_normal(len(view.instruments))"
    )
    assert run_conformance(source, settings=settings).passed


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("return np.zeros(len(view.instruments) + 1)", "returned shape [7] for N=6"),
        ("return np.zeros((len(view.instruments), 1))", "returned shape [6, 1]"),
        ("return np.zeros(len(view.instruments), dtype=np.int64)", "returned dtype int64"),
        ("return np.zeros(len(view.instruments), dtype=np.float32)", "returned dtype float32"),
        ("return [0.0] * len(view.instruments)", "returned a list"),
        ("return None", "returned a NoneType"),
        ("return np.full(len(view.instruments), np.inf)", "infinite scores"),
    ],
)
def test_rejects_wrong_output_shape_or_dtype(
    body: str, expected: str, settings: SandboxSettings
) -> None:
    name, detail = _failed(run_conformance(_signal(body), settings=settings))
    assert name == "output_contract"
    assert expected in detail


def test_rejects_nan_only_output(settings: SandboxSettings) -> None:
    name, detail = _failed(
        run_conformance(_signal("return np.full(len(view.instruments), np.nan)"), settings=settings)
    )
    assert name == "not_all_nan"
    assert "never has an opinion" in detail


@pytest.mark.parametrize(
    "body",
    [
        "x = 0\nfor i in range(3_000_000):\n    x += i\nreturn view.latest('ret') * 1.0",  # slow
        "while True:\n    pass",  # never returns
    ],
)
def test_rejects_exceeding_the_runtime_budget(body: str, settings: SandboxSettings) -> None:
    report = run_conformance(_signal(body), settings=settings, budget_seconds=0.7)
    name, detail = _failed(report)
    assert name == "runtime_budget"
    assert "runtime budget of 0.7 s" in detail
    assert report.seconds < 5.0


def test_static_and_load_failures_are_reported_as_checks(settings: SandboxSettings) -> None:
    name, detail = _failed(
        run_conformance("import os\ndef signal(view, params):\n    return 1\n", settings=settings)
    )
    assert (name, "import of 'os' is not allowed" in detail) == ("static", True)
    name, detail = _failed(
        run_conformance(_signal("return np.zeros(1)", header="DEFAULTS = 3"), settings=settings)
    )
    assert name == "executes"
    assert "DEFAULTS must be a dict" in detail
    name, detail = _failed(
        run_conformance(_signal("return np.zeros(1)", header="LOOKBACK = 10**6"), settings=settings)
    )
    assert name == "output_contract"
    assert "lookback must be an integer between" in detail
    name, detail = _failed(
        run_conformance(_signal("return view.latest('nope')"), settings=settings)
    )
    assert name == "executes"
    assert "not in the panel" in detail


def test_conformance_needs_an_isolation_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("quantlab.sandbox.runner.probe_container", lambda *_: (False, "no daemon"))
    with pytest.raises(SandboxUnavailable, match="QUANTLAB_SANDBOX_ALLOW_REDUCED=true"):
        run_conformance(REVERSAL, settings=SandboxSettings(allow_reduced=False))
