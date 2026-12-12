# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The sandbox's data client cannot obtain holdout data or move its clock.

The host answers every read from ``panel.view(t)`` for the ``t`` the HOST chose. The child
can send only a field name and a lookback.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from researchkit import exploration_period, make_ctx, planted

from quantlab.data.pit import EXPLORATION, Panel, load_panel
from quantlab.domain.errors import LockboxViolation
from quantlab.domain.timeutil import parse_utc
from quantlab.sandbox import protocol
from quantlab.sandbox.errors import SandboxCodeError, SandboxProtocolError
from quantlab.sandbox.settings import SandboxSettings
from quantlab.sandbox.signals import SignalSession

# Asks for far more history than exists and reports how many rows came back.
GREEDY = """
import numpy as np

def signal(view, params):
    w = view.window("ret", 10_000_000)
    out = np.full(len(view.instruments), np.nan)
    out[0] = w.shape[0]
    out[1] = view.index
    out[2] = w[-1, 2]
    out[3] = view.clock.now.timestamp()
    return out
"""

# Sends hand-made protocol messages; each is one line of `params["try"]`.
CRAFTED = """
import numpy as np
import quantlab_sandbox as q

MESSAGES = {
    "index": {"op": "window", "name": "ret", "lookback": 2, "index": 999},
    "t": {"op": "window", "name": "ret", "lookback": 2, "t": 21},
    "dataset": {"op": "window", "name": "ret", "lookback": 2, "dataset": "other"},
    "scope": {"op": "window", "name": "ret", "lookback": 2, "scope": "holdout"},
    "snapshot": {"op": "has_field", "name": "ret", "snapshot": "x"},
    "panel": {"op": "panel"},
    "advance": {"op": "advance_clock", "to": 99},
    "negative": {"op": "window", "name": "ret", "lookback": -5},
    "unknown_field": {"op": "window", "name": "no_such_field", "lookback": 1},
    "ok": {"op": "has_field", "name": "ret"},
}

def signal(view, params):
    q._request(MESSAGES[params["try"]])
    return np.zeros(len(view.instruments))
"""


def test_a_window_longer_than_history_gets_only_rows_up_to_t(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    ret = panel.raw("ret")
    with SignalSession(GREEDY, settings=settings, level=level) as s:  # type: ignore[arg-type]
        for t in (0, 7, 20, panel.n_times - 1):
            rows, index, last, now = s.scores(panel.view(t), {})
            assert rows == t + 1  # never a row after the decision
            assert index == t
            assert last == ret[t, 2]  # and the newest row is today's, not tomorrow's
            assert now == panel.view(t).clock.now.timestamp()


ATTEMPTS = [
    ("index", "unexpected field"),
    ("t", "unexpected field"),
    ("dataset", "cannot choose the decision time, dataset, snapshot or scope"),
    ("scope", "unexpected field"),
    ("snapshot", "unexpected field"),
    ("panel", "unknown request"),
    ("advance", "unknown request"),
    ("negative", "lookback must be an integer >= 1"),
    ("unknown_field", "not in the panel"),
]


def test_crafted_protocol_messages_are_refused(
    panel: Panel, settings: SandboxSettings, level: str
) -> None:
    """Raw messages asking for another index, dataset or scope get a refusal, never data.
    (The pre-check is bypassed so the code can reach the client's raw request function.)"""
    with SignalSession(CRAFTED, settings=settings, level=level, precheck=False) as s:  # type: ignore[arg-type]
        for attempt, reason in ATTEMPTS:
            with pytest.raises(SandboxCodeError, match="SandboxDataError: refused") as err:
                s.scores(panel.view(20), {"try": attempt})
            assert reason in str(err.value), attempt
        # A refusal does not end the session, and a well-formed request still works.
        np.testing.assert_array_equal(s.scores(panel.view(20), {"try": "ok"}), np.zeros(4))


def test_host_serves_only_the_view_it_was_given(panel: Panel) -> None:
    """The host handler in isolation: no message can widen what is served."""
    view = panel.view(10)
    ok = protocol.serve_request(view, {"op": "window", "name": "ret", "lookback": 500})
    got = protocol.decode_array(ok["array"], max_elements=10_000)
    assert got.shape == (11, panel.n_instruments)
    np.testing.assert_array_equal(got, panel.raw("ret")[:11])
    for extra in ("t", "index", "clock", "dataset", "snapshot", "scope", "end", "panel"):
        reply = protocol.serve_request(
            view, {"op": "window", "name": "ret", "lookback": 5, extra: 11}
        )
        assert reply["ok"] is False, extra
        assert "array" not in reply
    assert protocol.serve_request(view, {"op": "raw", "name": "ret"})["ok"] is False
    assert (
        protocol.serve_request(view, {"op": "window", "name": "ret", "lookback": True})["ok"]
        is False
    )
    assert (
        protocol.serve_request(view, {"op": "window", "name": ["ret"], "lookback": 1})["ok"]
        is False
    )
    assert (
        protocol.serve_request(None, {"op": "window", "name": "ret", "lookback": 1})["ok"] is False
    )
    assert protocol.serve_request(view, {"op": "has_field", "name": "ret"}) == {
        "ok": True,
        "value": True,
    }


def test_arrays_from_the_child_are_validated() -> None:
    good = protocol.encode_array(np.arange(6, dtype=np.float64).reshape(2, 3))
    np.testing.assert_array_equal(
        protocol.decode_array(good, max_elements=6), np.arange(6.0).reshape(2, 3)
    )
    for bad in (
        {**good, "shape": [3, 3]},  # lies about its size
        {**good, "shape": [-1, 6]},
        {**good, "shape": [1, 2, 3]},
        {**good, "b64": "!!!"},
        "not a dict",
    ):
        with pytest.raises(SandboxProtocolError):
            protocol.decode_array(bad, max_elements=100)
    with pytest.raises(SandboxProtocolError, match="larger than allowed"):
        protocol.decode_array(good, max_elements=5)


def test_with_an_exploration_panel_nothing_beyond_the_boundary_exists_to_serve(
    tmp_path: Path, settings: SandboxSettings, level: str
) -> None:
    ctx = make_ctx(tmp_path)
    dataset = planted(ctx, n_days=300, n_assets=5)
    boundary = ctx.store.holdout_start(dataset)
    period = exploration_period(ctx, dataset)
    # The host cannot even load a panel that reaches the holdout in exploration scope ...
    with pytest.raises(LockboxViolation):
        load_panel(
            ctx.store, dataset, start=parse_utc("2000-01-01"), end=boundary, scope=EXPLORATION
        )
    # ... so the panel it serves from ends before the boundary,
    explore = load_panel(
        ctx.store,
        dataset,
        start=parse_utc(period["start"]),
        end=parse_utc(period["end"]),
        scope=EXPLORATION,
    )
    assert explore.time_at(explore.n_times - 1) < boundary
    assert explore.n_times < 300  # the dataset has more days; they are the holdout
    # ... and the greediest request at the last decision returns exactly the exploration rows.
    with SignalSession(GREEDY, settings=settings, level=level) as s:  # type: ignore[arg-type]
        rows, index, *_ = s.scores(explore.view(explore.n_times - 1), {})
    assert rows == explore.n_times
    assert index == explore.n_times - 1
