# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Rebuilding in-memory panels for simulated histories.

Simulators never hand strategy code anything but a point-in-time panel: an alternative
history (resampled or shocked returns) is turned back into a :class:`Panel` with
``synthetic_panel`` and the backtest engine reads it through the usual per-date views.

What a rebuilt panel keeps and loses relative to its source:

* kept: returns, features, the ``flagged`` marks, missing bars (NaN returns), periods
  per year, the dataset name, the number of warm-up rows, and **dollar** volume (share
  volume is recomputed from the new price path so that liquidity, which the cost model
  measures in currency, is unchanged);
* lost: price levels (re-based to 100 at the first bar, so a ``min_price`` filter does
  not mean what it meant), calendar dates (bars are relabelled as consecutive days),
  delisting events (the delisting return is kept as an ordinary return) and instrument
  names (relabelled in order; ``universe.instruments`` was already applied at load).

Two guards run before any rebuild. A real (non-synthetic) source panel needs a recorded
trial ticket, exactly as in the backtest engine: the rebuilt panel is marked synthetic,
so without this check real data could be run off the ledger. And a source panel
containing bars that became knowable only after their decision time is refused, because
the rebuilt panel treats every row as knowable on time and would expose them early.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import Panel, synthetic_panel
from quantlab.domain.errors import LedgerError, SpecError
from quantlab.domain.simulation import WindowSpec
from quantlab.domain.specs import TrialTicket
from quantlab.domain.timeutil import to_us

FloatArray = NDArray[np.float64]
BASE_FIELDS = frozenset(
    {"open", "high", "low", "close", "volume", "ret", "adj_factor", "flagged", "delist"}
)


def check_source_panel(panel: Panel, ticket: TrialTicket, what: str) -> None:
    """Refuse real data without a ledger entry, and panels with late-arriving bars."""
    if not panel.synthetic and not ticket.recorded:
        raise LedgerError(
            f"refusing to run {what} on real data without a trial-ledger entry; "
            "use quantlab.research to run experiments"
        )
    rows = np.arange(panel.n_times)
    for name, visible in panel._row_visible.items():
        if bool((visible > rows).any()):
            raise SpecError(
                f"{what}: field '{name}' has bars that became knowable after their decision "
                "time; a rebuilt history would expose them early"
            )


def feature_names(panel: Panel) -> tuple[str, ...]:
    """Fields beyond bars and returns: features and universe memberships."""
    return tuple(name for name in panel.field_names if name not in BASE_FIELDS)


def dollar_volume(panel: Panel) -> FloatArray:
    return panel.raw("close") * panel.raw("volume")


def rebuild_panel(
    like: Panel,
    ret: FloatArray,
    dollar_vol: FloatArray,
    features: dict[str, FloatArray],
    flagged: FloatArray,
    *,
    first_index: int,
) -> Panel:
    """An in-memory panel with the given returns, dollar volume, features and flags."""
    have = np.isfinite(ret)
    close = 100.0 * np.cumprod(1.0 + np.where(have, ret, 0.0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        volume = np.where(close > 0, dollar_vol / close, np.nan)
    return synthetic_panel(
        ret,
        volume=volume,
        # synthetic_panel writes features last, so "flagged" replaces its all-zero default.
        features={**features, "flagged": flagged},
        periods_per_year=like.periods_per_year,
        dataset=like.dataset,
        first_index=first_index,
    )


def resolve_window(panel: Panel, window: WindowSpec | None) -> tuple[int, int]:
    """Half-open row range ``[lo, hi)`` of a window on this panel."""
    t = panel.n_times
    if window is None:
        return 0, t
    s, e = window.start, window.end
    if isinstance(s, int) and isinstance(e, int):
        lo, hi = s, e
    elif not isinstance(s, int) and not isinstance(e, int):
        lo = int(np.searchsorted(panel.times, to_us(s), side="left"))
        hi = int(np.searchsorted(panel.times, to_us(e), side="right"))
    else:  # pragma: no cover - WindowSpec validation forbids mixed bounds
        raise SpecError("window start and end must both be indices or both be datetimes")
    if hi > t or lo >= hi:
        raise SpecError(f"window [{lo}, {hi}) selects no bars of a panel with {t} rows")
    return lo, hi
