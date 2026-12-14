# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The lockbox: one-shot, user-approved access to the holdout period.

A :class:`HoldoutToken` is issued only when every condition holds:

1. the hypothesis is registered and was evaluated as *promising* on exploration data;
2. its experiment still hashes to the configuration frozen at that evaluation;
3. no token was ever issued for it (enforced by a UNIQUE constraint);
4. the request carries the user's explicit confirmation.

The token is single-use: it is redeemed for one :func:`holdout_session`, inside which a
:class:`HoldoutScope` lets the point-in-time API read the holdout range of one dataset.
When the session ends the scope is dead. Everything is logged in ``lockbox_event``.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from quantlab.clock import utc_now
from quantlab.data.pit import AccessScope
from quantlab.domain.errors import LifecycleError, LockboxViolation
from quantlab.domain.timeutil import ensure_utc
from quantlab.domain.verdicts import HypothesisStatus, Verdict
from quantlab.research.context import ResearchContext
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.ledger import Ledger


@dataclass(frozen=True)
class HoldoutToken:
    token_id: str
    hypothesis_id: str
    dataset: str
    experiment_hash: str


class HoldoutScope(AccessScope):
    """Access scope that permits holdout reads of one dataset while its session is open."""

    name = "holdout"

    def __init__(self, token: HoldoutToken) -> None:
        self._token = token
        self._open = True

    def authorise(self, dataset: str, holdout_start: datetime, end: datetime) -> None:
        if not self._open:
            raise LockboxViolation("this holdout session has ended; the token cannot be used again")
        if dataset != self._token.dataset:
            raise LockboxViolation(
                f"holdout token is for dataset '{self._token.dataset}', not '{dataset}'"
            )

    def close(self) -> None:
        self._open = False


class LiveScope(AccessScope):
    """Access scope for live forecasting (docs/adr/0010-live-forecasts.md): it may read
    one dataset to its last observation, holdout range included, while its session is
    open. Only :mod:`quantlab.research.live` and :mod:`quantlab.research.live_signal` open
    one, after writing the live record and the exposure mark, and they use the data only
    for a forecast or a position after the last observation."""

    name = "live"

    def __init__(self, dataset: str) -> None:
        self._dataset = dataset
        self._open = True

    def authorise(self, dataset: str, holdout_start: datetime, end: datetime) -> None:
        if not self._open:
            raise LockboxViolation("this live-forecast session has ended")
        if dataset != self._dataset:
            raise LockboxViolation(
                f"live-forecast session is for dataset '{self._dataset}', not '{dataset}'"
            )

    def close(self) -> None:
        self._open = False


def _log(
    ctx: ResearchContext,
    event: str,
    *,
    dataset: str | None = None,
    hypothesis_id: str | None = None,
    detail: str | None = None,
) -> None:
    ctx.conn.execute(
        "INSERT INTO lockbox_event(at, dataset, hypothesis_id, event, detail) VALUES (?,?,?,?,?)",
        (utc_now().isoformat(), dataset, hypothesis_id, event, detail),
    )


def events(ctx: ResearchContext) -> list[dict[str, Any]]:
    rows = ctx.conn.execute("SELECT * FROM lockbox_event ORDER BY event_id").fetchall()
    return [dict(r) for r in rows]


def open_lockbox(ctx: ResearchContext, hypothesis_id: str, *, user_confirmed: bool) -> HoldoutToken:
    """Issue the single holdout token for a hypothesis, or refuse with the reason."""
    h = HypothesisRegistry(ctx.conn, ctx.store).get(hypothesis_id)
    dataset = h.spec.experiment.dataset

    def refuse(reason: str) -> LifecycleError:
        _log(ctx, "refused", dataset=dataset, hypothesis_id=hypothesis_id, detail=reason)
        return LifecycleError(f"holdout evaluation refused for {hypothesis_id}: {reason}")

    if not user_confirmed:
        raise refuse(
            "the user's explicit confirmation is required; the holdout can be spent only once"
        )
    if h.status is HypothesisStatus.HOLDOUT_SPENT:
        raise refuse("the holdout has already been spent for this hypothesis")
    if h.status is not HypothesisStatus.EVALUATED or h.registered_at is None:
        raise refuse(
            f"the hypothesis is '{h.status}', not registered and evaluated on exploration data"
        )
    if h.verdict is not Verdict.PROMISING:
        raise refuse(
            f"the exploration verdict is '{h.verdict}'; only a promising hypothesis may use the holdout"
        )
    if h.frozen_experiment_hash != h.spec.experiment_hash():
        raise refuse("the experiment no longer matches the configuration frozen at evaluation")
    existing = ctx.conn.execute(
        "SELECT token_id FROM holdout_token WHERE hypothesis_id=?", (hypothesis_id,)
    ).fetchone()
    if existing is not None:
        raise refuse("a holdout token was already issued for this hypothesis")
    token = HoldoutToken(uuid.uuid4().hex, hypothesis_id, dataset, h.spec.experiment_hash())
    ctx.conn.execute(
        "INSERT INTO holdout_token(token_id, hypothesis_id, dataset, experiment_hash, issued_at) VALUES (?,?,?,?,?)",
        (token.token_id, hypothesis_id, dataset, token.experiment_hash, utc_now().isoformat()),
    )
    _log(ctx, "token_issued", dataset=dataset, hypothesis_id=hypothesis_id)
    return token


@contextmanager
def holdout_session(ctx: ResearchContext, token: HoldoutToken) -> Iterator[HoldoutScope]:
    """Redeem a token for one session. The token is marked used before any data is read,
    so a crash mid-evaluation still spends it."""
    cur = ctx.conn.execute(
        "UPDATE holdout_token SET used_at=? WHERE token_id=? AND hypothesis_id=? AND used_at IS NULL",
        (utc_now().isoformat(), token.token_id, token.hypothesis_id),
    )
    if cur.rowcount != 1:
        _log(ctx, "reuse_refused", dataset=token.dataset, hypothesis_id=token.hypothesis_id)
        raise LockboxViolation("this holdout token is unknown or has already been used")
    _log(ctx, "session_opened", dataset=token.dataset, hypothesis_id=token.hypothesis_id)
    scope = HoldoutScope(token)
    try:
        yield scope
    finally:
        scope.close()
        _log(ctx, "session_closed", dataset=token.dataset, hypothesis_id=token.hypothesis_id)


def exposure(ctx: ResearchContext, *, family: str, dataset: str) -> dict[str, int]:
    """Holdout exposure accounting: how many hypotheses have already used this holdout."""
    ledger = Ledger(ctx.conn)
    return {
        "family": ledger.holdout_evaluations(family=family),
        "dataset": ledger.holdout_evaluations(dataset=dataset),
    }


def advance_boundary(
    ctx: ResearchContext, dataset: str, new_start: datetime, *, user_confirmed: bool
) -> list[str]:
    """Move a dataset's holdout boundary forward, releasing older holdout data to
    exploration. Logged. Hypotheses on that dataset which have not yet spent their
    holdout are marked: their holdout now starts at the new boundary and part of the
    period they were registered against has been exposed. Returns their IDs."""
    if not user_confirmed:
        raise LifecycleError("moving the holdout boundary needs the user's explicit confirmation")
    new_start = ensure_utc(new_start)
    old = ctx.store.advance_holdout(dataset, new_start)
    _log(
        ctx,
        "boundary_advanced",
        dataset=dataset,
        detail=f"{old.isoformat()} -> {new_start.isoformat()}",
    )
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    affected: list[str] = []
    for h in registry.list():
        open_states = (
            HypothesisStatus.REGISTERED,
            HypothesisStatus.EXPLORING,
            HypothesisStatus.EVALUATED,
        )
        if h.spec.experiment.dataset == dataset and h.status in open_states:
            registry._event(
                h.hypothesis_id,
                "holdout_partly_exposed",
                f"boundary moved to {new_start.isoformat()}",
            )
            affected.append(h.hypothesis_id)
    return affected
