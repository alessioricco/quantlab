# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Hypothesis registry and lifecycle (docs/03-methodology.md).

    draft -> registered -> exploring -> evaluated -> holdout_spent
        \\________ abandoned (recorded, never deleted) ________/

Once registered a hypothesis is frozen: the database rejects any change to its spec. A
change of mind is a new hypothesis in the same family, linked to the old one.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from quantlab.clock import utc_now
from quantlab.data.store import DataStore
from quantlab.domain.errors import LifecycleError, SpecError
from quantlab.domain.hypothesis import HypothesisSpec
from quantlab.domain.verdicts import HypothesisStatus, Verdict


@dataclass(frozen=True)
class Hypothesis:
    hypothesis_id: str
    family: str
    status: HypothesisStatus
    spec: HypothesisSpec
    spec_hash: str
    parent_id: str | None
    created_at: str
    registered_at: str | None
    frozen_experiment_hash: str | None
    evaluation: dict[str, Any] | None
    holdout: dict[str, Any] | None
    verdict: Verdict | None
    abandoned_reason: str | None


class HypothesisRegistry:
    def __init__(self, conn: sqlite3.Connection, store: DataStore) -> None:
        self._conn = conn
        self._store = store

    # ---- reading ---------------------------------------------------------------------

    def get(self, hypothesis_id: str) -> Hypothesis:
        row = self._conn.execute(
            "SELECT * FROM hypothesis WHERE hypothesis_id=?", (hypothesis_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no hypothesis '{hypothesis_id}'")
        return Hypothesis(
            hypothesis_id=row["hypothesis_id"],
            family=row["family"],
            status=HypothesisStatus(row["status"]),
            spec=HypothesisSpec.model_validate_json(row["spec"]),
            spec_hash=row["spec_hash"],
            parent_id=row["parent_id"],
            created_at=row["created_at"],
            registered_at=row["registered_at"],
            frozen_experiment_hash=row["frozen_experiment_hash"],
            evaluation=json.loads(row["evaluation"]) if row["evaluation"] else None,
            holdout=json.loads(row["holdout"]) if row["holdout"] else None,
            verdict=Verdict(row["verdict"]) if row["verdict"] else None,
            abandoned_reason=row["abandoned_reason"],
        )

    def list(self, *, family: str | None = None) -> list[Hypothesis]:
        sql, args = "SELECT hypothesis_id FROM hypothesis", []
        if family:
            sql += " WHERE family=?"
            args.append(family)
        rows = self._conn.execute(sql + " ORDER BY hypothesis_id", args).fetchall()
        return [self.get(r["hypothesis_id"]) for r in rows]

    def events(self, hypothesis_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT at, event, detail FROM hypothesis_event WHERE hypothesis_id=? ORDER BY event_id",
            (hypothesis_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---- validation --------------------------------------------------------------------

    def problems(self, spec: HypothesisSpec) -> list[str]:
        """Everything that would stop registration, including checks against the data."""
        out = spec.problems()
        e = spec.experiment
        try:
            boundary = self._store.holdout_start(e.dataset)
            card = self._store.card(e.dataset, e.snapshot)
        except (KeyError, FileNotFoundError):
            return [*out, f"dataset '{e.dataset}' is not in the store"]
        if e.period.end >= boundary:
            out.append(
                f"the experiment period ends {e.period.end.date()} but the holdout for '{e.dataset}' starts "
                f"{boundary.date()}: exploration must end before it (the holdout period is set by policy)"
            )
        first = card.coverage.get("first")
        if first and e.period.end.isoformat() <= first:
            out.append("the experiment period ends before the dataset begins")
        return out

    # ---- transitions -------------------------------------------------------------------

    def _event(self, hypothesis_id: str, event: str, detail: str | None = None) -> None:
        self._conn.execute(
            "INSERT INTO hypothesis_event(hypothesis_id, at, event, detail) VALUES (?,?,?,?)",
            (hypothesis_id, utc_now().isoformat(), event, detail),
        )

    def draft(self, spec: HypothesisSpec, *, parent_id: str | None = None) -> str:
        year = utc_now().year
        prefix = f"H-{year}-"
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM hypothesis WHERE hypothesis_id LIKE ?", (prefix + "%",)
        ).fetchone()
        hypothesis_id = f"{prefix}{int(row['n']) + 1:04d}"
        self._conn.execute(
            "INSERT INTO hypothesis(hypothesis_id, family, status, spec, spec_hash, parent_id, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (
                hypothesis_id,
                spec.family,
                HypothesisStatus.DRAFT,
                spec.model_dump_json(),
                spec.spec_hash(),
                parent_id,
                utc_now().isoformat(),
            ),
        )
        self._event(hypothesis_id, "drafted", f"parent={parent_id}" if parent_id else None)
        return hypothesis_id

    def revise_draft(self, hypothesis_id: str, spec: HypothesisSpec) -> None:
        """Replace the spec of a hypothesis that is still a draft."""
        h = self.get(hypothesis_id)
        if h.status is not HypothesisStatus.DRAFT:
            raise LifecycleError(
                f"{hypothesis_id} is {h.status}; only drafts can be revised (use amend)"
            )
        self._conn.execute(
            "UPDATE hypothesis SET spec=?, spec_hash=?, family=? WHERE hypothesis_id=?",
            (spec.model_dump_json(), spec.spec_hash(), spec.family, hypothesis_id),
        )
        self._event(hypothesis_id, "draft_revised")

    def register(self, hypothesis_id: str, *, user_confirmed: bool) -> Hypothesis:
        """Freeze the spec. Requires the user's explicit confirmation."""
        h = self.get(hypothesis_id)
        if h.status is not HypothesisStatus.DRAFT:
            raise LifecycleError(f"{hypothesis_id} is {h.status}; only a draft can be registered")
        if not user_confirmed:
            raise LifecycleError(
                "registration freezes the hypothesis and needs the user's explicit confirmation"
            )
        problems = self.problems(h.spec)
        if problems:
            raise SpecError("cannot register: " + "; ".join(problems))
        self._conn.execute(
            "UPDATE hypothesis SET status=?, registered_at=? WHERE hypothesis_id=?",
            (HypothesisStatus.REGISTERED, utc_now().isoformat(), hypothesis_id),
        )
        boundary = self._store.holdout_start(h.spec.experiment.dataset)
        self._event(hypothesis_id, "registered", f"holdout_start={boundary.isoformat()}")
        return self.get(hypothesis_id)

    def amend(self, hypothesis_id: str, spec: HypothesisSpec) -> str:
        """A change of mind: a new draft in the same family, linked to the old hypothesis."""
        old = self.get(hypothesis_id)
        if spec.family != old.family:
            raise SpecError(
                "an amended hypothesis stays in the same family, so its trials are counted together"
            )
        new_id = self.draft(spec, parent_id=hypothesis_id)
        self._event(hypothesis_id, "amended_by", new_id)
        return new_id

    def abandon(self, hypothesis_id: str, reason: str) -> None:
        h = self.get(hypothesis_id)
        if h.status in (HypothesisStatus.HOLDOUT_SPENT, HypothesisStatus.ABANDONED):
            raise LifecycleError(f"{hypothesis_id} is {h.status} and cannot be abandoned")
        self._conn.execute(
            "UPDATE hypothesis SET status=?, abandoned_reason=? WHERE hypothesis_id=?",
            (HypothesisStatus.ABANDONED, reason, hypothesis_id),
        )
        self._event(hypothesis_id, "abandoned", reason)

    # ---- used by quantlab.research.evaluate ---------------------------------------------

    def mark_exploring(self, hypothesis_id: str) -> None:
        self._conn.execute(
            "UPDATE hypothesis SET status=? WHERE hypothesis_id=? AND status=?",
            (HypothesisStatus.EXPLORING, hypothesis_id, HypothesisStatus.REGISTERED),
        )

    def record_evaluation(
        self, hypothesis_id: str, evaluation: dict[str, Any], verdict: Verdict, experiment_hash: str
    ) -> None:
        self._conn.execute(
            "UPDATE hypothesis SET status=?, evaluation=?, verdict=?, frozen_experiment_hash=? WHERE hypothesis_id=?",
            (
                HypothesisStatus.EVALUATED,
                json.dumps(evaluation, default=float),
                verdict,
                experiment_hash,
                hypothesis_id,
            ),
        )
        self._event(hypothesis_id, "evaluated", verdict)

    def record_holdout(self, hypothesis_id: str, holdout: dict[str, Any], verdict: Verdict) -> None:
        self._conn.execute(
            "UPDATE hypothesis SET status=?, holdout=?, verdict=? WHERE hypothesis_id=?",
            (
                HypothesisStatus.HOLDOUT_SPENT,
                json.dumps(holdout, default=float),
                verdict,
                hypothesis_id,
            ),
        )
        self._event(hypothesis_id, "holdout_spent", verdict)
