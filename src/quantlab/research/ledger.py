# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The trial ledger: an append-only record of every experiment execution.

Rules (docs/03-methodology.md):

* A row with status ``started`` is written *before* the engine is invoked; it is closed
  with ``finished``, ``failed`` or ``cancelled`` afterwards. A crash leaves ``started``
  behind, which :func:`stale` surfaces.
* Nothing deletes rows. SQLite triggers (see ``quantlab.metadb``) reject deletes and any
  change to a closed row or to a row's identity.
* The **family trial count** is the number of distinct spec hashes executed in a family
  on exploration data. It feeds the multiple-testing adjustment. Re-running an identical
  spec does not add to it. Synthetic and real data are counted separately. Baseline runs
  and pre-registered robustness checks are recorded but are not selection opportunities,
  so they are not counted (see docs/adr/0003-trial-counting.md).
* **Selection opportunities** (used to adjust a *forecast* hypothesis). One forecast
  spec evaluates several models against its benchmark at once, so a spec with K
  non-benchmark models offers K ways to pick a winner, not one. The count of selection
  opportunities in a family is therefore the sum, over its distinct counted specs, of
  the number of non-benchmark models the spec contained (read from the spec stored in
  the ledger); a counted spec that is not a forecast spec, or a forecast spec holding
  only its benchmark, counts as one. It is never smaller than the family trial count.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from quantlab import __version__
from quantlab.clock import utc_now
from quantlab.domain.specs import Period, TrialTicket

TrialKind = Literal["backtest", "baseline", "robustness", "forecast", "adhoc"]
COUNTED_KINDS = ("backtest", "forecast", "adhoc")


@lru_cache(maxsize=1)
def code_version() -> str:
    """Git commit of the code that is running, with a dirty flag; else the package version."""
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        return f"{commit}{'+dirty' if dirty else ''}"
    except (OSError, subprocess.SubprocessError):
        return f"quantlab-{__version__}"


def selection_opportunities(spec_json: str) -> int:
    """How many ways to pick a winner one stored spec offers: the number of non-benchmark
    models of a forecast spec, and one for anything else (never less than one)."""
    try:
        doc = json.loads(spec_json)
    except ValueError:
        return 1
    if not isinstance(doc, dict) or doc.get("kind") != "forecast":
        return 1
    models = doc.get("models")
    if not isinstance(models, list):
        return 1
    keys = [m.get("label") or m.get("name") for m in models if isinstance(m, dict)]
    return max(1, sum(1 for k in keys if k != doc.get("benchmark")))


class Ledger:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def start(
        self,
        *,
        kind: TrialKind,
        spec_json: str,
        spec_hash: str,
        family: str,
        hypothesis_id: str | None,
        dataset: str,
        snapshot: str,
        synthetic: bool,
        scope: str,
        period: Period,
        seed: int,
        initiator: str,
    ) -> TrialTicket:
        """Write the ``started`` row and return the ticket engines require."""
        cur = self._conn.execute(
            "INSERT INTO trial(started_at, hypothesis_id, family, kind, spec, spec_hash, dataset, snapshot,"
            " synthetic, scope, period_start, period_end, code_version, seed, status, initiator)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'started',?)",
            (
                utc_now().isoformat(),
                hypothesis_id,
                family,
                kind,
                spec_json,
                spec_hash,
                dataset,
                snapshot,
                int(synthetic),
                scope,
                period.start.isoformat(),
                period.end.isoformat(),
                code_version(),
                seed,
                initiator,
            ),
        )
        assert cur.lastrowid is not None
        return TrialTicket(trial_id=cur.lastrowid, spec_hash=spec_hash)

    def _close(
        self, trial_id: int, status: str, headline: dict[str, Any] | None, error: str | None
    ) -> None:
        self._conn.execute(
            "UPDATE trial SET status=?, finished_at=?, headline=?, error=? WHERE trial_id=?",
            (
                status,
                utc_now().isoformat(),
                json.dumps(headline, default=float) if headline else None,
                error,
                trial_id,
            ),
        )

    def finish(self, trial_id: int, headline: dict[str, Any]) -> None:
        self._close(trial_id, "finished", headline, None)

    def fail(self, trial_id: int, error: str) -> None:
        self._close(trial_id, "failed", None, error)

    def cancel(self, trial_id: int, reason: str) -> None:
        self._close(trial_id, "cancelled", None, reason)

    def get(self, trial_id: int) -> dict[str, Any]:
        row = self._conn.execute("SELECT * FROM trial WHERE trial_id=?", (trial_id,)).fetchone()
        if row is None:
            raise KeyError(f"no trial {trial_id}")
        out = dict(row)
        out["headline"] = json.loads(out["headline"]) if out["headline"] else None
        return out

    def find_finished(
        self, spec_hash: str, snapshot: str, scope: str, *, family: str, kind: str
    ) -> int | None:
        """An earlier finished run of the same spec *in the same family and of the same
        kind*. Reuse is deliberately this narrow: a spec already run elsewhere (another
        family, or as an uncounted baseline) must still be recorded where it is tried
        now, or it would escape that family's trial count."""
        row = self._conn.execute(
            "SELECT trial_id FROM trial WHERE spec_hash=? AND snapshot=? AND scope=? AND family=? AND kind=?"
            " AND status='finished' ORDER BY trial_id LIMIT 1",
            (spec_hash, snapshot, scope, family, kind),
        ).fetchone()
        return int(row["trial_id"]) if row else None

    def family_trial_count(self, family: str, *, synthetic: bool) -> int:
        """Distinct spec hashes executed in the family on exploration data."""
        marks = ",".join("?" for _ in COUNTED_KINDS)
        row = self._conn.execute(
            f"SELECT COUNT(DISTINCT spec_hash) AS n FROM trial WHERE family=? AND synthetic=?"
            f" AND scope='exploration' AND kind IN ({marks})",
            (family, int(synthetic), *COUNTED_KINDS),
        ).fetchone()
        return int(row["n"])

    def family_selection_opportunities(self, family: str, *, synthetic: bool) -> tuple[int, int]:
        """``(distinct counted specs, selection opportunities)`` of a family on exploration
        data; see the module docstring. Like the family trial count it includes failed
        and cancelled attempts: the count is of what was tried, not of what succeeded."""
        marks = ",".join("?" for _ in COUNTED_KINDS)
        rows = self._conn.execute(
            f"SELECT spec_hash, spec FROM trial WHERE family=? AND synthetic=?"
            f" AND scope='exploration' AND kind IN ({marks}) ORDER BY trial_id",
            (family, int(synthetic), *COUNTED_KINDS),
        ).fetchall()
        by_hash: dict[str, int] = {}
        for row in rows:
            by_hash.setdefault(row["spec_hash"], selection_opportunities(row["spec"]))
        return len(by_hash), sum(by_hash.values())

    def family_trials(self, family: str, *, synthetic: bool) -> list[dict[str, Any]]:
        """The first finished exploration trial for each distinct counted spec in the family."""
        marks = ",".join("?" for _ in COUNTED_KINDS)
        rows = self._conn.execute(
            f"SELECT MIN(trial_id) AS trial_id FROM trial WHERE family=? AND synthetic=? AND scope='exploration'"
            f" AND status='finished' AND kind IN ({marks}) GROUP BY spec_hash ORDER BY trial_id",
            (family, int(synthetic), *COUNTED_KINDS),
        ).fetchall()
        return [self.get(int(r["trial_id"])) for r in rows]

    def holdout_evaluations(self, *, family: str | None = None, dataset: str | None = None) -> int:
        """Number of hypotheses that have spent a holdout evaluation (exposure accounting)."""
        sql = "SELECT COUNT(DISTINCT hypothesis_id) AS n FROM trial WHERE scope='holdout'"
        args: list[Any] = []
        if family is not None:
            sql += " AND family=?"
            args.append(family)
        if dataset is not None:
            sql += " AND dataset=?"
            args.append(dataset)
        return int(self._conn.execute(sql, args).fetchone()["n"])

    def stale(self) -> list[dict[str, Any]]:
        """Trials left in ``started``: a run that crashed or is still going."""
        rows = self._conn.execute(
            "SELECT trial_id FROM trial WHERE status='started' ORDER BY trial_id"
        ).fetchall()
        return [self.get(int(r["trial_id"])) for r in rows]

    def list(
        self, *, family: str | None = None, hypothesis_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        sql, args = "SELECT trial_id FROM trial WHERE 1=1", []
        if family is not None:
            sql += " AND family=?"
            args.append(family)
        if hypothesis_id is not None:
            sql += " AND hypothesis_id=?"
            args.append(hypothesis_id)
        rows = self._conn.execute(
            sql + " ORDER BY trial_id DESC LIMIT ?", (*args, limit)
        ).fetchall()
        return [self.get(int(r["trial_id"])) for r in rows]
