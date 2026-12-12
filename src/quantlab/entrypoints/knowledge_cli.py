# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""``quantlab knowledge``: the user's side of the card library.

The user reviews cards, retires them, resolves quarantined documents and changes the
source policy here. No command prints the text of a stored document.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.table import Table

from quantlab import metadb
from quantlab.config import get_settings
from quantlab.domain.errors import QuantlabError
from quantlab.knowledge.pipeline import (
    Ingestor,
    IngestOutcome,
    open_ingestor,
    user_policy_path,
)
from quantlab.knowledge.store import SearchFilters

knowledge_app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="Card library: sources, cards, policy"
)
console = Console()
err = Console(stderr=True)


def _lib() -> Ingestor:
    settings = get_settings()
    settings.ensure_dirs()
    return open_ingestor(metadb.connect(settings.meta_path), settings.home)


def _fail(exc: Exception) -> typer.Exit:
    err.print(f"[red]{exc}[/red]")
    return typer.Exit(1)


def _print_outcome(outcome: IngestOutcome) -> None:
    console.print(f"{outcome.status}: {outcome.message}")
    if outcome.card_id:
        console.print(f"card: {outcome.card_id}")
    if outcome.reasons:
        console.print("reasons: " + ", ".join(outcome.reasons))
    if outcome.changes:
        console.print("changed fields: " + ", ".join(sorted(outcome.changes)))


def _cards_table(rows: list[dict[str, Any]]) -> Table:
    table = Table("id", "tier", "year", "status", "tested", "kind", "title")
    for r in rows:
        table.add_row(
            r["id"], r["tier"], str(r["year"] or ""), r["status"], "yes" if r["tested"] else "no",
            r["kind"], r["title"],
        )  # fmt: skip
    return table


@knowledge_app.command("list")
def list_cards(
    retired: bool = typer.Option(False, "--retired", help="include retired cards"),
) -> None:
    """List cards with tier, year, status and whether we have tested them."""
    rows = []
    for s in _lib().store.list_cards(include_retired=retired):
        c = s.card
        rows.append(
            {
                "id": c.id + (" (retired)" if s.retired else ""),
                "tier": c.tier,
                "year": c.year,
                "status": c.status,
                "tested": c.tested,
                "kind": c.kind,
                "title": c.title,
            }
        )
    console.print(_cards_table(rows))


@knowledge_app.command()
def show(card_id: str, history: bool = typer.Option(False, "--history")) -> None:
    """Show one card (a summary and references; never the source text)."""
    store = _lib().store
    try:
        stored = store.get_card(card_id)
    except QuantlabError as exc:
        raise _fail(exc) from exc
    card = stored.card
    if card.status == "unreviewed":
        console.print("[yellow]unreviewed: not yet checked against the source[/yellow]")
    if stored.retired:
        console.print(f"[yellow]retired: {stored.retired_reason}[/yellow]")
    console.print(
        yaml.safe_dump(card.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        markup=False,
        highlight=False,
    )
    if history:
        for v in store.versions(card_id):
            fields = ", ".join(sorted(v["changes"])) or "-"
            console.print(
                f"v{v['version']} {v['at']} {v['actor']}: {v['reason']} [{fields}]", markup=False
            )


@knowledge_app.command()
def search(
    query: str,
    tier: str | None = typer.Option(None),
    kind: str | None = typer.Option(None),
    status: str | None = typer.Option(None),
    limit: int = typer.Option(10, min=1, max=50),
) -> None:
    """Full-text search over cards."""
    try:
        filters = SearchFilters.model_validate({"tier": tier, "kind": kind, "status": status})
    except ValueError as exc:
        raise _fail(exc) from exc
    result = _lib().store.search_cards(query, filters, limit=limit)
    if result.nothing_relevant:
        console.print("The library has nothing relevant to this query.")
        return
    console.print(
        _cards_table(
            [
                {
                    "id": h.card_id,
                    "tier": h.tier,
                    "year": h.year,
                    "status": h.status,
                    "tested": h.tested,
                    "kind": h.kind,
                    "title": h.title,
                }
                for h in result.hits
            ]
        )
    )
    if result.omitted:
        console.print(f"{result.omitted} more not shown, by tier: {result.omitted_by_tier}")


@knowledge_app.command("ingest-file")
def ingest_file(
    path: Path,
    origin_url: str | None = typer.Option(
        None, help="where the file came from (labels it; nothing is fetched)"
    ),
    kind: str | None = typer.Option(None, help="card kind, if known"),
) -> None:
    """Ingest a file you supply (tier D, on your authority)."""
    if not path.is_file():
        raise _fail(FileNotFoundError(f"no file at {path}"))
    try:
        outcome = _lib().ingest_file(path, origin_url=origin_url, kind=kind)  # type: ignore[arg-type]
    except (QuantlabError, ValueError) as exc:
        raise _fail(exc) from exc
    _print_outcome(outcome)


@knowledge_app.command("ingest-url")
def ingest_url(
    url: str | None = typer.Argument(None),
    arxiv: str | None = typer.Option(None, "--arxiv", help="an arXiv identifier instead of a URL"),
) -> None:
    """Fetch from an allow-listed domain, or from arXiv through its API."""
    if (url is None) == (arxiv is None):
        raise _fail(ValueError("give a URL or --arxiv ID (exactly one)"))
    if get_settings().private:
        raise _fail(RuntimeError("QUANTLAB_PRIVATE is set: outbound requests are disabled"))
    lib = _lib()
    outcome = lib.ingest_arxiv(arxiv) if arxiv is not None else lib.ingest_url(url or "")
    _print_outcome(outcome)
    if outcome.status in ("refused", "failed", "skipped"):
        raise typer.Exit(1)


@knowledge_app.command()
def review(
    card_id: str,
    note: str = typer.Option("", help="what was checked against the source"),
    unreview: bool = typer.Option(False, "--unreview", help="set the card back to unreviewed"),
) -> None:
    """Mark a card as reviewed after checking it against the source."""
    try:
        card = _lib().store.set_status(
            card_id, "unreviewed" if unreview else "reviewed", actor="user", note=note
        )
    except (QuantlabError, ValueError) as exc:
        raise _fail(exc) from exc
    console.print(f"{card.id}: {card.status}")


@knowledge_app.command()
def retire(card_id: str, reason: str = typer.Option(..., help="why (logged)")) -> None:
    """Retire a card. Cards are never deleted."""
    try:
        _lib().store.retire(card_id, reason=reason, actor="user")
    except QuantlabError as exc:
        raise _fail(exc) from exc
    console.print(f"{card_id}: retired")


@knowledge_app.command()
def policy(
    block: str | None = typer.Option(None, help="block a venue (domain)"),
    set_tier: str | None = typer.Option(None, help="DOMAIN=TIER, e.g. example.org=B"),
    reason: str = typer.Option("", help="why (required for a change; logged)"),
    init: bool = typer.Option(False, "--init", help="copy the default policy to your home to edit"),
) -> None:
    """Show the source policy, or change it (changes are logged)."""
    settings = get_settings()
    lib = _lib()
    try:
        if init:
            target = user_policy_path(settings.home)
            if target.exists():
                raise _fail(FileExistsError(f"{target} already exists"))
            from importlib import resources

            default = resources.files("quantlab.knowledge").joinpath("source_policy.yaml")
            target.write_text(default.read_text())
            console.print(f"wrote {target}")
            return
        if block:
            lib.store.block_venue(block, reason=reason, actor="user")
        if set_tier:
            domain, _, tier = set_tier.partition("=")
            if tier not in ("A", "B", "C"):
                raise _fail(ValueError("use DOMAIN=TIER with tier A, B or C"))
            lib.store.set_venue_tier(domain, tier, reason=reason, actor="user")  # type: ignore[arg-type]
        lib = _lib()
    except QuantlabError as exc:
        raise _fail(exc) from exc
    summary = lib.policy.summary()
    console.print(f"status: {summary['status']}", markup=False)
    for tier, info in summary["tiers"].items():
        console.print(f"tier {tier}: {info['description']}", markup=False)
        for d in info["domains"]:
            mode = d["access"] if d["auto_fetch"] else "no automatic fetch"
            console.print(f"  {d['domain']} ({mode})", markup=False)
    console.print("excluded: " + ", ".join(summary["excluded_domains"]), markup=False)
    console.print("blocked by you: " + (", ".join(summary["blocked"]) or "none"), markup=False)
    skipped = lib.store.list_skipped()
    if skipped:
        console.print("asked for but not fetched (allow in the policy file, or ignore):")
        for s in skipped:
            console.print(f"  {s['host']} ({s['verdict']}, {s['times']}x)", markup=False)


@knowledge_app.command()
def quarantine(
    release: int | None = typer.Option(None, help="release an entry so it can be ingested again"),
    dismiss: int | None = typer.Option(None, help="dismiss an entry for good"),
    note: str = typer.Option("", help="why (logged)"),
) -> None:
    """List quarantined documents, or resolve one."""
    store = _lib().store
    try:
        if release is not None:
            store.resolve_quarantine(release, "released", note=note, actor="user")
        if dismiss is not None:
            store.resolve_quarantine(dismiss, "dismissed", note=note, actor="user")
    except QuantlabError as exc:
        raise _fail(exc) from exc
    table = Table("id", "status", "tier", "origin", "reasons", "sha256")
    for q in store.list_quarantine(open_only=False):
        table.add_row(
            str(q["quarantine_id"]), q["status"], q["tier"], q["origin"],
            ", ".join(q["reasons"]), q["sha256"][:12],
        )  # fmt: skip
    console.print(table)
