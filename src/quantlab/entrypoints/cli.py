"""Command-line entry point. Sub-commands are added per milestone."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from quantlab import __version__, metadb
from quantlab.config import get_settings
from quantlab.data.store import DataStore
from quantlab.jobs import queue
from quantlab.logging_setup import configure_logging

app = typer.Typer(no_args_is_help=True, add_completion=False, help="quantlab research harness")
console = Console()


@app.callback()
def _main() -> None:
    configure_logging(get_settings().log_level)


@app.command()
def version() -> None:
    """Print the quantlab version."""
    console.print(f"quantlab {__version__}")


@app.command()
def status() -> None:
    """Show job queue, trial counts by family, and lockbox state."""
    settings = get_settings()
    settings.ensure_dirs()
    conn = metadb.connect(settings.meta_path)
    console.print(f"home: {settings.home}   private mode: {settings.private}")
    jobs = queue.counts(conn)
    console.print("jobs: " + (", ".join(f"{k}={v}" for k, v in sorted(jobs.items())) or "none"))

    table = Table(title="Trials by family (real data, exploration)")
    table.add_column("family")
    table.add_column("distinct trials", justify="right")
    table.add_column("holdout evaluations", justify="right")
    rows = conn.execute(
        """
        SELECT family,
               COUNT(DISTINCT CASE WHEN scope='exploration' THEN spec_hash END) AS n,
               COUNT(DISTINCT CASE WHEN scope='holdout' THEN trial_id END) AS h
        FROM trial WHERE synthetic = 0 GROUP BY family ORDER BY family
        """
    ).fetchall()
    for r in rows:
        flag = "  (over soft cap)" if r["n"] > settings.family_soft_cap else ""
        table.add_row(r["family"], f"{r['n']}{flag}", str(r["h"]))
    console.print(table)

    store = DataStore(settings.data_dir)
    datasets = store.list_datasets()
    if not datasets:
        console.print("lockbox: no datasets ingested yet")
    for name in datasets:
        console.print(f"lockbox: {name} holdout starts {store.holdout_start(name).isoformat()}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
