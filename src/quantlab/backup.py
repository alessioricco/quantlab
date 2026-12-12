# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Backup and restore of the quantlab home directory.

The metadata database is copied with SQLite's online-backup API (safe while in use);
data snapshots, artefacts and stored sources are plain files and are copied as they are.
Restoring onto a clean machine reproduces stored runs exactly: snapshots are content
addressed and re-verified after the copy.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from quantlab import __version__
from quantlab.clock import utc_now
from quantlab.config import Settings
from quantlab.data.store import DataStore

TREES = ("data", "artefacts", "sources", "models")


def backup(settings: Settings, dest: Path) -> dict[str, Any]:
    """Write a complete copy of the home directory into ``dest`` (must be empty or absent)."""
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"backup destination {dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    files = 0
    if settings.meta_path.exists():
        src = sqlite3.connect(str(settings.meta_path))
        out = sqlite3.connect(str(dest / "meta.sqlite"))
        try:
            src.backup(out)
        finally:
            out.close()
            src.close()
        files += 1
    for tree in TREES:
        root = settings.home / tree
        if root.exists():
            shutil.copytree(
                root, dest / tree, ignore=shutil.ignore_patterns(".staging-*", "*.tmp*")
            )
            files += sum(1 for p in (dest / tree).rglob("*") if p.is_file())
    manifest = {
        "quantlab_version": __version__,
        "created_at": utc_now().isoformat(),
        "files": files,
        "trees": [t for t in TREES if (dest / t).exists()],
    }
    (dest / "BACKUP.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def restore(source: Path, settings: Settings) -> dict[str, Any]:
    """Restore a backup into an empty home directory and verify every data snapshot."""
    source = Path(source)
    if not (source / "BACKUP.json").exists():
        raise FileNotFoundError(f"{source} is not a quantlab backup (no BACKUP.json)")
    home = settings.home
    if home.exists() and any(home.iterdir()):
        raise FileExistsError(
            f"restore target {home} is not empty; restore never overwrites a research record"
        )
    home.mkdir(parents=True, exist_ok=True)
    if (source / "meta.sqlite").exists():
        src = sqlite3.connect(str(source / "meta.sqlite"))
        out = sqlite3.connect(str(settings.meta_path))
        try:
            src.backup(out)
        finally:
            out.close()
            src.close()
    for tree in TREES:
        if (source / tree).exists():
            shutil.copytree(source / tree, home / tree)
    store = DataStore(settings.data_dir)
    verified, corrupt = 0, []
    for dataset in store.list_datasets():
        for snap in store.snapshots(dataset):
            if store.verify(dataset, snap):
                verified += 1
            else:
                corrupt.append(f"{dataset}/{snap}")
    if corrupt:
        raise OSError(f"restored snapshots failed verification: {corrupt}")
    return {**json.loads((source / "BACKUP.json").read_text()), "snapshots_verified": verified}
