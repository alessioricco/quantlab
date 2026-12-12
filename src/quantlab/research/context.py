# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Everything a research operation needs: settings, the data store, the metadata DB."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from quantlab import metadb
from quantlab.config import Settings
from quantlab.data.store import DataStore


@dataclass
class ResearchContext:
    settings: Settings
    store: DataStore
    conn: sqlite3.Connection

    @classmethod
    def open(cls, settings: Settings | None = None) -> ResearchContext:
        settings = settings or Settings()
        settings.ensure_dirs()
        store = DataStore(
            settings.data_dir,
            holdout_fraction=settings.holdout_fraction,
            holdout_max_years=settings.holdout_max_years,
        )
        return cls(settings, store, metadb.connect(settings.meta_path))

    @property
    def artefacts(self) -> Path:
        return self.settings.artefacts_dir
