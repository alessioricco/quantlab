# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Typed settings from environment variables and an optional git-ignored ``.env``."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Every field is documented in ``.env.example``."""

    model_config = SettingsConfigDict(env_prefix="QUANTLAB_", env_file=".env", extra="ignore")

    home: Path = Field(default_factory=lambda: Path.home() / ".quantlab")
    private: bool = False
    log_level: str = "INFO"

    # Research policy defaults (docs/03-methodology.md). The ledger and lockbox themselves
    # are not configurable; only these thresholds are.
    significance: float = Field(default=0.05, gt=0, lt=1)
    family_soft_cap: int = Field(default=20, ge=1)
    holdout_fraction: float = Field(default=0.20, gt=0, lt=1)
    holdout_max_years: float = Field(default=5.0, gt=0)
    target_power: float = Field(default=0.80, gt=0, lt=1)

    # FinancialData's warehouse (ADR 0015): read-only, named without the QUANTLAB_ prefix
    # because every project that reads the warehouse uses the same variable.
    fd_data_root: Path | None = Field(default=None, validation_alias="FD_DATA_ROOT")

    @field_validator("fd_data_root", mode="before")
    @classmethod
    def _empty_root_is_unset(cls, value: object) -> object:
        # FD_DATA_ROOT= (empty) marks a machine that does not read the warehouse; it must
        # not become Path("."), the current folder.
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def meta_path(self) -> Path:
        return self.home / "meta.sqlite"

    @property
    def data_dir(self) -> Path:
        return self.home / "data"

    @property
    def artefacts_dir(self) -> Path:
        return self.home / "artefacts"

    def ensure_dirs(self) -> None:
        for p in (self.home, self.data_dir, self.artefacts_dir, self.home / "logs"):
            p.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings()
