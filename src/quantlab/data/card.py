# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Data cards: each dataset describes its own limits (docs/04-data.md)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DataCard(BaseModel):
    """Description, provenance and known biases of a dataset.

    The agent and the report renderer read these and must surface material limitations
    (``survivorship_free=False``, ``knowledge_time_assumed=True``) next to results.
    """

    dataset_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]*$")
    description: str
    source: str
    licence: str
    asset_class: str
    frequency: str = "1d"
    periods_per_year: float = Field(gt=0)
    knowledge_time_rule: str
    knowledge_time_assumed: bool
    survivorship_free: bool
    survivorship_note: str = ""
    adjustment: str = "Raw prices stored; adjusted as of the clock from corporate actions."
    synthetic: bool = False
    ground_truth: dict[str, Any] | None = None
    known_issues: list[str] = Field(default_factory=list)
    validation: dict[str, Any] = Field(default_factory=dict)
    coverage: dict[str, Any] = Field(default_factory=dict)

    def limitations(self) -> list[str]:
        """Material caveats to repeat next to any result that depends on this dataset."""
        out: list[str] = []
        if not self.survivorship_free:
            note = f" ({self.survivorship_note})" if self.survivorship_note else ""
            out.append(f"Dataset '{self.dataset_id}' is not survivorship-free{note}.")
        if self.knowledge_time_assumed:
            out.append(
                f"Knowledge times in '{self.dataset_id}' are assumed, not observed: "
                f"{self.knowledge_time_rule}"
            )
        out.extend(self.known_issues)
        return out

    def to_markdown(self) -> str:
        lines = [
            f"# Data card: {self.dataset_id}",
            "",
            self.description,
            "",
            f"- **Source:** {self.source}",
            f"- **Licence / terms:** {self.licence}",
            f"- **Asset class:** {self.asset_class}; frequency {self.frequency}; "
            f"{self.periods_per_year:g} periods per year",
            f"- **Synthetic:** {'yes' if self.synthetic else 'no'}",
            f"- **Knowledge time:** {self.knowledge_time_rule} "
            f"({'assumed' if self.knowledge_time_assumed else 'observed'})",
            f"- **Survivorship-free:** {'yes' if self.survivorship_free else 'NO'} {self.survivorship_note}",
            f"- **Adjustment:** {self.adjustment}",
        ]
        if self.coverage:
            lines.append(
                "- **Coverage:** " + ", ".join(f"{k}={v}" for k, v in self.coverage.items())
            )
        if self.validation:
            lines.append(
                "- **Validation:** " + ", ".join(f"{k}={v}" for k, v in self.validation.items())
            )
        if self.known_issues:
            lines.append("- **Known issues:**")
            lines.extend(f"  - {issue}" for issue in self.known_issues)
        return "\n".join(lines) + "\n"
