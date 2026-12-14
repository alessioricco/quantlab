# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Shiller data contract test (needs network): the link still serves the workbook in the
layout the adapter was checked against. Plausibility only, never exact values."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx

from quantlab.data.adapters import shiller


def test_shiller_workbook_layout() -> None:
    with httpx.Client(timeout=60.0) as client:
        payload = shiller.fetch(client=client)
    months = shiller.parse_rows(shiller.read_sheet(payload))
    assert (months[0].year, months[0].month) == (1871, 1)
    assert months[-1].year >= 2026
    capes = [m.values["CAPE"] for m in months if "CAPE" in m.values]
    assert len(capes) > 1500
    assert 4.0 < min(capes) < 10.0 < 25.0 < max(capes) < 80.0
    features = shiller.to_features(months, now=datetime.now(UTC))
    assert set(features["item"]) == {item for item, _ in shiller.COLUMNS.values()}
