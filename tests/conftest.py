# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        parts = Path(str(item.fspath)).parts
        if "stats_slow" in parts:
            item.add_marker(pytest.mark.slow)
        elif "live" in parts:
            item.add_marker(pytest.mark.live)
            item.add_marker(pytest.mark.enable_socket)
        elif "eval" in parts:
            item.add_marker(pytest.mark.eval)
            # Evals call a real model (hosted or on the local network); without this every
            # call was refused by the socket block, which went unnoticed while no model
            # was configured.
            item.add_marker(pytest.mark.enable_socket)
