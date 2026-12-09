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
