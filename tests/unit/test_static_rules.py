# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Static rules from docs/09-testing.md, enforced by scanning the source tree.

- engines, research, data and domain contain no unseeded randomness and no wall clock;
- nothing outside ``research`` references the lockbox token or holdout scope types;
- no code issues a DELETE against the trial ledger.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "quantlab"
GUARDED = ("engines", "research", "data", "domain", "models")
ALLOWED_NP_RANDOM = {"default_rng", "Generator", "SeedSequence", "BitGenerator", "PCG64", "Philox"}


def _files(*packages: str) -> list[Path]:
    out: list[Path] = []
    for pkg in packages:
        out.extend(sorted((SRC / pkg).rglob("*.py")))
    return out


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def find_violations(source: str) -> list[str]:
    problems: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "random" or alias.name.startswith("random."):
                    problems.append(f"line {node.lineno}: imports the random module")
        elif isinstance(node, ast.ImportFrom) and node.module == "random":
            problems.append(f"line {node.lineno}: imports from the random module")
        elif isinstance(node, ast.Attribute):
            name = _dotted(node)
            if re.fullmatch(r"(datetime\.)?datetime\.(now|utcnow|today)", name) or name in (
                "time.time",
                "date.today",
            ):
                problems.append(f"line {node.lineno}: wall clock ({name})")
            m = re.fullmatch(r"(np|numpy)\.random\.(\w+)", name)
            if m and m.group(2) not in ALLOWED_NP_RANDOM:
                problems.append(f"line {node.lineno}: legacy global RNG ({name})")
        if (
            isinstance(node, ast.Call)
            and _dotted(node.func).endswith("default_rng")
            and not node.args
            and not node.keywords
        ):
            problems.append(f"line {node.lineno}: default_rng() without a seed")
    return problems


def test_checker_catches_each_construct() -> None:
    assert find_violations("import random\n")
    assert find_violations("import numpy as np\nx = np.random.normal()\n")
    assert find_violations("import numpy as np\nr = np.random.default_rng()\n")
    assert find_violations("from datetime import datetime\nx = datetime.now()\n")
    assert not find_violations("import numpy as np\nr = np.random.default_rng(7)\nx = r.normal()\n")


@pytest.mark.parametrize("path", _files(*GUARDED), ids=lambda p: str(p.relative_to(SRC)))
def test_no_unseeded_randomness_or_wall_clock(path: Path) -> None:
    assert find_violations(path.read_text()) == []


def test_holdout_types_only_referenced_in_research() -> None:
    offenders = [
        str(p.relative_to(SRC))
        for p in sorted(SRC.rglob("*.py"))
        if "research" not in p.relative_to(SRC).parts
        and re.search(r"\b(HoldoutToken|HoldoutScope)\b", p.read_text())
    ]
    assert offenders == []


def test_no_delete_against_ledger_tables() -> None:
    pattern = re.compile(r"DELETE\s+FROM\s+(trial|hypothesis|lockbox_event|holdout_token)", re.I)
    offenders = [
        str(p.relative_to(SRC)) for p in sorted(SRC.rglob("*.py")) if pattern.search(p.read_text())
    ]
    assert offenders == []
