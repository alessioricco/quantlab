# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The user manual (docs/manual.md) stays true to the code.

Every command, subcommand, make target and example file it names must exist; its lists of
signals, portfolio rules, models, synthetic worlds and MCP tools must match the code; and
the published page must build from it. A change that renames or removes any of these
fails here until the manual is updated in the same change (AGENTS.md).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import typing
from pathlib import Path
from typing import Any

import pytest
import typer.main

import quantlab.research  # noqa: F401  # pyright: ignore[reportUnusedImport]  (registers "forecast")
from quantlab.domain.specs import PortfolioSpec
from quantlab.engines.backtest import signals as signal_registry
from quantlab.entrypoints.cli import WORLDS, app
from quantlab.models.registry import MODELS

ROOT = Path(__file__).resolve().parents[2]
MANUAL = (ROOT / "docs" / "manual.md").read_text()
CLI: Any = typer.main.get_command(app)  # a group; typer may ship its own click


def _is_group(cmd: object) -> bool:
    return isinstance(getattr(cmd, "commands", None), dict)


def _commands() -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for name, cmd in CLI.commands.items():
        out.add((name,))
        if _is_group(cmd):
            out.update((name, sub) for sub in cmd.commands)
    return out


COMMANDS = _commands()
GROUPS = {name for name, cmd in CLI.commands.items() if _is_group(cmd)}


def _is_word(token: str) -> bool:
    return re.fullmatch(r"[a-z][a-z0-9-]*", token) is not None


def _check(words: list[str]) -> str | None:
    """Problem with one command line from the manual (words after `quantlab`), or None."""
    if not words or not _is_word(words[0]):
        return None
    head = words[0]
    if (head,) not in COMMANDS:
        return f"quantlab {head}"
    if (
        head in GROUPS
        and len(words) > 1
        and _is_word(words[1])
        and (head, words[1]) not in COMMANDS
    ):
        return f"quantlab {head} {words[1]}"
    return None


def test_every_quantlab_command_in_the_manual_exists() -> None:
    problems = []
    # Only code: fenced blocks and inline code spans (prose says "quantlab is ..." too).
    blocks = re.findall(r"```[a-z]*\n(.*?)```", MANUAL, re.S)
    spans = re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", MANUAL, flags=re.S))
    code = "\n".join(blocks + spans)
    for m in re.finditer(r"(?:^|[\s$])quantlab((?: [^\s`|]+){1,2})", code, re.M):
        problem = _check(m.group(1).split())
        if problem:
            problems.append(problem)
    assert not problems, f"the manual names commands that do not exist: {sorted(set(problems))}"
    assert len(re.findall(r"quantlab \w", code)) > 40  # the scan is actually reading it


def test_the_command_reference_table_matches_the_cli() -> None:
    section = MANUAL.split("## 14. Command reference")[1].split("\n## ")[0]
    rows = [r for r in section.splitlines() if r.startswith("| ") and "---" not in r][1:]
    problems = []
    checked = 0
    for row in rows:
        cell = row.split("|")[2]
        for entry in re.findall(r"`([^`]+)`", cell):
            words = [w for w in entry.split() if not w.startswith(("-", "["))]
            if not words or words[0].isupper():
                continue
            head, rest = words[0], " ".join(words[1:])
            subs = [s.strip() for s in rest.split("/")] if "/" in rest else rest.split()[:1]
            subs = [s for s in subs if _is_word(s)]
            for sub in subs or [None]:
                checked += 1
                problem = _check([head] + ([sub] if sub and head in GROUPS else []))
                if problem:
                    problems.append(problem)
    assert not problems, f"command reference out of date: {sorted(set(problems))}"
    assert checked > 40
    # And the other way round: every command group appears in the reference.
    missing = sorted(g for g in GROUPS if f"`{g}" not in section and f"{g} " not in section)
    assert not missing, f"command groups missing from the reference: {missing}"


def test_make_targets_and_example_files_exist() -> None:
    makefile = (ROOT / "Makefile").read_text()
    targets = set(re.findall(r"^([a-z][a-z-]*):", makefile, re.M))
    named = set(re.findall(r"`make ([a-z][a-z-]*)`", MANUAL)) | set(
        re.findall(r"^make ([a-z][a-z-]*)", MANUAL, re.M)
    )
    assert named, "no make targets found in the manual"
    assert named <= targets, f"unknown make targets: {sorted(named - targets)}"
    paths = set(re.findall(r"(examples/[\w./-]+\.(?:ya?ml|py))", MANUAL))
    assert paths
    missing = sorted(p for p in paths if not (ROOT / p).exists())
    assert not missing, f"example files that do not exist: {missing}"


def _names_after(label: str) -> set[str]:
    line = next(line for line in MANUAL.splitlines() if label in line)
    after = line.split(label, 1)[1]
    after = after.split("**", 1)[0]  # stop at the next bold label on the same line
    return {n for n in re.findall(r"`([a-z_0-9]+)`", after)}


def test_lists_of_signals_rules_and_models_match_the_code() -> None:
    signals_line = next(line for line in MANUAL.splitlines() if "**Signals:**" in line)
    listed = set(re.findall(r"`([a-z_0-9]+)`", signals_line.split("or `custom")[0]))
    assert listed == set(signal_registry.available())
    rule = PortfolioSpec.model_fields["rule"].annotation
    rules = set(typing.get_args(rule))
    assert rules
    portfolio = _names_after("**Portfolio rules:**")
    assert rules <= portfolio, sorted(rules - portfolio)
    assert _names_after("**Models:**") == set(MODELS)


def test_synthetic_worlds_table_matches_the_generators() -> None:
    section = MANUAL.split("### Synthetic worlds")[1].split("\n## ")[0]
    worlds = set(re.findall(r"^\| `([a-z]+)` \|", section, re.M))
    assert worlds == set(WORLDS)


def test_tool_count_matches_the_published_mcp_interface() -> None:
    m = re.search(r"The same (\d+) tools", MANUAL)
    assert m
    snapshot = json.loads((ROOT / "tests" / "mcp" / "tool_schemas.snapshot.json").read_text())
    assert int(m.group(1)) == len(snapshot["tools"])


def test_the_published_page_builds_from_the_manual(tmp_path: Path) -> None:
    out = tmp_path / "index.html"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "docs" / "site" / "build.py"),
            str(ROOT / "docs" / "manual.md"),
            str(ROOT / "docs" / "site" / "shell.html"),
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    page = out.read_text()
    assert "<!--" not in page.split("<body>")[1].split("<script>")[0]  # every placeholder filled
    sections = re.findall(r"^## \d+\. ", MANUAL, re.M)
    assert page.count('<a href="#') >= len(sections)
    for title in re.findall(r"^## \d+\. (.+)$", MANUAL, re.M):
        assert title.split()[0] in page
    assert "```" not in page


@pytest.mark.parametrize("bad", ["quantlab frobnicate now", "quantlab model unregister x"])
def test_the_command_check_has_teeth(bad: str) -> None:
    assert _check(bad.split()[1:]) is not None
