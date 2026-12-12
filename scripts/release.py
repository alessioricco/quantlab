# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Release checks and notes (standard library only). See docs/releasing.md.

    python scripts/release.py check v0.2.0   # refuse a tag that disagrees with the repository
    python scripts/release.py notes 0.2.0    # print that version's changelog section

``pyproject.toml`` is the only place the version is written. A tag ``vX.Y.Z`` is accepted
only if it equals that version, ``uv.lock`` records the same version for quantlab, and
CHANGELOG.md has a non-empty ``## [X.Y.Z] - YYYY-MM-DD`` section.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def project_version(root: Path = ROOT) -> str:
    return str(tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"])


def locked_version(root: Path = ROOT) -> str | None:
    lock = tomllib.loads((root / "uv.lock").read_text())
    return next((p["version"] for p in lock.get("package", []) if p["name"] == "quantlab"), None)


def notes(version: str, root: Path = ROOT) -> str:
    """The body of ``## [version] - date`` in CHANGELOG.md (empty if there is none)."""
    text = (root / "CHANGELOG.md").read_text()
    m = re.search(
        rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}[^\n]*\n(.*?)(?=^## |\Z)",
        text,
        re.S | re.M,
    )
    return m.group(1).strip() if m else ""


def problems(tag: str, root: Path = ROOT) -> list[str]:
    out: list[str] = []
    if not tag.startswith("v") or not SEMVER.match(tag[1:]):
        return [f"tag '{tag}' is not of the form vMAJOR.MINOR.PATCH"]
    version = tag[1:]
    declared = project_version(root)
    if declared != version:
        out.append(f"tag {tag} but pyproject.toml says {declared}")
    locked = locked_version(root)
    if locked != declared:
        out.append(f"uv.lock records quantlab {locked}, pyproject.toml {declared}: run `uv lock`")
    if not notes(version, root):
        out.append(f"CHANGELOG.md has no non-empty '## [{version}] - YYYY-MM-DD' section")
    return out


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "check":
        found = problems(argv[2])
        for p in found:
            print(f"release check: {p}", file=sys.stderr)
        if not found:
            print(f"release check: {argv[2]} is consistent")
        return 1 if found else 0
    if len(argv) == 3 and argv[1] == "notes":
        body = notes(argv[2])
        if not body:
            print(f"no changelog section for {argv[2]}", file=sys.stderr)
            return 1
        print(body)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
