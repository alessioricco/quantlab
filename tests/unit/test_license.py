# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The project is Apache-2.0, and every source file names its author."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = "Alessio Ricco"
HEADER = (
    f"# SPDX-FileCopyrightText: 2026 {AUTHOR}",
    "# SPDX-License-Identifier: Apache-2.0",
)


def _sources() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "*.py", "*.sh"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [ROOT / p for p in out if (ROOT / p).exists()]


def test_every_source_file_carries_the_spdx_header() -> None:
    files = _sources()
    assert len(files) > 200
    missing = []
    for path in files:
        head = path.read_text(encoding="utf-8").splitlines()[:4]
        if head and head[0].startswith("#!"):
            head = head[1:]
        if tuple(head[:2]) != HEADER:
            missing.append(str(path.relative_to(ROOT)))
    assert not missing, f"add the two SPDX lines at the top of: {missing}"


def test_license_notice_and_metadata_agree() -> None:
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in licence
    assert "Version 2.0, January 2004" in licence
    assert "END OF TERMS AND CONDITIONS" in licence
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert f"Copyright 2026 {AUTHOR}" in notice
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "Apache-2.0"' in pyproject
    assert AUTHOR in pyproject
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert AUTHOR in readme
    assert "Apache-2.0" in readme
