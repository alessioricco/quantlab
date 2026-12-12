# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The version has one source, and a release tag must agree with the repository."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import quantlab

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("release", ROOT / "scripts" / "release.py")
assert _spec is not None
assert _spec.loader is not None
release = importlib.util.module_from_spec(_spec)
sys.modules["release"] = release
_spec.loader.exec_module(release)


def test_the_version_has_one_source() -> None:
    declared = release.project_version()
    assert quantlab.__version__ == declared  # read from package metadata, not hand-copied
    assert release.locked_version() == declared
    assert release.SEMVER.match(declared)


def test_the_current_version_is_in_the_changelog_with_an_unreleased_section_above() -> None:
    text = (ROOT / "CHANGELOG.md").read_text()
    assert "## [Unreleased]" in text
    assert text.index("## [Unreleased]") < text.index(f"## [{release.project_version()}]")
    body = release.notes(release.project_version())
    assert "### " in body


def test_a_matching_tag_passes_and_others_are_refused() -> None:
    v = release.project_version()
    assert release.problems(f"v{v}") == []
    assert release.problems("v9.9.9")  # not the declared version, no changelog section
    assert release.problems(v)  # no leading v
    assert release.problems("v1.2")  # not semantic


def test_a_tag_without_changelog_notes_or_with_a_stale_lock_is_refused(tmp_path: Path) -> None:
    for name in ("pyproject.toml", "uv.lock", "CHANGELOG.md"):
        shutil.copy(ROOT / name, tmp_path / name)
    v = release.project_version(tmp_path)
    log = tmp_path / "CHANGELOG.md"
    log.write_text(log.read_text().replace(f"## [{v}]", "## [0.0.1]"))
    assert any("CHANGELOG" in p for p in release.problems(f"v{v}", tmp_path))
    lock = tmp_path / "uv.lock"
    text = lock.read_text()
    lock.write_text(
        text.replace(f'name = "quantlab"\nversion = "{v}"', 'name = "quantlab"\nversion = "0.0.0"')
    )
    assert any("uv.lock" in p for p in release.problems(f"v{v}", tmp_path))
