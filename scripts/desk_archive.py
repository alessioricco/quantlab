# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Store a routine run's reports in quantlab's own space of the FinancialData warehouse
(used by scripts/desk_daily.sh).

    .venv/bin/python scripts/desk_archive.py --routine NAME [--message FILE] FOLDER...

Each run becomes one new folder, never changed afterwards:

    $FD_DATA_ROOT/spaces/quantlab/desk/NAME/YYYY-MM-DDTHHMMSSZ/
        message.md      the message sent (when there was one)
        answers/...     copies of the desk report folders

The warehouse is read-only for quantlab except ``spaces/quantlab/`` (FinancialData's
docs/DATA_ACCESS.md, rule 2), so nothing is written unless the warehouse already has a
``spaces`` folder: a mirror or a wrong path is refused. Without FD_DATA_ROOT nothing is
stored. The folder is built under a temporary name and renamed, so a reader never sees
half a run.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from quantlab.config import get_settings

README = """# quantlab's space

Research reports by quantlab, for every actor to read; quantlab is the only writer.

- `desk/<routine>/<time of the run, UTC>/`: one run of a research routine.
  - `message.md`: the summary sent to the owner, with how past forecasts did.
  - `answers/<folder>/`: each answer's `answer.md`, `answer.json` (figures, model,
    hypothesis, verdict, live forecast) and `report.md` (the evidence behind it).

Research estimates from past data, not predictions and not investment advice. Run folders
are never changed. The research record itself stays in quantlab.
"""


def store(root: Path, routine: str, folders: Sequence[Path], message: Path | None) -> Path:
    spaces = root / "spaces"
    if not spaces.is_dir():
        raise OSError(f"{root} has no spaces folder: not the warehouse, or a mirror of it")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", routine):
        raise ValueError(f"bad routine name {routine!r}")
    space = spaces / "quantlab"
    parent = space / "desk" / routine
    parent.mkdir(parents=True, exist_ok=True)
    readme = space / "README.md"
    if not readme.exists() or readme.read_text(encoding="utf-8") != README:
        readme.write_text(README, encoding="utf-8")
    dest = parent / datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    if dest.exists():
        raise OSError(f"{dest} already exists")
    building = parent / f".{dest.name}.tmp"
    try:
        (building / "answers").mkdir(parents=True)
        for folder in folders:
            shutil.copytree(folder, building / "answers" / folder.name)
        if message is not None:
            shutil.copyfile(message, building / "message.md")
        building.rename(dest)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    return dest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--routine", required=True)
    parser.add_argument("--message", type=Path, help="the message sent, in Markdown")
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args(argv)
    root = get_settings().fd_data_root
    if root is None:
        print("not stored: FD_DATA_ROOT is not set")
        return 0
    try:
        dest = store(root, args.routine, args.folders, args.message)
    except (OSError, ValueError) as exc:
        print(f"desk_archive.py: {exc}", file=sys.stderr)
        return 1
    print(f"stored: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
