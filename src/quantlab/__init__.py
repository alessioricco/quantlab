# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""quantlab: a research instrument for validating market forecasting tools.

The core (domain, data, engines, research) is usable without any language model.
See AGENTS.md and docs/ for the design.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    # pyproject.toml is the only place the version is written; a release tag must match it.
    __version__ = version("quantlab")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"
