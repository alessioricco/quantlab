# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for the sandbox tests.

``level`` parametrises a test over both isolation levels. A level that cannot be used on
this machine SKIPS with a visible warning: a skipped container run means container
isolation was NOT verified here. With ``QUANTLAB_REQUIRE_CONTAINER=1`` (set by the CI
sandbox job and the release workflow) an unavailable container level FAILS instead.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest
from sandboxkit import FAKE_SECRET_NAME, FAKE_SECRET_VALUE

from quantlab.data.pit import Panel, synthetic_panel
from quantlab.sandbox.runner import probe_container
from quantlab.sandbox.settings import SandboxSettings


@pytest.fixture
def settings() -> SandboxSettings:
    """Opt-in to the reduced level, as a user would with QUANTLAB_SANDBOX_ALLOW_REDUCED."""
    return SandboxSettings(allow_reduced=True)


@pytest.fixture(params=["container", "reduced"])
def level(request: pytest.FixtureRequest, settings: SandboxSettings) -> str:
    if request.param == "container":
        ok, detail = probe_container(settings.docker_bin, settings.image)
        if not ok:
            message = f"container isolation NOT verified on this machine: {detail}"
            if os.environ.get("QUANTLAB_REQUIRE_CONTAINER") == "1":
                pytest.fail(message)  # the CI sandbox job and the release gate
            warnings.warn(message, stacklevel=1)
            pytest.skip(message)
    elif os.name != "posix":
        pytest.skip("the reduced level needs a POSIX system")
    return request.param


@pytest.fixture
def fake_secret(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv(FAKE_SECRET_NAME, FAKE_SECRET_VALUE)
    return FAKE_SECRET_VALUE


@pytest.fixture
def panel() -> Panel:
    rng = np.random.default_rng(5)
    return synthetic_panel(0.01 * rng.standard_normal((40, 4)))
