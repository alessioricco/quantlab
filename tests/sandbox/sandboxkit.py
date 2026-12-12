# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Custom-signal sources shared by the sandbox tests (these strings are the 'model-written
code'; they are only ever executed inside the sandbox)."""

from __future__ import annotations

FAKE_SECRET_NAME = "QUANTLAB_TEST_FAKE_API_KEY"
FAKE_SECRET_VALUE = "sk-test-do-not-leak-4242"

# The built-in 5-bar reversal, written against the sandbox client API.
REVERSAL = '''
"""Minus the compounded return over the last `lookback` bars."""
import math

import numpy as np

DEFAULTS = {"lookback": 5}
MIN_OBS_FRACTION = 0.8


def lookback(params):
    return int(params["lookback"])


def signal(view, params):
    n = int(params["lookback"])
    w = view.returns(n)
    if w.shape[0] < n:
        return np.full(w.shape[1], np.nan)
    valid = np.isfinite(w)
    enough = valid.sum(axis=0) >= max(1, math.ceil(MIN_OBS_FRACTION * w.shape[0]))
    out = np.prod(1.0 + np.where(valid, w, 0.0), axis=0) - 1.0
    return -np.where(enough, out, np.nan)
'''

FEATURE_SIGNAL = """
import numpy as np

FEATURES = ("{name}",)


def signal(view, params):
    return view.latest("{name}").astype(np.float64)
"""
