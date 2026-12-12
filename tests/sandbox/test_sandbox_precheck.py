# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The static pre-check rejects each disallowed construct with a message that names it.

It is defence in depth and a source of clear errors, not the security boundary (ADR 0008).
"""

from __future__ import annotations

import pytest

from quantlab.sandbox.precheck import check_source

GOOD = """
import math
import numpy as np
from numpy import linalg

DEFAULTS = {"lookback": 5}


class Helper:
    def __init__(self, n):
        self.n = n


def lookback(params):
    return int(params["lookback"])


def signal(view, params):
    w = view.returns(int(params["lookback"]))
    return -np.nansum(w, axis=0) * math.sqrt(1.0)
"""


def _wrap(body: str) -> str:
    return f"import numpy as np\n{body}\ndef signal(view, params):\n    return np.zeros(1)\n"


def test_a_plain_numpy_signal_passes() -> None:
    assert check_source(GOOD, "signal") == []


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("import os", "import of 'os' is not allowed"),
        ("import sys", "import of 'sys' is not allowed"),
        ("import subprocess", "import of 'subprocess' is not allowed"),
        ("import socket", "import of 'socket' is not allowed"),
        ("import ctypes", "import of 'ctypes' is not allowed"),
        ("import importlib", "import of 'importlib' is not allowed"),
        ("from os import path", "import of 'os' is not allowed"),
        ("import os.path as p", "import of 'os.path' is not allowed"),
        ("import polars", "import of 'polars' is not allowed"),
        ("import time", "import of 'time' is not allowed"),
        ("import random", "import of 'random' is not allowed"),
        ("from . import x", "relative imports"),
        ("from numpy import *", "star imports"),
        ("import numpy.ctypeslib", "import of 'numpy.ctypeslib' is not allowed"),
        ("from numpy import ctypeslib", "import of 'numpy.ctypeslib' is not allowed"),
        ("f = open('/etc/passwd')", "use of `open`"),
        ("exec('x = 1')", "use of `exec`"),
        ("y = eval('1')", "use of `eval`"),
        ("c = compile('1', 'a', 'eval')", "use of `compile`"),
        ("m = __import__('os')", "use of `__import__`"),
        ("g = globals()", "use of `globals`"),
        ("x = os.environ", "reference to `os`"),
        ("x = sys.modules", "reference to `sys`"),
        ("x = ().__class__", "dunder attribute `__class__`"),
        ("x = object.__subclasses__()", "dunder attribute `__subclasses__`"),
        ("x = (lambda: 0).__globals__", "dunder attribute `__globals__`"),
        ("x = np.__builtins__", "dunder attribute `__builtins__`"),
        ("x = __builtins__", "reference to `__builtins__`"),
        ("n = 'real'\nx = getattr(np, n)", "non-literal attribute name"),
        ("x = getattr(np, '__dict__')", "`getattr` on attribute '__dict__'"),
        ("x = '{0.__class__}'.format(1)", "string literals naming dunder"),
        ("x = np.load('f.npy')", "attribute `load`"),
        ("np.zeros(3).tofile('f')", "attribute `tofile`"),
        ("def f():\n    global np\n    np = 1", "`global` statements"),
        ("def f():\n    y = 1\n    def g():\n        nonlocal y\n    return g", "`nonlocal`"),
        ("async def f():\n    pass", "async code"),
        ("class M(type):\n    pass\nclass C(metaclass=M):\n    pass", "metaclasses"),
        ("x = (", "syntax error"),
    ],
)
def test_each_disallowed_construct_is_rejected_with_a_clear_message(
    body: str, expected: str
) -> None:
    problems = check_source(_wrap(body), "signal")
    assert problems, body
    assert any(expected in p for p in problems), problems
    assert all(p.startswith("line ") for p in problems)  # every finding says where


def test_signal_interface_is_required_for_signals_only() -> None:
    assert any("must define" in p for p in check_source("x = 1\n", "signal"))
    assert any(
        "exactly two" in p for p in check_source("def signal(view):\n    return 1\n", "signal")
    )
    assert check_source("x = 1\n", "analysis") == []


def test_empty_and_oversized_sources_are_rejected() -> None:
    assert check_source("  \n", "analysis") == ["the code is empty"]
    assert "larger than" in check_source("x = 1\n" * 20_000, "analysis")[0]
