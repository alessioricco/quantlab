# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Static pre-check of model-written code, run before anything is executed.

It rejects constructs custom signals and analyses never need: imports outside a short
allow-list, file and process access, dynamic execution, and the introspection tricks used
to climb out of a restricted namespace. Each finding says what and where, so the model
that wrote the code can fix it.

This is defence in depth and a source of clear errors. It is NOT the security boundary: a
static check of Python can be evaded, which is why the code then runs in a container (or,
with the user's opt-in, the weaker subprocess level). See docs/adr/0008-sandbox.md.
"""

from __future__ import annotations

import ast
import re
from typing import Literal

Interface = Literal["signal", "analysis", "model"]

MAX_SOURCE_BYTES = 64 * 1024
ALLOWED_IMPORTS = ("numpy", "math", "statistics", "quantlab_sandbox")
ALLOWED_NUMPY_SUBMODULES = frozenset(
    {"numpy", "numpy.linalg", "numpy.random", "numpy.fft", "numpy.polynomial", "numpy.ma"}
)
FORBIDDEN_CALLS = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "setattr",
        "delattr",
        "help",
        "exit",
        "quit",
        "memoryview",
    }
)
FORBIDDEN_NAMES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "ctypes",
        "importlib",
        "builtins",
        "shutil",
        "pathlib",
        "pickle",
        "marshal",
        "multiprocessing",
    }
)
# Attribute names that reach interpreter internals, or numpy's file and FFI entry points.
FORBIDDEN_ATTRS = frozenset(
    {
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "tb_frame",
        "tb_next",
        "func_globals",
        "co_code",
        "load",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "loadtxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "open_memmap",
        "dump",
        "DataSource",
        "ctypeslib",
        "ctypes",
        "f2py",
        "testing",
        "distutils",
        "show_config",
        "source",
        "lookfor",
        # Wall-clock and interpreter-state routes (see WALL_CLOCK below).
        "today",
        "utcnow",
        "datetime64",
        "modules",
        "os",
        "sys",
        "datetime",
    }
)
# The only time custom code may use is the decision time, ``view.clock.now``. These are
# the spellings numpy resolves against the wall clock when parsing a date.
WALL_CLOCK_LITERALS = frozenset({"now", "today"})
WALL_CLOCK = (
    "reads the wall clock; the only time available is the decision time, `view.clock.now` "
    "(an attribute, not a call)"
)
_DUNDER = re.compile(r"__\w+__")


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


class _Checker(ast.NodeVisitor):
    def __init__(self) -> None:
        self.problems: list[str] = []

    def _add(self, node: ast.AST, message: str) -> None:
        self.problems.append(f"line {getattr(node, 'lineno', '?')}: {message}")

    def _check_module(self, node: ast.AST, module: str) -> None:
        root = module.split(".")[0]
        if root not in ALLOWED_IMPORTS:
            self._add(
                node,
                f"import of '{module}' is not allowed (allowed: {', '.join(ALLOWED_IMPORTS)})",
            )
        elif root == "numpy" and module not in ALLOWED_NUMPY_SUBMODULES:
            self._add(node, f"import of '{module}' is not allowed (numpy file/FFI/test modules)")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(node, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or node.module is None:
            self._add(node, "relative imports are not allowed")
            return
        self._check_module(node, node.module)
        for alias in node.names:
            if alias.name == "*":
                self._add(node, "star imports are not allowed")
            elif node.module == "numpy" and (
                alias.name in FORBIDDEN_ATTRS
                or (
                    f"numpy.{alias.name}" not in ALLOWED_NUMPY_SUBMODULES
                    and alias.name in ("lib", "core", "_core", "char", "rec", "strings")
                )
            ):
                self._add(node, f"import of 'numpy.{alias.name}' is not allowed")

    def visit_Global(self, node: ast.Global) -> None:
        self._add(node, "`global` statements are not allowed (signals must not keep hidden state)")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self._add(node, "`nonlocal` statements are not allowed")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_CALLS:
            self._add(
                node, f"use of `{node.id}` is not allowed (file, process or dynamic execution)"
            )
        elif node.id in FORBIDDEN_NAMES or _is_dunder(node.id):
            self._add(node, f"reference to `{node.id}` is not allowed")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _is_dunder(node.attr):
            self._add(node, f"access to dunder attribute `{node.attr}` is not allowed")
        elif node.attr in FORBIDDEN_ATTRS:
            self._add(node, f"access to attribute `{node.attr}` is not allowed")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr == "now":
            self._add(node, f"calling `.now()` {WALL_CLOCK}")
        if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr"):
            name = node.args[1] if len(node.args) >= 2 else None
            if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                self._add(
                    node, f"`{node.func.id}` with a non-literal attribute name is not allowed"
                )
            elif name.value.startswith("_") or name.value in FORBIDDEN_ATTRS:
                self._add(node, f"`{node.func.id}` on attribute '{name.value}' is not allowed")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and _DUNDER.search(node.value):
            self._add(node, "string literals naming dunder attributes are not allowed")
        elif isinstance(node.value, str) and node.value.strip().lower() in WALL_CLOCK_LITERALS:
            self._add(node, f"the date string '{node.value.strip()}' {WALL_CLOCK}")

    def _no_async(self, node: ast.AST) -> None:
        self._add(node, "async code is not allowed")

    visit_AsyncFunctionDef = _no_async
    visit_AsyncFor = _no_async
    visit_AsyncWith = _no_async
    visit_Await = _no_async

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.keywords:
            self._add(node, "class keywords (metaclasses) are not allowed")
        self.generic_visit(node)


def check_source(source: str, interface: Interface = "signal") -> list[str]:
    """All problems found in ``source``; an empty list means it may be run in the sandbox."""
    if not isinstance(source, str) or not source.strip():
        return ["the code is empty"]
    if len(source.encode("utf-8", "replace")) > MAX_SOURCE_BYTES:
        return [f"the code is larger than {MAX_SOURCE_BYTES} bytes"]
    if "\x00" in source:
        return ["the code contains a NUL byte"]
    try:
        tree = ast.parse(source, filename="<custom>")
    except SyntaxError as exc:
        return [f"line {exc.lineno}: syntax error: {exc.msg}"]
    except (ValueError, RecursionError) as exc:
        return [f"the code could not be parsed: {exc}"]
    checker = _Checker()
    try:
        checker.visit(tree)
    except RecursionError:
        return ["the code is nested too deeply to check"]
    problems = checker.problems
    if interface == "signal":
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "signal"]
        if not fns:
            problems.append("the code must define a top-level function `signal(view, params)`")
        else:
            a = fns[-1].args
            if len(a.posonlyargs) + len(a.args) != 2 or a.vararg or a.kwarg or a.kwonlyargs:
                problems.append(
                    f"line {fns[-1].lineno}: `signal` must take exactly two arguments (view, params)"
                )
    if interface == "model":
        for name, params in (("fit", "view, spec, seed"), ("predict", "view, state")):
            fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
            want = params.count(",") + 1
            if not fns:
                problems.append(f"the code must define a top-level function `{name}({params})`")
                continue
            a = fns[-1].args
            if len(a.posonlyargs) + len(a.args) != want or a.vararg or a.kwarg or a.kwonlyargs:
                problems.append(
                    f"line {fns[-1].lineno}: `{name}` must take exactly {want} arguments ({params})"
                )
    return problems
