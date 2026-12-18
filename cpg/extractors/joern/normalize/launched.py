"""Rule D (C-1001 P3 A8): a Python program held in a string constant and handed to a Python interpreter as its ``-c`` argument.

``python_c_launches(text)`` reads a Python source with ``ast`` (never run) and returns ``(line, snippet)`` for each launch inside a
function of the shape ``subprocess.run|Popen|check_output|check_call|call([<python>, <-flags>..., "-c", CONST])``, ``CONST`` a module
level string constant bound exactly once in the file whose text is statically known (a literal, a concatenation, a ``%``/``.format``
template, a name bound once: ``shell.extract._py_pieces``), ``line`` the line of the reference to ``CONST``. The assembler gives the
snippet's ``query``/``ro_query`` calls (``shell.extract._python_queries``, the heredoc reader) to the function holding that line.

The shape is stated by syntax, never by a file or a name of the constant. ``<python>`` is ``sys.executable``, a literal
``python``/``python3``/``python3.12`` (any directory), a path joined to one, or a name/attribute (also inside ``str(...)``) whose last
identifier is exactly ``py``/``python`` or ends with ``_py``/``_python``, any case (``py``, ``venv_python``, ``CYPHER_MCP_VENV_PYTHON``; not
``python_path``, ``python_version``): the value of a variable is not known statically, so this form is a name guess (``ruby_py`` passes it too). Not covered, by design: a literal text inline in the argv, ``-c`` text on stdin or in other
shapes, ``sh -c``/``bash -c``, an aliased ``subprocess`` import, a launch outside a function.
"""
from __future__ import annotations

import ast
import re

from extractors.shell.extract import _py_pieces

LAUNCHERS = frozenset({"run", "Popen", "check_output", "check_call", "call"})
_PY_LITERAL = re.compile(r"python(\d+(\.\d+)*)?(\.exe)?")
_PY_IDENT = re.compile(r"(?i)(.*_)?py(thon)?")      # the whole identifier: `py`, `python`, `venv_python`; not `python_path`
MAX_SOURCE_BYTES = 4_000_000


def _last_identifier(n: ast.expr) -> str | None:
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        return n.attr
    return None


def is_python_interpreter(n: ast.expr) -> bool:
    if isinstance(n, ast.Constant):
        return isinstance(n.value, str) and bool(_PY_LITERAL.fullmatch(n.value.rsplit("/", 1)[-1]))
    if isinstance(n, ast.Attribute) and n.attr == "executable" and isinstance(n.value, ast.Name) and n.value.id == "sys":
        return True
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):                 # venv / "bin" / "python"
        return is_python_interpreter(n.right)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("str", "Path", "fspath") and len(n.args) == 1:
        return is_python_interpreter(n.args[0])
    ident = _last_identifier(n)
    return ident is not None and bool(_PY_IDENT.fullmatch(ident))


def _argv(call: ast.Call) -> ast.expr | None:
    f = call.func
    if not (isinstance(f, ast.Attribute) and f.attr in LAUNCHERS and isinstance(f.value, ast.Name) and f.value.id == "subprocess"):
        return None
    return call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "args"), None)


def _dash_c_constant(argv: ast.expr | None) -> ast.Name | None:
    """The ``Name`` that follows ``"-c"`` in an argv that starts with a Python interpreter and then only literal ``-flags``."""
    if not isinstance(argv, (ast.List, ast.Tuple)) or len(argv.elts) < 3 or not is_python_interpreter(argv.elts[0]):
        return None
    rest = argv.elts[1:]
    for i, e in enumerate(rest):
        if not (isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value.startswith("-")):
            return None
        if e.value == "-c":
            nxt = rest[i + 1] if i + 1 < len(rest) else None
            return nxt if isinstance(nxt, ast.Name) else None
    return None


def python_c_launches(text: str) -> list[tuple[int, str]]:
    """``(line of the reference, snippet text)`` of each ``-c`` launch of a module string constant inside a function of ``text``."""
    if len(text) > MAX_SOURCE_BYTES:
        return []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    bindings: dict[str, int] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            bindings[n.id] = bindings.get(n.id, 0) + 1
        elif isinstance(n, ast.arg):
            bindings[n.arg] = bindings.get(n.arg, 0) + 1
        elif isinstance(n, ast.alias):
            k = n.asname or n.name.split(".")[0]
            bindings[k] = bindings.get(k, 0) + 1
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings[n.name] = bindings.get(n.name, 0) + 1
    once = {t.id: s.value for s in tree.body if isinstance(s, ast.Assign) and len(s.targets) == 1
            and isinstance(t := s.targets[0], ast.Name) and bindings.get(t.id) == 1}
    out: list[tuple[int, str]] = []

    def visit(n: ast.AST, in_function: bool) -> None:
        if in_function and isinstance(n, ast.Call):
            ref = _dash_c_constant(_argv(n))
            if ref is not None and ref.id in once:
                pieces = _py_pieces(once[ref.id], once, 0)
                if pieces and all(isinstance(p, str) for p in pieces):
                    out.append((ref.lineno, "".join(pieces)))
        inside = in_function or isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        for ch in ast.iter_child_nodes(n):
            visit(ch, inside)

    try:
        visit(tree, False)
    except RecursionError:
        return []
    return out
