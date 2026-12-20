"""The declared state-coupled test predicate P (C-1001 P3 D-9, `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md`
2.1; frozen text). Pure, stdlib `ast` only, no pytest import.

`state_coupled(source)` returns the `(class name or None, function name)` pairs of the test functions of one test module
that satisfy clause SM (they read module state that a different function of the module mutates) or clause SR (they read
the source text of the code they judge). `scan_source` also gives the clause of each test and counts an unparsable source.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

DEPTH = 3
_COLLECTION_CALLS = frozenset({"set", "dict", "list", "defaultdict", "Counter", "OrderedDict", "deque"})
_MUTATORS = frozenset({"add", "append", "extend", "update", "setdefault", "clear", "pop", "popitem", "discard", "remove",
                       "insert", "appendleft"})
_SOURCE_CALLS = frozenset({"getsource", "getsourcelines", "getsourcefile"})
_READ_CALLS = frozenset({"read_text", "read_bytes", "open"})
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)

Key = tuple[str | None, str]


@dataclass(frozen=True)
class Scan:
    tests: frozenset[Key]
    clauses: dict[Key, str]  # "SM", "SR" or "SM+SR"
    unparsable: int


def state_coupled(module_source: str) -> set[Key]:
    return set(scan_source(module_source).tests)


def scan_source(module_source: str) -> Scan:
    try:
        tree = ast.parse(module_source)
    except (SyntaxError, ValueError):
        return Scan(frozenset(), {}, 1)
    clauses = _Module(tree).clauses()
    return Scan(frozenset(clauses), clauses, 0)


def _call_name(call: ast.Call) -> str | None:
    f = call.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def _is_fixture(fn: ast.AST) -> bool:
    for dec in fn.decorator_list:
        node = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(node, ast.Name) and node.id == "fixture") or (isinstance(node, ast.Attribute) and node.attr == "fixture"):
            return True
    return False


def _is_collection(value: ast.expr | None) -> bool:
    if isinstance(value, (ast.Set, ast.Dict, ast.List, ast.SetComp, ast.DictComp, ast.ListComp)):
        return True
    return isinstance(value, ast.Call) and _call_name(value) in _COLLECTION_CALLS


def _binding_targets(stmt: ast.stmt) -> list[str]:
    if isinstance(stmt, ast.Assign):
        return [t.id for t in stmt.targets if isinstance(t, ast.Name)]
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
        return [stmt.target.id]
    return []


def _has_file_attr(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr == "__file__" for n in ast.walk(node))


def _loads(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


class _Unit:
    """One function or method (nested functions belong to their outer unit)."""

    def __init__(self, node: ast.AST):
        self.node = node
        self.locals = self._locals()
        self.excluded = self._non_reads()
        self.mutated = self._mutated()  # candidate names, filtered later against module state

    def _locals(self) -> set[str]:
        declared_global: set[str] = set()
        local: set[str] = set()
        for n in ast.walk(self.node):
            if isinstance(n, ast.Global):
                declared_global.update(n.names)
            elif isinstance(n, (*_FUNCS, ast.Lambda)):
                a = n.args
                for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg):
                    if arg is not None:
                        local.add(arg.arg)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                local.add(n.id)
        return local - declared_global

    def _non_reads(self) -> set[int]:
        """ids of the Name nodes that are a mutation receiver or a store target, not a read."""
        out: set[int] = set()
        for n in ast.walk(self.node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _MUTATORS \
                    and isinstance(n.func.value, ast.Name):
                out.add(id(n.func.value))
            elif isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)) and isinstance(n.value, ast.Name):
                out.add(id(n.value))
            elif isinstance(n, ast.AugAssign):
                tgt = n.target.value if isinstance(n.target, ast.Subscript) else n.target
                if isinstance(tgt, ast.Name):
                    out.add(id(tgt))
        return out

    def _mutated(self) -> set[str]:
        out: set[str] = set()
        globals_: set[str] = set()
        for n in ast.walk(self.node):
            if isinstance(n, ast.Global):
                globals_.update(n.names)
        for n in ast.walk(self.node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _MUTATORS \
                    and isinstance(n.func.value, ast.Name):
                out.add(n.func.value.id)
            elif isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)) and isinstance(n.value, ast.Name):
                out.add(n.value.id)
            elif isinstance(n, ast.AugAssign):
                tgt = n.target.value if isinstance(n.target, ast.Subscript) else n.target
                if isinstance(tgt, ast.Name):
                    out.add(tgt.id)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id in globals_:
                out.add(n.id)
        return out - (self.locals - globals_)

    def reads(self, names: set[str]) -> set[str]:
        return {n.id for n in ast.walk(self.node)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in names
                and n.id not in self.locals and id(n) not in self.excluded}

    def calls(self) -> set[str]:
        return {n.func.id for n in ast.walk(self.node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


class _Module:
    def __init__(self, tree: ast.Module):
        self.tree = tree
        self.units: list[_Unit] = []
        self.by_node: dict[int, _Unit] = {}
        self.functions: dict[str, _Unit] = {}  # module-level functions by name
        self.tests: list[tuple[Key, _Unit]] = []
        self._collect(tree.body, None, top=True)
        self.state = self._state_names()
        self.file_bound, self.text_bound = self._bound_names()

    def _unit(self, node: ast.AST) -> _Unit:
        unit = _Unit(node)
        self.units.append(unit)
        self.by_node[id(node)] = unit
        return unit

    def _collect(self, body: list[ast.stmt], cls: str | None, top: bool) -> None:
        for stmt in body:
            if isinstance(stmt, _FUNCS):
                unit = self._unit(stmt)
                if top:
                    self.functions[stmt.name] = unit
                if stmt.name.startswith("test") and not _is_fixture(stmt) and (top or (cls or "").startswith("Test")):
                    self.tests.append(((None if top else cls, stmt.name), unit))
            elif isinstance(stmt, ast.ClassDef):
                self._collect(stmt.body, stmt.name, top=False)

    def _state_names(self) -> set[str]:
        out: set[str] = set()
        for stmt in self.tree.body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and _is_collection(stmt.value):
                out.update(_binding_targets(stmt))
        return out

    def _bound_names(self) -> tuple[set[str], set[str]]:
        bindings = [(t, s.value) for s in self.tree.body for t in _binding_targets(s)]
        file_bound: set[str] = set()
        changed = True
        while changed:
            changed = False
            for name, value in bindings:
                if name not in file_bound and (_has_file_attr(value) or _loads(value) & file_bound):
                    file_bound.add(name)
                    changed = True
        text_bound = {name for name, value in bindings
                      if any(isinstance(n, ast.Call) and _call_name(n) in _READ_CALLS for n in ast.walk(value))
                      and (_has_file_attr(value) or _loads(value) & file_bound)}
        return file_bound, text_bound

    def _closure(self, root: _Unit) -> list[_Unit]:
        seen = {id(root)}
        frontier = [root]
        out = [root]
        for _ in range(DEPTH):
            nxt = []
            for unit in frontier:
                for name in unit.calls():
                    callee = self.functions.get(name)
                    if callee is not None and id(callee) not in seen:
                        seen.add(id(callee))
                        nxt.append(callee)
            out.extend(nxt)
            frontier = nxt
        return out

    def _sm(self, closure: list[_Unit]) -> bool:
        for reader in closure:
            for name in reader.reads(self.state):
                if any(u is not reader and name in u.mutated for u in self.units):
                    return True
        return False

    def _sr(self, closure: list[_Unit]) -> bool:
        nodes = [n for u in closure for n in ast.walk(u.node)]
        calls = [_call_name(n) for n in nodes if isinstance(n, ast.Call)]
        if any(c in _SOURCE_CALLS for c in calls):
            return True
        loaded = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        if loaded & self.text_bound:
            return True
        file_use = any(isinstance(n, ast.Attribute) and n.attr == "__file__" for n in nodes) or bool(loaded & self.file_bound)
        return file_use and any(c in _READ_CALLS for c in calls)

    def clauses(self) -> dict[Key, str]:
        out: dict[Key, str] = {}
        for key, unit in self.tests:
            closure = self._closure(unit)
            hit = [c for c, ok in (("SM", self._sm(closure)), ("SR", self._sr(closure))) if ok]
            if hit:
                out[key] = "+".join(hit)
        return out
