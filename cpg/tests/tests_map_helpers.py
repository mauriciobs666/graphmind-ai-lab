"""Shared plumbing for the C5b test-map tests: an in-memory reader that also answers the three test-map reads (``symbol_facts``, ``ran_in``, ``coverage_runs``) with the exact columns
of ``ccg.engine.reader.QUERIES``, and the planted worlds (readable names, rewritten to real ids by ``engine_answer_helpers.hexify``). Nothing here touches a store."""
from __future__ import annotations

from engine_answer_helpers import SNAP, AnswerReader, hexify, hid  # noqa: F401
from engine_walk_helpers import G

from ccg.engine import anchors

C1 = "a" * 40
C2 = "b" * 40
RUN_AT = "2026-11-01T10:00:00Z"


class MapReader(AnswerReader):
    """``AnswerReader`` plus the test-map reads. ``RAN`` edges come from the graph; ``CoverageRun`` nodes are returned as stored."""

    def __init__(self, g, *args, **kw):
        super().__init__(g, *args, **kw)
        self._runs = list(g.rows.nodes.get("CoverageRun", []))

    def _x_symbol_facts(self, ids):
        out = []
        for i in ids:
            s = self.n("Symbol", i)
            if s:
                out.append((i, s.get("repoId"), s.get("unitId"), s.get("qname"), s.get("path"), s.get("lineStart"), s.get("testKind"), s.get("changeCount"), s.get("complexity")))
        return out

    def _x_ran_in(self, ids):
        return sorted({(i, t) for i in ids for t, _ in self.into("Symbol", "RAN", "Symbol", i)})

    def _x_coverage_runs(self):
        return [(r["runId"], r["repoId"], r["commit"], r["collectedAt"], r["tool"], r["status"], r.get("builtCommit"), r.get("measuredRoots"),
                 r.get("processTests"), r.get("unmeasuredProcessTests"), r.get("unattributedFixtureTests"), r.get("stateCoupledTests")) for r in self._runs]


def tag(g: G, sid: str, **props) -> str:
    """Set properties on the symbol ``sid`` (``testKind``, ``changeCount``, ``complexity``); returns ``sid``."""
    node = next(n for n in g.rows.nodes["Symbol"] if n["symbolId"] == sid)
    node.update(props)
    return sid


def mk_test(g: G, sid: str, path: str, kind: str = "unit", **kw) -> str:
    g.sym(sid, f"{path}::{sid}", path=path, start=3, end=9, **kw)
    return tag(g, sid, testKind=kind)


def call(g: G, caller: str, callee: str, *, path: str, line: int = 5, name: str | None = None, unit: str | None = None, confirmed: bool = True) -> None:
    """``caller`` calls ``callee``: a resolved ``CALLS`` edge, or (``confirmed=False``) a name match only, which is a possible hop."""
    cid = f"c_{caller}_{callee}"
    g.site(cid, caller, line=line, callee=name or callee, path=path, unit=unit)
    if confirmed:
        g.calls(cid, callee)
    else:
        g.calls_name(cid, callee, name=name or callee)


def run_node(g: G, run_id: str, repo: str, commit: str, built: str | None = C1, status: str | None = None, tool: str = "coverage.py 7.6", roots: list[str] | None = None, **counts) -> str:
    """A ``CoverageRun`` node; ``roots`` are its ``measuredRoots`` (``None``: a graph built before T1, scope unknown)."""
    g.node("CoverageRun", runId=hid(run_id), repoId=repo, commit=commit, collectedAt=RUN_AT, tool=tool,
           status=status or ("merged" if commit == built else "stale"), builtCommit=built, measuredRoots=roots, **counts)
    return run_id


def ran(g: G, test: str, target: str, run_id: str) -> None:
    g.edge("Symbol", "RAN", "Symbol", test, target, runId=hid(run_id))


def world_g():
    """The planted world of the plan's literal: anchor ``A`` in repo-a with callers ``B`` (and ``C``, ``D`` above it), tests at every distance and of every evidence, and untested
    impacted code with and without entry points::

        t_direct -> A     t_deep -> D -> C -> B -> A     t_name ~> B (name match)     t_rt, t_both: RAN to A (t_both also calls A)
        E2 (repo-b, route) -> A      F -> A, G (repo-b, route) -> F      P ~> A (name match), R (route) ~> P (name match)
    """
    g = G(unit="u1", repo="repo-a")
    g.unit_node("u2", "repo-b", root="svc")
    g.node("Repo", repoId="repo-a", headCommit=C1)
    for sid, q, path, line in (("A", "m.py::A", "pkg/m.py", 3), ("B", "m.py::B", "pkg/m.py", 12), ("C", "m.py::C", "pkg/m.py", 22), ("D", "m.py::D", "pkg/m.py", 32), ("F", "m.py::F", "pkg/m.py", 42),
                               ("P", "m.py::P", "pkg/m.py", 52)):
        g.sym(sid, q, path=path, start=line, end=line + 6)
    for sid, q, path in (("E2", "svc/e.py::E2", "svc/e.py"), ("G", "svc/g.py::G", "svc/g.py")):
        g.sym(sid, q, path=path, start=3, end=9, unit="u2", repo="repo-b")
    g.sym("R", "m.py::R", path="pkg/m.py", start=62, end=68)
    call(g, "B", "A", path="pkg/m.py", line=13)
    call(g, "C", "B", path="pkg/m.py", line=23)
    call(g, "D", "C", path="pkg/m.py", line=33)
    call(g, "F", "A", path="pkg/m.py", line=43)
    call(g, "P", "A", path="pkg/m.py", line=53, confirmed=False)
    call(g, "R", "P", path="pkg/m.py", line=63, confirmed=False)
    call(g, "E2", "A", path="svc/e.py", line=5, unit="u2")
    call(g, "G", "F", path="svc/g.py", line=5, unit="u2")
    tag(g, "E2", changeCount=3, complexity=7)
    for sid, key in (("E2", "GET /e2"), ("G", "GET /g"), ("R", "GET /r")):
        cp = g.cp(f"cp_{sid}", key=key)
        g.provides(sid, cp)
    mk_test(g, "t_direct", "tests/test_direct.py")
    mk_test(g, "t_deep", "tests/test_deep.py", kind="integration")
    mk_test(g, "t_name", "tests/test_name.py")
    mk_test(g, "t_rt", "tests/test_rt.py", kind="e2e")
    mk_test(g, "t_both", "tests/test_both.py")
    mk_test(g, "t_other", "tests/test_other.py")
    g.sym("Z", "m.py::Z", path="pkg/m.py", start=72, end=78)
    call(g, "t_direct", "A", path="tests/test_direct.py")
    call(g, "t_deep", "D", path="tests/test_deep.py")
    call(g, "t_name", "B", path="tests/test_name.py", confirmed=False)
    call(g, "t_both", "A", path="tests/test_both.py")
    call(g, "t_other", "Z", path="tests/test_other.py")
    run_node(g, "r_merged", "repo-a", C1, roots=["pkg"])
    run_node(g, "r_stale", "repo-a", C2, roots=["pkg"])
    ran(g, "t_rt", "A", "r_merged")
    ran(g, "t_both", "A", "r_merged")
    return g


def world():
    return hexify(world_g())


def sym_anchor(g, ids_, name):
    n = next(s for s in g.rows.nodes["Symbol"] if s["symbolId"] == ids_[name])
    return anchors.SymbolAnchor(n["symbolId"], n["qname"], n["repoId"], n["path"], n["unitId"], n["lineStart"], n["lineEnd"])
