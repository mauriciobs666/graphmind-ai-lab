"""C-1001 P3 A8 fixes A and B: how the query text of a Python call is lifted through a helper to the call that holds it.

Plan: `docs/plans/connected-code-graph-p3-a8-diagnosis.md` (fixes A and B). The records are hand-built (`packrt_helpers`) and run
through the shipped `graph-clients` pack; every label is synthetic.

A: a text with no literal character (markers only: `prefix + cypher`, two unknown parts) is wholly unresolved, so the climb to the
   callers goes on instead of stopping at the helper.
B: an unresolved call that names a method defined once in the caller's own class counts as a caller for lifting. The call record
   keeps no receiver (`other.run(..)` looks like `self.run(..)`), so the lifted fact is always `possible`/`name-match`, never
   `confirmed`. A call that is itself one of the pack's query sites is no such caller (its text is read where it stands).
"""
from __future__ import annotations

from packrt_helpers import call, data, file_, pack, param, sym, vs
from ccg.packrt import run_packs

X = "\x01"
UNK = {"unknown": "point-derived"}
WIDGET = "MATCH (w:Widget) RETURN w"
GADGET = "MATCH (g:Gadget) RETURN g"


def run(recs):
    return run_packs([recs], [pack("graph-clients")])


def by_function(facts) -> dict[str, set]:
    out: dict[str, set] = {}
    for f in facts.accesses:
        out.setdefault(f["qname"].split("::")[-1], set()).add((f["edge"], f["key"], f["status"], f["reason"]))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# A: a helper whose text is `prefix + cypher`
# ---------------------------------------------------------------------------------------------------------------------

def helper_unit(text_values, *, caller_text):
    """`Graph.ro(self, ws, cypher)` runs `execute_command("GRAPH.RO_QUERY", graph, <text>)`; `analyse` calls `g.ro(ws, caller_text)`.
    `text_values` are the elements of the helper's text slot (`a2`)."""
    return [
        file_("f1", "store.py"),
        sym("Graph", "Graph", kind="type"),
        sym("ro", "ro", parent="Graph", kind="method", qname="store.py::Graph.ro"),
        sym("analyse", "analyse"),
        param("ro-p0", "ro", 0, "ws"), param("ro-p1", "ro", 1, "cypher"),
        call("ec", "ro", "execute_command", line=10),
        vs("ec", "a0", "GRAPH.RO_QUERY"), vs("ec", "a1", UNK), vs("ec", "a2", *text_values),
        data("ec", "ro-p1", "a2", "p1"),
        call("rc", "analyse", "ro", line=20, resolution="resolved", targets=("ro",)),
        vs("rc", "a1", caller_text),
    ]


def test_a_helper_text_of_two_unknown_parts_lists_the_caller_that_passes_a_literal():
    recs = helper_unit([{"concat": [UNK, UNK]}], caller_text=WIDGET)
    assert by_function(run(recs)) == {"analyse": {("READS", "label:Widget", "confirmed", "lifted-role")}}


def test_a_helper_text_with_a_literal_part_is_read_where_it_stands():
    recs = helper_unit([{"concat": [{"const": "MATCH (g:Gadget) RETURN "}, UNK]}], caller_text=WIDGET)
    got = by_function(run(recs))
    assert "analyse" not in got
    assert {k for _, k, _, _ in got["Graph.ro"]} >= {"label:Gadget"}


def test_a_helper_that_receives_a_runtime_built_text_stays_unresolved():
    recs = helper_unit([{"concat": [UNK, UNK]}], caller_text=UNK)
    got = by_function(run(recs))
    assert got["analyse"] == {("READS", None, "possible", "runtime-built")}
    assert "label:Widget" not in {k for facts in got.values() for _, k, _, _ in facts}


# ---------------------------------------------------------------------------------------------------------------------
# B: a name-linked caller in the caller's own class
# ---------------------------------------------------------------------------------------------------------------------

def observer_unit(*, extra=(), text=WIDGET, lang="python", caller_kind="method", caller_parent="Obs"):
    """`Obs._rows(self, statement)` is a pass-through to `ro_query`; `Obs.observe` calls `self._rows(<text>)`, which stays unresolved."""
    return [
        file_("f1", "store.py", lang=lang),
        sym("Obs", "Obs", kind="type"),
        sym("rows", "_rows", parent="Obs", kind="method", qname="store.py::Obs._rows", start=5),
        sym("observe", "observe", parent=caller_parent, kind=caller_kind, qname="store.py::Obs.observe", start=20),
        param("rows-p0", "rows", 0, "statement"),
        call("rq", "rows", "ro_query", line=6),
        vs("rq", "a0", UNK), data("rq", "rows-p0", "a0", "p0"),
        call("oc", "observe", "_rows", line=22),
        vs("oc", "a0", text),
        *extra,
    ]


def double_in_another_file():
    return [file_("f2", "tests/double.py"), sym("Dbl", "Dbl", fid="f2", path="tests/double.py", kind="type"),
            sym("dbl-rows", "_rows", fid="f2", path="tests/double.py", parent="Dbl", kind="method",
                qname="tests/double.py::Dbl._rows")]


def test_an_unresolved_call_to_the_only_definer_in_its_own_class_lifts_as_possible_name_match():
    got = by_function(run(observer_unit()))
    assert got == {"Obs.observe": {("READS", "label:Widget", "possible", "name-match")}}


def test_a_call_on_another_receiver_is_never_confirmed_by_the_name_link():
    """`other.run("...")` in a class that defines `run` once: the record is the same as `self.run(..)`, and `other` is no `Store`."""
    recs = [
        file_("f1", "store.py"), sym("Store", "Store", kind="type"),
        sym("run", "run", parent="Store", kind="method", qname="store.py::Store.run", start=5),
        sym("go", "go", parent="Store", kind="method", qname="store.py::Store.go", start=20),
        param("run-p0", "run", 0, "text"),
        call("rq", "run", "ro_query", line=6), vs("rq", "a0", UNK), data("rq", "run-p0", "a0", "p0"),
        call("oc", "go", "run", line=22), vs("oc", "a0", "MATCH (f:Foo) RETURN f"),
    ]
    assert by_function(run(recs)) == {"Store.go": {("READS", "label:Foo", "possible", "name-match")}}


def test_a_call_that_is_itself_a_query_site_is_no_name_linked_caller():
    """A same-class method named `query` and a site `query(TEXT)` in a sibling (a launched `-c` snippet's site has this shape): the
    site's text is read at the site, and the `query` method's own doubt is not cleared by it."""
    recs = [
        file_("f1", "store.py"), sym("Syn", "Syn", kind="type"),
        sym("q", "query", parent="Syn", kind="method", qname="store.py::Syn.query", start=5),
        sym("launch", "launch", parent="Syn", kind="method", qname="store.py::Syn.launch", start=20),
        param("q-p0", "q", 0, "text"),
        call("rq", "q", "ro_query", line=6), vs("rq", "a0", UNK), data("rq", "q-p0", "a0", "p0"),
        call("sq", "launch", "query", line=22), vs("sq", "a0", WIDGET),
    ]
    got = by_function(run(recs))
    assert got["Syn.launch"] == {("READS", "label:Widget", "confirmed", "key-match")}
    assert got["Syn.query"] == {("READS", None, "possible", "runtime-built")}


def test_another_definer_in_the_unit_leaves_the_lifted_fact_possible_name_match():
    got = by_function(run(observer_unit(extra=double_in_another_file())))
    assert got == {"Obs.observe": {("READS", "label:Widget", "possible", "name-match")}}


def test_a_subclass_override_in_the_same_file_leaves_it_possible_name_match_too():
    extra = [sym("Sub", "Sub", kind="type"), sym("sub-rows", "_rows", parent="Sub", kind="method", qname="store.py::Sub._rows", start=40)]
    assert by_function(run(observer_unit(extra=extra))) == {"Obs.observe": {("READS", "label:Widget", "possible", "name-match")}}


def test_a_method_of_another_class_with_that_name_is_no_target():
    recs = observer_unit(caller_parent="Other")
    recs.append(sym("Other", "Other", kind="type"))
    got = by_function(run(recs))
    assert "label:Widget" not in {k for facts in got.values() for _, k, _, _ in facts}
    assert got["Obs._rows"] == {("READS", None, "possible", "runtime-built")}       # the helper keeps its own doubt


def test_a_method_defined_in_another_file_only_is_no_target():
    recs = [r for r in observer_unit() if r.get("id") != "rows"] + double_in_another_file()
    got = by_function(run(recs))
    assert "label:Widget" not in {k for facts in got.values() for _, k, _, _ in facts}


def test_a_name_defined_twice_in_the_callers_class_is_no_target():
    twice = [sym("rows2", "_rows", parent="Obs", kind="method", qname="store.py::Obs._rows", start=9)]
    got = by_function(run(observer_unit(extra=twice)))
    assert "Obs.observe" not in got


def test_a_caller_that_is_no_method_does_not_lift():
    assert "Obs.observe" not in by_function(run(observer_unit(caller_kind="function", caller_parent=None)))


def test_the_name_link_is_python_only():
    assert "Obs.observe" not in by_function(run(observer_unit(lang="javascript")))


def test_a_runtime_built_text_through_a_name_linked_caller_is_not_a_known_key():
    got = by_function(run(observer_unit(text=UNK)))
    assert got["Obs.observe"] == {("READS", None, "possible", "runtime-built")}
