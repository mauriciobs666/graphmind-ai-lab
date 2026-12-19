"""P3 test-map rework T7 (D-1, `docs/plans/connected-code-graph-p3-test-map-rework.md` §2.3) — a JSX tag is a `possible` name-match reference.

E2 found the tags only in astgen's Babel AST (`JSXOpeningElement.name`), in no Joern call fact. The normalizer therefore reads them
from the Babel AST (`javascript.jsx_tags`, `assemble_bundle._jsx_sites`) and emits, per component tag, one `unresolved`/`possible`/`name-match`
call site of the enclosing function, named by the tag (a member tag by its rightmost identifier); an intrinsic tag (lowercase, no dot),
a fragment and a namespaced name emit nothing. Expected values are written by hand; the synthetic ASTs carry no `loc.start` on a name, as the real
astgen output does not (the line comes from the node's `start` index). One test runs a real astgen AST (`tests/fixtures/normalize_jsx/`, copied
from the E2 one-unit build of `salesperson/src/layout/SheetContext.tsx`).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from extractors.joern import run as joern_run
from extractors.joern.normalize import assemble_bundle, core, javascript
from normalize_assembly_helpers import git_repo
from test_normalize_javascript import facts_of, m, t

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "normalize_jsx"
UUID = "11111111-1111-4111-8111-111111111111"
BUILT_AT = "2026-01-01T00:00:00Z"

SRC = """\
import { Foo, Baz } from './foo';
function Page() {
  return <Foo />;
}
function Twice() {
  return <div><Foo /><Foo /></div>;
}
function Menu() {
  return <><span>x</span><Foo.Bar a="1" /><svg:rect /></>;
}
const Lam = () => <Baz />;
const top = <Top />;
"""


def ident(src, name, after, kind="JSXIdentifier"):
    """A JSXIdentifier at the first occurrence of ``name`` at or after the substring ``after``: ``start`` only, no ``loc.start`` (as astgen)."""
    s = src.index(name, src.index(after))
    return {"type": kind, "start": s, "end": s + len(name), "name": name}


def opening(src, after, name_node):
    s = src.index(after)
    return {"type": "JSXOpeningElement", "start": s, "end": s + 2, "name": name_node, "attributes": []}


def fragment(src, after):
    s = src.index(after)
    return {"type": "JSXOpeningFragment", "start": s, "end": s + 2}


def ast_of(src):
    nodes = [
        opening(src, "<Foo />;", ident(src, "Foo", "<Foo />;")),
        opening(src, "<div>", ident(src, "div", "<div>")),
        opening(src, "<Foo /><Foo", ident(src, "Foo", "<Foo /><Foo")),
        opening(src, "<Foo />", ident(src, "Foo", "<Foo /></div>")),
        fragment(src, "<><span>"),
        opening(src, "<span>", ident(src, "span", "<span>")),
        opening(src, "<Foo.Bar", {"type": "JSXMemberExpression", "start": src.index("Foo.Bar"), "end": src.index("Foo.Bar") + 7,
                                  "object": ident(src, "Foo", "<Foo.Bar"), "property": ident(src, "Bar", "<Foo.Bar")}),
        opening(src, "<svg:rect", {"type": "JSXNamespacedName", "start": src.index("svg:rect"), "end": src.index("svg:rect") + 8,
                                   "namespace": ident(src, "svg", "<svg:rect"), "name": ident(src, "rect", "<svg:rect")}),
        opening(src, "<Baz />", ident(src, "Baz", "<Baz />")),
        opening(src, "<Top />", ident(src, "Top", "<Top />")),
    ]
    return {"type": "File", "program": {"type": "Program", "body": nodes}}


def facts():
    return facts_of(
        f=[{"k": "f", "name": "a.tsx"}],
        m=[m("1", ":program", "a.tsx::program", 1, "TYPE_DECL", "t0", file="a.tsx", le=12),
           m("2", "Page", "a.tsx::program:Page", 2, "METHOD", "1", file="a.tsx", le=4),
           m("3", "Twice", "a.tsx::program:Twice", 5, "METHOD", "1", file="a.tsx", le=7),
           m("4", "Menu", "a.tsx::program:Menu", 8, "METHOD", "1", file="a.tsx", le=10),
           m("5", "<lambda>0", "a.tsx::program:<lambda>0", 11, "METHOD", "1", file="a.tsx", c=12)],
        t=[t("t0", ":program", "a.tsx::program", 1, "NAMESPACE_BLOCK", file="a.tsx")])


def build(tmp_path, src=SRC, ast=None, rel="a.tsx", fx=None, astgen=True):
    repo = tmp_path / "repo"
    commit = git_repo(repo, {rel: src})
    adir = tmp_path / "astgen"
    adir.mkdir()
    (adir / (rel + ".json")).write_text(json.dumps({"fullName": rel, "relativeName": rel, "ast": ast or ast_of(src)}), encoding="utf-8")
    return assemble_bundle.assemble(lang="javascript", unit_root=".", repo_id="r", facts=fx or facts(), stage=repo,
                                    astgen_dir=adir if astgen else None, repo=repo, commit=commit, audit_ids=[UUID],
                                    extract_script=joern_run.EXTRACT_SC, built_at=BUILT_AT)


def sites(records):
    """(qname of the enclosing symbol, calleeName, ordinal, line) of every name-match site that no Joern call made: all of this file's."""
    q = {r["id"]: r["qname"] for r in records if r["type"] == "symbol"}
    return sorted((q[r["symbolId"]], r["calleeName"], r["ordinal"], r["line"]) for r in records if r["type"] == "callsite")


WANT = [("a.tsx::<anon>#1", "Baz", 0, 11),
        ("a.tsx::Menu", "Bar", 0, 9),
        ("a.tsx::Page", "Foo", 0, 3),
        ("a.tsx::Twice", "Foo", 0, 6), ("a.tsx::Twice", "Foo", 1, 6)]


def test_a_component_tag_and_a_member_tag_are_references_of_their_enclosing_function(tmp_path):
    records, _ = build(tmp_path)
    assert sites(records) == WANT


def test_a_jsx_reference_is_an_unresolved_possible_name_match(tmp_path):
    records, _ = build(tmp_path)
    cs = [r for r in records if r["type"] == "callsite"]
    assert len(cs) == len(WANT)
    for r in cs:
        assert (r["resolution"], r["status"], r["reason"], r["targets"], r["callKind"]) == ("unresolved", "possible", "name-match", [], "call")


def test_an_intrinsic_tag_a_fragment_a_namespaced_name_and_module_level_jsx_emit_nothing(tmp_path):
    records, _ = build(tmp_path)
    names = {r["calleeName"] for r in records if r["type"] == "callsite"}
    assert names == {"Foo", "Bar", "Baz"}                  # not div, span, svg, rect, Top (module level: only `:program` holds it)


def test_the_bundle_with_jsx_references_passes_the_validator(tmp_path):
    from ccg import bundle
    records, _ = build(tmp_path)
    bundle.loads(bundle.dumps(records))


def test_no_astgen_directory_means_no_jsx_references(tmp_path):
    records, _ = build(tmp_path, astgen=False)
    assert sites(records) == []


def test_a_jsx_reference_continues_the_ordinals_of_the_functions_own_same_named_calls(tmp_path):
    src = "function Page() {\n  Foo();\n  return <Foo />;\n}\n"
    fx = facts_of(f=[{"k": "f", "name": "a.tsx"}],
                  m=[m("1", ":program", "a.tsx::program", 1, "TYPE_DECL", "t0", file="a.tsx", le=4),
                     m("2", "Page", "a.tsx::program:Page", 1, "METHOD", "1", file="a.tsx", le=4)],
                  t=[t("t0", ":program", "a.tsx::program", 1, "NAMESPACE_BLOCK", file="a.tsx")],
                  cs=[{"k": "cs", "m": "2", "id": "9", "name": "Foo", "mfn": "", "l": 2, "c": 2, "code": "Foo()", "dt": "DYNAMIC_DISPATCH",
                       "rt": "LOCAL", "in": [], "out": [], "args": []}])
    ast = {"type": "File", "body": [opening(src, "<Foo />", ident(src, "Foo", "<Foo />"))]}
    records, _ = build(tmp_path, src=src, ast=ast, fx=fx)
    cs = [r for r in records if r["type"] == "callsite"]
    assert sorted((r["ordinal"], r["line"]) for r in cs) == [(0, 2), (1, 3)]
    assert len({r["id"] for r in cs}) == 2


def test_the_plans_own_member_tag_names_its_rightmost_identifier(tmp_path):
    """The plan's literal (§2.3): a member tag `<Foo.Bar>` names `Bar`; a lowercase tag without a dot (`<div>`) emits nothing."""
    src = "function F() {\n  return <Foo.Bar><div /></Foo.Bar>;\n}\n"
    fx = facts_of(f=[{"k": "f", "name": "a.tsx"}],
                  m=[m("1", ":program", "a.tsx::program", 1, "TYPE_DECL", "t0", file="a.tsx", le=3),
                     m("2", "F", "a.tsx::program:F", 1, "METHOD", "1", file="a.tsx", le=3)],
                  t=[t("t0", ":program", "a.tsx::program", 1, "NAMESPACE_BLOCK", file="a.tsx")])
    s = src.index("Foo.Bar")
    member = {"type": "JSXMemberExpression", "start": s, "end": s + 7, "object": ident(src, "Foo", "<Foo.Bar>"), "property": ident(src, "Bar", "<Foo.Bar>")}
    ast = {"type": "File", "body": [opening(src, "<Foo.Bar>", member), opening(src, "<div", ident(src, "div", "<div"))]}
    records, _ = build(tmp_path, src=src, ast=ast, fx=fx)
    assert sites(records) == [("a.tsx::F", "Bar", 0, 2)]


def test_jsx_tags_are_read_in_source_order_with_the_line_from_the_start_index():
    src = SRC
    got = javascript.jsx_tags(ast_of(src), src)
    assert got == [(3, "Foo"), (6, "Foo"), (6, "Foo"), (9, "Bar"), (11, "Baz"), (12, "Top")]


def test_a_real_astgen_member_tag_is_a_reference_of_its_component(tmp_path):
    """The E2 record's real astgen output of `salesperson/src/layout/SheetContext.tsx`: line 32 is `<SheetContext.Provider value={value}>`."""
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE / "stage", repo / "salesperson")
    commit = git_repo(repo, {})
    rel = "src/layout/SheetContext.tsx"
    fx = facts_of(f=[{"k": "f", "name": rel}],
                  m=[m("1", ":program", f"{rel}::program", 1, "TYPE_DECL", "t0", file=rel, le=44),
                     m("2", "SheetStateProvider", f"{rel}::program:SheetStateProvider", 20, "METHOD", "1", file=rel, le=33),
                     m("3", "<lambda>0", f"{rel}::program:SheetStateProvider:<lambda>0", 24, "METHOD", "2", file=rel, le=28),
                     m("4", "useSheetState", f"{rel}::program:useSheetState", 35, "METHOD", "1", file=rel, le=44)],
                  t=[t("t0", ":program", f"{rel}::program", 1, "NAMESPACE_BLOCK", file=rel)])
    records, _ = assemble_bundle.assemble(lang="javascript", unit_root="salesperson", repo_id="r", facts=fx, stage=repo / "salesperson",
                                          astgen_dir=FIXTURE / "astgen", repo=repo, commit=commit, audit_ids=[UUID],
                                          extract_script=joern_run.EXTRACT_SC, built_at=BUILT_AT)
    assert sites(records) == [("salesperson/src/layout/SheetContext.tsx::SheetStateProvider", "Provider", 0, 32)]


def test_a_tag_inside_a_nested_function_belongs_to_the_innermost_one(tmp_path):
    src = "function Outer() {\n  const inner = () => <Foo />;\n  return <Bar />;\n}\n"
    fx = facts_of(f=[{"k": "f", "name": "a.tsx"}],
                  m=[m("1", ":program", "a.tsx::program", 1, "TYPE_DECL", "t0", file="a.tsx", le=4),
                     m("2", "Outer", "a.tsx::program:Outer", 1, "METHOD", "1", file="a.tsx", le=4),
                     m("3", "<lambda>0", "a.tsx::program:Outer:<lambda>0", 2, "METHOD", "2", file="a.tsx", le=2, c=16)],
                  t=[t("t0", ":program", "a.tsx::program", 1, "NAMESPACE_BLOCK", file="a.tsx")])
    ast = {"type": "File", "body": [opening(src, "<Foo />", ident(src, "Foo", "<Foo />")), opening(src, "<Bar />", ident(src, "Bar", "<Bar />"))]}
    records, _ = build(tmp_path, src=src, ast=ast, fx=fx)
    assert sites(records) == [("a.tsx::Outer", "Bar", 0, 3), ("a.tsx::Outer.<anon>#1", "Foo", 0, 2)]
