"""Rule D (C-1001 P3 A8): the query sites of a Python program held in a string constant that a Python function hands to a
Python interpreter as its ``-c`` argument (``extractors/joern/normalize/launched.py``, called by ``assemble_bundle.assemble``).

``docs/plans/connected-code-graph-p3-a8-diagnosis.md`` F-2 and "Rule D"; the shape is the method scientist's ruling (a syntax shape, never a
file or name): ``subprocess.run/Popen/check_output/check_call/call([<python>, ..., "-c", CONST])`` inside a function, CONST a module
string constant bound once whose text is fully known. Expected rows below are written by hand.
"""
from __future__ import annotations

import textwrap

import pytest

from ccg import bundle
from extractors.joern import run as joern_run
from extractors.joern.normalize import assemble_bundle
from extractors.joern.normalize.launched import python_c_launches
from normalize_assembly_helpers import git_repo
from normalize_helpers import py_facts

UUID = "11111111-1111-4111-8111-111111111111"
BUILT_AT = "2026-01-01T00:00:00Z"

SNIPPET = textwrap.dedent('''\
    SNIP = """
    import json
    g.query("MATCH (n:Chunk) RETURN n")
    g.ro_query("MATCH (a)-[:HAS_ITEM]->(b) RETURN b")
    """
''')


def src(launch: str, head: str = SNIPPET) -> str:
    return "import subprocess\nimport sys\n\n" + head + "\n\ndef launcher(py):\n" + textwrap.indent(textwrap.dedent(launch), "    ") + "\n"


def build(tmp_path, text: str, cs=()):
    path = tmp_path / "repo"
    commit = git_repo(path, {"r.py": text})
    facts = py_facts({"r.py": text})
    for row in cs:
        m = next(m for m in facts["m"] if m["name"] == row["enc"])
        facts["cs"].append({"k": "cs", "m": m["id"], "id": "9001", "name": row["name"], "mfn": "", "l": row["l"], "c": 1,
                            "code": row["name"] + "()", "dt": "DYNAMIC_DISPATCH", "in": [], "out": [], "args": []})
    records, _ = assemble_bundle.assemble(lang="python", unit_root=".", repo_id="r", facts=facts, stage=path, astgen_dir=None, repo=path,
                                          commit=commit, audit_ids=[UUID], extract_script=joern_run.EXTRACT_SC, built_at=BUILT_AT)
    return records


def query_sites(records):
    syms = {r["id"]: r for r in records if r["type"] == "symbol"}
    vs = {r["callSiteId"]: r for r in records if r["type"] == "valueSet"}
    out = []
    for r in records:
        if r["type"] == "callsite" and r["calleeName"] in ("query", "ro_query"):
            v = vs.get(r["id"])
            out.append((syms[r["symbolId"]]["name"], r["calleeName"], r["line"], r["ordinal"], v["values"] if v else None, r))
    return sorted(out, key=lambda t: (t[2], t[1], t[3]))


def test_a_snippet_launched_with_dash_c_gives_its_sites_to_the_launching_function(tmp_path):
    text = src('return subprocess.run([py, "-c", SNIP], capture_output=True)')
    ref = next(i for i, ln in enumerate(text.splitlines(), start=1) if "subprocess.run" in ln)
    sites = query_sites(build(tmp_path, text))
    assert [(f, n, ln, o, v) for f, n, ln, o, v, _ in sites] == [
        ("launcher", "query", ref, 0, [{"const": "MATCH (n:Chunk) RETURN n"}]),
        ("launcher", "ro_query", ref, 0, [{"const": "MATCH (a)-[:HAS_ITEM]->(b) RETURN b"}]),
    ]
    assert all(r["resolution"] == "unresolved" and r["status"] == "possible" and r["callKind"] == "call" for *_, r in sites)


def test_the_new_call_site_ids_are_deterministic(tmp_path):
    text = src('return subprocess.run([py, "-c", SNIP])')
    a = [s[5]["id"] for s in query_sites(build(tmp_path / "a", text))]
    b = [s[5]["id"] for s in query_sites(build(tmp_path / "b", text))]
    assert a == b and len(a) == 2 and len(set(a)) == 2


@pytest.mark.parametrize("call", ["run", "Popen", "check_output", "check_call", "call"])
def test_each_listed_subprocess_launch_counts(tmp_path, call):
    assert len(query_sites(build(tmp_path, src(f'return subprocess.{call}([py, "-c", SNIP])')))) == 2


@pytest.mark.parametrize("argv", [
    '(py, "-c", SNIP)',                       # a tuple
    '[sys.executable, "-c", SNIP]',           # the running interpreter
    '["python3", "-c", SNIP]',                # a literal interpreter name
    '["/usr/bin/python3.12", "-c", SNIP]',
    '[py, "-I", "-c", SNIP]',                 # interpreter flags before -c
    '[str(CYPHER_MCP_VENV_PYTHON), "-c", SNIP]',
    '[venv / "bin" / "python", "-c", SNIP]',
    '[PY, "-c", SNIP]',
    '[venv_py, "-c", SNIP]',
    '[self.venv_python, "-c", SNIP]',
])
def test_the_interpreter_and_argv_spellings_that_count(tmp_path, argv):
    assert len(query_sites(build(tmp_path, src(f"return subprocess.run({argv})")))) == 2


def test_the_argv_may_be_given_as_the_args_keyword(tmp_path):
    assert len(query_sites(build(tmp_path, src('return subprocess.run(args=[py, "-c", SNIP])')))) == 2


@pytest.mark.parametrize("argv", [
    '["sh", "-c", SNIP]',
    '["bash", "-c", SNIP]',
    '[shell, "-c", SNIP]',
    '[python_path, "-c", SNIP]',              # a name that merely starts with python
    '[python_version, "-c", SNIP]',
    '[pyenv, "-c", SNIP]',
    '[copy, "-c", SNIP]',                    # a variable with no interpreter name
    '[py, "-m", SNIP]',                       # not -c
    '[py, SNIP, "-c"]',                       # the constant is not the -c argument
    '[py, "-c", "g.query(\'MATCH (n:Chunk) RETURN n\')"]',   # inline text, not a constant: not this shape
])
def test_a_launch_that_is_not_a_python_dash_c_constant_gives_nothing(tmp_path, argv):
    assert query_sites(build(tmp_path, src(f"return subprocess.run({argv})"))) == []


def test_a_launch_that_is_not_a_subprocess_call_gives_nothing(tmp_path):
    assert query_sites(build(tmp_path, src('return other.run([py, "-c", SNIP])'))) == []


def test_a_constant_with_queries_that_is_not_launched_via_dash_c_stays_unextracted(tmp_path):
    text = src("return subprocess.run([py, 'x.py'], input=SNIP.encode())")     # handed on stdin, not -c
    assert query_sites(build(tmp_path, text)) == []
    assert query_sites(build(tmp_path, src("return SNIP"))) == []                # merely named


def test_a_snippet_with_no_query_gives_nothing(tmp_path):
    head = 'SNIP = "import json\\nprint(json.dumps({}))\\n"\n'
    assert query_sites(build(tmp_path, src('return subprocess.run([py, "-c", SNIP])', head))) == []


def test_a_snippet_that_does_not_parse_keeps_its_site_without_a_text(tmp_path):
    head = 'SNIP = "g.query(\'MATCH (n:Chunk) RETURN n\')\\nif if\\n"\n'
    sites = query_sites(build(tmp_path, src('return subprocess.run([py, "-c", SNIP])', head)))
    assert [(f, n, v) for f, n, _, _, v, _ in sites] == [("launcher", "query", None)]


def test_a_launch_outside_any_function_is_not_attributed(tmp_path):
    text = "import subprocess\n" + SNIPPET + 'subprocess.run(["python3", "-c", SNIP])\n'
    assert query_sites(build(tmp_path, text)) == []


def test_the_site_goes_to_the_innermost_launching_function_only(tmp_path):
    text = src('''\
        def inner():
            return subprocess.run([py, "-c", SNIP])
        return inner''')
    assert {f for f, *_ in query_sites(build(tmp_path, text))} == {"inner"}


def test_two_launching_functions_each_get_the_sites_at_their_own_reference_line(tmp_path):
    text = src('return subprocess.run([py, "-c", SNIP])') + "\ndef second(py):\n    return subprocess.run([py, '-c', SNIP])\n"
    sites = query_sites(build(tmp_path, text))
    lines = [i for i, ln in enumerate(text.splitlines(), start=1) if "subprocess.run" in ln]
    assert sorted((f, ln) for f, n, ln, *_ in sites if n == "query") == [("launcher", lines[0]), ("second", lines[1])]


def test_a_new_site_continues_the_ordinal_of_the_functions_own_same_named_calls(tmp_path):
    text = src('g.query("x")\nreturn subprocess.run([py, "-c", SNIP])')
    own = next(i for i, ln in enumerate(text.splitlines(), start=1) if 'g.query("x")' in ln)
    sites = query_sites(build(tmp_path, text, cs=[{"enc": "launcher", "name": "query", "l": own}]))
    assert sorted((ln, o) for f, n, ln, o, v, r in sites if n == "query") == [(own, 0), (own + 1, 1)]


def test_the_helper_returns_the_reference_line_and_the_text_of_each_launch():
    text = src('return subprocess.run([py, "-c", SNIP])')
    ((line, snippet),) = python_c_launches(text)
    assert snippet.startswith("\nimport json") and "g.ro_query" in snippet
    assert text.splitlines()[line - 1].strip().startswith("return subprocess.run")


def test_a_text_that_is_not_python_source_gives_no_launch():
    assert python_c_launches("def (:\n") == []


@pytest.mark.parametrize("head", [
    'SNIP = "g.query(1)"\nSNIP = "import json"\n',                    # bound twice: which text is launched is unknown
    'SNIP = "g.query(1)"\nSNIP += "x"\n',
    'SNIP = build_text()\n',                                          # not static
    'SNIP = "g.query(1)" + os.environ["X"]\n',                        # one part is not static
])
def test_a_constant_that_is_rebound_or_not_static_gives_nothing(tmp_path, head):
    assert query_sites(build(tmp_path, src('return subprocess.run([py, "-c", SNIP])', head))) == []


def test_a_name_bound_once_inside_the_text_is_folded(tmp_path):
    head = 'Q = "MATCH (n:Chunk) RETURN n"\nSNIP = "g.query(\'" + Q + "\')"\n'
    sites = query_sites(build(tmp_path, src('return subprocess.run([py, "-c", SNIP])', head)))
    assert [v for *_, v, _r in sites] == [[{"const": "MATCH (n:Chunk) RETURN n"}]]


def test_a_snippet_query_with_a_lone_surrogate_keeps_its_site_with_an_unknown_text(tmp_path):
    records = build(tmp_path, src('subprocess.run([sys.executable, "-c", SNIP])', "SNIP = 'g.query(\"PRIVATE \\\\ud83d\")'\n"))
    bundle.dumps(records)
    assert [(name, values) for _, name, _, _, values, _ in query_sites(records)] == [("query", [{"unknown": "runtime-built"}])]
