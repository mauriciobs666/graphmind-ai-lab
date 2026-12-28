"""C-1001 P3 A4a, query half (``docs/plans/connected-code-graph-p3.md`` §3.1 "Shell"): shell and ``execute_command`` query sites.

Planted shell goes through the real shell extractor and the shipped ``graph-clients-shell`` pack. All names are invented."""
from __future__ import annotations

import copy

import pytest

from ccg import ids
from ccg.packrt import run_packs
from ccg.rulepack import load_pack, pack_errors
from extractors.shell import extract_shell
from packrt_helpers import CPG, call, file_, sym, vs

REPO = "r"
UNIT = ids.unit_id(REPO, ".", "shell")
SHELL = load_pack(CPG / "packs" / "graph-clients-shell" / "pack.yaml")
PY = load_pack(CPG / "packs" / "graph-clients" / "pack.yaml")

R, W, LOST = "READS", "WRITES", None


def facts(tmp_path, text, name="s.sh"):
    (tmp_path / name).write_text(text, encoding="utf-8")
    recs = extract_shell(tmp_path, [name], repo_id=REPO, unit_id=UNIT, warnings=[])
    return run_packs([recs], [SHELL]).accesses


def got(tmp_path, text):
    """``{(function, edge, key)}`` of the planted script."""
    return {(f["qname"].split("::")[-1], f["edge"], f["key"]) for f in facts(tmp_path, text)}


SCRIPT = "<script>"
BOTH = {(SCRIPT, R, LOST), (SCRIPT, W, LOST)}


# -- the command word and the verb ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("command", [
    'redis-cli -h "$HOST" -p "$PORT" GRAPH.QUERY g',
    '$R GRAPH.QUERY g',
    '"${RCLI[@]}" GRAPH.QUERY g',
    'timeout 4 $R GRAPH.QUERY "$G"',
    'docker exec box redis-cli --raw GRAPH.QUERY g',
    'redis-cli graph.query g',
], ids=["literal", "variable", "array", "behind-timeout", "docker-exec", "lower-case"])
def test_any_command_word_with_the_verb_is_a_query_site(tmp_path, command):
    assert got(tmp_path, command + ' "MATCH (a:Anvil) RETURN a"\n') == {(SCRIPT, R, "label:Anvil")}


def test_a_writing_query_is_a_write(tmp_path):
    assert got(tmp_path, '$R GRAPH.QUERY g "CREATE (:Crank)" --compact\n') == {(SCRIPT, W, "label:Crank")}


def test_a_profile_is_a_query_site(tmp_path):
    assert got(tmp_path, '$R GRAPH.PROFILE "$G" "MATCH (a:Anvil) RETURN a"\n') == {(SCRIPT, R, "label:Anvil")}


@pytest.mark.parametrize("verb, edges", [("GRAPH.QUERY", {R, W}), ("GRAPH.PROFILE", {R, W}), ("GRAPH.RO_QUERY", {R})])
def test_an_unreadable_query_is_unresolved_by_what_the_verb_allows(tmp_path, verb, edges):
    assert got(tmp_path, f'$R {verb} g "$Q"\n') == {(SCRIPT, e, LOST) for e in edges}


def test_a_verb_defaulted_from_a_parameter_is_a_query_site(tmp_path):
    assert got(tmp_path, 'f() { redis-cli "${2:-GRAPH.QUERY}" g "MATCH (a:Anvil) RETURN a"; }\n') == {("f", R, "label:Anvil")}


def test_a_defaulted_read_only_verb_does_not_make_the_site_read_only(tmp_path):
    """The caller may pass the writing verb, so the verb is not known."""
    assert got(tmp_path, 'f() { redis-cli "${2:-GRAPH.RO_QUERY}" g "$1"; }\n') == {("f", R, LOST), ("f", W, LOST)}


@pytest.mark.parametrize("command", ['$R GRAPH.QUERY "$@"', '$R GRAPH.QUERY g', 'printf x | $R -x GRAPH.QUERY g'],
                         ids=["spread", "no-text", "stdin"])
def test_a_verb_with_no_readable_text_argument_is_unresolved(tmp_path, command):
    assert got(tmp_path, command + "\n") == BOTH


@pytest.mark.parametrize("command", [
    '$R GRAPH.DELETE g', 'echo "run GRAPH.QUERY by hand"', 'mytool query "MATCH (a:Anvil) RETURN a"',
    'query "$x"',
], ids=["other-verb", "verb-inside-a-string", "other-command", "a-shell-function-named-query"])
def test_what_is_no_query_command_gives_nothing(tmp_path, command):
    assert got(tmp_path, command + "\n") == set()


# -- wrappers ---------------------------------------------------------------------------------------------------------------------

def test_a_wrapper_lists_its_callers_and_not_itself(tmp_path):
    text = """gq() { redis-cli -p "$PORT" GRAPH.QUERY "$1" "$2"; }
seed() { gq ws "CREATE (:Crank)"; }
check() { gq ws "MATCH (a:Anvil) RETURN a"; }
"""
    assert got(tmp_path, text) == {("seed", W, "label:Crank"), ("check", R, "label:Anvil")}


def test_a_wrapper_nobody_calls_keeps_its_site(tmp_path):
    assert got(tmp_path, 'gq() { $R GRAPH.QUERY "$1" "$2"; }\n') == {("gq", R, LOST), ("gq", W, LOST)}


def test_a_wrapper_of_a_wrapper_through_a_local(tmp_path):
    text = """q() { $R GRAPH.QUERY g "$1"; }
one() { local text="$1"; q "$text"; }
one "MATCH (a:Anvil) RETURN a"
"""
    assert got(tmp_path, text) == {(SCRIPT, R, "label:Anvil")}


# -- Python heredocs --------------------------------------------------------------------------------------------------------------

def heredoc(body, opener="\"$PY\" - <<'PY'", tag="PY"):
    return f"{opener}\n{body}\n{tag}\n"


@pytest.mark.parametrize("body, expected", [
    ('g.query("CREATE (:Crank)")', {(SCRIPT, W, "label:Crank")}),
    ('g.ro_query("MATCH (a:Anvil) RETURN a")', {(SCRIPT, R, "label:Anvil")}),
    ('g.query(\n    "MATCH (a:Anvil) "\n    "RETURN a", {"x": 1})', {(SCRIPT, R, "label:Anvil")}),
    ('g.query(q="CREATE (:Crank)")', {(SCRIPT, W, "label:Crank")}),
    ('g.query(query="CREATE (:Crank)")', {(SCRIPT, W, "label:Crank")}),
    ('Q = "MATCH (a:Anvil) RETURN a"\ndef f():\n    g.query(Q)', {(SCRIPT, R, "label:Anvil")}),
    ('g.query("MATCH (a:Anvil) " + "RETURN a")', {(SCRIPT, R, "label:Anvil")}),
    ('g.query("MATCH (a:Anvil {{n: {}}}) RETURN a".format(1))', {(SCRIPT, R, "label:Anvil")}),
    ('g.query(f"MATCH (a:Anvil {{n: {n}}}) RETURN a")', {(SCRIPT, R, "label:Anvil")}),
    ('g.query(f"MATCH (a:{kind}) RETURN a")', {(SCRIPT, R, LOST)}),
    ('g.query(text)', BOTH),
    ('g.ro_query(text)', {(SCRIPT, R, LOST)}),
    ('Q = "CREATE (:Crank)"\nQ = other()\ng.query(Q)', BOTH),
    ('def f(Q):\n    g.query(Q)\nQ = "CREATE (:Crank)"', BOTH),
    ('for Q in texts:\n    g.query(Q)\nQ = "CREATE (:Crank)"', BOTH),
    ('g.query()', BOTH),
], ids=["query", "ro_query", "implicit-concat", "kw-q", "kw-query", "module-constant", "plus", "format", "f-value",
        "f-label", "runtime-name", "ro-runtime-name", "reassigned", "shadowed-by-parameter", "shadowed-by-loop", "no-argument"])
def test_a_python_heredoc_query_call_is_a_query_site(tmp_path, body, expected):
    assert got(tmp_path, heredoc(body)) == expected


def test_a_heredoc_query_with_a_lone_surrogate_is_unresolved(tmp_path):
    assert got(tmp_path, heredoc(r'g.query("PRIVATE \ud83d")')) == BOTH


def test_two_heredocs_in_one_function_keep_their_lines(tmp_path):
    text = 'f() {\n' + heredoc('g.query("CREATE (:Crank)")') + heredoc('x = 1\ng.query("CREATE (:Sprocket)")') + '}\n'
    assert sorted((f["key"], f["qname"].split("::")[-1], f["line"]) for f in facts(tmp_path, text)) == [
        ("label:Crank", "f", 3), ("label:Sprocket", "f", 7)]


@pytest.mark.parametrize("text", [
    heredoc('g.query("CREATE (:Crank)")', "python3 <<EOF", "EOF"),
    'out="$(python3 - <<EOF\ng.query("CREATE (:Crank)")\nEOF\n)"\n',
    'python3 - <<-EOF\n\tdef f():\n\t    g.query("CREATE (:Crank)")\n\tEOF\n',
], ids=["unquoted", "in-a-substitution", "tab-stripped"])
def test_heredoc_forms(tmp_path, text):
    assert got(tmp_path, text) == {(SCRIPT, W, "label:Crank")}


@pytest.mark.parametrize("body, edges", [('g.query($TEXT)', {R, W}), ('g.ro_query($TEXT)', {R})])
def test_a_heredoc_that_does_not_parse_but_calls_query_is_unresolved(tmp_path, body, edges):
    assert got(tmp_path, heredoc(body, "python3 <<EOF", "EOF")) == {(SCRIPT, e, LOST) for e in edges}


@pytest.mark.parametrize("body", ["print('hello')", "MATCH (a:Anvil) RETURN a", "not python ("],
                         ids=["no-query-call", "not-python", "unparsable-without-a-query-call"])
def test_other_heredocs_give_nothing(tmp_path, body):
    assert got(tmp_path, heredoc(body, "cat <<'EOF'", "EOF")) == set()


def test_heredoc_sites_renumber_no_written_command(tmp_path):
    def ids_of(text):
        (tmp_path / "s.sh").write_text(text, encoding="utf-8")
        recs = extract_shell(tmp_path, ["s.sh"], repo_id=REPO, unit_id=UNIT, warnings=[])
        return [(r["id"], r["line"]) for r in recs if r["type"] == "callsite" and r["calleeName"] == "query"]
    written = 'query a\n'
    before = ids_of(written)
    after = ids_of(heredoc('g.query("CREATE (:Crank)")') + written)
    assert len(before) == 1 and len(after) == 2 and before[0][0] in [i for i, _ in after]
    assert [line for i, line in after if i == before[0][0]] == [4]


# -- Python `execute_command("GRAPH.…", graph, text)` ------------------------------------------------------------------------------

def command(*args, pack=PY, path="svc/a.py"):
    recs = [file_("f1", path), sym("s", "owner", fid="f1", path=path), call("c1", "s", "execute_command"),
            *(vs("c1", f"a{i}", v) for i, v in enumerate(args) if v is not None)]
    return [(f["edge"], f["key"], f["status"]) for f in run_packs([recs], [pack]).accesses]


@pytest.mark.parametrize("verb", ["GRAPH.QUERY", "GRAPH.PROFILE", "graph.query"])
def test_execute_command_with_a_query_verb_reads_its_text(verb):
    assert command(verb, "g", "CREATE (:Crank)") == [("WRITES", "label:Crank", "confirmed")]


@pytest.mark.parametrize("verb, edges", [("GRAPH.QUERY", ["READS", "WRITES"]), ("GRAPH.RO_QUERY", ["READS"])])
@pytest.mark.parametrize("text", [None, {"unknown": "point-derived"}], ids=["absent", "unknown"])
def test_execute_command_with_an_unreadable_text_is_unresolved(verb, edges, text):
    assert command(verb, "g", text) == [(e, None, "possible") for e in edges]


@pytest.mark.parametrize("verb", ["GRAPH.CONFIG", "GRAPH.CONSTRAINT", "CLIENT"])
def test_execute_command_with_no_query_verb_gives_nothing(verb):
    assert command(verb, "g", "CREATE (:Crank)") == []


@pytest.mark.parametrize("verb", [{"unknown": "point-derived"}, None], ids=["unknown", "absent"])
def test_execute_command_with_an_unreadable_verb_is_unresolved(verb):
    """`execute_command(verb, k, q)` and `execute_command(*parts)` are query sites whose command cannot be told."""
    assert command(verb, "g", "CREATE (:Crank)") == [("READS", None, "possible"), ("WRITES", None, "possible")]


def test_only_the_python_declaration_keeps_an_unreadable_verb():
    """A shell command with a variable word (`echo $x`) is no query site, so the shell pack does not ask for it."""
    assert all("unreadable" not in d["argAfter"] for d in SHELL["embedded"])


# -- the format -------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change", ["both", "neither"])
def test_an_embedded_declaration_names_exactly_one_of_arg_and_arg_after(change):
    pack = copy.deepcopy(SHELL)
    decl = pack["embedded"][0]
    if change == "both":
        decl["arg"] = "a0"
    else:
        del decl["argAfter"]
    assert pack_errors(pack, dirname="graph-clients-shell")
    assert not pack_errors(SHELL, dirname="graph-clients-shell")


# -- a script the grammar does not parse ------------------------------------------------------------------------------------------

def test_a_read_write_redirect_does_not_lose_the_files_sites(tmp_path):
    """tree-sitter-bash rejects ``<>``; bash does not."""
    text = 'if (exec 3<>"/dev/tcp/h/$P") 2>/dev/null; then exit 1; fi\n$R GRAPH.QUERY g "CREATE (:Crank)"\n'
    assert got(tmp_path, text) == {(SCRIPT, W, "label:Crank")}


def test_an_unparsable_script_keeps_an_unresolved_site_per_line_that_names_a_query(tmp_path):
    text = """if then fi fi
# $R GRAPH.QUERY in a comment
$R GRAPH.QUERY g "CREATE (:Crank)"
$R GRAPH.RO_QUERY g "$q"
g.query("x")
"""
    assert sorted((f["edge"], f["key"], f["line"], f["status"]) for f in facts(tmp_path, text)) == [
        (R, LOST, 3, "possible"), (R, LOST, 4, "possible"), (R, LOST, 5, "possible"),
        (W, LOST, 3, "possible"), (W, LOST, 5, "possible")]


def test_an_unparsable_script_with_no_query_gives_nothing(tmp_path):
    assert got(tmp_path, "if then fi fi\necho hello\n") == set()


@pytest.mark.parametrize("text", [heredoc('g.query("CREATE (:Crank)")\ng.ro_query(x)'), 'if then fi fi\n$R GRAPH.QUERY g "$q"\n'],
                         ids=["heredoc", "unparsed"])
def test_the_sites_that_are_no_command_node_are_valid_bundle_records(tmp_path, text):
    from test_shell_extractor import assert_valid, snippet
    recs, _ = snippet(tmp_path, text)
    assert_valid(recs)
