"""C-1001 P3 M4 ("no query site disappears"): every call of ``query``, ``ro_query``, ``execute_command``, ``execute``, ``executemany`` or
``executescript`` has a fact (an edge or the unresolved point) or a reason in ``tests/data/query_site_exceptions.yaml``.

``tests/golden/unread_sites/shapes.py.txt`` is an invented one-file unit of the shapes that used to give nothing (a starred or variable
verb of ``execute_command``, a starred ``execute``/``query``); ``facts.python.jsonl`` is ``extract.sc``'s output on it (recorded through
live Joern, stamped by ``extract.sc.sha256``; ``CCG_UNREAD_LIVE=1`` re-records and compares). The sweep over the real repository reads a
build's stored bundles (``CCG_SWEEP_BUNDLES=<dir of *.bundle.jsonl>``; a skip is unrun).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from ccg.packrt import run_packs
from ccg.refresh import DEFAULT_PACKS
from extractors.joern import run
from extractors.joern.normalize import assemble_bundle, core
from query_sweep import SWEEP_CALLEES, load_bundle_units, load_packs, unaccounted
from test_query_text import canonical

CPG = Path(__file__).resolve().parent.parent
GOLD = CPG / "tests" / "golden" / "unread_sites"
EXCEPTIONS = CPG / "tests" / "data" / "query_site_exceptions.yaml"
UUID = "11111111-1111-4111-8111-111111111111"
READ, WRITE, LOST, POSSIBLE = "READS", "WRITES", None, "possible"
UNKNOWN = {(READ, LOST, POSSIBLE), (WRITE, LOST, POSSIBLE)}

# function -> {(edge, key, status)}; a function that is absent has no fact.
EXPECTED = {
    "starred": UNKNOWN,                         # `execute_command(*parts)`: the verb cannot be read
    "variable_verb": UNKNOWN,                   # `execute_command(verb, "gr", q)`
    "forwarded": UNKNOWN,                       # the same, whatever a caller passes
    "known": {("READS", "label:Lab03", "confirmed")},
    "starred_query": UNKNOWN,
    "gadget_ro": {(READ, LOST, POSSIBLE)},      # `ro_query(text)`, read-only
    "sql_starred": UNKNOWN,
}
# the planted exceptions: a command that is not a graph one, a query that names nothing
PLANTED = {("shapes.py", "other_verb", "execute_command"): 1, ("shapes.py", "ping", "query"): 1}


def stage_into(dest: Path) -> Path:
    (dest / "shapes.py").write_text((GOLD / "shapes.py.txt").read_text(encoding="utf-8"), encoding="utf-8")
    return dest


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    stage = stage_into(tmp_path_factory.mktemp("unread"))
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "f"]):
        subprocess.run(["git", "-C", str(stage), *args], check=True, env=env)
    head = subprocess.check_output(["git", "-C", str(stage), "rev-parse", "HEAD"], text=True, env=env).strip()
    recs, _ = assemble_bundle.assemble(lang="python", unit_root=".", repo_id="r", facts=core.load_facts(GOLD / "facts.python.jsonl"),
                                       stage=stage, astgen_dir=None, repo=stage, commit=head, audit_ids=[UUID],
                                       extract_script=run.EXTRACT_SC)
    return recs


def by_function(facts) -> dict[str, set]:
    out: dict[str, set] = {}
    for f in facts.accesses:
        out.setdefault(f["qname"].split("::")[-1], set()).add((f["edge"], f["key"], f["status"]))
    return out


def without(*names):
    return [n for n in DEFAULT_PACKS if n not in names]


@pytest.mark.parametrize("function", sorted(EXPECTED))
def test_a_shape_that_gave_nothing_is_an_edge_or_the_unresolved_point(records, function):
    got = by_function(run_packs([records], load_packs(CPG, DEFAULT_PACKS)))
    assert got.get(function) == EXPECTED[function]


def test_only_the_planted_exceptions_have_no_fact(records):
    assert unaccounted([records], load_packs(CPG, DEFAULT_PACKS)) == PLANTED


@pytest.mark.parametrize("pack, lost", [
    ("graph-clients", {"starred", "variable_verb", "forwarded", "known", "starred_query", "gadget_ro"}),
    ("graph-clients-sql", {"sql_starred", "sql_known"}),
])
def test_removing_a_pack_makes_the_sweep_list_its_sites(records, pack, lost):
    listed = {fn for _, fn, _ in unaccounted([records], load_packs(CPG, without(pack)))}
    assert lost <= listed


def test_a_markdown_mention_is_no_query_site():
    mention = {"type": "callsite", "id": "c", "symbolId": "s", "calleeName": "query", "callKind": "mention", "targets": [], "line": 1}
    doc = {"type": "symbol", "id": "s", "fileId": "f", "path": "x.md", "qname": "x.md::<document>", "kind": "function"}
    file = {"type": "file", "id": "f", "path": "x.md", "unitId": "U", "role": "primary", "lang": "markdown"}
    assert unaccounted([[file, doc, mention]], []) == {}


def test_the_swept_callees_are_the_six_the_review_names():
    assert SWEEP_CALLEES == {"query", "ro_query", "execute_command", "execute", "executemany", "executescript"}


def test_the_recorded_facts_were_produced_by_the_current_extract_script():
    stamp = (GOLD / "extract.sc.sha256").read_text(encoding="utf-8").strip()
    assert stamp == hashlib.sha256(run.EXTRACT_SC.read_bytes()).hexdigest(), \
        "extract.sc changed since facts.python.jsonl was recorded: re-record it (CCG_UNREAD_LIVE=1) and re-stamp"


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CCG_UNREAD_LIVE") != "1", reason="UNRUN: set CCG_UNREAD_LIVE=1 (bounded local Joern, one JVM)")
def test_the_recorded_facts_are_what_the_shipped_script_writes_now(tmp_path):
    home = Path(os.environ.get("JOERN_HOME") or Path.home() / "joern" / "joern-cli")
    env = {**os.environ, "JAVA_OPTS": "-Xmx1500m"}
    (tmp_path / "src").mkdir()
    stage_into(tmp_path / "src")
    for argv in ([home / "joern-parse", tmp_path / "src", "--language", "pythonsrc", "-o", tmp_path / "p.cpg.bin"],
                 [home / "joern", "--script", run.EXTRACT_SC, "--param", f"cpgFile={tmp_path / 'p.cpg.bin'}",
                  "--param", f"out={tmp_path / 'facts.jsonl'}", "--param", "lang=python"]):
        subprocess.run(["timeout", "-s", "KILL", "200", *map(str, argv)], check=True, env=env, cwd=tmp_path, capture_output=True)
    assert canonical(tmp_path / "facts.jsonl") == canonical(GOLD / "facts.python.jsonl")


# -- the exception list and the sweep over the repository ---------------------------------------------------------------------------

REASONS = ("names no label, type or table:", "not a graph or database command:", "schema metadata only:", "pass-through helper:")


def exceptions() -> list[dict]:
    return yaml.safe_load(EXCEPTIONS.read_text(encoding="utf-8"))["exceptions"]


def test_every_exception_names_a_function_a_swept_callee_a_count_and_a_reason_of_a_closed_kind():
    listed = exceptions()
    assert all(set(e) == {"file", "function", "callee", "sites", "why"} and e["callee"] in SWEEP_CALLEES
               and isinstance(e["sites"], int) and e["sites"] > 0 and e["why"].startswith(REASONS) for e in listed)
    keys = [(e["file"], e["function"], e["callee"]) for e in listed]
    assert len(keys) == len(set(keys)) and keys == sorted(keys)


@pytest.mark.skipif(not os.environ.get("CCG_SWEEP_BUNDLES"), reason="UNRUN: set CCG_SWEEP_BUNDLES=<dir of a build's *.bundle.jsonl>")
def test_every_query_site_of_the_repository_has_a_fact_or_an_exception():
    left = unaccounted(load_bundle_units(Path(os.environ["CCG_SWEEP_BUNDLES"])), load_packs(CPG, DEFAULT_PACKS))
    listed = {(e["file"], e["function"], e["callee"]): e["sites"] for e in exceptions()}
    assert left == listed


# -- shapes that are named limits (`extractors/joern/README.md`, "Query sites that stay without a fact") ---------------------------------
# The sweep cannot see them (the callee is not one of the six, or the call is text inside a string), so the census must hold none.

LIMIT_PATTERNS = {
    "an alias of a query method": (r"^\s*\w+\s*=\s*[A-Za-z0-9_.]+\.(ro_)?query\s*(#.*)?$|^\s*\w+\s*=\s*[A-Za-z0-9_.]+\.execute(_command|many|script)?\s*(#.*)?$", "*.py"),
    "getattr naming a query method": (r"getattr\([^)]*[\"'](ro_)?query[\"']|getattr\([^)]*[\"']execute(_command|many|script)?[\"']", "*.py"),
    "a query method handed to a thread or executor": (r"(to_thread|run_in_executor)\(.*\.(ro_)?(query|execute(_command|many|script)?)\b", "*.py"),
    "call_procedure": (r"\.call_procedure\(", "*.py"),
    "a query command inside bash -c, ssh or python -c in a shell script": (r"\b(bash|sh|python3?)\b.*\s-c\s.*(GRAPH\.(RO_)?(QUERY|PROFILE)|\.(ro_)?query\()|\bssh\b.*GRAPH\.(RO_)?(QUERY|PROFILE)", "*.sh"),
    "a python -c launch with its query text inline in the argv": (r"[\"']-c[\"']\s*,\s*[a-z]*[\"'].*(GRAPH\.(RO_)?(QUERY|PROFILE)|\.(ro_)?query\()", "*.py"),
}


def accepted_aliases() -> set[tuple[str, str]]:
    return {(e["file"], e["text"]) for e in yaml.safe_load(EXCEPTIONS.read_text(encoding="utf-8")).get("aliases", [])}


def census_hits(pattern: str, glob: str) -> list[str]:
    from test_expected_scripts import REPO_ROOT, DEFAULT_MANIFEST, load_manifest, _excluder  # the same built scope
    done = subprocess.run(["git", "-C", str(REPO_ROOT), "grep", "-nE", pattern, "--", glob], capture_output=True, text=True)
    (repo,) = load_manifest(DEFAULT_MANIFEST).repos
    excluded = _excluder(repo)
    hits = [h.split(":", 2) for h in done.stdout.splitlines()]
    return [":".join(h) for h in hits if not excluded(h[0]) and (h[0], h[2].strip()) not in accepted_aliases()]


@pytest.mark.parametrize("name", sorted(LIMIT_PATTERNS))
def test_a_named_limit_shape_has_no_occurrence_in_the_built_scope(name):
    pattern, glob = LIMIT_PATTERNS[name]
    assert census_hits(pattern, glob) == []


def test_the_limit_guard_sees_a_planted_occurrence(tmp_path):
    repo = tmp_path
    (repo / "a.py").write_text("await asyncio.to_thread(self._db.execute, q)\nrun = g.query\nx = getattr(g, 'ro_query')\nsubprocess.run([py, \"-c\", \"g.query(1)\"])\nk = g.call_procedure('p')\n", encoding="utf-8")
    (repo / "b.sh").write_text('ssh host "redis-cli GRAPH.QUERY g q"\n', encoding="utf-8")
    (repo / "c.sh").write_text('bash -c "redis-cli GRAPH.RO_QUERY g q"\npython3 -c "g.query(1)"\n', encoding="utf-8")
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    for args in (["init", "-q"], ["add", "."]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, env=env)
    for name, (pattern, glob) in LIMIT_PATTERNS.items():
        hit = subprocess.run(["git", "-C", str(repo), "grep", "-nE", pattern, "--", glob], capture_output=True, text=True).stdout
        assert hit, name


def test_every_accepted_alias_is_still_a_line_of_its_file():
    lines = {(f, t) for f, t in accepted_aliases() for ln in (CPG.parent / f).read_text(encoding="utf-8").splitlines() if ln.strip() == t}
    assert lines == accepted_aliases()
