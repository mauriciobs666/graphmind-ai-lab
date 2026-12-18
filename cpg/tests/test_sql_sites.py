"""C-1001 P3 B1: every planted SQL query site (the SQL text a Python database call runs) is a data fact or lands on `data:unresolved`.

`tests/golden/sql_sites/depot.py.txt` is an invented one-file unit; `facts.python.jsonl` is `extract.sc`'s output on it (recorded
through live Joern, stamped by `extract.sc.sha256`). The facts go through `assemble_bundle`, then `run_packs` with the shipped
`graph-clients-sql` pack. `CCG_SQLSITES_LIVE=1` re-records the facts into a temporary directory and compares (bounded local Joern).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

from ccg import refresh
from ccg.packrt import run_packs
from ccg.rulepack import load_pack
from extractors.joern import run
from extractors.joern.normalize import assemble_bundle, core
from test_query_text import canonical

CPG = Path(__file__).resolve().parent.parent
GOLD = CPG / "tests" / "golden" / "sql_sites"
PACK = CPG / "packs" / "graph-clients-sql" / "pack.yaml"
UUID = "11111111-1111-4111-8111-111111111111"

READ, WRITE, DEFINE, LOST = "READS", "WRITES", "DEFINES", None
CONFIRMED, POSSIBLE = "confirmed", "possible"
UNKNOWN = {(READ, LOST, POSSIBLE), (WRITE, LOST, POSSIBLE)}

# function -> {(edge, key, status)}; a key of None is the unresolved point. A function that is absent has no fact.
EXPECTED = {
    "Depot.__init__": {(DEFINE, "table:sqlcrates", CONFIRMED), (DEFINE, "table:sqlpallets", CONFIRMED)},   # executescript(module constant)
    "Depot.count": {(READ, "table:sqlcrates", CONFIRMED)},                          # self._db, literal
    "Depot.total": {(READ, "table:sqlcrates", CONFIRMED)},                          # a literal split over two lines
    "Depot.listed": {(READ, "table:sqlcrates", CONFIRMED)},                         # module constant
    "Depot.clear": {(WRITE, "table:sqlpallets", CONFIRMED)},
    "Depot.add": {(WRITE, "table:sqlcrates", CONFIRMED)},                           # executemany
    "Depot.stamp": {(WRITE, "table:sqlpallets", CONFIRMED)},                        # through a pass-through helper, which has no fact
    "Depot.keyword": {(READ, "table:sqlpallets", CONFIRMED)},                       # the text passed as `sql=`
    "Depot.concat": {(READ, "table:sqlcrates", CONFIRMED)},                         # `+` of two literals
    "Depot.named": {(READ, LOST, POSSIBLE)},                                        # f-string with a parameter table
    "Depot.prefixed": {(READ, LOST, POSSIBLE)},                                     # literal + parameter table
    "Depot.verb_unknown": UNKNOWN | {(READ, "table:sqlcrates", CONFIRMED)},         # an unreadable verb
    "Depot.opaque": UNKNOWN,                                                        # an unreadable text
    "Depot.asked": UNKNOWN,
    "Depot.script": UNKNOWN,
    "local": {(READ, "table:sqllocal", CONFIRMED)},                                 # a local connection
    "cursor_read": {(READ, "table:sqlcursor", CONFIRMED), (WRITE, "table:sqlcursor", CONFIRMED)},
    "migrate": {(DEFINE, "table:sqlmigrated", CONFIRMED), (WRITE, "table:sqlmigrated", CONFIRMED)},
    "fetch": {(READ, "table:sqlasync", CONFIRMED)},                                 # `async with db.execute(..)`
    "awaited": {(WRITE, "table:sqlawaited", CONFIRMED)},                            # `await`, three call kinds
    "keyed": {(READ, "table:sqlkeyed", CONFIRMED), (WRITE, "table:sqlkeyed", CONFIRMED),
              (WRITE, "table:sqlstated", CONFIRMED)},               # `operation=`, `query=` and `statement=`
    "joined": {(READ, "table:sqlleft", CONFIRMED), (READ, "table:sqlright", CONFIRMED), (WRITE, "table:sqltarget", CONFIRMED)},
    "not_sql_job": UNKNOWN,                                                         # `.execute(x)` of something else, unreadable
}
# The shapes of a small ledger (`shelf.py`): each of its functions is a sink of one table, none unresolved.
EXPECTED |= {
    "Shelf.__init__": {(DEFINE, "table:sqlshelf", CONFIRMED)},                      # PRAGMA and the schema script
    "Shelf.window_total": {(READ, "table:sqlshelf", CONFIRMED)},
    "Shelf.run_total": {(READ, "table:sqlshelf", CONFIRMED)},
    "Shelf.reserve": {(READ, "table:sqlshelf", CONFIRMED), (WRITE, "table:sqlshelf", CONFIRMED)},    # BEGIN/COMMIT/ROLLBACK add nothing
    "Shelf.settle": {(WRITE, "table:sqlshelf", CONFIRMED)},                         # through `_conclude`
    "Shelf.keep": {(WRITE, "table:sqlshelf", CONFIRMED)},
    "Shelf.release": {(READ, "table:sqlshelf", CONFIRMED), (WRITE, "table:sqlshelf", CONFIRMED)},
}
# `Depot._finish`, `Shelf._conclude` (the pass-through helper), `Depot.not_sql` and `not_a_database` (a text that is no SQL) have none.


FILES = {"depot.py": "depot.py.txt", "shelf.py": "shelf.py.txt"}


def stage_into(dest: Path) -> Path:
    for rel, name in FILES.items():
        (dest / rel).write_text((GOLD / name).read_text(encoding="utf-8"), encoding="utf-8")
    return dest


@pytest.fixture(scope="module")
def facts(tmp_path_factory):
    stage = tmp_path_factory.mktemp("sqlsites")
    stage_into(stage)
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "f"]):
        subprocess.run(["git", "-C", str(stage), *args], check=True, env=env)
    head = subprocess.check_output(["git", "-C", str(stage), "rev-parse", "HEAD"], text=True, env=env).strip()
    records, _ = assemble_bundle.assemble(lang="python", unit_root=".", repo_id="r", facts=core.load_facts(GOLD / "facts.python.jsonl"),
                                          stage=stage, astgen_dir=None, repo=stage, commit=head, audit_ids=[UUID],
                                          extract_script=run.EXTRACT_SC)
    return run_packs([records], [load_pack(PACK)])


def by_function(facts) -> dict[str, set]:
    out: dict[str, set] = {}
    for f in facts.accesses:
        out.setdefault(f["qname"].split("::")[-1], set()).add((f["edge"], f["key"], f["status"]))
    return out


@pytest.mark.parametrize("function", sorted(EXPECTED))
def test_a_planted_sql_site_is_an_edge_or_unresolved(facts, function):
    assert by_function(facts).get(function) == EXPECTED[function]


def test_no_other_function_has_a_fact(facts):
    assert set(by_function(facts)) == set(EXPECTED)


def test_a_table_taken_from_a_parameter_is_never_confirmed(facts):
    for fn in ("Depot.named", "Depot.prefixed", "Depot.opaque", "Depot.asked", "Depot.script", "not_sql_job"):
        assert all(status == POSSIBLE and key is None for _, key, status in by_function(facts)[fn])


def test_the_pack_is_in_the_default_packs():
    assert "graph-clients-sql" in refresh.DEFAULT_PACKS and PACK.is_file()


def test_the_recorded_facts_were_produced_by_the_current_extract_script():
    stamp = (GOLD / "extract.sc.sha256").read_text(encoding="utf-8").strip()
    assert stamp == hashlib.sha256(run.EXTRACT_SC.read_bytes()).hexdigest(), \
        "extract.sc changed since facts.python.jsonl was recorded: re-record it (CCG_SQLSITES_LIVE=1) and re-stamp"


def record(tmp_path: Path) -> list[str]:
    home = Path(os.environ.get("JOERN_HOME") or Path.home() / "joern" / "joern-cli")
    env = {**os.environ, "JAVA_OPTS": "-Xmx1500m"}
    (tmp_path / "src").mkdir()
    stage_into(tmp_path / "src")
    for argv in ([home / "joern-parse", tmp_path / "src", "--language", "pythonsrc", "-o", tmp_path / "p.cpg.bin"],
                 [home / "joern", "--script", run.EXTRACT_SC, "--param", f"cpgFile={tmp_path / 'p.cpg.bin'}",
                  "--param", f"out={tmp_path / 'facts.jsonl'}", "--param", "lang=python"]):
        subprocess.run(["timeout", "-s", "KILL", "200", *map(str, argv)], check=True, env=env, cwd=tmp_path, capture_output=True)
    return canonical(tmp_path / "facts.jsonl")


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CCG_SQLSITES_LIVE") != "1", reason="UNRUN: set CCG_SQLSITES_LIVE=1 (bounded local Joern, one JVM)")
def test_the_recorded_facts_are_what_the_shipped_script_writes_now(tmp_path):
    assert record(tmp_path) == canonical(GOLD / "facts.python.jsonl")
