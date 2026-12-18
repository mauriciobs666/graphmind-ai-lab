"""C-1001 P3 step A5, LIVE on a throwaway instance only (``infra/ccg-falkordb.sh --throwaway up``; ``-m live``): the seven data queries and a planted-label answer.

Needs ``CCG_FALKORDB_PORT`` (the throwaway's port) and ``CCG_CONFIG_DIR`` (a scratch dir holding ``falkordb-admin.pass``); ``CCG_REQUIRE_LIVE=1`` makes a missing instance a failure.
The oracle is the unit tier's reader: every new query returns the same rows over ``CypherReader`` and ``AnswerReader`` on the same planted world (invented names), and the
planted-label answers are byte-identical over both."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from engine_answer_helpers import AnswerReader
from loader_helpers import admin_password, skip_or_fail, snapshot_row, throwaway_port
from test_engine_data_answer import cp_anchor, sym_anchor, world as planted

from ccg import answer, sysname
from ccg.engine import answer_build as AB
from ccg.engine.reader import CypherReader
from ccg.store import acl
from ccg.store import loader as L

HOST = "127.0.0.1"
SYSTEM = f"a5data{os.getpid() % 1000}"
pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    port = throwaway_port()
    if port is None:
        skip_or_fail("no throwaway instance (or the docker CLI cannot start): start one with cpg/infra/ccg-falkordb.sh --throwaway up and export "
                     "CCG_FALKORDB_PORT and CCG_CONFIG_DIR (a scratch dir)")
    try:
        pw = admin_password()
    except FileNotFoundError as exc:
        skip_or_fail(f"throwaway admin password not readable ({exc})")
    admin = L.connect(HOST, port, username=None, password=pw)
    cred = tmp_path_factory.mktemp("ccg-credentials-a5data")
    graph, ids_ = planted()
    graph.rows.snapshot = snapshot_row(SYSTEM, "a5data")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CCG_CREDENTIALS_DIR", str(cred))
        users = acl.create_users(admin, SYSTEM)
        creds = acl.read_credentials(SYSTEM)
    w = SimpleNamespace(graph=graph, ids=ids_, snapshot=graph.rows.snapshot)
    try:
        build_db = L.connect(HOST, port, username=sysname.acl_user("build", SYSTEM), password=creds["build"])
        report = L.load(L.LiveStore(build_db, SYSTEM), graph.rows, SYSTEM)
        admin.connection.rename(report.build_key, sysname.live_key(SYSTEM))
        w.db = L.connect(HOST, port, username=sysname.acl_user("engine", SYSTEM), password=creds["engine"])
        yield w
    finally:
        for key in list(admin.connection.scan_iter(match=f"ccg_{SYSTEM}*")):
            admin.connection.delete(key)
        for user in users:
            admin.connection.execute_command("ACL", "DELUSER", user)


def _memory(w):
    s = w.snapshot
    return AnswerReader(w.graph, [(s["snapshotId"], s["verdictLogOffset"], s["verdictLogHash"], s["graphModelVersion"], s["bundleSchemaVersion"])])


def _norm(rows):
    return sorted(tuple(r) for r in rows)


def test_the_seven_data_queries_return_the_same_rows_over_the_store_and_over_the_memory_reader(live):
    ids_, rd, mem = live.ids, CypherReader(live.db, SYSTEM), _memory(live)
    cps = [ids_[c] for c in ("cpA", "cpB", "cpC", "cpU", "envX", "envU")]
    sites = [i for n, i in ids_.items() if n.startswith("cs")] or []
    fns = [ids_[n] for n in ("WA", "RA", "RC", "RB", "U", "RU", "RX")]
    cases = [("reads_in", {"ids": cps}), ("reads_out", {"ids": sites}), ("writer_sites", {"ids": fns}), ("writes_in:CallSite", {"ids": cps}),
             ("writes_in:ConfigEntry", {"ids": cps}), ("writes_out:CallSite", {"ids": sites}), ("writes_out:ConfigEntry", {"ids": [ids_["e_x"]]})]
    seen = 0
    for name, params in cases:
        got, want = _norm(rd.read(name, params)), _norm(mem.read(name, params))
        assert got == want, name
        seen += len(got)
    assert seen > 0, "queries that return nothing prove nothing"


@pytest.mark.parametrize("make,name,question", [(cp_anchor, "cpA", "impact"), (sym_anchor, "WA", "impact"), (sym_anchor, "RU", "depends-on")])
def test_a_planted_label_answer_over_the_store_is_valid_and_byte_identical_to_the_memory_one(live, make, name, question):
    a = make(live.graph, live.ids, name)
    got = AB.build_answer(CypherReader(live.db, SYSTEM), a, question=question)
    want = AB.build_answer(_memory(live), a, question=question)
    answer.validate(got)
    assert answer.dumps(got) == answer.dumps(want)
    assert got["answerSchemaVersion"] == "1.3" and got["groups"] and got["notices"] == [{"code": "two-unreadable-queries-not-followed"}]
