"""P3 step A6: the data-stratum scorer (``eval/tools/data_score.py``; ``-p3-ml.md`` §2, §4). Offline, synthetic keys and answers.

Every held-out path here is synthetic: ``HOME`` points into ``tmp_path`` for every test, so the custodian area is a temporary directory."""
import hashlib
import json
from collections import Counter

import pytest

import gate_helpers as H
from gate_helpers import G

import data_score as D

A, UNRESOLVED = "label:A", "data:unresolved"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    return h


def area(home):
    return home / ".local" / "share" / "ccg-eval" / "p3-000000000000"


class W:
    """A data graph: every function has one call site with a READS or WRITES edge to one data point. Lines 5-20 in every function."""

    def __init__(self):
        self.snap = H.DictSnapshot()
        for n in (A, UNRESOLVED, "label:B"):
            self.snap.add_node("ContractPoint", D.cp_id(n))
        self.fns = {}

    def fn(self, fname, point=A, etype="READS", path=None, edge=True):
        i = len(self.fns) + 1
        sid, cs = f"{i:032x}", f"{i + 1000:032x}"
        path = path or f"svc/{fname}.py"
        qname = f"{path}::{fname}"
        self.snap.add_symbol(sid, qname, 5, 20)
        self.snap.add_node("CallSite", cs)
        self.snap.add_edge("HAS_CALL", ("Symbol", sid), ("CallSite", cs))
        if edge:
            self.snap.add_edge(etype, ("CallSite", cs), ("ContractPoint", D.cp_id(point)))
        self.fns[fname] = (sid, cs, qname, etype, point)
        return fname

    def rec(self, fname, name=A, lines=(10,)):
        qname = self.fns[fname][2]
        return {"schema": D.KEY_SCHEMA, "name": name, "lines": list(lines), "access": ["read"], "runtime": False,
                "impacted": {"type": "symbol", "repoId": "r", "path": qname.split("::")[0], "qname": qname}}

    def item(self, fname, status="confirmed", start=None, distance=1):
        sid, cs, qname, etype, point = self.fns[fname]
        chain = [H.hop0("ContractPoint", D.cp_id(start or point)), H.hopn("CallSite", cs, etype, "<-", status, path=qname.split("::")[0], line=10),
                 H.hopn("Symbol", sid, "HAS_CALL", "<-", status)]
        return {**H.ans_item(H.sym_subject(sid, qname, 5, 20), chain, status), "distance": distance}


def group(members, kind=D.GROUP_KIND):
    return {"kind": kind, "key": D.cp_id(A), "reason": "runtime-built", "count": len(members), "members": members}


def run_of(items=(), groups=(), name=A, **more):
    req = D.build_request(name)
    return {"schema": D.RUN_SCHEMA, "snapshotId": H.SNAP, "answers": {name: {"request": req, "answer": H.answer(req, items, groups)}, **more}}


def records(path):
    return D.load_key(path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return path


def key(tmp_path, *recs):
    return records(write_jsonl(tmp_path / "k.jsonl", list(recs)))


def labels_for(tmp_path, rows, real=()):
    """Label every exported item: real (with a path:line) when its function name is in ``real``."""
    return write_jsonl(tmp_path / "labels.jsonl", [{"labelId": r["labelId"], "real": r["subject"]["qname"].split("::")[1] in real,
                                                    "at": "svc/x.py:3"} for r in D.export_for_labels(rows)])


# ----------------------------------------------------------------------------- hit rule

@pytest.mark.parametrize("etype", ["READS", "WRITES"])
def test_a_real_data_hop_hits(tmp_path, etype):
    w = W()
    w.fn("f", etype=etype)
    r = D.score(key(tmp_path, w.rec("f")), run_of([w.item("f")]), w.snap)
    assert (r["hits"], r["misses"], r["hitsByAskedName"]) == (1, 0, 1)


@pytest.mark.parametrize("etype", ["READS", "WRITES"])
@pytest.mark.parametrize("other_edges", [True, False])
def test_a_fabricated_data_hop_is_a_miss_even_when_the_graph_holds_none_of_that_type(tmp_path, etype, other_edges):
    w = W()
    w.fn("f", etype=etype, edge=False)
    if other_edges:
        w.fn("g", etype=etype)
    r = D.score(key(tmp_path, w.rec("f")), run_of([w.item("f")]), w.snap)
    assert (r["hits"], r["missReasons"]) == (0, {"no-qualifying-item": 1})
    assert r["blocking"]["harnessErrors"] == {}


def test_the_pinned_gate_replay_is_unchanged():
    w = W()
    w.fn("f", edge=False)
    assert G.replay_chain(w.item("f")["chain"], w.snap) == ("error", "class-D-not-loaded")


def test_a_grouped_member_chained_from_unresolved_hits_and_an_ungrouped_one_misses(tmp_path):
    w = W()
    w.fn("dyn", point=UNRESOLVED)
    k = key(tmp_path, w.rec("dyn"))
    it = w.item("dyn", "possible")
    grouped = D.score(k, run_of(groups=[group([it])]), w.snap)
    assert (grouped["hits"], grouped["hitsByUnresolvedGroupOnly"], grouped["hitsByAskedName"]) == (1, 1, 0)
    assert D.score(k, run_of([it]), w.snap)["misses"] == 1
    assert D.score(k, run_of(groups=[group([it], "other-possible-callees")]), w.snap)["misses"] == 1


def test_a_chain_from_another_named_point_is_a_miss_even_grouped(tmp_path):
    w = W()
    w.fn("b", point="label:B")
    r = D.score(key(tmp_path, w.rec("b")), run_of(groups=[group([w.item("b", "possible")])]), w.snap)
    assert r["misses"] == 1


def test_an_answer_asked_under_another_walk_version_is_void_not_scored(tmp_path):
    """A8 F2: a rescore must not credit answers the current walk did not produce (an old run file would show the old figures under the new fingerprint)."""
    w = W()
    w.fn("f")
    k = key(tmp_path, w.rec("f"))
    run = run_of([w.item("f")])
    assert D.answer_state(run, A) == ("ok", "")
    run["answers"][A]["answer"]["recipe"]["algorithm"]["version"] = "1.4"
    state, detail = D.answer_state(run, A)
    assert state == "void" and detail == "algorithm-version:1.4"
    r = D.score(k, run, w.snap)
    assert r["blocking"]["voidItems"] == 1 and r["verdict"] == "NO-GO" and r["listed"]["total"] == 0
    assert D.score_items(k, run, w.snap)[0][k[0]["itemId"]] == {"outcome": "void", "reason": "algorithm-version"}
    del run["answers"][A]["answer"]["recipe"]                                   # no recipe names no version: refused too
    assert D.answer_state(run, A) == ("void", "algorithm-version:absent")


def test_a_name_that_was_not_asked_an_engine_error_and_a_void_stamp(tmp_path):
    w = W()
    w.fn("f")
    w.fn("b", point="label:B")
    k = key(tmp_path, w.rec("f"), w.rec("b", "label:B"))
    r = D.score(k, run_of([w.item("f")]), w.snap)
    assert r["missReasons"] == {"anchor-not-in-graph": 1}
    r = D.score(k, run_of([w.item("f")], **{"label:B": {"outcome": "engine-error", "exceptionClass": "ValueError"}}), w.snap)
    assert r["missReasons"] == {"engine-error": 1}
    run = run_of([w.item("f")])
    run["answers"][A]["answer"]["stamp"]["verdictLogOffset"] = 1
    r = D.score(k, run, w.snap)
    assert r["blocking"]["voidItems"] == 1 and r["verdict"] == "NO-GO" and r["listed"]["total"] == 0


# ----------------------------------------------------------------------------- labels, precision, noise

def noisy_world(possible_false, confirmed_false=0, real_key=1):
    w = W()
    keys = [w.fn(f"k{i}") for i in range(real_key)]
    bad_p = [w.fn(f"p{i}") for i in range(possible_false)]
    bad_c = [w.fn(f"c{i}") for i in range(confirmed_false)]
    items = [w.item(f) for f in keys + bad_c] + [w.item(f, "possible") for f in bad_p]
    return w, keys, items


def run_scored(tmp_path, w, keys, items, real=()):
    k = key(tmp_path, *[w.rec(f) for f in keys])
    run = run_of(items)
    lab = labels_for(tmp_path, D.listed_items(k, run, w.snap)[0], real)
    return D.score(k, run, w.snap, lab)


def test_export_carries_no_status_and_no_key_items(tmp_path):
    w = W()
    for f, point in (("k", A), ("conf", A), ("poss", UNRESOLVED)):
        w.fn(f, point=point)
    k = key(tmp_path, w.rec("k"))
    run = run_of([w.item("k"), w.item("conf")], [group([w.item("poss", "possible", distance=2)])])
    out = D.export_for_labels(D.listed_items(k, run, w.snap)[0])
    assert sorted(r["subject"]["qname"].split("::")[1] for r in out) == ["conf", "poss"]
    text = json.dumps(out)
    for leak in ("confirmed", "possible", "status", "reason", "group", "runtime", D.cp_id(A), D.cp_id(UNRESOLVED), "ContractPoint"):
        assert leak not in text, leak
    assert {r["distance"] for r in out} == {1, 2} and all(r["chain"][0]["line"] == 10 for r in out)
    assert [r["labelId"] for r in out] == sorted(r["labelId"] for r in out)
    a, b = (r["chain"] for r in out)
    assert [sorted(h) for h in a] == [sorted(h) for h in b]             # a grouped and an ungrouped chain look the same


def test_confirmed_precision_counts_every_confirmed_and_noise_pools_wrong_possible(tmp_path):
    w = W()
    for f in ("k", "extra", "wrongc", "wrongp1", "wrongp2"):
        w.fn(f)
    items = [w.item("k"), w.item("extra", "possible"), w.item("wrongc")]
    grouped = [group([w.item("wrongp1", "possible", distance=2), w.item("wrongp2", "possible", distance=4)])]
    k = key(tmp_path, w.rec("k"))
    run = run_of(items, grouped)
    r = D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0], real=("extra",)))
    assert (r["confirmedPrecision"]["k"], r["confirmedPrecision"]["n"]) == (1, 2)
    assert r["noise"]["pooled"] == {"wrongPossible": 2, "realListed": 2, "perReal": 1.0}
    assert r["noise"]["byDistance"]["1"] == {"wrongPossible": 0, "realListed": 2, "perReal": 0.0}
    assert r["noise"]["byDistance"]["2"]["wrongPossible"] == 1 and r["noise"]["byDistance"]["3+"]["wrongPossible"] == 1
    assert r["listed"] == {"total": 5, "confirmed": 2, "possible": 3, "inKey": 1, "toLabel": 4, "otherStatus": 0, "realWithoutPathLine": 0}
    assert r["verdict"] == "NO-GO" and [d["qname"].split("::")[1] for d in r["falseItems"]] == ["wrongc", "wrongp1", "wrongp2"]


def test_noise_breaks_down_by_code_set(tmp_path):
    w = W()
    for f, p in (("k", None), ("t", "svc/tests/test_t.py"), ("d", "x/docs/d.py"), ("c", "cpg/c.py"), ("s", None)):
        w.fn(f, path=p)
    items = [w.item("k")] + [w.item(f, "possible") for f in ("t", "d", "c", "s")]
    r = run_scored(tmp_path, w, ["k"], items)
    codes = r["noise"]["byCode"]
    assert {c: v["wrongPossible"] for c, v in codes.items()} == {"census": 1, "test": 1, "docs": 1, "other": 1}
    assert codes["census"]["realListed"] == 1


def test_an_item_listed_by_two_answers_counts_twice(tmp_path):
    w = W()
    w.fn("k")
    w.fn("kb", point="label:B")
    k = key(tmp_path, w.rec("k"), w.rec("kb", "label:B"))
    w.fn("x", point=UNRESOLVED)
    x = w.item("x", "possible")
    run = run_of([w.item("k")], [group([x])], **{"label:B": run_of([w.item("kb")], [group([x])], name="label:B")["answers"]["label:B"]})
    r = D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]))
    assert r["noise"]["pooled"] == {"wrongPossible": 2, "realListed": 2, "perReal": 1.0}


@pytest.mark.parametrize("wrong,expected", [(4, "GO"), (5, "NO-GO")])
def test_noise_bound_is_four_wrong_possible_per_real(tmp_path, wrong, expected):
    w, keys, items = noisy_world(wrong)
    assert run_scored(tmp_path, w, keys, items)["verdict"] == expected


@pytest.mark.parametrize("real,expected", [(19, "GO"), (18, "NO-GO")])
def test_precision_bound_is_95_percent(tmp_path, real, expected):
    w, keys, items = noisy_world(0, confirmed_false=20 - real, real_key=real)
    r = run_scored(tmp_path, w, keys, items)
    assert (r["confirmedPrecision"]["k"], r["confirmedPrecision"]["n"], r["verdict"]) == (real, 20, expected)


def test_no_confirmed_item_or_no_labels_is_not_a_go(tmp_path):
    w = W()
    w.fn("k")
    k = key(tmp_path, w.rec("k"))
    run = run_of([w.item("k", "possible")])
    assert D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]))["verdict"] == "NO-GO"
    r = D.score(k, run_of([w.item("k")]), w.snap)
    assert r["verdict"] == "NO-GO" and r["confirmedPrecision"] is None and r["noise"] is None


def test_a_miss_is_not_a_go(tmp_path):
    w, keys, items = noisy_world(0, real_key=2)
    r = run_scored(tmp_path, w, keys, items[:1])
    assert r["verdict"] == "NO-GO" and len(r["devMisses"]) == 1


def test_a_real_label_without_path_line_is_not_real_and_a_missing_label_is_bad_input(tmp_path):
    w = W()
    for f in ("k", "x"):
        w.fn(f)
    k = key(tmp_path, w.rec("k"))
    run = run_of([w.item("k"), w.item("x")])
    lid = D.export_for_labels(D.listed_items(k, run, w.snap)[0])[0]["labelId"]
    r = D.score(k, run, w.snap, write_jsonl(tmp_path / "l.jsonl", [{"labelId": lid, "real": True}]))
    assert r["listed"]["realWithoutPathLine"] == 1 and r["confirmedPrecision"]["k"] == 1
    with pytest.raises(D.BadInput, match="1 listed items have no label"):
        D.score(k, run, w.snap, write_jsonl(tmp_path / "l2.jsonl", []))


def test_dev_omissions_count_real_distance_one_census_items_and_flag_over_five_percent(tmp_path):
    w = W()
    keys = [w.fn(f"k{i}") for i in range(20)]
    w.fn("om")
    w.fn("far")
    items = [w.item(f) for f in keys] + [w.item("om"), w.item("far", distance=2)]
    r = run_scored(tmp_path, w, keys, items, real=("om", "far"))
    assert r["devOmissions"] == {"count": 1, "keyItems": 20, "writerRecheckDue": False}
    w.fn("om2")
    r = run_scored(tmp_path, w, keys, items + [w.item("om2")], real=("om", "om2"))
    assert r["devOmissions"] == {"count": 2, "keyItems": 20, "writerRecheckDue": True}


def test_key_validation(tmp_path):
    w = W()
    w.fn("f")
    with pytest.raises(D.BadInput, match="repeats"):
        key(tmp_path, w.rec("f"), w.rec("f"))
    with pytest.raises(D.BadInput, match="record 1"):
        key(tmp_path, {**w.rec("f"), "name": "A"})
    with pytest.raises(D.BadInput, match="record 1"):
        key(tmp_path, {**w.rec("f"), "lines": []})


def test_the_committed_dev_items_load():
    rows = D.load_key(D.DEV_KEY)
    assert len(rows) == 90 and len({r["name"] for r in rows}) == 10


# ----------------------------------------------------------------------------- the CLI and the held-out refusal

class Env:
    """A dev key, a synthetic held-out list under the temporary custodian area with its manifest, and a passing dev report."""

    def __init__(self, tmp_path, home):
        self.w = W()
        self.w.fn("f")
        self.w.fn("g")
        self.tmp = tmp_path
        self.dev_key = write_jsonl(tmp_path / "dev.jsonl", [self.w.rec("f")])
        self.tree = tmp_path / "tree"
        for rel in ("ccg/engine/bfs.py", "ccg/answer.py", "clients/common.py", "eval/tools/gate.py"):
            (self.tree / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / rel).write_text("x = 1\n")
        self.git = ("head0", True)
        self.root = area(home)
        self.held = write_jsonl(self.root / "heldout" / "ac5-data.jsonl", [self.w.rec("g")])
        data = self.held.read_bytes()
        self.manifest = tmp_path / "manifest.json"
        self.manifest.write_text(json.dumps({"schema": "ccg-heldout-manifest-v1", "evalCommit": "a" * 40, "splitSeed": "ccg-p3-split-v1",
                                             "files": [{"name": "ac5-data.jsonl", "sha256": hashlib.sha256(data).hexdigest(),
                                                        "bytes": len(data), "items": 1, "names": 1}]}))

    def main(self, *argv, ask=None):
        return D.main([str(a) for a in argv], snapshot=self.w.snap, manifest=self.manifest, dev_key=self.dev_key, root=self.tree,
                      git_state=lambda: self.git,
                      ask=ask or (lambda req: H.answer(req, [self.w.item("f"), self.w.item("g", "possible")])))

    def dev_report(self):
        t = self.tmp
        assert self.main("ask", "--key", self.dev_key, "--out", t / "run.json") == 0
        assert self.main("export", "--key", self.dev_key, "--run", t / "run.json", "--out", t / "items.jsonl") == 0
        [row] = [json.loads(l) for l in (t / "items.jsonl").read_text().splitlines()]
        write_jsonl(t / "lab.jsonl", [{"labelId": row["labelId"], "real": False}])
        assert self.main("score", "--key", self.dev_key, "--run", t / "run.json", "--labels", t / "lab.jsonl", "--out", t / "dev-report.json") == 0
        return t / "dev-report.json"


@pytest.fixture
def env(tmp_path, home):
    return Env(tmp_path, home)


def refused(env, capsys, *argv, why):
    assert env.main(*argv) == 2
    assert why in capsys.readouterr().err


def test_held_out_paths_are_refused_outside_the_gate_run(env, capsys):
    t = env.tmp
    refused(env, capsys, "ask", "--key", env.held, "--out", t / "r.json", why="custodian area")
    assert not (t / "r.json").exists()
    refused(env, capsys, "ask", "--key", env.dev_key, "--out", env.root / "r.json", why="custodian area")
    for verb, flag in (("export", "--run"), ("score", "--run")):
        refused(env, capsys, verb, "--key", env.dev_key, flag, env.root / "r.json", "--out", t / "o", why="custodian area")
    env.dev_report()
    refused(env, capsys, "score", "--key", env.dev_key, "--run", t / "run.json", "--labels", env.root / "l", "--out", t / "o", why="custodian area")


def test_a_symlink_into_the_custodian_area_and_a_copy_of_the_list_are_refused(env, capsys):
    t = env.tmp
    (t / "link").symlink_to(env.root)
    refused(env, capsys, "ask", "--key", t / "link" / "heldout" / "ac5-data.jsonl", "--out", t / "r", why="custodian area")
    (t / "copy.jsonl").write_bytes(env.held.read_bytes())
    refused(env, capsys, "ask", "--key", t / "copy.jsonl", "--out", t / "r", why="is the held-out list")


def test_the_gate_run_asks_once_and_reports_counts_only(env, capsys):
    dev = env.dev_report()
    run, items, report = env.root / "work" / "run.json", env.root / "work" / "items.jsonl", env.tmp / "gate.json"
    gate = ("--gate-run", "--dev-result", dev)
    capsys.readouterr()
    def ask(req):
        return H.answer(req, [env.w.item("g"), env.w.item("f", "possible")])

    assert env.main("ask", "--key", env.held, "--out", run, *gate, ask=ask) == 0
    assert env.main("export", "--key", env.held, "--run", run, "--out", items, *gate) == 0
    [row] = [json.loads(l) for l in items.read_text().splitlines()]
    lab = write_jsonl(env.root / "work" / "lab.jsonl", [{"labelId": row["labelId"], "real": False}])
    assert env.main("score", "--key", env.held, "--run", run, "--labels", lab, "--out", report, *gate) == 0
    doc = json.loads(report.read_text())
    assert doc["mode"] == "gate" and doc["verdict"] == "GO" and "devMisses" not in doc and "falseItems" not in doc
    out = capsys.readouterr()
    for text in (report.read_text(), out.out, out.err):
        assert "svc/" not in text and "label:A" not in text
    refused(env, capsys, "ask", "--key", env.held, "--out", env.root / "work" / "again.json", *gate, why="asked once")


def test_a_failed_ask_spends_nothing(env):
    dev = env.dev_report()
    gate = ("--gate-run", "--dev-result", dev)

    def boom(req):
        raise ConnectionError("down")

    assert env.main("ask", "--key", env.held, "--out", env.root / "run.json", *gate, ask=boom) == 4
    assert env.main("ask", "--key", env.held, "--out", env.root / "run.json", *gate) == 0


def test_the_gate_run_needs_a_go_dev_report_of_the_dev_items_on_this_build(env, capsys):
    dev = env.dev_report()
    out = env.root / "run.json"
    refused(env, capsys, "ask", "--key", env.held, "--out", out, "--gate-run", why="needs --dev-result")
    good = json.loads(dev.read_text())
    for change, why in (({"verdict": "NO-GO"}, "not a GO"), ({"mode": "gate"}, "not a GO"), ({"snapshotId": "other"}, "another snapshot"),
                        ({"keySha256": "0" * 64}, "committed dev items")):
        dev.write_text(json.dumps({**good, **change}))
        refused(env, capsys, "ask", "--key", env.held, "--out", out, "--gate-run", "--dev-result", dev, why=why)
    assert not out.exists()


def test_the_gate_run_verifies_the_manifest_and_keeps_item_outputs_in_the_custodian_area(env, capsys):
    dev = env.dev_report()
    gate = ("--gate-run", "--dev-result", dev)
    refused(env, capsys, "ask", "--key", env.held, "--out", env.tmp / "run.json", *gate, why="under the custodian area")
    refused(env, capsys, "ask", "--key", env.dev_key, "--out", env.root / "run.json", *gate, why="under the custodian area")
    env.held.write_bytes(env.held.read_bytes() + b"\n")
    refused(env, capsys, "ask", "--key", env.held, "--out", env.root / "run.json", *gate, why="differs from the manifest: bytes, sha256")


def test_a_run_file_of_another_key_or_snapshot_is_refused(env, capsys):
    env.dev_report()
    t = env.tmp
    other = write_jsonl(t / "other.jsonl", [env.w.rec("g", lines=(11,))])
    refused(env, capsys, "score", "--key", other, "--run", t / "run.json", "--out", t / "o", why="not the run of this key")
    env.w.snap.sid = "moved"
    refused(env, capsys, "score", "--key", env.dev_key, "--run", t / "run.json", "--out", t / "o", why="not the run's")


def test_the_module_is_outside_the_p1_harness_pin():
    assert "cpg/eval/tools/data_score.py" not in G.HARNESS_FILES


# ----------------------------------------------------------------------------- review A7: M1, M2, M3

def test_the_dev_report_records_a_fingerprint_of_the_ask_path(env):
    fp = json.loads(env.dev_report().read_text())["fingerprint"]
    assert fp == D.fingerprint(env.tree, lambda: env.git) and fp["files"] == 4 and fp["head"] == "head0" and fp["cleanTree"] is True


@pytest.mark.parametrize("change", ["engine-byte", "new-file", "head", "dirty"])
def test_the_gate_run_refuses_a_changed_ask_path_between_the_dev_report_and_the_run(env, capsys, change):
    dev = env.dev_report()
    if change == "engine-byte":
        (env.tree / "ccg/engine/bfs.py").write_text("x = 2\n")
    elif change == "new-file":
        (env.tree / "ccg/engine/new.py").write_text("")
    elif change == "head":
        env.git = ("head1", True)
    else:
        env.git = ("head0", False)
    refused(env, capsys, "ask", "--key", env.held, "--out", env.root / "run.json", "--gate-run", "--dev-result", dev, why="differs from the dev report's")
    assert not (env.root / "run.json").exists()


def test_the_fingerprint_ignores_bytecode(env):
    before = D.fingerprint(env.tree, lambda: env.git)
    (env.tree / "ccg/engine/__pycache__").mkdir()
    (env.tree / "ccg/engine/__pycache__/bfs.cpython-312.pyc").write_bytes(b"\0")
    assert D.fingerprint(env.tree, lambda: env.git) == before


def gate_world(env):
    dev = env.dev_report()
    gate = ("--gate-run", "--dev-result", dev)
    run, rep = env.root / "work" / "run.json", env.tmp / "gate.json"
    ask = lambda req: H.answer(req, [env.w.item("f"), env.w.item("g", "possible")])        # noqa: E731 - the held-out key is g: a possible hit
    assert env.main("ask", "--key", env.held, "--out", run, *gate, ask=ask) == 0
    return gate, run, rep


def test_a_disputed_miss_leaves_the_verdict_and_raises_the_second_figure(env, capsys):
    env.w.fn("h")
    extra = write_jsonl(env.root / "heldout" / "ac5-data.jsonl", [env.w.rec("g"), env.w.rec("h")])
    data = extra.read_bytes()
    env.manifest.write_text(json.dumps({**json.loads(env.manifest.read_text()), "files": [
        {"name": "ac5-data.jsonl", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "items": 2, "names": 1}]}))
    gate, run, rep = gate_world(env)
    hid = D.load_key(env.held)[1]["itemId"]
    disputed = env.root / "work" / "disputed.txt"
    disputed.write_text(hid + "\n")
    per = env.root / "work" / "per-item.jsonl"
    capsys.readouterr()
    assert env.main("score", "--key", env.held, "--run", run, "--out", rep, "--disputed", disputed, "--per-item", per, *gate) == 1
    doc = json.loads(rep.read_text())
    assert doc["recall"]["asRun"]["k"] == 1 and doc["recall"]["asRun"]["n"] == 2 and doc["recall"]["disputed"] == 1
    assert (doc["recall"]["withoutDisputed"]["k"], doc["recall"]["withoutDisputed"]["n"]) == (1, 1)
    assert doc["recall"]["withoutDisputed"]["s"] > doc["recall"]["asRun"]["s"] and doc["verdict"] == "NO-GO"
    out = capsys.readouterr()
    assert hid not in rep.read_text() + out.out + out.err
    assert hid in per.read_text()
    refused(env, capsys, "score", "--key", env.held, "--run", run, "--out", rep, "--disputed", env.tmp / "d.txt", *gate, why="under the custodian area")


def test_a_disputed_id_that_is_not_an_item_is_bad_input_without_the_id(env, capsys):
    gate, run, rep = gate_world(env)
    disputed = env.root / "work" / "disputed.txt"
    disputed.write_text("deadbeef\n")
    assert env.main("score", "--key", env.held, "--run", run, "--out", rep, "--disputed", disputed, *gate) == 4
    assert "deadbeef" not in capsys.readouterr().err


def blocked(tmp_path, w, run):
    k = key(tmp_path, w.rec("f"))
    r = D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]))
    return r["verdict"], r["reasons"]


def test_a_harness_error_blocks_a_go(tmp_path):
    w = W()
    w.fn("f")
    bad = w.item("f")
    bad["chain"][1]["edgeType"] = "NOT_AN_EDGE"
    verdict, why = blocked(tmp_path, w, run_of([bad]))
    assert verdict == "NO-GO" and "blocked: harnessErrors" in why


def test_a_void_item_blocks_a_go(tmp_path):
    w = W()
    w.fn("f")
    run = run_of([w.item("f")])
    run["answers"][A]["answer"]["stamp"]["verdictLogHash"] = "0" * 32
    verdict, why = blocked(tmp_path, w, run)
    assert verdict == "NO-GO" and "blocked: voidItems" in why


def test_an_engine_defect_blocks_a_go_that_is_otherwise_a_hit(tmp_path):
    w = W()
    w.fn("f")
    it = w.item("f")
    it["subject"]["qname"] = "svc/other.py::other"                                       # the span is intact: still a hit on the snapshot's values
    k = key(tmp_path, w.rec("f"))
    run = run_of([it])
    r = D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]))
    assert (r["hits"], r["verdict"], r["reasons"]) == (1, "NO-GO", ["blocked: defects"]) and r["blocking"]["defects"] == {"subject-qname": 1}


def test_group_members_are_counted_per_answer_and_per_class(tmp_path):
    w = W()
    for f in ("k", "r", "x", "y"):
        w.fn(f)
    members = [w.item(f, "possible") for f in ("r", "x", "y")]
    k = key(tmp_path, w.rec("k"))
    run = run_of([w.item("k")], [group(members)])
    r = D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0], real=("r",)))
    assert r["groupMembers"] == {"groupSeeds": None, "setFunctions": None, "unionOverAnswers": {"census": 3}, "unionCensusFraction": None, "byCodePerAnswer": {A: {"census": {"members": 3, "fraction": None}}}, "total": 3, "byKind": {D.GROUP_KIND: 3}, "perAnswer": {A: 3}, "byLabel": {"real": 1, "wrong": 2}}
    assert D.score(k, run, w.snap, gate_run=True)["groupMembers"]["perAnswer"] == [3]


def test_the_gate_run_needs_a_clean_tree_even_when_the_dev_report_was_made_on_the_same_dirty_one(env, capsys):
    env.git = ("head0", False)
    dev = env.dev_report()
    refused(env, capsys, "ask", "--key", env.held, "--out", env.root / "run.json", "--gate-run", "--dev-result", dev, why="clean tree")


# ----------------------------------------------------------------------------- the noise gate is census code only (stakeholder decision)

def census_noise_world(tmp_path, census_wrong, test_wrong=0, docs_wrong=0, group_wrong=100):
    w = W()
    w.fn("k")
    names = {}
    for kind, n, p in (("c", census_wrong, None), ("t", test_wrong, "svc/tests/test_{}.py"), ("d", docs_wrong, "x/docs/{}.py"), ("g", group_wrong, "svc/tests/test_{}.py")):
        for i in range(n):
            f = f"{kind}{i}"
            w.fn(f, path=p.format(f) if p else None, point=UNRESOLVED if kind == "g" else A)
            names[f] = kind
    direct = [w.item(f, "possible") for f, kd in names.items() if kd in "ctd"]
    members = [w.item(f, "possible") for f, kd in names.items() if kd == "g"]
    k = key(tmp_path, w.rec("k"))
    run = run_of([w.item("k")] + direct, [group(members)] if members else [])
    return D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]))


def test_wrong_possible_in_tests_docs_and_a_big_group_do_not_fail_the_gate_but_are_reported(tmp_path):
    r = census_noise_world(tmp_path, census_wrong=4, test_wrong=20, docs_wrong=20)
    assert r["verdict"] == "GO" and r["reasons"] == []
    codes = r["noise"]["byCode"]
    assert (codes["census"]["wrongPossible"], codes["test"]["wrongPossible"], codes["docs"]["wrongPossible"]) == (4, 120, 20)
    assert r["noise"]["pooled"]["wrongPossible"] == 144 and r["noise"]["byDistance"]["1"]["wrongPossible"] == 144
    assert r["noise"]["gated"] == {"wrongPossible": 4, "realListed": 1, "perReal": 4.0}
    assert r["groupMembers"]["total"] == 100 and r["groupMembers"]["byKind"] == {D.GROUP_KIND: 100}


def test_a_census_code_excess_above_four_per_real_fails_the_gate_even_with_nothing_elsewhere(tmp_path):
    r = census_noise_world(tmp_path, census_wrong=5, group_wrong=0)
    assert r["verdict"] == "NO-GO" and r["reasons"] == ["wrong-possible 5 is over 4 per 1 real (census code)"]


def group_world(tmp_path, census_members=3, real=()):
    w = W()
    w.fn("k")
    names = [f"m{i}" for i in range(census_members)]
    for f in names:
        w.fn(f, point=UNRESOLVED)
    k = key(tmp_path, w.rec("k"))
    run = run_of([w.item("k")], [group([w.item(f, "possible") for f in names])])
    return D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0], real))


def g_world(tmp_path, fillers, group_a=0, group_b=0, runtime_true=0):
    """``fillers`` key items hit by name; ``group_a``/``group_b`` key items hit only through the group of answer A / label:B (the first ``runtime_true`` of A
    carry ``runtime: true``). ``n`` is the number of key items."""
    w = W()
    fill = [w.fn(f"f{i}") for i in range(fillers)]
    ga = [w.fn(f"ga{i}", point=UNRESOLVED) for i in range(group_a)]
    gb = [w.fn(f"gb{i}", point=UNRESOLVED) for i in range(group_b)]
    recs = [w.rec(f) for f in fill] + [{**w.rec(f), "runtime": i < runtime_true} for i, f in enumerate(ga)] + [w.rec(f, name="label:B") for f in gb]
    k = key(tmp_path, *recs)
    other = run_of([], [group([w.item(f, "possible") for f in gb])], name="label:B")["answers"]["label:B"] if gb else None
    run = run_of([w.item(f) for f in fill], [group([w.item(f, "possible") for f in ga])] if ga else [], **({"label:B": other} if other else {}))
    return D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]))


GATE_REASON = "group-only hits"


def over(r):
    return any(GATE_REASON in x for x in r["reasons"])


@pytest.mark.parametrize("fillers,group_a,expected", [(19, 1, "GO"), (18, 1, "NO-GO"), (38, 2, "GO"), (37, 2, "NO-GO"), (27, 3, "NO-GO")])
def test_group_only_hits_on_non_runtime_key_items_are_bounded_at_five_percent_of_the_key(tmp_path, fillers, group_a, expected):
    r = g_world(tmp_path, fillers, group_a)
    n = fillers + group_a
    assert r["groupOnly"]["g"] == group_a and r["groupOnly"]["n"] == n
    assert r["verdict"] == expected and over(r) == (expected == "NO-GO")        # 20*g == n passes, 20*g == n+1 fails


def test_group_only_hits_of_two_answers_are_summed_not_maxed(tmp_path):
    r = g_world(tmp_path, 37, group_a=1, group_b=1)                     # n = 39: one per answer passes a max, two in all fail
    assert r["groupOnly"]["g"] == 2 and over(r)
    assert not over(g_world(tmp_path, 38, group_a=1, group_b=1))


def test_group_only_hits_on_runtime_key_items_are_reported_not_gated(tmp_path):
    r = g_world(tmp_path, 7, group_a=3, runtime_true=3)
    assert r["groupOnly"] == {"g": 0, "n": 10, "runtimeFalse": 0, "runtimeTrue": 3} and r["verdict"] == "GO"


SETS = {"census": 4, "test": 2, "docs": 5, "other": 1}


def test_group_members_are_reported_per_answer_and_set_as_a_fraction_of_the_set_functions_and_a_distinct_union(tmp_path):
    w = W()
    w.fn("k")
    w.fn("kb", point="label:B")
    for f, p in (("c1", None), ("c2", None), ("t", "svc/tests/test_t.py")):
        w.fn(f, point=UNRESOLVED, path=p)
    k = key(tmp_path, w.rec("k"), w.rec("kb", "label:B"))
    other = run_of([w.item("kb")], [group([w.item("c1", "possible")])], name="label:B")["answers"]["label:B"]
    run = run_of([w.item("k")], [group([w.item(f, "possible") for f in ("c1", "c2", "t")])], **{"label:B": other})
    r = D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]), group_seeds=33, set_functions=SETS)
    gm = r["groupMembers"]
    assert gm["groupSeeds"] == 33 and gm["setFunctions"] == SETS and "groupCensusSize" not in gm and "censusCap" not in gm
    assert gm["byCodePerAnswer"] == {A: {"census": {"members": 2, "fraction": 0.5}, "test": {"members": 1, "fraction": 0.5}},
                                     "label:B": {"census": {"members": 1, "fraction": 0.25}}}
    assert gm["unionOverAnswers"] == {"census": 2, "test": 1} and gm["unionCensusFraction"] == 0.5          # c1 is listed twice and counted once
    bare = D.score(k, run, w.snap)["groupMembers"]
    assert bare["groupSeeds"] is None and bare["setFunctions"] is None and bare["byCodePerAnswer"][A]["census"]["fraction"] is None
    assert bare["unionCensusFraction"] is None


def test_set_functions_are_parsed_from_four_counts():
    assert D.parse_set_functions("census=4,test=2,docs=5,other=1") == SETS
    for bad in ("census=4", "census=4,test=2,docs=5,other=x", "census=4,test=2,docs=5,other=1,extra=1", "census=-1,test=2,docs=5,other=1"):
        with pytest.raises(D.BadInput):
            D.parse_set_functions(bad)


def draw_world(tmp_path, census=3, per_set=35, group_census=35):
    """Unlisted-by-name census items, ``per_set`` non-key items in each other set, ``group_census`` census members of the group, one confirmed test item."""
    w = W()
    w.fn("k")
    items, members = [w.item("k")], []
    for i in range(census):
        items.append(w.item(w.fn(f"c{i}"), "possible"))
    for kind, p in (("t", "svc/tests/test_{}.py"), ("d", "x/docs/{}.py"), ("o", "cpg/{}.py")):
        for i in range(per_set):
            f = f"{kind}{i}"
            w.fn(f, path=p.format(f))
            items.append(w.item(f, "possible"))
    w.fn("tc", path="svc/tests/test_tc.py")
    items.append(w.item("tc", "confirmed"))
    for i in range(group_census):
        w.fn(f"g{i}", point=UNRESOLVED)
        members.append(w.item(f"g{i}", "possible"))
    k = key(tmp_path, w.rec("k"))
    return k, run_of(items, [group(members)]), w


def exported(rows):
    return D.export_for_labels(rows)


def test_the_export_is_every_census_item_by_name_every_confirmed_and_a_draw_of_thirty_per_other_set_and_thirty_group_members(tmp_path):
    k, run, w = draw_world(tmp_path)
    rows = D.listed_items(k, run, w.snap)[0]
    out = exported(rows)
    by_set = Counter(D.code_set(r["subject"]["path"]) for r in out)
    names = [r["subject"]["qname"].split("::")[1] for r in out]
    assert sum(1 for n in names if n.startswith("c")) == 3 and "tc" in names                      # census by name, and the confirmed test item
    assert sum(1 for n in names if n.startswith("g")) == 30                                      # not the 35
    assert [sum(1 for n in names if n.startswith(c)) for c in "tdo"] == [31, 30, 30]               # the draw, plus tc for tests
    assert by_set["census"] == 33 and len(out) == 3 + 31 + 30 + 30 + 30
    assert exported(rows) == out and exported(list(reversed(rows))) == out                        # deterministic, whatever the row order


def test_the_draw_is_the_first_thirty_by_label_hash(tmp_path):
    k, run, w = draw_world(tmp_path, census=0, per_set=40, group_census=0)
    rows = D.listed_items(k, run, w.snap)[0]
    docs = sorted((r["labelId"] for r in rows if D.code_set(r["subject"].get("path")) == "docs" and not r["inKey"]))
    assert [r["labelId"] for r in exported(rows) if r["subject"]["path"].startswith("x/docs")] == docs[:30]


def test_an_unexported_item_is_not_an_error_and_counts_as_wrong_in_the_reported_figures(tmp_path):
    k, run, w = draw_world(tmp_path)
    r = D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]))
    assert r["labelled"] == {"exported": 124, "unexported": 20, "extraLabels": 0}
    rep = r["noise"]["reported"]
    assert (rep["test"]["all"]["wrongPossible"], rep["docs"]["all"]["wrongPossible"], rep["other"]["all"]["wrongPossible"]) == (35, 35, 35)   # upper bounds
    assert r["noise"]["gated"]["wrongPossible"] == 3 and r["groupMembers"]["byLabel"] is not None


def test_an_exported_item_without_a_label_is_bad_input(tmp_path):
    k, run, w = draw_world(tmp_path, census=2, per_set=0, group_census=0)
    rows = D.listed_items(k, run, w.snap)[0]
    lab = write_jsonl(tmp_path / "short.jsonl", [{"labelId": r["labelId"], "real": False} for r in D.export_for_labels(rows)][:-1])
    with pytest.raises(D.BadInput, match="have no label"):
        D.score(k, run, w.snap, lab)


def test_a_labels_file_may_hold_labels_for_more_rows_than_the_export_and_the_extra_are_counted(tmp_path):
    k, run, w = draw_world(tmp_path, census=2, per_set=0, group_census=0)
    rows = D.listed_items(k, run, w.snap)[0]
    labels = [{"labelId": r["labelId"], "real": False} for r in D.export_for_labels(rows)] + [{"labelId": "f" * 16, "real": True, "at": "a.py:1"}]
    r = D.score(k, run, w.snap, write_jsonl(tmp_path / "more.jsonl", labels))
    assert r["labelled"] == {"exported": 3, "unexported": 0, "extraLabels": 1}


def test_a_label_id_survives_a_rebuild_that_renumbers_the_symbols(tmp_path):
    def ids(dummies):
        w = W()
        for i in range(dummies):
            w.fn(f"dummy{i}")
        w.fn("k")
        w.fn("x")
        k = key(tmp_path, w.rec("k"))
        return sorted(r["labelId"] for r in D.listed_items(k, run_of([w.item("k"), w.item("x", "possible")]), w.snap)[0])
    assert ids(0) == ids(3)


def test_an_item_listed_both_ways_is_by_name_and_keeps_its_wrong_possible_gating(tmp_path):
    w = W()
    w.fn("k")
    w.fn("x", point=UNRESOLVED)
    k = key(tmp_path, w.rec("k"))
    run = run_of([w.item("k"), w.item("x", "possible")], [group([w.item("x", "possible")])])
    r = D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]))
    assert r["noise"]["gated"] == {"wrongPossible": 1, "realListed": 1, "perReal": 1.0}
    assert r["noise"]["reported"]["group"]["all"]["wrongPossible"] == 0 and r["groupMembers"]["byCodePerAnswer"] == {}


def test_an_item_possible_via_the_group_and_confirmed_by_name_is_by_name_and_enters_confirmed_precision(tmp_path):
    w = W()
    w.fn("k")
    w.fn("x", point=UNRESOLVED)
    k = key(tmp_path, w.rec("k"))
    for items, groups in (([w.item("k"), w.item("x", "confirmed")], [group([w.item("x", "possible")])]),
                          ([w.item("k"), w.item("x", "possible")], [group([w.item("x", "confirmed")])])):
        run = run_of(items, groups)
        r = D.score(k, run, w.snap, labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]))
        assert (r["confirmedPrecision"]["k"], r["confirmedPrecision"]["n"]) == (1, 2)      # x is confirmed, by name, and wrong
        assert r["noise"]["reported"]["group"]["all"] == {"wrongPossible": 0, "realListed": 0, "perReal": None}


def test_a_group_reached_census_item_is_left_out_of_both_gated_counts_and_reported(tmp_path):
    r = group_world(tmp_path, 3, real=("m0",))
    assert r["noise"]["gated"] == {"wrongPossible": 0, "realListed": 1, "perReal": 0.0}          # the key item only: the real group member is not in the denominator
    assert r["noise"]["reported"]["group"]["all"] == {"wrongPossible": 2, "realListed": 1, "perReal": 2.0}
    assert r["noise"]["reported"]["group"]["byDistance"]["1"]["wrongPossible"] == 2


def test_the_reported_sets_carry_a_distance_band_breakdown(tmp_path):
    w = W()
    for f, p in (("k", None), ("t", "svc/tests/test_t.py"), ("d", "x/docs/d.py"), ("c", "cpg/c.py")):
        w.fn(f, path=p)
    r = run_scored(tmp_path, w, ["k"], [w.item("k")] + [w.item(f, "possible", distance=2) for f in "tdc"])
    rep = r["noise"]["reported"]
    assert [rep[k]["byDistance"]["2"]["wrongPossible"] for k in ("test", "docs", "other")] == [1, 1, 1] and rep["group"]["all"]["wrongPossible"] == 0


def test_every_census_item_listed_by_name_is_exported_whatever_the_draw_cap(tmp_path):
    k, run, w = draw_world(tmp_path, census=45, per_set=0, group_census=0)
    names = [r["subject"]["qname"].split("::")[1] for r in exported(D.listed_items(k, run, w.snap)[0])]
    assert sum(1 for n in names if n.startswith("c")) == 45                                     # more than the 30 drawn from any other set


def test_two_items_that_differ_only_by_line_get_different_label_ids():
    at = lambda line: D._label_id("label:A", {"path": "svc/a.py", "qname": "svc/a.py::f", "lineStart": line}, "sym")      # noqa: E731, SLF001
    assert at(5) != at(6) and at(5) == at(5)


# ----------------------------------------------------------------------------- the recorded census-noise waiver (dev run only)

REF = "docs/plans/connected-code-graph-p3-coordination.md"
NOISE = "wrong-possible 5 is over 4 per 1 real (census code)"


def W_(num=5, den=1, labels="auto", ref=REF):
    return {"noise": {"ref": ref, "num": num, "den": den, "labelsSha256": labels}}


def waive_world(tmp_path, wrong=5, miss=False, confirmed_false=0, void=False, group_only=False, labels=True, gate_run=False, waive=None, **kw):
    """One real key item and ``wrong`` census wrong-possible (noise 5 > 4 by default), plus at most one other failing reason.
    ``waive``'s labels hash ``"auto"`` is the hash of the labels file this world writes."""
    w = W()
    w.fn("k")
    bad = [w.fn(f"p{i}") for i in range(wrong)]
    conf = [w.fn(f"c{i}") for i in range(confirmed_false)]
    recs = [w.rec("k")]
    items = [w.item("k")] + [w.item(f, "possible") for f in bad] + [w.item(f) for f in conf]
    groups, more = [], {}
    if miss:
        recs.append(w.rec(w.fn("m")))
    if group_only:
        ga = w.fn("ga", point=UNRESOLVED)
        recs.append(w.rec(ga))
        groups = [group([w.item(ga, "possible")])]
    if void:
        w.fn("v")
        recs.append(w.rec("v", name="label:B"))
        more = {"label:B": run_of([w.item("v", start="label:B")], name="label:B")["answers"]["label:B"]}
        more["label:B"]["answer"]["stamp"]["verdictLogHash"] = "0" * 32
    k = key(tmp_path, *recs)
    run = run_of(items, groups, **more)
    lab = labels_for(tmp_path, D.listed_items(k, run, w.snap)[0]) if labels else None
    if waive and waive["noise"]["labelsSha256"] == "auto":
        waive = {"noise": {**waive["noise"], "labelsSha256": D.sha_file(lab) if lab else None}}
    return D.score(k, run, w.snap, lab, gate_run=gate_run, waive=waive, **kw)


def test_the_noise_limit_is_still_four(tmp_path):
    assert D.MAX_NOISE_PER_REAL == 4
    assert waive_world(tmp_path)["reasons"] == [NOISE] and waive_world(tmp_path, wrong=4)["verdict"] == "GO"


def test_a_dev_report_whose_only_failure_is_measured_census_noise_is_go_waived_with_the_waiver_recorded(tmp_path):
    r = waive_world(tmp_path, waive=W_())
    assert r["verdict"] == "GO-WAIVED" and r["verdictBeforeWaiver"] == "NO-GO"
    assert r["reasons"] == [NOISE]                                       # the original reason is kept, not deleted
    [w] = r["waived"]
    assert (w["gate"], w["ref"], w["limit"], w["figure"]) == ("census-noise", REF, 4, {"wrongPossible": 5, "realListed": 1, "perReal": 5.0})
    assert w["named"] == "5/1" and w["labelsSha256"] and r["noise"]["gated"]["wrongPossible"] == 5


def test_without_the_flag_the_same_report_is_no_go_and_carries_no_waiver_fields(tmp_path):
    r = waive_world(tmp_path)
    assert r["verdict"] == "NO-GO" and "waived" not in r and "verdictBeforeWaiver" not in r


def test_a_normal_go_carries_no_waiver_fields_and_the_flag_on_it_is_refused_as_nothing_to_waive(tmp_path):
    with pytest.raises(G.Refusal, match="nothing to waive"):
        waive_world(tmp_path, wrong=4, waive=W_(4, 1))
    r = waive_world(tmp_path, wrong=4)
    assert r["verdict"] == "GO" and "waived" not in r and r["reasons"] == []


@pytest.mark.parametrize("other,why", [({"miss": True}, "items not hit"), ({"confirmed_false": 1}, "confirmed precision"),
                                       ({"group_only": True}, "group-only hits"), ({"void": True}, "blocked: voidItems")])
def test_noise_plus_recall_precision_g_or_void_is_refused_and_names_the_other_reason(tmp_path, other, why):
    assert NOISE in waive_world(tmp_path, **other)["reasons"]            # the world really fails on noise as well
    with pytest.raises(G.Refusal, match=why):
        waive_world(tmp_path, waive=W_(), **other)


def test_unlabelled_dev_report_cannot_be_waived_noise_was_not_measured(tmp_path):
    with pytest.raises(G.Refusal, match="no labels"):
        waive_world(tmp_path, labels=False, waive=W_())


def test_a_measured_figure_worse_than_the_one_the_waiver_names_is_refused_and_an_equal_or_better_one_passes(tmp_path):
    with pytest.raises(G.Refusal, match="worse"):
        waive_world(tmp_path, wrong=6, waive=W_(5, 1))
    with pytest.raises(G.Refusal, match="worse"):
        waive_world(tmp_path, wrong=5, waive=W_(9, 2))                   # 4.5 named, 5 measured
    assert waive_world(tmp_path, wrong=5, waive=W_(10, 2))["verdict"] == "GO-WAIVED"       # equal, other terms
    assert waive_world(tmp_path, wrong=5, waive=W_(6, 1))["verdict"] == "GO-WAIVED"        # better than named


def test_labels_that_are_not_the_ones_the_waiver_names_are_refused(tmp_path):
    with pytest.raises(G.Refusal, match="labels"):
        waive_world(tmp_path, waive=W_(labels="0" * 64))


def test_the_gate_run_is_never_waivable(tmp_path):
    with pytest.raises(G.Refusal, match="gate run"):
        waive_world(tmp_path, gate_run=True, waive=W_())


@pytest.mark.parametrize("bad", ["", "  ", None, "a b", "ref\n", " ref"])
def test_an_empty_reference_is_refused(tmp_path, bad):
    with pytest.raises(G.Refusal, match="reference"):
        waive_world(tmp_path, waive=W_(ref=bad))


SHA = "a" * 64


def test_the_waive_argument_names_gate_reference_figure_and_labels_hash():
    assert D.parse_waive(f"noise={REF}:771/177:{SHA}") == {"noise": {"ref": REF, "num": 771, "den": 177, "labelsSha256": SHA}}
    for bad in ("noise", f"noise=:5/1:{SHA}", f"noise= :5/1:{SHA}", f"recall={REF}:5/1:{SHA}", f"noise={REF}:5:{SHA}", f"noise={REF}:5/0:{SHA}",
                f"noise={REF}:x/1:{SHA}", f"noise={REF}:5/1", f"noise={REF}:5/1:abc", f"noise={REF}", f"noise={REF}:5/1:{SHA}\n",
                f"noise=two words:5/1:{SHA}"):
        with pytest.raises(D.BadInput):
            D.parse_waive(bad)


def test_the_cli_waives_a_dev_score_and_the_gate_run_refuses_the_flag(env, capsys):
    t = env.tmp
    noisy = [env.w.item(env.w.fn(f"n{i}"), "possible") for i in range(5)]
    assert env.main("ask", "--key", env.dev_key, "--out", t / "run.json", ask=lambda req: H.answer(req, [env.w.item("f")] + noisy)) == 0
    assert env.main("export", "--key", env.dev_key, "--run", t / "run.json", "--out", t / "items.jsonl") == 0
    rows = [json.loads(l) for l in (t / "items.jsonl").read_text().splitlines()]
    lab = write_jsonl(t / "lab.jsonl", [{"labelId": r["labelId"], "real": False} for r in rows])
    base = ("score", "--key", env.dev_key, "--run", t / "run.json", "--labels", lab, "--out", t / "rep.json")
    assert env.main(*base) == 1
    named = f"noise={REF}:5/1:{D.sha_file(lab)}"
    assert env.main(*base, "--waive", named) == 0
    doc = json.loads((t / "rep.json").read_text())
    assert doc["verdict"] == "GO-WAIVED" and doc["waived"][0]["ref"] == REF and doc["mode"] == "dev"
    capsys.readouterr()
    refused(env, capsys, *base, "--waive", f"noise={REF}:4/1:{D.sha_file(lab)}", why="worse")
    refused(env, capsys, *base, "--gate-run", "--dev-result", t / "rep.json", "--waive", named, why="gate run")


def test_a_go_waived_dev_report_opens_the_gate_run_and_a_forged_one_does_not(env, capsys):
    dev = env.dev_report()
    good = json.loads(dev.read_text())
    out = env.root / "run.json"
    waived = {**good, "verdict": "GO-WAIVED", "reasons": [NOISE], "verdictBeforeWaiver": "NO-GO",
              "waived": [{"gate": "census-noise", "ref": REF, "limit": 4, "figure": {"wrongPossible": 5, "realListed": 1, "perReal": 5.0}}]}
    gate = ("ask", "--key", env.held, "--out", out, "--gate-run", "--dev-result", dev)
    dev.write_text(json.dumps(waived))
    assert env.main(*gate) == 0
    out.unlink()
    (env.held.parent / f"gate-run-{D.sha_file(env.held)}.marker").unlink(missing_ok=True)
    fig = waived["waived"][0]["figure"]
    forged = ({"reasons": {"wrong-possible x": 1}}, {"waived": [{"gate": "census-noise", "ref": REF}]},
              {"waived": [{**waived["waived"][0], "figure": {**fig, "wrongPossible": 4}}]},       # not over the limit: nothing was waived
              {"waived": [{**waived["waived"][0], "figure": {**fig, "wrongPossible": "5"}}]},
              {"waived": [{**waived["waived"][0], "figure": {**fig, "realListed": True}}]},
              {"waived": [{**waived["waived"][0], "figure": [5, 1]}]}, {"waived": [{**waived["waived"][0], "ref": "two words"}]},
              {"waived": None}, {"waived": []}, {"waived": [{"gate": "recall", "ref": REF}]}, {"waived": [{**waived["waived"][0], "ref": ""}]},
              {"verdictBeforeWaiver": "GO"}, {"reasons": []}, {"reasons": ["items not hit"]}, {"verdict": "GO"}, {"verdict": "WAIVED"})
    for change in forged:
        dev.write_text(json.dumps({**waived, **change}))
        refused(env, capsys, *gate, why="not a GO dev report")
    dev.write_text(json.dumps({**good, "reasons": ["items not hit"]}))               # a plain GO with a reason
    refused(env, capsys, *gate, why="not a GO dev report")
    dev.write_text(json.dumps({**good, "waived": waived["waived"]}))                 # a plain GO carrying a waiver
    refused(env, capsys, *gate, why="not a GO dev report")


def test_a_waive_output_opens_the_gate_run_end_to_end_and_a_repeated_flag_is_refused(env, capsys):
    t = env.tmp
    noisy = [env.w.item(env.w.fn(f"n{i}"), "possible") for i in range(5)]
    assert env.main("ask", "--key", env.dev_key, "--out", t / "run.json", ask=lambda req: H.answer(req, [env.w.item("f")] + noisy)) == 0
    assert env.main("export", "--key", env.dev_key, "--run", t / "run.json", "--out", t / "items.jsonl") == 0
    rows = [json.loads(l) for l in (t / "items.jsonl").read_text().splitlines()]
    lab = write_jsonl(t / "lab.jsonl", [{"labelId": r["labelId"], "real": False} for r in rows])
    named = f"noise={REF}:5/1:{D.sha_file(lab)}"
    base = ("score", "--key", env.dev_key, "--run", t / "run.json", "--labels", lab, "--out", t / "rep.json")
    capsys.readouterr()
    assert env.main(*base, "--waive", named, "--waive", named) == 4
    assert "BAD INPUT" in capsys.readouterr().err
    assert env.main(*base, "--waive", named) == 0
    out = env.root / "run.json"
    assert env.main("ask", "--key", env.held, "--out", out, "--gate-run", "--dev-result", t / "rep.json") == 0
