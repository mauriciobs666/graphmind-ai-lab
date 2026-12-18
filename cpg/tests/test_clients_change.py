"""B1 done-condition (``docs/plans/connected-code-graph-p3.md`` §4.2): a commit range and a patch are answered on the live snapshot, a planted stale snapshot is
refused, new and deleted symbols are reported, and no git write ever runs. Offline: a real repository in ``tmp_path`` (built with plain git), the engine over an
in-memory reader whose units carry the real built commit."""
from __future__ import annotations

import subprocess

import pytest
from engine_answer_helpers import AnswerReader, hexify
from engine_walk_helpers import G
from test_change import Repo

from ccg import answer
from clients.common import BadRequest, BaseNotBuiltError, Client, NoChangedSymbols

SYSTEM = "shop"

M_V1 = "\n".join(["# m"] + [f"l{i}" for i in range(2, 40)]) + "\n"           # 39 lines


class ChangeReader(AnswerReader):
    """``AnswerReader`` plus the change anchors' reads, answered from the symbols of the world (a file is a path some symbol is in)."""

    def __init__(self, g):
        super().__init__(g)
        self.g = g

    def _x_repo_exists(self, repo):
        return [(repo,)]

    def _syms(self, repo, path):
        return [s for s in self._nodes.get("Symbol", {}).values() if s.get("repoId") == repo and s.get("path") == path]

    def _x_file_by_path(self, repo, path):
        syms = self._syms(repo, path)
        return [("f" * 32, syms[0]["unitId"])] if syms else []

    def _x_skipped_by_path(self, repo, path):
        return []

    def _x_symbols_of_file(self, repo, path):
        return [(s["symbolId"], s["qname"], s["lineStart"], s["lineEnd"], s.get("ownedRegions"), s.get("depth")) for s in self._syms(repo, path)]


def world(built_commit):
    """``A`` (lines 3-9) and ``B`` (12-19) in m.py of unit u1 (root ``svc``... the files live under svc/), ``C`` calls ``A`` from other code."""
    g = G(unit="u1", flow=False)
    g.unit_node("u1", flow=False, root="svc")
    g.sym("A", "m.A", path="svc/m.py", start=3, end=9)
    g.sym("B", "m.B", path="svc/m.py", start=12, end=19)
    g.sym("C", "m.C", path="svc/m.py", start=30, end=39)
    g.site("cC", "C", line=31, callee="A", path="svc/m.py")
    g.calls("cC", "A")
    g, ids_ = hexify(g)
    for u in g.rows.nodes["Unit"]:
        u["builtCommit"] = built_commit
    return g, ids_


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path / "clone")


def client(g, repo):
    return Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=lambda s, h, p: ChangeReader(g), repo_paths=lambda repo_id: repo.path)


def range_request(base, head, **kw):
    return {"useCase": "impact", "anchor": {"kind": "change", "repo": "repo-a", "base": base, "head": head, **kw}}


def edit(text, line, new):
    lines = text.split("\n")
    lines[line - 1] = new
    return "\n".join(lines)


@pytest.fixture
def two_commits(repo):
    c1 = repo.commit({"svc/m.py": M_V1, "svc/other.py": "x\n"})
    c2 = repo.commit({"svc/m.py": edit(M_V1, 5, "changed")})                  # a line owned by A
    return c1, c2


def test_a_commit_range_is_answered_on_the_live_snapshot(repo, two_commits):
    c1, c2 = two_commits
    g, ids_ = world(c1)
    out = client(g, repo).ask_change(range_request(c1, c2))
    answer.validate(out["answer"])
    assert [a["qname"] for a in out["answer"]["interpretation"]["request"]["anchors"]] == ["m.A"]
    assert [i["subject"]["qname"] for i in out["answer"]["items"]] == ["m.C"]
    assert out["change"]["preview"] == "none" and out["change"]["base"] == c1 and out["change"]["head"] == c2
    assert out["change"]["anchors"][0]["qname"] == "m.A"


def test_ask_with_a_change_anchor_returns_the_same_answer(repo, two_commits):
    c1, c2 = two_commits
    g, _ = world(c1)
    c = client(g, repo)
    assert answer.dumps(c.ask(range_request(c1, c2))) == answer.dumps(c.ask_change(range_request(c1, c2))["answer"])


def test_a_patch_is_answered_without_a_base_when_its_old_lines_are_the_built_ones(repo, two_commits):
    c1, c2 = two_commits
    patch = subprocess.run(["git", "-C", str(repo.path), "diff", c1, c2], check=True, capture_output=True, text=True, env=repo.env).stdout
    g, _ = world(c1)
    out = client(g, repo).ask_change({"useCase": "impact", "anchor": {"kind": "change", "repo": "repo-a", "patch": patch}})
    assert [i["subject"]["qname"] for i in out["answer"]["items"]] == ["m.C"] and out["change"]["base"] is None


def test_a_patch_whose_old_lines_are_not_the_built_ones_is_refused(repo, two_commits):
    c1, c2 = two_commits
    patch = subprocess.run(["git", "-C", str(repo.path), "diff", c1, c2], check=True, capture_output=True, text=True, env=repo.env).stdout
    g, _ = world(c2)                                                            # the snapshot was built from the commit that already has the change
    with pytest.raises(BaseNotBuiltError) as e:
        client(g, repo).ask_change({"useCase": "impact", "anchor": {"kind": "change", "repo": "repo-a", "patch": patch}})
    assert e.value.code == "base-not-built" and "refresh" in str(e.value) and "preview" in str(e.value)


def test_a_planted_stale_snapshot_is_refused_for_a_range(repo, two_commits):
    c1, c2 = two_commits
    c3 = repo.commit({"svc/m.py": edit(M_V1, 15, "later")})                    # the snapshot is two commits behind the one the change is a change of
    g, _ = world(c1)
    assert client(g, repo).ask_change(range_request(c1, c2))["answer"]         # sanity: matches the base c1
    with pytest.raises(BaseNotBuiltError) as e:
        client(g, repo).ask_change(range_request(c2, c3))                       # base c2: m.py at c2 is not what was built (c1)
    assert e.value.detail["units"] == [{"unitId": g.rows.nodes["Unit"][0]["unitId"], "rootPath": "svc"}]


def test_a_branch_takes_its_merge_base_as_the_base(repo):
    c1 = repo.commit({"svc/m.py": M_V1})
    repo.git("checkout", "-q", "-b", "feat")
    repo.commit({"svc/m.py": edit(M_V1, 5, "changed")})
    repo.git("checkout", "-q", "main")
    repo.commit({"svc/new_on_main.py": "x\n"})                                  # the trunk moved on: its head is not the branch's base
    g, _ = world(c1)
    out = client(g, repo).ask_change(range_request("main", "feat", mergeBase=True))
    assert out["change"]["base"] == c1 and [i["subject"]["qname"] for i in out["answer"]["items"]] == ["m.C"]


def test_new_deleted_and_not_mapped_are_reported(repo):
    c1 = repo.commit({"svc/m.py": M_V1, "docs.md": "d\n"})
    lines = M_V1.split("\n")
    m2 = "\n".join(lines[:11] + lines[19:])                                        # lines 12-19 (B) removed
    m2 = m2.replace("l20", "l20\nbrand new\nlines", 1)                             # and text inserted after old line 20, between B and C
    c2 = repo.commit({"svc/m.py": m2, "svc/fresh.py": "n\n", "docs.md": "e\n"})
    g, _ = world(c1)
    out = client(g, repo).ask_change(range_request(c1, c2))
    ch = out["change"]
    assert [d["qname"] for d in ch["deleted"]] == ["m.B"]
    assert {(n["path"], n["kind"]) for n in ch["new"]} == {("svc/fresh.py", "file"), ("svc/m.py", "lines")}
    assert [(n["path"], n["state"]) for n in ch["notMapped"]] == [("docs.md", "not found")]
    assert "m.B" in [a["qname"] for a in out["answer"]["interpretation"]["request"]["anchors"]]


def test_a_change_that_touches_no_analysed_symbol_answers_nothing_but_reports(repo):
    c1 = repo.commit({"svc/m.py": M_V1, "docs.md": "d\n"})
    c2 = repo.commit({"docs.md": "e\n"})
    g, _ = world(c1)
    out = client(g, repo).ask_change(range_request(c1, c2))
    assert out["answer"] is None and out["change"]["notMapped"][0]["path"] == "docs.md"
    with pytest.raises(NoChangedSymbols):
        client(g, repo).ask(range_request(c1, c2))


def test_the_live_repository_is_never_written(repo, two_commits):
    c1, c2 = two_commits
    g, _ = world(c1)
    before = repo.git("for-each-ref"), repo.git("status", "--porcelain"), sorted(p.name for p in (repo.path / ".git").iterdir())
    client(g, repo).ask_change(range_request(c1, c2))
    assert (repo.git("for-each-ref"), repo.git("status", "--porcelain"), sorted(p.name for p in (repo.path / ".git").iterdir())) == before


@pytest.mark.parametrize("anchor", [
    {"kind": "change", "repo": "repo-a"},                                         # neither a range nor a patch
    {"kind": "change", "repo": "repo-a", "base": "x"},                            # a range needs a head
    {"kind": "change", "repo": "repo-a", "base": "x", "head": "y", "patch": "p"},
    {"kind": "change", "repo": "repo-a", "patch": "p", "mergeBase": True},
    {"kind": "change", "repo": "repo-a", "patch": 5},
    {"kind": "change", "repo": "repo-a", "base": "x", "head": "y", "extra": 1},
    {"kind": "change", "repo": "repo-a", "base": "-x", "head": "y"},
    {"kind": "change", "repo": "repo-a", "patch": "not a diff"},
])
def test_a_malformed_change_anchor_is_a_bad_request(repo, two_commits, anchor):
    g, _ = world(two_commits[0])
    with pytest.raises(BadRequest):
        client(g, repo).ask_change({"useCase": "impact", "anchor": anchor})


def test_a_repo_without_a_local_clone_is_a_bad_request(repo, two_commits):
    c1, c2 = two_commits
    g, _ = world(c1)
    c = Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=lambda s, h, p: ChangeReader(g), repo_paths=lambda r: (_ for _ in ()).throw(KeyError(r)))
    with pytest.raises(BadRequest):
        c.ask_change(range_request(c1, c2))


def test_an_insert_only_patch_with_no_context_is_refused_not_trusted_as_line_numbers(repo, two_commits):
    c1, c2 = two_commits
    g, _ = world(c1)
    u0 = "--- a/svc/m.py\n+++ b/svc/m.py\n@@ -5,0 +6 @@\n+inserted\n"                   # -U0: no old line to hold against the built blob
    with pytest.raises(BaseNotBuiltError):
        client(g, repo).ask_change({"useCase": "impact", "anchor": {"kind": "change", "repo": "repo-a", "patch": u0}})
    u3 = subprocess.run(["git", "-C", str(repo.path), "diff", "-U3", c1, c2], check=True, capture_output=True, text=True, env=repo.env).stdout
    assert client(g, repo).ask_change({"useCase": "impact", "anchor": {"kind": "change", "repo": "repo-a", "patch": u3}})["answer"] is not None
