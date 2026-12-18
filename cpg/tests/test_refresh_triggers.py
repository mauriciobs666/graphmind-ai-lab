"""P3 B5 — the four refresh triggers (``docs/plans/connected-code-graph-p3.md`` §3.2): ``schedule``, ``ci``, ``staleness``, ``demand``.

Offline, like ``test_refresh.py`` (its ``World`` and fake store): real host extractors over temporary git repositories, no Joern, Docker, network or
database. Library surface: ``refresh(..., trigger=)`` records the trigger in the report; ``check_stale`` reads the stored bundles' commits against the
local heads. CLI surface: ``refresh --trigger T`` and ``refresh --if-stale N`` through ``clients.cli.main`` and ``clients.common.Client``.
"""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from test_refresh import SYSTEM, World, commit, make_target

from ccg import atrest
from ccg import refresh as RF
from clients import common
from clients.cli import main as cli
from clients.common import BadRequest, Client


def test_the_four_triggers_are_the_closed_set():
    assert RF.TRIGGERS == ("schedule", "ci", "staleness", "demand")


@pytest.mark.parametrize("trigger", RF.TRIGGERS)
def test_each_trigger_starts_a_refresh_and_is_shown_in_its_report(tmp_path, trigger):
    w = World(tmp_path)
    report = RF.refresh(SYSTEM, trigger=trigger, **w.kw(make_target()[0]))
    assert report.trigger == trigger and report.snapshot_id is not None and report.fresh
    assert f"trigger {trigger}" in report.lines()


def test_a_refresh_without_a_trigger_is_an_on_demand_one():
    assert RF.RefreshReport("s").trigger == "demand"


def test_an_unknown_trigger_is_refused_before_any_work(tmp_path):
    w = World(tmp_path)
    with pytest.raises(ValueError, match="trigger"):
        RF.refresh(SYSTEM, trigger="cron", **w.kw(make_target()[0]))
    assert not list(w.work.glob("bundles/**/*.bundle*"))


# --- check_stale: the staleness trigger's decision ---------------------------------------------------------------------------------

def built(tmp_path, repos=("r1",)):
    w = World(tmp_path, repos=repos)
    RF.refresh(SYSTEM, **w.kw(make_target()[0]))
    return w


def check(w, n):
    return RF.check_stale(SYSTEM, n, manifest=w.manifest, repo_root=w.root, work_root=w.work)


def test_never_built_is_stale_whatever_the_threshold(tmp_path):
    w = World(tmp_path)
    c = check(w, 1000)
    assert c.stale and c.behind == {"r1": None}


def test_a_current_build_is_not_stale(tmp_path):
    w = built(tmp_path)
    c = check(w, 1)
    assert not c.stale and c.behind == {"r1": 0}


def test_stale_exactly_at_the_threshold(tmp_path):
    w = built(tmp_path)
    for i in range(3):
        commit(w.repo(), {f"f{i}.txt": "x\n"})
    assert not check(w, 4).stale and check(w, 4).behind == {"r1": 3}
    assert check(w, 3).stale and check(w, 1).stale


def test_the_most_behind_repository_decides(tmp_path):
    w = built(tmp_path, repos=("r1", "r2"))
    commit(w.repo("r2"), {"a.txt": "1\n"})
    commit(w.repo("r2"), {"b.txt": "1\n"})
    c = check(w, 2)
    assert c.stale and c.behind == {"r1": 0, "r2": 2}


def test_a_built_commit_the_clone_lacks_is_stale(tmp_path):
    w = built(tmp_path)
    for p in [p for p in atrest.bundle_dir(SYSTEM, w.work).iterdir() if p.name.endswith(atrest.BUNDLE_SUFFIX)]:
        unit, _build = p.name[:-len(atrest.BUNDLE_SUFFIX)].rsplit(".", 1)
        p.rename(p.with_name(f"{unit}.{'0' * 40}{atrest.BUNDLE_SUFFIX}"))      # the stored build is now a commit the clone does not have
    c = check(w, 1000)
    assert c.stale and c.behind == {"r1": None}


@pytest.mark.parametrize("n", [0, -1, True, "2", 1.5])
def test_a_bad_threshold_is_a_value_error(tmp_path, n):
    with pytest.raises(ValueError, match="threshold"):
        check(World(tmp_path), n)


def test_check_stale_lines_are_counts_and_ids(tmp_path):
    w = built(tmp_path)
    commit(w.repo(), {"a.txt": "1\n"})
    lines = check(w, 1).lines()
    assert lines[0].startswith("staleness check: stale") and "r1 1" in " ".join(lines)


# --- the client and the CLI ---------------------------------------------------------------------------------------------------------

class Rec:
    def __init__(self):
        self.calls = []

    def refresh(self, scope=None, *, trigger="demand", if_stale=None):
        self.calls.append((scope, trigger, if_stale))
        return {"ok": True}


def run_cli(argv, client):
    out, err = io.StringIO(), io.StringIO()
    return cli.main(argv, client_factory=lambda system: client, stdout=out, stderr=err), out.getvalue(), err.getvalue()


@pytest.mark.parametrize("argv,expected", [
    (["refresh"], (None, "demand", None)),
    (["refresh", "--trigger", "schedule"], (None, "schedule", None)),
    (["refresh", "--trigger", "ci", "--scope", "a"], (["a"], "ci", None)),
    (["refresh", "--if-stale", "5"], (None, "staleness", 5)),
    (["refresh", "--if-stale", "5", "--trigger", "schedule"], (None, "schedule", 5)),
])
def test_the_cli_passes_trigger_and_threshold_to_the_client(argv, expected):
    r = Rec()
    assert run_cli(argv, r)[0] == 0 and r.calls == [expected]


@pytest.mark.parametrize("argv", [["refresh", "--trigger", "cron"], ["refresh", "--if-stale", "0"], ["refresh", "--if-stale", "x"]])
def test_the_cli_refuses_a_bad_trigger_or_threshold(argv):
    r = Rec()
    with pytest.raises(SystemExit):
        run_cli(argv, r)
    assert r.calls == []


def real_client(w, monkeypatch, opened):
    """A Client whose refresh runs the real library over ``w`` and the fake store."""
    monkeypatch.setattr(common, "_credential", lambda system, role: "pw", raising=True)
    target, _ = make_target()
    real, real_check = RF.refresh, RF.check_stale

    def refresh(system, scope=None, **kw):
        opened.append(kw.get("trigger"))
        return real(system, scope, **{**kw, **w.kw(target)})

    monkeypatch.setattr(RF, "refresh", refresh)
    monkeypatch.setattr(RF, "check_stale", lambda system, n, **kw: real_check(system, n, manifest=w.manifest, repo_root=w.root, work_root=w.work))
    return Client(SYSTEM, host="127.0.0.1", port=16399, connect=lambda *a, **k: SimpleNamespace())


def test_the_client_reports_the_trigger_and_that_it_refreshed(tmp_path, monkeypatch):
    w = World(tmp_path)
    opened = []
    out = real_client(w, monkeypatch, opened).refresh(None, trigger="ci")
    assert opened == ["ci"] and out["trigger"] == "ci" and out["refreshed"] is True and "trigger ci" in out["report"]


def test_if_stale_below_the_threshold_skips_without_touching_the_store(tmp_path, monkeypatch):
    w = built(tmp_path)
    commit(w.repo(), {"a.txt": "1\n"})
    opened = []
    c = real_client(w, monkeypatch, opened)
    monkeypatch.setattr(c, "_connect", lambda *a, **k: pytest.fail("a skipped refresh must not connect"))
    out = c.refresh(None, trigger="staleness", if_stale=2)
    assert opened == [] and out["refreshed"] is False and out["trigger"] == "staleness" and out["threshold"] == 2 and out["behind"] == {"r1": 1}
    assert out["snapshotId"] is None


def test_if_stale_at_the_threshold_refreshes(tmp_path, monkeypatch):
    w = built(tmp_path)
    commit(w.repo(), {"a.txt": "1\n"})
    opened = []
    out = real_client(w, monkeypatch, opened).refresh(None, trigger="staleness", if_stale=1)
    assert opened == ["staleness"] and out["refreshed"] is True and out["trigger"] == "staleness" and out["behind"] == {"r1": 1}
    assert not RF.check_stale(SYSTEM, 1, manifest=w.manifest, repo_root=w.root, work_root=w.work).stale


def test_the_client_refuses_a_bad_trigger_or_threshold():
    c = Client(SYSTEM, host="h", port=16399, connect=lambda *a, **k: object())
    for kw in ({"trigger": "cron"}, {"if_stale": 0}, {"if_stale": "2"}):
        with pytest.raises(BadRequest):
            c.refresh(None, **kw)
