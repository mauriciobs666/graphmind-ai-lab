"""pytest plugin of the coverage run (C-1001 P3 D-9 U2a, plan 2.3): ``-p ccg_cov_plugin --ccg-run-dir D [--ccg-facts F]``.

It tracks the current test and phase, records every process a test launches (``Popen``, ``os.fork``, ``os.system``, and ``_posixsubprocess.fork_exec`` for what ``multiprocessing`` starts) in
``D/spawns.jsonl`` and puts the setup of a shared (class, module, package, session) fixture under its own coverage context
``fixture::<name>#<n>|setup``; ``ccg_childcov`` replaces those by the dependents afterwards. It adds nothing to a child's environment.
At collection it marks the tests of the declared state-coupled class (``ccg_statecoupled``).
At the end it writes ``D/fixture-deps.json`` and the facts record (``cpg/eval/ac14_recall/facts.py``) without the post-processing keys.
"""
from __future__ import annotations

import inspect
import json
import _posixsubprocess
import os
import subprocess
import sys

import pytest

from ccg_childcov import python_capable
from ccg_statecoupled import state_coupled

SHARED_SCOPES = ("class", "module", "package", "session")
PHASES = {"setup": "setup", "call": "run", "teardown": "teardown"}


def pytest_addoption(parser):
    g = parser.getgroup("ccg")
    g.addoption("--ccg-run-dir", default=None)
    g.addoption("--ccg-facts", default=None)
    g.addoption("--ccg-component", default=None)
    g.addoption("--ccg-commit", default="unknown")


def _first_token(args) -> str:
    if isinstance(args, (list, tuple)):
        return os.fsdecode(args[0]) if args else ""
    text = os.fsdecode(args)
    return text.split()[0] if text.split() else ""


class ChildCovPlugin:
    def __init__(self, config, run_dir):
        self.config, self.run_dir = config, run_dir
        self.nodeid = None                 # the running test
        self.ctx = ""                      # the coverage context in force
        self.owner = None                  # a test node id, or a fixture key during a shared fixture's setup
        self.counter = 0
        self.live: dict[int, str] = {}     # id(fixturedef) -> its latest instance key
        self.fixtures: dict[str, dict] = {}
        self.tests: dict[str, list[dict]] = {}
        self.spawns: list[dict] = []
        self.state_coupled: set[str] = set()   # node ids of the collected tests in the declared state-coupled class
        self._saved: dict[str, object] = {}
        os.makedirs(run_dir, exist_ok=True)
        self.log = open(os.path.join(run_dir, "spawns.jsonl"), "a", encoding="utf-8")

    # ------------------------------------------------------------ process recording
    def record(self, pid, argv0, kind):
        if self.owner is None:
            return
        rec = {"nodeid": self.owner, "pid": pid, "argv0": argv0, "kind": kind}
        self.spawns.append(rec)
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()

    def install(self):
        plugin, popen_init, fork, system = self, subprocess.Popen.__init__, os.fork, os.system
        fork_exec = _posixsubprocess.fork_exec
        self._saved = {"popen": popen_init, "fork": fork, "system": system, "fork_exec": fork_exec}

        def init(popen, args, *a, **kw):
            popen_init(popen, args, *a, **kw)
            plugin.record(popen.pid, _first_token(args), "popen")

        def forked():
            pid = fork()
            if pid:
                plugin.record(pid, "fork", "fork")
            return pid

        def systemed(command):
            plugin.record(None, _first_token(command), "system")
            return system(command)

        def forked_exec(args, *a, **kw):
            # ``multiprocessing`` (spawn, forkserver) reaches ``_posixsubprocess.fork_exec`` through the module attribute; ``subprocess``
            # bound its own reference at import, so a ``Popen`` launch never passes here and is not recorded twice.
            pid = fork_exec(args, *a, **kw)
            plugin.record(pid, _first_token(args), "popen")
            return pid

        subprocess.Popen.__init__, os.fork, os.system = init, forked, systemed
        _posixsubprocess.fork_exec = forked_exec

    def uninstall(self):
        subprocess.Popen.__init__, os.fork, os.system = self._saved["popen"], self._saved["fork"], self._saved["system"]
        _posixsubprocess.fork_exec = self._saved["fork_exec"]

    # ------------------------------------------------------------ contexts
    def switch(self, ctx):
        self.ctx = ctx
        import coverage
        cov = coverage.Coverage.current()
        if cov is not None:
            cov.switch_context(ctx)

    def _phase(self, nodeid, phase):
        self.nodeid = self.owner = nodeid
        self.ctx = f"{nodeid}|{PHASES[phase]}"

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_setup(self, item):
        self._phase(item.nodeid, "setup")
        self.tests.setdefault(item.nodeid, [])
        result = yield
        self.note_fixtures(item)
        return result

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        self._phase(item.nodeid, "call")
        return (yield)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_teardown(self, item):
        self._phase(item.nodeid, "teardown")
        try:
            return (yield)
        finally:
            self.owner = None

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if fixturedef.scope not in SHARED_SCOPES:
            return (yield)
        self.counter += 1
        key = f"fixture::{fixturedef.argname}#{self.counter}"
        self.live[id(fixturedef)] = key
        self.fixtures[key] = {"scope": fixturedef.scope, "dependents": set()}
        prev_ctx, prev_owner = self.ctx, self.owner
        self.owner = key
        self.switch(f"{key}|setup")
        try:
            return (yield)
        finally:
            self.owner = prev_owner
            self.switch(prev_ctx)

    # ------------------------------------------------------------ the state-coupled class
    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        """Run ``state_coupled`` once per test module file and keep the node ids of its (class, function) pairs (plan 2.2)."""
        coupled: dict[str, set] = {}
        for item in session.items:
            path = str(item.path)
            if path not in coupled:
                try:
                    coupled[path] = state_coupled(item.path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError):
                    coupled[path] = set()
            cls = item.cls.__name__ if getattr(item, "cls", None) is not None else None
            if (cls, item.originalname) in coupled[path]:
                self.state_coupled.add(item.nodeid)

    # ------------------------------------------------------------ facts
    def _closure(self, item):
        try:
            return item._fixtureinfo.name2fixturedefs      # pytest-private; pinned by tests/test_childcov.py
        except AttributeError as exc:
            raise RuntimeError(f"ccg_cov_plugin needs pytest's Item._fixtureinfo.name2fixturedefs (pytest {pytest.__version__}): {exc}") from exc

    def repo_defined(self, fixturedef) -> bool:
        try:
            src = inspect.getsourcefile(inspect.unwrap(fixturedef.func))
        except (TypeError, OSError):
            return False
        if not src:
            return False
        src = os.path.realpath(src)
        root = os.path.realpath(str(self.config.rootpath))
        return src.startswith(root + os.sep) and "site-packages" not in src.split(os.sep)

    def note_fixtures(self, item):
        recs = []
        for name, defs in sorted(self._closure(item).items()):
            fd = defs[-1]
            recs.append({"name": name, "scope": fd.scope, "repoDefined": self.repo_defined(fd)})
            key = self.live.get(id(fd))
            if fd.scope in SHARED_SCOPES and key is not None:
                self.fixtures[key]["dependents"].add(item.nodeid)
        self.tests[item.nodeid] = recs

    def facts(self) -> dict:
        deps = {k: sorted(v["dependents"]) for k, v in self.fixtures.items()}
        launches: dict[str, list[dict]] = {nid: [] for nid in self.tests}
        for s in self.spawns:
            targets = [s["nodeid"]]
            if s["nodeid"].startswith("fixture::"):
                fx = self.fixtures[s["nodeid"]]
                targets = deps[s["nodeid"]] if fx["scope"] in ("class", "module") else []
            for t in targets:
                launches.setdefault(t, []).append({"argv0": s["argv0"], "kind": s["kind"], "pid": s["pid"], "pythonCapable": s["kind"] != "popen" or python_capable(s["argv0"])})
        coupled = sorted(self.state_coupled & self.tests.keys())
        return {"commit": self.config.getoption("--ccg-commit"),
                "component": self.config.getoption("--ccg-component") or os.path.basename(str(self.config.rootpath)),
                "stateCoupledTests": coupled,
                "tests": {nid: {"fixtures": fx, "launches": launches.get(nid, [])} | ({"stateCoupled": True} if nid in self.state_coupled else {})
                          for nid, fx in sorted(self.tests.items())}}

    def finish(self):
        deps = {k: {"scope": v["scope"], "dependents": sorted(v["dependents"])} for k, v in self.fixtures.items()}
        with open(os.path.join(self.run_dir, "fixture-deps.json"), "w", encoding="utf-8") as fh:
            json.dump(deps, fh, sort_keys=True)
        path = self.config.getoption("--ccg-facts")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.facts(), fh, sort_keys=True, indent=1)
        self.log.close()


def pytest_configure(config):
    run_dir = config.getoption("--ccg-run-dir")
    if not run_dir:
        return
    plugin = ChildCovPlugin(config, run_dir)
    plugin.install()
    config._ccg_childcov = plugin
    config.pluginmanager.register(plugin, "ccg-childcov")


def pytest_unconfigure(config):
    plugin = getattr(config, "_ccg_childcov", None)
    if plugin is not None:
        plugin.uninstall()
        plugin.finish()
