"""C-1001 P3 D-9 U2a: out-of-process and shared-fixture coverage measurement
(`docs/plans/connected-code-graph-p3-tests-recall.md` 2.3, step U2a).

Two altitudes. The pure rules (attribution, fixture-context expansion, the hook's guards, the rcfile) are unit tests on
`importers/coveragepy/ccg_childcov.py` and `ccg_child_hook.py`. The behaviour is proved on a real toy project
(`tests/fixtures/childcov/toyproj`) run by real pytest + pytest-cov + coverage in a throwaway venv this module builds itself
(a mocked `subprocess` would prove nothing about the hook). Set `CCG_CHILDCOV_VENV` to reuse a venv built earlier (a mutation loop);
`CCG_CHILDCOV_WHEELS` is a wheel directory for an offline build. There is no skip: a venv that cannot be built fails the module.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
CPG = HERE.parent
COVDIR = CPG / "importers" / "coveragepy"
TOY = HERE / "fixtures" / "childcov" / "toyproj"
sys.path.insert(0, str(CPG / "eval" / "ac14_recall"))
sys.path.insert(0, str(COVDIR))

import ccg_child_hook as H  # noqa: E402
import ccg_childcov as C  # noqa: E402
import facts as FX  # noqa: E402

T1, T2 = "tests/test_a.py::test_one", "tests/test_a.py::test_two"


# ------------------------------------------------------------------ pure rules

def sp(nodeid, pid, argv0="python", kind="popen"):
    return {"nodeid": nodeid, "pid": pid, "argv0": argv0, "kind": kind}


class TestAttribute:
    def test_child_is_attributed_to_the_test_that_spawned_it(self):
        assert C.attribute([sp(T1, 100)], {}, [100]) == {100: T1}

    def test_a_grandchild_is_attributed_through_its_recorded_ancestors(self):
        procs = {300: {"pid": 300, "ppid": 200, "ancestors": [200, 100, 1]}}
        assert C.attribute([sp(T1, 100, "bash")], procs, [300]) == {300: T1}

    def test_the_nearest_spawned_ancestor_wins(self):
        procs = {300: {"pid": 300, "ppid": 200, "ancestors": [200, 100, 1]}}
        assert C.attribute([sp(T1, 100), sp(T2, 200)], procs, [300]) == {300: T2}

    def test_a_pid_spawned_under_two_tests_is_unattributed(self):
        assert C.attribute([sp(T1, 100), sp(T2, 100)], {}, [100]) == {100: None}

    def test_the_same_test_spawning_one_pid_twice_is_not_ambiguous(self):
        assert C.attribute([sp(T1, 100), sp(T1, 100)], {}, [100]) == {100: T1}

    def test_a_child_with_no_spawned_ancestor_is_unattributed(self):
        procs = {300: {"pid": 300, "ppid": 5, "ancestors": [5, 1]}}
        assert C.attribute([sp(T1, 100)], procs, [300]) == {300: None}

    def test_a_child_without_a_proc_record_matches_only_itself(self):
        assert C.attribute([sp(T1, 100)], {}, [300]) == {300: None}


FIX = {"fixture::m#1": {"scope": "module", "dependents": [T2, T1]},
       "fixture::c#1": {"scope": "class", "dependents": [T1]},
       "fixture::s#1": {"scope": "session", "dependents": [T1, T2]},
       "fixture::p#1": {"scope": "package", "dependents": [T1]}}


class TestExpandFixtureContexts:
    def doc(self, ctxs):
        return {"files": {"f.py": {"executed_lines": [1], "contexts": {"1": ctxs}}}}

    def test_a_module_fixture_reaches_every_dependent_as_run(self):
        d = self.doc(["fixture::m#1|setup"])
        C.expand_fixture_contexts(d, FIX)
        assert d["files"]["f.py"]["contexts"]["1"] == [T1 + "|run", T2 + "|run"]

    def test_a_class_fixture_reaches_its_dependents_only(self):
        d = self.doc(["fixture::c#1|setup"])
        C.expand_fixture_contexts(d, FIX)
        assert d["files"]["f.py"]["contexts"]["1"] == [T1 + "|run"]

    def test_session_and_package_fixtures_are_dropped_and_counted(self):
        d = self.doc(["fixture::s#1|setup", "fixture::p#1|setup", T2 + "|run"])
        stats = C.expand_fixture_contexts(d, FIX)
        assert d["files"]["f.py"]["contexts"]["1"] == [T2 + "|run"]
        assert stats["unattributed"] == 2

    def test_function_scope_contexts_are_left_alone(self):
        d = self.doc([T1 + "|setup", ""])
        C.expand_fixture_contexts(d, FIX)
        assert d["files"]["f.py"]["contexts"]["1"] == ["", T1 + "|setup"]

    def test_an_unknown_fixture_context_is_dropped_never_left_for_the_importer(self):
        d = self.doc(["fixture::zz#9|setup"])
        stats = C.expand_fixture_contexts(d, FIX)
        assert d["files"]["f.py"]["contexts"]["1"] == []
        assert stats["unattributed"] == 1


class TestLaunchClassification:
    @pytest.mark.parametrize("argv0", ["/v/bin/python", "python3.12", "bash", "/bin/sh", "env", "make", "run.py", "/x/y.sh"])
    def test_python_capable(self, argv0):
        assert C.python_capable(argv0) is True

    @pytest.mark.parametrize("argv0", ["git", "/usr/bin/docker", "tar", ""])
    def test_not_python_capable(self, argv0):
        assert C.python_capable(argv0) is False


class TestRcfile:
    def test_child_rcfile_has_the_launcher_settings(self):
        text = C.child_rcfile("/w/run", "/p", ["*/tests/*"])
        for line in ("parallel = True", "sigterm = True", "patch = _exit", "data_file = /w/run/child/.coverage", "source =\n    /p"):
            assert line in text

    def test_hook_config_names_the_run_dir(self):
        assert json.loads(C.hook_config("/w/run")) == {"run_dir": "/w/run"}


def test_deactivate_removes_the_flag_and_tolerates_its_absence(tmp_path):
    (tmp_path / "child-active").write_text("")
    C.deactivate(str(tmp_path))
    C.deactivate(str(tmp_path))
    assert not (tmp_path / "child-active").exists()


class TestHookGuards:
    @pytest.fixture
    def run_dir(self, tmp_path):
        (tmp_path / "child-active").write_text("")
        return str(tmp_path)

    def start(self, run_dir, env=None, pid=4242):
        calls = []
        env = {} if env is None else env
        started = H.start(run_dir=run_dir, environ=env, pid=pid, starter=lambda: calls.append(1))
        return started, calls, env

    def test_starts_coverage_and_records_the_process(self, run_dir):
        started, calls, env = self.start(run_dir)
        assert started and calls == [1]
        assert env["COVERAGE_PROCESS_START"].endswith("child.coveragerc")
        assert env["COVERAGE_FILE"] == os.path.join(run_dir, "child", ".coverage")
        rec = json.loads((pathlib.Path(run_dir) / "proc" / "4242").read_text())
        assert rec["pid"] == 4242 and "ancestors" in rec and "argv0" in rec

    def test_an_inherited_coverage_file_cannot_send_the_childs_data_to_the_main_run(self, run_dir):
        _, _, env = self.start(run_dir, {"COVERAGE_FILE": "/main/.coverage"})
        assert env["COVERAGE_FILE"] == os.path.join(run_dir, "child", ".coverage")

    def test_nothing_without_the_flag_file(self, tmp_path):
        started, calls, env = self.start(str(tmp_path))
        assert not started and calls == [] and env == {}

    def test_nothing_in_the_main_process(self, run_dir):
        started, calls, env = self.start(run_dir, {"CCG_COV_MAIN": "4242"})
        assert not started and calls == []
        assert not (pathlib.Path(run_dir) / "proc" / "4242").exists()

    @pytest.mark.parametrize("var", ["COV_CORE_SOURCE", "COVERAGE_PROCESS_START"])
    def test_no_second_coverage_when_the_environment_already_starts_one(self, run_dir, var):
        started, calls, env = self.start(run_dir, {var: "x"})
        assert not started and calls == []
        assert not (pathlib.Path(run_dir) / "proc" / "4242").exists()


# ------------------------------------------------------------------ the toy project, run for real

LAUNCH = "tests/test_launch.py::"
FIXT = "tests/test_fixtures.py::"
SCRUB = {"PATH": "/usr/bin:/bin"}


@pytest.fixture(scope="session")
def toy_venv(tmp_path_factory):
    env = os.environ.get("CCG_CHILDCOV_VENV")
    if env:
        return pathlib.Path(env)
    venv = tmp_path_factory.mktemp("childcov") / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    pkgs = ["pytest<10", "pytest-cov", "coverage==7.18.0"]
    pip = [str(venv / "bin" / "python"), "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    online = subprocess.run(pip + pkgs, capture_output=True, text=True)
    if online.returncode != 0:
        wheels = os.environ.get("CCG_CHILDCOV_WHEELS")
        offline = subprocess.run(pip + (["--no-index", "--find-links", wheels] if wheels else ["--no-index"]) + pkgs, capture_output=True, text=True)
        if offline.returncode != 0:
            pytest.fail(f"cannot build the toy venv (online: {online.stderr[-300:]!r}; offline: {offline.stderr[-300:]!r})", pytrace=False)
    return venv


def site_packages(venv):
    return next((venv / "lib").glob("python3*/site-packages"))


class Toy:
    def __init__(self, work, venv):
        self.work, self.venv = work, venv
        self.run_dir = work / "run"
        self.proj = work / "proj"
        self.py = str(venv / "bin" / "python")

    def sh(self, args, **kw):
        env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "COVERAGE_FILE": str(self.run_dir / ".coverage"),
               "CHILDCOV_PY": self.py, "CHILDCOV_OUT": str(self.run_dir), "PYTHONPATH": str(COVDIR)}
        return subprocess.run(args, cwd=self.proj, env=env | kw.pop("env", {}), capture_output=True, text=True, timeout=300, **kw)

    def run(self, hook=True):
        shutil.copytree(TOY, self.proj)
        self.run_dir.mkdir()
        source, omit = str(self.proj), ["*/tests/*", "*/site-packages/*"]
        C.install_hook(str(site_packages(self.venv)), str(self.run_dir), source, omit, active=hook)
        main_rc = self.work / "main.coveragerc"
        main_rc.write_text("[run]\nrelative_files = false\nomit =\n    */tests/*\n    */site-packages/*\n")
        self.facts_path = self.run_dir / "facts.json"
        cmd = 'CCG_COV_MAIN=$$ exec "$0" -m pytest -q -p no:cacheprovider -p ccg_cov_plugin --ccg-run-dir="$1" --ccg-facts="$2" ' \
              '--ccg-component=toy --ccg-commit=' + "c" * 40 + f' --cov={self.proj} --cov-context=test --cov-config={main_rc} --cov-report='
        self.pytest = self.sh(["bash", "-c", cmd, self.py, str(self.run_dir), str(self.facts_path)])
        C.deactivate(str(self.run_dir))        # the venv's Python must not start child coverage for `coverage json` itself
        self.raw_path = self.run_dir / "raw.json"
        cj = self.sh([self.py, "-m", "coverage", "json", f"--rcfile={main_rc}", "--show-contexts", "-o", str(self.raw_path), "-q"])
        assert cj.returncode == 0, cj.stderr
        self.raw = json.loads(self.raw_path.read_text())
        self.post()
        return self

    def post(self, run_dir=None):
        run_dir = run_dir or self.run_dir
        out = self.work / "merged.json"
        facts_copy = self.work / "facts.post.json"
        shutil.copy(self.facts_path, facts_copy)
        done = self.sh([self.py, str(COVDIR / "ccg_childcov.py"), "postprocess", "--run-dir", str(run_dir), "--raw", str(self.raw_path),
                        "--out", str(out), "--facts", str(facts_copy), "--base", str(self.proj)])
        assert done.returncode == 0, done.stderr
        self.counts = json.loads(done.stdout)
        self.doc = json.loads(out.read_text())
        self.facts = FX.read_facts(str(facts_copy))     # U0's reader accepts what the plugin and the post-processing wrote

    def mark_ctxs(self, module, mark):
        """The contexts of the line carrying `# MARK:<mark>` in toylib/<module>.py, and whether the line is reported executed."""
        path = next(p for p in self.doc["files"] if p.endswith(f"toylib/{module}.py"))
        text = (self.proj / "toylib" / f"{module}.py").read_text().splitlines()
        ln = next(i for i, t in enumerate(text, 1) if f"MARK:{mark}" in t)
        entry = self.doc["files"][path]
        return set(entry["contexts"].get(str(ln), [])), ln in entry["executed_lines"]

    def launches(self, nodeid):
        return self.facts["tests"][nodeid]["launches"]


@pytest.fixture(scope="module")
def toy(tmp_path_factory, toy_venv):
    return Toy(tmp_path_factory.mktemp("toy-on"), toy_venv).run(hook=True)


@pytest.fixture(scope="module")
def toy_off(tmp_path_factory, toy_venv):
    return Toy(tmp_path_factory.mktemp("toy-off"), toy_venv).run(hook=False)


class TestToyRun:
    def test_the_toy_suite_is_green_with_the_hook(self, toy):
        assert toy.pytest.returncode == 0, toy.pytest.stdout + toy.pytest.stderr
        assert re.search(r"\b23 passed\b", toy.pytest.stdout), toy.pytest.stdout

    def test_pytest_is_exec_ed_so_ccg_cov_main_is_its_own_pid(self, toy):
        assert (toy.run_dir / "main.pid").read_text()          # written by the toy test only if CCG_COV_MAIN == getpid()

    def test_fixtureinfo_surface_exists_in_the_installed_pytest(self, toy):
        out = toy.sh([toy.py, "-c", "import pytest; print(pytest.__version__)"]).stdout.strip()
        assert int(out.split(".")[0]) < 10                      # the private access is pinned below the next major
        assert "test_fixtureinfo_surface" not in toy.pytest.stdout   # it passed (a failure would be listed)


class TestChildren:
    def test_scrubbed_env_launcher_stopped_by_terminate_gives_its_lines_to_the_launching_test(self, toy):
        ctxs, executed = toy.mark_ctxs("service", "svc")
        assert ctxs == {LAUNCH + "test_terminated_launcher|run"} and executed

    def test_bash_child_running_the_venv_python_is_attributed_through_ppid(self, toy):
        assert toy.mark_ctxs("bashwork", "bash")[0] == {LAUNCH + "test_bash_runs_venv_python|run"}

    def test_two_shells_deep_is_attributed_through_the_whole_ancestry(self, toy):
        assert toy.mark_ctxs("deepwork", "deep")[0] == {LAUNCH + "test_bash_in_bash_runs_venv_python|run"}

    def test_bash_running_system_python_isolated_is_unmeasured(self, toy):
        (ln,) = toy.launches(LAUNCH + "test_bash_runs_system_python_isolated")
        assert (ln["pythonCapable"], ln["dataFile"], ln["attributed"]) == (True, False, False)
        assert LAUNCH + "test_bash_runs_system_python_isolated" in toy.facts["unmeasuredTests"]

    def test_sigkill_is_unmeasured(self, toy):
        assert toy.mark_ctxs("killed", "killed") == (set(), False)
        (ln,) = toy.launches(LAUNCH + "test_killed_launcher")
        assert (ln["dataFile"], ln["attributed"]) == (False, False)
        assert LAUNCH + "test_killed_launcher" in toy.facts["unmeasuredTests"]

    def test_os_system_is_opaque_even_when_the_command_runs_measured_python(self, toy):
        ctxs, _ = toy.mark_ctxs("sysmod", "sys")
        assert LAUNCH + "test_os_system_runs_venv_python|run" not in ctxs
        (ln,) = toy.launches(LAUNCH + "test_os_system_runs_venv_python")
        assert (ln["kind"], ln["dataFile"], ln["attributed"]) == ("system", False, False)
        assert toy.counts["unattributedChildren"] == 1 and toy.facts["unattributedChildren"] == 1   # counted, not hidden

    def test_a_child_with_pytest_cov_environment_intact_starts_no_second_coverage(self, toy):
        (ln,) = toy.launches(LAUNCH + "test_launcher_with_pytest_cov_environment_intact")
        assert ln["dataFile"] is False
        assert toy.mark_ctxs("covcore", "core") == (set(), False)
        procs = {int(p.name) for p in (toy.run_dir / "proc").iterdir()}
        assert ln["pid"] not in procs                           # the hook returned before recording the process (the toy test asserts no warning)

    def test_the_main_process_is_not_started_by_the_hook(self, toy):
        main = int((toy.run_dir / "main.pid").read_text())
        assert not (toy.run_dir / "proc" / str(main)).exists()
        assert not list((toy.run_dir / "child").glob(f".coverage.*.pid{main}.*"))

    def test_main_process_data_equals_the_run_without_the_hook(self, toy, toy_off):
        assert toy_off.pytest.returncode == 0, toy_off.pytest.stdout
        assert not (toy_off.run_dir / "proc").exists()
        assert toy.raw["files"].keys() == toy_off.raw["files"].keys()
        for path, entry in toy_off.raw["files"].items():
            assert toy.raw["files"][path]["contexts"] == entry["contexts"]
            assert toy.raw["files"][path]["executed_lines"] == entry["executed_lines"]

    def test_a_pid_spawned_under_two_tests_is_unattributed_and_counted(self, toy, tmp_path):
        run2 = tmp_path / "run"
        shutil.copytree(toy.run_dir, run2)
        spawns = [json.loads(ln) for ln in (run2 / "spawns.jsonl").read_text().splitlines()]
        pid = next(s["pid"] for s in spawns if s["nodeid"].endswith("test_terminated_launcher"))
        with open(run2 / "spawns.jsonl", "a") as fh:
            fh.write(json.dumps({"nodeid": LAUNCH + "test_git_is_not_a_python_launch", "pid": pid, "argv0": "x", "kind": "popen"}) + "\n")
        toy.post(run2)
        try:
            assert toy.counts["unattributedChildren"] == 2          # the os.system child and this one
            assert toy.mark_ctxs("service", "svc") == (set(), False)
            (ln,) = toy.launches(LAUNCH + "test_terminated_launcher")
            assert (ln["dataFile"], ln["attributed"]) == (True, False)
        finally:
            toy.post()

    def test_multiprocessing_spawn_child_is_attributed_to_the_launching_test(self, toy):
        assert toy.mark_ctxs("mpwork", "mp") == ({LAUNCH + "test_multiprocessing_spawn_child_runs_toylib|run"}, True)
        launches = toy.launches(LAUNCH + "test_multiprocessing_spawn_child_runs_toylib")
        assert launches and all((ln["kind"], ln["pythonCapable"], ln["dataFile"], ln["attributed"]) == ("popen", True, True, True) for ln in launches)
        assert LAUNCH + "test_multiprocessing_spawn_child_runs_toylib" not in toy.facts["unmeasuredTests"]

    def test_every_worker_of_a_spawn_pool_is_credited_and_none_is_counted_unattributed(self, toy):
        assert toy.mark_ctxs("mpwork", "mpsq")[0] == {LAUNCH + "test_multiprocessing_spawn_pool_of_two_runs_toylib|run"}
        assert toy.counts["unattributedChildren"] == 1 and toy.facts["unattributedChildren"] == 1    # only the os.system one

    def test_a_subprocess_launch_is_recorded_once_not_twice(self, toy):
        assert len(toy.launches(LAUNCH + "test_git_is_not_a_python_launch")) == 1

    def test_git_launch_is_not_python_capable_and_not_unmeasured(self, toy):
        (ln,) = toy.launches(LAUNCH + "test_git_is_not_a_python_launch")
        assert ln["pythonCapable"] is False
        assert LAUNCH + "test_git_is_not_a_python_launch" not in toy.facts["unmeasuredTests"]


class TestSharedFixtures:
    A1, A2, B, C, D = (FIXT + n for n in ("TestShared::test_a1", "TestShared::test_a2", "test_b", "test_c", "test_d"))

    def test_module_fixture_lines_reach_every_dependent_only(self, toy):
        assert toy.mark_ctxs("modfix", "mod")[0] == {f"{n}|run" for n in (self.A1, self.B, self.C)}

    def test_class_fixture_lines_reach_the_class_tests(self, toy):
        assert toy.mark_ctxs("clsfix", "cls")[0] == {f"{self.A1}|run", f"{self.A2}|run"}

    def test_function_fixture_lines_stay_with_their_test(self, toy):
        assert toy.mark_ctxs("funcfix", "func")[0] == {f"{self.B}|setup"}

    def test_session_fixture_is_not_attributed_to_anyone(self, toy):
        assert toy.mark_ctxs("sessfix", "sess") == (set(), True)
        assert toy.counts["unattributedFixtureContexts"] >= 1

    def test_no_fixture_context_survives_for_the_importer_to_misread(self, toy):
        ctxs = {c for e in toy.doc["files"].values() for cs in e["contexts"].values() for c in cs}
        assert not [c for c in ctxs if c.startswith("fixture::")]

    def test_a_process_started_by_a_module_fixture_is_attributed_to_its_dependents(self, toy):
        assert toy.mark_ctxs("procfix", "proc")[0] == {f"{self.C}|run"}
        (ln,) = toy.launches(self.C)
        assert (ln["dataFile"], ln["attributed"]) == (True, True)

    def test_facts_record_fixture_scope_and_whether_the_repository_defines_it(self, toy):
        fx = {f["name"]: f for f in toy.facts["tests"][self.B]["fixtures"]}
        assert (fx["shared_module"]["scope"], fx["shared_module"]["repoDefined"]) == ("module", True)
        assert (fx["shared_session"]["scope"], fx["shared_session"]["repoDefined"]) == ("session", True)
        tmp = {f["name"]: f for f in toy.facts["tests"][self.A1]["fixtures"]}["tmp_path"]
        assert (tmp["scope"], tmp["repoDefined"]) == ("function", False)
        assert self.B in toy.facts["unmeasuredTests"] and self.A1 not in toy.facts["unmeasuredTests"]


class TestFactsRecord:
    def test_the_reader_accepts_the_emitted_record_and_agrees_on_the_unmeasured_set(self, toy):
        assert FX.unattributed_children(toy.facts) == toy.counts["unattributedChildren"]
        assert FX.unmeasured_set(toy.facts) == FX.derive_unmeasured(toy.facts["tests"])
        assert toy.facts["commit"] == "c" * 40 and toy.facts["component"] == "toy"


# ------------------------------------------------------------------ S2: the state-coupled class in the facts record
# (`docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` 2.2)
SC = "tests/test_statecoupled.py::"
SC_EXPECTED = sorted([f"{SC}test_reads_what_the_writer_recorded[a]", f"{SC}test_reads_what_the_writer_recorded[b]",
                      f"{SC}TestJudge::test_reads_the_source_text_of_the_code_it_judges"])


def _flagged(facts):
    return sorted(nid for nid, rec in facts["tests"].items() if rec.get("stateCoupled") is True)


class TestStateCoupledFacts:
    def test_the_facts_name_exactly_the_sm_and_the_sr_tests_class_qualified(self, toy):
        assert toy.facts["stateCoupledTests"] == SC_EXPECTED
        assert _flagged(toy.facts) == SC_EXPECTED

    def test_a_test_that_is_not_state_coupled_carries_no_flag_at_all(self, toy):
        for nid in (f"{SC}test_the_writer_only_records", f"{SC}test_plain_toy_test", f"{SC}TestJudge::test_plain_method", FIXT + "test_d"):
            assert "stateCoupled" not in toy.facts["tests"][nid]

    def test_the_post_processed_unmeasured_set_includes_them(self, toy):
        assert set(SC_EXPECTED) <= set(toy.facts["unmeasuredTests"])

    def test_the_reader_derives_the_same_unmeasured_set_without_the_post_processed_key(self, toy):
        assert set(SC_EXPECTED) <= FX.derive_unmeasured(toy.facts["tests"])
        assert FX.unmeasured_set(toy.facts) == FX.derive_unmeasured(toy.facts["tests"])

    def test_plain_facts_mode_writes_the_same_flags_before_any_post_processing(self, toy):
        plain = json.loads(toy.facts_path.read_text())
        assert "unmeasuredTests" not in plain
        assert plain["stateCoupledTests"] == SC_EXPECTED and _flagged(plain) == SC_EXPECTED

    def test_children_off_writes_the_same_flags(self, toy, toy_off):
        assert toy_off.facts["stateCoupledTests"] == SC_EXPECTED and _flagged(toy_off.facts) == SC_EXPECTED
        assert toy_off.facts["tests"].keys() == toy.facts["tests"].keys()


class _Item:
    def __init__(self, path, cls, name, nodeid):
        self.path, self.cls, self.originalname, self.nodeid = path, cls, name, nodeid


def _plugin(tmp_path):
    import types
    import ccg_cov_plugin as P
    opts = {"--ccg-commit": "c" * 40, "--ccg-component": "unit", "--ccg-facts": None}
    config = types.SimpleNamespace(getoption=opts.get, rootpath=tmp_path)
    return P.ChildCovPlugin(config, str(tmp_path / "run"))


def _collect(plugin, items):
    import types
    plugin.pytest_collection_finish(types.SimpleNamespace(items=items))
    for it in items:
        plugin.tests.setdefault(it.nodeid, [])
    return plugin.facts()


class TestStateCoupledPlugin:
    SRC = ("from pathlib import Path\nimport mod\n\n"
           "class TestA:\n    def test_same(self):\n        Path(mod.__file__).read_text()\n\n"
           "class TestB:\n    def test_same(self):\n        assert True\n")

    def test_two_classes_with_one_method_name_flag_only_the_class_that_is_state_coupled(self, tmp_path):
        mod = tmp_path / "test_m.py"
        mod.write_text(self.SRC)
        class A: pass
        class B: pass
        A.__name__, B.__name__ = "TestA", "TestB"
        pl = _plugin(tmp_path)
        try:
            facts = _collect(pl, [_Item(mod, A, "test_same", "test_m.py::TestA::test_same"), _Item(mod, B, "test_same", "test_m.py::TestB::test_same")])
        finally:
            pl.log.close()
        assert facts["stateCoupledTests"] == ["test_m.py::TestA::test_same"]
        assert facts["tests"]["test_m.py::TestA::test_same"]["stateCoupled"] is True
        assert "stateCoupled" not in facts["tests"]["test_m.py::TestB::test_same"]

    def test_no_state_coupled_test_writes_an_empty_list_not_an_absent_key(self, tmp_path):
        mod = tmp_path / "test_m.py"
        mod.write_text("def test_x():\n    assert True\n")
        pl = _plugin(tmp_path)
        try:
            facts = _collect(pl, [_Item(mod, None, "test_x", "test_m.py::test_x")])
        finally:
            pl.log.close()
        assert facts["stateCoupledTests"] == [] and "stateCoupled" not in facts["tests"]["test_m.py::test_x"]

    def test_a_module_that_does_not_parse_flags_nothing_and_does_not_raise(self, tmp_path):
        mod = tmp_path / "test_m.py"
        mod.write_text("def test_x(:\n")
        pl = _plugin(tmp_path)
        try:
            facts = _collect(pl, [_Item(mod, None, "test_x", "test_m.py::test_x")])
        finally:
            pl.log.close()
        assert facts["stateCoupledTests"] == []

    def test_the_child_post_processing_unmeasured_set_includes_a_flagged_test_with_no_launch(self):
        tests = {"t::a": {"fixtures": [], "launches": [], "stateCoupled": True}, "t::b": {"fixtures": [], "launches": []}}
        assert C.unmeasured(tests) == {"t::a"}
