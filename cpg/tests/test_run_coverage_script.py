"""C-1001 P3 R6 (``docs/reviews/connected-code-graph-p3-c-impl.md``): ``importers/coveragepy/run_coverage.sh`` ties the ``measuredRoots`` it writes to the report paths it writes, offline.

The script's own python block is run on a synthetic coverage.py report (no venv, no pytest run, no store); the importer must then accept what it emitted. The script's directory
functions are read from the script itself, so a typo in ``comp_root`` or in the path prefixing turns this red.
"""
from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from importers import coveragepy as cov

SCRIPT = Path(cov.__file__).parent / "run_coverage.sh"
COMMIT = "d" * 40
NAMES = ("llm-gateway", "model-bench", "falkor-chat")


def _bash_fn(name: str, arg: str) -> str:
    """Call the script's own ``comp_dir`` / ``comp_root`` function on ``arg``."""
    text = SCRIPT.read_text()
    line = next(ln for ln in text.splitlines() if ln.startswith(f"{name}() "))
    return subprocess.run(["bash", "-c", f'{line}\n{name} "$1"', "_", arg], capture_output=True, text=True, check=True).stdout.strip()


def _emit_block() -> str:
    """The python heredoc that writes ``coverage.json`` and ``sidecar.json`` (the one that names ``measuredRoots``)."""
    blocks = re.findall(r"<<'PY'\n(.*?)\nPY\n", SCRIPT.read_text(), re.S)
    return next(b for b in blocks if "measuredRoots" in b)


def _run_block(tmp_path: Path, name: str, raw_files: dict) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    raw = tmp_path / "raw.json"
    import json
    raw.write_text(json.dumps({"meta": {"format": 3, "show_contexts": True}, "files": raw_files}))
    out, side = tmp_path / "coverage.json", tmp_path / "sidecar.json"
    subprocess.run([sys.executable, "-I", "-c", _emit_block(), str(raw), str(out), str(side), str(repo), _bash_fn("comp_dir", name), "repo1", COMMIT,
                    _bash_fn("comp_root", name), "coverage.py test"], check=True, capture_output=True, text=True)
    return out, side


def _raw_files(tmp_path: Path, name: str) -> dict:
    comp, root = _bash_fn("comp_dir", name), _bash_fn("comp_root", name)
    inside = str(tmp_path / "repo" / comp / root.removeprefix(comp + "/").lstrip("/") / "mod.py") if root != comp else str(tmp_path / "repo" / comp / "mod.py")
    return {inside: {"executed_lines": [3], "contexts": {"3": ["tests/test_a.py::test_one|run", ""]}}}


REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", NAMES)
def test_the_emitted_root_is_a_package_directory_of_the_component_in_this_checkout(name):
    root = REPO / _bash_fn("comp_root", name)
    assert (root / "__init__.py").is_file(), root                                                     # the report's files come from the real package, so the root must be it


@pytest.mark.parametrize("name", NAMES)
def test_the_sidecar_root_has_a_report_file_under_it_for_each_component(tmp_path, name):
    out, side = _run_block(tmp_path, name, _raw_files(tmp_path, name))
    run = cov.read_run(out, side, repo_id="repo1")                                                    # the importer refuses a root no report path lies under
    assert run.measured_roots == (_bash_fn("comp_root", name),)
    assert all(p.startswith(_bash_fn("comp_dir", name) + "/") for p in run.files)
    assert _bash_fn("comp_root", name).startswith(_bash_fn("comp_dir", name))


def test_probe_a_root_that_is_not_the_reports_paths_prefix_is_refused_by_the_importer(tmp_path):
    out, side = _run_block(tmp_path, "model-bench", _raw_files(tmp_path, "model-bench"))
    import json
    doc = json.loads(side.read_text())
    doc["measuredRoots"] = ["model-bench/modelbenchX"]
    side.write_text(json.dumps(doc))
    with pytest.raises(cov.CoverageError, match="no report file under"):
        cov.read_run(out, side, repo_id="repo1")


def test_out_and_its_new_parents_are_created_private_whatever_the_umask(tmp_path):
    out = tmp_path / ".ccg-work" / "coverage"
    old = os.umask(0o022)
    try:
        r = subprocess.run(["bash", str(SCRIPT), "--out", str(out), "--work", str(tmp_path / "work"), "--only", "no-such-component"], capture_output=True, text=True)
    finally:
        os.umask(old)
    assert r.returncode == 2 and "unknown component" in r.stderr                                      # it got past the mkdir, then refused the name
    assert out.is_dir()
    for d in (out.parent, out):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700, d


# ---------------------------------------------------------------------------------------------------------- U2b: children, fixtures, facts
# The whole script runs on a stub component venv (a bash file standing in for ``<work>/venv-llm-gateway/bin/python``): the stub records what the
# script did and in what order (is the flag file there when ``coverage json`` runs, which arguments pytest got), and writes the files a real
# pytest run with the plugin would. The real Python runs everything else (hook install, post-processing, the sidecar block).

import json

FACTS = {"commit": "x", "component": "llm-gateway", "tests": {
    "tests/test_a.py::launch": {"fixtures": [], "launches": [{"argv0": "/v/bin/python", "kind": "popen", "pid": 111, "pythonCapable": True}]},
    "tests/test_a.py::git": {"fixtures": [], "launches": [{"argv0": "git", "kind": "popen", "pid": 112, "pythonCapable": False}]},
    "tests/test_a.py::sys": {"fixtures": [], "launches": [{"argv0": "make", "kind": "system", "pid": 113, "pythonCapable": True}]},
    "tests/test_a.py::sess": {"fixtures": [{"name": "s", "scope": "session", "repoDefined": True}], "launches": []},
    "tests/test_a.py::pkg": {"fixtures": [{"name": "p", "scope": "package", "repoDefined": True}, {"name": "q", "scope": "session", "repoDefined": True}], "launches": []},
    "tests/test_a.py::lib": {"fixtures": [{"name": "tmp", "scope": "session", "repoDefined": False}], "launches": []},
    "tests/test_a.py::mod": {"fixtures": [{"name": "m", "scope": "module", "repoDefined": True}], "launches": []}}}

STUB = r"""#!/usr/bin/env bash
# stand-in for the component venv's python: logs to $STUB_LOG, writes what the real tools would
echo "CALL $*" >> "$STUB_LOG"
if [ "$1" = -c ]; then echo "$STUB_SP"; exit 0; fi
case "$*" in
  "-m pip "*) exit 0 ;;
  "-m coverage --version") echo "Coverage.py, version 7.0 with C extension"; exit 0 ;;
  "-m coverage json "*)
    out=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done
    echo "JSON flag=$([ -e "$STUB_RUN/child-active" ] && echo 1 || echo 0) late=$([ -e "$STUB_LATE" ] && echo 1 || echo 0)" >> "$STUB_LOG"
    echo '{"meta": {"format": 3, "show_contexts": true}, "files": {"'"$STUB_REPO"'/llm-gateway/src/llmgateway/mod.py": {"executed_lines": [1], "contexts": {"1": ["tests/test_a.py::launch|run"]}}}}' > "$out"; exit 0 ;;
  "-m pytest "*)
    run=""; facts=""
    for a in "$@"; do case "$a" in --ccg-run-dir=*) run="${a#*=}" ;; --ccg-facts=*) facts="${a#*=}" ;; esac; done
    echo "PYTEST flag=$([ -e "$run/child-active" ] && echo 1 || echo 0) main=$CCG_COV_MAIN pid=$$ covfile=$COVERAGE_FILE pypath=$PYTHONPATH" >> "$STUB_LOG"
    mkdir -p "$run"; : > "$run/spawns.jsonl"
    cp "$STUB_FACTS" "$facts"
    [ -z "${STUB_RUN_FILES:-}" ] || cp -a "$STUB_RUN_FILES"/. "$run"/
    if [ -n "${STUB_LATE_SECS:-}" ]; then
      ( sleep "$STUB_LATE_SECS"; touch "$STUB_LATE" ) & echo "{\"nodeid\": \"t\", \"pid\": $!, \"argv0\": \"python\", \"kind\": \"popen\"}" >> "$run/spawns.jsonl"
    fi
    exit 0 ;;
  *ccg_childcov.py*) echo "POST $*" >> "$STUB_LOG"; exec "$REAL_PY" "$@" ;;
esac
echo "UNEXPECTED $*" >> "$STUB_LOG"; exit 1
"""


def _stub_run(tmp_path: Path, *args: str, late: str | None = None, wait: str | None = None, limit: str | None = None, facts: dict = FACTS, run_files: Path | None = None):
    work, out, sp = tmp_path / "work", tmp_path / "out", tmp_path / "site-packages"
    py = work / "venv-llm-gateway" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(STUB)
    py.chmod(0o755)
    sp.mkdir()
    (tmp_path / "facts.json").write_text(json.dumps(facts))
    env = {**os.environ, "STUB_LOG": str(tmp_path / "log"), "STUB_SP": str(sp), "STUB_RUN": str(work / "llm-gateway" / "run"), "STUB_LATE": str(tmp_path / "late"),
           "STUB_FACTS": str(tmp_path / "facts.json"), "STUB_REPO": str(REPO), "REAL_PY": sys.executable, "PYTHON": sys.executable}
    if late:
        env["STUB_LATE_SECS"] = late
    if wait:
        env["CCG_CHILD_WAIT"] = wait
    if limit:
        env["CCG_WORK_LIMIT_BYTES"] = limit
    if run_files:
        env["STUB_RUN_FILES"] = str(run_files)
    r = subprocess.run(["bash", str(SCRIPT), "--out", str(out), "--work", str(work), "--only", "llm-gateway", *args], capture_output=True, text=True, env=env, timeout=120)
    log = (tmp_path / "log").read_text() if (tmp_path / "log").exists() else ""
    return r, log, work / "llm-gateway", out / "llm-gateway", sp


def _line(log: str, prefix: str) -> str:
    return next(ln for ln in log.splitlines() if ln.startswith(prefix))


def test_help_states_the_children_and_pytest_args_options():
    text = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True, check=True).stdout
    assert "--children on|off" in text and "--pytest-args" in text and "CCG_CHILD_WAIT" in text


def test_a_bad_children_value_is_refused():
    r = subprocess.run(["bash", str(SCRIPT), "--children", "maybe"], capture_output=True, text=True)
    assert r.returncode == 2 and "--children" in r.stderr


def test_the_hook_is_installed_under_its_private_name_with_a_child_rcfile_that_patches_exit(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path)
    assert r.returncode == 0, r.stderr + log
    assert (sp / "_ccg_child_hook.py").is_file() and (sp / "ccg_child.pth").is_file()
    assert json.loads((sp / "_ccg_child_hook.json").read_text()) == {"run_dir": str(w / "run")}
    rc = (w / "run" / "child.coveragerc").read_text()
    assert "patch = _exit" in rc and "parallel = True" in rc and "sigterm = True" in rc
    assert f"data_file = {w}/run/child/.coverage" in rc


def test_the_main_runs_coverage_file_and_the_childrens_data_file_are_in_different_places(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path)
    covfile = _line(log, "PYTEST").split("covfile=")[1].split(" pypath=")[0]
    child = next(ln for ln in (w / "run" / "child.coveragerc").read_text().splitlines() if ln.startswith("data_file")).split("= ")[1]
    assert covfile == f"{w}/.coverage"                                                                 # pytest-cov's file, as before
    assert os.path.dirname(child) == f"{w}/run/child" and os.path.dirname(covfile) != os.path.dirname(child)   # a child's data never lands where pytest-cov combines


def test_pytest_gets_the_plugin_the_equals_style_options_and_the_main_pid_marker(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path, "--pytest-args", "tests/x.py -k one")
    call = _line(log, "CALL -m pytest")
    for token in ("-p ccg_cov_plugin", f"--ccg-run-dir={w}/run", f"--ccg-facts={w}/facts.json", "--ccg-component=llm-gateway", "--ccg-commit=" + subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(), "tests/x.py -k one"):
        assert token in call, token
    assert not re.search(r"--ccg-[a-z-]+ ", call)                                                      # never a space between option and value
    p = _line(log, "PYTEST")
    pid = re.search(r"pid=(\d+)", p).group(1)
    assert f"main={pid} " in p                                                                         # CCG_COV_MAIN is the pytest process itself
    assert str(Path(cov.__file__).parent) in p.split("pypath=")[1].split(":")                          # the plugin's directory is on PYTHONPATH


def test_the_flag_file_is_there_for_pytest_and_gone_before_coverage_json_and_post_processing(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path)
    assert "PYTEST flag=1" in log
    assert "JSON flag=0" in log                                                                        # else the venv Python would start child coverage
    assert not (w / "run" / "child-active").exists()


def test_children_off_installs_the_hook_inactive_and_measures_no_child(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path, "--children", "off")
    assert r.returncode == 0, r.stderr
    assert "PYTEST flag=0" in log and (sp / "_ccg_child_hook.py").is_file() and (w / "run" / "child.coveragerc").is_file()
    assert "children off, 0 data file(s)" in (tmp_path / "out" / "summary.txt").read_text()
    (tmp_path / "on").mkdir()
    on = _stub_run(tmp_path / "on")
    assert json.loads((on[3] / "coverage.json").read_text()) == json.loads((o / "coverage.json").read_text())   # the same report with nothing to merge


def test_the_wait_step_lets_a_late_process_finish_before_coverage_json(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path, late="1.5")
    assert "JSON flag=0 late=1" in log
    assert "0 process(es) still running" in (tmp_path / "out" / "summary.txt").read_text()


def test_a_survivor_after_the_wait_is_counted_and_nothing_is_killed(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path, late="4", wait="1")
    assert "1 process(es) still running" in (tmp_path / "out" / "summary.txt").read_text()
    pid = int(json.loads((w / "run" / "spawns.jsonl").read_text().splitlines()[0])["pid"])
    os.kill(pid, 0)                                                                                    # still alive: the script kills nothing
    import time
    for _ in range(80):
        if (tmp_path / "late").exists():
            break
        time.sleep(0.1)


def test_post_processing_runs_the_component_venv_python_with_run_dir_facts_and_base(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path)
    post = _line(log, "POST")
    assert "ccg_childcov.py postprocess" in post and f"--run-dir {w}/run" in post and f"--raw {w}/coverage.raw.json" in post
    assert f"--facts {w}/facts.json" in post and f"--base {REPO}/llm-gateway" in post


def test_the_sidecar_carries_processes_and_fixtures_and_the_facts_record_is_kept(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path)
    side = json.loads((o / "sidecar.json").read_text())
    assert side["processes"] == {"testsLaunching": 2, "testsUnmeasured": 2, "unattributedChildren": 0}   # `git` is neither, a system call is both
    facts = json.loads((o / "facts.json").read_text())
    assert facts["unattributedChildren"] == 0 and "unmeasuredTests" in facts
    derived = sum(1 for t in facts["tests"].values() if any(f["repoDefined"] and f["scope"] in ("package", "session") for f in t["fixtures"]))
    assert side["fixtures"]["unattributedTests"] == derived == 2                                       # session + package; a library fixture and a module one do not count
    assert cov.read_run(o / "coverage.json", o / "sidecar.json", repo_id="graphmind-ai-lab") is not None   # the importer still accepts the sidecar


def test_the_unattributed_children_count_reaches_the_sidecar(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path)
    assert json.loads((o / "sidecar.json").read_text())["processes"]["unattributedChildren"] == 0
    summary = (tmp_path / "out" / "summary.txt").read_text()
    assert "launching 2, unmeasured 2, unattributed children 0, unattributed fixture tests 2" in summary and "data file(s)" in summary


def test_the_run_fails_when_work_exceeds_the_limit(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path, limit="1000")
    assert r.returncode == 1 and "above the limit 1000" in r.stderr
    assert "FAILED" in (tmp_path / "out" / "summary.txt").read_text()


# ----------------------------------------------------------------------------- non-degenerate facts (analyst Pass 7 F2)
# Every count differs from every other (5 launching, 3 unmeasured, 2 unattributed children, 4 fixture tests), so a sidecar field wired to the wrong
# derivation cannot pass by coincidence. The post-processor recomputes dataFile and unattributedChildren from the run directory the stub leaves
# (spawns.jsonl and child data files), so those are forced through real files, not written into the facts. Pids are above any pid_max: never alive.
_P = {n: 5_000_000 + n for n in range(1, 10)}


def _launch(argv0, kind, pid, py=True):
    return {"argv0": argv0, "kind": kind, "pid": pid, "pythonCapable": py}


def _fx(scope, repo=True):
    return {"name": "f", "scope": scope, "repoDefined": repo}


RICH_FACTS = {"commit": "x", "component": "llm-gateway", "tests": {
    # launching (5): a data file reaches two of them (one pid spawned under both: measured, but its child is unattributable), three have none
    "t::meas_a": {"fixtures": [], "launches": [_launch("python", "popen", _P[1])]},
    "t::meas_b": {"fixtures": [], "launches": [_launch("python", "popen", _P[1])]},
    "t::py_gone": {"fixtures": [], "launches": [_launch("python", "popen", _P[2])]},
    "t::two_gone": {"fixtures": [], "launches": [_launch("python", "popen", _P[3]), _launch("make", "system", _P[4])]},   # two launches, one test
    "t::forked": {"fixtures": [], "launches": [_launch("-", "fork", _P[5], py=False)]},
    "t::git": {"fixtures": [], "launches": [_launch("git", "popen", _P[6], py=False)]},                        # not a launch coverage could measure
    # unattributed fixture tests (4)
    "t::fx_session": {"fixtures": [_fx("session")], "launches": []},
    "t::fx_package": {"fixtures": [_fx("package")], "launches": []},
    "t::fx_both": {"fixtures": [_fx("package"), _fx("session")], "launches": []},                              # counted once
    "t::fx_mixed": {"fixtures": [_fx("function"), _fx("session")], "launches": []},
    "t::fx_module": {"fixtures": [_fx("module")], "launches": []},                                             # not counted
    "t::fx_lib": {"fixtures": [_fx("session", repo=False)], "launches": []}}}                                  # not counted


def _rich_run_files(root: Path) -> Path:
    (root / "child").mkdir(parents=True)
    spawns = [("t::meas_a", 1), ("t::meas_b", 1), ("t::py_gone", 2), ("t::two_gone", 3), ("t::two_gone", 4), ("t::forked", 5), ("t::git", 6)]
    (root / "spawns.jsonl").write_text("".join(json.dumps({"nodeid": n, "pid": _P[i], "argv0": "x", "kind": "popen"}) + "\n" for n, i in spawns))
    (root / "child" / f".coverage.h.pid{_P[1]}.aa").write_text("")       # reaches the shared pid: measured, owner ambiguous -> unattributed child 1
    (root / "child" / f".coverage.h.pid{_P[9]}.bb").write_text("")       # no spawn at all -> unattributed child 2
    return root


def test_each_sidecar_count_is_its_own_derivation_on_distinct_facts(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path, facts=RICH_FACTS, run_files=_rich_run_files(tmp_path / "files"))
    assert r.returncode == 0, r.stderr + log
    side = json.loads((o / "sidecar.json").read_text())
    facts = json.loads((o / "facts.json").read_text())
    assert facts["unattributedChildren"] == 2                                       # the two child files nobody owns
    assert side["processes"]["unattributedChildren"] == 2
    assert side["processes"]["testsLaunching"] == 5                                 # meas_a, meas_b, py_gone, two_gone, forked: not git, not a fixture test
    assert side["processes"]["testsUnmeasured"] == 3                                # py_gone, two_gone (once), forked: the two with a data file are launching but measured
    assert side["fixtures"]["unattributedTests"] == 4                               # session, package, both (once), mixed: not module scope, not a library fixture
    assert (side["processes"]["testsUnmeasured"], side["processes"]["testsLaunching"], side["processes"]["unattributedChildren"],
            side["fixtures"]["unattributedTests"]) == (3, 5, 2, 4)
    assert "launching 5, unmeasured 3, unattributed children 2, unattributed fixture tests 4" in (tmp_path / "out" / "summary.txt").read_text()
    assert "2 data file(s)" in (tmp_path / "out" / "summary.txt").read_text()


# ----------------------------------------------------------------------------- S2: the sidecar `stateCoupled` count
# (`docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` 2.2): absent facts key = unknown = no sidecar key; present = its length.
def _sc_facts(listed):
    f = json.loads(json.dumps(FACTS))
    if listed is not None:
        f["stateCoupledTests"] = listed
    return f


def test_the_sidecar_state_coupled_count_equals_the_facts_list_length(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path, facts=_sc_facts(["tests/test_a.py::launch", "tests/test_a.py::sess", "tests/test_a.py::mod"]))
    assert r.returncode == 0, r.stderr + log
    side = json.loads((o / "sidecar.json").read_text())
    facts = json.loads((o / "facts.json").read_text())
    assert side["stateCoupled"] == {"tests": 3} and len(facts["stateCoupledTests"]) == 3
    assert side["processes"]["testsLaunching"] == 2 and side["fixtures"]["unattributedTests"] == 2     # the older counts are their own derivations, untouched


def test_a_run_with_no_state_coupled_test_writes_tests_zero(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path, facts=_sc_facts([]))
    assert json.loads((o / "sidecar.json").read_text())["stateCoupled"] == {"tests": 0}


def test_facts_without_the_key_leave_the_sidecar_without_it(tmp_path):
    r, log, w, o, sp = _stub_run(tmp_path, facts=_sc_facts(None))
    side = json.loads((o / "sidecar.json").read_text())
    assert "stateCoupled" not in side and set(side) == {"repoId", "commit", "collectedAt", "tool", "measuredRoots", "processes", "fixtures"}


def test_a_crashed_run_with_no_facts_file_writes_no_state_coupled_key(tmp_path):
    out, side = _run_block(tmp_path, "llm-gateway", _raw_files(tmp_path, "llm-gateway"))
    assert "stateCoupled" not in json.loads(side.read_text())


def test_each_components_sidecar_counts_its_own_facts_not_another_components(tmp_path):
    work, out, sp = tmp_path / "work", tmp_path / "out", tmp_path / "site-packages"
    stub = STUB.replace('cp "$STUB_FACTS" "$facts"', 'for a in "$@"; do case "$a" in --ccg-component=*) comp="${a#*=}" ;; esac; done\n    cp "$STUB_FACTS_DIR/$comp.json" "$facts"')
    sp.mkdir()
    (tmp_path / "facts").mkdir()
    for name, listed in (("llm-gateway", ["tests/test_a.py::mod"]), ("model-bench", ["tests/test_a.py::mod", "tests/test_a.py::sess", "tests/test_a.py::lib", "tests/test_a.py::git"])):
        py = work / f"venv-{name}" / "bin" / "python"
        py.parent.mkdir(parents=True)
        py.write_text(stub)
        py.chmod(0o755)
        (tmp_path / "facts" / f"{name}.json").write_text(json.dumps(_sc_facts(listed)))
    env = {**os.environ, "STUB_LOG": str(tmp_path / "log"), "STUB_SP": str(sp), "STUB_RUN": str(work / "x" / "run"), "STUB_LATE": str(tmp_path / "late"),
           "STUB_FACTS_DIR": str(tmp_path / "facts"), "STUB_REPO": str(REPO), "REAL_PY": sys.executable, "PYTHON": sys.executable}
    r = subprocess.run(["bash", str(SCRIPT), "--out", str(out), "--work", str(work), "--only", "llm-gateway,model-bench"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    assert json.loads((out / "llm-gateway" / "sidecar.json").read_text())["stateCoupled"] == {"tests": 1}
    assert json.loads((out / "model-bench" / "sidecar.json").read_text())["stateCoupled"] == {"tests": 4}
