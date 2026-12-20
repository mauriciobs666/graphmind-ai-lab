"""Attribution and post-processing for out-of-process and shared-fixture coverage (C-1001 P3 D-9 U2a, plan 2.2 and 2.3).

Pure rules first (:func:`attribute`, :func:`expand_fixture_contexts`, :func:`python_capable`); :func:`postprocess` joins the
run directory written by ``ccg_cov_plugin`` and ``ccg_child_hook`` to a ``coverage json --show-contexts`` document and to the facts record
(``cpg/eval/ac14_recall/facts.py``). Child data files are read with ``coverage`` (lazily: the pure rules need nothing installed).
CLI: ``python ccg_childcov.py postprocess --run-dir D --raw RAW.json --out OUT.json [--facts F]``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys

SHELLS = {"bash", "sh", "dash", "zsh", "env", "make"}
FIXTURE_PREFIX = "fixture::"
EXPANDED_SCOPES = ("class", "module")


def python_capable(argv0: str) -> bool:
    """A launch whose child could run measured Python: ``python*``, a shell, or a ``.py``/``.sh`` path (other binaries are not)."""
    base = os.path.basename(argv0)
    return base.startswith("python") or base in SHELLS or base.endswith((".py", ".sh"))


def child_rcfile(run_dir: str, source: str, omit: list[str]) -> str:
    """The child coverage config: separate from the main run's (no combine into pytest-cov's file); ``patch = _exit`` is what makes a
    launcher that ends with ``os._exit`` write its data."""
    omit_text = "\n".join(f"    {o}" for o in omit)
    return ("[run]\nparallel = True\nsigterm = True\npatch = _exit\n"
            f"data_file = {run_dir}/child/.coverage\nsource =\n    {source}\nomit =\n{omit_text}\n")


def hook_config(run_dir: str) -> str:
    return json.dumps({"run_dir": run_dir})


def install_hook(site_packages: str, run_dir: str, source: str, omit: list[str], active: bool = True) -> None:
    """Hook module, ``.pth``, config and child rcfile into a venv's site-packages and the run dir; ``active=False`` is ``--children off``."""
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy(os.path.join(here, "ccg_child_hook.py"), os.path.join(site_packages, "_ccg_child_hook.py"))
    with open(os.path.join(site_packages, "_ccg_child_hook.json"), "w", encoding="utf-8") as fh:
        fh.write(hook_config(run_dir))
    with open(os.path.join(site_packages, "ccg_child.pth"), "w", encoding="utf-8") as fh:
        fh.write("import _ccg_child_hook; _ccg_child_hook.start()\n")
    os.makedirs(os.path.join(run_dir, "child"), exist_ok=True)
    with open(os.path.join(run_dir, "child.coveragerc"), "w", encoding="utf-8") as fh:
        fh.write(child_rcfile(run_dir, source, omit))
    if active:
        open(os.path.join(run_dir, "child-active"), "w").close()


def deactivate(run_dir: str) -> None:
    """Remove the flag file once pytest has exited: every later use of the venv's Python (``coverage json``, post-processing) would
    otherwise start child coverage and write into the child directory."""
    try:
        os.remove(os.path.join(run_dir, "child-active"))
    except FileNotFoundError:
        pass


def attribute(spawns: list[dict], procs: dict[int, dict], child_pids: list[int]) -> dict[int, str | None]:
    """child pid -> the owner (a test node id or a fixture key) of the nearest spawned pid among the child itself and its ancestors.

    ``None`` when no ancestor was spawned by a test, or when that spawned pid was recorded under two different owners (pid reuse)."""
    owners: dict[int, set[str]] = {}
    for s in spawns:
        if s.get("pid") is not None:
            owners.setdefault(s["pid"], set()).add(s["nodeid"])
    out: dict[int, str | None] = {}
    for pid in child_pids:
        chain = [pid] + list(procs.get(pid, {}).get("ancestors", []))
        hit = next((p for p in chain if p in owners), None)
        out[pid] = None if hit is None or len(owners[hit]) != 1 else next(iter(owners[hit]))
    return out


def _spawn_of(pid: int, procs: dict[int, dict], spawned: set[int]) -> int | None:
    chain = [pid] + list(procs.get(pid, {}).get("ancestors", []))
    return next((p for p in chain if p in spawned), None)


def expand_fixture_contexts(doc: dict, fixtures: dict[str, dict]) -> dict[str, int]:
    """Replace every ``fixture::<name>#<n>|setup`` context by its dependents' ``<nodeid>|run`` (class and module scopes). Package and
    session fixtures, and unknown keys, are dropped (never left for the importer to misread as a test) and counted."""
    stats = {"expanded": 0, "unattributed": 0}
    for entry in doc["files"].values():
        for line, ctxs in list(entry.get("contexts", {}).items()):
            out: set[str] = set()
            for c in ctxs:
                if not c.startswith(FIXTURE_PREFIX):
                    out.add(c)
                    continue
                fx = fixtures.get(c.split("|", 1)[0])
                if fx is not None and fx["scope"] in EXPANDED_SCOPES:
                    out.update(f"{n}|run" for n in fx["dependents"])
                    stats["expanded"] += 1
                else:
                    stats["unattributed"] += 1
            entry["contexts"][line] = sorted(out)
    return stats


def _dependents(owner: str | None, fixtures: dict[str, dict]) -> list[str]:
    if owner is None:
        return []
    if not owner.startswith(FIXTURE_PREFIX):
        return [owner]
    fx = fixtures.get(owner)
    return list(fx["dependents"]) if fx is not None and fx["scope"] in EXPANDED_SCOPES else []


def _jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def read_child_lines(path: str) -> dict[str, list[int]]:
    import coverage
    data = coverage.CoverageData(basename=path)
    data.read()
    return {f: sorted(data.lines(f) or []) for f in data.measured_files()}


def _child_files(run_dir: str) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "child", ".coverage.*"))):
        m = re.search(r"\.pid(\d+)\.", os.path.basename(p))
        if m:
            out.setdefault(int(m.group(1)), []).append(p)
    return out


def _key(doc: dict, path: str, base: str) -> str:
    """The key of ``path`` in the report: coverage's JSON uses paths relative to the working directory when it can."""
    rel = os.path.relpath(path, base) if os.path.isabs(path) and path.startswith(base.rstrip(os.sep) + os.sep) else path
    return next((c for c in (path, rel) if c in doc["files"]), rel)


def _add_lines(doc: dict, path: str, lines: list[int], context: str) -> None:
    lines = [ln for ln in lines if ln > 0]
    if not lines:
        return
    entry = doc["files"].setdefault(path, {"executed_lines": [], "missing_lines": [], "contexts": {}})
    executed = set(entry.get("executed_lines", []))
    for ln in lines:
        executed.add(ln)
        ctxs = entry.setdefault("contexts", {}).setdefault(str(ln), [])
        if context not in ctxs:
            ctxs.append(context)
            ctxs.sort()
    entry["executed_lines"] = sorted(executed)
    if "missing_lines" in entry:
        entry["missing_lines"] = [m for m in entry["missing_lines"] if m not in executed]


def postprocess(doc: dict, run_dir: str, facts: dict | None = None, read_lines=read_child_lines, base: str | None = None) -> dict:
    """Merge child data and fixture contexts into ``doc`` (in place) and complete ``facts`` (in place). Returns the counts."""
    base = os.getcwd() if base is None else base
    fixtures = {}
    fx_path = os.path.join(run_dir, "fixture-deps.json")
    if os.path.exists(fx_path):
        with open(fx_path, encoding="utf-8") as fh:
            fixtures = json.load(fh)
    spawns = _jsonl(os.path.join(run_dir, "spawns.jsonl"))
    procs = {}
    for p in glob.glob(os.path.join(run_dir, "proc", "*")):
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        procs[rec["pid"]] = rec
    files = _child_files(run_dir)
    owners = attribute(spawns, procs, sorted(files))
    spawned = {s["pid"] for s in spawns if s.get("pid") is not None}
    unattributed = 0
    reached: dict[int, bool] = {}       # spawned pid -> a data file resolves to it
    for pid in sorted(files):
        owner = owners[pid]
        targets = _dependents(owner, fixtures)
        sp = _spawn_of(pid, procs, spawned)
        if sp is not None:
            reached[sp] = True
        if not targets:
            unattributed += len(files[pid])
            continue
        for path in files[pid]:
            for f, lines in read_lines(path).items():
                for t in targets:
                    _add_lines(doc, _key(doc, f, base), lines, f"{t}|run")
    stats = expand_fixture_contexts(doc, fixtures)
    counts = {"unattributedChildren": unattributed, "unattributedFixtureContexts": stats["unattributed"]}
    if facts is not None:
        _complete_facts(facts, spawns, owners, reached, unattributed)
    return counts


def _complete_facts(facts: dict, spawns: list[dict], owners: dict[int, str | None], reached: dict[int, bool], unattributed: int) -> None:
    by_pid: dict[int, set[str]] = {}
    for s in spawns:
        if s.get("pid") is not None:
            by_pid.setdefault(s["pid"], set()).add(s["nodeid"])
    for rec in facts["tests"].values():
        for ln in rec["launches"]:
            pid = ln.get("pid")
            ln["dataFile"] = bool(pid is not None and reached.get(pid, False))
            ln["attributed"] = bool(ln["dataFile"] and len(by_pid.get(pid, ())) == 1)
    facts["unattributedChildren"] = unattributed
    facts["unmeasuredTests"] = sorted(unmeasured(facts["tests"]))


def unmeasured(tests: dict) -> set[str]:
    """Tests with a launch that wrote no data file (Python-capable, ``fork`` or ``system``), a repository-defined package/session fixture, or the state-coupled flag."""
    out = set()
    for nid, rec in tests.items():
        pu = any((ln["pythonCapable"] or ln["kind"] in ("fork", "system")) and ln.get("dataFile") is False for ln in rec["launches"])
        fs = any(f["repoDefined"] and f["scope"] in ("package", "session") for f in rec["fixtures"])
        if pu or fs or rec.get("stateCoupled") is True:
            out.add(nid)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ccg_childcov")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("postprocess")
    pp.add_argument("--run-dir", required=True)
    pp.add_argument("--raw", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--facts")
    pp.add_argument("--base", default=None, help="directory the report's relative paths are relative to (default: the working directory)")
    a = ap.parse_args(argv)
    with open(a.raw, encoding="utf-8") as fh:
        doc = json.load(fh)
    facts = None
    if a.facts:
        with open(a.facts, encoding="utf-8") as fh:
            facts = json.load(fh)
    counts = postprocess(doc, a.run_dir, facts, base=a.base)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    if facts is not None:
        with open(a.facts, "w", encoding="utf-8") as fh:
            json.dump(facts, fh, sort_keys=True, indent=1)
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
