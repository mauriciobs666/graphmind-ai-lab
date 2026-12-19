"""Child-process coverage hook (C-1001 P3 D-9 U2a, plan 2.3 "Children").

Installed by ``run_coverage.sh`` into the throwaway venv only, with ``ccg_child.pth`` (``import _ccg_child_hook; _ccg_child_hook.start()``) and
``_ccg_child_hook.json`` beside it (``{"run_dir": ...}``, because a test may launch the child with a scrubbed environment). Standalone, stdlib only. The installed copy is
named ``_ccg_child_hook`` so a ``PYTHONPATH`` that holds this directory (an unscrubbed child inherits it) cannot shadow it with a copy that has no config.
"""
from __future__ import annotations

import json
import os
import sys

FLAG = "child-active"
RCFILE = "child.coveragerc"


def _ancestors(pid: int) -> list[int]:
    out: list[int] = []
    while len(out) < 64:
        try:
            with open(f"/proc/{pid}/stat", encoding="ascii") as fh:
                pid = int(fh.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
        if pid <= 0:
            break
        out.append(pid)
    return out


def _start_coverage() -> None:
    import coverage
    coverage.process_startup()


def start(run_dir: str | None = None, environ=None, pid: int | None = None, starter=_start_coverage) -> bool:
    """Start child coverage when this process is a measurable child; the guards, in order, are the plan's."""
    env = os.environ if environ is None else environ
    if run_dir is None:
        try:
            with open(os.path.splitext(os.path.abspath(__file__))[0] + ".json", encoding="utf-8") as fh:
                run_dir = json.load(fh)["run_dir"]
        except FileNotFoundError:
            return False
    if not os.path.exists(os.path.join(run_dir, FLAG)):
        return False
    pid = os.getpid() if pid is None else pid
    if str(pid) == env.get("CCG_COV_MAIN"):            # the pytest process is measured by pytest-cov
        return False
    if env.get("COV_CORE_SOURCE") or env.get("COVERAGE_PROCESS_START"):   # an inherited hook already measures this child
        return False
    env.setdefault("COVERAGE_PROCESS_START", os.path.join(run_dir, RCFILE))
    # An inherited COVERAGE_FILE (the run sets one for pytest-cov) beats the rcfile's data_file and would land this child's data
    # in the main run's directory, where pytest-cov combines it; the child's file goes under the child directory only.
    env["COVERAGE_FILE"] = os.path.join(run_dir, "child", ".coverage")
    os.makedirs(os.path.join(run_dir, "proc"), exist_ok=True)
    argv0 = (getattr(sys, "orig_argv", None) or [""])[0]
    rec = {"pid": pid, "ppid": (_ancestors(pid) or [0])[0], "ancestors": _ancestors(pid), "argv0": argv0}
    with open(os.path.join(run_dir, "proc", str(pid)), "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    starter()
    return True
