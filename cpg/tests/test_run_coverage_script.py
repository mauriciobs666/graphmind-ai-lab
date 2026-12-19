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
