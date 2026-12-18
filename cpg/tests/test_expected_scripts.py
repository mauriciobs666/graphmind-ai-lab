"""C-1001 P3 A4a's expected scripts (``docs/plans/connected-code-graph-p3.md`` §4.1): every shell script of this repository that
names a query command has a query site with a fact, or an entry in ``data/query_script_exceptions.yaml``."""
from __future__ import annotations

import subprocess

import pytest
import yaml

from ccg import ids
from ccg.manifest import load_manifest
from ccg.packrt import run_packs
from ccg.refresh import DEFAULT_MANIFEST, DEFAULT_PACKS
from ccg.rulepack import load_pack
from ccg.units import _excluder
from extractors.shell import extract_shell
from packrt_helpers import CPG

REPO_ROOT = CPG.parent
EXCEPTIONS = CPG / "tests" / "data" / "query_script_exceptions.yaml"
PATTERN = r"GRAPH\.(RO_)?(QUERY|PROFILE)|\.(ro_)?query\("


def expected_scripts() -> list[str]:
    listed = subprocess.run(["git", "-C", str(REPO_ROOT), "grep", "-lE", PATTERN, "--", "*.sh"],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    (repo,) = load_manifest(DEFAULT_MANIFEST).repos
    excluded = _excluder(repo)
    return sorted(f for f in listed if not excluded(f))


@pytest.fixture(scope="module")
def with_a_site() -> set[str]:
    assert "graph-clients-shell" in DEFAULT_PACKS
    recs = extract_shell(REPO_ROOT, expected_scripts(), repo_id="r", unit_id=ids.unit_id("r", ".", "shell"), warnings=[])
    packs = [load_pack(CPG / "packs" / n / "pack.yaml") for n in DEFAULT_PACKS]
    return {f["path"] for f in run_packs([recs], packs).accesses if f["edge"] in ("READS", "WRITES", "DEFINES")}


def exceptions() -> dict[str, str]:
    return {e["file"]: e["why"] for e in yaml.safe_load(EXCEPTIONS.read_text(encoding="utf-8"))["exceptions"]}


def test_the_list_is_built_scope():
    scripts = expected_scripts()
    assert any(f.startswith("falkor-chat/docs/") for f in scripts), "scripts under a component's docs/ are built"
    assert not [f for f in scripts if f.startswith(("cpg/", "deprecated/"))]
    assert len(scripts) >= 20


def test_every_expected_script_has_a_query_site_or_an_exception(with_a_site):
    assert sorted(set(expected_scripts()) - with_a_site - set(exceptions())) == []


def test_an_exception_is_a_listed_script_with_no_site_and_a_reason(with_a_site):
    listed = exceptions()
    assert sorted(set(listed) - set(expected_scripts())) == []
    assert sorted(set(listed) & with_a_site) == []
    assert [f for f, why in listed.items() if not why.startswith(("comment or string only:", "names no label, type or table:"))] == []
