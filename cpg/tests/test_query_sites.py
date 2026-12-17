"""C-1001 P3 A3 ("Python facts"): every planted query site becomes a data fact or lands on `data:unresolved`.

`tests/golden/query_sites/*.py.txt` is an invented two-file unit (`dynamic_only.py` names no label at all);
`facts.python.jsonl` is `extract.sc`'s output on it (recorded through live Joern, stamped by `extract.sc.sha256`).
The facts go through `assemble_bundle`, then `run_packs` with the shipped `graph-clients` pack. `CCG_QSITES_LIVE=1` re-records the
facts into a temporary directory and compares (bounded local Joern; a skip is unrun).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

from ccg.packrt import run_packs
from ccg.rulepack import load_pack
from extractors.joern import run
from extractors.joern.normalize import assemble_bundle, core
from test_query_text import canonical

CPG = Path(__file__).resolve().parent.parent
GOLD = CPG / "tests" / "golden" / "query_sites"
FILES = {"store.py": "store.py.txt", "dynamic_only.py": "dynamic_only.py.txt"}
UUID = "11111111-1111-4111-8111-111111111111"

READ, WRITE, LOST = "READS", "WRITES", None
CONFIRMED, POSSIBLE = "confirmed", "possible"

# function -> {(edge, key, status)}; a key of None is the unresolved point. A function that is absent has no fact.
EXPECTED = {
    "report": {(READ, "label:Widget", CONFIRMED)},                                  # through run_text, which is not listed
    "ask": {(READ, LOST, POSSIBLE), (WRITE, LOST, POSSIBLE)},                       # run_text given a runtime string
    "orphan": {(READ, LOST, POSSIBLE), (WRITE, LOST, POSSIBLE)},                    # a helper nobody calls keeps its own site
    "pick": {(READ, "label:Pinion", CONFIRMED)},                                    # one helper, two query calls
    "limited": {(READ, LOST, POSSIBLE), (WRITE, LOST, POSSIBLE)},                   # a helper that appends text is not a pass-through
    "by_keyword": {(READ, LOST, POSSIBLE), (WRITE, LOST, POSSIBLE)},                # the text passed by keyword is not followed
    "Repo.make": {(WRITE, "label:Gadget", CONFIRMED), (WRITE, "label:Widget", CONFIRMED), (WRITE, "rel:FITS", CONFIRMED)},
    "Repo.literal": {(READ, "label:Anvil", CONFIRMED)},
    "Repo.read_only": {(READ, "label:Bellows", CONFIRMED)},
    "Repo.keyword": {(READ, "label:Crank", CONFIRMED), (WRITE, "label:Crank", CONFIRMED)},
    "Repo.labelled": {(READ, LOST, POSSIBLE)},                                      # an interpolated label, under a known verb
    "Repo.formatted": {(READ, LOST, POSSIBLE), (WRITE, LOST, POSSIBLE)},            # a local built from a parameter is not a pass-through
    "migrate": {(READ, LOST, POSSIBLE), (WRITE, LOST, POSSIBLE)},
    "inspect": {(READ, LOST, POSSIBLE)},                                            # ro_query reads
    "resolve_later": {(READ, LOST, POSSIBLE), (WRITE, LOST, POSSIBLE)},
}


def stage_into(dest: Path) -> Path:
    for rel, name in FILES.items():
        (dest / rel).write_text((GOLD / name).read_text(encoding="utf-8"), encoding="utf-8")
    return dest


@pytest.fixture(scope="module")
def facts(tmp_path_factory):
    stage = stage_into(tmp_path_factory.mktemp("qsites"))
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "f"]):
        subprocess.run(["git", "-C", str(stage), *args], check=True, env=env)
    head = subprocess.check_output(["git", "-C", str(stage), "rev-parse", "HEAD"], text=True, env=env).strip()
    records, _ = assemble_bundle.assemble(lang="python", unit_root=".", repo_id="r", facts=core.load_facts(GOLD / "facts.python.jsonl"),
                                          stage=stage, astgen_dir=None, repo=stage, commit=head, audit_ids=[UUID],
                                          extract_script=run.EXTRACT_SC)
    return run_packs([records], [load_pack(CPG / "packs" / "graph-clients" / "pack.yaml")])


def by_function(facts) -> dict[str, set]:
    out: dict[str, set] = {}
    for f in facts.accesses:
        out.setdefault(f["qname"].split("::")[-1], set()).add((f["edge"], f["key"], f["status"]))
    return out


@pytest.mark.parametrize("function", sorted(EXPECTED))
def test_a_planted_query_site_is_an_edge_or_unresolved(facts, function):
    assert by_function(facts).get(function) == EXPECTED[function]


def test_no_other_function_has_a_fact(facts):
    """The pass-through helpers (`run_text`, `either`, `limited`, `Repo._run`) and the non-query literal have none."""
    assert set(by_function(facts)) == set(EXPECTED)


def test_the_recorded_facts_were_produced_by_the_current_extract_script():
    stamp = (GOLD / "extract.sc.sha256").read_text(encoding="utf-8").strip()
    assert stamp == hashlib.sha256(run.EXTRACT_SC.read_bytes()).hexdigest(), \
        "extract.sc changed since facts.python.jsonl was recorded: re-record it (CCG_QSITES_LIVE=1) and re-stamp"


def record(tmp_path: Path) -> list[str]:
    home = Path(os.environ.get("JOERN_HOME") or Path.home() / "joern" / "joern-cli")
    env = {**os.environ, "JAVA_OPTS": "-Xmx1500m"}
    (tmp_path / "src").mkdir()
    stage_into(tmp_path / "src")
    for argv in ([home / "joern-parse", tmp_path / "src", "--language", "pythonsrc", "-o", tmp_path / "p.cpg.bin"],
                 [home / "joern", "--script", run.EXTRACT_SC, "--param", f"cpgFile={tmp_path / 'p.cpg.bin'}",
                  "--param", f"out={tmp_path / 'facts.jsonl'}", "--param", "lang=python"]):
        subprocess.run(["timeout", "-s", "KILL", "200", *map(str, argv)], check=True, env=env, cwd=tmp_path, capture_output=True)
    return canonical(tmp_path / "facts.jsonl")


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CCG_QSITES_LIVE") != "1", reason="UNRUN: set CCG_QSITES_LIVE=1 (bounded local Joern, one JVM)")
def test_the_recorded_facts_are_what_the_shipped_script_writes_now(tmp_path):
    assert record(tmp_path) == canonical(GOLD / "facts.python.jsonl")
