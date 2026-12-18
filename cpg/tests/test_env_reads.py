"""C-1001 P3 A4a (env): a Python `os.environ` / `os.getenv` read is `READS` `env:<NAME>`; one that stays unreadable is on
`env:unresolved` (docs/plans/connected-code-graph-p3.md §3.1 "Env values").

`tests/golden/env_reads/settings.py.txt` is invented; `facts.python.jsonl` is `extract.sc`'s output on it (recorded through live
Joern, stamped by `extract.sc.sha256`). The facts go through `assemble_bundle`, then `run_packs` with the shipped `python-env`
pack. `CCG_ENVREADS_LIVE=1` runs the current script on the fixture and compares (bounded local Joern; a skip is unrun).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from ccg.packrt import run_packs
from ccg.refresh import DEFAULT_PACKS
from ccg.rulepack import load_pack
from extractors.joern import run
from extractors.joern.normalize import assemble_bundle, core

CPG = Path(__file__).resolve().parent.parent
GOLD = CPG / "tests" / "golden" / "env_reads"
UUID = "11111111-1111-4111-8111-111111111111"
CONFIRMED, POSSIBLE = "confirmed", "possible"
LOST = None                                             # the `env:unresolved` point


def names(*ns: str) -> set:
    return {("READS", f"env:ORCHARD_{n}", CONFIRMED) for n in ns}


UNREADABLE = {("READS", LOST, POSSIBLE)}
# function -> {(edge, key, status)}; a function that is absent has no fact (the helpers `_env_int` and `_env_sub` are absent)
EXPECTED = {
    "<module>": names("TOP"),
    "lifted": names("X"),
    "lifted_sub": names("SUB"),
    "subscript": names("Y"),
    "constant_name": names("CONST"),
    "unreadable": UNREADABLE,
    "built": UNREADABLE,
    "bare": names("A", "B", "C"),
    "mapping": names("D", "E"),
    "taking": names("F", "G"),
    "keyword": names("H"),
    "renamed": names("I", "J", "K"),
    "augmented": names("AUG"),
    "guarded": names("IF", "COMP"),
    "defaulted": names("DFL"),
    "constant_sub": names("CONST"),
    "prefixed_get": UNREADABLE,                         # a name built from a parameter: the caller's text is not the name
    "prefixed_sub": UNREADABLE,
    "reassigned": UNREADABLE,
    "joined": UNREADABLE,
    "spliced": UNREADABLE,
    "grown": UNREADABLE,
    "relaying": names("RELAY"),                         # a plain copy of the parameter is still the caller's text
}


def stage_into(dest: Path) -> Path:
    (dest / "settings.py").write_text((GOLD / "settings.py.txt").read_text(encoding="utf-8"), encoding="utf-8")
    return dest


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    stage = stage_into(tmp_path_factory.mktemp("envreads"))
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "f"]):
        subprocess.run(["git", "-C", str(stage), *args], check=True, env=env)
    head = subprocess.check_output(["git", "-C", str(stage), "rev-parse", "HEAD"], text=True, env=env).strip()
    records, report = assemble_bundle.assemble(lang="python", unit_root=".", repo_id="r", facts=core.load_facts(GOLD / "facts.python.jsonl"),
                                          stage=stage, astgen_dir=None, repo=stage, commit=head, audit_ids=[UUID],
                                          extract_script=run.EXTRACT_SC)
    return records, run_packs([records], [load_pack(CPG / "packs" / "python-env" / "pack.yaml")]), report


def by_function(facts) -> dict[str, set]:
    out: dict[str, set] = {}
    for f in facts.accesses:
        out.setdefault(f["qname"].split("::")[-1], set()).add((f["edge"], f["key"], f["status"]))
    return out


def test_every_function_that_reads_an_environment_name_is_listed_and_no_other(built):
    assert set(by_function(built[1])) == set(EXPECTED)


@pytest.mark.parametrize("function", sorted(EXPECTED))
def test_a_planted_environment_read_gives_its_name_or_the_unresolved_point(built, function):
    assert by_function(built[1]).get(function) == EXPECTED[function]


def test_every_env_fact_is_of_the_env_var_kind_and_carries_no_value(built):
    accesses = built[1].accesses
    assert accesses and {f["kind"] for f in accesses} == {"env_var"}
    assert "quiet-value" not in json.dumps(accesses)


def test_a_subscript_read_is_a_call_site_at_the_mapping_it_reads(built):
    records = built[0]
    lines = (GOLD / "settings.py.txt").read_text(encoding="utf-8").splitlines()
    subs = [r for r in records if r["type"] == "callsite" and r["calleeName"] == "__getitem__"]
    assert len(subs) == 14 and {r.get("externalTarget") for r in subs} == {"os.py:<module>.environ.__getitem__"}
    # the position an indexer's references are merged on is the mapping's name, not the start of the whole expression
    positions = [built[2]["callsitePositions"][r["id"]] for r in subs]
    assert all(lines[line - 1][col:].startswith(("environ[", "env_map[", "held[")) for _, line, col, _ in positions)


def test_the_env_pack_is_one_a_refresh_runs():
    assert "python-env" in DEFAULT_PACKS


def test_the_recorded_facts_were_produced_by_the_current_extract_script():
    stamp = (GOLD / "extract.sc.sha256").read_text(encoding="utf-8").strip()
    assert stamp == hashlib.sha256(run.EXTRACT_SC.read_bytes()).hexdigest(), \
        "extract.sc changed since facts.python.jsonl was recorded: re-record it and re-stamp"


@pytest.mark.skipif(os.environ.get("CCG_ENVREADS_LIVE") != "1", reason="UNRUN: set CCG_ENVREADS_LIVE=1 (bounded local Joern, one JVM)")
def test_the_recorded_facts_are_what_the_shipped_script_writes_now(tmp_path):
    (tmp_path / "src").mkdir()
    stage_into(tmp_path / "src")
    joern_env = CPG.parent / "skills" / "joern-cpg" / "scripts" / "joern-env.sh"
    script = (f". {joern_env} && cd {tmp_path} && timeout -s KILL 200 joern-parse src --language pythonsrc -o p.cpg.bin >parse.log 2>&1 && "
              f"timeout -s KILL 200 joern --script {run.EXTRACT_SC} --param cpgFile=p.cpg.bin --param out=facts.jsonl --param lang=python >ex.log 2>&1")
    subprocess.run(["bash", "-c", script], check=True, env={**os.environ, "JAVA_OPTS": "-Xmx1500m"})
    key = lambda p: sorted(json.dumps(x, sort_keys=True) for x in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if x["k"] != "stats")
    assert key(tmp_path / "facts.jsonl") == key(GOLD / "facts.python.jsonl")
