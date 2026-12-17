"""C-1001 P3 A1 ("query text"): class constants, `.format` and concatenation reach the bundle as readable text.

`tests/golden/query_text/*.py.txt` is an invented two-file unit; each query call carries a `# <shape>` comment. `facts.python.jsonl`
is `extract.sc`'s output on it (recorded through live Joern 4.0.579, stamped by `extract.sc.sha256`), and `expected.json` gives, by
shape, the text a reader gets (`Corpus.arg_alternatives`), written by hand from the source; `?` stands for a hole.
`CCG_QTEXT_LIVE=1` re-records the facts into a temporary directory and compares (bounded local Joern; a skip is unrun).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from ccg.packrt.extract import Corpus
from ccg.packrt.httpkey import UNKNOWN, UNKNOWN_VALUE
from extractors.joern import run
from extractors.joern.normalize import assemble_bundle, core

CPG = Path(__file__).resolve().parent.parent
GOLD = CPG / "tests" / "golden" / "query_text"
EXPECTED = json.loads((GOLD / "expected.json").read_text(encoding="utf-8"))
FILES = {"pkg/consts.py": "consts.py.txt", "store.py": "store.py.txt"}
UUID = "11111111-1111-4111-8111-111111111111"


def stage_into(dest: Path) -> Path:
    for rel, name in FILES.items():
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_text((GOLD / name).read_text(encoding="utf-8"), encoding="utf-8")
    return dest


def shapes_of_source() -> dict[str, int]:
    """shape -> the line of the call's first line in `store.py` (the comment sits on it)."""
    out = {}
    for n, line in enumerate((GOLD / "store.py.txt").read_text(encoding="utf-8").splitlines(), 1):
        m = re.search(r"# ([a-z]+(?:-[a-z]+)*)$", line)
        if m and ".query" in line.replace("ro_query", ".query"):
            assert m.group(1) not in out
            out[m.group(1)] = n
    return out


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    stage = stage_into(tmp_path_factory.mktemp("qtext"))
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "f"]):
        subprocess.run(["git", "-C", str(stage), *args], check=True, env=env)
    head = subprocess.check_output(["git", "-C", str(stage), "rev-parse", "HEAD"], text=True, env=env).strip()
    records, _ = assemble_bundle.assemble(lang="python", unit_root=".", repo_id="r", facts=core.load_facts(GOLD / "facts.python.jsonl"),
                                          stage=stage, astgen_dir=None, repo=stage, commit=head, audit_ids=[UUID],
                                          extract_script=run.EXTRACT_SC)
    return Corpus([records])


def read(corpus: Corpus, line: int) -> list[str]:
    hits = [c for c in corpus.callsites.values() if c["calleeName"] in ("query", "ro_query") and c["line"] == line]
    assert len(hits) == 1
    alts = corpus.arg_alternatives(hits[0], "a0") or corpus.arg_alternatives(hits[0], "kw.query") or []
    return [a.replace(UNKNOWN, "?").replace(UNKNOWN_VALUE, "?") for a in alts]


def test_every_call_of_the_fixture_has_an_expectation():
    assert set(shapes_of_source()) == set(EXPECTED) and len(EXPECTED) == 30


@pytest.mark.parametrize("shape", sorted(EXPECTED))
def test_a_query_call_gives_its_text(corpus, shape):
    want = EXPECTED[shape]
    got = read(corpus, shapes_of_source()[shape])
    if want is None:       # nothing readable: no value, or only a hole
        assert set(got) <= {"?"}
    else:
        assert got == [want]


def test_the_recorded_facts_were_produced_by_the_current_extract_script():
    stamp = (GOLD / "extract.sc.sha256").read_text(encoding="utf-8").strip()
    assert stamp == hashlib.sha256(run.EXTRACT_SC.read_bytes()).hexdigest(), \
        "extract.sc changed since facts.python.jsonl was recorded: re-record it (CCG_QTEXT_LIVE=1) and re-stamp"


def record(tmp_path: Path) -> list[str]:
    """Run the shipped `extract.sc` on the fixture through a bounded local Joern; the facts but the `stats` record, sorted."""
    home = Path(os.environ.get("JOERN_HOME") or Path.home() / "joern" / "joern-cli")
    env = {**os.environ, "JAVA_OPTS": "-Xmx1500m"}
    stage_into(tmp_path / "src")
    for argv in ([home / "joern-parse", tmp_path / "src", "--language", "pythonsrc", "-o", tmp_path / "p.cpg.bin"],
                 [home / "joern", "--script", run.EXTRACT_SC, "--param", f"cpgFile={tmp_path / 'p.cpg.bin'}",
                  "--param", f"out={tmp_path / 'facts.jsonl'}", "--param", "lang=python"]):
        subprocess.run(["timeout", "-s", "KILL", "200", *map(str, argv)], check=True, env=env, cwd=tmp_path, capture_output=True)
    return canonical(tmp_path / "facts.jsonl")


def canonical(path: Path) -> list[str]:
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return sorted(json.dumps(r, sort_keys=True) for r in rows if r["k"] != "stats")


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CCG_QTEXT_LIVE") != "1", reason="UNRUN: set CCG_QTEXT_LIVE=1 (bounded local Joern, one JVM)")
def test_the_recorded_facts_are_what_the_shipped_script_writes_now(tmp_path):
    assert record(tmp_path) == canonical(GOLD / "facts.python.jsonl")
