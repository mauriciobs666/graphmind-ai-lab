"""P3 C2a — TypeScript tests are in the bundle under their real paths (`extractors/joern/run.py`).

``jssrc2cpg`` ignores test files and test directories by path, so ``extract_unit`` renames them in the stage for the
Joern steps and maps the names back in the raw facts and astgen's output. The stand-in runner here is a function in place
of ``run._run`` that records what a frontend would see and writes outputs carrying the names it saw.
``CCG_TSTESTS_LIVE=1`` runs the real offline runner and the normalizer (bounded local Joern; a skip is unrun).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path

import pytest

from ccg import atrest, bundle, ids
from ccg import units as un
from ccg.units import Unit
from extractors.joern import run
from extractors.joern.normalize import assemble_bundle
from tests.test_joern_run import make_repo, manifest_of

#: ``AstGenRunner``'s path ignores for the files below (jssrc2cpg 4.0.579), copied by hand from its string constants.
FRONTEND_IGNORES = [re.compile(p) for p in (
    r".*(conf|test|spec|[.-]min|\.d)\.(js|jsx|cjs|mjs|xsjs|xsjslib|ts|tsx)$", r".*(test|tests|e2e|e2e-beta|cypress)/.*",
    r".*[.-](spec|mock|e2e|test)\.js$")]

TESTS = ["src/a.test.ts", "src/b.spec.tsx", "src/__tests__/c.ts", "src/__tests__/deep/d.js", "e2e/e.ts", "test/f.ts",
         "tests/unit/g.ts", "cypress/h.cy.ts", "src/i.test.js"]
PROD = ["src/a.ts", "src/view.tsx", "src/e2ex/j.ts"]
SOURCE = "export function f(x: number) { return x }\n"
FILES = {"package.json": "{}\n", "tests/unit/data.json": "{}\n", **{p: SOURCE for p in TESTS + PROD}}
SUFFIXES = (".ts", ".tsx", ".js")


def listing(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


class Frontend:
    def __init__(self, fail: str = ""):
        self.fail, self.seen = fail, {}

    def __call__(self, argv, timeout, kill_grace=0.0):
        source, out = Path(argv[argv.index("--source") + 1]), Path(argv[argv.index("--output") + 1])
        aid = str(uuid.uuid4())
        script = Path(argv[argv.index("--script-file") + 1]).name if "--script-file" in argv else ""
        kind = {"": "parse", run.CONTENT_CHECK_SC.name: "check", "astgen.sc": "astgen", "extract.sc": "extract"}[script]
        self.seen[kind] = [p for p in listing(source) if p.endswith(SUFFIXES)]
        if kind == self.fail:
            return run.Completed(3, b"", b"")
        stdout = b""
        if kind == "parse":
            (out / f"{aid}.cpg.bin").write_bytes(b"cpg")
        elif kind == "check":
            name = next(a for a in argv if a.startswith("cpgFiles=")).rsplit("/", 1)[-1]
            stdout = f"CONTENT /out/{name}=ok\n".encode()
        elif kind == "astgen":
            for p in self.seen[kind]:
                target = out / f"{aid}.astgen" / f"{p}.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{}")
        else:
            lines = [{"k": "f", "name": p} for p in self.seen[kind]]
            lines += [{"k": "m", "file": p, "full": f"{p}::program:f", "rt": p.rsplit(".", 1)[0]} for p in self.seen[kind]]
            (out / f"{aid}.facts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
        return run.Completed(0, stdout, b"")


@pytest.fixture
def area(tmp_path) -> Path:
    a = tmp_path / "area"
    a.mkdir(mode=0o700)
    return a


def extract(tmp_path, area, monkeypatch, files=FILES, language="javascript", frontend=None):
    repo, sha = make_repo(tmp_path / "repo", files)
    frontend = frontend or Frontend()
    monkeypatch.setattr(run, "_run", frontend)
    unit = Unit("u", "r", ".", language)
    return frontend, lambda: run.extract_unit(repo, unit, [unit], sha, area / "w", area=area)


@pytest.mark.parametrize("path, expected", [
    *[(p, True) for p in TESTS], *[(p, False) for p in PROD],
    ("src/a.test.mts", True), ("tests/a.cts", True), ("tests/types.d.ts", False), ("src/a.test.d.ts", False),
    ("tests/data.json", False), ("src/test.ts", False), ("tests.ts", False), ("src/testing/a.ts", False)])
def test_which_files_are_test_sources(path, expected):
    *dirs, base = path.split("/")
    assert run.is_test_source(dirs, base) is expected


def test_the_frontend_sees_no_name_it_ignores(tmp_path, area, monkeypatch):
    frontend, go = extract(tmp_path, area, monkeypatch)
    go()
    assert any(r.match(p) for r in FRONTEND_IGNORES for p in TESTS)                  # the patterns do bite the real names
    for kind in ("parse", "check", "astgen", "extract"):
        seen = frontend.seen[kind]
        assert len(seen) == len(TESTS) + len(PROD)
        assert [p for p in seen if any(r.match(p) for r in FRONTEND_IGNORES)] == []
        assert set(PROD) <= set(seen)                                                # production names are untouched


def test_the_outputs_and_the_stage_carry_the_real_names(tmp_path, area, monkeypatch):
    _, go = extract(tmp_path, area, monkeypatch)
    rf = go()
    facts = [json.loads(l) for l in rf.facts.read_text().splitlines()]
    assert sorted(r["name"] for r in facts if r["k"] == "f") == sorted(TESTS + PROD)
    for r in (r for r in facts if r["k"] == "m"):
        assert r["full"] == f"{r['file']}::program:f" and r["rt"] == r["file"].rsplit(".", 1)[0]
    assert listing(rf.astgen_dir) == sorted(f"{p}.json" for p in TESTS + PROD)
    assert listing(rf.stage) == sorted(FILES)
    assert not [p for p in rf.stage.rglob("*") if run.TEST_MARK in p.name]


@pytest.mark.parametrize("stage", ["parse", "check", "astgen", "extract"])
def test_a_failed_step_leaves_the_stage_with_its_real_names(tmp_path, area, monkeypatch, stage):
    _, go = extract(tmp_path, area, monkeypatch, frontend=Frontend(fail=stage))
    with pytest.raises(run.RunnerError):
        go()
    assert listing(area / "w" / "stage") == sorted(FILES)


@pytest.mark.parametrize("path", [f"src/x{run.TEST_MARK}.ts", f"d{run.TEST_MARK}/x.ts"])
def test_a_real_path_with_the_reserved_text_fails_the_stage(tmp_path, area, monkeypatch, path):
    _, go = extract(tmp_path, area, monkeypatch, files={**FILES, path: SOURCE})
    with pytest.raises(run.StageError, match="reserved"):
        go()
    assert listing(area / "w" / "stage") == sorted([*FILES, path])


def test_a_python_unit_is_not_renamed(tmp_path, area, monkeypatch):
    files = {"m.py": "m = 1\n", "tests/test_m.py": "t = 1\n"}
    frontend, go = extract(tmp_path, area, monkeypatch, files=files, language="python")
    rf = go()
    assert listing(rf.stage) == sorted(files) and frontend.seen["parse"] == []


# --- live -------------------------------------------------------------------------------------------------------

LIVE_FILES = {
    "package.json": "{}\n",
    "src/price.ts": "export function total(n: number) { return n * 2 }\n",
    "src/price.test.ts": "import { total } from './price'\ndeclare const it: any\nit('doubles', () => { total(2) })\n",
    "src/__tests__/deep.ts": "import { total } from '../price'\nexport function checkDeep() { return total(3) }\n",
    "tests/e2e/flow.spec.js": "import { total } from '../../src/price'\nexport function checkFlow() { return total(4) }\n",
}


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CCG_TSTESTS_LIVE") != "1", reason="UNRUN: set CCG_TSTESTS_LIVE=1 (bounded local Joern)")
def test_live_typescript_tests_are_in_the_bundle_under_their_real_paths(tmp_path):
    repo, sha = make_repo(tmp_path / "repo", LIVE_FILES)
    unit = next(u for u in un.discover_units(repo, manifest_of(), per_file=False) if u.language == "javascript")
    work = atrest.WORK_ROOT / f"c2a-live-{uuid.uuid4().hex}"
    try:
        rf = run.extract_unit(repo, unit, [unit], sha, work)
        assert run.TEST_MARK not in rf.facts.read_text()
        records = bundle.read_bundle(assemble_bundle.build_bundle(unit, rf, repo, sha, system="s", root=work))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    header, sources = records[0], sorted(p for p in LIVE_FILES if p != "package.json")
    assert sorted(r["path"] for r in records if r["type"] == "file") == sources
    assert "skippedFiles" not in header
    assert run.TEST_MARK not in json.dumps(records)
    symbols = [r for r in records if r["type"] == "symbol"]
    assert {r["path"] for r in symbols} == set(sources)
    total = next(r for r in symbols if r["name"] == "total")
    assert total["id"] == ids.symbol_id("javascript", "r", "src/price.ts::total")
    assert sorted(r["resolvedPath"] for r in records if r["type"] == "import") == ["src/price.ts"] * 3
    by_id = {r["id"]: r for r in symbols}
    callers = {by_id[c["symbolId"]]["path"] for c in records
               if c["type"] == "callsite" and total["id"] in [t["symbolId"] for t in c["targets"]]}
    assert callers == {"src/price.test.ts", "src/__tests__/deep.ts", "tests/e2e/flow.spec.js"}
