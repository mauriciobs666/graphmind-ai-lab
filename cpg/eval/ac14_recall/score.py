"""Score an AC-14 raise-injection sample against ``tests-for-change`` answers: the lister, the classifier, M1 to M5 as JSON.

Plan `docs/plans/connected-code-graph-p3-tests-recall.md` 2.2, 2.5, step U0. The frozen sample is ``cpg/tests/data/ac14_recall/``;
a fresh sample has the same files (``inj_results.json`` plus ``base_<component>_<n>.json``). Run from ``cpg/`` with its venv::

    .venv/bin/python eval/ac14_recall/score.py --dry
    .venv/bin/python eval/ac14_recall/score.py --validity [--commit HEAD]
    .venv/bin/python eval/ac14_recall/score.py --run --facts llm-gateway=F1 --facts model-bench=F2 --facts falkor-chat=F3 [--anchors A.json]

``--run`` needs a built store and the ``ccg`` client (``python -m clients.cli.main ask``); it reads the default answer of each function,
then every window page (the lister), then classifies each missing truth test (disclosure class N, C or U) from the facts records.
``--run`` and ``--offline`` refuse (exit 3, ``refused: <code>: ...``) a facts record whose ``commit`` differs from the run's (``--commit``; the answers' for ``--offline``)
and, with ``--run-marker FILE`` (e.g. the coverage sidecar), a facts file older than it. Output carries ``keyMerges``: truth keys that merge several
class-qualified test names (m10). ``--offline DIR`` re-runs the classifier on recorded inputs only (``DIR/answers.json`` and ``DIR/facts_<component>.json``; the Q0 set is
``cpg/tests/data/ac14_recall/q0/``): no store, no refresh. ``--dry`` and ``--validity`` need none.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from typing import Any, Callable

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import classify  # noqa: E402
import facts as fx  # noqa: E402
import lister  # noqa: E402
import validity  # noqa: E402

CPG = os.path.dirname(os.path.dirname(HERE))
SAMPLE = os.path.join(CPG, "tests", "data", "ac14_recall")
#: component -> its directory in the repository (the node ids of a component's suite are relative to it)
COMPONENT_DIR = {"llm-gateway": "llm-gateway", "model-bench": "model-bench", "falkor-chat": "falkor-chat/server"}


def load_sample(sample: str = SAMPLE) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The functions with truth: ``{comp, qname, truth: {(file, function): [node ids]}}``.

    A node id that failed in any baseline run of its component is not truth (idempotent on a sample already net of them);
    the number removed per component is returned.
    """
    with open(os.path.join(sample, "inj_results.json"), encoding="utf-8") as fh:
        results = json.load(fh)
    baseline: dict[str, set[str]] = {}
    for comp in COMPONENT_DIR:
        failed: set[str] = set()
        for path in sorted(glob.glob(os.path.join(sample, f"base_{comp}_*.json"))):
            with open(path, encoding="utf-8") as fh:
                failed |= set(json.load(fh)["failed"])
        baseline[comp] = failed
    removed = {c: 0 for c in COMPONENT_DIR}
    out = []
    for r in results:
        if r["status"] != "truth":
            continue
        truth: dict[classify.Key, list[str]] = {}
        for nid in r["truth"]:
            if nid in baseline[r["comp"]]:
                removed[r["comp"]] += 1
                continue
            p, _, rest = nid.partition("::")
            key = classify.truth_key(f"{COMPONENT_DIR[r['comp']]}/{p}", rest)
            truth.setdefault(key, []).append(nid)
        out.append({"comp": r["comp"], "qname": r["qname"], "truth": truth})
    return out, removed


class FactsStale(RuntimeError):
    """A facts record that is not the one the run wrote (``code``: ``facts-commit-mismatch`` or ``facts-older-than-run``)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _same_commit(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 7 and (a.startswith(b) or b.startswith(a)))


def check_facts(facts_by_comp: dict[str, dict[str, Any]], commit: str, paths: dict[str, str] | None = None, run_started: float | None = None) -> None:
    """Refuse a facts record of another commit than the run's, or (with ``paths`` and ``run_started``) a file older than the run (F3)."""
    for comp, rec in sorted(facts_by_comp.items()):
        if not _same_commit(rec["commit"], commit):
            raise FactsStale("facts-commit-mismatch", f"{comp}: the facts record is at commit {rec['commit'][:12]}, the run is at {commit[:12]}")
        if run_started is not None and paths and comp in paths and os.path.getmtime(paths[comp]) < run_started:
            raise FactsStale("facts-older-than-run", f"{comp}: {paths[comp]} was written before the run started; a coverage run that died leaves the previous file")


def key_merges(functions: list[dict[str, Any]]) -> dict[str, Any]:
    """The (file, function) truth keys that merge more than one class-qualified name (m10), per component, over the whole sample."""
    names: dict[tuple[str, str, str], set[str]] = {}
    for f in functions:
        for (path, name), nids in f["truth"].items():
            for nid in nids:
                qual = re.sub(r"\[.*$", "", nid.partition("::")[2])
                names.setdefault((f["comp"], path, name), set()).add(qual)
    keys = [{"comp": c, "file": p, "function": n, "names": sorted(q)} for (c, p, n), q in sorted(names.items()) if len(q) > 1]
    return {"count": len(keys), "keys": keys}


def cli_ask(repo: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ask(request: dict[str, Any]) -> dict[str, Any]:
        p = subprocess.run([sys.executable, "-m", "clients.cli.main", "ask", "--request", json.dumps(request)], cwd=CPG, capture_output=True, text=True)
        try:
            return json.loads(p.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"ask failed (rc {p.returncode}): {p.stderr.strip()[:300]}") from e
    return ask


def _classify_all(rows: list[dict[str, Any]], facts_by_comp: dict[str, dict[str, Any]], **kw: Any) -> dict[str, Any]:
    results = []
    for row in rows:
        rec = facts_by_comp[row["comp"]]
        results.append(classify.classify_function(row, rec["tests"], fx.unattributed_children(rec), fx.unmeasured_set(rec),
                                                   fx.state_coupled_set(rec)))
    uc = {c: fx.unattributed_children(r) for c, r in sorted(facts_by_comp.items()) if c in {x["comp"] for x in rows}}
    out = classify.summarize(results, unattributed_children=uc, **kw)
    out["keyMerges"] = key_merges(rows)
    return out


def score(functions: list[dict[str, Any]], ask: Callable[[dict[str, Any]], dict[str, Any]], facts_by_comp: dict[str, dict[str, Any]], repo: str,
          **kw: Any) -> dict[str, Any]:
    rows = []
    for fn in functions:
        req = {"useCase": "tests-for-change", "anchor": {"kind": "symbol", "repo": repo, "qname": fn["qname"]}}
        default = ask(req)
        full = lister.list_all(ask, req)
        if full["stamp"] != default["stamp"]:
            raise lister.ListerError(f"{fn['qname']}: the window listing and the default answer are on different snapshots")
        rows.append(dict(fn, listed=classify.listed_of(default), answer=classify.answer_info(default),
                         windowKeys={classify.truth_key(t["path"], t["qname"]) for t in full["tests"] if t["status"] == "possible"}))
    return _classify_all(rows, facts_by_comp, **kw)


def score_offline(functions: list[dict[str, Any]], answers: dict[str, Any], facts_by_comp: dict[str, dict[str, Any]], **kw: Any) -> dict[str, Any]:
    """The same classification over a recorded digest (``answers.json``: per function the listed keys, the window keys and ``answer_info``)."""
    by_fn = {(a["comp"], a["qname"]): a for a in answers["functions"]}
    rows = []
    for fn in functions:
        a = by_fn.get((fn["comp"], fn["qname"]))
        if a is None:
            raise KeyError(f"no recorded answer for {fn['comp']} {fn['qname']}")
        rows.append(dict(fn, listed={(p, n): [(st, ev)] for p, n, st, ev in a["listed"]}, windowKeys={(p, n) for p, n in a["windowKeys"]}, answer=a["answer"]))
    return _classify_all(rows, facts_by_comp, **kw)


def _resolve_commit(ref: str) -> str:
    if re.fullmatch(r"[0-9a-f]{7,40}", ref):
        return ref
    return subprocess.run(["git", "rev-parse", ref], cwd=CPG, capture_output=True, text=True, check=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default=SAMPLE, help="the sample directory (default: the frozen one)")
    ap.add_argument("--dry", action="store_true", help="print the function and truth-test counts; needs no store")
    ap.add_argument("--validity", action="store_true", help="check the sample against the whole components (git diff, read-only)")
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--offline", metavar="DIR", help="classify recorded answers and facts from DIR (no store, no refresh)")
    ap.add_argument("--run", action="store_true", help="lister + classifier + M1 to M5 (needs a built store)")
    ap.add_argument("--facts", action="append", default=[], metavar="COMP=FILE", help="a facts record per component (repeat)")
    ap.add_argument("--run-marker", metavar="FILE", help="a file written when the coverage run started (e.g. its sidecar): a facts file older than it is refused")
    ap.add_argument("--anchors", help="JSON {name: answer} of the five C6 anchors, for M5 (optional)")
    ap.add_argument("--repo", default="graphmind-ai-lab", help="the repoId of the anchors")
    ap.add_argument("--total-ceiling", type=float, default=0.03, help="M3 ceiling on (C + N) / truth (3 %%)")
    ap.add_argument("--c-ceiling", type=float, default=0.01, help="M3 ceiling on C / truth (1 %%)")
    a = ap.parse_args(argv)
    functions, removed = load_sample(a.sample)
    if a.dry:
        per = {}
        for f in functions:
            per.setdefault(f["comp"], [0, 0])
            per[f["comp"]][0] += 1
            per[f["comp"]][1] += len(f["truth"])
        for f in functions:
            print(f"{f['comp']:12} {f['qname'].split('::')[1]:40} truth tests {len(f['truth'])}")
        print(f"functions {len(functions)}  truth tests {sum(len(f['truth']) for f in functions)}  removed as baseline failures {removed}")
        print(json.dumps({c: {"functions": v[0], "truthTests": v[1]} for c, v in sorted(per.items())}, sort_keys=True))
        print(json.dumps({"keyMerges": key_merges(functions)}, sort_keys=True))
        return 0
    if a.validity:
        res = validity.check(os.path.dirname(CPG), a.commit)
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0 if res["valid"] else 1
    if a.offline:
        with open(os.path.join(a.offline, "answers.json"), encoding="utf-8") as fh:
            answers = json.load(fh)
        facts_by_comp = {c: fx.read_facts(os.path.join(a.offline, f"facts_{c}.json")) for c in COMPONENT_DIR}
        try:
            check_facts(facts_by_comp, answers["commit"])
        except FactsStale as e:
            print(f"refused: {e}", file=sys.stderr)
            return 3
        out = score_offline(functions, answers, facts_by_comp, c_ceiling=a.c_ceiling, total_ceiling=a.total_ceiling)
        print(json.dumps(out, indent=1, sort_keys=True))
        return 0
    if a.run:
        facts_by_comp = {}
        for spec in a.facts:
            comp, _, path = spec.partition("=")
            facts_by_comp[comp] = fx.read_facts(path)
        missing = sorted({f["comp"] for f in functions} - set(facts_by_comp))
        if missing:
            ap.error(f"--facts is required for {missing}")
        try:
            check_facts(facts_by_comp, _resolve_commit(a.commit), {spec.partition("=")[0]: spec.partition("=")[2] for spec in a.facts},
                        os.path.getmtime(a.run_marker) if a.run_marker else None)
        except FactsStale as e:
            print(f"refused: {e}", file=sys.stderr)
            return 3
        anchors = json.load(open(a.anchors, encoding="utf-8")) if a.anchors else None
        out = score(functions, cli_ask(a.repo), facts_by_comp, a.repo, c_ceiling=a.c_ceiling, total_ceiling=a.total_ceiling, anchors=anchors)
        print(json.dumps(out, indent=1, sort_keys=True))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
