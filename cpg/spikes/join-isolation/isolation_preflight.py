"""Offline pre-flight for the isolation scanner (``docs/plans/connected-code-graph-p3-a8-join.md`` §0, §4 step 5; C-1001 P3 A8).

No store, no build, nothing written under ``cpg/``: it reads the query texts behind the join sites of a run's chains straight from a git
commit (``git show <commit>:<path>``, never the working tree), applies :func:`ccg.embedded.isolations` and reports, per site and per
item, what the scanner's rule would drop; and counts how many Cypher texts of that commit the scanner reads and how many it leaves
unread (the coverage probe).

Run from ``cpg/`` as ``python eval/tools/isolation_preflight.py --commit C --items ITEMS --labels LABELS --dropped DROPPED --out DIR``.
``ITEMS`` and ``LABELS`` are the labeller export and the labels (jsonl); ``DROPPED`` is the ceiling replay's removed rows
(``{"dropped": [...]}``). The join sites are read from the items' chains (a ``READS`` call site followed by a ``WRITES`` hop); a text
is found at the site line (Python: the call that spans the line and the string constants it names; shell: the quoted strings on the
line with ``$NAME`` filled from the assignments of the file).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

import isolation as embedded  # noqa: E402  (the spike module stands where ``ccg.embedded`` did)
from ccg.embedded import UNRESOLVED_KEY, READS, WRITES  # noqa: E402
from ccg.packrt.httpkey import UNKNOWN_VALUE  # noqa: E402

CYPHER_START = re.compile(r"\b(?:OPTIONAL\s+MATCH|MATCH|MERGE|CREATE|UNWIND|WITH|CALL|RETURN|FOREACH)\b", re.I)


def git_show(commit: str, path: str) -> str | None:
    done = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, text=True, check=False)
    return done.stdout if done.returncode == 0 else None


# -- query texts of a Python call site ---------------------------------------------------------------------------------------

def _constants(tree: ast.AST) -> dict[str, ast.AST]:
    """Module- and class-level ``NAME = <expr>`` (and ``NAME: T = <expr>``)."""
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found.setdefault(node.targets[0].id, node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            found.setdefault(node.target.id, node.value)
    return found


def _strings(node: ast.AST, consts: dict, depth: int = 0) -> list[str]:
    if depth > 6:
        return []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        return ["".join(p.value if isinstance(p, ast.Constant) else UNKNOWN_VALUE for p in node.values)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [a + b for a in _strings(node.left, consts, depth + 1) for b in _strings(node.right, consts, depth + 1)]
    name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
    if name and name in consts:
        return _strings(consts[name], consts, depth + 1)
    return []


def python_texts(source: str, line: int) -> list[str]:
    tree = ast.parse(source)
    consts = _constants(tree)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.lineno <= line <= (n.end_lineno or n.lineno)]
    for call in sorted(calls, key=lambda n: (n.end_lineno or n.lineno) - n.lineno):
        found = [s for arg in [*call.args, *(k.value for k in call.keywords)] for s in _strings(arg, consts) if _looks_cypher(s)]
        if found:
            return found
    return []


# -- query texts of a shell call site ----------------------------------------------------------------------------------------

def _shell_assignments(source: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for m in re.finditer(r"(?m)^[ \t]*(?:export[ \t]+)?([A-Za-z_]\w*)=(['\"])", source):
        quote, start = m.group(2), m.end()
        i, body = start, ""
        while i < len(source):
            if quote == '"' and source[i] == "\\":
                i += 2
                continue
            if source[i] == quote:
                if quote == "'" and source.startswith("'\"'\"'", i):     # the shell's way to put a quote inside single quotes
                    body += source[start:i] + "'"
                    i += 5
                    start = i
                    continue
                break
            i += 1
        body += source[start:i]
        found.setdefault(m.group(1), _unescape(body) if quote == '"' else body)
    return found


def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", lambda m: m.group(1) if m.group(1) in '"\\$`' else m.group(0), text, flags=re.S)


def _expand(text: str, assignments: dict[str, str], depth: int = 0) -> str:
    if depth > 6:
        return text
    return re.sub(r"\$\{?([A-Za-z_]\w*)\}?", lambda m: _expand(assignments[m.group(1)], assignments, depth + 1)
                  if m.group(1) in assignments else m.group(0), text)


def shell_texts(source: str, line: int) -> list[str]:
    assignments = _shell_assignments(source)
    row = source.splitlines()[line - 1]
    found = []
    for m in re.finditer(r"'([^']*)'|\"((?:\\.|[^\"\\])*)\"", row):
        text = _expand(m.group(1), assignments) if m.group(1) is not None else _expand(_unescape(m.group(2)), assignments)
        if _looks_cypher(text):
            found.append(text)
    return found


def _looks_cypher(text: str) -> bool:
    return bool(CYPHER_START.search(text)) and embedded.parse(text, "cypher") not in ((), embedded.UNPARSED)


def strip_parameters(text: str) -> str:
    """``CYPHER a=1 b="x" MATCH ...`` -> ``MATCH ...`` (the parameter values of a shell call can hold anything)."""
    m = CYPHER_START.search(text)
    return text[m.start():] if m and re.match(r"\s*CYPHER\b", text, re.I) else text


# -- the scanner over one text ------------------------------------------------------------------------------------------------

def scan(text: str) -> dict:
    reasons: dict = {}
    try:
        pairs = embedded._isolations(text, "cypher", reasons)  # noqa: SLF001 - the report wants the reasons
        verdict = {"status": "read" if pairs is not None else "none", "pairs": sorted(pairs or ()), "reasons": reasons}
        if pairs is None:
            verdict["why"] = "no claim"
    except embedded._Unread as exc:  # noqa: SLF001
        verdict = {"status": "none", "pairs": [], "reasons": {}, "why": str(exc)}
    except Exception as exc:  # noqa: BLE001 - counted: the probe must show whether the scanner can raise
        verdict = {"status": "error", "pairs": [], "reasons": {}, "why": f"{type(exc).__name__}: {exc}"}
    facts = embedded.parse(text, "cypher")
    known = facts if facts is not embedded.UNPARSED else ()
    verdict["reads"] = sorted({k for _, k, a in known if a == READS})
    verdict["writes"] = sorted({k for _, k, a in known if a == WRITES})
    return verdict


def site_texts(commit: str, path: str, line: int) -> tuple[list[str], str]:
    source = git_show(commit, path)
    if source is None:
        return [], "file not at the commit"
    try:
        texts = python_texts(source, line) if path.endswith(".py") else shell_texts(source, line)
    except SyntaxError as exc:
        return [], f"unparsable source: {exc}"
    return texts, "" if texts else "no Cypher text found at the line"


# -- coverage ----------------------------------------------------------------------------------------------------------------

def corpus_texts(commit: str):
    """Every string literal of the commit's ``.py`` files and every quoted string / assignment of its ``.sh`` files that is a Cypher text."""
    files = subprocess.run(["git", "ls-tree", "-r", "--full-tree", "--name-only", commit], capture_output=True, text=True, check=True).stdout.splitlines()
    for path in files:
        if not path.endswith((".py", ".sh")) or path.startswith(("cpg/spikes/", "deprecated/")):
            continue
        source = git_show(commit, path)
        if source is None:
            continue
        candidates: list[str] = []
        if path.endswith(".py"):
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            consts = _constants(tree)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)):
                    candidates += _strings(node, consts)
        else:
            assignments = _shell_assignments(source)
            candidates += [_expand(v, assignments) for v in assignments.values()]
            for row in source.splitlines():
                for m in re.finditer(r"'([^']*)'|\"((?:\\.|[^\"\\])*)\"", row):
                    candidates.append(m.group(1) if m.group(1) is not None else _expand(_unescape(m.group(2)), assignments))
        seen = set()
        for text in candidates:
            if text not in seen and _looks_cypher(text):
                seen.add(text)
                yield path, text


def coverage(commit: str) -> dict:
    stats = Counter()
    why = Counter()
    errors = []
    per_text = {}
    for path, text in corpus_texts(commit):
        v = scan(text)
        stats["texts"] += 1
        stats[v["status"]] += 1
        if v["status"] == "read":
            stats["read_with_pair" if v["pairs"] else "read_no_pair"] += 1
        elif v["status"] == "none":
            why[re.sub(r":\d+$", "", v.get("why", ""))] += 1
        else:
            errors.append((path, v["why"]))
        per_text.setdefault(text, v)
    distinct = Counter(v["status"] for v in per_text.values())
    return {"occurrences": dict(stats), "distinctTexts": dict(distinct), "distinctTotal": len(per_text),
            "noneBy": why.most_common(15), "errors": errors[:20], "errorCount": len(errors)}


# -- the report --------------------------------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--commit", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--dropped", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--census", default="census", help="the code set the gate counts")
    ap.add_argument("--skip-coverage", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import data_score  # noqa: E402 - the gate's own code-set rule

    items = [json.loads(l) for l in open(args.items)]
    labels = {r["labelId"]: r for r in map(json.loads, open(args.labels))}
    dropped = {r["labelId"]: r for r in json.load(open(args.dropped))["dropped"]}
    joins = [i for i in items if len(i["chain"]) > 2 and i["chain"][1]["edgeType"] == "WRITES"]

    # the sites
    cache: dict[tuple, dict] = {}

    def site(path: str, line: int) -> dict:
        if (path, line) not in cache:
            texts, note = site_texts(args.commit, path, line)
            scans = []
            for text in texts:
                v = scan(text)
                if v["status"] != "read":
                    stripped = strip_parameters(text)
                    if stripped != text:
                        v = {**scan(stripped), "strippedParameters": True}
                scans.append({"text": text, "scan": v})
            cache[(path, line)] = {"note": note, "texts": scans}
        return cache[(path, line)]

    def across(entry: dict):
        """Pairs isolated across the alternative texts of one site (``isolations_across`` rule) and the names held."""
        found = [e for e in entry["texts"]]
        if not found:
            return None
        texts = [e["text"] if not e["scan"].get("strippedParameters") else strip_parameters(e["text"]) for e in found]
        return embedded.isolations_across(texts, "cypher") if all(e["scan"]["status"] == "read" for e in found) else frozenset()

    sites = defaultdict(list)
    for i in joins:
        sites[(i["chain"][0]["path"], i["chain"][0]["line"])].append(i)
    report = {"commit": args.commit, "sites": []}
    verdicts: dict[str, dict] = {}
    for (path, line), members in sorted(sites.items()):
        entry = site(path, line)
        pairs = across(entry)
        reads = sorted({k for e in entry["texts"] for k in e["scan"]["reads"]})
        writes = sorted({k for e in entry["texts"] for k in e["scan"]["writes"]})
        rec = {"path": path, "line": line, "items": len(members), "names": Counter(m["name"] for m in members),
               "note": entry["note"], "texts": len(entry["texts"]),
               "statuses": [e["scan"]["status"] for e in entry["texts"]], "whyNone": [e["scan"].get("why") for e in entry["texts"] if e["scan"]["status"] != "read"],
               "reads": reads, "writes": writes, "isolatedPairs": sorted(pairs or ()),
               "linkedReasons": {f"{a} -> {b}": why for e in entry["texts"] for (a, b), why in e["scan"]["reasons"].items()}}
        report["sites"].append(rec)
        for m in members:
            reader = m["chain"][2]
            reader_entry = site(reader["path"], reader["line"]) if reader.get("path") else {"texts": []}
            reader_reads = {k for e in reader_entry["texts"] for k in e["scan"]["reads"]}
            candidates = [b for b in writes if (not reader_reads) or b in reader_reads or b == UNRESOLVED_KEY]
            a = m["name"]
            iso = [b for b in candidates if (a, b) in (pairs or ())]
            verdicts[m["labelId"]] = {"name": a, "site": f"{path}:{line}", "candidates": candidates,
                                      "isolatedFrom": iso, "readerTexts": len(reader_entry["texts"]),
                                      "dropIfAll": bool(candidates) and len(iso) == len(candidates)}
    for rec in report["sites"]:
        rec["names"] = dict(rec["names"])

    # items: what the scanner's isolations drop, among those the ceiling replay removes
    def real(i): return labels[i["labelId"]]["real"]
    by_id = {i["labelId"]: i for i in items}
    would_drop, kept_canary, canary = [], [], []
    for lid, v in verdicts.items():
        i = by_id[lid]
        if real(i) and data_score.code_set(i["subject"]["path"]) == args.census:
            canary.append({"labelId": lid, "name": i["name"], "qname": i["subject"]["qname"], "site": v["site"], "candidates": v["candidates"],
                           "isolatedFrom": v["isolatedFrom"], "wouldDrop": v["dropIfAll"]})
        if v["dropIfAll"] and lid in dropped:
            would_drop.append(lid)
    # figures
    census_nongroup_wrong_dropped = [lid for lid, r in dropped.items() if not r["group"] and r["path"] and data_score.code_set(r["path"]) == args.census]
    summary = {
        "joinItems": len(joins), "joinSites": len(sites),
        "ceilingDroppedRows": len(dropped),
        "ceilingDroppedCensusNonGroupWrong": len(census_nongroup_wrong_dropped),
        "ceilingDroppedWithChainData": sum(1 for lid in dropped if lid in verdicts),
        "scannerWouldDrop": len(would_drop),
        "scannerWouldDropCensusWrong": sum(1 for lid in would_drop if data_score.code_set(by_id[lid]["subject"]["path"]) == args.census and not real(by_id[lid])),
        "scannerWouldDropReal": sum(1 for lid in would_drop if real(by_id[lid])),
        "joinChainCensusWrong": sum(1 for lid in verdicts if data_score.code_set(by_id[lid]["subject"]["path"]) == args.census and not real(by_id[lid])),
        "joinChainCensusWrongSiteIsolates": sum(1 for lid, v in verdicts.items() if v["dropIfAll"] and data_score.code_set(by_id[lid]["subject"]["path"]) == args.census and not real(by_id[lid])),
        "canaryRealJoinItems": len(canary), "canaryWouldDrop": sum(1 for c in canary if c["wouldDrop"]),
    }
    report["summary"] = summary
    report["canary"] = canary
    (out / "preflight-sites.json").write_text(json.dumps(report, indent=1, default=list))
    (out / "predicted-dropped-ids.json").write_text(json.dumps(sorted(would_drop), indent=1))
    (out / "item-verdicts.json").write_text(json.dumps(verdicts, indent=1))
    if not args.skip_coverage:
        (out / "coverage.json").write_text(json.dumps(coverage(args.commit), indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
