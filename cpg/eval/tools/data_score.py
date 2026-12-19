#!/usr/bin/env python3
"""data_score.py - the P3 data-stratum scorer (code to data; ``docs/plans/connected-code-graph-p3.md`` step A6).

Spec: ``docs/plans/connected-code-graph-p3-ml.md`` §2 (item and hit rule) and §4 (labels, thresholds). The hit rule, the chain replay, the
stamp and echo checks and the request are ``gate.py``'s; names and eligibility are ``match_keys.py``'s. What differs from P1:

* ``READS``/``WRITES`` hops are replayed even when the snapshot holds no such edge, so a fabricated one is a miss;
* H3: the chain starts at the asked data point, or at ``data:unresolved`` for a member of a ``runtime-built-access`` group.

This module is not imported by ``gate.py`` or ``gate_run.py``, so it is outside P1's harness pin and changes nothing in it.

Verbs::

  ask    --key K --out RUN  --port P            one impact question per name of the key -> the run file
  export --key K --run RUN --out ITEMS --port P the items to label (``to_label``: census-code items listed by name, confirmed ones, a draw of 30 per other
                                                set and of the group's census-code members), no confirmed/possible status
  score  --key K --run RUN --out REPORT --port P [--labels L] [--group-seeds N] [--set-functions census=N,test=N,docs=N,other=N]
                                                recall, confirmed precision, noise, verdict; the counts are the runner's, from the gate build's store

The labels file is JSON lines ``{"labelId", "real": true|false, "at": "path:line"}``; ``real`` without ``at`` is not real. ``labelId`` hashes the name,
path, qname and line, so a file labelled on an earlier build is reusable: an exported row needs a label, a label for a row not exported is ignored
and counted, and an unexported row is not real (a ``possible`` one counts as wrong in the reported figures, an upper bound).

**Held-out data.** Any path under the custodian area, and the held-out list under any other path, is refused unless this is the gate run:
``--gate-run --dev-result REPORT``, where REPORT is a ``GO`` dev report of the committed dev items on the same snapshot. In the gate run the key
is verified against the committed manifest, item-bearing files stay under the custodian area, the list is asked once, and stdout and the report
hold counts and hashes only.

Exit: 0 ok / GO, 1 NO-GO, 2 refused, 4 bad input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_HERE = Path(__file__).resolve().parent
_CPG = _HERE.parents[1]
for _p in (str(_HERE), str(_CPG)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gate as G                            # noqa: E402  (hit rule, replay, stamp, echo, request, snapshot, refusals)
import match_keys as _mk                    # noqa: E402  (E)
from oracle import wilson                   # noqa: E402

KEY_SCHEMA = "ccg-data-key-v1"
RUN_SCHEMA = "ccg-data-run-v1"
REPORT_SCHEMA = "ccg-data-score-v1"
ITEM_SCHEMA = "ccg-data-label-item-v1"
SPLIT_SEED = "ccg-p3-split-v1"
UNRESOLVED_NAME = "data:unresolved"
CONTRACT_KIND = "data_entity"
NAME_KINDS = ("label", "rel", "table")
GROUP_KIND = "runtime-built-access"
DATA_EDGES = ("READS", "WRITES")
DEV_KEY = _CPG / "eval" / "dev" / "ac5-data.jsonl"
MANIFEST = _CPG / "eval" / "heldout-manifest-p3.json"
MAX_GROUP_ONLY_PCT = 5                      # group-only hits on non-runtime key items, pooled over answers, as a percentage of the key
MAX_NOISE_PER_REAL = 4                      # pooled wrong-possible per real listed
NOISE_REASON = "wrong-possible"             # the prefix of the census-noise reason in ``verdict``, the one reason a dev score may waive
MIN_PRECISION_PCT = 95                      # confirmed precision
OMISSION_PCT = 5                            # dev omissions above this: the key writer re-checks
_AT = re.compile(r"^[^\s:][^:]*:[1-9]\d*$")


class BadInput(RuntimeError):
    """A malformed input file (the message carries line numbers and counts only)."""


def cp_id(name: str) -> str:
    from ccg import ids
    return ids.contract_point_id(CONTRACT_KIND, name)


def sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonl(path: Path, what: str) -> list[dict]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict):
            raise BadInput(f"{what}: line {n} is not a JSON object")
        out.append(row)
    return out


def load_key(path: Path) -> list[dict]:
    """The key records, in the shape ``gate``'s hit rule reads (``itemId``, ``name``, ``impacted``, ``lines``)."""
    rows, seen = [], set()
    for n, r in enumerate(_jsonl(path, "key"), 1):
        e = r.get("impacted")
        name, lines = r.get("name"), r.get("lines")
        ok = (r.get("schema") == KEY_SCHEMA and isinstance(name, str) and name.partition(":")[0] in NAME_KINDS and name.partition(":")[2]
              and isinstance(e, dict) and e.get("type") == "symbol" and isinstance(e.get("qname"), str) and isinstance(e.get("path"), str)
              and isinstance(lines, list) and lines and all(type(x) is int and x > 0 for x in lines))
        if not ok:
            raise BadInput(f"key: record {n} is not a {KEY_SCHEMA} record")
        if (name, e["qname"]) in seen:
            raise BadInput(f"key: record {n} repeats a (name, function) item")
        seen.add((name, e["qname"]))
        rows.append({**r, "itemId": hashlib.sha256(f"{name}|{e['qname']}".encode()).hexdigest()[:16]})
    if not rows:
        raise BadInput("key: no records")
    return rows


# =============================================================================================
# held-out guard
# =============================================================================================

def _lexical(path: Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def is_custodian(path: Path) -> bool:
    """Whether ``path`` lies under the custodian area, as written or once symlinks are resolved. A path that is inside as written is answered
    without touching the file system; the area itself is never stat-ed (only its parent is resolved)."""
    area = _lexical(G._ac.custodian_area())                      # noqa: SLF001 - the one definition of the custodian area
    areas = (area, area.parent.resolve() / area.name)
    def inside(p: Path) -> bool:
        return any(p == a or a in p.parents for a in areas)
    return inside(_lexical(path)) or inside(_lexical(path).resolve())


def verify_manifest(manifest_path: Path, key_path: Path) -> None:
    """The held-out key and every file beside it that the manifest lists: hash, size, item and name counts. Refuses on any difference."""
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    files = m.get("files") or []
    if m.get("schema") != "ccg-heldout-manifest-v1" or m.get("splitSeed") != SPLIT_SEED or not re.fullmatch(r"[0-9a-f]{40}", str(m.get("evalCommit"))):
        raise G.Refusal("the held-out manifest is not the P3 manifest")
    if Path(key_path).name not in [f.get("name") for f in files]:
        raise G.Refusal("the key file is not listed in the held-out manifest")
    bad = []
    for f in files:
        p = Path(key_path).parent / str(f.get("name"))
        if not p.is_file():
            bad.append("missing")
            continue
        data = p.read_bytes()
        rows = [l for l in data.split(b"\n") if l.strip()]
        try:
            names = len({json.loads(l)["name"] for l in rows})
        except (ValueError, KeyError, TypeError):
            names = None
        now = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "items": len(rows), "names": names}
        bad += [k for k, v in now.items() if f.get(k) != v]
    if bad:
        raise G.Refusal("the held-out list differs from the manifest: " + ", ".join(sorted(set(bad))))


def guard(key: Path, others: Sequence[Path | None], *, gate_run: bool, dev_result: Path | None, manifest: Path, item_outputs: Sequence[Path] = ()) -> dict | None:
    """Refuses held-out paths outside the gate run, and a gate run that is not one. -> the dev report in the gate run, else ``None``.
    ``others`` are further inputs and outputs; ``item_outputs`` are the outputs that carry item content."""
    given = [Path(p) for p in (key, *others, *item_outputs) if p is not None]
    if not gate_run:
        if any(is_custodian(p) for p in given):
            raise G.Refusal("a path is under the custodian area: held-out data is read only in the gate run")
        listed = {f.get("sha256") for f in json.loads(Path(manifest).read_text(encoding="utf-8")).get("files") or []}
        if sha_file(key) in listed:
            raise G.Refusal("the key is the held-out list: it is read only in the gate run")
        return None
    if dev_result is None:
        raise G.Refusal("the gate run needs --dev-result, a GO report of the dev items on this build")
    if is_custodian(dev_result):
        raise G.Refusal("--dev-result is a dev report, never a held-out file")
    if not is_custodian(key) or not all(is_custodian(p) for p in item_outputs):
        raise G.Refusal("in the gate run the key and every item-bearing output are under the custodian area")
    verify_manifest(manifest, key)
    dev = json.loads(Path(dev_result).read_text(encoding="utf-8"))
    if dev.get("schema") != REPORT_SCHEMA or dev.get("mode") != "dev" or not _go_is_sound(dev):
        raise G.Refusal("--dev-result is not a GO dev report")
    return dev


def _go_is_sound(dev: Mapping) -> bool:
    """``GO`` carries no reason and no waiver. ``GO-WAIVED`` is the recorded census-noise waiver: only noise reasons, one waiver with a non-empty
    reference, and the NO-GO it replaced. Any other verdict is not a GO."""
    if dev.get("verdict") == "GO":
        return not dev.get("reasons") and "waived" not in dev and "verdictBeforeWaiver" not in dev
    w, why = dev.get("waived"), dev.get("reasons")
    if not (dev.get("verdict") == WAIVED and dev.get("verdictBeforeWaiver") == "NO-GO" and isinstance(why, list) and why
            and all(isinstance(r, str) and r.startswith(NOISE_REASON) for r in why)
            and isinstance(w, list) and len(w) == 1 and isinstance(w[0], Mapping) and w[0].get("gate") == "census-noise" and _ref_ok(w[0].get("ref"))):
        return False
    fig = w[0].get("figure")
    return (isinstance(fig, Mapping) and all(type(fig.get(k)) is int for k in ("wrongPossible", "realListed"))
            and fig["wrongPossible"] > MAX_NOISE_PER_REAL * fig["realListed"])             # a waiver exists only for a figure over the limit


def _ref_ok(ref) -> bool:
    """The reference of a waiver: a non-empty string without whitespace (a path or an id of a committed decision)."""
    return isinstance(ref, str) and bool(ref) and not any(c.isspace() for c in ref)


#: what the question and the answer pass through, beyond what ``snapshotId`` hashes (``ccg/assemble/snapshot.py``): a change here is a change of the build
FINGERPRINT_PATHS = ("ccg/engine", "ccg/answer.py", "ccg/front", "clients", "eval/tools/data_score.py", "eval/tools/gate.py", "eval/tools/gate_run.py",
                     "eval/tools/match_keys.py")


def _git_state(root: Path) -> tuple[str, bool]:
    """``(HEAD, whether cpg/ has no uncommitted change)``, read-only git."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout
    return git("rev-parse", "HEAD").strip(), not git("status", "--porcelain", "--", ".").strip()


def fingerprint(root: Path | None = None, git_state: Callable[[], tuple[str, bool]] | None = None) -> dict:
    """sha256 over the ask path's files (names and bytes, ``__pycache__`` aside), HEAD and a clean-tree flag for ``cpg/``."""
    root = Path(root or _CPG)
    h = hashlib.sha256()
    files = sorted({f for rel in FINGERPRINT_PATHS for f in ([root / rel] if (root / rel).is_file() else (root / rel).rglob("*"))
                    if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc"})
    for f in files:
        h.update(f"{f.relative_to(root).as_posix()}\0{hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode())
    head, clean = (git_state or (lambda: _git_state(root)))()
    return {"sha256": h.hexdigest(), "files": len(files), "head": head, "cleanTree": clean}


def require_dev_result(dev: Mapping | None, snapshot_id: str, dev_key: Path, now: Mapping | None = None) -> None:
    if dev is None:
        return
    if now is not None and (not now["cleanTree"] or dev.get("fingerprint") != now):
        raise G.Refusal("the ask path, HEAD or tree state differs from the dev report's: the held-out run is made on the build that passed, "
                        "from a clean tree")
    if dev.get("keySha256") != sha_file(dev_key):
        raise G.Refusal("the dev report is not of the committed dev items")
    if dev.get("snapshotId") != snapshot_id:
        raise G.Refusal("the dev report is of another snapshot: the held-out run is made on the build that passed")


# =============================================================================================
# asking
# =============================================================================================

def build_request(name: str) -> dict:
    """``gate.build_request`` for the data contract point of ``name``."""
    return G.build_request({"anchor": {"type": "contract", "kind": CONTRACT_KIND, "keyNorm": name}}, cp_id(name))


def ask_names(records: Sequence[Mapping], snap, ask: Callable[[dict], Mapping]) -> dict:
    """One ``impact`` question per name. A name with no contract point in the graph is not asked. ``snapshotId`` is read before the first question."""
    import gate_run as R
    pinned = snap.snapshot_id()
    answers = {}
    for name in sorted({r["name"] for r in records}):
        if not snap.node_exists("ContractPoint", cp_id(name)):
            continue
        req = build_request(name)
        try:
            answers[name] = {"request": req, "answer": ask(req)}
        except Exception as exc:                      # noqa: BLE001 - the one per-anchor policy (gate_run); run-wide and transient faults re-raise
            entry = R.ask_failure_entry(exc)
            if entry is None:
                raise
            answers[name] = dict(entry)
    return {"schema": RUN_SCHEMA, "snapshotId": pinned, "answers": answers}


# =============================================================================================
# scoring
# =============================================================================================

class Replayed:
    """The snapshot with ``READS``/``WRITES`` replayed (EP §5.2.1 lists them as deferred): their absence from the graph is a failed hop, not a
    harness error."""

    def __init__(self, snap):
        self._snap = snap

    def __getattr__(self, attr):
        return getattr(self._snap, attr)

    def edge_type_loaded(self, etype: str) -> bool:
        return etype in DATA_EDGES or self._snap.edge_type_loaded(etype)


def answer_state(run: Mapping, name: str) -> tuple[str, str]:
    """``(state, detail)`` of one name's entry: ``ok``, ``not-asked``, ``harness``, ``engine``, ``void``, ``not-resolved``, ``request-unequal``."""
    entry = run["answers"].get(name)
    if entry is None:
        return "not-asked", ""
    if "harnessError" in entry:
        return "harness", G._error_class(entry["harnessError"])                # noqa: SLF001
    if entry.get("outcome") == G.ENGINE_ERROR:
        if "answer" in entry or "request" in entry:
            return "harness", "unclassified"
        return "engine", G._error_class(entry.get("exceptionClass"))           # noqa: SLF001
    if "answer" not in entry:
        return "harness", "unclassified"
    bad = G.check_stamp(entry["answer"], run["snapshotId"])
    if bad:
        return "void", ",".join(bad)
    from ccg.engine import bfs
    asked = ((entry["answer"].get("recipe") or {}).get("algorithm") or {}).get("version")        # A8: an answer from another walk is not this walk's answer
    if asked != bfs.algorithm_version():
        return "void", f"algorithm-version:{asked if isinstance(asked, str) and asked else 'absent'}"
    want = build_request(name)
    echo = G.check_request_echo(entry["answer"], want)
    if echo["state"] != "ok":
        return ("not-resolved" if echo["state"] == "not-resolved" else "request-unequal"), ""
    return "ok", ""


def score_items(records: Sequence[Mapping], run: Mapping, snap) -> tuple[dict, G.Acc]:
    """Recall: the outcome of every key item (``hit`` / ``miss`` / ``error`` / ``void``)."""
    snap, acc, items = Replayed(snap), G.Acc(), {}
    for rec in records:
        state, detail = answer_state(run, rec["name"])
        if state == "harness":
            acc.harness_errors[detail] += 1
            items[rec["itemId"]] = {"outcome": "error", "reason": detail}
            continue
        if state == "void":
            items[rec["itemId"]] = {"outcome": "void", "reason": "algorithm-version" if detail.startswith("algorithm-version:") else "stamp"}
            continue
        if state != "ok":
            if state == "request-unequal":
                acc.defects["request-echo"] += 1
            items[rec["itemId"]] = {"outcome": "miss", "reason": {"engine": G.ENGINE_ERROR, "not-asked": "anchor-not-in-graph"}.get(state, state)}
            continue
        ans = run["answers"][rec["name"]]["answer"]
        r = G.evaluate_item(rec, cp_id(rec["name"]), ans, snap, acc)
        by = "asked-name"
        if not r["hit"]:
            grouped = {"items": [], "groups": [g for g in ans.get("groups") or [] if g.get("kind") == GROUP_KIND], "depthBound": ans.get("depthBound")}
            side = G.Acc()                                                      # its H1 defects repeat the first pass's
            u = G.evaluate_item(rec, cp_id(UNRESOLVED_NAME), grouped, snap, side)
            acc.harness_errors.update(side.harness_errors)
            if u["hit"] or (u.get("error") and not r.get("error")):
                r, by = u, "unresolved-group"
        if r.get("error"):
            items[rec["itemId"]] = {"outcome": "error", "reason": r["error"]}
        elif r["hit"]:
            items[rec["itemId"]] = {"outcome": "hit", "by": by, "distance": r["distance"]}
        else:
            items[rec["itemId"]] = {"outcome": "miss", "reason": "no-qualifying-item", "stage": r["stage"],
                                    "extractionAbsent": r["extractionAbsent"], "depthBoundCut": r["depthBoundCut"]}
    return items, acc


def _label_id(name: str, subject: Mapping, sid: str) -> str:
    """Keyed by name, path, qname and line, so a label outlives a rebuild that renumbers the symbols."""
    key = [name, subject.get("path"), subject.get("qname"), subject.get("lineStart")]
    return hashlib.sha256(("|".join(map(str, key)) if subject.get("qname") else f"{name}|{sid}").encode()).hexdigest()[:16]


def listed_items(records: Sequence[Mapping], run: Mapping, snap) -> tuple[list[dict], G.Acc, int]:
    """Every item every answer lists (groups expanded), once per answer: ``{name, subjectId, status, distance, subject, chain, inKey, labelId}``.
    ``-> (rows, what the snapshot checks listed, entries with another status)``."""
    by_name, acc, rows, other = defaultdict(list), G.Acc(), {}, 0
    for r in records:
        by_name[r["name"]].append(r)
    for name in sorted(by_name):
        if answer_state(run, name)[0] != "ok":
            continue
        ans = run["answers"][name]["answer"]
        cands = [(x, None) for x in ans.get("items") or []] + [(m, g.get("kind")) for g in ans.get("groups") or [] for m in g.get("members") or []]
        for x, gkind in cands:
            status = x.get("status")
            if status not in G.STATUSES:
                other += 1
                continue
            subj = x.get("subject") or {}
            sid = G._subject_id(subj) or json.dumps(subj, sort_keys=True)      # noqa: SLF001
            prev = rows.get((name, sid))
            if prev is not None:
                if status == "confirmed":
                    prev["status"] = status
                continue
            real = snap.symbol(subj.get("symbolId")) if subj.get("type") == "symbol" else None
            in_key = any([G._h1(x, r, snap, acc) for r in by_name[name]])       # noqa: SLF001 - H1 on the snapshot's values
            rows[(name, sid)] = {"name": name, "subjectId": sid, "status": status, "distance": x.get("distance"),
                                 "subject": real if real is not None else subj, "chain": x.get("chain") or [], "inKey": in_key, "group": gkind,
                                 "labelId": _label_id(name, real if real is not None else subj, sid)}
    return list(rows.values()), acc, other


DRAW = 30                                   # per other code set, and of the group's census-code members


def to_label(rows: Sequence[Mapping]) -> list[Mapping]:
    """The rows a labeller sees: every census-code item listed by name, every ``confirmed`` item outside the key, a hash-drawn ``DRAW`` of each other
    code set and of the group's census-code members (the first ``DRAW`` of the rest by label id: deterministic whatever the row order)."""
    cand = sorted((r for r in rows if not r["inKey"]), key=lambda r: r["labelId"])
    chosen = {r["labelId"] for r in cand if r["status"] == "confirmed" or (not r["group"] and code_set(r["subject"].get("path")) == "census")}
    pools: dict[str, list[str]] = defaultdict(list)
    for r in cand:
        if r["labelId"] in chosen:
            continue
        code = code_set(r["subject"].get("path"))
        pools["group" if r["group"] and code == "census" else code].append(r["labelId"])
    for ids in pools.values():
        chosen.update(ids[:DRAW])
    return [r for r in cand if r["labelId"] in chosen]


def export_for_labels(rows: Sequence[Mapping]) -> list[dict]:
    """The listed items to label (``to_label``). Nothing that tells ``confirmed`` from ``possible``: no status or reason, no
    group, no starting point of the chain, and an order that is the hash of the id."""
    out = []
    for r in to_label(rows):
        subject = {k: r["subject"][k] for k in ("qname", "path", "lineStart", "lineEnd", "ownedRegions", "keyPath") if k in r["subject"]}
        chain = [{k: h[k] for k in ("kind", "path", "line", "edgeType", "dir") if isinstance(h, dict) and k in h}
                 for h in r["chain"][1:]]
        out.append({"schema": ITEM_SCHEMA, "labelId": r["labelId"], "name": r["name"], "distance": r["distance"], "subject": subject, "chain": chain})
    return out


def read_labels(path: Path, rows: Sequence[Mapping]) -> tuple[dict[str, bool], int]:
    """``labelId -> real``; an exported item without a label is bad input, a label for an item that is not exported is ignored and counted.
    -> ``(labels, real labels refused for lack of path:line)``."""
    got: dict[str, bool] = {}
    refused = 0
    for n, r in enumerate(_jsonl(path, "labels"), 1):
        lid, real = r.get("labelId"), r.get("real")
        if not isinstance(lid, str) or not isinstance(real, bool) or lid in got:
            raise BadInput(f"labels: line {n} is not one new {{labelId, real}}")
        if real and not (isinstance(r.get("at"), str) and _AT.match(r["at"])):
            real, refused = False, refused + 1
        got[lid] = real
    missing = sum(1 for r in to_label(rows) if r["labelId"] not in got)
    if missing:
        raise BadInput(f"labels: {missing} listed items have no label")
    return got, refused


def code_set(path: str | None) -> str:
    """``test``, ``docs``, ``other`` (``cpg/``, ``deprecated/``, no path) or ``census`` (``-p3-ml.md`` §2)."""
    if not path:
        return "other"
    if _mk._kit.is_test_path(path):                                            # noqa: SLF001 - the census's own test-path rule
        return "test"
    parts = path.split("/")
    if "docs" in parts[:-1]:
        return "docs"
    return "other" if parts[0] in ("cpg", "deprecated") else "census"


def _band(distance: Any) -> str:
    return "3+" if isinstance(distance, int) and distance >= 3 else ("2" if distance == 2 else "1")


def _noise(rows: Sequence[Mapping]) -> dict:
    wrong = sum(1 for r in rows if r["status"] == "possible" and not r["real"])
    real = sum(1 for r in rows if r["real"])
    return {"wrongPossible": wrong, "realListed": real, "perReal": round(wrong / real, 3) if real else None}


def _by_band(rows: Sequence[Mapping]) -> dict:
    bands = defaultdict(list)
    for r in rows:
        bands[_band(r["distance"])].append(r)
    return {"all": _noise(rows), "byDistance": {k: _noise(v) for k, v in sorted(bands.items())}}


def figures(rows: Sequence[Mapping]) -> dict:
    """Confirmed precision and the noise figures over ``rows`` (each carries ``real``, ``group``). Gated: wrong-possible per real over census code reached
    outside a group. Reported only: tests, ``docs/``, ``cpg/``/``deprecated/`` and the group, each by distance band, and pooled."""
    confirmed = [r for r in rows if r["status"] == "confirmed"]
    bands, codes = defaultdict(list), defaultdict(list)
    for r in rows:
        bands[_band(r["distance"])].append(r)
        codes[code_set(r["subject"].get("path"))].append(r)
    reported = {k: _by_band(codes.get(k, [])) for k in ("test", "docs", "other")}
    reported["group"] = _by_band([r for r in rows if r["group"]])
    return {"confirmedPrecision": wilson(sum(1 for r in confirmed if r["real"]), len(confirmed)),
            "noise": {"gated": _noise([r for r in rows if not r["group"] and code_set(r["subject"].get("path")) == "census"]),
                      "pooled": _noise(rows),
                      "byDistance": {k: _noise(v) for k, v in sorted(bands.items())},
                      "byCode": {k: _noise(v) for k, v in sorted(codes.items())},
                      "reported": reported}}


def verdict(items: Mapping, fig: Mapping | None, blocking: Mapping, group_only: Mapping | None = None) -> tuple[str, list[str]]:
    """GO: zero misses, confirmed precision >= 0.95, wrong-possible <= 4 per real over census code outside the group, group-only hits on non-runtime key items (pooled) at most 5% of the key, i.e. 20*g <= n (the rest is reported, not gated), nothing blocked. Exact integer comparisons."""
    why = []
    misses = sum(1 for o in items.values() if o["outcome"] != "hit")
    if misses:
        why.append(f"{misses} items not hit")
    why += [f"blocked: {k}" for k, v in sorted(blocking.items()) if v]
    if group_only and group_only["g"] * 100 > MAX_GROUP_ONLY_PCT * group_only["n"]:
        why.append(f"{group_only['g']} group-only hits on non-runtime key items is over 5% of {group_only['n']} key items")
    if fig is None:
        why.append("no labels: precision and noise are not measured")
    else:
        p, n = fig["confirmedPrecision"], fig["noise"]["gated"]
        if not p["n"] or p["k"] * 100 < MIN_PRECISION_PCT * p["n"]:
            why.append(f"confirmed precision {p['k']}/{p['n']} is under 0.95")
        if n["wrongPossible"] > MAX_NOISE_PER_REAL * n["realListed"]:
            why.append(f"wrong-possible {n['wrongPossible']} is over 4 per {n['realListed']} real (census code)")
    return ("NO-GO" if why else "GO"), why


WAIVED = "GO-WAIVED"
_SHA = re.compile(r"[0-9a-f]{64}")


def parse_waive(text: str) -> dict[str, dict]:
    """``noise=<ref>:<num>/<den>:<labels sha256>`` -> the one waivable gate, the decision that waives it, the figure that decision names and the labels
    it was taken on."""
    gate, _, rest = text.partition("=")
    ref, _, tail = rest.rpartition(":")
    ref, _, frac = ref.rpartition(":")
    num, _, den = frac.partition("/")
    if gate != "noise" or not _ref_ok(ref) or not num.isdigit() or not den.isdigit() or int(den) == 0 or not _SHA.fullmatch(tail):
        raise BadInput("waive: not noise=<decision-ref>:<num>/<den>:<labels sha256>")
    return {"noise": {"ref": ref, "num": int(num), "den": int(den), "labelsSha256": tail}}


def apply_waiver(waive: Mapping, verdict_: str, why: Sequence[str], fig: Mapping | None, labels_sha: str | None) -> dict:
    """-> the report fields of a census-noise waiver, or a refusal: it needs a reference, a verdict that is NO-GO only through measured census noise,
    a measured figure no worse than the one the reference names, and the labels the reference names."""
    spec = waive.get("noise") or {}
    ref = spec.get("ref")
    if not _ref_ok(ref):
        raise G.Refusal("a waiver needs the reference of the decision that waives it: a non-empty string without whitespace")
    if verdict_ == "GO":
        raise G.Refusal("nothing to waive: the dev score is a GO")
    other = [r for r in why if not r.startswith(NOISE_REASON)]
    if other or fig is None:
        raise G.Refusal("only measured census noise may be waived; also failing: " + "; ".join(other))
    n = fig["noise"]["gated"]
    if n["wrongPossible"] * spec["den"] > spec["num"] * n["realListed"]:
        raise G.Refusal(f"the measured figure {n['wrongPossible']}/{n['realListed']} is worse than the {spec['num']}/{spec['den']} the waiver names")
    if spec.get("labelsSha256") != labels_sha:
        raise G.Refusal("the labels are not the ones the waiver names")
    return {"verdict": WAIVED, "verdictBeforeWaiver": verdict_,
            "waived": [{"gate": "census-noise", "ref": ref, "limit": MAX_NOISE_PER_REAL, "named": f"{spec['num']}/{spec['den']}",
                        "labelsSha256": labels_sha,
                        "figure": {"wrongPossible": n["wrongPossible"], "realListed": n["realListed"], "perReal": n["perReal"]}}]}


SETS = ("census", "test", "docs", "other")


def parse_set_functions(text: str) -> dict[str, int]:
    """``census=N,test=N,docs=N,other=N`` (the functions of each code set in the gate build's store, counted with ``code_set``) -> ``{set: N}``."""
    try:
        got = {k: int(v) for k, _, v in (p.partition("=") for p in text.split(","))}
    except ValueError:
        raise BadInput("set-functions: not census=N,test=N,docs=N,other=N") from None
    if sorted(got) != sorted(SETS) or any(v < 0 for v in got.values()):
        raise BadInput("set-functions: not census=N,test=N,docs=N,other=N")
    return got


def group_members(run: Mapping, rows: Sequence[Mapping], gate_run: bool, group_seeds: int | None = None,
                  set_functions: Mapping[str, int] | None = None) -> dict:
    """Members of folded groups, none of it gated: per answer (names only in a dev report), per group kind, per code set with their share of the set's
    functions, the distinct members over all answers per set and, once labelled, real or wrong. A function an answer also lists by name is not a member."""
    per, kinds = {}, Counter()
    for name, e in run["answers"].items():
        if answer_state(run, name)[0] == "ok":
            gs = e["answer"].get("groups") or []
            per[name] = sum(len(g.get("members") or []) for g in gs)
            kinds.update({g.get("kind"): len(g.get("members") or []) for g in gs})
    grouped = [r for r in rows if r["group"] and "real" in r]
    by_code: dict[str, Counter] = defaultdict(Counter)
    union: dict[str, set] = defaultdict(set)
    for r in rows:
        if r["group"]:
            code = code_set(r["subject"].get("path"))
            by_code[r["name"]][code] += 1
            union[code].add((r["subject"].get("path"), r["subject"].get("qname"), r["subject"].get("lineStart")))
    frac = lambda k, code: round(k / set_functions[code], 3) if set_functions and set_functions.get(code) else None        # noqa: E731
    codes = {n: {c: {"members": k, "fraction": frac(k, c)} for c, k in sorted(cs.items())} for n, cs in sorted(by_code.items())}
    unions = {c: len(v) for c, v in sorted(union.items())}
    return {"groupSeeds": group_seeds, "setFunctions": dict(set_functions) if set_functions else None, "byCodePerAnswer": list(codes.values()) if gate_run else codes,
            "unionOverAnswers": unions, "unionCensusFraction": frac(unions.get("census", 0), "census"),
            "total": sum(per.values()), "byKind": dict(sorted(kinds.items())),
            "perAnswer": sorted(per.values()) if gate_run else dict(sorted(per.items())),
            "byLabel": {"real": sum(1 for r in grouped if r["real"]), "wrong": sum(1 for r in grouped if not r["real"])} if any("real" in r for r in rows) else None}


def group_only_hits(records: Sequence[Mapping], items: Mapping, rows: Sequence[Mapping]) -> dict:
    """Key items hit only through the group (no answer lists them by name), by the key's ``runtime`` flag, over all answers: ``g`` is the non-runtime ones."""
    only = {(r["name"], r["subject"].get("qname")) for r in rows if r["group"]}
    mine = [r for r in records if items[r["itemId"]].get("by") == "unresolved-group" and (r["name"], r["impacted"]["qname"]) in only]
    runtime = sum(1 for r in mine if r.get("runtime"))
    return {"g": len(mine) - runtime, "n": len(records), "runtimeFalse": len(mine) - runtime, "runtimeTrue": runtime}


def score(records: Sequence[Mapping], run: Mapping, snap, labels_path: Path | None = None, *, gate_run: bool = False,
          disputed: Sequence[str] = (), fp: Mapping | None = None, group_seeds: int | None = None, set_functions: Mapping[str, int] | None = None,
          waive: Mapping[str, Mapping] | None = None) -> dict:
    if waive is not None and gate_run:
        raise G.Refusal("the gate run is never waived: a held-out noise failure is reported as not met")
    items, acc = score_items(records, run, snap)
    rows, list_acc, other = listed_items(records, run, snap)
    defects = Counter(acc.defects)
    defects.update({k: v for k, v in list_acc.defects.items() if k not in defects})
    blocking = {"harnessErrors": dict(acc.harness_errors), "defects": dict(defects),
                "voidItems": sum(1 for o in items.values() if o["outcome"] == "void")}
    fig, omissions, refused_labels, labelled = None, None, 0, None
    if labels_path is not None:
        labels, refused_labels = read_labels(labels_path, rows)
        asked = {r["labelId"] for r in to_label(rows)}
        labelled = {"exported": len(asked), "unexported": sum(1 for r in rows if not r["inKey"] and r["labelId"] not in asked),
                    "extraLabels": sum(1 for lid in labels if lid not in asked)}
        for r in rows:
            r["real"] = r["inKey"] or (r["labelId"] in asked and labels[r["labelId"]])          # unexported: not real, so wrong when possible (upper bound)
        fig = figures(rows)
        n = sum(1 for r in rows if not r["inKey"] and r["real"] and _band(r["distance"]) == "1" and code_set(r["subject"].get("path")) == "census")
        omissions = {"count": n, "keyItems": len(records), "writerRecheckDue": n * 100 > OMISSION_PCT * len(records)}
    hits = [o for o in items.values() if o["outcome"] == "hit"]
    unknown = sum(1 for d in set(disputed) if d not in items)
    if unknown:
        raise BadInput(f"disputed: {unknown} ids are not items of the key")
    kept = [i for i in items if i not in set(disputed)]
    recall = {"asRun": wilson(len(hits), len(records)),
              "withoutDisputed": wilson(sum(1 for i in kept if items[i]["outcome"] == "hit"), len(kept)) if disputed else None,
              "disputed": len(set(disputed))}
    by_kind: dict[str, Counter] = defaultdict(Counter)
    components = defaultdict(set)
    for r in records:
        components[r["name"]].add(r["impacted"]["path"].split("/")[0])
    spanning = {n for n, c in components.items() if len(c) > 1}
    for r in records:
        k = by_kind[r["name"].partition(":")[0]]
        k["items"] += 1
        k["hits"] += items[r["itemId"]]["outcome"] == "hit"
    group_only = group_only_hits(records, items, rows)
    why_verdict, why = verdict(items, fig, blocking, group_only)
    waiver = apply_waiver(waive, why_verdict, why, fig, sha_file(labels_path) if labels_path else None) if waive is not None else {}
    doc = {"schema": REPORT_SCHEMA, "mode": "gate" if gate_run else "dev", "snapshotId": run["snapshotId"],
           "names": len(components), "items": len(records), "hits": len(hits), "misses": len(records) - len(hits),
           "recall": recall,
           "hitsByAskedName": sum(1 for o in hits if o["by"] == "asked-name"),
           "hitsByUnresolvedGroupOnly": sum(1 for o in hits if o["by"] == "unresolved-group"),
           "missReasons": dict(sorted(Counter(o["reason"] for o in items.values() if o["outcome"] != "hit").items())),
           "byKind": {k: dict(v) for k, v in sorted(by_kind.items())},
           "namesSpanningComponents": {"names": len(spanning), "items": sum(1 for r in records if r["name"] in spanning),
                                       "hits": sum(1 for r in records if r["name"] in spanning and items[r["itemId"]]["outcome"] == "hit")},
           "listed": {"total": len(rows), "confirmed": sum(1 for r in rows if r["status"] == "confirmed"),
                      "possible": sum(1 for r in rows if r["status"] == "possible"), "inKey": sum(1 for r in rows if r["inKey"]),
                      "toLabel": sum(1 for r in rows if not r["inKey"]), "otherStatus": other, "realWithoutPathLine": refused_labels},
           "confirmedPrecision": fig and fig["confirmedPrecision"], "noise": fig and fig["noise"], "devOmissions": omissions,
           "groupMembers": group_members(run, rows, gate_run, group_seeds, set_functions), "groupOnly": group_only, "labelled": labelled, "fingerprint": fp, "blocking": blocking, "verdict": why_verdict, "reasons": why}
    doc.update(waiver)
    doc["_perItem"] = [{"itemId": r["itemId"], "name": r["name"], "qname": r["impacted"]["qname"], **items[r["itemId"]]} for r in records]
    if not gate_run:                                    # what builders may see: dev misses and dev-name false items
        doc["devMisses"] = sorted(({"name": r["name"], "qname": r["impacted"]["qname"], **items[r["itemId"]]}
                                   for r in records if items[r["itemId"]]["outcome"] != "hit"), key=lambda d: (d["name"], d["qname"]))
        doc["falseItems"] = sorted(({"name": r["name"], "qname": r["subject"].get("qname"), "status": r["status"], "distance": r["distance"]}
                                    for r in rows if fig and not r["real"]), key=lambda d: (d["name"], str(d["qname"])))
    return doc


# =============================================================================================
# CLI
# =============================================================================================

def _load_run(path: Path, key_sha: str) -> dict:
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(run, dict) or run.get("schema") != RUN_SCHEMA or not isinstance(run.get("answers"), dict) or "snapshotId" not in run:
        raise BadInput(f"run: not a {RUN_SCHEMA} file")
    if run.get("keySha256") != key_sha:
        raise G.Refusal("the run file is not the run of this key")
    return run


def _write(path: Path, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def _live(a) -> tuple[Any, Callable[[dict], Mapping] | None]:
    """The read-only snapshot, and for ``ask`` the engine's ask (``gate_run.make_ask`` over ``clients.common.Client``)."""
    from snapshot_export import RoRunner
    system = a.system or G.manifest_system(_CPG.parent) or "ccg"
    snap = G.StoreSnapshot(RoRunner(G.snapshot_graph(a.host, a.port, None, system)))
    if a.cmd != "ask":
        return snap, None
    import gate_run as R
    from clients.common import Client
    stamp = {"snapshotId": snap.snapshot_id(), "verdictLogOffset": 0, "verdictLogHash": G.EMPTY_VERDICT_LOG_HASH}
    inner = R.make_ask(Client(system, host=a.host, port=a.port), stamp=stamp,
                       in_graph=lambda req: snap.node_exists("ContractPoint", req["anchors"][0]["cpId"]))
    return snap, inner


def main(argv=None, *, snapshot=None, ask: Callable[[dict], Mapping] | None = None, manifest: Path | None = None, dev_key: Path | None = None,
         root: Path | None = None, git_state: Callable[[], tuple[str, bool]] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for verb in ("ask", "export", "score"):
        p = sub.add_parser(verb)
        p.add_argument("--key", required=True)
        p.add_argument("--out", required=True)
        if verb != "ask":
            p.add_argument("--run", required=True)
        if verb == "score":
            p.add_argument("--labels")
            p.add_argument("--disputed", help="itemIds (one per line), under the custodian area in the gate run: a recall figure without them is added")
            p.add_argument("--group-seeds", type=int, help="functions of the census set with a READS/WRITES edge to data:unresolved, counted on the gate build's store (reported)")
            p.add_argument("--set-functions", help="census=N,test=N,docs=N,other=N: the functions of each code set in the gate build's store (reported)")
            p.add_argument("--waive", action="append", help="noise=<decision-ref>:<num>/<den>:<labels sha256>: records a waiver of the census-noise gate when it is the only failing gate of a dev score, measured on those labels and no worse than num/den (never with --gate-run)")
            p.add_argument("--per-item", help="every key item's outcome, with its id (under the custodian area in the gate run)")
        p.add_argument("--gate-run", action="store_true")
        p.add_argument("--dev-result")
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int)
        p.add_argument("--system")
    a = ap.parse_args(argv)
    manifest, dev_key = Path(manifest or MANIFEST), Path(dev_key or DEV_KEY)
    key, out = Path(a.key), Path(a.out)
    run_path = Path(a.run) if a.cmd != "ask" else None
    labels = Path(a.labels) if a.cmd == "score" and a.labels else None
    disputed_path = Path(a.disputed) if a.cmd == "score" and a.disputed else None
    per_item = Path(a.per_item) if a.cmd == "score" and a.per_item else None
    try:
        report_out = out if a.cmd == "score" else None
        dev = guard(key, (run_path, labels, report_out), gate_run=a.gate_run, dev_result=Path(a.dev_result) if a.dev_result else None,
                    manifest=manifest, item_outputs=tuple(p for p in (disputed_path, per_item) if p) if a.cmd == "score" else (out,))
        records, key_sha = load_key(key), sha_file(key)
        run = _load_run(run_path, key_sha) if run_path else None
        if snapshot is None or (a.cmd == "ask" and ask is None):
            live_snap, live_ask = _live(a)
            snapshot, ask = snapshot or live_snap, ask or live_ask
        live_id = snapshot.snapshot_id()
        fp = fingerprint(root, git_state)
        require_dev_result(dev, live_id, dev_key, fp if a.gate_run else None)
        if run is not None and run["snapshotId"] != live_id:
            raise G.Refusal("the store's snapshot is not the run's")
        if a.cmd == "ask":
            if a.gate_run and (out.exists() or (key.parent / f"gate-run-{key_sha}.marker").exists()):
                raise G.Refusal("the held-out list is asked once: it was already asked")
            doc = {**ask_names(records, snapshot, ask), "keySha256": key_sha}
            if a.gate_run:                              # taken only once there are answers: a run that failed before this spent nothing
                G.first_run_marker(key.parent, key_sha, {"state": "asked", "snapshotId": live_id})
            _write(out, json.dumps(doc, sort_keys=True) + "\n")
            print(json.dumps({"names": len({r["name"] for r in records}), "asked": len(doc["answers"])}, sort_keys=True))
            return 0
        if a.cmd == "export":
            rows = export_for_labels(listed_items(records, run, snapshot)[0])
            _write(out, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
            print(json.dumps({"toLabel": len(rows)}, sort_keys=True))
            return 0
        if a.waive is not None and len(a.waive) > 1:
            raise BadInput("waive: given more than once")
        disputed = [l.strip() for l in disputed_path.read_text(encoding="utf-8").splitlines() if l.strip()] if disputed_path else []
        doc = score(records, run, snapshot, labels, gate_run=a.gate_run, disputed=disputed, fp=fp, group_seeds=a.group_seeds,
                    set_functions=parse_set_functions(a.set_functions) if a.set_functions else None,
                    waive=parse_waive(a.waive[0]) if a.waive else None)
        rows = doc.pop("_perItem")
        if per_item:
            _write(per_item, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        doc.update(keySha256=key_sha, runSha256=sha_file(run_path), labelsSha256=sha_file(labels) if labels else None)
        _write(out, json.dumps(doc, sort_keys=True, indent=1) + "\n")
        print(json.dumps({k: doc[k] for k in ("mode", "verdict", "reasons", "items", "hits", "misses", "listed")}, sort_keys=True))
        return 0 if doc["verdict"] in ("GO", WAIVED) else 1
    except G.Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except (BadInput, G.HarnessError, OSError, ValueError) as exc:
        kind = str(exc) if isinstance(exc, (BadInput, G.HarnessError)) else type(exc).__name__       # other messages may embed content
        print(f"BAD INPUT: {kind}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
