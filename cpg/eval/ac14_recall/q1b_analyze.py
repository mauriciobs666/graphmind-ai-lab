"""QA-side denominators of a ``score.py --run`` result (Q1b report sections 1 and 5): pairs, distinct (file, function) tests, per component,
W-any / W-only, M1 to M5. Offline: reads a sample directory and the recorded score JSON, no store. Not part of the frozen chain.

    .venv/bin/python eval/ac14_recall/q1b_analyze.py SAMPLE_DIR SCORE_JSON
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import score as sc  # noqa: E402


def analyze(sample: str, d: dict[str, Any]) -> dict[str, Any]:
    fns, removed = sc.load_sample(sample)
    pairs = sum(len(f["truth"]) for f in fns)
    distinct = {(f["comp"], k) for f in fns for k in f["truth"]}
    per: dict[str, list] = {}
    for f in fns:
        per.setdefault(f["comp"], [0, set()])
        per[f["comp"]][0] += len(f["truth"])
        per[f["comp"]][1] |= set(f["truth"])
    miss = d["misses"]

    def cnt(cls):
        return [m for m in miss if m["class"] == cls]

    def dmiss(rows):
        return {(m["comp"], (m["test"].split("::")[0], m["test"].split("::")[-1])) for m in rows}
    C, N, U = cnt("C"), cnt("N"), cnt("U")
    out = {
        "functions": len(fns), "truthPairs": pairs, "distinctTruthTests": len(distinct), "removedAsBaselineFailures": removed,
        "perComponentPairs": {c: v[0] for c, v in sorted(per.items())}, "perComponentDistinctTests": {c: len(v[1]) for c, v in sorted(per.items())},
        "classes": {"C": len(C), "N": len(N), "U": len(U)},
        "distinctMissingTests": {"C": len(dmiss(C)), "N": len(dmiss(N)), "U": len(dmiss(U))},
        "C_over_pairs": len(C) / pairs, "CN_over_pairs": (len(C) + len(N)) / pairs,
        "C_over_distinctTests": len(dmiss(C)) / len(distinct), "CN_over_distinctTests": len(dmiss(C) | dmiss(N)) / len(distinct),
        "perComponent": {},
        "W_any": d["M3"]["wAny"], "W_only": d["M3"]["wOnly"],
        "M1": d["M1"], "M2": d["M2"], "M3": d["M3"], "M4": d["M4"], "M5": d.get("M5"),
        "unattributedChildren": d.get("unattributedChildren"), "keyMerges": d.get("keyMerges", {}).get("count"),
        "nodeidsWithoutFacts": d.get("nodeidsWithoutFacts"), "labelSets": d["labelSets"], "nByStateCoupledAlone": d.get("nByStateCoupledAlone"),
    }
    for c, s in d["bySuite"].items():
        out["perComponent"][c] = {
            "truth": s["truthTests"], "listed": s["listed"], "missing": s["missing"], "classes": s["classes"],
            "C_share": s["M3"]["cShare"], "CN_share": s["M3"]["cPlusNShare"], "W_any": s["M3"]["wAny"], "W_only": s["M3"]["wOnly"],
            "M2": s["M2"]["recall"], "labelSets": s["labelSets"]}
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as fh:
        print(json.dumps(analyze(argv[0], json.load(fh)), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
