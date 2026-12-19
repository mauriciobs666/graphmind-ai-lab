"""The default-bytes digests of U1 (``docs/plans/connected-code-graph-p3-tests-recall.md`` §2.1): every planted answer, JSON bytes and Markdown, asked without a window. The golden file
``tests/golden/window-default-digests.json`` was captured from the code BEFORE the window existed; an absent window must keep every digest.

U2c: recipe.queries text of coverage_runs changed at U2c: 35 test-map/review digests re-pinned; impact/depends-on and all test-answer Markdown unchanged.
U3: the planted runs carry no counts, so every test answer gained the ``test-evidence-not-measured`` notice and its unknown-process line: the 35 test-answer JSON and 35 Markdown digests re-pinned (70); the 20 impact/depends-on digests are unchanged.
D-9 U3 n1: the notice text says "may say" (a run with 0 unmeasured process tests and no fixture count prints no line): the 35 test-answer Markdown digests re-pinned, the 35 JSON and the 20 impact/depends-on digests unchanged."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from engine_answer_helpers import hid
from test_ac14_planted import CASES, load_world
from tests_map_helpers import MapReader, sym_anchor

from ccg import answer
from ccg.engine import answer_build as AB
from ccg.engine import tests_map as TM
from ccg.render import render_markdown

GOLDEN = Path(__file__).parent / "golden" / "window-default-digests.json"
IMPACT_ANCHORS = ("hub_target", "hub_mid", "measured_fn", "ping", "pr_target")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def digests() -> dict[str, str]:
    g, ids_, _ = load_world()
    out: dict[str, str] = {}
    for case, i, req in CASES:
        doc = TM.build_test_answer(MapReader(g), [sym_anchor(g, ids_, n) for n in req["anchors"]], question=req["useCase"])
        out[f"{case}-{i}:json"] = _sha(answer.dumps(doc))
        out[f"{case}-{i}:markdown"] = _sha(render_markdown(doc).encode())
    for name in IMPACT_ANCHORS:
        for question in ("impact", "depends-on"):
            doc = AB.build_answer(MapReader(g), sym_anchor(g, ids_, name), question=question)
            out[f"{question}:{name}:json"] = _sha(answer.dumps(doc))
            out[f"{question}:{name}:markdown"] = _sha(render_markdown(doc).encode())
    return out


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(digests(), indent=1, sort_keys=True) + "\n")
