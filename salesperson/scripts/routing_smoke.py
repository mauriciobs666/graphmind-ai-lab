#!/usr/bin/env python3
"""K-066 U3 Q1 routing smoke: per language, one fresh storefront session that asks the
three catalog questions meant to steer the `assistant` toward `query_graph_data`
(an aggregate, a superlative, and golden pair `nlq-12`'s compound filter).

Reuses `language_salience_probe.run_participant` (same join/post/poll/read plumbing,
one flushed JSONL line per turn) with Q1's scripted turns instead of the TP-007 ones.
Languages run one after another (not concurrently), so a miss is attributable to the
model, not to concurrency. Snapshots `/api/v0/models` (loaded) before and after.

Which tool answered is read afterwards from `Message.toolsUsed` in the workspace given with --ws (plan §7 Q1).

    python3 routing_smoke.py --out q1.jsonl [--languages en,pt-BR,es]

The model, the budget and the records of the run: see `live_run.py`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import language_salience_probe as probe  # noqa: E402
import live_run  # noqa: E402

PROMPTS = {
    "en": [
        "How many products do you have in Wearables?",
        "What's your cheapest product?",
        "Show me Wearables products that cost under $200.",
    ],
    "pt-BR": [
        "Quantos produtos vocês têm na categoria Wearables?",
        "Qual é o produto mais barato de vocês?",
        "Mostre-me produtos da categoria Wearables que custam menos de US$ 200.",
    ],
    "es": [
        "¿Cuántos productos tienen en la categoría Wearables?",
        "¿Cuál es su producto más barato?",
        "Muéstrame productos de la categoría Wearables que cuesten menos de 200 dólares.",
    ],
}


def main(argv: list[str] | None = None, *, request=None, graph=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--lmstudio-url", default="http://localhost:1234")
    ap.add_argument("--languages", default="en,pt-BR,es")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="after a stop: go on with the languages not in --out")
    ap.add_argument("--turn-wait-ceiling", type=float, default=probe.DEFAULT_TURN_WAIT_CEILING_S)
    live_run.add_arguments(ap)
    a = ap.parse_args(argv)
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0 and not a.resume:
        print(f"error: {a.out} exists; pass --resume to continue it", file=sys.stderr)
        return 2
    return live_run.exit_code(lambda: run(a, request, graph))


def run(a: argparse.Namespace, request=None, graph=None) -> int:
    languages = [s.strip() for s in a.languages.split(",") if s.strip()]
    run_id = uuid.uuid4().hex
    with live_run.LiveRun(a, resume=a.resume, request=request, graph=graph) as live:
        start = probe.next_trial_index(a.out)
        w = probe.JsonlWriter(a.out)
        try:
            w.write({"type": "run_start", "run_id": run_id, "at": probe.now_iso(),
                     "epoch_ms": int(time.time() * 1000), "lmstudio_pre": probe.lmstudio_snapshot(a.lmstudio_url)})
            for i, lang in list(enumerate(languages))[start:]:
                probe.play_trial(live, a, run_id, i, [lang], PROMPTS[lang], w)
            w.write({"type": "run_end", "run_id": run_id, "at": probe.now_iso(),
                     "lmstudio_post": probe.lmstudio_snapshot(a.lmstudio_url)})
        finally:
            w.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
