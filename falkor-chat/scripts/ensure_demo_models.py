#!/usr/bin/env python3
"""Ensure LM Studio has the storefront demo's models loaded before serving (K-066).

Run through `scripts/ensure_demo_models.sh` (which uses `server/.venv/bin/python`);
`scripts/start_demo.sh` calls it before launching uvicorn.

What it does, in order — every refusal happens before any load:

  1. Derives the demo's model set as the server resolves it, never from a copy:
     the chat model is the one that answers for `falkorchat.proof_defs.SALESPERSON_DEF` in
     `ws:$FALKORCHAT_WS_ID` (`modelconfig.shop_model`): the choice made with
     `set_shop_model.sh`, else the def's own model, else the overlay's `step` default.
     `query_graph_data`'s internal call uses the same one. `--model` checks another model
     without reading the workspace. The embedder is the overlay's `embedding` default
     (`FALKORCHAT_MODEL_CONFIG`). Both are resolved with the same `FALKORCHAT_OPENCODE_CONFIG`
     the server gets, so the LM Studio URL checked is the one the server will call.
     A chat model that is not on this machine or a private network is not in LM Studio: the
     rest is skipped with a notice (exit 0), the embedder included, because the storefront
     never embeds.
  2. Reads what is loaded: `GET <host>/api/v0/models` (portable, read-only). Unreachable,
     any HTTP error other than 404/405 (a sick LM Studio), or an answer cut off mid-body
     (`http.client.HTTPException`) -> stop (exit 1). A server
     that answers 404/405, a non-JSON body, or JSON without a `data` list is not LM Studio
     -> stop with exit 3, the one case where skipping this step (`DEMO_ENSURE_MODELS=0`)
     is legitimate.
  3. Refuses (exit 1, nothing loaded or unloaded) when:
       * any model OUTSIDE the demo set is loaded (e.g. `qwen/qwen3-4b-2507`, which the
         `:8200` agent-team server may be using) — the operator decides what to unload;
       * the chat model is loaded with a context length other than DEMO_CONTEXT_LENGTH
         (8192, the KV pool concurrent storefront turns share). The embedder's context is
         never a refusal: the API misreports it for embedding models (2048 for an instance
         `lms ps --json` shows at 8192), and step 6 checks it advisorily instead. GPU
         offload is not reported by the API or `lms ps`, so it is set at load only;
       * a demo model is still `loading` (wait and re-run).
  4. Nothing missing -> prints "nothing to load", exit 0 (idempotent; no CLI needed).
  5. Otherwise loads each missing model with the `lms` CLI at its own context —
     `lms load <id> -c <ctx> --gpu max --identifier <id> -y`, ctx = DEMO_CONTEXT_LENGTH
     (8192) for the chat model, EMBED_CONTEXT_LENGTH (2048) for the embedder — then
     re-reads the API
     (while a demo model still reports `loading`, every SETTLE_INTERVAL_S for up to
     SETTLE_S = 30 s; an override that isn't a finite number of seconds — > 0 for the
     interval, >= 0 for SETTLE_S — is a refusal) and stops unless the full set is loaded and nothing foreign appeared. `--identifier`
     makes a racing duplicate load fail instead of silently creating `<id>:2`.
  6. On every exit-0 path, checks the embedder's real context with `lms ps --json` and
     prints a WARNING (exit stays 0, nothing reloaded) when it is not EMBED_CONTEXT_LENGTH,
     with the operator's reload command. Advisory, not a refusal, because the embedder is
     shared (the `:8200` agent-team server embeds through it) and the storefront never
     embeds: at a larger context it only costs VRAM; at a smaller one an over-context
     input is truncated to its head on the LM Studio build probed in
     `docs/test-reports/embedder-context-report.md` (not rejected there — re-probe after an
     LM Studio/runtime update: upstream llama.cpp rejects instead), which degrades search
     recall for long messages but cannot break the demo. Refusing would force an unload of
     a model other servers use. No CLI, a bad LMS_CLI, `lms ps` unreadable, not exactly
     one instance with the embedder's identifier, or a non-integer context -> a note that
     it was not checked.

It NEVER runs `lms unload`, never reloads a loaded model, and never JIT-loads by
calling a model.

The CLI is found by configuration: `LMS_CLI` (path to `lms`/`lms.exe`) if set, else
`lms` then `lms.exe` on PATH. It is only needed when something must be loaded; when it
is absent the step stops with load-it-yourself instructions.

Exit codes: 0 = demo set loaded, nothing foreign, chat model at DEMO_CONTEXT_LENGTH (the
embedder's context is only advised on, step 6); 1 = refused or failed (message
says why and what to do); 2 = usage; 3 = the URL answered but is not LM Studio.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

_REPO_ROOT = Path(__file__).resolve().parents[1]  # .../falkor-chat
_SERVER_DIR = _REPO_ROOT / "server"
if str(_SERVER_DIR) not in sys.path:  # direct run outside the venv's own resolution
    sys.path.insert(0, str(_SERVER_DIR))

# The demo settings — the configuration measured in
# docs/test-reports/salesperson-single-model-fit-report.md (8192 is also the unified
# KV pool concurrent storefront turns share). The embedder sees one text at a time, so
# it gets its own, smaller context. 2048 (stakeholder, 2026-10-31; K-099) fits every
# input measured 2026-10-31 (ws:acme messages, ws:agent-team chunks); a longer message (a MAX_TEXT_LEN = 8,000
# message can be, e.g. URL-dense text) is left to K-100's per-message chunking. Measured in
# docs/test-reports/embedder-context-report.md: at 2048 one input is cut at ~9.7k chars of
# prose, ~8.0k of code, ~5.7k of URL-dense text; 2048 vs 4096 saves ~350 MiB of embedder
# VRAM and ~35% of the ministral paging.
DEMO_CONTEXT_LENGTH = 8192
EMBED_CONTEXT_LENGTH = 2048
DEMO_GPU = "max"

API_TIMEOUT_S = 5.0
PS_TIMEOUT_S = 30.0
LOAD_TIMEOUT_S = 300.0
# Post-load wait while a demo model still reports `loading` (env-overridable for tests,
# read by settle_config() when ensure() starts — never at import, so a bad value is a
# refusal rather than a traceback).
SETTLE_S = 30.0
SETTLE_INTERVAL_S = 1.0
SETTLE_ENV = "ENSURE_DEMO_MODELS_SETTLE_S"
SETTLE_INTERVAL_ENV = "ENSURE_DEMO_MODELS_SETTLE_INTERVAL_S"

PREFIX = "ensure_demo_models:"

# Only "no such route" means another provider; any other HTTP error is a sick LM Studio,
# which must not be offered the bypass.
NOT_LMSTUDIO_HTTP_CODES = frozenset({404, 405})
_BYPASS_HINT = ("(the ensure step needs LM Studio's /api/v0; set DEMO_ENSURE_MODELS=0 in "
                "start_demo.sh to skip it for another provider)")


class Refusal(Exception):
    """A stop with an operator-facing message; nothing was unloaded."""

    exit_code = 1


class NotLMStudio(Refusal):
    """The URL answered, but without LM Studio's `/api/v0` — the only case where
    skipping the step (`DEMO_ENSURE_MODELS=0`) is the right advice."""

    exit_code = 3


class HostedModel(Exception):
    """The shop's model is not in LM Studio, so there is nothing to ensure."""


@dataclass(frozen=True)
class DemoSet:
    api_root: str            # e.g. http://localhost:1234 (no /v1)
    chat: tuple[str, ...]    # LM Studio model ids whose context is enforced
    embedding: str

    @property
    def all_ids(self) -> tuple[str, ...]:
        return (*self.chat, self.embedding)

    def context_for(self, model_id: str) -> int:
        """The context a model is loaded at: the embedder's own, else the chat pool's."""
        return EMBED_CONTEXT_LENGTH if model_id == self.embedding else DEMO_CONTEXT_LENGTH


def _say(msg: str) -> None:
    print(f"{PREFIX} {msg}", flush=True)


# ── 1. derive the demo set from its owners ─────────────────────────────────────────

def derive_demo_set(model: str | None = None) -> DemoSet:
    """The set for `model`, or for the model the server would use in the shop's workspace.
    Raises `HostedModel` for one that is not in LM Studio."""
    try:
        from falkorchat import db
        from falkorchat.modelconfig import GraphWorkspaceOverrides, ModelGateway, shop_model
        from falkorchat.proof_defs import SALESPERSON_DEF
        from falkorchat.repository import Repository
        from falkorchat.spend import is_local_address
    except Exception as exc:  # noqa: BLE001 — surfaced verbatim to the operator
        raise Refusal(f"cannot import falkorchat to derive the demo models: {exc!r}")

    try:
        gateway = ModelGateway.from_env(
            workspace_overrides=GraphWorkspaceOverrides(Repository(db.LazyFalkorDB()))
        )
        if model is not None:
            chat_model = gateway.resolve("step", requested=model)
        else:
            chat_model = shop_model(
                gateway, SALESPERSON_DEF["steps"], ws=os.environ.get("FALKORCHAT_WS_ID") or "demo"
            )
        hosted = [m.ref for m in chat_model.chain if not is_local_address(m.base_url)]
        if hosted:
            raise HostedModel(", ".join(hosted))
        embedding = gateway.resolve("embedding")
    except HostedModel:
        raise
    except Exception as exc:  # noqa: BLE001
        raise Refusal(
            f"cannot resolve the demo models through ModelGateway: {exc}\n"
            "  Check FALKORCHAT_OPENCODE_CONFIG / FALKORCHAT_MODEL_CONFIG, and that FalkorDB\n"
            "  runs and holds the shop's workspace (FALKORCHAT_WS_ID, default demo)."
        )

    chat: list[str] = []
    roots: set[str] = set()
    for res in (chat_model, embedding):
        if len(res.chain) != 1:
            raise Refusal(
                f"kind {res.kind!r} resolves to a {len(res.chain)}-model fallback chain "
                f"({', '.join(r.ref for r in res.chain)}); this step only ensures single models"
            )
        primary = res.primary
        parsed = urlparse(primary.base_url)
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[: -len("/v1")]
        roots.add(f"{parsed.scheme}://{parsed.netloc}{path}")
        if res is not embedding and primary.model not in chat:
            chat.append(primary.model)
    if len(roots) != 1:
        raise Refusal(f"demo models resolve to more than one server: {sorted(roots)}")
    return DemoSet(api_root=roots.pop(), chat=tuple(chat), embedding=embedding.primary.model)


def _env_seconds(name: str, default: float, *, allow_zero: bool) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise Refusal(f"{name}={raw!r} is not a finite number of seconds {bound} — "
                      f"fix or unset it (default {default:g}) and re-run.")
    return value


def settle_config() -> tuple[float, float]:
    """(SETTLE_S, SETTLE_INTERVAL_S) from the env, or a Refusal naming the bad knob.
    A typo'd knob refuses (exit 1) rather than falling back to a default: the knobs are
    test seams nobody sets on an operator path, so refusing costs a real bring-up nothing,
    while a silent default would hide the typo (and NaN would make the wait unbounded)."""
    return (_env_seconds(SETTLE_ENV, SETTLE_S, allow_zero=True),
            _env_seconds(SETTLE_INTERVAL_ENV, SETTLE_INTERVAL_S, allow_zero=False))


# ── 2. read what is loaded ─────────────────────────────────────────────────────────

def read_models(api_root: str) -> list[dict]:
    url = f"{api_root}/api/v0/models"
    try:
        with urllib.request.urlopen(url, timeout=API_TIMEOUT_S) as resp:
            try:
                body = json.load(resp)
            except ValueError:  # reachable, but not JSON (e.g. an HTML catch-all host)
                raise NotLMStudio(f"{url} answered with a body that is not JSON — "
                                  f"is this an LM Studio server? {_BYPASS_HINT}")
    except urllib.error.HTTPError as exc:
        if exc.code in NOT_LMSTUDIO_HTTP_CODES:  # no such route: another provider
            raise NotLMStudio(f"{url} answered HTTP {exc.code} — is this an LM Studio "
                              f"server? {_BYPASS_HINT}")
        raise Refusal(f"LM Studio answered HTTP {exc.code} at {url} — check its server log "
                      "(Developer tab), then re-run.")
    except (urllib.error.URLError, OSError) as exc:
        raise Refusal(
            f"LM Studio API unreachable at {url}: {exc}\n"
            "  The URL is the lmstudio baseURL in FALKORCHAT_OPENCODE_CONFIG"
            f" ({os.environ.get('FALKORCHAT_OPENCODE_CONFIG', '<unset>')}).\n"
            "  Fix: point it at a reachable LM Studio — e.g. on a box whose shared opencode.json\n"
            "  is stale, create $HOME/.config/opencode/opencode.local.json with a reachable\n"
            "  baseURL (the bring-up scripts pick it up when the env var is unset), or\n"
            "  export FALKORCHAT_OPENCODE_CONFIG=$HOME/.config/opencode/opencode.local.json\n"
            "  — or start LM Studio's server (Developer tab, or `lms server start`)."
        )
    except http.client.HTTPException as exc:
        # After the OSError clause on purpose: RemoteDisconnected is both a BadStatusLine
        # and a ConnectionResetError, and a connection closed before any answer is the
        # wrong-URL symptom, so it must get the "unreachable" fix hint above. What lands
        # here answered and then broke the exchange (IncompleteRead: body shorter than
        # Content-Length; BadStatusLine: not an HTTP status line). Not proof of "not LM
        # Studio", so never the bypass.
        raise Refusal(f"the answer from {url} was cut off or malformed ({exc!r}) — if this is "
                      "LM Studio, check its server log (Developer tab), then re-run.")
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        raise NotLMStudio(f"{url} returned an unexpected body (no 'data' list) — is this an "
                          "LM Studio server?")
    bad = [m for m in data if not (isinstance(m, dict) and isinstance(m.get("id"), str))]
    if bad:
        raise Refusal(f"{url} returned {len(bad)} malformed model entr(y/ies), e.g. {bad[0]!r}")
    return data


def loaded_models(models: list[dict]) -> dict[str, dict]:
    """Every instance that is not `not-loaded` (so `loading` counts as present)."""
    return {m["id"]: m for m in models if m.get("state") != "not-loaded"}


def check_refusals(demo: DemoSet, loaded: dict[str, dict]) -> None:
    problems: list[str] = []
    foreign = sorted(set(loaded) - set(demo.all_ids))
    if foreign:
        problems.append(
            "model(s) outside the demo set are loaded: " + ", ".join(foreign) + "\n"
            "    They would compete for the GPU with the demo's models. This step never unloads;\n"
            "    if nothing needs them (the :8200 agent-team server may be using qwen), unload\n"
            "    them yourself, e.g.:  "
            + "  ".join(f"lms unload {fid}" for fid in foreign)
        )
    for mid in demo.all_ids:
        if loaded.get(mid, {}).get("state") == "loading":
            problems.append(f"{mid} is still loading — wait for it to finish and re-run.")
    for cid in demo.chat:
        inst = loaded.get(cid)
        if inst is None or inst.get("state") == "loading":
            continue
        ctx = inst.get("loaded_context_length")
        if ctx != DEMO_CONTEXT_LENGTH:
            problems.append(
                f"{cid} is loaded with context {ctx}, not the demo's {DEMO_CONTEXT_LENGTH}.\n"
                "    This step never reloads; unload it yourself and re-run:\n"
                f"      lms unload {cid}"
            )
    if problems:
        raise Refusal("refusing to continue:\n  - " + "\n  - ".join(problems))


# ── 5. load what is missing ────────────────────────────────────────────────────────

def load_args(model_id: str, context_length: int) -> list[str]:
    return [
        "load", model_id,
        "-c", str(context_length),
        "--gpu", DEMO_GPU,
        "--identifier", model_id,
        "-y",
    ]


def find_cli() -> str | None:
    configured = os.environ.get("LMS_CLI")
    if configured:
        if os.path.isfile(configured) and os.access(configured, os.X_OK):
            return configured
        raise Refusal(f"LMS_CLI={configured} is not an executable file")
    return shutil.which("lms") or shutil.which("lms.exe")


def manual_instructions(demo: DemoSet, missing: list[str]) -> str:
    cmds = "\n".join(f"      lms {' '.join(load_args(m, demo.context_for(m)))}" for m in missing)
    contexts = ", ".join(f"{m} {demo.context_for(m)}" for m in missing)
    return (
        "  Load them yourself, then re-run:\n"
        f"{cmds}\n"
        f"  (or in the LM Studio app: context length {contexts}; GPU offload max).\n"
        "  To let this step load them, point LMS_CLI at the lms CLI\n"
        "  (e.g. LMS_CLI=/mnt/c/Users/<you>/.lmstudio/bin/lms.exe under WSL) or put lms on PATH."
    )


def check_embedder_context(demo: DemoSet, cli: str | None) -> None:
    """Step 6: advisory check of the embedder's real context via `lms ps --json` (the
    API misreports it). Never refuses, never reloads — see the module docstring."""
    want = EMBED_CONTEXT_LENGTH
    if cli is None:
        _say(f"embedder context not checked (no lms CLI); it should be {want}")
        return
    try:
        proc = subprocess.run([cli, "ps", "--json"], capture_output=True, text=True,
                              timeout=PS_TIMEOUT_S)
        instances = json.loads(proc.stdout) if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        instances = None
    if not isinstance(instances, list):
        _say(f"embedder context not checked (`lms ps --json` unreadable); it should be {want}")
        return
    ctxs = [i.get("contextLength") for i in instances
            if isinstance(i, dict) and i.get("identifier") == demo.embedding]
    if len(ctxs) != 1:
        _say(f"embedder context not checked (`lms ps --json` lists {len(ctxs)} instance(s) "
             f"identified {demo.embedding}); it should be {want}")
        return
    ctx = ctxs[0]
    if not isinstance(ctx, int) or isinstance(ctx, bool):
        _say(f"embedder context not checked (`lms ps --json` contextLength {ctx!r}); "
             f"it should be {want}")
        return
    if ctx == want:
        _say(f"embedder context {ctx} (lms ps)")
        return
    effect = ("only costs VRAM" if ctx > want else
              f"longer inputs lose all but their first {ctx} tokens on the LM Studio build "
              "probed in falkor-chat/docs/test-reports/embedder-context-report.md")
    print(
        f"{PREFIX} WARNING: {demo.embedding} is loaded with context {ctx}, not {want} "
        f"({effect}).\n"
        "  This step never reloads, and other servers (the :8200 agent-team server) may be\n"
        "  using it. When nothing is, reload it yourself:\n"
        f"      lms unload {demo.embedding} && lms {' '.join(load_args(demo.embedding, want))}",
        file=sys.stderr, flush=True,
    )


def _settle_after_load(demo: DemoSet, settle_s: float, interval_s: float) -> dict[str, dict]:
    """Re-read until no demo model reports `loading` (whether LM Studio's API can still
    say so after `lms load` returns is unknown), up to SETTLE_S; a model still `loading`
    then is refused by check_refusals. Post-load only: before a load, `loading` means
    someone else's load is in flight, and that stays an immediate refusal."""
    deadline = time.monotonic() + settle_s
    while True:
        after = loaded_models(read_models(demo.api_root))
        busy = [mid for mid in demo.all_ids if after.get(mid, {}).get("state") == "loading"]
        if not busy or time.monotonic() >= deadline:
            return after
        _say("waiting for " + ", ".join(busy) + " to finish loading")
        time.sleep(interval_s)


def ensure(demo: DemoSet) -> int:
    settle_s, interval_s = settle_config()
    _say(f"demo models: chat={', '.join(demo.chat)}  embedding={demo.embedding}  "
         f"(LM Studio at {demo.api_root})")
    loaded = loaded_models(read_models(demo.api_root))
    check_refusals(demo, loaded)

    missing = [mid for mid in demo.all_ids if mid not in loaded]
    if not missing:
        _say("both demo models loaded, chat model at the demo context — nothing to load "
             "(embedder context checked below)")
        try:
            cli = find_cli()
        except Refusal as exc:  # a bad LMS_CLI only blocks loads, not a ready demo
            _say(f"embedder context not checked: {exc}")
        else:
            check_embedder_context(demo, cli)
        return 0

    _say("not loaded: " + ", ".join(missing))
    cli = find_cli()
    if cli is None:
        raise Refusal("the lms CLI was not found (LMS_CLI unset, no lms/lms.exe on PATH).\n"
                      + manual_instructions(demo, missing))

    for mid in missing:
        args = [cli, *load_args(mid, demo.context_for(mid))]
        _say("loading (can take a minute): " + " ".join(args))
        try:
            proc = subprocess.run(args, capture_output=True, text=True, timeout=LOAD_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise Refusal(f"`lms load {mid}` did not complete: {exc}\n" + manual_instructions(demo, [mid]))
        if proc.returncode != 0:
            tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-5:])
            raise Refusal(f"`lms load {mid}` exited {proc.returncode}:\n{tail}\n"
                          + manual_instructions(demo, [mid]))

    # Re-read: catches a CLI wired to a different LM Studio than the server's URL, and a
    # load that evicted something.
    after = _settle_after_load(demo, settle_s, interval_s)
    still_missing = [mid for mid in demo.all_ids if mid not in after]
    if still_missing:
        raise Refusal(
            "after loading, the LM Studio API at "
            f"{demo.api_root} still does not list as loaded: {', '.join(still_missing)}.\n"
            "  Is the lms CLI driving the same LM Studio instance as that URL?"
        )
    check_refusals(demo, after)
    _say("loaded: " + ", ".join(missing) + " — demo models ready")
    check_embedder_context(demo, cli)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ensure LM Studio has the storefront demo's models loaded (never unloads).",
    )
    parser.add_argument("--print-set", action="store_true",
                        help="print the derived demo model set and LM Studio URL, then exit")
    parser.add_argument("--model", metavar="PROVIDER/MODEL",
                        help="check this chat model instead of the shop's own")
    args = parser.parse_args(argv)
    try:
        demo = derive_demo_set(args.model)
        if args.print_set:
            print(json.dumps({"api_root": demo.api_root, "chat": list(demo.chat),
                              "embedding": demo.embedding}))
            return 0
        return ensure(demo)
    except HostedModel as hosted:
        if args.print_set:
            print(json.dumps({"api_root": None, "chat": str(hosted).split(", "),
                              "embedding": None}))
        else:
            _say(f"the shop's model {hosted} is not in LM Studio — LM Studio checks skipped "
                 "(the storefront never embeds)")
        return 0
    except Refusal as exc:
        print(f"{PREFIX} ERROR: {exc}", file=sys.stderr, flush=True)
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())
