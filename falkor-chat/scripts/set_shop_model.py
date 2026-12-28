#!/usr/bin/env python3
"""Choose the model of the shop's agent for one workspace (cyber-storefront plan §3.8).

Run through `scripts/set_shop_model.sh`. The choice is the workspace's `agentModelOverride`,
which wins over the workflow's own model and over the overlay's default. The workspace's
other overrides (guard, embedding, responder) are kept: `write_model_overrides` replaces all
four, so they are read first and written back.

`--check` is what `start_demo.sh` asks. On standard output it prints exactly
`model=<ref>` and `turn_workers=<n>`, or nothing and exits 1.

Exit codes: 0 done, 1 refused (the message says what to do), 2 usage.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from redis.exceptions import RedisError, ResponseError  # noqa: E402

from falkorchat import config, db  # noqa: E402
from falkorchat.modelconfig import (  # noqa: E402
    GraphWorkspaceOverrides,
    ModelConfigError,
    ModelGateway,
    ModelResolutionError,
    ResolvedModel,
    shop_model,
)
from falkorchat.proof_defs import SALESPERSON_DEF  # noqa: E402
from falkorchat.repository import Repository  # noqa: E402
from falkorchat.spend import is_local_address  # noqa: E402

# How many turns run at once. A local model is taken for one in LM Studio, whose 8,192 tokens
# of context are shared by all calls (salesperson-cart-product-id-rca.md DEF-1); a hosted one
# has no such pool. 16 turns keep the wait of 50 visitors short; what they send to the provider
# in a minute depends on how often they write, not on this number (plan R4).
LOCAL_TURN_WORKERS = 2
HOSTED_TURN_WORKERS = 16


class Refusal(Exception):
    """A stop with a message for the operator. Nothing was changed."""


def workspace() -> str:
    """The shop's workspace, by default the one `start_demo.sh` serves."""
    ws = os.environ.get("FALKORCHAT_WS_ID") or "demo"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", ws):
        raise Refusal(
            f"FALKORCHAT_WS_ID={ws[:120]!r} is not a workspace id (a bare one, like 'demo')"
        )
    return ws


def read_overrides(repo: Repository, ws: str) -> dict[str, str | None]:
    try:
        return repo.read_model_overrides(ws)
    except ResponseError as exc:
        if "empty key" not in str(exc):
            raise
        raise Refusal(
            f"ws:{ws} does not exist. Create it first:\n"
            f"  EMBEDDING_DIM=1024 falkor-chat/scripts/create_workspace.sh {ws}\n"
            f"Then choose the shop's model:\n  {_command(ws, '<provider/model>')}"
        ) from exc


def is_paid(model: ResolvedModel) -> bool:
    """As the spending record sees it: whatever is not on this machine or a private network."""
    return not is_local_address(model.base_url)


def _command(ws: str, args: str) -> str:
    prefix = "" if ws == "demo" else f"FALKORCHAT_WS_ID={ws} "
    return f"{prefix}falkor-chat/scripts/set_shop_model.sh {args}"


def _no_price(model: ResolvedModel) -> str:
    return (
        f"{model.ref} is not on this machine and has no known price, so what it costs would "
        f"not be known. Add models.{model.ref}.price to {config.MODEL_CONFIG_PATH}, in US "
        'dollars per million tokens: {"input": ..., "output": ...}'
    )


def _choose(gateway: ModelGateway, repo: Repository, ws: str, ref: str) -> None:
    if not re.fullmatch(r"[!-.0-~]+/[!-~]+", ref) or len(ref) > 200:
        raise Refusal(f"{ref[:220]!r} is not a model: it must be <provider>/<model>")
    [model] = gateway.resolve("step", requested=ref).chain  # refuses an unknown provider
    before = read_overrides(repo, ws)
    _write(repo, ws, before, ref)
    print(f"The shop's agent in ws:{ws} uses {ref} from its next turn "
          f"(before: {before['agentModel'] or 'no model chosen'}).")
    if is_paid(model) and model.price is None:
        print(f"WARNING: {_no_price(model)}. start_demo.sh refuses it until then.",
              file=sys.stderr)


def _clear(repo: Repository, ws: str) -> None:
    before = read_overrides(repo, ws)
    if before["agentModel"] is None:
        print(f"Nothing to clear: no model was chosen for the shop in ws:{ws}.")
        return
    _write(repo, ws, before, None)
    print(f"The choice of {before['agentModel']} for the shop in ws:{ws} is cleared. "
          "start_demo.sh needs a new one.")


def _write(
    repo: Repository, ws: str, before: dict[str, str | None], agent: str | None
) -> None:
    repo.write_model_overrides(
        ws, agent=agent, guard=before["guardModel"], embedding=before["embeddingModel"],
        responder=before["responderModel"], at=int(time.time() * 1000), by="set_shop_model",
    )


def _show(gateway: ModelGateway, repo: Repository, ws: str) -> None:
    chosen = read_overrides(repo, ws)["agentModel"]
    if chosen is None:
        print(f"No model is chosen for the shop in ws:{ws}.")
    answering = shop_model(gateway, SALESPERSON_DEF["steps"], ws=ws)
    names = ", then ".join(m.ref for m in answering.chain)
    if chosen is None:
        print(f"A server started by hand would use {names}. To choose one:\n"
              f"  {_command(ws, '<provider/model>')}")
        return
    print(f"The shop's agent in ws:{ws} uses {names}.")
    for model in answering.chain:
        if is_paid(model):
            price = model.price and f"US${model.price.input} / US${model.price.output}"
            print(f"  {model.ref}: paid, per million tokens in / out: {price or 'not known'}")


def _check(gateway: ModelGateway, repo: Repository, ws: str) -> None:
    if read_overrides(repo, ws)["agentModel"] is None:
        raise Refusal(
            f"no model is chosen for the shop in ws:{ws}, and the default one serves every "
            f"workflow. Choose one, then start again:\n  {_command(ws, '<provider/model>')}"
        )
    chain = shop_model(gateway, SALESPERSON_DEF["steps"], ws=ws).chain
    if len(chain) != 1:
        raise Refusal(
            f"the choice for the shop in ws:{ws} is a chain of models "
            f"({', '.join(m.ref for m in chain)}). Choose one:\n"
            f"  {_command(ws, '<provider/model>')}"
        )
    [model] = chain
    if is_paid(model) and model.price is None:
        raise Refusal(_no_price(model))
    print(f"model={model.ref}")
    print(f"turn_workers={HOSTED_TURN_WORKERS if is_paid(model) else LOCAL_TURN_WORKERS}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="set_shop_model.sh", description="Choose the model of the shop's agent."
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("model", nargs="?", metavar="provider/model")
    what.add_argument("--show", action="store_true", help="what is chosen, and what answers")
    what.add_argument("--clear", action="store_true", help="remove the choice")
    what.add_argument("--check", action="store_true", help="for start_demo.sh")
    args = parser.parse_args(argv)
    try:
        ws = workspace()
        repo = Repository(db.LazyFalkorDB())
        if args.clear:
            _clear(repo, ws)
            return 0
        gateway = ModelGateway.from_env(workspace_overrides=GraphWorkspaceOverrides(repo))
        if args.show:
            _show(gateway, repo, ws)
        elif args.check:
            _check(gateway, repo, ws)
        else:
            _choose(gateway, repo, ws, args.model)
    except db.FalkorDBUnreachableError as exc:
        print(f"ERROR: cannot read ws:{ws}: {exc}", file=sys.stderr)
        return 1
    except (Refusal, ModelConfigError, ModelResolutionError, RedisError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
