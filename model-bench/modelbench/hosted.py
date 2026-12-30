"""Hosted runs through the gateway's simple key mode (docs/plans/simple-hosted-key.md §3.4).

The one module that imports `llmgateway`, and only `run --hosted-model` and `confirm-content` import
this one: a local run needs no gateway and stays standalone. The gateway reads the key for every
call and sends it; model-bench reads it only to take it out of a reply (`_KeyFilter`).
"""

from __future__ import annotations

import contextlib
import os
import platform
import re
import resource
import secrets
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from llmgateway.keyholder import scrub
from llmgateway.simplekey import (
    MODEL,
    PRICE_VERSION,
    AgentSessionRefused,
    HostedStopped,
    KeyMissing,
    KeyUnsafe,
    SimpleKeyClient,
    confirm_content,
    format_usd,
    is_confirmed,
    parse_usd,  # noqa: F401  (`cli.py`, which may not import the gateway, reads `--limit-usd` by it)
    read_key,
    refuse_in_agent_session,
    spend_path,
)
from llmgateway.spend import SpendUnreadable, run_figures

import modelbench
from modelbench.convo import Conversation, PromptConfig
from modelbench.fingerprint import HOSTED_UNKNOWN, Fingerprint
from modelbench.lmstudio import ChatResult, LMStudioCallFailed, ModelInfo, ResidentModel
from modelbench.missed import printable
from modelbench.packs import (
    Pack,
    PackConfigError,
    _pack_relative_paths,
    derive_call_surface,
    load_pack,
    validate_pack,
)
from modelbench.results import BENCH_SCHEMA_VERSION, ItemReplies, Reply, RunResult
from modelbench.runner import (
    DispatchFailureDisclosure,
    RunConfig,
    RunRefused,
    _drive_conversations,
    _drive_single_call_items,
    _load_item_scorer,
    _resolve_request_timeout,
    _utc_stamp,
)
from modelbench.stats import Basis

COMPONENT = "model-bench"
PROVIDER = "anthropic"

#: The stop reasons of a reply that is whole. Any other one, an unknown or missing one included,
#: counts as cut off: it must never be scored as a wrong answer.
WHOLE_REPLY: frozenset[str] = frozenset({"end_turn", "tool_use", "stop_sequence", "refusal"})

#: The `HostedStopped` reasons found before an attempt is sent. With no call of the run in the
#: spending record they are a refusal (exit 4); otherwise, and for every other reason, a failure
#: during the run (exit 3). The gateway writes a call's row before it sends the call.
_NOTHING_SENT: frozenset[str] = frozenset(
    {"key-missing", "test-key", "key-unsafe", "not-recorded"}
    | {"run-limit", "month-limit", "limits-not-set", "limits-unreadable"}
)
#: The stop reasons after which the replies already paid for are written down for the owner.
_REPLIES_KEPT: frozenset[str] = frozenset({"run-limit", "month-limit"})

#: What the owner does, for the reasons whose own message does not say it.
_REMEDY: Mapping[str, str] = {
    "key-unsafe": "The owner saves the key again with `llm-gateway/bin/simple-key key`.",
    "key-rejected": "The owner saves a working key with `llm-gateway/bin/simple-key key`.",
    "no-credit": "The owner adds credit or raises the limit at Anthropic, then runs again.",
    "temporary": "Run the pack again later.",
}

#: The most progress lines of a run.
_PROGRESS_LINES = 20

#: The drivers ask for a catalog entry and read only its `id`. Neither this nor the residency
#: answer is ever stored: the hosted profile forbids those fields.
_AS_MODEL_INFO = ModelInfo(
    id=MODEL,
    object="model",
    type="llm",
    publisher=PROVIDER,
    arch="",
    compatibility_type="",
    quantization="",
    state="hosted",
    max_context_length=0,
    capabilities=None,
    loaded_context_length=None,
)
_ALWAYS_RESIDENT = ResidentModel(id=MODEL, state="hosted")


class ReplyCutOff(LMStudioCallFailed):
    """A reply that did not end by itself. With no status, so that the drivers and scorers put its
    item or turn outside every denominator, as they do for a call that gave no answer."""

    def __init__(self, stop_reason: str | None) -> None:
        super().__init__(f"the reply was cut off ({stop_reason})", status=None, body=None)


def _joins_customer_messages(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Whether two customer messages reach Anthropic with nothing between them, which it then reads
    as one. It happens after a turn with no reply text: the gateway leaves an empty assistant
    message out."""
    previous = None
    for message in messages:
        role = message.get("role")
        text = str(message.get("content") or "").strip()
        if role == "system" or (role == "assistant" and not text and not message.get("tool_calls")):
            continue
        if role == "user" and previous in ("user", "tool"):
            return True
        previous = role
    return False


class _Progress:
    """How far a run is, on stderr: a line for each item or conversation done, or for every so many
    in a larger pack."""

    def __init__(self, total: int, what: str) -> None:
        self._total, self._what = total, what
        self._every = -(-total // _PROGRESS_LINES)
        self._done = 0

    def one_done(self) -> None:
        self._done += 1
        if self._done % self._every == 0 or self._done == self._total:
            with contextlib.suppress(OSError):  # a closed terminal must not end a paid run
                print(
                    f"model-bench: {self._done} of {self._total} {self._what} done",
                    file=sys.stderr,
                    flush=True,
                )


class _KeyFilter:
    """Takes the saved key out of a reply before anything reads the reply.

    The gateway removes the key from a reply's bytes. That misses a key spelled with JSON escapes
    or spread over two text blocks, which becomes readable when the reply is decoded, so the
    decoded texts are searched here."""

    def __init__(self, *, key_path: Any = None, environ: Mapping[str, str] | None = None) -> None:
        self._from = {"path": key_path, "environ": environ}
        self._keys: dict[str, re.Pattern[str]] = {}

    def look(self) -> None:
        """Before and after each call: the owner may replace the key while one is under way. An
        unusable key is the gateway's to report."""
        with contextlib.suppress(KeyMissing, KeyUnsafe):
            key = read_key(**self._from, agent_may_run=True)
            if key not in self._keys:
                # Each character as it is or escaped, at any depth of JSON inside JSON.
                # The escape first: its `u` must not pass for a `u` of the key.
                spelled = (rf"(?:\\+u(?i:{ord(c):04x})|\\*{re.escape(c)})" for c in key)
                self._keys[key] = re.compile("".join(spelled))

    def clean(self, text: str) -> str:
        for key, spelled in self._keys.items():
            text = spelled.sub("[redacted]", text)
            data = scrub(text.encode("utf-8", "surrogatepass"), key)  # other forms, such as base64
            text = data.decode("utf-8", "surrogatepass")
        return text

    def clean_call(self, call: Mapping[str, Any]) -> dict[str, Any]:
        function = {name: self.clean(value) for name, value in call["function"].items()}
        return {**call, "function": function}


class _Replies:
    """The run's replies, each under the item that the driver took from the pack before it."""

    def __init__(self) -> None:
        self._entries: list[tuple[str, bool, list[Reply]]] = []
        self._next: tuple[str, bool] | None = None

    def begin(self, item_id: str, *, repeat: bool = False) -> None:
        """Counts from the next reply on: a scorer may read the pack's items too."""
        self._next = (item_id, repeat)

    def add(self, messages: Sequence[Mapping[str, Any]], **reply: Any) -> None:
        if self._next is not None:
            self._entries.append((*self._next, []))
            self._next = None
        replies = self._entries[-1][2]
        # A request ends with the customer's message only in a turn's first call.
        new_turn = messages[-1]["role"] == "user"
        turn = (replies[-1].turn if replies else 0) + new_turn
        replies.append(Reply(turn=turn, **reply))

    def kept(self) -> tuple[ItemReplies, ...]:
        return tuple(ItemReplies(name, repeat, tuple(r)) for name, repeat, r in self._entries)


class _FollowedPack:
    """The pack as the drivers use it. Tells `_Replies` which item or conversation comes next."""

    def __init__(self, pack: Pack, replies: _Replies) -> None:
        self._pack, self._replies = pack, replies

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pack, name)

    def iter_items(self) -> Iterator[Mapping[str, Any]]:
        for item in self._pack.iter_items():
            self._replies.begin(item["itemId"])
            yield item

    def iter_scripts(self) -> Iterator[Conversation]:
        for script in self._pack.iter_scripts():
            self._replies.begin(script.scriptId)
            yield script

    def find_script(self, script_id: str) -> Conversation:
        """The driver's way to a conversation that it runs again."""
        script = self._pack.find_script(script_id)
        self._replies.begin(script_id, repeat=True)
        return script


class HostedChat:
    """Stands where the drivers expect `LMStudio`: `chat()` with its signature, and `residency()`.
    Counts what the run's record says about its replies. `HostedStopped` passes through, and the
    drivers do not catch it, so it ends the run.

    An item is done with its one reply. A conversation has several, and after it the driver asks
    for the residency."""

    def __init__(
        self,
        client: SimpleKeyClient,
        progress: _Progress,
        *,
        conversations: bool,
        key_filter: _KeyFilter,
        kept: _Replies,
    ) -> None:
        self._client = client
        self._key_filter = key_filter
        self._kept = kept
        self._progress = progress
        self._conversations = conversations
        self.settings: Mapping[str, Any] = {}
        self.models: dict[str, None] = {}  # as reported, in order of first appearance
        self.replies = 0
        self.cut_off = 0
        self.refusals = 0
        self.joined = 0

    def residency(self) -> list[ResidentModel]:
        if self._conversations:
            self._progress.one_done()
        return [_ALWAYS_RESIDENT]

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        tools: Sequence[Mapping[str, Any]] | None = None,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
    ) -> ChatResult:
        """`temperature` is not sent: the model accepts none (`_differing` names it). `timeout_s`
        bounds one attempt; the gateway makes up to four. The result has no timing.

        The reply is kept here, as the driver and the scorer get it."""
        self._key_filter.look()
        reply = self._client.chat(messages, tools=tools, max_tokens=max_tokens, timeout_s=timeout_s)
        self._key_filter.look()
        clean = self._key_filter.clean
        text = clean(reply.message["content"])
        calls = tuple(self._key_filter.clean_call(call) for call in reply.tool_calls)
        whole = reply.stop_reason in WHOLE_REPLY
        refused = reply.stop_reason == "refusal"
        self._kept.add(
            messages,
            ended="refused" if refused else "whole" if whole else "cut-off",
            stopReason=None if reply.stop_reason is None else clean(str(reply.stop_reason)),
            text=text,
            toolCalls=tuple(
                {name: call["function"][name] for name in ("name", "arguments")} for call in calls
            ),
        )
        self.replies += 1
        if not self._conversations:
            self._progress.one_done()
        self.settings = dict(reply.settings)
        self.models.setdefault(reply.model)
        self.joined += _joins_customer_messages(messages)
        self.refusals += refused
        if not whole:
            self.cut_off += 1
            raise ReplyCutOff(reply.stop_reason)
        message = {**reply.message, "content": text}
        if calls:
            message["tool_calls"] = list(calls)
        return ChatResult(
            message=message,
            tool_calls=calls,
            toolCallForm="native" if calls else "prose",
            stats=None,
            model_info=None,
            runtime=None,
            usage=None,
            wallClockMs=None,
        )


def _differing(prompt: PromptConfig, sent: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The pack's settings that were not sent with the pack's value."""
    asked = {
        "temperature": (prompt.temperature, sent.get("temperature")),
        "maxTokens": (prompt.maxTokens, sent.get("max_tokens")),
    }
    return [
        {"name": name, "packValue": pack_value, "sentValue": sent_value}
        for name, (pack_value, sent_value) in asked.items()
        if pack_value != sent_value
    ]


def _spending(run_id: str, record: Path, replies: int) -> dict[str, int | str]:
    """The run's figures in the gateway's spending record, by the rule of `llm-gateway/bin/spend`.
    An attempt that timed out before a successful retry counts there as one of unknown cost, which
    the replies alone cannot show.

    A completed run was paid for, so it is kept when its figures cannot be read, with
    `HOSTED_UNKNOWN` in place of each. Every reply has its row, so fewer rows than replies count as
    unreadable too: the sums would show the run as cheaper than it was, or free."""
    try:
        figures = run_figures(record, COMPONENT, run_id)
        if figures.calls < replies:
            raise SpendUnreadable(f"{record} holds {figures.calls} of the run's {replies} calls")
    except SpendUnreadable as exc:
        print(
            f"model-bench: the run's tokens and cost could not be read from the spending record "
            f"({exc}); the result is kept, with both unknown",
            file=sys.stderr,
        )
        return dict.fromkeys(
            (
                "hostedInputTokens",
                "hostedOutputTokens",
                "hostedCostNanoUsd",
                "hostedUnknownUsageCalls",
            ),
            HOSTED_UNKNOWN,
        )
    return {
        "hostedInputTokens": figures.input_tokens,
        "hostedOutputTokens": figures.output_tokens,
        "hostedCostNanoUsd": figures.cost_nanousd,
        "hostedUnknownUsageCalls": figures.unknown,
    }


def _nothing_was_sent(reason: str) -> RunRefused:
    return RunRefused(f"nothing was sent: {reason}", exitCode=4)


def _stopped_text(
    exc: HostedStopped,
    pack: Pack,
    run_id: str,
    record: Path,
    kept: Sequence[ItemReplies],
) -> str:
    """The replies of a run that a limit stopped, as plain text. Every line that comes from a reply
    is indented, and its control characters are escaped, so a reply can neither forge a line of the
    file nor write to the terminal that shows it."""

    def block(text: str) -> list[str]:
        return [f"    {printable(line)}" for line in text.split("\n")]

    try:
        figures = run_figures(record, COMPONENT, run_id)
        cost = f"US${format_usd(figures.cost_nanousd)} (an estimate)"
        if figures.unknown:
            cost += f", without {figures.unknown} of unknown cost"
    except SpendUnreadable:
        cost = HOSTED_UNKNOWN
    lines = [
        "STOPPED RUN - NOT A RESULT",
        f"reason: {exc.reason}: {printable(exc.message)}",
        f"pack: {printable(pack.packId)} {printable(pack.packVersion)}",
        f"model: {MODEL}",
        f"cost of this run: {cost}",
    ]
    for item in kept:
        again = " (repeat)" if item.repeat else ""
        for reply in item.replies:
            lines += [
                "",
                f"item {printable(item.itemId)}{again}, turn {reply.turn}: {reply.ended} "
                f"({printable(reply.stopReason)})",
                "  text:",
                *block(reply.text),
            ]
            for call in reply.toolCalls:
                lines += [f"  tool call: {printable(call['name'])}", *block(call["arguments"])]
    return "\n".join(lines) + "\n"


def _keep_replies(root: Path, run_id: str, text: str) -> str:
    """Writes them outside `results/runs/`, where no report reads. Returns what the stop message
    says about it: a failure here must not hide why the run stopped."""
    path = root / "results" / "stopped" / f"{run_id}.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        return f"The replies received could not be written to {path} ({exc.strerror})."
    return f"The replies received are in {path}."


def _stopped(
    exc: HostedStopped, replies: int, run_id: str, record: Path, kept_note: str = ""
) -> RunRefused:
    message = exc.message.rstrip(".") + "."
    if exc.reason in _REMEDY:
        message += f" {_REMEDY[exc.reason]}"
    if replies == 0 and exc.reason in _NOTHING_SENT:
        # An earlier attempt of the same call may have been sent; only its row tells.
        try:
            if run_figures(record, COMPONENT, run_id).calls == 0:
                return _nothing_was_sent(message)
        except SpendUnreadable as unreadable:
            message += (
                f" Whether an earlier attempt was sent is not known: the spending record could "
                f"not be read ({unreadable})."
            )
    return RunRefused(
        f"the hosted run stopped after {replies} replies: {message} No result was stored, and no "
        f"other model was used.{kept_note}",
        exitCode=3,
    )


def _refuse_unless_allowed(pack: Pack, model: str | None, run_limit_nanousd: int | None) -> None:
    """An agent may start a run, when the owner asked for it, but not set its limit (FR-14)."""
    if model != MODEL:
        raise _nothing_was_sent(f"{model!r} is not allowed; the only hosted model is {MODEL!r}")
    if run_limit_nanousd is not None:
        try:
            refuse_in_agent_session(os.environ)
        except AgentSessionRefused as exc:
            raise _nothing_was_sent(f"--limit-usd is the owner's alone: {exc}") from None
    if not _is_chat_pack(pack):
        raise _nothing_was_sent(
            f"a hosted run needs a chat pack, and {pack.packId} ({pack.role}) is not one"
        )


def _outside_the_hash(pack: Pack) -> list[str]:
    """What the pack uses and its hash does not cover: each file the manifest names that is not in
    the list the hash is made of, and each linked folder, whose files are not in that list and
    which a scorer or the pack's own code could still read."""
    hashed = set(_pack_relative_paths(pack.root))
    named = {f"data.{key}": value for key, value in (pack.manifest.get("data") or {}).items()}
    in_blocks = {"prompt": ("systemPrompt", "toolSchemas"), "tools": ("module", "schemas")}
    for block, keys in in_blocks.items():
        values = pack.manifest.get(block) or {}
        named |= {f"{block}.{key}": values.get(key) for key in keys}
    return [
        f"{field} names {value!r}, which is not a file that the pack's hash covers"
        for field, value in named.items()
        if value is not None
        and not (isinstance(value, str) and PurePosixPath(value).as_posix() in hashed)
    ] + [
        f"the folder {path.relative_to(pack.root).as_posix()!r} is a link, and the pack's hash "
        "does not cover what is in it"
        for path in sorted(pack.root.rglob("*"))
        if path.is_symlink() and path.is_dir() and "__pycache__" not in path.parts
    ]


@contextlib.contextmanager
def _confirmed_copy(pack: Pack) -> Iterator[Pack]:
    """The pack in a private temporary folder, with the files its hash covers and no other. The run
    reads the copy only, and the hash looked up is the copy's, so what is sent is what the owner
    confirmed, whatever happens to the pack meanwhile. A pack's own code can still open any file by
    its full path; that code is part of the hash."""
    if problems := _outside_the_hash(pack):
        raise _nothing_was_sent(f"pack {pack.packId}: {problems[0]}")
    try:
        # A failed clean-up leaves pack content; a paid result matters more.
        folder = tempfile.TemporaryDirectory(prefix="model-bench-", ignore_cleanup_errors=True)
    except OSError as exc:
        raise _nothing_was_sent(f"no temporary folder for the pack: {exc}") from None
    with folder:
        root = Path(folder.name, "pack")
        try:
            for name in _pack_relative_paths(pack.root):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((pack.root / name).read_bytes())
            copy = load_pack(root)
        except (OSError, PackConfigError) as exc:
            raise _nothing_was_sent(f"pack {pack.packId} could not be copied: {exc}") from None
        if not is_confirmed(COMPONENT, copy.packId, copy.contentHash):
            raise _nothing_was_sent(
                f"pack {copy.packId} as it is now is not confirmed as synthetic, demo or benchmark "
                "content (new, or changed since). The owner confirms it with "
                "`model-bench/run.sh confirm-content`."
            )
        yield copy


def _is_chat_pack(pack: Pack) -> bool:
    environment = pack.manifest.get("environment") or {}
    return derive_call_surface(environment.get("requires")) == "chat"


def _progress(pack: Pack) -> _Progress:
    if pack.role == "tool-caller":
        repeats = pack.manifest["sampling"]["determinismProbeScripts"]
        total = sum(1 for _ in pack.iter_scripts()) + len(repeats)
        return _Progress(total, "conversations")
    return _Progress(sum(1 for _ in pack.iter_items()), "items")


def run_hosted_pack(
    pack: Pack,
    cfg: RunConfig,
    *,
    root: Path,
    run_limit_nanousd: int | None = None,
    client_options: Mapping[str, Any] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> tuple[RunResult, tuple[DispatchFailureDisclosure, ...]]:
    """One hosted run: the counterpart of `runner.run_pack`, with its drivers and scorers and none
    of its LM Studio steps, `host.json` included. Raises `RunRefused`; nothing is then stored.

    The spending record knows the run's calls by its run id, in a run that stopped too.
    `run_limit_nanousd` stands for the owner's stored limit of one run. A run that a limit stops
    leaves its replies under `root/results/stopped/`.
    `client_options` go to the gateway's client, for tests and a test launcher only."""
    # The key passes through this process's memory: a crash must not write it to a core file.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    _refuse_unless_allowed(pack, cfg.modelKey, run_limit_nanousd)
    try:
        with _confirmed_copy(pack) as copy:
            options = dict(client_options or {})
            return _run_confirmed(copy, cfg, options, now, root, run_limit_nanousd)
    except KeyboardInterrupt:
        raise RunRefused(
            "you stopped the hosted run; no result was stored, and any calls already made were "
            "paid for and are in the spending record (`python3 llm-gateway/bin/spend` shows them)",
            exitCode=3,
        ) from None


def _run_confirmed(
    pack: Pack,
    cfg: RunConfig,
    options: dict[str, Any],
    now: Callable[[], datetime],
    root: Path,
    run_limit_nanousd: int | None,
) -> tuple[RunResult, tuple[DispatchFailureDisclosure, ...]]:
    cfg = replace(cfg, requestTimeoutSeconds=_resolve_request_timeout(pack, cfg))
    started_at = now()
    # Two runs can start in the same second. After the stamp, by which readers sort.
    stamp = f"{_utc_stamp(started_at)}-{secrets.token_hex(3)}"
    run_id = f"{pack.packId}-{cfg.armKey}-{stamp}".replace("/", "_")
    record = Path(options.get("record_path") or spend_path())
    conversations = pack.role == "tool-caller"
    kept = _Replies()
    chat = HostedChat(
        SimpleKeyClient(
            COMPONENT,
            run_id=run_id,
            run_limit_nanousd=run_limit_nanousd,
            agent_may_run=True,
            **options,
        ),
        _progress(pack),
        conversations=conversations,
        key_filter=_KeyFilter(key_path=options.get("key_path"), environ=options.get("environ")),
        kept=kept,
    )
    followed: Any = _FollowedPack(pack, kept)
    driver_args: dict[str, Any] = {
        "lmstudio": chat,
        "model_info": _AS_MODEL_INFO,
        "baseline_residency": [_ALWAYS_RESIDENT],
    }
    disclosures: tuple[DispatchFailureDisclosure, ...] = ()
    try:
        if conversations:
            items, disclosures, _, design_effect, aggregates = _drive_conversations(
                followed, cfg, **driver_args
            )
            # The driver goes by two repeated conversations, which can agree by chance: this model
            # accepts no temperature 0.
            basis: Basis = "assumed"
        else:
            items, design_effect, basis = _drive_single_call_items(
                followed, cfg, call_surface="chat", **driver_args
            )
            aggregates = _load_item_scorer(pack).aggregate(items, pack=pack)
    except HostedStopped as exc:
        note = ""
        if exc.reason in _REPLIES_KEPT and chat.replies:
            text = _stopped_text(exc, pack, run_id, record, kept.kept())
            note = " " + _keep_replies(root, run_id, text)
        raise _stopped(exc, chat.replies, run_id, record, note) from None
    except (OSError, PackConfigError) as exc:  # such as code that opens a file left out of the copy
        raise RunRefused(
            f"the hosted run stopped after {chat.replies} replies: a file could not be read "
            f"({exc}). No result was stored.",
            exitCode=3,
        ) from None

    prompt = pack.prompt_config()
    fingerprint = Fingerprint(
        armKind="model",
        callSurface="hosted-chat",
        fields={
            "modelKey": cfg.modelKey,
            "maxTokens": prompt.maxTokens,
            "packId": pack.packId,
            "packVersion": pack.packVersion,
            "packContentHash": pack.contentHash,
            "benchVersion": modelbench.__version__,
            "benchSchemaVersion": BENCH_SCHEMA_VERSION,
            "pythonVersion": platform.python_version(),
            "hostOs": platform.platform(),
            "startedAt": _utc_stamp(started_at),
            "endedAt": _utc_stamp(now()),
            "hostedProvider": PROVIDER,
            "hostedModelReported": ", ".join(chat.models),
            "hostedSettingsSent": chat.settings,
            "hostedSettingsDiffering": _differing(prompt, chat.settings),
            **_spending(run_id, record, chat.replies),
            "hostedPriceVersion": PRICE_VERSION,
            "hostedReplyCount": chat.replies,
            "hostedCutOffCount": chat.cut_off,
            "hostedRefusalCount": chat.refusals,
            "hostedJoinedMessagesCount": chat.joined,
            "hostedReproducible": False,
        },
    )
    run = RunResult(
        runId=run_id,
        sessionId=cfg.sessionId,
        role=pack.role,
        armKind="model",
        fingerprint=fingerprint,
        # No speed figures: network time and waits between retries say nothing about the model.
        items=tuple(replace(item, timing=None) for item in items),
        aggregates=aggregates,
        designEffect=design_effect,
        basis=basis,
        attestationTripWire="unavailable",
        latency=None,
        requestTimeoutSeconds=cfg.requestTimeoutSeconds,
        replies=kept.kept(),
    )
    return run, disclosures


# --- `confirm-content` (FR-9) ---


def _hosted_packs(root: Path) -> list[Pack]:
    """Every pack a hosted run could use. One that `run` would refuse is named and left out."""
    found = []
    for manifest in sorted((root / "packs").glob("*/pack.json")):
        name = printable(manifest.parent.name)
        try:
            pack = load_pack(manifest.parent)
            problems = validate_pack(pack) or _outside_the_hash(pack)
        except (OSError, PackConfigError) as exc:
            problems = [str(exc)]
        if problems:
            print(f"left out, not a valid pack: {name}: {printable(problems[0])}", file=sys.stderr)
        elif _is_chat_pack(pack):
            found.append(pack)
    return found


def confirm_packs(root: Path) -> None:
    """Asks the owner once whether the new or changed packs may be sent. Raises `RunRefused`."""
    try:
        refuse_in_agent_session(os.environ)
    except AgentSessionRefused as exc:
        raise RunRefused(f"nothing was confirmed: {exc}", exitCode=4) from None
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise RunRefused(
            "nothing was confirmed: confirm-content asks a question and needs a terminal",
            exitCode=4,
        )
    packs = _hosted_packs(root)
    if not packs:
        raise RunRefused(f"no pack for hosted runs under {root / 'packs'}", exitCode=4)
    unconfirmed = [p for p in packs if not is_confirmed(COMPONENT, p.packId, p.contentHash)]
    if not unconfirmed:
        print("Every pack is confirmed as it is now. Nothing to do.")
        return
    print("New or changed packs. A hosted run sends their content to Anthropic.\n")
    for pack in unconfirmed:
        print(f"{printable(pack.packId)} {printable(pack.packVersion)}")
        print(f"  {printable(pack.manifest.get('description') or '(no description)')}")
        print(f"  sha256 {pack.contentHash}\n")
    print(
        f"Do all {len(unconfirmed)} hold only synthetic, demo or benchmark content? [y/N] ",
        end="",
        flush=True,
    )
    if sys.stdin.readline().strip().lower() not in ("y", "yes"):
        print("Nothing was confirmed.")
        return
    try:
        for pack in unconfirmed:
            confirm_content(COMPONENT, pack.packId, pack.contentHash)
    except (OSError, ValueError) as exc:
        raise RunRefused(f"pack {pack.packId} could not be confirmed: {exc}", exitCode=4) from None
    print(f"Confirmed: {len(unconfirmed)}.")
