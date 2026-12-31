"""Shared hand-built fixtures for the suite.

S1 has no pack loader and makes no model calls (`docs/plans/small-model-benchmarking.md` §4 S1),
so every in-memory fixture here is built by hand. S2 adds `pack_fixture()`, resolving the real
on-disk packs under `tests/fixtures/packs/` that `load_pack`/`validate_pack` read (§4 S2) — those
still touch no network and nothing outside `model-bench/`.

`requires_falkor_chat` (FR-23) gates the handful of tests that live-verify against a real
`falkor-chat/` source file, deliberately kept off the `live` marker: `live` means "needs a
reachable LM Studio" (`addopts = '-ra -m "not live"'`, `pyproject.toml`) — a different
precondition, and conflating the two would make a future `pytest -m live` run also require a
`falkor-chat/` checkout for no reason. This one is a plain `skipif`, not a registered custom mark,
so it needs no `pyproject.toml` `markers` entry.

**The account's real `~/.config/llmgateway` is out of reach of every test**
(`docs/plans/simple-hosted-key.md` §4): the block is `llm-gateway/tests/private_dir_block.py`, used
by path. Without that checkout there is no gateway either, and nothing here knows the folder. A
child process needs the block installed by its launcher (`hosted_launcher.py`).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from modelbench.packs import PackMetrics, PackRef
from modelbench.results import (
    BinaryMetric,
    ClassificationAggregates,
    ItemResult,
    ItemTiming,
    RunResult,
    ToolCallAggregates,
)

#: The sibling checkout that hosted runs need. Its source is put on the path for the tests, so the
#: hosted ones run whether or not `setup.sh --with-gateway` was run; appended, so this suite's own
#: modules come first.
GATEWAY_ROOT = Path(__file__).resolve().parents[2] / "llm-gateway"
GATEWAY_PRESENT = (GATEWAY_ROOT / "src" / "llmgateway" / "simplekey.py").is_file()

if GATEWAY_PRESENT:
    sys.path += [str(GATEWAY_ROOT / "src"), str(GATEWAY_ROOT / "tests")]
    import private_dir_block

    private_dir_block.install_in_tests()

    def _private_folder_opened() -> list[str]:
        found = list(private_dir_block.violations)
        private_dir_block.violations.clear()
        return found

    @pytest.fixture(autouse=True)
    def _real_private_folder_untouched():
        yield
        found = _private_folder_opened()
        assert not found, found

    def pytest_sessionfinish(session):
        if found := _private_folder_opened():
            print(f"\nopened outside a test: {found}")
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


# A complete, valid `model:chat` fingerprint field set at benchSchemaVersion 1 (plan §3.4.2). Tests
# blank/remove one key at a time from a copy of this, so the baseline must itself be valid.
MODEL_FIELDS: dict[str, Any] = {
    "modelKey": "qwen/qwen3-4b-2507",
    "modelPublisher": "qwen",
    "arch": "qwen3",
    "quantization": "Q4_K_M",
    "compatibilityType": "gguf",
    "maxContextLength": 262144,
    "loadedContextLength": 8192,
    "modelType": "llm",
    "modelCapabilities": ["tool_use"],
    "modelCapabilitiesPresent": True,
    "runtimeName": "llama.cpp",
    "runtimeVersion": "1.52.0",
    "residencySource": "lmstudio-api-v0",
    "residentModelsAtStart": [],
    # `{id, state}` with the literal state string kept — plan §3.4.4a's element shape, and the
    # shape `residency()` will emit in S2. The retired `lms ps --json` element it replaces is now
    # refused by `validate()`, not merely unused.
    "residentModelsAtEnd": [{"id": "qwen/qwen3-4b-2507", "state": "loaded"}],
    "temperature": 0.0,
    "maxTokens": 1024,
    "packId": "tool-caller-shop-assistant",
    "packVersion": "1.0.0",
    "packContentHash": "a" * 64,
    "benchVersion": "0.1.0",
    "benchSchemaVersion": 1,
    "pythonVersion": "3.12.3",
    "hostOs": "Linux-5.15.167.4-microsoft-standard-WSL2",
    "startedAt": "2026-09-03T10:00:00Z",
    "endedAt": "2026-09-03T10:12:00Z",
    "lmStudioAppVersion": "0.3.31",
    "kvCacheSetting": "f16",
    "hostRamGb": 16,
    "otherResidentWorkloads": [],
}

# A complete, valid `deterministic` arm fingerprint (plan §3.4.1): no model fields at all.
DETERMINISTIC_FIELDS: dict[str, Any] = {
    "armId": "bm25",
    "armParametersHash": "b" * 64,
    "packId": "embedder-graphrag-retrieval",
    "packVersion": "1.0.0",
    # The same pack content as the model fields: a record of either kind stores the loaded pack's.
    "packContentHash": "a" * 64,
    "benchVersion": "0.1.0",
    "benchSchemaVersion": 1,
    "pythonVersion": "3.12.3",
    "hostOs": "Linux-5.15.167.4-microsoft-standard-WSL2",
    "startedAt": "2026-09-03T10:20:00Z",
    "endedAt": "2026-09-03T10:20:04Z",
}


def model_fields(**overrides: Any) -> dict[str, Any]:
    """A copy of the valid model field set with `overrides` applied.

    A value of `...` (Ellipsis) *removes* the key, which is how a test expresses "absent" as
    distinct from "empty" and from `null` (plan §3.4.2's three states).
    """
    fields = dict(MODEL_FIELDS)
    for key, value in overrides.items():
        if value is ...:
            fields.pop(key, None)
        else:
            fields[key] = value
    return fields


def embeddings_fields(**overrides: Any) -> dict[str, Any]:
    """A complete, valid `model:embeddings` field set — the chat 26, plan §3.4.2.

    Built by *removing* the four fields that profile forbids rather than by transcribing 26 names:
    the independently written literal that guards against a silently shrinking contract lives in
    `test_fingerprint.py` (review M-4), and a second copy here would be the drift it exists to
    catch, one file over.
    """
    fields = model_fields(**overrides)
    for name in ("runtimeName", "runtimeVersion", "temperature", "maxTokens"):
        if name not in overrides:
            fields.pop(name, None)
    return fields


#: What a `model:decisions` record carries on top of the embeddings 26 (typed-decision-models plan
#: §3.3, §3.5): the candidate's identity, the question spec, the policy object, the fit manifest's
#: hash and size, the evaluation set's content hash, and the fit's outcome and quality target
#: (plan2 §3.2). Values are plausible, not real.
DECISIONS_EXTRA_FIELDS: dict[str, Any] = {
    "candidateId": "guard-laya-band-v1",
    "candidateContentHash": "e" * 64,
    "questionSpecHash": "f" * 64,
    "decisionPolicy": {"kind": "predicate-band", "yesAtOrAbove": 0.92, "noBelow": 0.08},
    "fitManifestHash": "1" * 64,
    "fitManifestSize": 1400,
    "evalSetHash": "2" * 64,
    "fitOutcome": "below-margin",
    "fitQualityTarget": "mcnemar-nonreject",
    # plan3 §3.7: laya's `loaded_instances[0].config` as the U2p probe read it
    # (`tests/fixtures/lmstudio/api_v1_load_probe.json`)
    "decisionInstanceConfig": {
        "context_length": 8192,
        "eval_batch_size": 2048,
        "physical_batch_size": 512,
        "parallel": 4,
        "flash_attention": True,
        "offload_kv_cache_to_gpu": True,
    },
}

#: The hand-off model's identity a `model:handoff` record adds, flat and `handoff`-prefixed
#: (plan §3.3).
HANDOFF_EXTRA_FIELDS: dict[str, Any] = {
    "handoffModelKey": "qwen/qwen3-4b-2507",
    "handoffModelPublisher": "qwen",
    "handoffArch": "qwen3",
    "handoffQuantization": "Q4_K_M",
    "handoffCompatibilityType": "gguf",
    "handoffMaxContextLength": 262144,
    "handoffLoadedContextLength": 8192,
    "handoffModelType": "llm",
    "handoffRuntimeName": "llama.cpp",
    "handoffRuntimeVersion": "1.52.0",
    "handoffTemperature": 0.0,
    "handoffMaxTokens": 1024,
}


def _with_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    fields = dict(base)
    for key, value in overrides.items():
        if value is ...:
            fields.pop(key, None)
        else:
            fields[key] = value
    return fields


def decisions_fields(**overrides: Any) -> dict[str, Any]:
    """A complete, valid `model:decisions` field set: the embeddings set plus
    `DECISIONS_EXTRA_FIELDS`, with the decision model's catalog identity (`laya`, `type:
    "decision"`, no `capabilities` key — plan §2.3). The hand-transcribed literal that pins the
    contract lives in `test_fingerprint.py`, as for embeddings."""
    base = embeddings_fields(
        modelKey="laya",
        modelPublisher="ggml-org",
        arch="modern-bert",
        quantization="Q8_0",
        maxContextLength=8192,
        modelType="decision",
        modelCapabilities=[],
        modelCapabilitiesPresent=False,
        residentModelsAtEnd=[{"id": "laya", "state": "loaded"}],
    )
    return _with_overrides({**base, **DECISIONS_EXTRA_FIELDS}, overrides)


def handoff_fields(**overrides: Any) -> dict[str, Any]:
    """A complete, valid `model:handoff` field set: `model:decisions` plus the hand-off model."""
    return _with_overrides({**decisions_fields(), **HANDOFF_EXTRA_FIELDS}, overrides)


#: A complete, valid `model:hosted-chat` record (docs/plans/simple-hosted-key.md §3.4).
HOSTED_FIELDS: dict[str, Any] = {
    "modelKey": "claude-haiku-5-5",
    "maxTokens": 256,
    "packId": "guard-judge-understanding",
    "packVersion": "1.0.0",
    "packContentHash": "a" * 64,
    "benchVersion": "0.1.0",
    "benchSchemaVersion": 1,
    "pythonVersion": "3.12.3",
    "hostOs": "Linux",
    "startedAt": "2026-12-24T10:00:00Z",
    "endedAt": "2026-12-24T10:12:00Z",
    "hostedProvider": "anthropic",
    "hostedModelReported": "claude-haiku-5-5-20261007",
    "hostedSettingsSent": {"max_tokens": 256, "thinking": {"type": "disabled"}},
    "hostedSettingsDiffering": [{"name": "temperature", "packValue": 0.0, "sentValue": None}],
    "hostedInputTokens": 8500,
    "hostedOutputTokens": 850,
    "hostedCostNanoUsd": 1275000,
    "hostedUnknownUsageCalls": 0,
    "hostedPriceVersion": "2026-12-24",
    "hostedReplyCount": 85,
    "hostedCutOffCount": 0,
    "hostedRefusalCount": 0,
    "hostedJoinedMessagesCount": 0,
    "hostedReproducible": False,
}


def hosted_fields(**overrides: Any) -> dict[str, Any]:
    return _with_overrides(HOSTED_FIELDS, overrides)


def deterministic_fields(**overrides: Any) -> dict[str, Any]:
    fields = dict(DETERMINISTIC_FIELDS)
    for key, value in overrides.items():
        if value is ...:
            fields.pop(key, None)
        else:
            fields[key] = value
    return fields


def guard_pack(
    headline: str | None = None, verdicts: tuple[str, ...] = ("falseAdvanceRate",)
) -> PackRef:
    """An item-level pack reference (`sampling.pairingKey == ["itemId"]`, plan §3.3)."""
    return PackRef(
        packId="guard-judge-understanding",
        packVersion="1.0.0",
        contentHash="d" * 64,
        role="guard-judge",
        metrics=PackMetrics(verdictMetrics=verdicts, headlineMetric=headline),
        pairingKey=("itemId",),
        analysisUnit="itemId",
        seed=20260902,
    )


def item(
    item_id: str,
    *,
    correct: bool,
    metric: str = "falseAdvanceRate",
    pairing: tuple[str, ...] | None = None,
    scoreable: bool = True,
) -> ItemResult:
    return ItemResult(
        itemId=item_id,
        pairingKey=pairing if pairing is not None else (item_id,),
        outcome="pass" if correct else "fail",
        scoreable={metric: scoreable},
        counts={metric: 1 if correct else 0},
        timing=ItemTiming(wallClockMs=1300.0, calls=(), withheldFor=None),
        detail={},
    )


def classification_aggregates(
    successes: int, n: int, metric: str = "falseAdvanceRate", unit: str = "item"
):
    return ClassificationAggregates(
        perClass=(BinaryMetric(name=metric, successes=successes, n=n, unit=unit),),
        parseFailures=0,
        n=n,
    )


def run(
    run_id: str,
    *,
    fingerprint_fields: dict[str, Any] | None = None,
    arm_kind: str = "model",
    call_surface: str | None = "chat",
    role: str = "guard-judge",
    items: list[ItemResult] | None = None,
    aggregates: Any = None,
    session_id: str | None = "s1",
    design_effect: float = 1.0,
    basis: str = "by-construction",
    attestation_trip_wire: str | None = "compared",
) -> RunResult:
    from modelbench.fingerprint import Fingerprint

    # `arm_kind` stays — `armKind` keeps its two values (plan §3.4.1) — but the *branch* is
    # profile-aware, because otherwise a `model:embeddings` fixture is not expressible at all.
    if arm_kind == "deterministic":
        call_surface = None
        # `RunResult.attestationTripWire` is None iff armKind == "deterministic" (§4 S1
        # `:3145-3147`) — forced here the same way `call_surface` is, so a caller cannot build an
        # inconsistent fixture by leaving the default in place.
        attestation_trip_wire = None
    profile = arm_kind if call_surface is None else f"{arm_kind}:{call_surface}"

    fields = fingerprint_fields
    if fields is None:
        fields = {
            "model:chat": model_fields,
            "model:embeddings": embeddings_fields,
            "model:decisions": decisions_fields,
            "model:handoff": handoff_fields,
            "model:hosted-chat": hosted_fields,
            "deterministic": deterministic_fields,
        }[profile]()
    items = items if items is not None else []
    if aggregates is None:
        hits = sum(1 for it in items if it.outcome == "pass")
        aggregates = classification_aggregates(hits, len(items))
    return RunResult(
        runId=run_id,
        sessionId=session_id,
        role=role,
        armKind=arm_kind,
        fingerprint=Fingerprint(armKind=arm_kind, callSurface=call_surface, fields=fields),
        items=tuple(items),
        aggregates=aggregates,
        designEffect=design_effect,
        basis=basis,
        attestationTripWire=attestation_trip_wire,
    )


@pytest.fixture()
def tmp_root(tmp_path):
    """A `model-bench` results root under pytest's tmp dir — never the real one."""
    return tmp_path


#: S2's on-disk fixture packs (`model-bench/tests/fixtures/packs/<name>/`), each a real pack
#: directory `load_pack`/`validate_pack` read — never in-memory `PackRef`s, because the row-count
#: identity and the AST import allowlist both need real files (plan §3.3, §4 S2).
PACKS_DIR = Path(__file__).parent / "fixtures" / "packs"


def pack_fixture(name: str) -> Path:
    """The root directory of the named fixture pack under `tests/fixtures/packs/`."""
    return PACKS_DIR / name


#: The repo-root layout's `falkor-chat/`, a sibling of `model-bench/` — never read at runtime
#: (FR-23), only by the handful of tests that live-verify a copied-in golden asset against its
#: real source.
_FALKOR_CHAT_ROOT = Path(__file__).resolve().parents[2] / "falkor-chat"


def falkor_chat_present(root: Path | None = None) -> bool:
    """True when `falkor-chat/` exists as a sibling checkout. `root` is overridable for tests."""
    return (root if root is not None else _FALKOR_CHAT_ROOT).is_dir()


#: Apply to any test that reads a real `falkor-chat/` file directly. Deliberately a plain
#: `skipif`, not a reuse of the `live` marker — see this module's own docstring.
requires_falkor_chat = pytest.mark.skipif(
    not falkor_chat_present(),
    reason="falkor-chat/ not present as a sibling checkout (FR-23 standalone default suite)",
)


__all__ = [
    "BinaryMetric",
    "ClassificationAggregates",
    "ItemResult",
    "PackMetrics",
    "PackRef",
    "RunResult",
    "ToolCallAggregates",
    "classification_aggregates",
    "decisions_fields",
    "deterministic_fields",
    "embeddings_fields",
    "falkor_chat_present",
    "guard_pack",
    "handoff_fields",
    "hosted_fields",
    "item",
    "model_fields",
    "pack_fixture",
    "requires_falkor_chat",
    "run",
    "tmp_root",
]


def chat_pack_as_0_1_0(folder: Path) -> Path:
    """A copy, in `folder`, of the `chat-responder` pack that the runs of version 0.1.0 ran on: the
    pack of today with its version and the answer key of cr-19 put back."""
    name = "chat-responder-grounded-answers"
    copy = folder / name
    shutil.copytree(Path(__file__).resolve().parents[1] / "packs" / name, copy)
    for file, now, then in (
        ("pack.json", '"packVersion": "0.2.0"', '"packVersion": "0.1.0"'),
        ("items.jsonl", '["12", "laptop provisioning"]', '["12", "9 business days"]'),
    ):
        text = (copy / file).read_text(encoding="utf-8")
        assert text.count(now) == 1
        (copy / file).write_text(text.replace(now, then), encoding="utf-8")
    return copy
