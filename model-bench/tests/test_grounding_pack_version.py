"""`chat-responder-grounded-answers` 0.2.0 has a new scoring rule and one other answer key than
0.1.0. A score by the new rule and a stored one by the old rule must not pass for comparable in any
report (docs/plans/grounding-scorer-wordings-ml.md §4)."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import chat_pack_as_0_1_0, hosted_fields, run

from modelbench import cli
from modelbench.lmstudio import ChatResult
from modelbench.packs import load_pack
from modelbench.results import ItemReplies, ItemTiming, Reply, store
from modelbench.scoring import grounding

ROOT = Path(__file__).resolve().parents[1]
CHAT = "chat-responder-grounded-answers"
RUNS = ROOT / "results" / "runs"
OLD_LOCAL = f"{CHAT}-qwen_qwen3-4b-2507-2026-09-19T23:39:10Z"
OLD_HOSTED = f"{CHAT}-claude-haiku-5-5-2026-12-27T23:25:25Z-fa94df"
NEW = f"{CHAT}-claude-haiku-5-5-2026-12-28T10:00:00Z-000000"


@pytest.fixture
def bench(tmp_path, capsys):
    """A root with the pack as it is now, an old local run and a new one: the replies of the old
    hosted run, scored by the rule as it is now."""
    (tmp_path / "packs").symlink_to(ROOT / "packs")
    (tmp_path / "results" / "runs").mkdir(parents=True)
    shutil.copy(RUNS / f"{OLD_LOCAL}.json", tmp_path / "results" / "runs")

    pack = load_pack(ROOT / "packs" / CHAT)
    replies = json.loads((RUNS / f"{OLD_HOSTED}.json").read_text())["replies"]
    texts = {entry["itemId"]: entry["replies"][0]["text"] for entry in replies}
    items = [
        grounding.score_item(
            row,
            ChatResult(
                message={"content": texts[row["itemId"]]}, tool_calls=(), toolCallForm="prose",
                stats=None, model_info=None, runtime=None, usage=None, wallClockMs=None,
            ),
            ItemTiming(None, (), None),
            pack=pack,
        )
        for row in pack.iter_items()
    ]  # fmt: skip
    made = run(
        NEW,
        call_surface="hosted-chat",
        role=pack.role,
        fingerprint_fields=hosted_fields(
            packId=CHAT, packVersion=pack.packVersion, packContentHash=pack.contentHash,
            startedAt="2026-12-28T10:00:00Z",
        ),
        items=[replace(item, timing=None) for item in items],
        aggregates=grounding.aggregate(items, pack=pack),
    )  # fmt: skip
    kept = tuple(
        ItemReplies(name, False, (Reply(1, "whole", "end_turn", text, ()),))
        for name, text in texts.items()
    )
    store(replace(made, replies=kept), tmp_path)

    def command(*argv, code=0):
        capsys.readouterr()
        assert cli.main([argv[0], "--pack", CHAT, *argv[1:], "--root", str(tmp_path)]) == code
        return capsys.readouterr()

    command.root = tmp_path
    return command


def test_the_version_and_one_answer_key_are_all_that_changed_in_the_pack(tmp_path):
    """With these two put back, the pack has the hash that the old runs recorded: the questions,
    contexts, other answer keys, prompt and format are those that they ran on."""
    copy = chat_pack_as_0_1_0(tmp_path)
    for name in (OLD_LOCAL, OLD_HOSTED):
        ran_on = json.loads((RUNS / f"{name}.json").read_text())["fingerprint"]
        assert ran_on["packVersion"] == "0.1.0"
        assert load_pack(copy).contentHash == ran_on["packContentHash"]
    assert load_pack(ROOT / "packs" / CHAT).contentHash != ran_on["packContentHash"]
    provenance = (ROOT / "packs" / CHAT / "PROVENANCE.md").read_text()
    assert "**Pack version:** 0.2.0" in provenance


@pytest.mark.parametrize(
    ("reply", "passes"),
    [
        ("The checklist has 12 items, and laptop provisioning caused the biggest delay.", True),
        ("Twelve items. Laptop provisioning: it took 9 business days.", True),
        ("The checklist has 12 items, and the biggest delay was 9 business days.", False),
        ("The checklist has 12 items, and badge access caused the biggest delay.", False),
        ("The checklist has 8 items, and laptop provisioning caused the biggest delay.", False),
    ],
)
def test_cr_19_asks_for_the_task_and_not_for_its_duration(reply, passes):
    [row] = [r for r in load_pack(ROOT / "packs" / CHAT).iter_items() if r["itemId"] == "cr-19"]
    assert passes == grounding.checklist_pass(
        reply,
        must_contain=row["mustContain"],
        must_not_contain=row["mustNotContain"],
        must_abstain=row["mustAbstain"],
        known=grounding.known_text(row),
    )


@pytest.mark.parametrize("report", ["compare", "rank"])
def test_an_old_and_a_new_score_in_one_report_come_with_a_banner(bench, report):
    text = bench(report).out
    assert "claude-haiku-5-5" in text and "qwen/qwen3-4b-2507" in text
    assert "28/30" in text and "23/30" in text
    assert "**PACK VERSION MISMATCH** — these runs span pack versions 0.1.0, 0.2.0." in text
    # above the first score
    assert text.index("PACK VERSION MISMATCH") < text.index("28/30")


def test_compare_calls_an_old_and_a_new_run_unpaired(bench):
    text = bench("compare").out
    assert "Comparison kind: **unpaired (different pack version)**" in text


@pytest.mark.parametrize("report", ["compare", "rank"])
def test_new_runs_alone_have_no_such_banner(bench, report):
    (bench.root / "results" / "runs" / f"{OLD_LOCAL}.json").unlink()
    text = bench(report).out
    assert "28/30" in text and "MISMATCH" not in text


@pytest.mark.parametrize("report", ["compare", "rank"])
def test_old_runs_alone_do_not_pass_for_runs_of_the_new_version(bench, report):
    (bench.root / "results" / "runs" / f"{NEW}.json").unlink()
    text = bench(report).out
    banner = "these runs are of pack version 0.1.0; the pack is now 0.2.0. "
    assert "23/30" in text and text.index(banner) < text.index("23/30")


def test_missed_shows_a_new_run_and_refuses_an_old_one(bench):
    shown = bench("side-by-side", "--missed").out
    assert f"Missed items: {CHAT} 0.2.0\n" in shown and "Missed: 2 of 30 items.\n" in shown

    shutil.copy(RUNS / f"{OLD_HOSTED}.json", bench.root / "results" / "runs")
    refused = bench("side-by-side", "--missed", OLD_HOSTED, code=2)
    assert refused.out == ""
    assert "it ran on version 0.1.0" in refused.err and "the pack is now version 0.2.0" in (
        refused.err
    )
    assert f"Hosted runs on the pack as it is now: {NEW}" in refused.err


def test_side_by_side_does_not_take_this_pack(bench):
    """It is for decision-point packs, so it cannot put an old and a new score together."""
    refused = bench("side-by-side", code=2)
    assert refused.out == "" and "is for decision-point packs" in refused.err
