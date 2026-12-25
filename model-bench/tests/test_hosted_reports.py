"""How reports show hosted results (docs/plans/simple-hosted-key.md §3.4 "Reports"). The records are
built here, so these tests need neither the gateway nor its checkout. Expected numbers are worked
out by hand."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import (
    BinaryMetric,
    ItemResult,
    classification_aggregates,
    decisions_fields,
    guard_pack,
    hosted_fields,
    item,
    model_fields,
    run,
)

from modelbench import cli, report
from modelbench.lmstudio import ChatResult
from modelbench.packs import load_pack
from modelbench.report import compare_report, rank_report
from modelbench.results import (
    ContinuousMetric,
    ExtractionAggregates,
    ItemTiming,
    RetrievalAggregates,
    store,
)
from modelbench.scoring import agreement, classification

ROOT = Path(__file__).resolve().parents[1]
HAIKU = "claude-haiku-5-5"
LABELLED = "claude-haiku-5-5 [hosted, not locally reproducible]"
QWEN = "qwen/qwen3-4b-2507"
GEMMA = "google/gemma-3-4b"
GUARD = "guard-judge-synthetic"
JOIN_IN = "join-in-judge-synthetic"
MESSAGE_TYPE = "message-type-classifier-synthetic"
DECISION_POINTS = (GUARD, JOIN_IN, MESSAGE_TYPE)


def hosted(run_id="h1", right=8, n=10, **fields):
    fields = {"hostedModelReported": "the-version-reported", **fields}
    items = [item(f"i{i}", correct=i < right) for i in range(n)]
    return run(
        run_id, call_surface="hosted-chat", fingerprint_fields=hosted_fields(**fields), items=items
    )


def local(run_id="l1", right=5, n=10, model=QWEN):
    items = [item(f"i{i}", correct=i < right) for i in range(n)]
    return run(run_id, fingerprint_fields=model_fields(modelKey=model), items=items)


def assert_always_labelled(text, at_least):
    """Wherever the hosted model is named, its label follows; no local model carries it."""
    assert text.count(LABELLED) == text.count(HAIKU) >= at_least
    assert text.count("[hosted, not locally reproducible]") == text.count(LABELLED)


# --- `compare` and `rank` ---


def test_compare_labels_the_hosted_arm_wherever_it_names_it():
    for arms in ([hosted(), local()], [local(), hosted()], [hosted()]):
        text = compare_report(arms, pack=guard_pack(headline="falseAdvanceRate"))
        assert_always_labelled(text, 2)
    two = compare_report([hosted("h1"), hosted("h2", right=5)], pack=guard_pack())
    assert "claude-haiku-5-5 (run h1) [hosted, not locally reproducible]" in two
    assert two.count("- **claude-haiku-5-5 (run h") == 2


def without_marker(text):
    """`rank-report` is read by a script, which needs the model's bare key."""
    [marker] = [line for line in text.splitlines() if line.startswith("<!-- rank-report")]
    return text.replace(marker, ""), marker


@pytest.mark.parametrize("reference", [None, HAIKU, QWEN])
def test_rank_labels_the_hosted_arm_wherever_it_names_it(reference):
    text, marker = without_marker(
        rank_report([hosted(), local()], pack=guard_pack(), reference=reference)
    )
    assert f"| {LABELLED} | 8/10 | 0.800 |" in text
    assert_always_labelled(text, 3 if reference else 2)
    assert " top=qwen/qwen3-4b-2507 " in marker  # the lower false-advance rate leads
    _, marker = without_marker(rank_report([hosted(right=1), local()], pack=guard_pack()))
    assert " top=claude-haiku-5-5 value=" in marker


def continuous(arm, values):
    items = tuple(
        ItemResult(
            itemId=f"i{i}", pairingKey=(f"i{i}",), outcome="pass", scoreable={"mrr": True},
            counts={}, timing=None, detail={}, measures={"mrr": v},
        )
        for i, v in enumerate(values)
    )  # fmt: skip
    metric = ContinuousMetric("mrr", sum(values) / len(values), len(values), support=(0.0, 1.0))
    return replace(arm, items=items, aggregates=RetrievalAggregates(mrr=metric))


@pytest.mark.parametrize("reference", [HAIKU, QWEN])
@pytest.mark.parametrize("n", [0, 1, 4])
def test_rank_labels_the_hosted_arm_in_a_family_of_means(reference, n):
    pack = replace_metrics(guard_pack(), ("mrr",))
    one, two = [0.1, 0.4, 0.2, 0.9], [0.3, 0.3, 0.5, 0.6]
    arms = [continuous(hosted(), one), continuous(local(), two)]
    if n < 4:  # the items of the two arms meet in `n` of four
        moved = tuple(
            replace(i, itemId=f"x{k}", pairingKey=(f"x{k}",)) if k >= n else i
            for k, i in enumerate(arms[1].items)
        )
        arms[1] = replace(arms[1], items=moved)
    text, _ = without_marker(rank_report(arms, pack=pack, reference=reference))
    assert_always_labelled(text, 3)


def with_recall(arm, **as_binary):
    """`arm` with `recall@10` right on every item, beside its mean or, `mrr=True`, a binary mrr."""
    names = ("recall@10", *as_binary)
    items = tuple(
        replace(i, scoreable={**i.scoreable, **dict.fromkeys(names, True)},
                counts=dict.fromkeys(names, 1), measures={} if as_binary else i.measures)
        for i in arm.items
    )  # fmt: skip
    rates = tuple(BinaryMetric(name, 4, 4, unit="item") for name in names)
    mrr = None if as_binary else arm.aggregates.mrr
    return replace(arm, items=items, aggregates=RetrievalAggregates(recallAtK=rates, mrr=mrr))


@pytest.mark.parametrize("reference", [HAIKU, QWEN])
@pytest.mark.parametrize("agreeing", [True, False])
def test_rank_labels_the_hosted_arm_where_a_family_is_refused(reference, agreeing):
    """A rate and a mean in one family; then arms that disagree about which of the two `mrr` is."""
    pack = replace_metrics(guard_pack(), ("recall@10", "mrr"))
    one = with_recall(continuous(hosted(), [0.1, 0.4, 0.2, 0.9]))
    two = continuous(local(), [0.3, 0.3, 0.5, 0.6])
    two = with_recall(two) if agreeing else with_recall(two, mrr=True)
    text = rank_report([one, two], pack=pack, reference=reference)
    assert ("REFERENCE-FAMILY KIND DISAGREEMENT" in text) != agreeing
    refused = [x for x in text.split("#### ") if x.startswith("Reference-anchored family")]
    assert len(refused) == 2
    for block in refused:
        block = re.split("^### |^## |^<!--", block, flags=re.MULTILINE)[0]
        assert block.count(LABELLED) == block.count(HAIKU)
        assert (block.count(HAIKU) >= 2) if reference == HAIKU or agreeing else HAIKU not in block


def replace_metrics(pack, names):
    return pack._replace(metrics=type(pack.metrics)(verdictMetrics=names, headlineMetric=None))


def test_a_hosted_arm_with_no_scored_item_is_named_with_its_label():
    text = rank_report([hosted(n=0), local()], pack=guard_pack())
    assert f"> - `{LABELLED}` — 0 item(s) attempted, n=0 scored" in text
    assert "## Hosted arms" in text


@pytest.mark.parametrize("reference", [HAIKU, QWEN])
def test_a_family_with_nothing_in_common_is_labelled_too(reference):
    other = replace(local(), items=tuple(item(f"x{i}", correct=i < 5) for i in range(10)))
    text, _ = without_marker(rank_report([hosted(), other], pack=guard_pack(), reference=reference))
    assert "no paired data" in text
    assert_always_labelled(text, 3)


def test_notes_below_the_rank_table_are_labelled_too():
    """The scorer's counts and the note on an inconsistent count of lucky passes."""
    name = "exactMatchBySingleFact"
    arm = hosted()
    items = tuple(replace(i, scoreable={name: True}, counts={name: 1}) for i in arm.items)
    rate = BinaryMetric(name, 10, 10, unit="item")
    arm = replace(
        arm, items=items, aggregates=ExtractionAggregates(byShape=(rate,), luckyPassCount=3)
    )
    text, _ = without_marker(rank_report([arm], pack=replace_metrics(guard_pack(), (name,))))
    assert f"{LABELLED}: stored `luckyPassCount` 3, items place 0" in text
    assert "## Scorer counts" in text
    assert_always_labelled(text, 4)


BLOCK = """\
## Hosted arms

- **claude-haiku-5-5 [hosted, not locally reproducible]** — run `h1`
  - provider: anthropic; exact model version reported: claude-haiku-5-5-20261007
  - settings sent: `max_tokens` 256, `thinking` {"type": "disabled"}
  - settings that differ from the pack's: `temperature`: pack 0.0, not sent; \
`maxTokens`: pack 512, sent 256
  - tokens: 1,234,567 in, 8,901 out
  - estimated cost: US$ 1.234568, at the prices of 2026-12-24
  - calls of unknown usage: 0
  - refusals: 4 (scored as the model's reply)
  - cut-off replies: 1 of 85 replies received (counted apart, not as wrong answers)

_One hosted run is one draw: the model accepts no temperature 0, so another run can give other \
results. A second run is advised before drawing conclusions._

_A reply cut off by the length cap is in no rate of a hosted model, but it is scored as it stands \
for a local one, whose cut-off replies are not measured._
"""
DIFFERENCE = BLOCK.splitlines()[-1]


def test_the_hosted_block_shows_what_the_record_holds():
    arm = hosted(
        hostedModelReported="claude-haiku-5-5-20261007",
        hostedSettingsDiffering=[
            {"name": "temperature", "packValue": 0.0, "sentValue": None},
            {"name": "maxTokens", "packValue": 512, "sentValue": 256},
        ],
        hostedInputTokens=1_234_567,
        hostedOutputTokens=8_901,
        hostedCostNanoUsd=1_234_567_890,  # a thousand millionths of a dollar to a millionth
        hostedRefusalCount=4,
        hostedCutOffCount=1,
    )
    assert BLOCK in compare_report([arm, local()], pack=guard_pack())
    assert BLOCK in rank_report([local(), arm], pack=guard_pack())


def test_unread_usage_is_shown_as_unknown_never_as_zero(root, bench):
    usage = dict.fromkeys(
        ("hostedInputTokens", "hostedOutputTokens", "hostedCostNanoUsd", "hostedUnknownUsageCalls"),
        "unknown",
    )
    said = (
        "  - tokens, estimated cost and calls of unknown usage: unknown (the spending record could "
        "not be read for this run)\n"
    )
    stored(root, "h1", **usage)  # which validates the record
    text = bench("side-by-side", "--pack", JOIN_IN)
    assert rows(text, "claude")[0][-1] == "unknown" and said in text
    for text in (
        compare_report([hosted(**usage)], pack=guard_pack()),
        rank_report([hosted(**usage)], pack=guard_pack()),
    ):
        assert said in text
        assert "US$" not in text and "tokens: " not in text and "unknown usage: 0" not in text


@pytest.mark.parametrize(
    "unknown, sums, cost, tokens",
    [
        (0, (1000, 50, 125_000), "US$ 0.000125", "1,000 in, 50 out"),
        (1, (1000, 50, 125_000), "at least US$ 0.000125 (1 call of unknown usage)",
         "at least 1,000 in, 50 out"),
        (1200, (1000, 50, 125_000), "at least US$ 0.000125 (1,200 calls of unknown usage)",
         "at least 1,000 in, 50 out"),
        (10, (0, 0, 0), "unknown", "unknown"),
    ],
)  # fmt: skip
def test_a_cost_with_unknown_calls_in_it_is_never_shown_as_the_cost(
    root, bench, unknown, sums, cost, tokens
):
    """The price version is the record's own, not today's."""
    names = ("hostedInputTokens", "hostedOutputTokens", "hostedCostNanoUsd")
    usage = dict(zip(names, sums, strict=True)) | {
        "hostedUnknownUsageCalls": unknown, "hostedReplyCount": 10,
        "hostedPriceVersion": "2031-01-02",
    }  # fmt: skip
    stored(root, "h1", **usage)
    text = bench("side-by-side", "--pack", JOIN_IN)
    assert rows(text, "claude")[0][-1] == cost
    for shown in (
        text,
        compare_report([hosted(**usage)], pack=guard_pack()),
        rank_report([hosted(**usage)], pack=guard_pack()),
    ):
        assert f"  - tokens: {tokens}\n" in shown
        assert f"  - estimated cost: {cost}, at the prices of 2031-01-02\n" in shown
        assert f"  - calls of unknown usage: {unknown:,}" in shown


def test_no_differing_setting_is_said_too():
    text = compare_report([hosted(hostedSettingsDiffering=[])], pack=guard_pack())
    assert "  - settings that differ from the pack's: none\n" in text


@pytest.mark.parametrize(
    "cut_off, replies, limited",
    [(0, 1, False), (2, 100, False), (1, 50, False), (3, 100, True), (2, 99, True), (1, 49, True)],
)
def test_above_two_percent_cut_off_the_reply_cap_limits_the_result(cut_off, replies, limited):
    arm = hosted(hostedCutOffCount=cut_off, hostedReplyCount=replies, maxTokens=1024)
    text = compare_report([arm], pack=guard_pack())
    assert f"cut-off replies: {cut_off} of {replies} replies received" in text
    said = (
        "**more than 2% of the replies were cut off: this result is limited by the reply cap of "
        "1,024 tokens**"
    )
    assert text.count(said) == limited and text.count("limited by") == limited


def test_unknown_usage_and_joined_messages_are_explained_only_when_there_are_any():
    none = compare_report([hosted()], pack=guard_pack())
    assert "calls of unknown usage: 0\n" in none and "may be higher" not in none
    assert "two customer messages" not in none
    some = compare_report(
        [hosted(hostedUnknownUsageCalls=3, hostedJoinedMessagesCount=12)], pack=guard_pack()
    )
    assert (
        "calls of unknown usage: 3 (not in the tokens and the cost, which may be higher)\n" in some
    )
    assert (
        "requests in which Anthropic read two customer messages as one: 12 (no reply text stood "
        "between them; a local model does not do this)\n"
    ) in some


def test_a_negative_control_describes_its_one_record_once():
    arm = hosted()
    text = compare_report([arm, arm], pack=guard_pack(), negative_control=True)
    assert text.count("- **claude-haiku-5-5") == text.count("## Hosted arms") == 1


def test_a_report_of_local_arms_says_nothing_of_hosted_ones():
    arms = [local(), local("l2", model=GEMMA)]
    for text in (compare_report(arms, pack=guard_pack()), rank_report(arms, pack=guard_pack())):
        assert "hosted" not in text.lower()


# --- other runs of a hosted arm that a report leaves out ---

UNDERSTANDING = "guard-judge-understanding"


def left_out(*run_ids):
    named = ", ".join(f"`{i}`" for i in run_ids)
    return (
        "  - **other stored runs of this model on the same pack version and content, not in this "
        f"report: {len(run_ids)}** ({named})\n"
    )


def kept(root, run_id, at, *, model=None, session="s1", **more):
    """A stored record of the pack as it is now, hosted without a `model`."""
    loaded = load_pack(root / "packs" / UNDERSTANDING)
    on_pack = {
        "packId": UNDERSTANDING, "packVersion": loaded.packVersion,
        "packContentHash": loaded.contentHash, "startedAt": at, **more,
    }  # fmt: skip
    if model is None:
        record = hosted(run_id, **on_pack)
    else:
        record = run(
            run_id, items=[item(f"i{i}", correct=i < 5) for i in range(10)],
            fingerprint_fields=model_fields(modelKey=model, **on_pack),
        )  # fmt: skip
    store(replace(record, sessionId=session), root)


def test_compare_and_rank_name_the_runs_of_a_hosted_arm_they_leave_out(root, bench):
    """Three runs of the hosted model on the pack as it is; on another version, on other content and
    of a local model there are more, which do not count."""
    at = "2026-12-24T1{}:00:00Z".format
    kept(root, "a1", at(0))
    both = ["--pack", UNDERSTANDING, "--models", f"{HAIKU},{QWEN}"]
    kept(root, "b1", at(1), model=QWEN)
    kept(root, "b2", at(2), model=QWEN)
    for text in (bench("compare", *both), bench("rank", "--pack", UNDERSTANDING)):
        assert "## Hosted arms" in text and "other stored runs" not in text

    kept(root, "a0-version", at(0), packVersion="0.9.0")
    kept(root, "a0-content", at(0), packContentHash="b" * 64)
    for text in (bench("compare", *both), bench("rank", "--pack", UNDERSTANDING)):
        assert "run `a1`" in text and "other stored runs" not in text

    kept(root, "a2", at(3))
    for text in (bench("compare", *both), bench("rank", "--pack", UNDERSTANDING)):
        assert "run `a2`" in text and text.count(left_out("a1")) == 1

    kept(root, "a3", at(4), session="s2")
    for command in (["compare", *both], ["rank", "--pack", UNDERSTANDING]):
        text = bench(*command)
        assert "run `a3`" in text and text.count(left_out("a1", "a2")) == 1
        # A session's own newest run is chosen; the later one of another session is left out too.
        text = bench(*command, "--session", "s1")
        assert "run `a2`" in text and text.count(left_out("a1", "a3")) == 1


def test_two_hosted_runs_in_one_report_leave_out_only_the_others():
    arms = [hosted("h1"), hosted("h2", right=5)]
    # another hosted model, and a local one that has the hosted model's name
    unlike = [hosted("h9", modelKey="claude-next"), local("l9", model=HAIKU)]
    others = cli._hosted_not_shown([hosted("h0"), *unlike, *arms, local()], arms)
    assert others == {"h1": ["h0"], "h2": ["h0"]}
    assert cli._hosted_not_shown([hosted("h0"), local("l0"), local()], [local()]) == {}


# --- decision-point packs, through the command line ---


@pytest.fixture
def root(tmp_path):
    (tmp_path / "packs").symlink_to(ROOT / "packs")
    return tmp_path


@pytest.fixture
def bench(root, capsys):
    """Runs a command; its output is in `out` and `err`."""

    def command(*argv, code=0):
        capsys.readouterr()
        assert cli.main([*argv, "--root", str(root)]) == code
        command.out, command.err = capsys.readouterr()
        return command.out

    return command


def answered(n, expected, answer, outcome="pass"):
    metric = "agreeWhenYes" if expected else "agreeWhenNo"
    return ItemResult(
        itemId=f"i{n}", pairingKey=(f"i{n}",), outcome=outcome, scoreable={metric: True},
        counts={metric: int(answer == expected)}, timing=None, detail={"answer": answer},
    )  # fmt: skip


def unanswered(n):
    return ItemResult(
        itemId=f"i{n}", pairingKey=(f"i{n}",), outcome="unrunnable", scoreable={}, counts={},
        timing=None, detail={},
    )  # fmt: skip


#: Four items with the label yes: three answered yes, one reply not parsed (which counts as no).
#: Five with the label no: answered no. One reply cut off.
TEN = [
    *(answered(n, True, True) for n in range(3)),
    answered(3, True, False, outcome="parse_failure"),
    *(answered(n, False, False) for n in range(4, 9)),
    unanswered(9),
]


def stored(root, run_id, *, pack=JOIN_IN, model=None, at="2026-12-24T10:00:00Z", items=TEN, **more):
    """A stored record of `pack`, hosted without a `model`."""
    loaded = load_pack(root / "packs" / pack)
    on_pack = {
        "packId": pack, "packVersion": loaded.packVersion, "packContentHash": loaded.contentHash,
        "startedAt": at, **more,
    }  # fmt: skip
    if model is None:
        fields, surface = hosted_fields(**on_pack), "hosted-chat"
    else:
        fields, surface = model_fields(modelKey=model, **on_pack), "chat"
    if pack == JOIN_IN:
        aggregates = agreement.aggregate(items, pack=loaded)
    else:
        metric = "falseAdvanceRate" if pack == GUARD else "agree[order]"
        aggregates, items = classification_aggregates(0, 0, metric=metric), []
    record = run(
        run_id, fingerprint_fields=fields, call_surface=surface, role=loaded.role,
        items=list(items), aggregates=aggregates,
    )  # fmt: skip
    store(record, root)
    return record


@pytest.mark.parametrize("pack", DECISION_POINTS)
def test_the_formal_compare_takes_no_hosted_arm(root, bench, pack):
    stored(root, "h1", pack=pack)
    stored(root, "l1", pack=pack, model=QWEN)
    at = ("compare", "--pack", pack, "--session", "s1", "--models")
    for models in (HAIKU, f"{HAIKU},{QWEN}", f"{QWEN},{HAIKU}"):
        assert bench(*at, models, code=2) == ""
        assert "claude-haiku-5-5 is a hosted arm" in bench.err and "side-by-side" in bench.err
    assert "there is no bar to state" in bench(*at, QWEN)


def rows(text, start):
    """The cells of the table lines that start with `start`."""
    return [
        [c.strip() for c in line.strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith(f"| {start}")
    ]


def test_side_by_side_shows_both_models_numbers(root, bench):
    stored(root, "h1", hostedReplyCount=10, hostedCutOffCount=1, hostedCostNanoUsd=2_500_000)
    stored(root, "l1", model=QWEN, items=[answered(0, True, False), *TEN[1:9]])
    text = bench("side-by-side", "--pack", JOIN_IN)

    # not parsed 1, cut off 1 of 10, not scored 1; a local model's cut-off replies are not measured
    assert rows(text, "claude") == [
        [LABELLED, "h1", "10", "1", "1 of 10", "1", "US$ 0.002500"]
    ]
    assert rows(text, "qwen") == [[QWEN, "l1", "9", "1", "not measured", "0", "none (local)"]]
    # Wilson at z = 1.959964, z^2 = 3.841459, for 3 of 4:
    #   centre (0.75 + z^2/8) / (1 + z^2/4) = 1.230182 / 1.960365 = 0.627527
    #   half   z * sqrt(0.75*0.25/4 + z^2/64) / 1.960365 = 0.640813 / 1.960365 = 0.326885
    # 2 of 4: centre 0.5, half z * sqrt(0.0625 + z^2/64) / 1.960365 = 0.349896
    # 5 of 5: from 1 / (1 + z^2/5) = 1 / 1.768292 = 0.565518 to 1
    assert rows(text, "agree") == [
        ["agreeWhenYes", LABELLED, "3/4", "0.750", "[0.301, 0.954]"],
        ["agreeWhenYes", QWEN, "2/4", "0.500", "[0.150, 0.850]"],
        ["agreeWhenNo", LABELLED, "5/5", "1.000", "[0.566, 1.000]"],
        ["agreeWhenNo", QWEN, "5/5", "1.000", "[0.566, 1.000]"],
    ]
    # one of ten is above 2%
    assert "## Hosted arms" in text and "limited by the reply cap of 256 tokens" in text
    assert f"- **{LABELLED}** — run `h1`\n" in text
    [written] = (root / "reports").iterdir()
    assert written.name.startswith(f"{JOIN_IN}-side-by-side-")
    assert written.read_text() in text


def test_every_item_outside_the_rates_counts_as_not_scored(root, bench):
    """Whatever its outcome: a local call that timed out is a failure there, not `unrunnable`."""
    late = replace(unanswered(8), outcome="fail")
    stored(root, "l1", model=QWEN, items=[*TEN[:8], late, unanswered(9)])
    assert rows(bench("side-by-side", "--pack", JOIN_IN), "qwen")[0][5] == "2"


@pytest.mark.parametrize("pack", DECISION_POINTS)
def test_the_view_explains_its_columns_metrics_and_unreadable_replies(root, bench, pack):
    stored(root, "l1", pack=pack, model=QWEN)
    text = bench("side-by-side", "--pack", pack)
    assert "\n- `k/n`: the metric covers n items, and counts k of them." in text
    assert "\n- `95% Wilson`: the range in which the model's true rate plausibly lies." in text
    explained = [line.split(":")[0] for line in text.splitlines() if line.startswith("- `")][2:]
    correct = "So on an item whose right answer is `no`, an unreadable reply counts as correct."
    assert explained[: len(METRICS[pack])] == METRICS[pack]
    assert (correct in text) == (pack != MESSAGE_TYPE)
    assert ("an answer with no label, which is never correct" in text) == (pack == MESSAGE_TYPE)


METRICS = {
    GUARD: ["- `falseAdvanceRate`", "- `falseSuspendRate`", "- `advanceRecall`",
            "- `…ByUnderstanding` and `…ByTurns`", "- `sideCheck…`"],
    JOIN_IN: ["- `agreeWhenYes`", "- `agreeWhenNo`"],
    MESSAGE_TYPE: ["- `agree[order]` and the others"],
}  # fmt: skip


def test_unreadable_replies_are_scored_as_the_view_says():
    """On the packs' own items with the packs' own scorers: right where the answer is `no`."""
    timing = ItemTiming(wallClockMs=None, calls=(), withheldFor=None)
    garbled = ChatResult(
        message={"content": "I am not sure."}, tool_calls=(), toolCallForm="prose", stats=None,
        model_info=None, runtime=None, usage=None, wallClockMs=None,
    )  # fmt: skip
    for name, scorer in ((GUARD, classification), (JOIN_IN, agreement), (MESSAGE_TYPE, agreement)):
        pack = load_pack(ROOT / "packs" / name)
        for given in list(pack.iter_items())[:40]:
            scored = scorer.score_item(given, garbled, timing, pack=pack)
            assert scored.outcome == "parse_failure"
            [counted] = set(scored.counts.values())
            if name == GUARD:  # these metrics count wrong answers
                counted = 1 - counted
            assert counted == (given["expected"] is False)


def test_models_tested_labels_a_hosted_model(root, bench):
    stored(root, "l1", model=QWEN)
    assert bench("models", "--tested") == f"{QWEN}\n"
    stored(root, "h1")
    stored(root, "h2")
    for argv in ((), ("--pack", JOIN_IN), ("--role", "join-in-judge")):
        assert sorted(bench("models", "--tested", *argv).splitlines()) == [LABELLED, QWEN]
    assert bench("models", "--tested", "--pack", GUARD) == ""


def test_a_metric_nobody_scored_is_shown_as_such(root, bench):
    stored(root, "l1", model=QWEN, items=TEN[:4])
    text = bench("side-by-side", "--pack", JOIN_IN)
    assert rows(text, "agreeWhenNo") == [["agreeWhenNo", QWEN, "0/0", "—", "— (no observations)"]]


def test_a_count_over_another_unit_gets_no_interval():
    metric = BinaryMetric(name="m", successes=3, n=4, unit="turn")
    assert report._side_by_side_rate_cells(metric, "item") == (
        "3/4 | 0.750 | — (n is turns; not the analysis unit)"
    )


def test_the_latest_run_is_shown_and_older_ones_are_named(root, bench):
    """By start time: the file names sort the other way."""
    stored(root, "z-first", at="2026-12-24T10:00:00Z", items=TEN[:4])
    stored(root, "m-second", at="2026-12-24T11:00:00Z", items=TEN[:3])
    stored(root, "a-third", at="2026-12-24T12:00:00Z")
    text = bench("side-by-side", "--pack", JOIN_IN)
    assert [r[1] for r in rows(text, "claude")] == ["a-third"]
    assert (
        "- `claude-haiku-5-5` has 2 older run(s) on the same content, not shown: `z-first`, "
        "`m-second`\n"
    ) in text
    assert "No model shown has an older run" not in text


def test_without_older_runs_that_is_said(root, bench):
    stored(root, "h1")
    text = bench("side-by-side", "--pack", JOIN_IN)
    assert "- No model shown has an older run on the same content.\n" in text
    assert "older run(s)" not in text
    assert "- Runs on another version or content of this pack, left out: 0\n" in text


def test_runs_on_another_version_or_content_are_left_out_and_counted(root, bench):
    later = "2026-12-25T10:00:00Z"
    stored(root, "h1")
    stored(root, "h-version", at=later, packVersion="v0")
    stored(root, "h-content", at=later, packContentHash="b" * 64)
    stored(root, "l-content", at=later, model=QWEN, packContentHash="b" * 64)
    text = bench("side-by-side", "--pack", JOIN_IN)
    assert [r[1] for r in rows(text, "claude")] == ["h1"] and rows(text, "qwen") == []
    assert (
        "- Runs on another version or content of this pack, left out: 3 (`claude-haiku-5-5` 2, "
        "`qwen/qwen3-4b-2507` 1)\n"
    ) in text
    chosen = bench("side-by-side", "--pack", JOIN_IN, "--models", HAIKU)
    assert "left out: 2 (`claude-haiku-5-5` 2)\n" in chosen
    assert bench("side-by-side", "--pack", JOIN_IN, "--models", QWEN, code=2) == ""
    assert "'qwen/qwen3-4b-2507' (1 on another version or content)" in bench.err


def test_models_are_shown_in_the_order_asked_for(root, bench):
    for run_id, model in (("h1", None), ("l1", QWEN), ("l2", GEMMA)):
        stored(root, run_id, model=model)
    at = ("side-by-side", "--pack", JOIN_IN)
    in_order = lambda text: [r[1] for r in rows(text, "agreeWhenYes")]  # noqa: E731
    assert in_order(bench(*at)) == [LABELLED, GEMMA, QWEN]
    assert in_order(bench(*at, "--models", f"{QWEN}, {HAIKU}")) == [QWEN, LABELLED]
    for wrong in (f"{QWEN},{QWEN}", ",", ""):
        bench(*at, "--models", wrong, code=2)
        assert "--models needs one or more different keys" in bench.err
    bench(*at, "--models", f"{QWEN},typo", code=2)
    assert "'typo' (0 on another version or content)" in bench.err


def test_a_candidate_is_no_chat_model(root, bench):
    loaded = load_pack(root / "packs" / JOIN_IN)
    fields = decisions_fields(
        packId=JOIN_IN, packVersion=loaded.packVersion, packContentHash=loaded.contentHash
    )
    candidate = run(
        "c1", fingerprint_fields=fields, call_surface="decisions", role=loaded.role, items=TEN,
        aggregates=agreement.aggregate(TEN, pack=loaded),
    )  # fmt: skip
    store(candidate, root)
    text = bench("side-by-side", "--pack", JOIN_IN)
    assert "c1" not in text and "No chat model has a usable run on it.\n" in text
    assert "left out: 0" in text and "No model shown" not in text and "## Results" not in text
    bench("side-by-side", "--pack", JOIN_IN, "--models", candidate.armKey, code=2)
    assert "no stored chat-model run" in bench.err


def test_a_record_that_disagrees_with_itself_or_cannot_be_read_is_named_not_shown(root, bench):
    good = stored(root, "h1")
    wrong = classification_aggregates(4, 5, metric="agreeWhenYes")
    store(replace(good, runId="h2", aggregates=wrong, fingerprint=replace(
        good.fingerprint, fields={**good.fingerprint.fields, "startedAt": "2026-12-25T10:00:00Z"}
    )), root)  # fmt: skip
    (root / "results" / "runs" / "torn.json").write_text("{")
    text = bench("side-by-side", "--pack", JOIN_IN)
    assert "- `torn.json` — unparseable" in text
    assert "- `h2` — aggregates disagree with items: `agreeWhenYes` (declared n=5, count" in text
    assert rows(text, "claude") == [] and "not shown: `h1`" in text


def test_records_of_two_schemas_are_announced(root):
    loaded = load_pack(root / "packs" / JOIN_IN)
    one, two = stored(root, "h1"), stored(root, "l1", model=QWEN)
    two = replace(two, fingerprint=replace(
        two.fingerprint, fields={**two.fingerprint.fields, "benchSchemaVersion": 2}
    ))  # fmt: skip

    def text(*shown):
        return report.side_by_side_report(
            report.SideBySideRuns(shown=shown, older={}, other_content={}),
            pack=cli.pack_ref_from_manifest(loaded.root / "pack.json"),
            decision_point=report.DecisionPointPack.from_pack(loaded),
        )

    assert "SCHEMA VERSIONS IN THIS COMPARISON** — 1, 2." in text(one, two)
    assert "SCHEMA VERSIONS" not in text(one)


NOTICE = (
    "> **Claude models generated and labelled this pack's data**: inputs generated by "
    "anthropic/claude-opus-4-8, labels by anthropic/claude-sonnet-5-5, unreviewed."
)


def test_the_notice_is_checked_on_every_decision_point_pack():
    """It names Claude models, so a pack generated or labelled by others would need another one."""
    packs = {p.parent.name for p in (ROOT / "packs").glob("*/pack.json")}
    assert set(DECISION_POINTS) == {
        p for p in packs if "decisionPoint" in load_pack(ROOT / "packs" / p).manifest
    }


@pytest.mark.parametrize("pack", DECISION_POINTS)
@pytest.mark.parametrize("models", [(), (QWEN,), (None,), (None, QWEN)])
def test_the_data_notice_appears_whatever_is_shown(root, bench, pack, models):
    for model in models:
        stored(root, f"{model or 'h1'}".replace("/", "_"), pack=pack, model=model)
    text = bench("side-by-side", "--pack", pack)
    assert text.count(NOTICE) == 1
    assert text.count(DIFFERENCE) == bool(models)
    assert ("## Hosted arms" in text) == (None in models)


JUDGING = re.compile(
    r"\b(pass(es|ed)?|fail(s|ed)?|met|holds|worse|wins?|beats?|verdict|bar|significan\w*"
    r"|distinguishable|p-value|mcnemar|holm|requirement)\b",
    re.IGNORECASE,
)


@pytest.mark.parametrize("pack", DECISION_POINTS)
def test_no_word_of_the_view_judges(root, bench, pack, monkeypatch):
    """Over the repository's own local runs and a hosted one; nothing of the bar's code runs."""

    class Untouchable:
        def __getattr__(self, name):
            raise AssertionError(f"decision_stats.{name} was used")

    def never(*args, **kw):
        raise AssertionError("the bar was rendered")

    monkeypatch.setattr(report, "decision_stats", Untouchable())
    monkeypatch.setattr(report, "_render_decision_bar", never)
    runs = root / "results" / "runs"
    runs.mkdir(parents=True)
    for path in (ROOT / "results" / "runs").glob(f"{pack}-*.json"):
        (runs / path.name).symlink_to(path)
    stored(root, "h1", pack=pack)
    text = bench("side-by-side", "--pack", pack)
    assert LABELLED in text and QWEN in text
    said = "_This view describes stored results and states no pass or fail._"
    assert text.count(said) == 1
    assert not JUDGING.search(text.replace(said, ""))
    assert ("a lower rate is better" in text) == (pack == GUARD)


def test_side_by_side_is_for_decision_points_and_finds_packs_from_anywhere(
    tmp_path, bench, monkeypatch, capsys
):
    bench("side-by-side", "--pack", "nlq-structured-query", code=2)
    assert "nlq-structured-query is not one" in bench.err
    bench("side-by-side", "--pack", "no-such-pack", code=4)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # as `model-bench/run.sh side-by-side` from the repository root
    assert cli.main(["side-by-side", "--pack", "nlq-structured-query"]) == 2
    assert "is not one" in capsys.readouterr().err and not list(elsewhere.iterdir())
