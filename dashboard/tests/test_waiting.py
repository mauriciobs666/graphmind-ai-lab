"""Waiting on the owner: (a) questions, (b) unplanned requirements, (c) open documents whose
review says "needs changes" (plan 3.1; offline, over scratch trees and a fake graph)."""

from __future__ import annotations

import json

import pytest
from graphfakes import FakeGraph, build, doc, paused_row, req_row, review_row

from dashboard.checks.waiting import (
    NOT_FOUND,
    collect_waiting,
    has_plan,
    resolve_subject,
)
from dashboard.model import Finding

REVIEW = "docs/reviews/foo.md"


def kinds(findings: list[Finding]) -> list[str]:
    return [f.kind for f in findings]


def titles(findings: list[Finding]) -> list[str]:
    return [f.title for f in findings]


# --- (a) a paused unit's question --------------------------------------------------------------


def test_a_paused_unit_shows_its_question_and_date(tmp_path):
    g = FakeGraph(paused=[paused_row("U3", "which port?", asked="2026-11-01")])
    (f,) = collect_waiting(g, tmp_path)
    assert f.kind == "question" and f.area == "waiting" and f.source == "coordination"
    assert "U3" in f.title and "which port?" in f.title
    assert f.detail["question"] == "which port?"
    assert f.detail["asked on"] == "2026-11-01"
    assert f.detail["ledger"] == "a/docs/plans/x-coordination.md"


def test_a_paused_unit_without_a_question_is_still_listed_and_says_so(tmp_path):
    g = FakeGraph(paused=[paused_row("U4", None, asked=None)])
    (f,) = collect_waiting(g, tmp_path)
    assert f.detail["question"] == "not recorded" and f.detail["asked on"] == "not recorded"
    assert "no question" in f.title


def test_question_and_status_text_are_redacted_and_stripped(tmp_path):
    secret = "AKIA" + "ABCDEFGH12345678"
    g = FakeGraph(
        paused=[
            paused_row(question=f"use \x1b[31m{secret}\x1b[0m\u202e now", status_text=f"k {secret}")
        ]
    )
    (f,) = collect_waiting(g, tmp_path)
    blob = json.dumps([f.title, dict(f.detail)], ensure_ascii=False)
    assert secret not in blob and "\x1b" not in blob and "\u202e" not in blob
    assert "[redacted]" in f.detail["question"] and "[redacted]" in f.detail["status text"]


def test_a_long_title_is_clipped_to_one_line_but_the_drill_down_keeps_the_text(tmp_path):
    q = "word " * 100
    (f,) = collect_waiting(FakeGraph(paused=[paused_row(question=q)]), tmp_path)
    assert len(f.title) <= 140 and "\n" not in f.title
    assert f.detail["question"] == " ".join(["word"] * 100)


# --- (b) Ready for design with no plan ---------------------------------------------------------


def ready(tmp_path, files: dict[str, str], path: str = "a/docs/requirements/x.md"):
    build(tmp_path, {path: doc("Ready for design"), **files})
    return collect_waiting(FakeGraph(ready=[req_row(path)]), tmp_path)


def test_ready_for_design_with_no_plan_is_listed(tmp_path):
    (f,) = ready(tmp_path, {})
    assert f.kind == "unplanned-requirement"
    assert f.detail["requirement"] == "a/docs/requirements/x.md"
    assert f.detail["expected plan"] == "a/docs/plans/x.md"


@pytest.mark.parametrize("plan", ["a/docs/plans/x.md", "a/docs/plans/x2.md", "a/docs/plans/x13.md"])
def test_a_plan_or_a_numbered_successor_clears_it(tmp_path, plan):
    assert ready(tmp_path, {plan: doc()}) == []


@pytest.mark.parametrize(
    "near_miss",
    [
        "a/docs/plans/x-coordination.md",  # a ledger is not a plan
        "a/docs/plans/x-y.md",  # another topic whose slug starts with ours
        "a/docs/plans/xx.md",
        "a/docs/plans/x2-coordination.md",
        "b/docs/plans/x.md",  # another component's plan
        "docs/plans/x.md",  # the repo-root plan of the same slug
        "a/docs/reviews/x.md",
    ],
)
def test_files_that_are_not_the_plan_do_not_clear_it(tmp_path, near_miss):
    assert kinds(ready(tmp_path, {near_miss: doc()})) == ["unplanned-requirement"]


def test_the_root_requirement_looks_for_the_root_plan(tmp_path):
    path = "docs/requirements/dash.md"
    assert has_plan(build(tmp_path, {"docs/plans/dash2.md": doc()}), path)
    assert not has_plan(build(tmp_path / "other", {"a/docs/plans/dash.md": doc()}), path)


# --- (c) the subject of a review, in the plan's order ------------------------------------------


def needs(tmp_path, files: dict[str, str], review: str = REVIEW):
    build(tmp_path, {review: doc(body="Verdict: needs changes"), **files})
    return collect_waiting(FakeGraph(reviews=[review_row(review)]), tmp_path)


def test_a_review_of_an_active_document_appears_with_its_subject(tmp_path):
    (f,) = needs(tmp_path, {"docs/plans/foo.md": doc("active")})
    assert f.kind == "needs-changes"
    assert f.detail["subject"] == "docs/plans/foo.md" and f.detail["subject status"] == "active"
    assert f.detail["found by"] == "slug rule"
    assert f.detail["verdict"] == "needs changes"


@pytest.mark.parametrize("status", ["archived", "superseded"])
def test_a_review_of_a_closed_document_does_not_appear(tmp_path, status):
    assert needs(tmp_path, {"docs/plans/foo.md": doc(status)}) == []


@pytest.mark.parametrize("status", ["Ready for design", "Interviewing", "active"])
def test_any_other_status_counts_as_open(tmp_path, status):
    assert kinds(needs(tmp_path, {"docs/requirements/foo.md": doc(status)})) == ["needs-changes"]


def test_a_family_with_one_archived_and_one_active_file_appears(tmp_path):
    files = {"docs/plans/foo.md": doc("archived"), "docs/plans/foo2.md": doc("active")}
    (f,) = needs(tmp_path, files)
    assert f.detail["subject status"] == "archived, active"


def test_a_family_of_only_closed_files_does_not_appear(tmp_path):
    files = {"docs/plans/foo.md": doc("archived"), "docs/plans/foo2.md": doc("superseded")}
    assert needs(tmp_path, files) == []


def test_no_subject_found_keeps_the_review_and_labels_it(tmp_path):
    (f,) = needs(tmp_path, {})
    assert f.detail["subject"] == NOT_FOUND and f.detail["found by"] == NOT_FOUND


def test_a_subject_with_no_header_is_treated_as_open(tmp_path):
    (f,) = needs(tmp_path, {"docs/plans/foo.md": "# no header here\n"})
    assert f.detail["subject status"] == "no header"


def test_status_decides_not_mere_existence(tmp_path):
    """A subject that exists but is archived must not count: the rule is about openness."""
    assert needs(tmp_path, {"docs/plans/foo.md": doc("archived")}) == []
    tmp2 = tmp_path / "second"
    assert kinds(needs(tmp2, {"docs/plans/foo.md": doc("active")})) == ["needs-changes"]


# step by step: Reviews: header (own and inverse), slug rule (component and root), cited path, none


def subject(tmp_path, files, review="model-bench/docs/reviews/foo.md"):
    build(tmp_path, {review: doc(), **files})
    return resolve_subject(tmp_path, review)


def test_step1_the_reviews_header_of_the_subject_names_this_review(tmp_path):
    files = {
        "docs/plans/other.md": doc("active", " · **Reviews:** `model-bench/docs/reviews/foo.md`")
    }
    s = subject(tmp_path, files)
    assert (s.step, s.paths) == (1, ("docs/plans/other.md",))


def test_step1_a_component_document_may_cite_the_review_relative_to_itself(tmp_path):
    files = {
        "model-bench/docs/plans/p.md": doc(
            "active", " · **Reviews:** `docs/reviews/a.md` · `docs/reviews/foo.md`"
        )
    }
    s = subject(tmp_path, files)
    assert (s.step, s.paths) == (1, ("model-bench/docs/plans/p.md",))


def test_step1_the_reviews_header_of_the_review_itself_names_the_subject(tmp_path):
    review = "docs/reviews/foo.md"
    files = {
        review: doc("active", " · **Reviews:** `docs/plans/target.md`"),
        "docs/plans/target.md": doc(),
    }
    s = resolve_subject(build(tmp_path, files), review)
    assert (s.step, s.paths) == (1, ("docs/plans/target.md",))


def test_step1_a_header_naming_a_missing_file_is_not_a_hit(tmp_path):
    review = "docs/reviews/foo.md"
    s = resolve_subject(
        build(tmp_path, {review: doc("active", " · **Reviews:** `docs/plans/none.md`")}), review
    )
    assert s.step is None


def test_step2_slug_rule_in_the_reviews_component(tmp_path):
    s = subject(tmp_path, {"model-bench/docs/manuals/foo.md": doc()})
    assert (s.step, s.paths) == (2, ("model-bench/docs/manuals/foo.md",))


def test_step2_slug_rule_also_searches_the_repo_root(tmp_path):
    s = subject(tmp_path, {"docs/plans/foo.md": doc("archived")})
    assert (s.step, s.paths, s.statuses) == (2, ("docs/plans/foo.md",), ("archived",))
    assert not s.open


@pytest.mark.parametrize(
    "review_name",
    [
        "foo-ml",
        "foo-impl",
        "foo-graph",
        "foo-rca",
        "foo-report",
        "foo-coordination",
        "foo-security",
        "foo2",
        "foo3-security",
    ],
)
def test_step2_strips_one_role_suffix_and_a_trailing_ordinal(tmp_path, review_name):
    review = f"docs/reviews/{review_name}.md"
    build(tmp_path, {review: doc(), "docs/plans/foo.md": doc()})
    assert resolve_subject(tmp_path, review).paths == ("docs/plans/foo.md",)


def test_step2_the_family_spans_ordinals(tmp_path):
    review = "docs/reviews/spec3-security.md"
    build(
        tmp_path,
        {review: doc(), "docs/plans/spec2.md": doc("superseded"), "docs/plans/spec3.md": doc()},
    )
    s = resolve_subject(tmp_path, review)
    assert s.paths == ("docs/plans/spec2.md", "docs/plans/spec3.md") and s.open


def test_step2_a_slug_that_merely_ends_like_a_role_keeps_its_own_name(tmp_path):
    review = "docs/reviews/coordination-graph.md"
    build(
        tmp_path,
        {review: doc(), "docs/requirements/coordination-graph.md": doc("Ready for design")},
    )
    assert resolve_subject(tmp_path, review).paths == ("docs/requirements/coordination-graph.md",)


def test_step3_the_first_cited_existing_docs_path_in_the_first_15_lines(tmp_path):
    review = "docs/reviews/foo.md"
    body = "Scope: `docs/plans/missing.md` then `docs/plans/real.md` and `docs/manuals/later.md`"
    files = {review: doc(body=body), "docs/plans/real.md": doc(), "docs/manuals/later.md": doc()}
    s = resolve_subject(build(tmp_path, files), review)
    assert (s.step, s.paths) == (3, ("docs/plans/real.md",))


def test_step3_a_path_after_line_15_is_not_read(tmp_path):
    review = "docs/reviews/foo.md"
    text = doc(body="\n" * 20 + "see `docs/plans/real.md`")
    s = resolve_subject(build(tmp_path, {review: text, "docs/plans/real.md": doc()}), review)
    assert s.step is None


def test_step3_a_cited_review_or_the_review_itself_is_not_a_subject(tmp_path):
    review = "docs/reviews/foo.md"
    text = doc(body="this is `docs/reviews/foo.md`, after `docs/reviews/other.md`")
    s = resolve_subject(build(tmp_path, {review: text, "docs/reviews/other.md": doc()}), review)
    assert s.step is None


def test_step3_a_component_review_may_cite_a_path_relative_to_its_component(tmp_path):
    review = "model-bench/docs/reviews/foo.md"
    files = {review: doc(body="see `docs/plans/p.md`"), "model-bench/docs/plans/p.md": doc()}
    s = resolve_subject(build(tmp_path, files), review)
    assert (s.step, s.paths) == (3, ("model-bench/docs/plans/p.md",))


def test_order_header_beats_slug_beats_cited_path(tmp_path):
    review = "docs/reviews/foo.md"
    files = {
        review: doc(body="see `docs/plans/cited.md`"),
        "docs/plans/cited.md": doc(),
        "docs/plans/foo.md": doc(),
        "docs/plans/hdr.md": doc("active", " · **Reviews:** `docs/reviews/foo.md`"),
    }
    build(tmp_path, files)
    assert resolve_subject(tmp_path, review).paths == ("docs/plans/hdr.md",)
    (tmp_path / "docs/plans/hdr.md").unlink()
    assert resolve_subject(tmp_path, review).paths == ("docs/plans/foo.md",)
    (tmp_path / "docs/plans/foo.md").unlink()
    assert resolve_subject(tmp_path, review).paths == ("docs/plans/cited.md",)


def test_paths_that_escape_the_repo_are_never_read(tmp_path):
    root = tmp_path / "repo"
    review = "docs/reviews/foo.md"
    build(tmp_path, {"outside.md": doc("active")})
    build(
        root,
        {
            review: doc(
                "active", " · **Reviews:** `../outside.md`", body="see `docs/../../outside.md`"
            )
        },
    )
    assert resolve_subject(root, review).step is None


# the planted wrong-subject case (plan 3.1): small-model-benchmarking


SMB = "small-model-benchmarking"
SMB_REVIEW = f"model-bench/docs/reviews/{SMB}.md"
SMB_ROOT_REVIEW = f"docs/reviews/{SMB}.md"


def smb_tree() -> dict[str, str]:
    """The real shape: the root plan's Reviews: header names the ROOT review, a different file
    from the component review, which reviews the component's manual."""
    return {
        SMB_REVIEW: doc("active", body="Verdict: needs changes"),
        SMB_ROOT_REVIEW: doc("active", body="Verdict: needs changes"),
        f"model-bench/docs/manuals/{SMB}.md": doc("active"),
        f"docs/requirements/{SMB}.md": doc("archived"),
        f"docs/plans/{SMB}.md": doc("archived", f" · **Reviews:** `{SMB_ROOT_REVIEW}`"),
    }


def test_the_component_review_stays_open_through_the_slug_rule_to_the_active_manual(tmp_path):
    build(tmp_path, smb_tree())
    s = resolve_subject(tmp_path, SMB_REVIEW)
    assert s.step == 2 and f"model-bench/docs/manuals/{SMB}.md" in s.paths
    assert s.open
    found = collect_waiting(FakeGraph(reviews=[review_row(SMB_REVIEW)]), tmp_path)
    assert [f.detail["review"] for f in found] == [SMB_REVIEW]


def test_the_root_review_closes_through_the_plan_header_that_names_it(tmp_path):
    build(tmp_path, smb_tree())
    s = resolve_subject(tmp_path, SMB_ROOT_REVIEW)
    assert (s.step, s.paths, s.statuses) == (1, (f"docs/plans/{SMB}.md",), ("archived",))
    assert collect_waiting(FakeGraph(reviews=[review_row(SMB_ROOT_REVIEW)]), tmp_path) == []


def test_one_open_subject_among_closed_ones_keeps_the_review(tmp_path):
    """`any`, not `all`: the family here is manual (active) + requirement and plan (archived)."""
    build(tmp_path, smb_tree())
    assert resolve_subject(tmp_path, SMB_REVIEW).statuses.count("archived") == 2


def test_a_root_review_is_not_closed_by_another_components_header(tmp_path):
    build(
        tmp_path,
        {
            "docs/reviews/x.md": doc(body="Verdict: needs changes"),
            "falkor-chat/docs/reviews/x.md": doc(),
            "falkor-chat/docs/plans/other.md": doc(
                "archived", " · **Reviews:** `docs/reviews/x.md`"
            ),
        },
    )
    assert resolve_subject(tmp_path, "docs/reviews/x.md").step is None
    assert resolve_subject(tmp_path, "falkor-chat/docs/reviews/x.md").step == 1


# a cited path (step 3) may keep a review open but never close it


def test_a_review_of_a_diff_that_cites_an_archived_plan_still_appears(tmp_path):
    review = "docs/reviews/diff-review.md"
    body = "Scope: the uncommitted diff, baseline `docs/plans/old.md`.\nVerdict: needs changes"
    build(tmp_path, {review: doc(body=body), "docs/plans/old.md": doc("archived")})
    (f,) = collect_waiting(FakeGraph(reviews=[review_row(review)]), tmp_path)
    assert f.detail["found by"] == "cited path" and f.detail["subject status"] == "archived"


def test_a_review_whose_only_cited_path_is_an_archived_ledger_appears_as_not_found(tmp_path):
    review = "docs/reviews/u1.md"
    body = "Tracks `docs/plans/thing-coordination.md`.\nVerdict: needs changes"
    build(tmp_path, {review: doc(body=body), "docs/plans/thing-coordination.md": doc("archived")})
    (f,) = collect_waiting(FakeGraph(reviews=[review_row(review)]), tmp_path)
    assert f.detail["found by"] == NOT_FOUND


def test_a_cited_path_is_still_reported_but_slug_and_header_steps_may_close(tmp_path):
    assert (
        resolve_subject(
            build(
                tmp_path,
                {
                    "docs/reviews/c.md": doc(body="`docs/plans/p.md`"),
                    "docs/plans/p.md": doc("archived"),
                },
            ),
            "docs/reviews/c.md",
        ).step
        == 3
    )
    assert needs(tmp_path / "s", {"docs/plans/foo.md": doc("archived")}) == []  # step 2 closes


def test_a_component_review_whose_only_subject_is_an_archived_root_plan_is_closed(tmp_path):
    """Subject lookup must reach the repo root; a component-local one would find nothing."""
    review = "model-bench/docs/reviews/foo.md"
    build(tmp_path, {review: doc(), "docs/plans/foo.md": doc("archived")})
    assert collect_waiting(FakeGraph(reviews=[review_row(review)]), tmp_path) == []


# --- combined output ---------------------------------------------------------------------------


def test_all_three_kinds_come_back_in_a_stable_order_with_unique_ids(tmp_path):
    build(
        tmp_path,
        {
            "a/docs/requirements/x.md": doc("Ready for design"),
            REVIEW: doc(),
            "docs/plans/foo.md": doc(),
        },
    )
    g = FakeGraph(
        paused=[paused_row("U1"), paused_row("U2")],
        ready=[req_row("a/docs/requirements/x.md")],
        reviews=[review_row(REVIEW)],
    )
    fs = collect_waiting(g, tmp_path)
    assert kinds(fs) == ["question", "question", "unplanned-requirement", "needs-changes"]
    assert len({f.id for f in fs}) == 4
    assert [f.id for f in collect_waiting(g, tmp_path)] == [f.id for f in fs]


def test_only_read_queries_are_issued(tmp_path):
    g = FakeGraph()
    collect_waiting(g, tmp_path)
    assert len(g.ro_calls) == 3 and g.write_calls == []


def test_a_graph_failure_propagates_for_the_caller_to_map_to_unreadable(tmp_path):
    class Down(FakeGraph):
        def ro_query(self, *a, **k):
            raise ConnectionError("refused")

    with pytest.raises(ConnectionError):
        collect_waiting(Down(), tmp_path)


# --- redaction reaches free text only, never an identifier --------------------------------------

SECRET_SHAPED = "x-" + "9f8e7d6c5b4a39281706f5e4d3c2b1a0aa"  # 36 characters with digits and letters
AKIA_KEY = "AKIA" + "ABCDEFGH12345678"


def test_a_secret_shaped_path_survives_in_every_path_field_while_free_text_is_masked(tmp_path):
    ledger = f"a/docs/plans/{SECRET_SHAPED}-coordination.md"
    req = f"a/docs/requirements/{SECRET_SHAPED}.md"
    rev = f"a/docs/reviews/{SECRET_SHAPED}.md"
    build(tmp_path, {req: doc("Ready for design"), rev: doc()})
    g = FakeGraph(
        paused=[paused_row("U1", f"look at it {AKIA_KEY}", path=ledger)],
        ready=[req_row(req)],
        reviews=[{**review_row(rev), "verdict": f"needs changes, see {AKIA_KEY}"}],
    )
    q, r, n = collect_waiting(g, tmp_path)
    assert q.detail["ledger"] == ledger
    assert r.detail["requirement"] == req and r.detail["expected plan"].endswith(
        f"{SECRET_SHAPED}.md"
    )
    assert n.detail["review"] == rev and rev in n.title
    for f in (q, n):
        assert AKIA_KEY not in json.dumps([f.title, dict(f.detail)])
    assert q.detail["question"] == "look at it [redacted]"
    assert n.detail["verdict"] == "needs changes, see [redacted]"


def test_a_planted_question_leaks_nothing_and_keeps_its_path_and_slug(tmp_path):
    path = "docs/reviews/connected-code-graph-egress-spec3-indexer-security.md"
    slug = "a-fifty-character-slug-made-of-ordinary-lowercase-words"
    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        + "\n".join(
            "Qw9/Zx8/Yv7/Xu6/Wt5/Vs4/Ur3/Tq2/Sp1/Ro0/Qn9/Pm8/Ol7/Nk6/Mj5/Li4/Kh3/" for _ in range(3)
        )
        + "\n-----END RSA PRIVATE KEY-----"
    )
    secrets = [
        AKIA_KEY,
        "sk-" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4z",
        "Zq8Rt2KmL5wPx9YhN4cVb7Dg3Fj6Sa1TeUo0Ixy1",
        "b63891cf" * 8,
    ]
    question = f"see {path} and {slug}: {' '.join(secrets)}\n{pem}\x1b[31m\u202e done"
    (f,) = collect_waiting(FakeGraph(paused=[paused_row(question=question)]), tmp_path)
    blob = json.dumps([f.title, dict(f.detail)], ensure_ascii=False)
    assert not any(s in blob for s in secrets)
    assert (
        "BEGIN" not in blob
        and "Qw9/Zx8" not in blob
        and "\x1b" not in blob
        and "\u202e" not in blob
    )
    assert path in f.detail["question"] and slug in f.detail["question"]


def test_the_question_finding_keeps_a_secret_shaped_unit_and_ledger_unmasked(tmp_path):
    ledger = f"a/docs/plans/{SECRET_SHAPED}-coordination.md"
    (f,) = collect_waiting(
        FakeGraph(paused=[paused_row(SECRET_SHAPED, "plain question", path=ledger)]), tmp_path
    )
    assert f.detail["unit"] == SECRET_SHAPED and f.detail["ledger"] == ledger
    assert f.title.startswith(SECRET_SHAPED)


def test_a_hidden_directory_is_not_searched_for_reviews_headers(tmp_path):
    review = "docs/reviews/foo.md"
    hidden = {".stage/docs/plans/p.md": doc("active", f" · **Reviews:** `{review}`")}
    build(tmp_path, {review: doc(), **hidden})
    assert resolve_subject(tmp_path, review).step is None


def test_hostile_free_text_is_bounded_in_size_and_time(tmp_path):
    import time

    hostile = ("-----BEGIN " * 100_000) + ("\x1b[31m" * 100_000) + "A1" * 500_000
    t = time.monotonic()
    (f,) = collect_waiting(FakeGraph(paused=[paused_row(question=hostile)]), tmp_path)
    assert time.monotonic() - t < 2.0
    assert len(f.detail["question"]) <= 600 and len(f.title) <= 140
