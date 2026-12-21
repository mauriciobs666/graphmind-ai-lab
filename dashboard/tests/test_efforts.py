"""Efforts: registry fold, the document link rule, stage signals, the Delivered rule, facts (U2)."""

from __future__ import annotations

import pytest
from effortfakes import edoc, history, item_row, make_repo, unit_row

from dashboard.checks import efforts
from dashboard.checks.blocked import SourceUnreadable
from dashboard.checks.efforts import assess_efforts, scan_docs, slug_matches

PLAN = "a/docs/plans/{}.md"
REQ = "a/docs/requirements/{}.md"
LEDGER = "a/docs/plans/{}-coordination.md"
LEDGER_TABLE = "| Unit | Owner | Status |\n|---|---|---|\n| U1 | `coder` | queued |\n"


def by_id(assessments):
    return {a.effort.id: a for a in assessments}


def run(repo, *, units=(), items=()):
    return by_id(assess_efforts(repo.root, repo.identity(), list(units), list(items)))


# --- the efforts are the registry's features --------------------------------------------------


def test_efforts_are_the_registered_features_with_their_slug_title_and_home(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha work", "beta": "Beta work"})
    found = {e.id: e for e in efforts.registered_efforts(repo.identity())}
    assert set(found) == {repo.ids["alpha"], repo.ids["beta"]}
    alpha = found[repo.ids["alpha"]]
    assert (alpha.slug, alpha.title, alpha.home) == ("alpha", "Alpha work", "a")


def test_the_initiative_that_is_not_a_feature_is_not_an_effort(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    assert len(efforts.registered_efforts(repo.identity())) == 1


def test_an_unreadable_registry_raises_registry_unreadable(tmp_path):
    from coordgraph.identity import Identity

    with pytest.raises(SourceUnreadable) as err:
        efforts.registered_efforts(Identity(None, why="boom"))
    assert err.value.reason == "registry-unreadable"


# --- slug family ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stem,expected",
    [
        ("dashboard", True),
        ("dashboard2", True),
        ("dashboard4", True),
        ("dashboard-coordination", True),
        ("dashboard4-coordination", True),
        ("dashboard-report", True),
        ("dashboard-initiatives", False),
        ("dashboard-initiatives-coordination", False),
        ("mydashboard", False),
        ("dash", False),
    ],
)
def test_slug_family_matches_a_stem_with_at_most_one_role_suffix_and_digits(stem, expected):
    assert slug_matches(f"a/docs/plans/{stem}.md", "dashboard") is expected


# --- the link rule ----------------------------------------------------------------------------


def test_a_document_sharing_the_slug_belongs_to_the_effort(tmp_path):
    repo = make_repo(tmp_path, ["dashboard", "other"])
    repo.write({PLAN.format("dashboard"): edoc(), PLAN.format("dashboard-initiatives"): edoc()})
    a = run(repo)
    assert a[repo.ids["dashboard"]].docs == (PLAN.format("dashboard"),)
    assert a[repo.ids["other"]].docs == ()


def test_a_header_naming_another_effort_wins_over_the_slug_family(tmp_path):
    # the dashboard's two rounds: slug `dashboard` would also match the stem `dashboard4`
    repo = make_repo(tmp_path, ["dashboard", "dashboard-initiatives"])
    r1, r2 = repo.ids["dashboard"], repo.ids["dashboard-initiatives"]
    repo.write(
        {
            LEDGER.format("dashboard"): edoc(tracks=r1),
            LEDGER.format("dashboard4"): edoc(tracks=r2),
            PLAN.format("dashboard4"): edoc(item=r2),
        }
    )
    a = run(repo)
    assert a[r1].docs == (LEDGER.format("dashboard"),)
    assert set(a[r2].docs) == {LEDGER.format("dashboard4"), PLAN.format("dashboard4")}


def test_a_header_naming_an_effort_excludes_the_slug_family_of_the_stem(tmp_path):
    repo = make_repo(tmp_path, ["alpha", "beta"])
    repo.write({PLAN.format("alpha"): edoc(item=repo.ids["beta"])})
    a = run(repo)
    assert a[repo.ids["alpha"]].docs == ()
    assert a[repo.ids["beta"]].docs == (PLAN.format("alpha"),)


def test_a_ledger_tracking_two_efforts_belongs_to_both(tmp_path):
    repo = make_repo(tmp_path, ["alpha", "beta"])
    a_id, b_id = repo.ids["alpha"], repo.ids["beta"]
    repo.write({LEDGER.format("x"): edoc(tracks=f"{a_id}, {b_id}")})
    a = run(repo)
    assert a[a_id].docs == a[b_id].docs == (LEDGER.format("x"),)


def test_aliases_header_links_too(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({PLAN.format("z"): edoc(aliases=repo.ids["alpha"])})
    assert run(repo)[repo.ids["alpha"]].docs == (PLAN.format("z"),)


def test_an_id_that_only_shares_a_prefix_never_matches(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({PLAN.format("z"): edoc(tracks=repo.ids["alpha"] + "0")})
    assert run(repo)[repo.ids["alpha"]].docs == ()


def test_a_legacy_name_in_tracks_matches_only_once_minted(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({"cpg/docs/plans/q.md": edoc(tracks="C-1001")})
    assert run(repo)[repo.ids["alpha"]].docs == ()
    cid = repo.mint("cpg:C-1001", "c1001")
    a = run(repo)
    assert a[cid].docs == ("cpg/docs/plans/q.md",)
    assert a[repo.ids["alpha"]].docs == ()


def test_a_bare_legacy_name_resolves_through_the_namespace_when_one_effort_owns_it(tmp_path):
    repo = make_repo(tmp_path, [])
    kid = repo.mint("cobb:K-030", "k030")
    repo.write(
        {"claude/docs/plans/q.md": edoc(tracks="K-030"), "b/docs/plans/r.md": edoc(tracks="K-030")}
    )
    assert run(repo)[kid].docs == ("b/docs/plans/r.md", "claude/docs/plans/q.md")


def test_a_bare_legacy_name_owned_by_two_efforts_stays_unresolved_outside_their_homes(tmp_path):
    repo = make_repo(tmp_path, [])
    in_a, in_cobb = repo.mint("a:K-1", "ka"), repo.mint("cobb:K-1", "kc")
    repo.write(
        {
            "a/docs/plans/q.md": edoc(tracks="K-1"),  # scope a: `a:K-1`
            "b/docs/plans/q.md": edoc(tracks="K-1"),  # two owners: ambiguous, claimed by none
        }
    )
    got = run(repo)
    assert got[in_a].docs == ("a/docs/plans/q.md",)
    assert got[in_cobb].docs == ()


def test_an_unminted_bare_legacy_name_matches_nothing_through_the_namespace(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({"claude/docs/plans/q.md": edoc(tracks="K-030")})
    assert run(repo)[repo.ids["alpha"]].docs == ()


def test_a_document_naming_a_non_effort_item_falls_back_to_the_slug_family(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({PLAN.format("alpha"): edoc(tracks="GAL-I1-T99")})  # unknown token ignored
    assert run(repo)[repo.ids["alpha"]].docs == (PLAN.format("alpha"),)


def test_symlinked_documents_and_directories_outside_the_root_are_ignored(tmp_path):
    repo = make_repo(tmp_path / "repo", ["alpha"]) if False else make_repo(tmp_path, ["alpha"])
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    (outside / "alpha.md").write_text(edoc(), encoding="utf-8")
    plans = repo.root / "a/docs/plans"
    plans.mkdir(parents=True)
    (plans / "alpha.md").symlink_to(outside / "alpha.md")
    (repo.root / "b/docs").mkdir(parents=True)
    (repo.root / "b/docs/plans").symlink_to(outside, target_is_directory=True)
    assert scan_docs(repo.root, repo.identity()) == []


def test_scan_reads_all_six_document_kinds(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    kinds = ["requirements", "plans", "test-plans", "test-reports", "reviews", "manuals"]
    repo.write({f"a/docs/{k}/alpha.md": edoc() for k in kinds})
    assert {d.kind for d in scan_docs(repo.root, repo.identity())} == set(kinds)


# --- waiting._docs_dirs: the additive `kinds` parameter ---------------------------------------


def test_docs_dirs_default_is_still_the_four_subject_kinds(tmp_path):
    from dashboard.checks.waiting import _docs_dirs

    kinds = ["requirements", "plans", "test-plans", "test-reports", "reviews", "manuals"]
    for k in kinds:
        (tmp_path / f"a/docs/{k}").mkdir(parents=True)
    assert [d.rsplit("/", 1)[1] for d in _docs_dirs(tmp_path)] == [
        "requirements",
        "plans",
        "test-plans",
        "manuals",
    ]
    assert len(_docs_dirs(tmp_path, kinds=efforts.ALL_KINDS)) == 6


# --- stage: the furthest signal ever reached --------------------------------------------------


def one(tmp_path, files=None, *, units=(), items=(), hist=None):
    """The assessment of one effort `alpha` over a planted tree."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = make_repo(tmp_path, ["alpha"])
    repo.write(files or {})
    if hist:
        repo.write({"docs/HISTORY.md": hist})
    return repo, run(repo, units=units, items=items)[repo.ids["alpha"]]


def test_no_documents_and_no_history_gives_no_stage_open_and_no_facts(tmp_path):
    _, a = one(tmp_path)
    assert (a.stage, a.state, a.progress, a.blocked_recorded) == (None, "open", None, False)
    assert a.docs == () and a.ledgers == ()


def test_a_requirements_document_is_the_requirements_stage(tmp_path):
    _, a = one(tmp_path, {REQ.format("alpha"): edoc("Ready for design")})
    assert a.stage == "Requirements"


def test_a_plan_is_the_design_stage_but_a_ledger_alone_is_not(tmp_path):
    _, a = one(tmp_path, {PLAN.format("alpha"): edoc()})
    assert a.stage == "Design"
    _, b = one(tmp_path / "x", {LEDGER.format("alpha"): edoc(body=LEDGER_TABLE)})
    assert b.stage is None  # a ledger is not a design document


def test_a_started_unit_is_the_building_stage(tmp_path):
    ledger = LEDGER.format("alpha")
    _, a = one(
        tmp_path,
        {PLAN.format("alpha"): edoc(), ledger: edoc()},
        units=[unit_row(ledger, "in-flight")],
    )
    assert a.stage == "Building"


@pytest.mark.parametrize("token", ["in-flight", "paused", "delivered", "gated", "accepted"])
def test_every_started_token_proves_building(tmp_path, token):
    ledger = LEDGER.format("alpha")
    _, a = one(tmp_path, {ledger: edoc()}, units=[unit_row(ledger, token)])
    assert a.stage == "Building"


@pytest.mark.parametrize(
    "tokens", [["queued"], ["abandoned"], ["unknown"], ["abandoned", "queued"]]
)
def test_units_that_never_started_do_not_prove_building(tmp_path, tokens):
    ledger = LEDGER.format("alpha")
    _, a = one(
        tmp_path,
        {PLAN.format("alpha"): edoc(), ledger: edoc()},
        units=[unit_row(ledger, t) for t in tokens],
    )
    assert a.stage == "Design"


def test_completing_every_unit_keeps_building_not_back_to_design(tmp_path):
    ledger = LEDGER.format("alpha")
    _, a = one(
        tmp_path,
        {PLAN.format("alpha"): edoc(), ledger: edoc()},
        units=[unit_row(ledger, "accepted"), unit_row(ledger, "accepted")],
    )
    assert a.stage == "Building"


def test_units_of_an_unmatched_ledger_do_not_count(tmp_path):
    other = LEDGER.format("beta")
    _, a = one(
        tmp_path,
        {PLAN.format("alpha"): edoc(), other: edoc()},
        units=[unit_row(other, "in-flight")],
    )
    assert a.stage == "Design"


def test_a_test_plan_is_the_testing_stage_and_a_report_changes_nothing(tmp_path):
    files = {PLAN.format("alpha"): edoc(), "a/docs/test-plans/alpha.md": edoc()}
    _, a = one(tmp_path, files)
    assert a.stage == "Testing"
    _, b = one(tmp_path / "x", {**files, "a/docs/test-reports/alpha-report.md": edoc()})
    assert b.stage == "Testing"


def test_a_test_report_alone_is_no_testing_stage(tmp_path):
    _, a = one(tmp_path, {"a/docs/test-reports/alpha-report.md": edoc()})
    assert a.stage is None


def test_the_furthest_stage_wins_over_an_earlier_one(tmp_path):
    ledger = LEDGER.format("alpha")
    files = {REQ.format("alpha"): edoc(), PLAN.format("alpha"): edoc(), ledger: edoc()}
    _, a = one(tmp_path, files, units=[unit_row(ledger, "paused")])
    assert a.stage == "Building"


# --- Archived is read now ---------------------------------------------------------------------


def test_every_document_archived_is_archived(tmp_path):
    _, a = one(
        tmp_path, {PLAN.format("alpha"): edoc("archived"), REQ.format("alpha"): edoc("archived")}
    )
    assert (a.stage, a.state) == ("Archived", "archived")


def test_a_superseded_plan_with_an_archived_plan_is_archived(tmp_path):
    _, a = one(
        tmp_path,
        {PLAN.format("alpha"): edoc("superseded"), PLAN.format("alpha2"): edoc("archived")},
    )
    assert a.stage == "Archived"


def test_superseded_documents_alone_are_not_archived(tmp_path):
    _, a = one(tmp_path, {PLAN.format("alpha"): edoc("superseded")})
    assert a.stage == "Design"


def test_an_added_active_document_drops_archived_back_to_the_earlier_stage(tmp_path):
    files = {REQ.format("alpha"): edoc("archived"), PLAN.format("alpha"): edoc("archived")}
    _, a = one(tmp_path, files)
    assert a.stage == "Archived"
    _, b = one(tmp_path / "x", {**files, PLAN.format("alpha2"): edoc("active")})
    assert (b.stage, b.state) == ("Design", "open")


def test_an_archived_effort_that_was_building_returns_to_building_when_reopened(tmp_path):
    ledger = LEDGER.format("alpha")
    files = {ledger: edoc("archived"), PLAN.format("alpha"): edoc("archived")}
    units = [unit_row(ledger, "accepted", ledger="archived")]
    _, a = one(tmp_path, files, units=units)
    assert a.stage == "Archived"
    _, b = one(tmp_path / "x", {**files, REQ.format("alpha"): edoc("active")}, units=units)
    assert b.stage == "Building"


def test_a_document_without_a_header_blocks_archived(tmp_path):
    _, a = one(
        tmp_path,
        {PLAN.format("alpha"): edoc("archived"), REQ.format("alpha"): "# no header here\n"},
    )
    assert a.stage == "Design"  # not Archived: one matched document is not closed


# --- Delivered: a heading and nothing left open -----------------------------------------------


def delivered_repo(tmp_path, heading="{id} delivered", **kw):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({"docs/HISTORY.md": history(heading.format(id=repo.ids["alpha"]))})
    return repo, run(repo, **kw)[repo.ids["alpha"]]


def test_a_delivery_heading_with_nothing_open_is_delivered(tmp_path):
    _, a = delivered_repo(tmp_path)
    assert (a.stage, a.state) == ("Delivered", "delivered")


def test_the_heading_alone_is_the_rejected_signal_and_it_is_recorded_separately(tmp_path):
    repo, a = delivered_repo(tmp_path, items=[item_row("PLACEHOLDER")])
    assert a.delivery_heading is True and a.stage == "Delivered"
    open_item = item_row(repo.ids["alpha"])
    b = run(repo, items=[open_item])[repo.ids["alpha"]]
    assert b.delivery_heading is True and b.stage != "Delivered"  # signal present, rule says no


def test_a_partial_delivery_heading_with_an_open_backlog_item_stays_open(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered (phase 1)")})
    a = run(repo, items=[item_row(rid)])[rid]
    assert (a.stage, a.state) == (None, "open")


def test_a_rejected_backlog_item_does_not_keep_a_delivered_effort_open(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered")})
    a = run(repo, items=[item_row(rid, marker="❌ rejected")])[rid]
    assert a.stage == "Delivered"


def test_an_open_item_of_another_effort_does_not_keep_this_one_open(tmp_path):
    repo = make_repo(tmp_path, ["alpha", "beta"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered")})
    a = run(repo, items=[item_row(repo.ids["beta"])])[rid]
    assert a.stage == "Delivered"


@pytest.mark.parametrize("token", ["queued", "in-flight", "paused"])
def test_a_live_unit_keeps_a_heading_effort_open(tmp_path, token):
    repo = make_repo(tmp_path, ["alpha"])
    rid, ledger = repo.ids["alpha"], LEDGER.format("alpha")
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered"), ledger: edoc()})
    a = run(repo, units=[unit_row(ledger, "accepted"), unit_row(ledger, token)])[rid]
    assert a.stage != "Delivered" and a.state == "open"


def test_a_finished_ledger_with_a_heading_is_delivered_not_building(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid, ledger = repo.ids["alpha"], LEDGER.format("alpha")
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered"), ledger: edoc()})
    units = [unit_row(ledger, "accepted"), unit_row(ledger, "abandoned")]
    assert run(repo, units=units)[rid].stage == "Delivered"


def test_a_queued_unit_of_an_archived_ledger_is_not_live(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid, ledger = repo.ids["alpha"], LEDGER.format("alpha")
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered"), ledger: edoc("active")})
    units = [unit_row(ledger, "queued", ledger="archived")]
    assert run(repo, units=units)[rid].stage == "Delivered"


def test_a_heading_for_a_longer_id_does_not_deliver_the_shorter_one(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": history(f"{rid}0 delivered")})
    assert run(repo)[rid].stage is None


def test_prose_that_is_not_a_heading_never_delivers(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": f"# History\n\n{rid} delivered in full\n\n- {rid} closed\n"})
    assert run(repo)[rid].stage is None


@pytest.mark.parametrize(
    "path",
    [
        "a/docs/HISTORY.md",
        "a/kaizen/history.md",
        "claude/tico/kaizen/history.md",
        "skills/work-items/docs/HISTORY.md",
    ],
)
def test_every_history_file_shape_is_read(tmp_path, path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({path: history(f"{rid} delivered")})
    assert run(repo)[rid].stage == "Delivered"
    assert path in efforts.history_files(repo.root)


def test_archived_outranks_delivered(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write(
        {"docs/HISTORY.md": history(f"{rid} delivered"), PLAN.format("alpha"): edoc("archived")}
    )
    assert run(repo)[rid].stage == "Archived"


def test_reopening_a_backlog_item_moves_a_delivered_effort_back(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered"), PLAN.format("alpha"): edoc()})
    assert run(repo)[rid].stage == "Delivered"
    assert run(repo, items=[item_row(rid)])[rid].stage == "Design"


def test_a_minted_legacy_effort_with_partial_heading_and_open_item_stays_open(tmp_path):
    repo = make_repo(tmp_path, [])
    cid = repo.mint("cpg:C-1001", "c1001")
    repo.write({"docs/HISTORY.md": history("C-1001 P1 wave W3 ✅ delivered", "C-1001 P0 closed")})
    assert run(repo, items=[item_row("cpg:C-1001", path="docs/BACKLOG.md")])[cid].stage is None
    # the same headings with the item closed (absent from the open items) deliver it
    assert run(repo)[cid].stage == "Delivered"


def test_an_unminted_legacy_heading_delivers_no_registered_effort(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({"docs/HISTORY.md": history("C-1001 closed")})
    assert run(repo)[repo.ids["alpha"]].stage is None


# --- progress and blocked: recorded or not ----------------------------------------------------


def test_progress_counts_the_units_of_every_matched_ledger_by_token(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid, ledger, old = repo.ids["alpha"], LEDGER.format("alpha"), LEDGER.format("alpha2")
    repo.write({ledger: edoc(), old: edoc("archived")})
    units = [
        unit_row(ledger, "accepted"),
        unit_row(ledger, "accepted"),
        unit_row(ledger, "in-flight"),
        unit_row(ledger, "paused"),
        unit_row(ledger, "delivered"),
        unit_row(ledger, "gated"),
        unit_row(ledger, "queued"),
        unit_row(old, "abandoned", ledger="archived"),
        unit_row(old, "unknown", ledger="archived"),
        unit_row("a/docs/plans/zzz-coordination.md", "accepted"),
    ]
    assert run(repo, units=units)[rid].progress == {
        "done": 2,
        "inFlight": 4,
        "notStarted": 1,
        "other": 2,
    }


def test_no_unit_rows_means_progress_not_recorded_not_zero(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({LEDGER.format("alpha"): edoc()})
    assert run(repo)[repo.ids["alpha"]].progress is None


def test_blocked_is_recorded_only_when_a_needs_cell_or_a_depends_on_is(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid, ledger = repo.ids["alpha"], LEDGER.format("alpha")
    repo.write({ledger: edoc()})
    assert run(repo, units=[unit_row(ledger, "queued")])[rid].blocked_recorded is False
    needing = [unit_row(ledger, "queued", needs=["GAL-F0001"])]
    assert run(repo, units=needing)[rid].blocked_recorded is True
    empty = [unit_row(ledger, "queued", needs=[])]  # recorded, nothing needed
    assert run(repo, units=empty)[rid].blocked_recorded is True
    dep = dict(item_row(rid), dependsOn=["GAL-F0001"])
    assert run(repo, items=[dep])[rid].blocked_recorded is True
    assert run(repo, items=[item_row(rid)])[rid].blocked_recorded is False


def test_a_needs_cell_on_an_unmatched_ledger_is_not_this_efforts_fact(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    other = "a/docs/plans/zzz-coordination.md"
    repo.write({other: edoc()})
    assert (
        run(repo, units=[unit_row(other, "queued", needs=["x"])])[
            repo.ids["alpha"]
        ].blocked_recorded
        is False
    )


# --- scope, item types, retirement and the history bound: unit tests the corpus also covers ------


def test_a_bare_legacy_name_in_a_header_is_read_in_the_scope_of_the_documents_component(tmp_path):
    repo = make_repo(tmp_path, [])
    in_a = repo.mint("a:K-1", "ka")
    repo.mint("cobb:K-1", "kc")
    repo.write({"a/docs/plans/q.md": edoc(tracks="K-1"), "b/docs/plans/q.md": edoc(tracks="K-1")})
    assert run(repo)[in_a].docs == ("a/docs/plans/q.md",)


def test_a_bare_legacy_name_in_a_history_heading_is_read_in_that_files_scope(tmp_path):
    repo = make_repo(tmp_path, [])
    kid = repo.mint("a:K-1", "k1")
    repo.write({"b/docs/HISTORY.md": history("K-1 closed")})
    assert run(repo)[kid].stage is None
    repo.write({"a/docs/HISTORY.md": history("K-1 closed")})
    assert run(repo)[kid].stage == "Delivered"


def test_a_document_naming_only_a_story_is_not_claimed_by_it_and_keeps_its_slug_family(tmp_path):
    from wilib import alloc

    repo = make_repo(tmp_path, ["alpha"])
    story = alloc.new(repo.root, "S", parent=repo.ids["alpha"], title="a story")
    repo.write({PLAN.format("alpha"): edoc(tracks=story)})
    assert run(repo)[repo.ids["alpha"]].docs == (PLAN.format("alpha"),)


def test_a_retired_feature_is_not_an_effort(tmp_path):
    from wilib import alloc

    repo = make_repo(tmp_path, ["alpha", "beta"])
    alloc.retire(repo.root, repo.ids["beta"])
    assert [e.id for e in efforts.registered_efforts(repo.identity())] == [repo.ids["alpha"]]


def test_a_history_file_is_read_only_up_to_the_byte_cap(tmp_path, monkeypatch):
    repo = make_repo(tmp_path, ["alpha", "beta"])
    a, b = repo.ids["alpha"], repo.ids["beta"]
    text = history(f"{a} delivered") + "x" * 2000 + "\n" + history(f"{b} delivered")
    repo.write({"docs/HISTORY.md": text})
    monkeypatch.setattr(efforts, "HISTORY_MAX_BYTES", 1000)
    got = run(repo)
    assert got[a].stage == "Delivered"
    assert got[b].stage is None  # beyond the cap: unseen, so the effort stays visible


# --- gate U2 fixes ------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", ["-S01", "-S01-T01", "-AC1"])
def test_an_open_story_item_keeps_a_heading_delivered_feature_open(tmp_path, suffix):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered (phase 1)")})
    assert run(repo)[rid].stage == "Delivered"  # the heading does deliver it when nothing is open
    a = run(repo, items=[item_row(rid + suffix)])[rid]
    assert (a.stage, a.state) == (None, "open")


def test_an_open_item_of_a_longer_feature_id_is_not_a_descendant(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered")})
    assert run(repo, items=[item_row(rid + "0"), item_row(rid + "0-S01")])[rid].stage == "Delivered"


def test_a_feature_id_cited_only_in_an_items_marker_text_does_not_keep_it_open(tmp_path):
    # the stated limit: `teco:K-016 ... 🟡 in-progress (GAL-F0053)` names the feature only in prose
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": history(f"{rid} delivered")})
    cited = item_row("teco:K-016", marker=f"🟡 in-progress ({rid})")
    assert run(repo, items=[cited])[rid].stage == "Delivered"


def test_a_plan_named_coordination_without_a_ledger_table_is_a_design_not_a_ledger(tmp_path):
    repo = make_repo(tmp_path, ["x-coordination"])  # slug `x-coordination`
    path = PLAN.format("x-coordination")
    repo.write(
        {path: edoc(body="| Step | Owner | Needs |\n|---|---|---|\n| X1 | `coder` | S1 |\n")}
    )
    got = run(repo)[repo.ids["x-coordination"]]
    assert (got.stage, got.ledgers) == ("Design", ())


def test_a_coordination_plan_with_a_unit_table_is_a_ledger(tmp_path):
    repo = make_repo(tmp_path, ["x"])
    path = LEDGER.format("x")
    repo.write({path: edoc(body=LEDGER_TABLE)})
    got = run(repo)[repo.ids["x"]]
    assert (got.stage, got.ledgers) == (None, (path,))


def test_a_ledger_whose_table_lies_past_the_head_is_one_when_the_graph_has_its_units(tmp_path):
    repo = make_repo(tmp_path, ["x"])
    path = LEDGER.format("x")
    repo.write({path: edoc(body="filler\n" * 4000 + LEDGER_TABLE)})
    assert run(repo)[repo.ids["x"]].ledgers == ()
    got = run(repo, units=[unit_row(path, "in-flight")])[repo.ids["x"]]
    assert (got.stage, got.ledgers) == ("Building", (path,))


def test_an_in_root_symlink_to_a_document_is_not_a_second_document(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({PLAN.format("alpha"): edoc()})
    (repo.root / "a/docs/plans/alpha-link.md").symlink_to(repo.root / PLAN.format("alpha"))
    (repo.root / "b/docs").mkdir(parents=True)
    (repo.root / "b/docs/plans").symlink_to(repo.root / "a/docs/plans", target_is_directory=True)
    assert [d.path for d in scan_docs(repo.root, repo.identity())] == [PLAN.format("alpha")]


def test_a_header_naming_more_than_the_cap_of_efforts_names_none(tmp_path):
    cap = efforts.MAX_EFFORTS_PER_DOC
    repo = make_repo(tmp_path, [f"e{i}" for i in range(cap + 1)])
    ids = [repo.ids[f"e{i}"] for i in range(cap + 1)]
    repo.write(
        {
            "a/docs/plans/few.md": edoc(tracks=", ".join(ids[:cap])),
            "a/docs/plans/many.md": edoc(tracks=", ".join(ids)),
        }
    )
    docs = {d.path: d for d in scan_docs(repo.root, repo.identity())}
    assert len(docs["a/docs/plans/few.md"].efforts) == cap
    assert docs["a/docs/plans/many.md"].efforts == frozenset()


def test_a_bare_legacy_name_with_no_scope_is_ambiguous_and_still_resolves_through_the_namespace(
    tmp_path,
):
    repo = make_repo(tmp_path, [], legacy_paths={})  # no document has a scope
    kid = repo.mint("cobb:K-030", "k030")
    res = repo.identity().resolve("K-030", "")
    assert res.state == "ambiguous"  # `K-` has several declared homes
    repo.write({"a/docs/plans/q.md": edoc(tracks="K-030")})
    assert run(repo)[kid].docs == ("a/docs/plans/q.md",)


# --- worst-case input (security pass M1, M2) -----------------------------------------------------

import time  # noqa: E402

from dashboard.checks.efforts import Doc, Effort, match_all  # noqa: E402


def _one_line_history(nbytes: int) -> str:
    unit = "x delivered "
    return "## " + unit * (nbytes // len(unit)) + "\n"


@pytest.mark.parametrize("nbytes", [1_000_000, 16 * 1024 * 1024])
def test_a_single_huge_history_line_does_not_stall_the_heading_read(tmp_path, nbytes):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({"docs/HISTORY.md": _one_line_history(nbytes)})
    started = time.monotonic()
    ident = repo.identity()
    efforts.delivery_heading_efforts(repo.root, ident, efforts.registered_efforts(ident))
    assert time.monotonic() - started < 2.0


def test_a_real_sized_heading_after_a_huge_line_is_still_read(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": _one_line_history(300_000) + f"## {rid} delivered\n"})
    assert run(repo)[rid].stage == "Delivered"


def test_a_long_heading_keeps_its_leading_subject(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    rid = repo.ids["alpha"]
    repo.write({"docs/HISTORY.md": f"## {rid} delivered " + "y " * 20_000 + "\n"})
    assert run(repo)[rid].stage == "Delivered"


def _fake_efforts_and_docs(n_efforts, n_docs):
    es = [
        Effort(f"u{i}", f"GAL-F{i:04d}", f"slug{i}", None, "a", frozenset())
        for i in range(n_efforts)
    ]
    ds = [
        Doc(
            f"a/docs/plans/slug{i % (n_efforts * 2)}{'-impl' if i % 3 == 0 else ''}.md",
            "plans",
            "active",
            frozenset({f"u{i % n_efforts}"}) if i % 4 == 0 else frozenset(),
        )
        for i in range(n_docs)
    ]
    return es, ds


def test_match_all_gives_what_matched_docs_gives_in_document_order():
    es, ds = _fake_efforts_and_docs(40, 500)
    got = match_all(es, ds)
    for e in es:
        assert got[e.uid] == efforts.matched_docs(e, ds)


def test_matching_a_large_registry_is_not_quadratic():
    es, ds = _fake_efforts_and_docs(300, 10_000)  # 3 million pairs
    started = time.monotonic()
    match_all(es, ds)
    assert time.monotonic() - started < 2.0


def test_assessment_stops_at_its_deadline_and_leaves_the_rest_unrecorded(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "A", "beta": "B", "gamma": "C"})
    repo.write({PLAN.format(s): edoc() for s in ("alpha", "beta", "gamma")})
    ticks = iter(range(1000))
    got = assess_efforts(
        repo.root, repo.identity(), [], [], deadline=2.5, clock=lambda: next(ticks)
    )
    assert got.timed_out
    assert len(got) == 3  # every effort keeps a row
    assert any(a.stage is None and not a.docs and a.progress is None for a in got)


def test_assessment_within_its_deadline_is_complete(tmp_path):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({PLAN.format("alpha"): edoc()})
    got = assess_efforts(repo.root, repo.identity(), [], [], deadline=1e12, clock=lambda: 0.0)
    assert not got.timed_out
    assert got[0].stage == "Design"


# --- a file swapped for a FIFO between the check and the open (security pass m4) ------------------

import os  # noqa: E402
import threading  # noqa: E402

from dashboard.checks import waiting  # noqa: E402


def _returns_within(fn, seconds, fifo):
    """Run `fn` in a thread; True when it returned in time. A blocked open() is released after."""
    done = threading.Event()
    threading.Thread(target=lambda: (fn(), done.set()), daemon=True).start()
    finished = done.wait(seconds)
    if not finished:  # unblock the reader so the thread ends
        fd = os.open(fifo, os.O_RDWR)
        os.close(fd)
    return finished


def test_a_document_swapped_for_a_fifo_is_skipped_not_waited_on(tmp_path, monkeypatch):
    fifo = tmp_path / "x.md"
    os.mkfifo(fifo)
    monkeypatch.setattr(waiting, "_safe_file", lambda root, rel: fifo)  # the swap already happened
    out = []
    assert _returns_within(lambda: out.append(waiting._read_head(tmp_path, "x.md")), 2, fifo)
    assert out == [None]


def test_a_history_swapped_for_a_fifo_is_skipped_not_waited_on(tmp_path, monkeypatch):
    repo = make_repo(tmp_path, ["alpha"])
    fifo = tmp_path / "docs" / "HISTORY.md"
    fifo.parent.mkdir(exist_ok=True)
    os.mkfifo(fifo)
    monkeypatch.setattr(efforts, "history_files", lambda root: ["docs/HISTORY.md"])
    monkeypatch.setattr(efforts, "_safe_file", lambda root, rel: fifo)
    es = efforts.registered_efforts(repo.identity())
    assert _returns_within(
        lambda: efforts.delivery_heading_efforts(repo.root, repo.identity(), es), 2, fifo
    )


def test_a_document_swapped_for_a_symlink_is_not_followed(tmp_path, monkeypatch):
    target = tmp_path / "secret.md"
    target.write_text("# not for the page\n")
    link = tmp_path / "x.md"
    link.symlink_to(target)
    monkeypatch.setattr(waiting, "_safe_file", lambda root, rel: link)
    assert waiting._read_head(tmp_path, "x.md") is None


def test_an_expired_deadline_reads_no_history_file(tmp_path, monkeypatch):
    repo = make_repo(tmp_path, ["alpha"])
    repo.write({"docs/HISTORY.md": history(f"{repo.ids['alpha']} delivered")})
    opened = []
    monkeypatch.setattr(efforts, "open_regular", lambda path: opened.append(path))
    got = assess_efforts(repo.root, repo.identity(), [], [], deadline=0.0, clock=lambda: 1.0)
    assert got.timed_out and opened == []
