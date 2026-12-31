"""The KB mirror engine (`kbsync`) against in-memory fakes (`tests/kbfakes.py`): append-before-delete, the
budget and `pending`, the per-section lease with L1-L3, cancel-on-re-edit, duplicate refusal and the receipt
check, split modes, `needs-resplit`, reconcile, status. Each test names the alternative it rules out."""
from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from coordgraph import kbsync
from coordgraph.kbsync import Context, KbHttpError, section_key, status
from coordgraph.parse.kb import claim_hash, parse_kb
from tests.kbfakes import make_engine

P = "claude/a/kb.md"
ONE = "# T\n\n## Alpha\n\nAlpha body.\n"
TWO = "# T\n\n## Alpha\n\nAlpha body.\n\n## Beta\n\nBeta body.\n"
BULLETS = ("# T\n\n## Facts\n<!-- kb-split: bullets -->\n\n- one fact\n- two fact\n- three fact\n")


def kb(text, path=P):
    return parse_kb(path, text.encode())


def sync(engine, mirror, text, path=P):
    doc = kb(text, path)
    rows, _ = engine.read_all()
    outcomes = engine.sync_file(doc, Context.build([doc], rows), rows)
    return {o.heading: o for o in outcomes}, doc


def row(mirror, doc, heading):
    s = next(s for s in doc.sections if s.heading == heading)
    return mirror.sections[section_key(doc.path, s)]


def test_a_new_section_is_posted_once_under_the_kb_mirror_identity_and_mapped():
    engine, mirror, chat, _ = make_engine()
    out, doc = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "synced"
    assert chat.posts() == ["Alpha"] and chat.deletes() == []
    [d] = chat.current()
    r = row(mirror, doc, "Alpha")
    assert r["documentIds"] == [d["id"]] and r["claimHashes"] == [claim_hash("Alpha body.")]
    assert r["state"] == "synced" and "leaseToken" not in r and "pendingDocumentIds" not in r
    assert mirror.files[P]["sha256"] == doc.sha256


def test_an_unchanged_section_makes_no_falkor_chat_call():
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, ONE)
    before = list(chat.calls)
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "unchanged" and chat.calls == before


def test_a_changed_section_posts_before_it_deletes_exactly_the_old_id():
    engine, mirror, chat, _ = make_engine()
    out, doc = sync(engine, mirror, TWO)
    old_alpha = row(mirror, doc, "Alpha")["documentIds"][0]
    old_beta = row(mirror, doc, "Beta")["documentIds"][0]
    chat.calls.clear()
    out, doc = sync(engine, mirror, TWO.replace("Alpha body.", "Alpha body, edited."))
    assert [c[0] for c in chat.calls] == ["post", "delete"]  # append before delete
    assert chat.deletes() == [old_alpha] and old_beta in chat.docs  # not the other section's, not the new one
    assert row(mirror, doc, "Alpha")["documentIds"] == [d["id"] for d in chat.current() if d["title"] == "Alpha"]
    assert len(chat.current()) == 2


def test_a_whitespace_or_case_only_edit_keeps_the_document_and_updates_the_hash():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    chat.calls.clear()
    out, doc2 = sync(engine, mirror, ONE.replace("Alpha body.", "ALPHA   body.\n"))
    assert out["Alpha"].status == "synced" and chat.calls == []
    assert row(mirror, doc2, "Alpha")["sectionHash"] == doc2.sections[0].section_hash


def test_a_section_mirrored_with_its_event_line_is_reposted_without_it_by_the_next_sync():
    """The row an earlier parser left: the line in the document and in the section hash. No version stamp."""
    engine, mirror, chat, _ = make_engine()
    text = "# T\n\n## Alpha\n\nEvent: x.\n\nAlpha body.\n"
    doc = kb(text)
    full = "Event: x.\n\nAlpha body."
    [s] = doc.sections
    old = replace(s, body=full, section_hash=hashlib.sha256(full.encode()).hexdigest(),
                  claims=[replace(s.claims[0], text=full, claim_hash=claim_hash(full))])
    engine.sync_file(replace(doc, sections=[old]), Context.build([doc], []), [])
    [before] = chat.current()
    assert before["text"] == full
    out, _ = sync(engine, mirror, text)
    assert out["Alpha"].status == "synced" and chat.deletes() == [before["id"]]
    assert [d["text"] for d in chat.current()] == ["Alpha body."]
    assert sync(engine, mirror, text)[0]["Alpha"].status == "unchanged"


# --- split modes -------------------------------------------------------------------------------

def test_bullets_mode_posts_one_document_per_bullet_keeping_the_list_marker():
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, BULLETS)
    texts = sorted(d["text"] for d in chat.current())
    assert texts == ["- one fact", "- three fact", "- two fact"]
    assert all(t.startswith("Facts") is False for t in chat.posts()) and chat.posts()[0].startswith("kb — one fact")


def test_editing_one_bullet_posts_one_document_and_deletes_only_that_bullets_old_id():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, BULLETS)
    ids = dict(zip(row(mirror, doc, "Facts")["claimHashes"], row(mirror, doc, "Facts")["documentIds"], strict=True))
    chat.calls.clear()
    _, doc = sync(engine, mirror, BULLETS.replace("- two fact", "- two fact, revised"))
    assert len(chat.posts()) == 1 and chat.deletes() == [ids[claim_hash("- two fact")]]
    r = row(mirror, doc, "Facts")
    assert len(r["documentIds"]) == 3 and ids[claim_hash("- one fact")] in r["documentIds"]
    assert sorted(d["text"] for d in chat.current()) == ["- one fact", "- three fact", "- two fact, revised"]


def test_dropping_the_split_marker_reingests_whole_deletes_the_siblings_and_flags_needs_resplit():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, BULLETS)
    old = set(row(mirror, doc, "Facts")["documentIds"])
    chat.calls.clear()
    out, doc = sync(engine, mirror, BULLETS.replace("<!-- kb-split: bullets -->\n", ""))
    assert out["Facts"].status == "synced" and set(chat.deletes()) == old
    r = row(mirror, doc, "Facts")
    assert len(r["documentIds"]) == 1 and r["needsResplit"] is True
    report = status([doc], list(mirror.sections.values()), 1)
    assert [line.kind for line in report.lines] == ["coarse"] and report.clean  # coarse, not stale
    out, doc = sync(engine, mirror, BULLETS)  # declared bullets again
    assert "needsResplit" not in row(mirror, doc, "Facts") and len(chat.current()) == 3


# --- budget, pending, finish -------------------------------------------------------------------

def edited_pending(engine, mirror, chat):
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    chat.hold_new = True
    out, doc = sync(engine, mirror, ONE.replace("body.", "body v2."))
    return doc, old, out["Alpha"]


def test_over_budget_the_section_stays_pending_with_the_old_claim_served_and_flagged():
    engine, mirror, chat, clock = make_engine(budget_s=2.0)
    doc, old, outcome = edited_pending(engine, mirror, chat)
    assert outcome.status == "pending" and "not yet searchable" in outcome.detail
    assert old in chat.docs and chat.docs[old]["current"] and chat.deletes() == []
    r = row(mirror, doc, "Alpha")
    assert r["state"] == "pending" and r["documentIds"] == [old] and len(r["pendingDocumentIds"]) == 1
    assert "leaseToken" not in r  # released
    [line] = status([doc], list(mirror.sections.values()), 1, ids=[old]).lines
    assert line.kind == "pending" and "stale — read `claude/a/kb.md` § `Alpha`" in line.detail
    assert clock.t >= 2.0  # it waited the whole budget, polling


def test_finish_completes_the_swap_and_deletes_the_old_id_only_then():
    engine, mirror, chat, _ = make_engine()
    doc, old, _ = edited_pending(engine, mirror, chat)
    pending = row(mirror, doc, "Alpha")["pendingDocumentIds"]
    [early] = engine.finish(once=True)
    assert early.status == "pending" and chat.deletes() == [] and old in chat.docs  # embeds not landed
    chat.release_embeds()
    [done] = engine.finish(once=True)
    assert done.status == "synced" and chat.deletes() == [old]
    r = row(mirror, doc, "Alpha")
    assert r["documentIds"] == pending and r["state"] == "synced" and "pendingDocumentIds" not in r
    assert r["sectionHash"] == doc.sections[0].section_hash


def test_finish_keeps_unchanged_bullets_and_swaps_in_only_the_new_one():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, BULLETS)
    r0 = row(mirror, doc, "Facts")
    ids = dict(zip(r0["claimHashes"], r0["documentIds"], strict=True))
    chat.hold_new = True
    _, doc = sync(engine, mirror, BULLETS.replace("- two fact", "- two fact v2"))
    chat.release_embeds()
    engine.finish(once=True)
    r = row(mirror, doc, "Facts")
    assert len(r["documentIds"]) == 3 and ids[claim_hash("- one fact")] in r["documentIds"]
    assert ids[claim_hash("- two fact")] not in chat.docs and ids[claim_hash("- one fact")] in chat.docs
    assert sorted(d["text"] for d in chat.current()) == ["- one fact", "- three fact", "- two fact v2"]


def test_a_failed_embed_deletes_the_new_document_and_leaves_the_old_claim_mapped_and_stale():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    chat.outcome = "embed_failed"
    out, doc = sync(engine, mirror, ONE.replace("body.", "body v2."))
    assert out["Alpha"].status == "failed"
    assert old in chat.docs and len(chat.docs) == 1  # the new one is gone
    r = row(mirror, doc, "Alpha")
    assert r["documentIds"] == [old] and r["state"] == "synced" and "pendingDocumentIds" not in r
    assert [line.kind for line in status([doc], list(mirror.sections.values()), 1).lines] == ["stale"]


def test_finish_gives_up_past_the_cap_deleting_the_new_document_never_the_old():
    engine, mirror, chat, _ = make_engine(cap_ms=10_000)
    doc, old, _ = edited_pending(engine, mirror, chat)
    pending = row(mirror, doc, "Alpha")["pendingDocumentIds"]
    mirror.now += 11_000
    [res] = engine.finish(once=True)
    assert res.status == "failed" and chat.deletes() == pending and old in chat.docs
    r = row(mirror, doc, "Alpha")
    assert r["documentIds"] == [old] and r["state"] == "synced" and r["sectionHash"] != doc.sections[0].section_hash


# --- cancel on re-edit, the lease ---------------------------------------------------------------

def test_a_re_edit_of_a_pending_section_cancels_the_pending_submission_first():
    engine, mirror, chat, _ = make_engine()
    doc, old, _ = edited_pending(engine, mirror, chat)
    stale_pending = row(mirror, doc, "Alpha")["pendingDocumentIds"][0]
    chat.hold_new = False
    chat.calls.clear()
    out, doc = sync(engine, mirror, ONE.replace("body.", "body v3."))
    assert out["Alpha"].status == "synced"
    assert [c[0] for c in chat.calls][:2] == ["delete", "post"] and chat.calls[0][1] == stale_pending
    assert [d["text"] for d in chat.current()] == ["Alpha body v3."]  # one document per section
    mapped = {i for s in mirror.sections.values() for i in s.get("documentIds", [])}
    assert {d["id"] for d in chat.current()} == mapped  # no unmapped kb-mirror document
    assert old not in chat.docs and stale_pending not in chat.docs


def test_an_unchanged_re_sync_of_a_pending_section_leaves_it_to_finish():
    """F2: the in-flight submission is not cancelled and re-POSTed, and `pendingSince` (the cap's clock) is kept."""
    engine, mirror, chat, clock = make_engine()
    doc, old, _ = edited_pending(engine, mirror, chat)
    before = dict(row(mirror, doc, "Alpha"))
    chat.calls.clear()
    clock.sleep(5)
    out, doc = sync(engine, mirror, ONE.replace("body.", "body v2."))
    assert out["Alpha"].status == "pending" and "kb-finish" in out["Alpha"].detail
    assert chat.calls == []  # no cancel, no re-POST
    r = row(mirror, doc, "Alpha")
    assert r["pendingDocumentIds"] == before["pendingDocumentIds"] and r["pendingSince"] == before["pendingSince"]
    assert "leaseToken" not in r
    chat.release_embeds()
    assert [o.status for o in engine.finish(once=True)] == ["synced"] and old not in chat.docs


def test_a_pending_section_re_synced_in_another_mode_is_still_cancelled():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, BULLETS)
    chat.hold_new = True
    sync(engine, mirror, BULLETS.replace("- two fact", "- two fact v2"))
    pending = row(mirror, doc, "Facts")["pendingDocumentIds"]
    chat.hold_new = False
    chat.calls.clear()
    out, _ = sync(engine, mirror, BULLETS.replace("<!-- kb-split: bullets -->\n", "").replace("- two fact", "- two fact v2"))
    assert out["Facts"].status == "synced" and set(pending) <= set(chat.deletes())


def test_a_held_lease_reports_pending_at_once_and_other_sections_proceed():
    engine, mirror, chat, _ = make_engine()
    d = kb(TWO)
    key_alpha = section_key(P, d.sections[0])
    engine._acquire(key_alpha, P, "Alpha")  # another actor holds Alpha
    out, _ = sync(engine, mirror, TWO)
    assert out["Alpha"].status == "pending" and "lease is held" in out["Alpha"].detail
    assert out["Beta"].status == "synced" and chat.posts() == ["Beta"]
    assert mirror.files == {}  # an incomplete file is not stamped as synced


def test_l1_a_lease_lost_before_the_post_makes_no_falkor_chat_call():
    engine, mirror, chat, _ = make_engine()
    key = section_key(P, kb(ONE).sections[0])
    mirror.after["MARK"] = lambda p: mirror.steal(key)
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "pending" and chat.calls == []


def test_l2_a_lease_lost_after_the_post_deletes_that_posts_own_document_and_stops():
    engine, mirror, chat, _ = make_engine()
    key = section_key(P, kb(ONE).sections[0])
    chat.during_post = lambda: mirror.steal(key)
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "pending"
    assert [c[0] for c in chat.calls] == ["post", "delete"] and chat.docs == {}
    assert mirror.sections[key]["leaseToken"] == "other"  # the new holder's lease is untouched


def test_l3_a_stale_holder_never_deletes_old_ids():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    key = section_key(P, doc.sections[0])
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    mirror.after["RECORD"] = lambda p: mirror.steal(key)  # expired between the record and the swap
    chat.calls.clear()
    out, _ = sync(engine, mirror, ONE.replace("body.", "body v2."))
    assert out["Alpha"].status == "pending" and chat.deletes() == [] and old in chat.docs


def test_a_lease_lost_during_the_swap_deletes_report_pending_not_synced():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    key = section_key(P, doc.sections[0])
    chat.on_delete = lambda i: mirror.steal(key)
    out, _ = sync(engine, mirror, ONE.replace("body.", "body v2."))
    assert out["Alpha"].status == "pending" and "swap" in out["Alpha"].detail


# --- L1: renew before EVERY falkor-chat call, deletes included (review S6 F5) -------------------

def watch_deletes(mirror, chat):
    """Record each DELETE in the mirror's statement log, so its position relative to a RENEW is checkable."""
    chat.on_delete = lambda _id: mirror.log.append("DEL")


def assert_renew_per_delete(mirror, deletes):
    positions = [i for i, n in enumerate(mirror.log) if n == "DEL"]
    assert len(positions) == deletes
    assert all(mirror.log[i - 1] == "RENEW" for i in positions), mirror.log


THREE = "# T\n\n## Facts\n<!-- kb-split: bullets -->\n\n- a1\n- b2\n- c3\n"
THREE_V2 = THREE.replace("a1", "a1x").replace("b2", "b2x").replace("c3", "c3x")


def test_the_swap_renews_before_each_old_id_delete():
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, THREE)
    watch_deletes(mirror, chat)
    mirror.log.clear()
    out, _ = sync(engine, mirror, THREE.replace("<!-- kb-split: bullets -->\n", ""))
    assert out["Facts"].status == "synced"
    assert_renew_per_delete(mirror, 3)


def test_cancel_on_re_edit_renews_before_each_pending_delete():
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, THREE)
    chat.hold_new = True
    sync(engine, mirror, THREE_V2)
    chat.hold_new = False
    watch_deletes(mirror, chat)
    mirror.log.clear()
    out, _ = sync(engine, mirror, THREE_V2.replace("a1x", "a1y").replace("b2x", "b2y").replace("c3x", "c3y"))
    assert out["Facts"].status == "synced"
    assert_renew_per_delete(mirror, 3 + 3)  # three cancelled, three old swapped out


def test_abort_renews_before_each_delete_of_its_own_submissions():
    engine, mirror, chat, _ = make_engine()
    chat.outcome = "embed_failed"
    watch_deletes(mirror, chat)
    out, _ = sync(engine, mirror, THREE)
    assert out["Facts"].status == "failed"
    assert_renew_per_delete(mirror, 3)


def test_removing_a_section_renews_before_each_delete():
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, THREE)
    watch_deletes(mirror, chat)
    mirror.log.clear()
    out, _ = sync(engine, mirror, "# T\n")
    assert [o.status for o in out.values()] == ["removed"]
    assert_renew_per_delete(mirror, 3)


def test_finish_renews_before_each_stale_delete_and_each_give_up_delete():
    engine, mirror, chat, clock = make_engine()
    sync(engine, mirror, THREE)
    chat.hold_new = True
    sync(engine, mirror, THREE_V2)
    chat.release_embeds()
    watch_deletes(mirror, chat)
    mirror.log.clear()
    assert [o.status for o in engine.finish(once=True)] == ["synced"]
    assert_renew_per_delete(mirror, 3)
    chat.hold_new = True
    sync(engine, mirror, THREE_V2.replace("a1x", "a1y").replace("b2x", "b2y").replace("c3x", "c3y"))
    mirror.log.clear()
    mirror.now += engine.cap_ms + 1  # past the cap: give up, deleting the three pending documents
    assert [o.status for o in engine.finish(once=True)] == ["failed"]
    assert_renew_per_delete(mirror, 3)


# --- duplicate claims, receipts -----------------------------------------------------------------

DUP = "# T\n\n## Alpha\n\nSame claim.\n\n## Beta\n\nsame   CLAIM.\n"


def test_a_second_heading_with_the_same_claim_text_is_refused_naming_both_and_the_first_stays_current():
    engine, mirror, chat, _ = make_engine()
    out, doc = sync(engine, mirror, DUP)
    assert out["Alpha"].status == "synced" and out["Beta"].status == "refused"
    assert "'Alpha'" in out["Beta"].detail and chat.posts() == ["Alpha"]
    [d] = chat.current()
    assert d["current"] and row(mirror, doc, "Alpha")["documentIds"] == [d["id"]]
    kinds = [(line.kind, line.heading) for line in status([doc], list(mirror.sections.values()), 1).lines]
    assert ("duplicate", "Alpha") in kinds


def test_a_new_heading_duplicating_an_already_mapped_claim_is_refused_naming_the_owner():
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, ONE)
    out, _ = sync(engine, mirror, ONE + "\n## Gamma\n\nalpha body.\n")
    assert out["Gamma"].status == "refused" and "'Alpha'" in out["Gamma"].detail
    assert out["Alpha"].status == "unchanged" and chat.posts() == ["Alpha"]


def test_two_headings_exchanging_their_claims_in_one_edit_both_sync():
    """F4: each claim still belongs, by the old mapping, to the other heading; neither may be refused for good."""
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, "# T\n\n## One\n\nFirst.\n\n## Two\n\nSecond.\n")
    out, doc = sync(engine, mirror, "# T\n\n## One\n\nSecond.\n\n## Two\n\nFirst.\n")
    assert {h: o.status for h, o in out.items()} == {"One": "synced", "Two": "synced"}
    assert sorted(d["text"] for d in chat.current()) == ["First.", "Second."] and len(chat.docs) == 2
    for heading, text in (("One", "Second."), ("Two", "First.")):
        [i] = row(mirror, doc, heading)["documentIds"]
        assert chat.docs[i]["text"] == text and chat.docs[i]["current"]
    again, _ = sync(engine, mirror, "# T\n\n## One\n\nSecond.\n\n## Two\n\nFirst.\n")
    assert {o.status for o in again.values()} == {"unchanged"}


def test_a_heading_taking_a_claim_another_heading_still_wants_is_refused_and_supersedes_nothing():
    """The guard the F4 change must keep: the claim is still in the other heading's file text."""
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, TWO)
    before = {d["id"] for d in chat.current()}
    out, _ = sync(engine, mirror, TWO.replace("Beta body.", "Alpha body."))
    assert out["Beta"].status == "refused" and "'Alpha'" in out["Beta"].detail
    assert {d["id"] for d in chat.current()} == before and chat.posts() == ["Alpha", "Beta"]


def test_a_claim_already_mapped_in_another_file_is_refused_even_when_this_file_is_registered_first():
    engine, mirror, chat, _ = make_engine()
    other = kb("# T\n\n## Owner\n\nShared claim.\n", "claude/z/other.md")
    sync(engine, mirror, "# T\n\n## Owner\n\nShared claim.\n", "claude/z/other.md")
    mine = kb("# T\n\n## Mine\n\nshared claim.\n", "claude/a/mine.md")  # parse order alone would own it
    rows, _ = engine.read_all()
    outcomes = engine.sync_file(mine, Context.build([mine, other], rows), rows)
    assert [(o.status, "'Owner'" in o.detail) for o in outcomes] == [("refused", True)]
    assert len(chat.current()) == 1 and chat.posts() == ["Owner"]


def test_a_receipt_superseding_a_document_this_section_does_not_own_is_reported_not_accepted():
    engine, mirror, chat, _ = make_engine()
    foreign = chat.plant("Alpha body.", producer="cobb")
    chat.supersede_foreign = foreign
    out, doc = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "failed" and foreign in out["Alpha"].detail
    assert chat.docs.keys() == {foreign}  # the new POST was deleted again
    assert "documentIds" not in row(mirror, doc, "Alpha")


def test_a_receipt_superseding_this_sections_own_old_id_proceeds():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    section = doc.sections[0]
    out = engine.sync_section(P, section, Context.build([doc], engine.read_all()[0]), force=True,
                              bad_ids=frozenset({old}))
    assert out.status == "synced" and chat.deletes() == [old] and len(chat.current()) == 1


def test_a_timed_out_post_the_server_still_committed_is_superseded_on_retry_without_an_orphan():
    """Review P4-m1: outcome unknown on a client timeout; the retry's receipt names our own earlier document."""
    engine, mirror, chat, _ = make_engine()
    chat.timeout_mode = "late"
    out, doc = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "failed" and "outcome unknown" in out["Alpha"].detail
    chat.flush_late()  # the server commits after the client gave up
    assert len(chat.current()) == 1 and "documentIds" not in row(mirror, doc, "Alpha")  # an unmapped orphan
    chat.timeout_mode = None
    out, doc = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "synced"
    [d] = chat.current()
    assert row(mirror, doc, "Alpha")["documentIds"] == [d["id"]] and len(chat.docs) == 1  # twin deleted


def test_a_superseded_twin_of_another_producer_is_not_adopted_as_ours():
    engine, mirror, chat, _ = make_engine()
    foreign = chat.plant("Alpha body.", producer="cobb")
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "failed" and foreign in chat.docs and chat.docs[foreign]["producer"] == "cobb"


# --- removal, rename, per-section failure -------------------------------------------------------

def test_a_removed_heading_deletes_its_own_documents_and_drops_its_record():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, TWO)
    alpha, beta = (row(mirror, doc, h)["documentIds"][0] for h in ("Alpha", "Beta"))
    chat.calls.clear()
    out, doc = sync(engine, mirror, ONE)
    assert out["Beta"].status == "removed" and chat.deletes() == [beta] and alpha in chat.docs
    assert [s["heading"] for s in mirror.sections.values()] == ["Alpha"]


def test_a_renamed_heading_with_the_same_body_ends_with_one_document():
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, ONE)
    out, doc = sync(engine, mirror, ONE.replace("## Alpha", "## Alpha renamed"))
    assert out["Alpha renamed"].status == "synced" and out["Alpha"].status == "removed"
    [d] = chat.current()
    assert [s["documentIds"] for s in mirror.sections.values()] == [[d["id"]]] and len(chat.docs) == 1


def test_one_sections_failure_never_aborts_the_others(monkeypatch):
    engine, mirror, chat, _ = make_engine()
    real = kbsync.section_key

    def key(path, section):
        if section.heading == "Alpha":
            raise kbsync.KeyHygieneError("whitespace edge survived normalisation")
        return real(path, section)

    monkeypatch.setattr(kbsync, "section_key", key)
    out, _ = sync(engine, mirror, TWO)
    assert out["Alpha"].status == "failed" and "whitespace edge" in out["Alpha"].detail
    assert out["Beta"].status == "synced"


def test_a_mirror_error_on_one_section_is_that_sections_failure_only():
    engine, mirror, chat, _ = make_engine()
    mirror.fail["ACQUIRE"] = RuntimeError("boom")
    out, _ = sync(engine, mirror, TWO)
    assert out["Alpha"].status == "failed" and "boom" in out["Alpha"].detail and out["Beta"].status == "synced"


def test_a_post_http_error_fails_the_section_and_leaves_the_old_claim():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]

    def boom(title, text):
        raise KbHttpError("POST /documents: HTTP 503", status=503)

    chat.post_document = boom
    out, doc = sync(engine, mirror, ONE.replace("body.", "body v2."))
    assert out["Alpha"].status == "failed" and "503" in out["Alpha"].detail
    assert old in chat.docs and row(mirror, doc, "Alpha")["documentIds"] == [old]


# --- a mapped document that ended `failed` is re-submitted ------------------------------------------

def test_sync_resubmits_a_section_whose_mapped_document_is_failed():
    # rules out: `unchanged` decided from the section hash alone, a permanently failed document never retried
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    chat.failed.add(old)
    chat.held.add(old)  # failed AND unembedded: not searchable
    chat.calls.clear()
    out, doc = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "synced" and chat.posts() == ["Alpha"] and chat.deletes() == [old]
    [new] = [d["id"] for d in chat.docs.values() if d["id"] != old]
    assert row(mirror, doc, "Alpha")["documentIds"] == [new]
    assert [c[0] for c in chat.calls] == ["post", "delete"]  # append before delete


def test_the_failed_document_is_removed_only_once_its_replacement_is_ready():
    # rules out: deleting the old claim before the new one is submitted and embedded
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    chat.failed.add(old)
    chat.held.add(old)  # failed AND unembedded: not searchable
    seen = []
    chat.on_delete = lambda i: seen.append((i, [(d["id"], d["status"]) for d in chat.docs.values() if d["id"] != i
                                                 and d["id"] not in chat.held]))
    sync(engine, mirror, ONE)
    assert [i for i, _ in seen] == [old] and len(seen[0][1]) == 1


def test_a_processing_document_is_not_retried():
    # rules out: treating any not-yet-ready status as failed (it would double-submit a document still embedding)
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    chat.docs[old]["status"] = "processing"
    chat.calls.clear()
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "unchanged" and chat.calls == []


def test_when_the_resubmission_fails_too_the_old_mapping_stays_and_the_section_is_not_complete():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    chat.failed.add(old)
    chat.held.add(old)
    chat.outcome = "embed_failed"
    out, doc = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "failed" and out["Alpha"].incomplete
    r = row(mirror, doc, "Alpha")
    assert r["documentIds"] == [old] and r["state"] == "synced" and "pendingDocumentIds" not in r
    assert chat.deletes() != [old] and old in chat.docs


def test_only_the_failed_claim_of_a_split_section_is_resubmitted():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, BULLETS)
    ids = dict(zip(row(mirror, doc, "Facts")["claimHashes"], row(mirror, doc, "Facts")["documentIds"], strict=True))
    bad = ids[claim_hash("- two fact")]
    chat.failed.add(bad)
    chat.held.add(bad)
    chat.calls.clear()
    out, doc = sync(engine, mirror, BULLETS)
    assert out["Facts"].status == "synced" and chat.posts() == ["kb — two fact"] and chat.deletes() == [bad]
    assert ids[claim_hash("- one fact")] in row(mirror, doc, "Facts")["documentIds"]


def test_a_healthy_unchanged_section_costs_one_observation_read_and_no_http():
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, TWO)
    reads = []
    real = chat.observe
    chat.observe = lambda ids: reads.append(list(ids)) or real(ids)
    chat.calls.clear()
    out, _ = sync(engine, mirror, TWO)
    assert [o.status for o in out.values()] == ["unchanged", "unchanged"]
    assert len(reads) == 2 and all(len(r) == 1 for r in reads) and chat.calls == []


# --- a failed-document retry never hides a working claim, and is bounded -------------------------------

def failed_section(text=ONE, *, embedded: bool, **kw):
    """A synced one-claim section whose mapped document is `failed`; `embedded` = still searchable."""
    engine, mirror, chat, clock = make_engine(**kw)
    _, doc = sync(engine, mirror, text)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    chat.failed.add(old)
    if not embedded:
        chat.held.add(old)
    chat.calls.clear()
    return engine, mirror, chat, clock, doc, old, claim_hash("Alpha body.")


def test_an_embedded_but_failed_document_is_reported_degraded_and_never_reposted():
    # rules out: re-posting it, which auto-supersedes (documentCurrent=false) the only searchable copy
    engine, mirror, chat, _, doc, old, h = failed_section(embedded=True)
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "degraded" and not out["Alpha"].incomplete and old in out["Alpha"].detail
    assert chat.posts() == [] and chat.searchable(h) == 1


@pytest.mark.parametrize("how", ["sync", "reconcile", "finish"])
def test_the_claim_stays_searchable_through_every_run_over_an_embedded_failed_document(how):
    engine, mirror, chat, _, doc, old, h = failed_section(embedded=True)
    chat.hold_new = True
    for _ in range(2):
        if how == "sync":
            sync(engine, mirror, ONE)
        elif how == "reconcile":
            assert [o.status for o in engine.reconcile([doc])] == ["degraded"]
        else:
            engine.finish(once=True)
        assert chat.searchable(h) == 1 and chat.posts() == []
    assert row(mirror, doc, "Alpha")["documentIds"] == [old]


def test_the_retry_of_an_unsearchable_failed_document_that_fails_again_keeps_the_mapping_and_counts():
    engine, mirror, chat, _, doc, old, h = failed_section(embedded=False)
    chat.outcome = "embed_failed"
    out, _ = sync(engine, mirror, ONE)
    r = row(mirror, doc, "Alpha")
    assert out["Alpha"].status == "failed" and r["documentIds"] == [old] and "pendingDocumentIds" not in r
    assert r["retryCount"] == 1 and chat.searchable(h) == 0 and len(chat.docs) == 1  # the new one is deleted


def test_a_timed_out_post_of_the_retry_leaves_the_mapping_on_the_old_id_and_counts_the_attempt():
    engine, mirror, chat, _, doc, old, h = failed_section(embedded=False)
    chat.timeout_mode = "commit"
    out, _ = sync(engine, mirror, ONE)
    r = row(mirror, doc, "Alpha")
    assert out["Alpha"].status == "failed" and "outcome unknown" in out["Alpha"].detail
    assert r["documentIds"] == [old] and r["retryCount"] == 1 and chat.searchable(h) <= 1


def test_kb_finish_giving_up_on_a_retry_keeps_the_old_mapping_and_the_count():
    engine, mirror, chat, clock, doc, old, h = failed_section(embedded=False, cap_ms=10_000)
    chat.hold_new = True
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "pending" and row(mirror, doc, "Alpha")["state"] == "pending"
    clock.sleep(11)
    [res] = engine.finish(once=True)
    r = row(mirror, doc, "Alpha")
    assert res.status == "failed" and r["documentIds"] == [old] and r["state"] == "synced" and r["retryCount"] == 1
    assert len(chat.docs) == 1


def test_a_successful_retry_clears_the_count_and_the_claim_is_searchable_once():
    engine, mirror, chat, _, doc, old, h = failed_section(embedded=False)
    out, _ = sync(engine, mirror, ONE)
    r = row(mirror, doc, "Alpha")
    assert out["Alpha"].status == "synced" and "retryCount" not in r and chat.searchable(h) == 1


def test_the_retry_limit_stops_a_persistently_failing_document_until_the_section_is_edited():
    # rules out: re-posting on every sync/hook run
    engine, mirror, chat, clock, doc, old, h = failed_section(embedded=False, retry_max=2, retry_backoff_ms=1000)
    chat.outcome = "embed_failed"
    for _ in range(2):
        assert sync(engine, mirror, ONE)[0]["Alpha"].status == "failed"
        clock.sleep(10)
    chat.calls.clear()
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "failed" and "retry limit" in out["Alpha"].detail and chat.posts() == []
    chat.outcome = None
    out, doc2 = sync(engine, mirror, ONE.replace("body.", "body v2."))  # an edit starts over
    assert out["Alpha"].status == "synced" and "retryCount" not in row(mirror, doc2, "Alpha")


def test_a_retry_waits_out_the_doubling_backoff():
    engine, mirror, chat, clock, doc, old, h = failed_section(embedded=False, retry_backoff_ms=60_000)
    chat.outcome = "embed_failed"
    sync(engine, mirror, ONE)
    chat.calls.clear()
    clock.sleep(59)
    out, _ = sync(engine, mirror, ONE)
    assert "backoff" in out["Alpha"].detail and chat.posts() == []
    clock.sleep(2)
    sync(engine, mirror, ONE)
    assert chat.posts() != [] and row(mirror, doc, "Alpha")["retryCount"] == 2
    chat.calls.clear()
    clock.sleep(61)  # the second wait is twice the first
    assert "backoff" in sync(engine, mirror, ONE)[0]["Alpha"].detail and chat.posts() == []


def test_one_run_retries_at_most_run_cap_sections():
    engine, mirror, chat, _ = make_engine(retry_run_cap=1)
    _, doc = sync(engine, mirror, TWO)
    for h in ("Alpha", "Beta"):
        i = row(mirror, doc, h)["documentIds"][0]
        chat.failed.add(i)
        chat.held.add(i)
    chat.calls.clear()
    out, _ = sync(engine, mirror, TWO)
    assert out["Alpha"].status == "synced" and out["Beta"].status == "failed" and "cap" in out["Beta"].detail
    assert chat.posts() == ["Alpha"]


# --- reconcile -------------------------------------------------------------------------------------

def test_reconcile_reingests_a_mapped_document_that_is_gone():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, TWO)
    gone = row(mirror, doc, "Alpha")["documentIds"][0]
    keep = row(mirror, doc, "Beta")["documentIds"][0]
    del chat.docs[gone]
    chat.calls.clear()
    results = {o.heading: o for o in engine.reconcile([doc])}
    assert results["Alpha"].status == "re-ingested" and chat.posts() == ["Alpha"] and keep in chat.docs
    assert row(mirror, doc, "Alpha")["documentIds"] != [gone]


def test_reconcile_reingests_a_hash_mismatch_and_deletes_the_stale_id():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    chat.docs[old]["hash"] = "0" * 64  # edited behind the mirror's back
    [res] = [o for o in engine.reconcile([doc]) if o.heading == "Alpha"]
    assert res.status == "re-ingested" and old in chat.deletes() and old not in chat.docs


def test_reconcile_reingests_a_failed_mapped_document():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, TWO)
    bad = row(mirror, doc, "Alpha")["documentIds"][0]
    good = row(mirror, doc, "Beta")["documentIds"][0]
    chat.failed.add(bad)
    chat.held.add(bad)
    chat.calls.clear()
    results = {o.heading: o for o in engine.reconcile([doc])}
    assert results["Alpha"].status == "re-ingested"
    assert chat.posts() == ["Alpha"] and chat.deletes() == [bad] and good in chat.docs and "Beta" not in results


def test_reconcile_does_not_reingest_a_processing_document():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    chat.docs[row(mirror, doc, "Alpha")["documentIds"][0]]["status"] = "processing"
    chat.calls.clear()
    assert [o for o in engine.reconcile([doc]) if o.heading == "Alpha"] == [] and chat.calls == []


def test_reconcile_reports_a_non_current_mapped_id_and_does_not_reingest_it():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    chat.docs[old]["current"] = False
    chat.calls.clear()
    results = engine.reconcile([doc])
    assert [o.status for o in results if o.heading == "Alpha"] == ["non-current"] and chat.calls == []


def test_reconcile_adopts_unmapped_documents_whose_hash_equals_a_claim_without_a_post():
    engine, mirror, chat, _ = make_engine()
    a = chat.plant("Alpha body.", producer="cobb")
    b = chat.plant("Beta body.", producer="cobb")
    doc = kb(TWO)
    results = {o.heading: o for o in engine.reconcile([doc])}
    assert results["Alpha"].status == "adopted" and results["Beta"].status == "adopted" and chat.calls == []
    assert row(mirror, doc, "Alpha")["documentIds"] == [a] and row(mirror, doc, "Beta")["documentIds"] == [b]
    out, _ = sync(engine, mirror, TWO)  # nothing left to do
    assert {o.status for o in out.values()} == {"unchanged"}


def test_reconcile_does_not_adopt_a_partial_match_and_adopts_nothing_twice():
    engine, mirror, chat, _ = make_engine()
    a = chat.plant("- one fact")
    chat.plant("- two fact")
    doc = kb(BULLETS)
    [res] = [o for o in engine.reconcile([doc]) if o.heading == "Facts"]
    assert res.status == "unadopted" and "2 of 3" in res.detail
    assert "Facts" not in {s["heading"] for s in mirror.sections.values()} or "documentIds" not in next(
        iter(mirror.sections.values()))
    assert a in chat.docs


def test_reconcile_never_maps_one_stored_document_to_two_sections():
    """F3a: the `mapped_ids` guard in `_adopt`: two sections cannot both own a document, or one's sync would
    delete the other's claim."""
    engine, mirror, chat, _ = make_engine()
    stored = chat.plant("Same claim.", producer="cobb")
    doc = kb(DUP)
    results = {o.heading: o for o in engine.reconcile([doc])}
    assert results["Alpha"].status == "adopted" and results["Beta"].status == "unadopted"
    owners = [s["heading"] for s in mirror.sections.values() if stored in s.get("documentIds", [])]
    assert owners == ["Alpha"]


def test_reconcile_does_not_adopt_a_document_another_section_already_maps():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, ONE)
    mapped = row(mirror, doc, "Alpha")["documentIds"][0]
    two = kb(ONE + "\n## Gamma\n\nalpha body.\n")
    results = {o.heading: o for o in engine.reconcile([two]) if o.heading in ("Alpha", "Gamma")}
    assert results["Gamma"].status == "unadopted"
    assert [s["heading"] for s in mirror.sections.values() if mapped in s.get("documentIds", [])] == ["Alpha"]


def test_a_receipt_superseding_another_sections_pending_twin_is_refused_and_that_document_survives():
    """F3b: `victim not in mapped`. The twin is a `kb-mirror` document of the claim's own text, but another
    live section maps it as a *pending* submission (its claim hashes are not in the owners map), so deleting it
    would destroy that section's in-flight write. Reachable with no other guard in the way."""
    engine, mirror, chat, _ = make_engine()
    other = "# T\n\n## Other\n\nOther v1.\n"
    sync(engine, mirror, other)
    chat.hold_new = True
    sync(engine, mirror, other.replace("v1", "v2"))
    [pending] = next(s for s in mirror.sections.values() if s["heading"] == "Other")["pendingDocumentIds"]
    chat.hold_new = False
    doc = kb(other.replace("v1", "v3") + "\n## Beta\n\nOther v2.\n")
    rows, _ = engine.read_all()
    beta = next(s for s in doc.sections if s.heading == "Beta")
    out = engine.sync_section(P, beta, Context.build([doc], rows))
    assert out.status == "failed" and pending in out.detail
    assert pending in chat.docs  # not deleted as a "twin"


def test_marker_stripped_claims_are_adopted_then_reingested_under_append_before_delete():
    """The 17 of `falkordb-reference.md`: stored without the list marker; the first sync replaces each."""
    engine, mirror, chat, _ = make_engine()
    old = [chat.plant(t, title="falkordb-reference — x") for t in ("one fact", "two fact", "three fact")]
    doc = kb(BULLETS)
    [res] = [o for o in engine.reconcile([doc]) if o.heading == "Facts"]
    assert res.status == "adopted" and "re-ingests" in res.detail
    assert row(mirror, doc, "Facts")["documentIds"] == old and "sectionHash" not in row(mirror, doc, "Facts")
    chat.calls.clear()
    out, doc = sync(engine, mirror, BULLETS)
    assert out["Facts"].status == "synced" and len(chat.posts()) == 3 and sorted(chat.deletes()) == sorted(old)
    first_delete = next(i for i, c in enumerate(chat.calls) if c[0] == "delete")
    assert all(c[0] == "post" for c in chat.calls[:first_delete]) and first_delete == 3  # all appended first
    assert sorted(d["text"] for d in chat.current()) == ["- one fact", "- three fact", "- two fact"]


def test_reconcile_reports_kb_mirror_documents_no_section_maps():
    engine, mirror, chat, _ = make_engine()
    sync(engine, mirror, ONE)
    orphan = chat.plant("stray", producer=kbsync.PRODUCER, title="stray claim")
    results = engine.reconcile([kb(ONE)])
    assert [(o.status, o.heading) for o in results if o.status == "orphan"] == [("orphan", "stray claim")]
    assert orphan in chat.docs  # reported, never deleted


def test_reconcile_gives_up_a_pending_section_past_the_cap():
    engine, mirror, chat, _ = make_engine(cap_ms=10_000)
    doc, old, _ = edited_pending(engine, mirror, chat)
    mirror.now += 11_000
    results = engine.reconcile([doc])
    assert any(o.status == "failed" for o in results) and row(mirror, doc, "Alpha")["state"] == "synced"


# --- status ---------------------------------------------------------------------------------------------

def test_status_flags_stale_unmirrored_unmapped_ids_and_filters_by_ids():
    engine, mirror, chat, _ = make_engine()
    _, doc = sync(engine, mirror, TWO)
    rows = list(mirror.sections.values())
    a = row(mirror, doc, "Alpha")["documentIds"][0]
    edited = kb(TWO.replace("Alpha body.", "changed").replace("Beta body.", "also changed")
                + "\n## Gamma\n\nnew claim\n")
    full = {(line.kind, line.heading) for line in status([edited], rows, 5).lines}
    assert full == {("stale", "Alpha"), ("stale", "Beta"), ("unmirrored", "Gamma")}
    only = status([edited], rows, 5, ids=[a, "ghost"])
    assert {(line.kind, line.heading) for line in only.lines} == {("stale", "Alpha"), ("unmirrored", "Gamma"),
                                                                   ("unmapped-id", "")}
    assert not only.clean and status([doc], rows, 5).clean
    assert status([doc], rows, None).header() == "KB mirror: last sync never"
    assert status([doc], rows, 0).header() == "KB mirror: last sync 1970-01-01T00:00:00Z"


def test_make_plan_removes_what_is_not_wanted_and_excludes_bad_ids():
    section = kb(BULLETS).sections[0]
    row_ = {"documentIds": ["a", "b", "c"], "claimHashes": [claim_hash("- one fact"), claim_hash("- gone"),
                                                              claim_hash("- two fact")]}
    plan = kbsync.make_plan(section, row_, frozenset({"c"}))
    assert [k[0] for k in plan.keep] == ["a"] and plan.remove == ["b", "c"]
    assert [c.text for c in plan.new] == ["- two fact", "- three fact"]


def test_claim_title_cuts_the_claim_part_never_the_family_slug():
    from coordgraph.parse.kb import Claim

    section = kb("# T\n\n## H\n<!-- kb-split: bullets -->\n\n- x\n").sections[0]
    long_claim = Claim("- x", "x" * 400, "h", "b-h")  # `parse_kb` cuts a lead at 80; the bound is the title's
    title = kbsync.claim_title("claude/graph-dba/falkordb-reference.md", section, long_claim)
    assert title.startswith("falkordb-reference — x") and len(title) == kbsync.TITLE_LIMIT
    whole = kb("# T\n\n## " + "h" * 300 + "\n\nbody\n").sections[0]
    assert len(kbsync.claim_title(P, whole, whole.claims[0])) == kbsync.TITLE_LIMIT


@pytest.mark.parametrize("budget", [0.0])
def test_a_zero_budget_still_submits_and_reports_pending_never_blocks(budget):
    engine, mirror, chat, clock = make_engine(budget_s=budget)
    chat.hold_new = True
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "pending" and clock.t == 0 and len(chat.docs) == 1


# --- kb-status shows the retry budget of a failed-document line (GAL-F0039) ------------------------

def failed_doc_line(retry_count=None, last_retry_at=None, **status_kw):
    engine, mirror, chat, _, doc, old, _ = failed_section(embedded=False)
    r = row(mirror, doc, "Alpha")
    if retry_count is not None:
        r["retryCount"], r["lastRetryAt"] = retry_count, last_retry_at
    obs = engine.observer.observe([old])
    [line] = status([doc], list(mirror.sections.values()), 1, obs=obs, **status_kw).lines
    return line, old


def test_a_failed_doc_line_shows_attempts_used_of_the_maximum_and_when_the_last_one_was():
    line, old = failed_doc_line(2, 1_700_000_000_000)  # 2023-11-14T22:13:20Z
    assert line.kind == "failed-doc"
    assert line.detail.endswith("(retry 2 of 3, last 2023-11-14T22:13:20Z)") and line.detail.startswith(old)


def test_a_failed_doc_line_with_no_retry_yet_says_so_and_still_shows_the_limit():
    line, _ = failed_doc_line()
    assert line.detail.endswith("(no retry yet; limit 3)")


def test_the_maximum_shown_is_the_configured_one_not_the_constant():
    line, _ = failed_doc_line(1, 1_700_000_000_000, retry_max=7)
    assert "(retry 1 of 7, last " in line.detail
    line, _ = failed_doc_line(retry_max=5)
    assert "limit 5)" in line.detail


def test_a_failed_doc_line_at_the_limit_says_kb_sync_no_longer_retries_and_what_resets_it():
    d = failed_doc_line(3, 1_700_000_000_000)[0].detail
    assert d.endswith("`kb-sync` no longer retries it (retry 3 of 3, last 2023-11-14T22:13:20Z); edit the section to "
                      "start over, or, once embeds work again, rerun with COORDGRAPH_KB_RETRY_MAX=4 "
                      "COORDGRAPH_KB_RETRY_BACKOFF_S=0")
    assert "`kb-sync` retries it" not in d  # no self-contradiction
    below = failed_doc_line(2, 1_700_000_000_000)[0].detail
    assert "no longer" not in below and "start over" not in below and "`kb-sync` retries it (retry 2 of 3" in below


def test_a_count_above_the_maximum_is_shown_as_is_and_counts_as_spent():
    # the maximum may have been lowered after the attempts were made: the stored count is the truth
    d = failed_doc_line(7, 1_700_000_000_000)[0].detail
    assert "(retry 7 of 3, last 2023-11-14T22:13:20Z)" in d and "no longer retries" in d


def test_a_count_without_a_last_retry_time_prints_the_count_only():
    for last in (None, 0):
        d = failed_doc_line(2, last)[0].detail
        assert d.endswith("retries it (retry 2 of 3)")


@pytest.mark.parametrize("count,last", [("abc", 1_700_000_000_000), (2, "x"), (2, 10**20), ([1], 5)])
def test_an_unreadable_retry_field_gives_a_short_note_and_never_fails_the_status(count, last):
    line, old = failed_doc_line(count, last)
    assert line.kind == "failed-doc" and line.detail.endswith("retries it (retry count unreadable)")


def test_a_degraded_line_carries_no_retry_count():
    engine, mirror, chat, _, doc, old, _ = failed_section(embedded=True)
    row(mirror, doc, "Alpha")["retryCount"] = 2
    [line] = status([doc], list(mirror.sections.values()), 1, obs=engine.observer.observe([old])).lines
    assert line.kind == "degraded" and "retry" not in line.detail.replace("never retried", "")


# --- a new document whose extraction failed but whose chunks are embedded is kept (GAL-I01-D0005) ------

EDITED = ONE.replace("Alpha body.", "Alpha body, edited.")
OLD_HASH, NEW_HASH = claim_hash("Alpha body."), claim_hash("Alpha body, edited.")
MANY = "# T\n\n" + "\n".join(f"## S{i}\n\nBody of section {i}.\n" for i in range(6))


def finish_later(engine, mirror, chat, text):
    """`text` submitted over budget (pending), then its jobs end as `chat.outcome` says and `kb-finish` settles it."""
    outcome, chat.outcome, chat.hold_new = chat.outcome, None, True
    out, doc = sync(engine, mirror, text)
    assert out["Alpha"].status == "pending"
    chat.outcome, chat.hold_new = outcome, False
    chat.release_embeds()
    for document_id in row(mirror, doc, "Alpha")["pendingDocumentIds"]:
        chat._settle(chat.docs[document_id])
    [res] = engine.finish(once=True)
    return res, doc


@pytest.mark.parametrize("chunks", [1, 3])
def test_sync_keeps_a_new_document_that_is_embedded_when_only_its_extraction_failed(chunks):
    # rules out: testing `failed` before `ready`, which deleted a searchable document
    engine, mirror, chat, _ = make_engine()
    chat.new_chunks, chat.outcome = chunks, "extract_failed"
    out, doc = sync(engine, mirror, ONE)
    [d] = chat.docs.values()
    assert out["Alpha"].status == "degraded" and d["id"] in out["Alpha"].detail and not out["Alpha"].incomplete
    r = row(mirror, doc, "Alpha")
    assert r["documentIds"] == [d["id"]] and r["state"] == "synced" and "retryCount" not in r
    assert chat.deletes() == [] and chat.searchable(OLD_HASH) == 1
    assert mirror.files[P]["sha256"] == doc.sha256  # settled: nothing left for a later run


@pytest.mark.parametrize("chunks", [1, 3])
def test_finish_keeps_a_pending_document_that_is_embedded_when_only_its_extraction_failed(chunks):
    engine, mirror, chat, _ = make_engine()
    chat.new_chunks, chat.outcome = chunks, "extract_failed"
    res, doc = finish_later(engine, mirror, chat, ONE)
    [d] = chat.docs.values()
    assert res.status == "degraded" and d["id"] in res.detail and not res.incomplete
    assert row(mirror, doc, "Alpha")["documentIds"] == [d["id"]] and chat.deletes() == []
    assert row(mirror, doc, "Alpha")["state"] == "synced"


def test_a_chat_model_that_fails_every_extraction_costs_one_post_per_section_over_three_syncs():
    # the live case: N posts, 0 deletes, N documents
    engine, mirror, chat, clock = make_engine()
    chat.outcome = "extract_failed"
    for _ in range(3):
        out, _ = sync(engine, mirror, MANY)
        assert {o.status for o in out.values()} == {"degraded"}
        clock.sleep(24 * 3600)
    assert len(chat.posts()) == 6 and chat.deletes() == [] and len(chat.docs) == 6


# --- repeated failures of one section text are bounded, with or without a document (GAL-I01-D0005) -----

QUICK = {"retry_max": 2, "retry_backoff_ms": 1000}


def sync_often(engine, mirror, clock, text, times=6):
    """`times` syncs, each long after any backoff; the last outcomes."""
    for _ in range(times):
        out, doc = sync(engine, mirror, text)
        clock.sleep(3600)
    return out, doc


def bounded(engine, mirror, chat, clock, text, posts):
    """`text` costs exactly `posts` submissions however often it is synced, and the hold says why."""
    chat.calls.clear()
    out, doc = sync_often(engine, mirror, clock, text)
    [o] = out.values()
    assert len(chat.posts()) == posts and o.status == "failed" and "retry limit reached (2)" in o.detail
    return doc


@pytest.mark.parametrize("before", [None, ONE])
def test_a_text_whose_embed_always_fails_is_posted_once_plus_the_retry_limit(before):
    # rules out: counting only re-submissions of a mapped document (a new or edited text was re-posted for ever)
    engine, mirror, chat, clock = make_engine(**QUICK)
    if before:
        sync(engine, mirror, before)
    kept = set(chat.docs)
    chat.outcome = "embed_failed"
    bounded(engine, mirror, chat, clock, EDITED, posts=3)
    assert set(chat.docs) == kept and len(chat.deletes()) == 3


def test_a_partly_embedded_failed_document_is_a_failure_and_is_bounded_too():
    engine, mirror, chat, clock = make_engine(**QUICK)
    chat.new_chunks, chat.outcome = 3, "partly_embedded"
    doc = bounded(engine, mirror, chat, clock, ONE, posts=3)
    assert chat.docs == {} and "documentIds" not in row(mirror, doc, "Alpha")


def test_the_retries_of_a_section_without_a_document_wait_out_the_doubling_backoff():
    engine, mirror, chat, clock = make_engine(retry_backoff_ms=60_000)
    chat.outcome = "embed_failed"
    sync(engine, mirror, ONE)
    sync(engine, mirror, ONE)  # the first retry does not wait, as for a mapped document
    assert len(chat.posts()) == 2
    clock.sleep(59)
    out, _ = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "failed" and "backoff: next attempt in 1 s" in out["Alpha"].detail
    clock.sleep(2)
    sync(engine, mirror, ONE)
    assert len(chat.posts()) == 3
    clock.sleep(61)  # the second wait is twice the first
    assert "backoff" in sync(engine, mirror, ONE)[0]["Alpha"].detail and len(chat.posts()) == 3


def test_the_run_cap_covers_sections_without_a_document_but_never_a_first_submission():
    engine, mirror, chat, clock = make_engine(retry_run_cap=4)
    chat.outcome = "embed_failed"
    sync(engine, mirror, MANY)
    assert len(chat.posts()) == 6
    chat.calls.clear()
    out, _ = sync(engine, mirror, MANY)
    assert len(chat.posts()) == 4 and ["cap" in o.detail for o in out.values()] == [False] * 4 + [True] * 2


def test_an_edit_starts_over_with_the_whole_budget():
    engine, mirror, chat, clock = make_engine(**QUICK)
    chat.outcome = "embed_failed"
    bounded(engine, mirror, chat, clock, ONE, posts=3)
    bounded(engine, mirror, chat, clock, EDITED, posts=3)


def test_going_back_to_the_mapped_text_and_forth_again_starts_over():
    # A -> B (spent) -> A -> B: the counter belongs to one text, and seeing another one forgets it
    engine, mirror, chat, clock = make_engine(**QUICK)
    sync(engine, mirror, ONE)
    chat.outcome = "embed_failed"
    bounded(engine, mirror, chat, clock, EDITED, posts=3)
    out, doc = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "unchanged" and "retryCount" not in row(mirror, doc, "Alpha")
    bounded(engine, mirror, chat, clock, EDITED, posts=3)


def test_the_count_of_an_edited_text_is_never_charged_to_the_mapped_one():
    # A mapped and unsearchable, B spent: back on A, A has its own whole budget
    engine, mirror, chat, clock, doc, old, h = failed_section(embedded=False, **QUICK)
    chat.outcome = "embed_failed"
    bounded(engine, mirror, chat, clock, EDITED, posts=3)
    doc = bounded(engine, mirror, chat, clock, ONE, posts=2)  # its first submission is the mapped document
    assert row(mirror, doc, "Alpha")["documentIds"] == [old]


def test_a_success_clears_the_whole_retry_record():
    engine, mirror, chat, clock = make_engine(**QUICK)
    chat.outcome = "embed_failed"
    sync(engine, mirror, ONE)
    sync(engine, mirror, ONE)
    chat.outcome = None
    clock.sleep(3600)
    out, doc = sync(engine, mirror, ONE)
    assert out["Alpha"].status == "synced"
    assert not [k for k in row(mirror, doc, "Alpha") if k.startswith(("retry", "lastRetry"))]


def test_one_failing_bullet_is_bounded_while_its_siblings_stay_mapped_and_searchable():
    engine, mirror, chat, clock = make_engine(**QUICK)
    _, doc = sync(engine, mirror, BULLETS)
    before = list(row(mirror, doc, "Facts")["documentIds"])
    chat.outcome = "embed_failed"
    doc = bounded(engine, mirror, chat, clock, BULLETS.replace("two fact", "two fact v2"), posts=3)
    assert row(mirror, doc, "Facts")["documentIds"] == before
    assert [chat.searchable(claim_hash(f"- {n} fact")) for n in ("one", "two", "three")] == [1, 1, 1]
    chat.outcome = None  # editing another bullet is an edit of the section: it starts over
    out, _ = sync(engine, mirror, BULLETS.replace("two fact", "two fact v2").replace("one fact", "one fact v2"))
    assert out["Facts"].status == "synced"


@pytest.mark.parametrize("how", ["embed_failed", "partly_embedded", "cap", "vanished"])
def test_kb_finish_giving_up_counts_against_the_text(how):
    engine, mirror, chat, clock = make_engine(**QUICK)
    sync(engine, mirror, ONE)
    chat.calls.clear()
    chat.new_chunks = 3
    for _ in range(6):
        chat.hold_new = True
        out, doc = sync(engine, mirror, EDITED)
        if out["Alpha"].status == "pending":
            [i] = row(mirror, doc, "Alpha")["pendingDocumentIds"]
            if how == "cap":
                clock.sleep(engine.cap_ms / 1000 + 1)
            elif how == "vanished":
                del chat.docs[i]
            else:
                chat.outcome = how
                chat.release_embeds()
                chat._settle(chat.docs[i])
                chat.outcome = None
            [res] = engine.finish(once=True)
            assert res.status == "failed" and res.incomplete
        assert chat.searchable(OLD_HASH) == 1
        clock.sleep(3600)
    assert len(chat.posts()) == 3 and "retry limit" in out["Alpha"].detail and len(chat.docs) == 1


def test_reconcile_reingesting_a_vanished_document_is_bounded():
    engine, mirror, chat, clock = make_engine(**QUICK)
    _, doc = sync(engine, mirror, ONE)
    chat.docs.clear()
    chat.calls.clear()
    chat.outcome = "embed_failed"
    for _ in range(6):
        results = engine.reconcile([doc])
        clock.sleep(3600)
    assert len(chat.posts()) == 3 and "retry limit" in results[0].detail


def test_reconcile_reingesting_a_vanished_document_keeps_one_whose_extraction_failed():
    engine, mirror, chat, clock = make_engine()
    _, doc = sync(engine, mirror, ONE)
    gone = row(mirror, doc, "Alpha")["documentIds"]
    chat.docs.clear()
    chat.calls.clear()
    chat.outcome = "extract_failed"
    for _ in range(3):
        assert [o.status for o in engine.reconcile([doc])] == ["degraded"]
        clock.sleep(3600)
    assert len(chat.posts()) == 1 and chat.deletes() == gone and chat.searchable(OLD_HASH) == 1


def test_a_lease_lost_after_the_post_counts_as_an_attempt():
    # rules out: recording the attempt only when giving up, which a lost lease (or a crash) never reaches
    engine, mirror, chat, clock = make_engine(**QUICK)
    key = section_key(P, kb(ONE).sections[0])
    for _ in range(6):
        chat.during_post = lambda: mirror.steal(key)
        out, _ = sync(engine, mirror, ONE)
        clock.sleep(3600)
    assert len(chat.posts()) == 3 and "retry limit" in out["Alpha"].detail and chat.docs == {}


# --- what an attempt is: falkor-chat accepted a document, or may have ---------------------------------

def refuse_posts(chat, monkeypatch, exc, after=0):
    """`after` POSTs succeed, every later one raises `exc`."""
    real, seen = chat.post_document, []

    def post(title, text):
        seen.append(title)
        if len(seen) > after:
            raise exc
        return real(title, text)

    monkeypatch.setattr(chat, "post_document", post)
    return seen


REFUSED = KbHttpError("POST /documents: Connection refused", not_accepted=True)
REJECTED = KbHttpError("POST /documents: HTTP 400", status=400, not_accepted=True)


@pytest.mark.parametrize("error", [REFUSED, REJECTED], ids=["refused", "4xx"])
@pytest.mark.parametrize("before", [None, ONE])
def test_a_post_falkor_chat_cannot_have_stored_never_consumes_the_budget(before, error, monkeypatch):
    # an outage is not a failure of the text: locking the section until it is edited would be wrong
    engine, mirror, chat, clock = make_engine(**QUICK)
    if before:
        sync(engine, mirror, before)
    with monkeypatch.context() as m:
        tried = refuse_posts(chat, m, error)
        for _ in range(6):
            out, doc = sync(engine, mirror, EDITED)
            assert out["Alpha"].detail == str(error)  # and not "outcome unknown"
    assert len(tried) == 6 and not [k for k in row(mirror, doc, "Alpha") if k.startswith(("retry", "lastRetry"))]
    assert sync(engine, mirror, EDITED)[0]["Alpha"].status == "synced"


def test_an_outage_between_two_attempts_leaves_the_count_and_the_backoff_as_they_were(monkeypatch):
    engine, mirror, chat, clock = make_engine(retry_run_cap=1)
    chat.outcome = "embed_failed"
    sync(engine, mirror, ONE)
    _, doc = sync(engine, mirror, ONE)
    before = {k: v for k, v in row(mirror, doc, "Alpha").items() if k.startswith(("retry", "lastRetry"))}
    assert before["retryCount"] == 1
    clock.sleep(3600)
    fresh = kbsync.KbSync(mirror, chat, chat, sleep=clock.sleep, monotonic=clock.monotonic, retry_run_cap=1)
    with monkeypatch.context() as m:
        refuse_posts(chat, m, REFUSED)
        sync(fresh, mirror, ONE)
    assert {k: v for k, v in row(mirror, doc, "Alpha").items() if k in before} == before
    chat.outcome = None
    assert sync(fresh, mirror, ONE)[0]["Alpha"].status == "synced"  # nor was the run's own cap spent


COMMITTED_500 = KbHttpError("POST /documents: HTTP 500", status=500)


@pytest.mark.parametrize("start", ["new", "edited", "failed-doc", "missing"])
def test_a_post_that_errors_after_the_server_stored_the_document_counts(start):
    # rules out: refunding every error that is not a timeout, an unbounded loop leaving one document per sync
    engine, mirror, chat, clock = make_engine(**QUICK)
    text, posts = ONE, 3
    if start != "new":
        _, doc = sync(engine, mirror, ONE)
        [old] = row(mirror, doc, "Alpha")["documentIds"]
    if start == "edited":
        text = EDITED
    elif start == "failed-doc":
        chat.failed.add(old)
        chat.held.add(old)
        posts = 2  # its first submission is the mapped document
    elif start == "missing":
        del chat.docs[old]
    chat.error_after_commit = COMMITTED_500
    chat.calls.clear()
    for _ in range(6):
        if start == "missing":
            details = [o.detail for o in engine.reconcile([doc]) if o.heading == "Alpha"]
        else:
            details = [o.detail for o in sync(engine, mirror, text)[0].values()]
        if len(chat.posts()) == 1:
            assert "outcome unknown" in details[0]
        clock.sleep(3600)
    assert len(chat.posts()) == posts and "retry limit reached (2)" in details[0]


def test_a_timed_out_post_of_a_new_text_counts():
    # the server may have committed it and be working on it: each re-post is one more document for the models
    engine, mirror, chat, clock = make_engine(**QUICK)
    chat.timeout_mode = "commit"
    bounded(engine, mirror, chat, clock, ONE, posts=3)


def test_a_post_error_after_a_sibling_was_accepted_counts(monkeypatch):
    engine, mirror, chat, clock = make_engine(**QUICK)
    seen = refuse_posts(chat, monkeypatch, REJECTED, after=1)
    for _ in range(6):
        seen.clear()  # each sync: the first bullet is accepted, the second refused
        out, _ = sync(engine, mirror, BULLETS)
        clock.sleep(3600)
    assert len(chat.posts()) == 3 and "retry limit" in out["Facts"].detail and chat.docs == {}


def test_a_refused_section_never_consumes_the_budget():
    engine, mirror, chat, clock, doc, old, h = failed_section(embedded=False, **QUICK)
    twin = ONE + "\n## Beta\n\nAlpha body.\n"
    rows, _ = engine.read_all()
    ctx = Context.build([kb(twin)], rows)
    ctx.owners[h] = ("other#key", "other.md", "Other")
    assert engine.sync_section(P, doc.sections[0], ctx).status == "refused"
    assert "retryCount" not in row(mirror, doc, "Alpha") and chat.posts() == []


def test_a_retry_record_written_before_the_text_was_recorded_still_counts():
    # rows of the previous version carry `retryCount`/`lastRetryAt` only: they are about the mapped text
    engine, mirror, chat, clock, doc, old, h = failed_section(embedded=False, **QUICK)
    row(mirror, doc, "Alpha").update(retryCount=2, lastRetryAt=mirror.now)
    clock.sleep(3600)
    out, _ = sync(engine, mirror, ONE)
    assert "retry limit reached (2)" in out["Alpha"].detail and chat.posts() == []


def test_the_same_text_in_another_split_mode_starts_over():
    engine, mirror, chat, clock = make_engine(**QUICK)
    chat.outcome = "embed_failed"
    doc = bounded(engine, mirror, chat, clock, BULLETS.replace("- two fact\n- three fact\n", ""), posts=3)
    doc.sections[0] = replace(doc.sections[0], mode="whole")  # the same body, another way to split it
    rows, _ = engine.read_all()
    chat.outcome = None
    [out] = engine.sync_file(doc, Context.build([doc], rows), rows)
    assert out.status == "synced"


# --- the claim stays searchable throughout a replacement, whatever becomes of the new document --------

def watch_searchable(mirror, chat, *hashes):
    """The lowest number of searchable documents over `hashes` seen after any mirror write, POST or DELETE."""
    low = [sum(chat.searchable(h) for h in hashes)]

    def look(*_):
        low[0] = min(low[0], sum(chat.searchable(h) for h in hashes))

    for owner, name in ((mirror, "query"), (chat, "post_document"), (chat, "delete_document"), (chat, "observe")):
        real = getattr(owner, name)

        def wrapped(*a, _real=real, **kw):
            look()
            try:
                return _real(*a, **kw)
            finally:
                look()

        setattr(owner, name, wrapped)
    return low


@pytest.mark.parametrize("chunks", [1, 3])
@pytest.mark.parametrize("how", ["sync", "finish", "reconcile"])
@pytest.mark.parametrize("outcome", [None, "extract_failed", "embed_failed", "partly_embedded", "cap", "vanished",
                                     "timeout", "commit_500", "down", "lease_lost"])
def test_a_replacement_never_lowers_the_number_of_searchable_documents(outcome, how, chunks):
    engine, mirror, chat, clock = make_engine()
    chat.new_chunks = chunks
    _, doc = sync(engine, mirror, ONE)
    old = row(mirror, doc, "Alpha")["documentIds"][0]
    low = watch_searchable(mirror, chat, OLD_HASH, NEW_HASH)
    key = section_key(P, doc.sections[0])
    settles = outcome in (None, "extract_failed", "embed_failed", "partly_embedded")
    if outcome == "timeout":
        chat.timeout_mode = "commit"
    elif outcome == "commit_500":
        chat.error_after_commit = COMMITTED_500
    elif outcome == "down":
        def down():
            raise KbHttpError("connection reset")

        chat.during_post = down
        chat._commit = lambda d: {}
    elif outcome == "lease_lost":
        chat.during_post = lambda: mirror.steal(key)
    if how == "sync" and settles:
        chat.outcome = outcome
        sync(engine, mirror, EDITED)
    else:
        chat.hold_new = True
        out, edited = sync(engine, mirror, EDITED)
        pending = row(mirror, edited, "Alpha").get("pendingDocumentIds") or []
        assert bool(pending) == (settles or outcome in ("cap", "vanished"))
        if outcome == "cap":
            clock.sleep(engine.cap_ms / 1000 + 1)
        elif outcome == "vanished":
            del chat.docs[pending[0]]
        elif settles:
            chat.outcome = outcome
            chat.release_embeds()
            chat._settle(chat.docs[pending[0]])
        engine.finish(once=True) if how != "reconcile" else engine.reconcile([edited])
    assert low[0] == 1
    kept = row(mirror, doc, "Alpha")["documentIds"]
    assert (kept != [old]) == (outcome in (None, "extract_failed"))
    assert chat.searchable(NEW_HASH if kept != [old] else OLD_HASH) == 1


# --- kb-status of a section whose last submission failed (GAL-I01-D0005) -------------------------------

def failed_text_line(text, before=None, runs=1, **status_kw):
    engine, mirror, chat, clock = make_engine(**QUICK)
    if before:
        sync(engine, mirror, before)
    chat.outcome = "embed_failed"
    for _ in range(runs):
        sync(engine, mirror, text)
        clock.sleep(3600)
    [line] = status([kb(text)], list(mirror.sections.values()), 1, retry_max=2, **status_kw).lines
    return line, mirror, engine


@pytest.mark.parametrize(("before", "kind"), [(None, "unmirrored"), (ONE, "stale")])
def test_a_section_whose_submission_failed_shows_its_retry_budget(before, kind):
    line, _, _ = failed_text_line(EDITED, before)
    assert line.kind == kind and f"read `{P}` § `Alpha`" in line.detail
    assert line.detail.endswith("; its last submission failed; `kb-sync` retries it (no retry yet; limit 2)")
    line, _, _ = failed_text_line(EDITED, before, runs=2)
    assert line.kind == kind and "retries it (retry 1 of 2, last 1970-01-01T" in line.detail
    line, _, _ = failed_text_line(EDITED, before, runs=5)
    assert line.kind == kind and "`kb-sync` no longer retries it (retry 2 of 2" in line.detail
    assert "; edit the section to start over, or, " in line.detail


def test_an_edit_after_the_failure_drops_the_retry_note_before_any_sync():
    _, mirror, _ = failed_text_line(EDITED, ONE, runs=5)
    [line] = status([kb(ONE.replace("body", "third"))], list(mirror.sections.values()), 1, retry_max=2).lines
    assert line.kind == "stale" and "submission failed" not in line.detail


def test_a_first_submission_still_in_flight_is_not_called_failed():
    engine, mirror, chat, _ = make_engine()
    chat.hold_new = True
    sync(engine, mirror, ONE)
    [line] = status([kb(ONE)], list(mirror.sections.values()), 1).lines
    assert line.kind == "unmirrored" and "submission failed" not in line.detail


def test_a_failed_doc_line_never_shows_the_count_of_another_text():
    # A mapped and unsearchable, its edit B failed to the limit, the file is back on A
    engine, mirror, chat, clock, doc, old, h = failed_section(embedded=False, **QUICK)
    chat.outcome = "embed_failed"
    sync_often(engine, mirror, clock, EDITED)
    [line] = status([doc], list(mirror.sections.values()), 1, obs=chat.observe([old]), retry_max=2).lines
    assert line.kind == "failed-doc" and "retries it (no retry yet; limit 2)" in line.detail


# --- the way out of the retry limit, and what clears the record -----------------------------------------

@pytest.mark.parametrize("before", [None, ONE])
def test_the_settings_named_at_the_limit_let_one_run_repair_a_text_that_is_healthy_again(before):
    line, mirror, engine = failed_text_line(EDITED, before, runs=5)
    chat = engine.http
    chat.outcome = None
    out, _ = sync(engine, mirror, EDITED)
    route = "COORDGRAPH_KB_RETRY_MAX=3 COORDGRAPH_KB_RETRY_BACKOFF_S=0"
    assert route in out["Alpha"].detail and route in line.detail
    named = dict(pair.split("=") for pair in route.split())
    again = kbsync.KbSync(mirror, chat, chat, retry_max=int(named["COORDGRAPH_KB_RETRY_MAX"]),
                          retry_backoff_ms=int(named["COORDGRAPH_KB_RETRY_BACKOFF_S"]) * 1000)
    out, doc = sync(again, mirror, EDITED)
    assert out["Alpha"].status == "synced" and "retryCount" not in row(mirror, doc, "Alpha")


def test_when_that_run_fails_too_the_text_is_held_again_and_the_next_settings_are_named():
    _, mirror, engine = failed_text_line(EDITED, runs=5)
    chat = engine.http
    again = kbsync.KbSync(mirror, chat, chat, retry_max=3, retry_backoff_ms=0)
    chat.calls.clear()
    sync(again, mirror, EDITED)
    out, _ = sync(again, mirror, EDITED)
    assert len(chat.posts()) == 1 and "COORDGRAPH_KB_RETRY_MAX=4 " in out["Alpha"].detail


def test_the_operator_run_still_obeys_the_run_cap_and_an_outage_during_it_changes_nothing(monkeypatch):
    engine, mirror, chat, clock = make_engine(**QUICK, retry_run_cap=100)
    chat.outcome = "embed_failed"
    _, doc = sync_often(engine, mirror, clock, MANY)
    spent = {k: dict(s) for k, s in mirror.sections.items()}

    def again():
        return kbsync.KbSync(mirror, chat, chat, retry_max=3, retry_backoff_ms=0, retry_run_cap=4)

    with monkeypatch.context() as m:
        tried = refuse_posts(chat, m, REFUSED)
        sync(again(), mirror, MANY)
    assert len(tried) == 6 and mirror.sections == spent  # refunded: neither the count nor the run's cap
    chat.error_after_commit, chat.outcome = COMMITTED_500, None
    chat.calls.clear()
    out, _ = sync(again(), mirror, MANY)
    assert len(chat.posts()) == 4 and ["cap" in o.detail for o in out.values()] == [False] * 4 + [True] * 2
    assert [s["retryCount"] for s in mirror.sections.values()] == [3] * 4 + [2] * 2


def spent_then(engine, mirror, chat, clock, change):
    """A mapped unsearchable document at its retry limit, then `change`, seen by one `kb-sync`."""
    _, doc = sync(engine, mirror, ONE)
    [old] = row(mirror, doc, "Alpha")["documentIds"]
    chat.failed.add(old)
    chat.held.add(old)
    chat.outcome = "embed_failed"
    sync_often(engine, mirror, clock, ONE)
    assert row(mirror, doc, "Alpha")["retryCount"] == 2
    change(old)
    sync(engine, mirror, ONE)
    return doc, old


def test_embedding_the_mapped_document_outside_the_engine_clears_the_spent_count():
    # `reembed_unembedded_chunks.py` embeds the chunks of the mapped document, so nothing is left to re-submit. The
    # claim is not searchable again: the failed retry superseded this document (GAL-F0038)
    engine, mirror, chat, clock = make_engine(**QUICK)
    doc, old = spent_then(engine, mirror, chat, clock, lambda i: chat.held.discard(i))
    assert not [k for k in row(mirror, doc, "Alpha") if k.startswith(("retry", "lastRetry"))]
    del chat.docs[old]
    chat.outcome = None
    assert "re-ingested" in [o.status for o in engine.reconcile([doc])]


@pytest.mark.parametrize("damage", ["missing", "mismatched"])
@pytest.mark.parametrize(("text", "heading"), [(ONE, "Alpha"), (BULLETS, "Facts")], ids=["whole", "one-of-three"])
def test_kb_sync_between_reconciles_never_resets_the_bound_of_a_failing_reingest(text, heading, damage):
    # rules out clearing whenever nothing needs a retry (missing), whenever every mapped document is ready (one
    # whose text is not the claim is ready too, and `kb-reconcile` re-ingests it), or whenever some document of a
    # split section is intact
    engine, mirror, chat, clock = make_engine(**QUICK)
    _, doc = sync(engine, mirror, text)
    old = row(mirror, doc, heading)["documentIds"][-1]
    if damage == "missing":
        del chat.docs[old]
    else:
        chat.docs[old]["hash"] = "another text"
    chat.outcome = "embed_failed"
    chat.calls.clear()
    for _ in range(8):
        engine.reconcile([doc])
        sync(engine, mirror, text)
        clock.sleep(3600)
    assert len(chat.posts()) == 3


# --- finish and the degraded note -----------------------------------------------------------------------

def test_finish_leaves_a_section_alone_when_a_crash_came_before_any_document_was_recorded():
    # rules out: reading an empty submission as `ready`, which deletes the old documents and maps nothing
    engine, mirror, chat, clock = make_engine()
    _, doc = sync(engine, mirror, ONE)
    [old] = row(mirror, doc, "Alpha")["documentIds"]

    def crash(_):
        raise KeyboardInterrupt

    mirror.after["MARK"] = crash
    with pytest.raises(KeyboardInterrupt):
        sync(engine, mirror, EDITED)
    [res] = engine.finish(once=True)
    assert res.status == "pending" and chat.searchable(OLD_HASH) == 1
    clock.sleep(engine.cap_ms / 1000 + 1)
    [res] = engine.finish(once=True)
    assert res.status == "failed" and row(mirror, doc, "Alpha")["documentIds"] == [old] and chat.deletes() == []


@pytest.mark.parametrize("how", ["sync", "finish"])
def test_a_degraded_split_section_names_only_the_bullet_whose_extraction_failed(how):
    engine, mirror, chat, _ = make_engine()

    def fail_two():
        chat.failed.update(d["id"] for d in chat.docs.values() if d["text"] == "- two fact")

    if how == "sync":
        chat.during_post = fail_two
        res = sync(engine, mirror, BULLETS)[0]["Facts"]
    else:
        chat.hold_new = True
        assert sync(engine, mirror, BULLETS)[0]["Facts"].status == "pending"
        chat.release_embeds()
        fail_two()
        [res] = engine.finish(once=True)
    [bad] = chat.failed
    assert res.status == "degraded" and res.detail.endswith(f"; extraction failed, still searchable: {bad}")


# --- the attempt that uses up the budget says so at once ------------------------------------------------

LAST = "retry limit reached (2); edit the section to start over, or, "


@pytest.mark.parametrize("how", ["embed_failed", "commit_500", "foreign"])
def test_the_failed_attempt_that_reaches_the_limit_names_the_way_out_and_the_ones_before_do_not(how):
    engine, mirror, chat, clock = make_engine(**QUICK)
    if how == "embed_failed":
        chat.outcome = how
    elif how == "commit_500":
        chat.error_after_commit = COMMITTED_500
    else:
        chat.supersede_foreign = "zz"
    details = []
    for _ in range(3):
        details.append(sync(engine, mirror, ONE)[0]["Alpha"].detail)
        clock.sleep(3600)
    assert [LAST in d for d in details] == [False, False, True] and len(chat.posts()) == 3
    assert not details[2].startswith("retry limit")  # the attempt's own failure comes first


def test_a_refunded_last_attempt_does_not_say_the_limit_is_reached(monkeypatch):
    engine, mirror, chat, clock = make_engine(**QUICK)
    chat.outcome = "embed_failed"
    for _ in range(2):
        sync(engine, mirror, ONE)
        clock.sleep(3600)
    refuse_posts(chat, monkeypatch, REFUSED)
    assert sync(engine, mirror, ONE)[0]["Alpha"].detail == str(REFUSED)


@pytest.mark.parametrize("nothing_recorded", [False, True])
def test_kb_finish_giving_up_the_last_attempt_names_the_way_out(nothing_recorded):
    engine, mirror, chat, clock = make_engine(**QUICK)
    chat.hold_new = True
    seen = []
    for _ in range(3):
        sync(engine, mirror, ONE)
        if nothing_recorded:
            for name in ("pendingDocumentIds", "pendingClaimHashes", "pendingClaimTitles"):
                next(iter(mirror.sections.values())).pop(name, None)
        clock.sleep(engine.cap_ms / 1000 + 3600)
        [res] = engine.finish(once=True)
        assert res.status == "failed"
        seen.append((LAST in res.detail, "`kb-sync` submits it again within its retry limit" in res.detail))
    assert seen == [(False, True), (False, True), (True, False)]


@pytest.mark.parametrize(("damage", "names"), [("missing", True), ("mismatched", True), ("failed-doc", False)])
def test_kb_finish_giving_up_a_reingest_names_kb_reconcile_only_where_kb_sync_does_nothing(damage, names):
    engine, mirror, chat, clock = make_engine(**QUICK)
    _, doc = sync(engine, mirror, ONE)
    [old] = row(mirror, doc, "Alpha")["documentIds"]
    if damage == "missing":
        del chat.docs[old]
    elif damage == "mismatched":
        chat.docs[old]["hash"] = "another text"
    else:
        chat.failed.add(old)
        chat.held.add(old)
    chat.hold_new = True
    engine.reconcile([doc])
    clock.sleep(engine.cap_ms / 1000 + 3600)
    [res] = engine.finish(once=True)
    assert res.status == "failed" and ("`kb-reconcile`, not `kb-sync`, submits it again" in res.detail) is names
    chat.calls.clear()
    chat.hold_new = False
    assert sync(engine, mirror, ONE)[0]["Alpha"].status == ("unchanged" if names else "synced")
    assert "re-ingested" in [o.status for o in engine.reconcile([doc])] or not names


FACTS = "# T\n\n## Facts\n<!-- kb-split: bullets -->\n\n- one fact\n- two fact\n"
FACT_HASHES = [claim_hash("- one fact"), claim_hash("- two fact")]
STATES = ["intact", "missing", "mismatched", "failed-doc", "degraded"]
BY_RECONCILE = "`kb-reconcile`, not `kb-sync`, submits it again"
BY_SYNC = "`kb-sync` submits it again"


def damage_doc(chat, document_id, state):
    if state == "missing":
        del chat.docs[document_id]
    elif state == "mismatched":
        chat.docs[document_id]["hash"] = "another text"
    elif state != "intact":
        chat.failed.add(document_id)
        if state == "failed-doc":
            chat.held.add(document_id)


def run_command(command, engine, mirror, text):
    return engine.reconcile([kb(text)]) if command == "kb-reconcile" else list(sync(engine, mirror, text)[0].values())


def given_up(states, submitter, **kw):
    """Two mapped documents in `states`, submitted again by `submitter`, then what `kb-finish` says past the cap."""
    engine, mirror, chat, clock = make_engine(**{**QUICK, **kw})
    _, doc = sync(engine, mirror, FACTS)
    for document_id, state in zip(row(mirror, doc, "Facts")["documentIds"], states, strict=True):
        damage_doc(chat, document_id, state)
    chat.hold_new = True
    run_command(submitter, engine, mirror, FACTS)
    chat.hold_new = False
    clock.sleep(engine.cap_ms / 1000 + 3600)
    return engine, mirror, chat, engine.finish(once=True)


def one_searchable_document_per_claim(chat):
    return [chat.searchable(h) for h in FACT_HASHES] == [1, 1] and len(chat.docs) == 2


@pytest.mark.parametrize("submitter", ["kb-sync", "kb-reconcile"])
@pytest.mark.parametrize("second", STATES)
@pytest.mark.parametrize("first", STATES)
def test_the_command_kb_finish_names_repairs_every_document_of_a_split_section(first, second, submitter):
    # rules out: naming `kb-sync` because one document is `failed-doc`, while another is missing or mismatched
    states = {first, second}
    submits = {"failed-doc"} if submitter == "kb-sync" else {"failed-doc", "missing", "mismatched"}
    engine, mirror, chat, gave_up = given_up((first, second), submitter)
    if not states & submits:
        assert gave_up == []  # nothing was submitted, so there is no message
        return
    [res] = gave_up
    needs_reconcile = bool(states & {"missing", "mismatched"})
    assert res.status == "failed"
    assert (BY_RECONCILE in res.detail, BY_SYNC in res.detail) == (needs_reconcile, not needs_reconcile)
    run_command("kb-reconcile" if needs_reconcile else "kb-sync", engine, mirror, FACTS)
    assert one_searchable_document_per_claim(chat)
    engine, mirror, chat, _ = given_up((first, second), submitter)
    run_command("kb-sync", engine, mirror, FACTS)
    assert one_searchable_document_per_claim(chat) is not needs_reconcile  # `kb-reconcile` is named only when needed


@pytest.mark.parametrize("damage", ["missing", "mismatched"])
def test_at_the_retry_limit_the_command_kb_finish_names_repairs_a_mixed_section_too(damage):
    engine, mirror, chat, [res] = given_up((damage, "failed-doc"), "kb-reconcile", retry_max=1)
    assert "retry limit reached (1)" in res.detail and BY_RECONCILE in res.detail
    assert "COORDGRAPH_KB_RETRY_MAX=2 COORDGRAPH_KB_RETRY_BACKOFF_S=0" in res.detail
    engine.retry_max, engine.retry_backoff_ms = 2, 0
    run_command("kb-reconcile", engine, mirror, FACTS)
    assert one_searchable_document_per_claim(chat)


def test_kb_finish_names_kb_sync_when_the_mapped_document_is_whole_again_by_the_time_it_gives_up():
    # rules out: naming `kb-reconcile` for every give-up of the mapped text
    engine, mirror, chat, clock = make_engine(**QUICK)
    _, doc = sync(engine, mirror, ONE)
    [old] = row(mirror, doc, "Alpha")["documentIds"]
    damage_doc(chat, old, "mismatched")
    chat.hold_new = True
    engine.reconcile([doc])
    chat.docs[old]["hash"] = OLD_HASH
    clock.sleep(engine.cap_ms / 1000 + 1)
    [res] = engine.finish(once=True)
    assert res.status == "failed" and BY_SYNC in res.detail and BY_RECONCILE not in res.detail
    assert run_command("kb-sync", engine, mirror, ONE)[0].status == "unchanged" and chat.searchable(OLD_HASH) == 1


def test_kb_finish_giving_up_an_edited_text_names_kb_sync_although_the_mapped_document_is_missing():
    # rules out: looking at the mapped documents only; `kb-reconcile` skips a section whose text changed
    engine, mirror, chat, clock = make_engine(**QUICK)
    _, doc = sync(engine, mirror, ONE)
    damage_doc(chat, row(mirror, doc, "Alpha")["documentIds"][0], "missing")
    chat.hold_new = True
    sync(engine, mirror, EDITED)
    chat.hold_new = False
    clock.sleep(engine.cap_ms / 1000 + 3600)
    [res] = engine.finish(once=True)
    assert res.status == "failed" and BY_SYNC in res.detail and BY_RECONCILE not in res.detail
    run_command("kb-reconcile", engine, mirror, EDITED)
    assert chat.searchable(NEW_HASH) == 0
    run_command("kb-sync", engine, mirror, EDITED)
    assert chat.searchable(NEW_HASH) == 1


@pytest.mark.parametrize(("bullets", "state", "submitter", "names"), [
    (1, "missing", "kb-reconcile", "kb-reconcile"), (1, "mismatched", "kb-reconcile", "kb-reconcile"),
    (2, "intact", "kb-sync", "kb-sync")])
@pytest.mark.parametrize("marker", ["added", "removed"])
def test_the_command_kb_finish_names_repairs_a_section_of_which_only_the_split_mode_changed(
        marker, bullets, state, submitter, names):
    # rules out: taking another split mode for another text. One bullet is the same claim in both modes, so `kb-sync`
    # keeps its missing document and ends `synced`
    split = FACTS if bullets == 2 else FACTS.replace("- two fact\n", "")
    whole = split.replace("<!-- kb-split: bullets -->\n", "")
    old, new = (whole, split) if marker == "added" else (split, whole)
    engine, mirror, chat, clock = make_engine(**QUICK)
    _, doc = sync(engine, mirror, old)
    damage_doc(chat, row(mirror, doc, "Facts")["documentIds"][0], state)
    chat.hold_new = True
    run_command(submitter, engine, mirror, new)
    chat.hold_new = False
    clock.sleep(engine.cap_ms / 1000 + 3600)
    [res] = engine.finish(once=True)
    assert res.status == "failed" and (BY_RECONCILE if names == "kb-reconcile" else BY_SYNC) in res.detail
    run_command(names, engine, mirror, new)
    claims = kb(new).sections[0].claims
    assert [chat.searchable(c.claim_hash) for c in claims] == [1] * len(claims) and len(chat.docs) == len(claims)


def test_kb_finish_never_charges_the_pending_text_with_a_count_that_is_about_another():
    # a row of the previous version: its count, without a text, is about the mapped document
    engine, mirror, chat, clock = make_engine(**QUICK)
    _, doc = sync(engine, mirror, ONE)
    chat.hold_new = True
    sync(engine, mirror, EDITED)
    r = row(mirror, doc, "Alpha")
    r.pop("retrySectionHash")
    r.pop("retryMode")
    r["retryCount"] = 2
    clock.sleep(engine.cap_ms / 1000 + 1)
    [res] = engine.finish(once=True)
    assert "`kb-sync` submits it again within its retry limit" in res.detail


@pytest.mark.parametrize("start", ["failed-doc", "edited"])
def test_kb_status_with_a_limit_of_zero_says_what_kb_sync_does(start):
    engine, mirror, chat, clock = make_engine(retry_max=0)
    _, doc = sync(engine, mirror, ONE)
    [old] = row(mirror, doc, "Alpha")["documentIds"]
    text = ONE
    if start == "failed-doc":
        chat.failed.add(old)
        chat.held.add(old)
    else:
        text, chat.outcome = EDITED, "embed_failed"
        sync(engine, mirror, text)
    chat.calls.clear()
    assert "retry limit reached (0)" in sync(engine, mirror, text)[0]["Alpha"].detail and chat.posts() == []
    [line] = status([kb(text)], list(mirror.sections.values()), 1, obs=chat.observe([old]), retry_max=0).lines
    assert "`kb-sync` no longer retries it (retry 0 of 0); " in line.detail and "RETRY_MAX=1 " in line.detail


# --- GAL-F0078: a claim never loses its last searchable document -----------------------------------------
# Every embed of a document posted after the starting state fails. The number of searchable documents holding
# the claim is watched after every mirror statement and falkor-chat call, then through later runs.

Q = "claude/b/kb.md"
X, Y = "- claim x", "- claim y"


def facts(**headings):
    """A file of bullets sections: `facts(A=[X], B=[Y])`."""
    return "# T\n" + "".join(f"\n## {h}\n<!-- kb-split: bullets -->\n\n" + "".join(f"{b}\n" for b in bs)
                              for h, bs in headings.items())


def run(engine, texts, only=None):
    """One `kb-sync` over `texts` (`{path: text}`, the whole registry), of the files in `only` (default: all)."""
    docs = {p: kb(t, p) for p, t in texts.items()}
    rows, _ = engine.read_all()
    ctx = Context.build(docs.values(), rows)
    return [o for p in (only or texts) for o in engine.sync_file(docs[p], ctx, rows)], list(docs.values())


def later_runs(engine, clock, texts):
    """`kb-finish` past its cap, then `kb-sync` and `kb-reconcile` until the retry budget is long spent."""
    for _ in range(5):
        clock.sleep(engine.cap_ms / 1000 + 1)
        engine.finish(once=True, docs=lambda: [kb(t, p) for p, t in texts.items()])
        clock.sleep(24 * 3600)
        _, docs = run(engine, texts)
        engine.reconcile(docs)


def settled(mirror, chat, *claims):
    """One searchable document per claim, mapped exactly once, and no `kb-mirror` document unmapped."""
    mapped = [i for s in mirror.sections.values() for i in [*s.get("documentIds", []),
                                                            *s.get("pendingDocumentIds", [])]]
    assert len(mapped) == len(set(mapped))
    assert {d["id"] for d in chat.current()} == set(mapped)
    assert sorted(d["text"] for d in chat.current()) == sorted(claims)


@pytest.mark.parametrize("how", ["sync", "over_budget"])
def test_an_edit_during_a_first_submission_keeps_the_embedded_pending_document(how):
    engine, mirror, chat, clock = make_engine()
    chat.hold_new = True
    sync(engine, mirror, ONE)
    chat.release_embeds()  # searchable, not yet mapped
    chat.hold_new = how == "over_budget"
    chat.outcome = None if how == "over_budget" else "embed_failed"
    low = watch_searchable(mirror, chat, OLD_HASH)
    sync(engine, mirror, EDITED)
    later_runs(engine, clock, {P: EDITED})
    assert low[0] == 1
    settled(mirror, chat, "Alpha body.")


def test_an_edit_during_a_first_submission_keeps_every_embedded_bullet():
    engine, mirror, chat, clock = make_engine()
    chat.hold_new = True
    sync(engine, mirror, facts(A=[X, Y, "- claim z"]))
    chat.held.discard(chat.current()[0]["id"])
    chat.held.discard(chat.current()[1]["id"])  # x and y embedded, z not
    chat.hold_new, chat.outcome = False, "embed_failed"
    low = watch_searchable(mirror, chat, claim_hash(X), claim_hash(Y))
    edited = facts(A=[X + " v2", Y, "- claim z"])
    sync(engine, mirror, edited)
    later_runs(engine, clock, {P: edited})
    assert low[0] == 2


def test_a_successful_edit_after_an_embedded_first_submission_leaves_one_document():
    engine, mirror, chat, _ = make_engine()
    chat.hold_new = True
    sync(engine, mirror, ONE)
    chat.release_embeds()
    chat.hold_new = False
    out, doc = sync(engine, mirror, EDITED)
    assert out["Alpha"].status == "synced"
    settled(mirror, chat, "Alpha body, edited.")
    assert "needsResplit" not in row(mirror, doc, "Alpha")


MOVES = {
    "renamed_heading": (facts(A=[X]), facts(B=[X])),
    "renamed_whole_heading": ("# T\n\n## A\n\n- claim x\n", "# T\n\n## B\n\n- claim x\n"),
    "bullet_to_a_later_section": (facts(A=[X, Y], B=["- b"]), facts(A=[Y], B=["- b", X])),
    "bullet_to_an_earlier_section": (facts(A=["- b"], B=[X, Y]), facts(A=["- b", X], B=[Y])),
    "bullet_to_a_new_section": (facts(A=[X, Y]), facts(A=[Y], B=[X])),
    "section_emptied": (facts(A=[X], B=["- b"]), facts(A=[], B=["- b", X])),
    "headings_exchange": (facts(A=[X], B=[Y]), facts(A=[Y], B=[X])),
    "whole_headings_exchange": ("# T\n\n## A\n\n- claim x\n\n## B\n\n- claim y\n",
                                "# T\n\n## A\n\n- claim y\n\n## B\n\n- claim x\n"),
}


def claims_of(text):
    return [c.text for s in kb(text).sections for c in s.claims]


@pytest.mark.parametrize("case", MOVES)
def test_a_moved_claim_keeps_its_document_and_is_never_reposted(case):
    before, after = MOVES[case]
    engine, mirror, chat, clock = make_engine()
    run(engine, {P: before})
    chat.outcome = "embed_failed"
    chat.calls.clear()
    low = watch_searchable(mirror, chat, claim_hash(X))
    outcomes, _ = run(engine, {P: after})
    assert not [o for o in outcomes if o.incomplete]
    assert chat.posts() == []
    later_runs(engine, clock, {P: after})
    assert low[0] == 1
    settled(mirror, chat, *claims_of(after))


@pytest.mark.parametrize("only", [[P], [Q], [P, Q], [Q, P]])
def test_a_claim_moved_between_two_files_keeps_its_document(only):
    after = {P: facts(A=[Y]), Q: facts(B=["- b", X])}
    engine, mirror, chat, clock = make_engine()
    run(engine, {P: facts(A=[X, Y]), Q: facts(B=["- b"])})
    chat.outcome = "embed_failed"
    low = watch_searchable(mirror, chat, claim_hash(X))
    outcomes, _ = run(engine, after, only)
    assert not [o for o in outcomes if o.incomplete]
    later_runs(engine, clock, after)
    assert low[0] == 1
    settled(mirror, chat, X, Y, "- b")


@pytest.mark.parametrize("case", MOVES)
@pytest.mark.parametrize("held", ["A", "B"])
def test_a_move_waits_while_another_actor_holds_either_section(case, held):
    before, after = MOVES[case]
    engine, mirror, chat, clock = make_engine()
    run(engine, {P: before})
    key = section_key(P, next(s for s in kb(before + after.replace("# T\n", "")).sections if s.heading == held))
    engine._acquire(key, P, held)
    chat.outcome = "embed_failed"
    low = watch_searchable(mirror, chat, claim_hash(X))
    run(engine, {P: after})
    run(engine, {P: after})
    assert low[0] == 1
    later_runs(engine, clock, {P: after})  # the other actor's lease has long expired
    assert low[0] == 1
    settled(mirror, chat, *claims_of(after))


@pytest.mark.parametrize("held", [False, True])
def test_kb_finish_never_deletes_a_document_another_section_has_not_taken_over(held):
    """A's submission is in flight when the claim leaves it for B."""
    engine, mirror, chat, clock = make_engine()
    run(engine, {P: facts(A=[X, Y], B=["- b"])})
    chat.hold_new = True
    run(engine, {P: facts(A=[Y, "- z"], B=["- b"])})  # x dropped, z in flight
    chat.release_embeds()
    chat.hold_new, chat.outcome = False, "embed_failed"
    after = facts(A=[Y, "- z"], B=["- b", X])
    b = section_key(P, kb(after).sections[1])
    if held:
        engine._acquire(b, P, "B")
    low = watch_searchable(mirror, chat, claim_hash(X))
    if held:
        run(engine, {P: after})
    engine.finish(once=True, docs=lambda: [kb(after)])
    assert low[0] == 1
    later_runs(engine, clock, {P: after})
    assert low[0] == 1
    settled(mirror, chat, X, Y, "- z", "- b")


@pytest.mark.parametrize("case", ["renamed_heading", "bullet_to_a_later_section", "headings_exchange"])
@pytest.mark.parametrize("statement", ["MOVE", "MARK", "SWAP"])
@pytest.mark.parametrize("how", ["crash", "lease_lost"])
def test_a_crash_or_a_lost_lease_during_a_move_loses_no_document(case, statement, how):
    before, after = MOVES[case]
    engine, mirror, chat, clock = make_engine()
    run(engine, {P: before})
    chat.outcome = "embed_failed"
    low = watch_searchable(mirror, chat, claim_hash(X))
    real, hit = mirror.query, []

    def faulty(cypher, params=None):
        if not hit and mirror.names[id(cypher)] == statement:
            hit.append(1)
            if how == "crash":
                raise RuntimeError("process died")
            mirror.steal(params["key"])
        return real(cypher, params)

    mirror.query = faulty
    run(engine, {P: after})
    later_runs(engine, clock, {P: after})
    assert low[0] == 1
    settled(mirror, chat, *claims_of(after))


@pytest.mark.parametrize("statement", ["HOLD", "MARK"])
def test_a_crash_while_keeping_a_pending_document_loses_none(statement):
    engine, mirror, chat, clock = make_engine()
    chat.hold_new = True
    sync(engine, mirror, ONE)
    chat.release_embeds()
    chat.hold_new, chat.outcome = False, "embed_failed"
    low = watch_searchable(mirror, chat, OLD_HASH)
    mirror.fail[statement] = RuntimeError("process died")
    sync(engine, mirror, EDITED)
    later_runs(engine, clock, {P: EDITED})
    assert low[0] == 1
    settled(mirror, chat, "Alpha body.")


def test_keeping_a_pending_retry_keeps_the_new_document_not_the_one_it_superseded():
    """A claim's retry is in flight (its POST retired the unsearchable first copy), has embedded, and another
    bullet is edited."""
    engine, mirror, chat, clock = make_engine()
    sync(engine, mirror, facts(A=[X, Y]))
    first = next(d for d in chat.current() if d["text"] == X)["id"]
    chat.failed.add(first)
    chat.held.add(first)  # not searchable: `kb-sync` retries it
    chat.hold_new = True
    sync(engine, mirror, facts(A=[X, Y]))
    chat.held.difference_update(d["id"] for d in chat.current())
    chat.hold_new, chat.outcome = False, "embed_failed"
    low = watch_searchable(mirror, chat, claim_hash(X))
    edited = facts(A=[X, Y + " v2"])
    sync(engine, mirror, edited)
    chat.outcome = None  # embeds work again: the swap that follows must remove the dead copy, not the live one
    later_runs(engine, clock, {P: edited})
    assert low[0] == 1
    assert chat.searchable(claim_hash(X)) == 1 and first not in chat.docs
    settled(mirror, chat, X, Y + " v2")


def test_nothing_searchable_to_move_leaves_no_record_for_an_unsynced_file():
    engine, mirror, chat, _ = make_engine()
    chat.hold_new = True
    run(engine, {P: facts(A=[X, Y]), Q: facts(B=["- b"])})
    run(engine, {P: facts(A=[Y]), Q: facts(B=["- b"], C=[X])}, [P])
    assert section_key(Q, kb(facts(C=[X]), Q).sections[0]) not in mirror.sections


def test_a_heading_renamed_during_its_first_submission_moves_the_embedded_pending_document():
    engine, mirror, chat, clock = make_engine()
    chat.hold_new = True
    run(engine, {P: facts(A=[X])})
    chat.release_embeds()
    chat.hold_new, chat.outcome = False, "embed_failed"
    low = watch_searchable(mirror, chat, claim_hash(X))
    run(engine, {P: facts(B=[X])})
    later_runs(engine, clock, {P: facts(B=[X])})
    assert low[0] == 1
    settled(mirror, chat, X)


@pytest.mark.parametrize("over_budget", [False, True])
def test_a_whole_section_holding_a_moved_document_is_not_flagged_coarse(over_budget):
    """`## B` takes over the claim of `## A` while it still maps its own old one: two documents for a moment,
    which neither swap may read as the several documents of a dropped split marker."""
    two = "# T\n\n## A\n\n{}\n\n## B\n\n{}\n"
    engine, mirror, chat, _ = make_engine()
    run(engine, {P: two.format("x", "y")})
    after = two.format("z", "x")
    if over_budget:
        engine._rehome(Context.build([kb(after)], engine.read_all()[0]))  # B maps `y` and the moved `x`
        chat.hold_new = True
        run(engine, {P: two.format("z", "w")})
        chat.release_embeds()
        engine.finish(once=True)
    else:
        run(engine, {P: after})
    assert not [s for s in mirror.sections.values() if s.get("needsResplit")]


# --- GAL-F0078 review: a waiting section says why and what ends the wait, and mirrors its other claims ---

N = "- new fact"


def facts_of(outcomes, heading):
    return next(o for o in outcomes if o.heading == heading)


def waiting(cause):
    """A claim `x` leaves A for B, which cannot take it over for `cause`; A also gains a new claim.
    Returns the engine and fakes, the files, and A's outcome of the run."""
    engine, mirror, chat, clock = make_engine()
    before = {P: facts(A=[X, Y], B=["- b"], C=["- dup"])}
    run(engine, before)
    target = ["- b", X]
    if cause == "internal_duplicate":
        target += ["- b"]
    elif cause == "cross_section_duplicate":
        target += ["- dup"]
    after = {P: facts(A=[Y, N], B=target, C=["- dup"])}
    if cause == "lease":
        engine._acquire(section_key(P, kb(after[P]).sections[1]), P, "B")
    if cause == "submission":  # B is in flight, and `kb-finish` is all that runs after the files change
        chat.hold_new = True
        run(engine, {P: facts(A=[X, Y], B=["- b", "- slow"], C=["- dup"])})
        run(engine, {P: facts(A=[Y, N], B=["- b", "- slow"], C=["- dup"])})
        chat.release_embeds()
        chat.hold_new = False
        target = ["- b", "- slow", X]
        after = {P: facts(A=[Y, N], B=target, C=["- dup"])}
        outcomes = engine.finish(once=True, docs=lambda: [kb(after[P])])
    else:
        outcomes, _ = run(engine, after)
    return engine, mirror, chat, clock, after, facts_of(outcomes, "A")


CAUSES = {
    "internal_duplicate": "§ B is refused (two claims of 'B' have the same text): fix that, then run `coordgraph kb-sync`",
    "cross_section_duplicate": "§ B is refused (claim text duplicates 'C' (claude/a/kb.md); falkor-chat would "
                               "supersede one with the other: dedupe in the file): fix that, then run `coordgraph kb-sync`",
    "lease": "another actor holds § B: run `coordgraph kb-sync` again in a minute",
    "submission": "run `coordgraph kb-sync`, a second time if it still waits",
}


@pytest.mark.parametrize("cause", CAUSES)
def test_a_waiting_section_names_the_cause_and_mirrors_its_other_claims(cause):
    engine, mirror, chat, _, _, outcome = waiting(cause)
    assert outcome.status == "pending" and outcome.remedy == "waits"
    assert outcome.detail.startswith("waits for § B (claude/a/kb.md) to take over a claim now under it")
    assert CAUSES[cause] in outcome.detail
    assert chat.searchable(claim_hash(N)) == 1 and chat.searchable(claim_hash(X)) == 1
    a = mirror.sections[section_key(P, kb(facts(A=[Y])).sections[0])]
    assert a["state"] == "synced" and "sectionHash" not in a and len(a["documentIds"]) == 3


@pytest.mark.parametrize("cause", CAUSES)
def test_doing_what_the_waiting_line_says_ends_the_wait(cause):
    engine, mirror, chat, clock, after, _ = waiting(cause)
    low = watch_searchable(mirror, chat, claim_hash(X))
    if cause.endswith("duplicate"):
        target = ["- b", X]
        after = {P: facts(A=[Y, N], B=target, C=["- dup"])}
    elif cause == "lease":
        clock.sleep(61)
    outcomes, _ = run(engine, after)
    if cause == "submission" and any(o.incomplete for o in outcomes):
        outcomes, _ = run(engine, after)
    assert not [o for o in outcomes if o.incomplete]
    assert low[0] == 1
    settled(mirror, chat, *claims_of(after[P]))


def test_a_removed_heading_that_waits_names_the_cause():
    engine, mirror, chat, _ = make_engine()
    run(engine, {P: facts(A=[X], B=["- b"])})
    outcomes, _ = run(engine, {P: facts(B=["- b", X, "- b"])})
    gone = facts_of(outcomes, "A")
    assert gone.status == "pending" and gone.remedy == "waits" and "§ B is refused" in gone.detail
    assert chat.searchable(claim_hash(X)) == 1


def test_a_section_blocked_by_a_leased_holder_says_to_run_kb_sync_again():
    engine, mirror, chat, _ = make_engine()
    run(engine, {P: facts(A=[X])})
    engine._acquire(section_key(P, kb(facts(A=[X])).sections[0]), P, "A")
    outcomes, _ = run(engine, {P: facts(B=[X])})
    b = facts_of(outcomes, "B")
    assert b.remedy == "waits" and "held by another actor: run `coordgraph kb-sync` again in a minute" in b.detail


def test_two_pending_sections_that_exchange_claims_are_both_finished_and_kb_sync_completes_them():
    engine, mirror, chat, _ = make_engine()
    run(engine, {P: facts(A=[X], B=[Y])})
    chat.hold_new = True
    run(engine, {P: facts(A=[X, "- z"], B=[Y, "- w"])})
    chat.release_embeds()
    chat.hold_new = False
    after = {P: facts(A=[Y, "- z"], B=[X, "- w"])}
    low = watch_searchable(mirror, chat, claim_hash(X), claim_hash(Y))
    outcomes = engine.finish(docs=lambda: [kb(after[P])])
    assert [(o.status, o.remedy) for o in outcomes] == [("pending", "waits")] * 2
    assert all("run `coordgraph kb-sync`" in o.detail for o in outcomes)
    assert not [s for s in mirror.sections.values() if s["state"] == "pending"]
    run(engine, after)
    assert low[0] == 2
    settled(mirror, chat, X, Y, "- z", "- w")


def test_a_kb_finish_give_up_keeps_a_searchable_pending_document_another_section_is_owed():
    engine, mirror, chat, clock = make_engine()
    run(engine, {P: facts(A=[Y], B=["- b"])})
    chat.hold_new = True
    run(engine, {P: facts(A=[Y, X, "- never"], B=["- b"])})
    chat.held.discard(next(d["id"] for d in chat.current() if d["text"] == X))
    after = facts(A=[Y, "- never"], B=["- b", X])
    engine._acquire(section_key(P, kb(after).sections[1]), P, "B")
    low = watch_searchable(mirror, chat, claim_hash(X))
    clock.sleep(engine.cap_ms / 1000 + 1)
    mirror.sections[section_key(P, kb(after).sections[1])]["leaseUntil"] = mirror.now + 60_000
    [a] = engine.finish(once=True, docs=lambda: [kb(after)])
    assert a.status == "failed" and low[0] == 1
    assert not [s for s in mirror.sections.values() if s.get("pendingDocumentIds")]


def test_a_section_emptied_of_its_pending_documents_is_not_left_pending():
    engine, mirror, chat, _ = make_engine()
    chat.hold_new = True
    run(engine, {P: facts(A=[X]), Q: facts(B=["- b"])})
    chat.release_embeds()
    chat.hold_new = False
    run(engine, {P: facts(A=[]), Q: facts(B=["- b", X])}, [Q])
    assert [s["state"] for s in mirror.sections.values()] == ["synced", "synced"]
    assert engine.finish(once=True) == []


def test_nothing_moves_into_a_section_with_a_submission_in_flight():
    """Its own `finish` would delete the moved document as one its submission does not keep."""
    engine, mirror, chat, _ = make_engine()
    run(engine, {P: facts(A=[X, Y], B=["- b"])})
    chat.hold_new = True
    run(engine, {P: facts(A=[X, Y], B=["- b", "- z"])})
    chat.release_embeds()
    after = facts(A=[Y], B=["- b", "- z", X])
    low = watch_searchable(mirror, chat, claim_hash(X))
    engine.finish(once=True, docs=lambda: [kb(after)])
    assert low[0] == 1


def test_a_pending_document_of_a_claim_no_file_holds_is_deleted_on_re_edit():
    engine, mirror, chat, _ = make_engine()
    run(engine, {P: facts(A=[X])})
    chat.hold_new = True
    run(engine, {P: facts(A=[X, "- z"])})
    chat.release_embeds()
    chat.hold_new, chat.outcome = False, "embed_failed"
    run(engine, {P: facts(A=[X, "- w"])})
    settled(mirror, chat, X)


def test_reconcile_alone_moves_the_document_of_a_renamed_heading():
    engine, mirror, chat, _ = make_engine()
    run(engine, {P: facts(A=[X])})
    chat.calls.clear()
    engine.reconcile([kb(facts(B=[X]))])
    b = mirror.sections[section_key(P, kb(facts(B=[X])).sections[0])]
    assert b["documentIds"] == [chat.current()[0]["id"]] and chat.posts() == []


def test_a_superseded_document_is_not_moved_the_claim_is_posted_again():
    engine, mirror, chat, _ = make_engine()
    run(engine, {P: facts(A=[X])})
    chat.current()[0]["current"] = False  # retired behind the mapping's back: search returns nothing
    run(engine, {P: facts(B=[X])})
    assert chat.searchable(claim_hash(X)) == 1
