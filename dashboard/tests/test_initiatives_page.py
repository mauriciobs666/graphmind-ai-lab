"""Page 2, the view (plan `docs/plans/dashboard4.md` 2.6 and 5.2 item 8, unit U6; requirements
`docs/requirements/dashboard-initiatives.md` FR-1..FR-10, AC-1..AC-8 as far as the page shows them).

Headless Chromium through the harness of `test_web_page.py`. The expected orders, counts and
sentences are computed here, in Python, from the planted rows: nothing is read back from the page's
own logic.
"""

# ruff: noqa: E501, F811

from __future__ import annotations

import copy
import itertools
import json
import re
import time
from datetime import UTC, datetime, timedelta

import pytest
from test_router import KEY, STRAY_WIDE, _controls, _fresh, _viewport  # noqa: F401
from test_web_page import (  # noqa: F401  (fixtures are used by name)
    CHROMA_MAX,
    CONTRAST_JS,
    MIN_NON_TEXT,
    MIN_TEXT,
    WEB,
    _contrast,
    _count,
    _expect_contrast,
    _load,
    _oklab_chroma,
    _reload_data,
    _shared,
    needs_chrome,
    rig,
)

NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)
STAGES = ["Requirements", "Design", "Building", "Testing", "Delivered", "Archived"]
OPEN_ROWS = "#init-body > ul.efforts > li.effort"
FOLDED_ROWS = "#init-body details[data-key='init:section'] li.effort"
ALL_ROWS = "#init-body li.effort"
HIDDEN = "document.getElementById('init-hidden')"

# ---------------------------------------------------------------------------- planted data


def E(i, *, stage="Design", age=None, by=None, waiting=(), component="alpha", progress=None, changed=None, docs=(), more=0, title=None):
    """One planted row; every derived field (state, stale, flagged, ageDays) follows the model's rules."""
    state = {"Delivered": "delivered", "Archived": "archived"}.get(stage, "open")
    if changed is None and age is not None:
        changed = (NOW - timedelta(days=age)).strftime("%Y-%m-%dT%H:%M:%SZ")
    days = None
    if changed is not None:
        days = max(0, int((NOW - datetime.strptime(changed, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)).total_seconds() // 86400))
    stale = state == "open" and days is not None and days >= 14
    blocked = None if by is None else {"by": list(by)}
    flagged = state == "open" and bool((by) or waiting or stale)
    return {
        "id": f"GAL-F{i:04d}", "title": title or f"Effort {i}", "slug": None, "component": component, "state": state,
        "stage": stage, "progress": progress, "blocked": blocked, "waiting": list(waiting), "changed": changed,
        "ageDays": days, "stale": stale, "flagged": flagged, "docs": list(docs), "docsMore": more,
    }


def section(rows, *, notices=(), findings=(), state="ok"):
    return {
        "state": state, "notices": list(notices), "findings": list(findings), "staleDays": 14,
        "coverage": {
            "total": len(rows), "stage": sum(r["stage"] is not None for r in rows),
            "progress": sum(r["progress"] is not None for r in rows), "blocked": sum(r["blocked"] is not None for r in rows),
            "changed": sum(r["changed"] is not None for r in rows),
        },
        "rows": list(rows),
    }


def snapshot(rows=None, base="clear", **kw):
    snap = copy.deepcopy(_load(base))
    snap["initiatives"] = section(rows or [], **kw)
    return snap


def show(rig, rows, prefs=None, hash_="#initiatives", **kw):
    server, b = rig
    snap = snapshot(rows, **kw)
    store = None if prefs is None else json.dumps({"v": 1, **prefs})
    _fresh(rig, snap, hash_, store=store)
    assert b.wait("document.querySelector('#init-body').children.length > 0"), "page 2 never rendered"
    return server, b, snap


def ids(b, sel):
    return b.js(f"[...document.querySelectorAll({json.dumps(sel)})].map(e => e.dataset.id)")


def hidden_text(b):
    return b.js(f"{HIDDEN}.hidden ? null : {HIDDEN}.textContent")


def choose(b, ctl, value):
    if ctl == "init-attention":
        b.js(f"(() => {{ const c = document.getElementById('init-attention'); c.checked = {json.dumps(bool(value))}; c.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
    else:
        b.js(f"(() => {{ const s = document.getElementById({json.dumps(ctl)}); s.value = {json.dumps(value)}; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
    time.sleep(0.15)


# ---------------------------------------------------------------------------- independent oracle (Python)

DEFAULT = {"sort": "default", "stage": "default", "component": "", "attention": False}


def default_order(rows):
    out = sorted(rows, key=lambda r: r["id"])
    out.sort(key=lambda r: r["changed"] or "", reverse=True)  # undated sorts last
    out.sort(key=lambda r: not r["flagged"])
    return out


def explicit_order(rows, sort):
    out = default_order(rows)
    if sort == "stage":
        out.sort(key=lambda r: STAGES.index(r["stage"]) if r["stage"] else len(STAGES))
    elif sort == "component":
        out.sort(key=lambda r: r["component"])
    elif sort == "changed":  # newest first, undated last; a stable sort keeps the default order inside a tie
        out.sort(key=lambda r: r["changed"] or "", reverse=True)
    return out


def wants(rows, p):
    p = {**DEFAULT, **p}

    def passes_others(r):  # the component and attention filters alone
        if p["component"] and r["component"] != p["component"]:
            return False
        return not p["attention"] or bool((r["blocked"] and r["blocked"]["by"]) or r["waiting"])

    # no stage is counted (and hinted at) only when "Stage: Everything" would show it
    n = [r for r in rows if p["stage"] == "default" and r["stage"] is None and passes_others(r)]
    rest = [r for r in rows if r not in n]

    def ok(r):
        if p["stage"] == "none" and r["stage"] is not None:
            return False
        if p["stage"] in STAGES and r["stage"] != p["stage"]:
            return False
        if p["component"] and r["component"] != p["component"]:
            return False
        return not p["attention"] or bool((r["blocked"] and r["blocked"]["by"]) or r["waiting"])

    shown = [r for r in rest if ok(r)]
    ordered = explicit_order(shown, p["sort"])
    return {
        "open": [r["id"] for r in ordered if r["state"] == "open"],
        "folded": [r["id"] for r in ordered if r["state"] != "open"],
        "N": len(n), "K": sum(r["flagged"] for r in n), "M": len(rest) - len(shown),
    }


def sentence(w):
    parts = []
    if w["N"]:
        parts.append(f"{w['N']} {'effort' if w['N'] == 1 else 'efforts'} with no recorded stage hidden" + (f" ({w['K']} flagged)" if w["K"] else "") + ".")
    if w["M"]:
        parts.append(f"{w['M']} more hidden by your filter." if w["N"] else f"{w['M']} {'effort' if w['M'] == 1 else 'efforts'} hidden by your filter.")
    if w["N"]:
        parts.append("Show them with Stage: Everything.")
    return " ".join(parts) or None


# a registry with every stage, flags, ties, undated and unstaged efforts, two components
MIX = [
    E(1, stage="Requirements", age=1, component="alpha"),
    E(2, stage="Design", age=3, component="beta"),
    E(3, stage="Building", age=0, by=["GAL-F0002:U1"], component="alpha", progress={"done": 2, "inFlight": 1, "notStarted": 3, "other": 0}),
    E(4, stage="Testing", age=20, component="gamma"),
    E(5, stage="Delivered", age=81, component="beta"),
    E(6, stage="Archived", age=111, component="alpha"),
    E(7, stage="Design", component="gamma"),  # undated
    E(8, stage="Building", age=1, by=[], component="beta", progress={"done": 0, "inFlight": 0, "notStarted": 0, "other": 0}),
    E(9, stage=None, component="alpha"),
    E(10, stage=None, age=2, waiting=["Which one?"], component="beta"),  # flagged, no stage
    E(11, stage=None, component="gamma"),
    E(12, stage="Design", age=3, component="beta"),  # ties with 2 on flag and date: id order
    E(13, stage="Delivered", age=40, component="gamma"),
    E(14, stage="Design", age=5, waiting=["Review?"], component="alpha"),
]

# ---------------------------------------------------------------------------- FR-9, AC-8, FR-1: order and sections


@needs_chrome
def test_default_order_is_flagged_then_newest_then_undated_with_ties_by_id_and_sections_split(rig):
    _, b, _ = show(rig, MIX)
    w = wants(MIX, {})
    assert ids(b, OPEN_ROWS) == w["open"]
    assert ids(b, FOLDED_ROWS) == w["folded"]
    # the literal expectation, written by hand: flagged (F3 today, F10 hidden, F14 5d, F4 20d), then 2 and 12 tie on date
    assert w["open"] == ["GAL-F0003", "GAL-F0014", "GAL-F0004", "GAL-F0001", "GAL-F0008", "GAL-F0002", "GAL-F0012", "GAL-F0007"]
    assert w["folded"] == ["GAL-F0013", "GAL-F0005", "GAL-F0006"]


@needs_chrome
@pytest.mark.parametrize("sort", ["stage", "component", "changed"])
def test_an_explicit_sort_applies_inside_the_open_and_the_folded_section(rig, sort):
    _, b, _ = show(rig, MIX, {"sort": sort})
    w = wants(MIX, {"sort": sort})
    assert ids(b, OPEN_ROWS) == w["open"] and ids(b, FOLDED_ROWS) == w["folded"]
    # no row crosses the section line, whatever the sort
    assert set(ids(b, OPEN_ROWS)) == {r["id"] for r in MIX if r["state"] == "open" and r["stage"]}
    assert set(ids(b, FOLDED_ROWS)) == {r["id"] for r in MIX if r["state"] != "open"}


@needs_chrome
def test_the_sort_is_stage_pipeline_order_with_unstaged_last_when_they_are_shown(rig):
    _, b, _ = show(rig, MIX, {"sort": "stage", "stage": "all"})
    stages = b.js("[...document.querySelectorAll('#init-body > ul.efforts > li.effort')].map(l => l.querySelector('dl').children[5].textContent)")
    assert ids(b, OPEN_ROWS) == wants(MIX, {"sort": "stage", "stage": "all"})["open"]
    assert stages == ["Requirements"] + ["Design"] * 4 + ["Building"] * 2 + ["Testing"] + ["not recorded"] * 3


@needs_chrome
def test_the_same_date_and_flag_keep_id_order_in_every_sort(rig):
    rows = [E(i, stage="Design", changed="2026-12-10T00:00:00Z", component="same") for i in (7, 3, 11, 5)]
    for sort in ("default", "stage", "component", "changed"):
        _, b, _ = show(rig, rows, {"sort": sort})
        assert ids(b, OPEN_ROWS) == ["GAL-F0003", "GAL-F0005", "GAL-F0007", "GAL-F0011"], sort


@needs_chrome
def test_an_undated_effort_sorts_last_and_is_never_stale(rig):
    rows = [E(1, age=None), E(2, age=30), E(3, age=5)]
    _, b, _ = show(rig, rows, {"sort": "changed"})
    assert ids(b, OPEN_ROWS) == ["GAL-F0003", "GAL-F0002", "GAL-F0001"]
    assert _count(b, "li.effort[data-id='GAL-F0001'][data-flagged]") == 0  # undated: not flagged, not stale


# ---------------------------------------------------------------------------- FR-5, FR-10, AC-1, AC-5: filters and the hidden count

COMBOS = list(itertools.product(["default", "all", "none", "Design", "Delivered"], ["", "alpha", "beta"], [False, True]))


@needs_chrome
@pytest.mark.parametrize("stage,component,attention", COMBOS)
def test_every_filter_combination_shows_what_the_oracle_says_and_the_counts_add_up(rig, stage, component, attention):
    p = {"stage": stage, "component": component, "attention": attention}
    _, b, _ = show(rig, MIX, p)
    w = wants(MIX, p)
    assert ids(b, OPEN_ROWS) == w["open"] and ids(b, FOLDED_ROWS) == w["folded"]
    assert hidden_text(b) == sentence(w)
    shown = len(w["open"]) + len(w["folded"])
    assert shown + w["N"] + w["M"] == len(MIX)  # the invariant: shown (the section included) + N + M = registered
    assert _controls(b) == {"sort": "default", "stage": stage, "component": component, "attention": attention}


ALL_COMBOS_JS = """((sorts, stages, comps) => {
  const out = [];
  const set = (id, v) => { const s = document.getElementById(id); s.value = v; s.dispatchEvent(new Event('change', {bubbles: true})); };
  const att = document.getElementById('init-attention');
  for (const so of sorts) for (const st of stages) for (const c of comps) for (const a of [false, true]) {
    set('init-sort', so); set('init-stage', st); set('init-component', c);
    att.checked = a; att.dispatchEvent(new Event('change', {bubbles: true}));
    const h = document.getElementById('init-hidden');
    const ids = (q) => [...document.querySelectorAll(q)].map((e) => e.dataset.id);
    out.push({k: [so, st, c, a], open: ids(%s), folded: ids(%s), hidden: h.hidden ? null : h.textContent});
  }
  return out;
})(%s, %s, %s)"""


@needs_chrome
@pytest.mark.parametrize("which", ["fixture", "mix"])
def test_every_sort_stage_component_attention_combination_matches_the_python_oracle(rig, which):
    """All combinations on one page load: order, sections, the hidden sentence and shown + N + M = total."""
    rows = _load("initiatives")["initiatives"]["rows"] if which == "fixture" else MIX
    _, b, _ = show(rig, rows)
    sorts = ["default", "stage", "component", "changed"]
    stages = ["default", "all", "none", *STAGES]
    comps = ["", *sorted({r["component"] for r in rows})]
    got = b.js(ALL_COMBOS_JS % (json.dumps(OPEN_ROWS), json.dumps(FOLDED_ROWS), json.dumps(sorts), json.dumps(stages), json.dumps(comps)))
    assert len(got) == len(sorts) * len(stages) * len(comps) * 2
    mismatches = []
    for g in got:
        so, st, c, a = g["k"]
        w = wants(rows, {"sort": so, "stage": st, "component": c, "attention": a})
        assert len(w["open"]) + len(w["folded"]) + w["N"] + w["M"] == len(rows)
        if (g["open"], g["folded"], g["hidden"]) != (w["open"], w["folded"], sentence(w)):
            mismatches.append(g["k"])
    assert mismatches == []


@needs_chrome
def test_an_unstaged_effort_is_counted_as_hidden_by_stage_only_if_everything_would_show_it(rig):
    rows = [
        E(1, stage="Design", age=1, component="alpha"),
        E(2, stage=None, age=2, component="alpha", waiting=["Which one?"]),
        E(3, stage=None, age=3, component="beta", waiting=["Other?"]),
        E(4, stage=None, component="alpha"),
    ]
    _, b, _ = show(rig, rows, {"component": "alpha"})
    hint = "Show them with Stage: Everything."
    assert hidden_text(b) == f"2 efforts with no recorded stage hidden (1 flagged). 1 more hidden by your filter. {hint}"
    choose(b, "init-stage", "all")  # Everything shows exactly the two the line counted, plus the one shown already
    assert sorted(ids(b, ALL_ROWS)) == ["GAL-F0001", "GAL-F0002", "GAL-F0004"]
    assert hidden_text(b) == "1 effort hidden by your filter."
    choose(b, "init-stage", "default")
    choose(b, "init-attention", True)  # of the alpha efforts only F2 needs the owner
    assert hidden_text(b) == f"1 effort with no recorded stage hidden (1 flagged). 3 more hidden by your filter. {hint}"
    choose(b, "init-component", "")
    assert hidden_text(b) == f"2 efforts with no recorded stage hidden (2 flagged). 2 more hidden by your filter. {hint}"


@needs_chrome
def test_the_default_hides_unstaged_efforts_with_the_flagged_count_and_everything_shows_them_again(rig):
    _, b, _ = show(rig, MIX)
    assert hidden_text(b) == "3 efforts with no recorded stage hidden (1 flagged). Show them with Stage: Everything."
    assert not set(ids(b, ALL_ROWS)) & {"GAL-F0009", "GAL-F0010", "GAL-F0011"}
    choose(b, "init-stage", "all")
    assert hidden_text(b) is None  # AC-1: the line goes away
    assert {"GAL-F0009", "GAL-F0010", "GAL-F0011"} <= set(ids(b, ALL_ROWS))
    choose(b, "init-stage", "none")  # the no-stage line goes; the other efforts are hidden by this very filter
    assert hidden_text(b) == "11 efforts hidden by your filter." and set(ids(b, ALL_ROWS)) == {"GAL-F0009", "GAL-F0010", "GAL-F0011"}
    choose(b, "init-stage", "default")
    assert hidden_text(b).startswith("3 efforts with no recorded stage hidden")


@needs_chrome
def test_one_unstaged_effort_reads_in_the_singular_and_no_hidden_effort_means_no_line(rig):
    rows = [E(1, stage="Design", age=1), E(2, stage=None)]
    _, b, _ = show(rig, rows)
    assert hidden_text(b) == "1 effort with no recorded stage hidden. Show them with Stage: Everything."
    _, b, _ = show(rig, [E(1, stage="Design", age=1)])
    assert hidden_text(b) is None


@needs_chrome
def test_the_attention_filter_is_blocked_or_waiting_not_stale_and_not_an_empty_blocked_list(rig):
    rows = [
        E(1, age=30),  # stale only
        E(2, age=1, by=["x"]),  # blocked
        E(3, age=1, by=[]),  # blocked recorded, nothing unmet
        E(4, age=1, waiting=["q"]),
        E(5, age=1),
        E(6, stage="Delivered", age=50, waiting=["old question"]),  # a delivered effort with a waiting line still matches the filter
    ]
    _, b, _ = show(rig, rows, {"attention": True})
    assert ids(b, OPEN_ROWS) == ["GAL-F0002", "GAL-F0004"] and ids(b, FOLDED_ROWS) == ["GAL-F0006"]
    assert hidden_text(b) == "3 efforts hidden by your filter."


@needs_chrome
def test_a_component_named_all_or_with_odd_characters_is_a_normal_choice(rig):
    rows = [E(1, component="all"), E(2, component="a b"), E(3, component="é/ü")]
    _, b, _ = show(rig, rows, {"component": "all"})
    assert ids(b, OPEN_ROWS) == ["GAL-F0001"] and hidden_text(b) == "2 efforts hidden by your filter."
    choose(b, "init-component", "")
    assert len(ids(b, OPEN_ROWS)) == 3 and hidden_text(b) is None


@needs_chrome
def test_a_stored_choice_filters_on_load_and_a_tampered_one_is_the_default_view(rig):
    _, b, _ = show(rig, MIX, {"stage": "Design", "component": "beta", "attention": False})
    assert ids(b, ALL_ROWS) == wants(MIX, {"stage": "Design", "component": "beta"})["open"]
    server, b = rig
    _fresh(rig, snapshot(MIX), "#initiatives", store=json.dumps({"v": 1, "stage": "nope", "component": "<b>x</b>", "sort": 7}))
    assert b.wait("document.querySelectorAll('#init-body li.effort').length > 0")
    assert ids(b, OPEN_ROWS) == wants(MIX, {})["open"] and hidden_text(b) == sentence(wants(MIX, {}))


@needs_chrome
def test_a_control_change_changes_only_the_view_and_makes_no_request(rig):
    server, b, snap = show(rig, MIX)
    time.sleep(0.5)
    mark = len(server.requests)
    for ctl, value in (("init-sort", "stage"), ("init-stage", "all"), ("init-component", "beta"), ("init-attention", True), ("init-attention", False), ("init-stage", "default")):
        choose(b, ctl, value)
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    time.sleep(0.4)
    assert server.requests[mark:] == []
    assert b.js("JSON.stringify(document.querySelectorAll('li.effort').length > 0)") == "true"


# ---------------------------------------------------------------------------- FR-4, AC-4: markers


@needs_chrome
def test_a_marker_sits_only_on_flagged_open_efforts_with_text_and_reason(rig):
    rows = [
        E(1, age=14),  # exactly at the line: stale
        E(2, age=13),  # one day short
        E(3, age=1, by=["u"]),
        E(4, age=1, waiting=["q"]),
        E(5, age=20, by=["u"], waiting=["q"]),
        E(6, stage="Delivered", age=30),
        E(7, stage="Archived", age=30),
        E(8, age=1),
        E(9, age=20, by=[]),  # a recorded, empty `Needs`: stale only, never "Blocked"
    ]
    _, b, _ = show(rig, rows)
    flagged = {r["id"] for r in rows if r["flagged"]}
    assert flagged == {"GAL-F0001", "GAL-F0003", "GAL-F0004", "GAL-F0005", "GAL-F0009"}
    assert set(b.js("[...document.querySelectorAll('li.effort[data-flagged]')].map(l => l.dataset.id)")) == flagged
    reasons = b.js("Object.fromEntries([...document.querySelectorAll('li.effort')].map(l => [l.dataset.id, l.querySelector('summary .reason') ? l.querySelector('summary .reason').textContent : null]))")
    assert reasons == {
        "GAL-F0001": "Stale: 14 days", "GAL-F0002": None, "GAL-F0003": "Blocked", "GAL-F0004": "Waiting on you",
        "GAL-F0005": "Blocked \u00b7 Waiting on you \u00b7 Stale: 20 days", "GAL-F0006": None, "GAL-F0007": None, "GAL-F0008": None,
        "GAL-F0009": "Stale: 20 days",
    }
    labels = b.js("[...document.querySelectorAll('li.effort')].map(l => [l.dataset.id, l.querySelector('summary .tier') ? l.querySelector('summary .tier').textContent : null])")
    assert {i for i, t in labels if t} == flagged and all(t == "\u25cb Routine" for _, t in labels if t)


# ---------------------------------------------------------------------------- FR-2, AC-2: not recorded, coverage


@needs_chrome
def test_a_missing_fact_reads_not_recorded_in_its_slot_and_a_recorded_zero_reads_zero(rig):
    rows = [
        E(1, stage=None),
        E(2, stage="Design", progress={"done": 0, "inFlight": 0, "notStarted": 0, "other": 0}, by=[], age=0),
    ]
    _, b, _ = show(rig, rows, {"stage": "all"})
    sec = b.js("Object.fromEntries([...document.querySelectorAll('li.effort')].map(l => [l.dataset.id, l.querySelector('summary .secondary').textContent]))")
    assert sec["GAL-F0001"] == "Stage: not recorded \u00b7 Progress: not recorded \u00b7 Blocked by: not recorded \u00b7 Changed: not recorded"
    assert sec["GAL-F0002"] == "Stage: Design \u00b7 Progress: 0 done, 0 in flight, 0 not started \u00b7 Blocked by: nothing unmet \u00b7 Changed: 2026-12-21 (today)"
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    dd = b.js("Object.fromEntries([...document.querySelectorAll('li.effort[data-id=\"GAL-F0001\"] dl')].flatMap(dl => [...dl.children].filter(e => e.tagName === 'DT').map(dt => [dt.textContent, dt.nextElementSibling.textContent])))")
    assert dd["stage"] == dd["progress"] == dd["blocked by"] == dd["changed"] == dd["documents"] == "not recorded"
    assert dd["waiting on you"] == "nothing"
    # never blank: every lead, secondary and value cell carries text
    assert b.js("[...document.querySelectorAll('li.effort summary span, li.effort dd')].every(e => e.textContent.trim() !== '')")


@needs_chrome
def test_the_coverage_line_counts_every_registered_effort_not_only_the_shown_ones(rig):
    _, b, _ = show(rig, MIX)
    total = len(MIX)
    exp = [
        sum(r["stage"] is not None for r in MIX), sum(r["progress"] is not None for r in MIX),
        sum(r["blocked"] is not None for r in MIX), sum(r["changed"] is not None for r in MIX),
    ]
    line = b.js("document.querySelector('details[data-key=\"init:coverage\"] > summary').textContent")
    assert line == f"Recorded: stage {exp[0]} of {total}, progress {exp[1]} of {total}, what blocks it {exp[2]} of {total}, last change {exp[3]} of {total}"
    choose(b, "init-component", "beta")  # a filter does not change it
    assert b.js("document.querySelector('details[data-key=\"init:coverage\"] > summary').textContent") == line
    b.js("document.querySelector('details[data-key=\"init:coverage\"]').open = true")
    assert len(_count_texts(b, "#init-body .coverage")) == 4


def _count_texts(b, sel):
    return b.js(f"[...document.querySelectorAll({json.dumps(sel)})].map(e => e.textContent)")


@needs_chrome
def test_each_coverage_figure_is_its_own_count(rig):
    prog = {"done": 1, "inFlight": 0, "notStarted": 0, "other": 0}
    rows = [
        E(1, stage="Design", age=1, progress=prog, by=["x"]),
        E(2, stage="Building", age=2, progress=prog, by=[]),
        E(3, stage="Testing", age=3, progress=prog),
        E(4, stage="Requirements", age=4),
        E(5, stage="Delivered"),
        E(6, stage=None),
    ]
    _, b, _ = show(rig, rows)
    assert b.js("document.querySelector('details[data-key=\"init:coverage\"] > summary').textContent") == "Recorded: stage 5 of 6, progress 3 of 6, what blocks it 2 of 6, last change 4 of 6"
    b.js("document.querySelector('details[data-key=\"init:coverage\"]').open = true")
    assert _count_texts(b, "#init-body .coverage")[:4] == [
        "1 of 6 efforts have no recorded stage", "3 have no progress recorded (no coordination ledger)",
        "4 have no dependency recorded, so what blocks them is not recorded", "2 have no known change date",
    ]


@needs_chrome
def test_documents_list_whole_paths_then_the_count_of_the_rest(rig):
    rows = [E(1, age=1, docs=["docs/plans/a.md", "docs/plans/b.md"], more=7), E(2, age=2, docs=["docs/plans/c.md"])]
    _, b, _ = show(rig, rows)
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    dd = b.js("Object.fromEntries([...document.querySelectorAll('li.effort')].map(l => [l.dataset.id, [...l.querySelectorAll('dt')].find(t => t.textContent === 'documents').nextElementSibling.textContent]))")
    assert dd == {"GAL-F0001": "docs/plans/a.md\ndocs/plans/b.md\nand 7 more", "GAL-F0002": "docs/plans/c.md"}


@needs_chrome
def test_a_progress_with_other_efforts_says_so_and_a_long_title_is_clipped_in_the_lead_only(rig):
    long = "T" * 99 + "Z"  # 100 characters
    rows = [
        E(1, age=1, progress={"done": 19, "inFlight": 6, "notStarted": 0, "other": 1}),
        E(2, age=2, title=long, progress={"done": 1, "inFlight": 0, "notStarted": 0, "other": 0}),
    ]
    _, b, _ = show(rig, rows)
    sec = b.js("Object.fromEntries([...document.querySelectorAll('li.effort')].map(l => [l.dataset.id, l.querySelector('summary .secondary').textContent]))")
    assert "Progress: 19 done, 6 in flight, 0 not started, 1 other" in sec["GAL-F0001"]
    assert "other" not in sec["GAL-F0002"]  # nothing unexplained is added when `other` is 0
    dd = "(l, name) => [...l.querySelectorAll('dt')].find(t => t.textContent === name)"
    prog = b.js(f"({dd})(document.querySelector('li.effort[data-id=\"GAL-F0001\"]'), 'progress').nextElementSibling.textContent")
    assert prog == "19 done, 6 in flight, 0 not started, 1 other"
    lead = b.js("document.querySelector('li.effort[data-id=\"GAL-F0002\"] summary .lead').textContent")
    assert lead == "T" * 79 + "\u2026" and len(lead) == 80
    full = b.js(f"({dd})(document.querySelector('li.effort[data-id=\"GAL-F0002\"]'), 'title').nextElementSibling.textContent")
    assert full == long
    short = b.js(f"!!({dd})(document.querySelector('li.effort[data-id=\"GAL-F0001\"]'), 'title')")
    assert short is False  # a title that fits has no separate title row


@needs_chrome
def test_the_folded_section_counts_its_efforts_is_collapsed_and_never_opened_by_the_page(rig):
    _, b, _ = show(rig, MIX)
    assert b.js("document.querySelector('details[data-key=\"init:section\"] > summary').textContent") == "Delivered and archived (3)"
    assert b.js("document.querySelector('details[data-key=\"init:section\"]').open") is False
    for _ in range(3):
        _reload_data(b)
        time.sleep(0.3)
    assert b.js("document.querySelector('details[data-key=\"init:section\"]').open") is False
    # delivered and archived efforts of the server's own count: the section holds exactly them
    assert _count(b, FOLDED_ROWS) == sum(r["state"] != "open" for r in MIX)


# ---------------------------------------------------------------------------- states: empty, unreadable, stale


@needs_chrome
def test_no_registered_features_is_said_and_a_stale_snapshot_does_not_claim_it(rig):
    _, b, _ = show(rig, [])
    assert b.js("document.getElementById('init-body').textContent") == "No registered features"
    server, b = rig
    snap = snapshot([])
    snap["stale"], snap["ageS"] = True, 74.0
    _fresh(rig, snap, "#initiatives")
    assert b.wait("document.getElementById('init-body').textContent === 'Status not current'")
    assert b.js("!document.getElementById('banner').hidden")


@needs_chrome
def test_a_filter_that_hides_everything_says_so_beside_the_count(rig):
    _, b, _ = show(rig, [E(1, component="a")], {"component": "a", "attention": True})
    assert b.js("document.getElementById('init-body').textContent").endswith("No efforts match the filters")
    assert hidden_text(b) == "1 effort hidden by your filter."


@needs_chrome
def test_an_unreadable_section_shows_the_problem_with_guidance_and_no_empty_list(rig):
    server, b = rig
    _fresh(rig, "initiatives_unreadable", "#initiatives")
    assert b.wait("document.querySelectorAll('#init-body li.notice').length === 1")
    assert "Cannot read initiatives" in b.js("document.querySelector('#init-body li.notice summary').textContent")
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    assert _count(b, "#init-body li.notice .guidance") == 1 and _count(b, "#init-body .guidance.fallback") == 0
    assert _count(b, "li.effort, #init-body .coverage, #init-body h3") == 0
    assert hidden_text(b) is None
    assert "No registered features" not in b.js("document.getElementById('init-body').textContent")


@needs_chrome
def test_the_real_fixture_shows_copied_drift_and_a_git_notice_with_their_guidance(rig):
    server, b = rig
    _fresh(rig, "initiatives", "#initiatives")
    assert b.wait("document.querySelectorAll('#init-body li.effort').length > 0")
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    assert _count(b, "#init-body li.finding[data-kind='graph-drift']") == 2  # the waiting and the execution copy: both are page 2's problems
    assert _count(b, "#init-body li.notice") == 1
    assert _count(b, "#init-body .guidance:not(.fallback)") == 3 and _count(b, "#init-body .guidance.fallback") == 0
    assert ids(b, OPEN_ROWS) == ["GAL-F0003", "GAL-F0004", "GAL-F0001", "GAL-F0008", "GAL-F0002", "GAL-F0007"]
    assert ids(b, FOLDED_ROWS) == ["GAL-F0005", "GAL-F0006"]
    assert hidden_text(b) == "3 efforts with no recorded stage hidden. Show them with Stage: Everything."
    assert b.console_problems() == []


# ---------------------------------------------------------------------------- polls: redraw, focus, open state


@needs_chrome
def test_a_row_that_changes_between_two_polls_redraws_and_unchanged_data_keeps_the_dom(rig):
    server, b, _ = show(rig, MIX)
    b.js("window.__li = document.querySelector('li.effort')")
    _reload_data(b)
    time.sleep(0.5)
    assert b.js("window.__li === document.querySelector('li.effort')")  # identical content: the DOM is untouched
    rows = copy.deepcopy(MIX)
    rows[2]["title"] = "Retitled by a poll"
    server.mode = snapshot(rows)
    _reload_data(b)
    assert b.wait("[...document.querySelectorAll('li.effort')].some(l => l.textContent.includes('Retitled by a poll'))")


@needs_chrome
def test_focus_and_open_state_survive_three_polls_of_changing_data(rig):
    server, b, _ = show(rig, MIX)
    row_sum = "li.effort[data-id='GAL-F0004'] > details > summary"
    b.js(f"document.querySelector({json.dumps(row_sum)}).focus()")
    b.key("Enter", "Enter", "\r")
    assert b.js(f"document.querySelector({json.dumps(row_sum)}).parentElement.open")
    sec = "details[data-key='init:section'] > summary"
    b.js(f"document.querySelector({json.dumps(sec)}).focus()")
    b.key("Enter", "Enter", "\r")
    folded_row = "li.effort[data-id='GAL-F0005'] > details > summary"
    b.js(f"document.querySelector({json.dumps(folded_row)}).click()")
    b.js(f"document.querySelector({json.dumps(row_sum)}).focus()")
    for n in range(3):
        rows = copy.deepcopy(MIX)
        rows[0]["title"] = f"changed {n}"
        server.mode = snapshot(rows)
        _reload_data(b)
        assert b.wait(f"document.querySelector('li.effort[data-id=\"GAL-F0001\"]').textContent.includes('changed {n}')")
    assert b.js(f"document.activeElement === document.querySelector({json.dumps(row_sum)})")
    assert b.js(f"document.querySelector({json.dumps(row_sum)}).parentElement.open")
    assert b.js(f"document.querySelector({json.dumps(sec)}).parentElement.open")
    assert b.js(f"document.querySelector({json.dumps(folded_row)}).parentElement.open")
    # the focused section summary keeps focus too
    b.js(f"document.querySelector({json.dumps(sec)}).focus()")
    rows = copy.deepcopy(MIX)
    rows[0]["title"] = "again"
    server.mode = snapshot(rows)
    _reload_data(b)
    assert b.wait("document.querySelector('li.effort[data-id=\"GAL-F0001\"]').textContent.includes('again')")
    assert b.js(f"document.activeElement === document.querySelector({json.dumps(sec)})")


@needs_chrome
def test_a_focused_select_keeps_focus_and_value_across_polls(rig):
    server, b, _ = show(rig, MIX)
    b.js("document.getElementById('init-component').focus()")
    for n in range(3):
        rows = copy.deepcopy(MIX)
        rows[1]["title"] = f"poll {n}"
        server.mode = snapshot(rows)
        _reload_data(b)
        assert b.wait(f"document.body.textContent.includes('poll {n}')")
    assert b.js("document.activeElement.id") == "init-component"


@needs_chrome
def test_every_row_is_reachable_and_toggles_by_keyboard(rig):
    _, b, _ = show(rig, MIX)
    b.js("document.getElementById('init-attention').focus()")
    seen = []
    b.js("document.querySelector(\"details[data-key='init:section']\").open = true")
    total = _count(b, "#init-body summary")  # the coverage line, every row, the section, once the section is open
    for _ in range(total):
        b.key("Tab", "Tab")
        seen.append(b.js("document.activeElement.tagName + '|' + document.activeElement.parentElement.dataset.key"))
    w = wants(MIX, {})
    assert seen == ["SUMMARY|" + k for k in ["init:coverage"] + ["init:" + i for i in w["open"]] + ["init:section"] + ["init:" + i for i in w["folded"]]], seen
    b.js("document.querySelector('li.effort[data-id=\"GAL-F0003\"] summary').focus()")
    b.key("Enter", "Enter", "\r")
    assert b.js("document.querySelector('li.effort[data-id=\"GAL-F0003\"] details').open") is True
    b.key("Enter", "Enter", "\r")
    assert b.js("document.querySelector('li.effort[data-id=\"GAL-F0003\"] details').open") is False


@needs_chrome
def test_no_request_follows_any_interaction_with_the_page(rig):
    server, b, _ = show(rig, MIX)
    time.sleep(0.5)
    mark = len(server.requests)
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    b.js("document.querySelectorAll('li.effort summary').forEach(s => s.click())")
    b.js("location.hash = '#summary'")
    b.js("location.hash = '#initiatives'")
    time.sleep(0.5)
    assert server.requests[mark:] == []
    assert not any(m != "GET" for m, _ in server.requests)
    assert _count(b, "#init-body a, #init-body button, #init-body input, #init-body select, #init-body form, #init-body textarea") == 0


# ---------------------------------------------------------------------------- colour and contrast


@needs_chrome
@pytest.mark.parametrize("state", ["collapsed", "everything open", "unstaged shown"])
def test_page_2_meets_aa_in_every_state_and_adds_no_new_hue(rig, state):
    p = {"stage": "all"} if state == "unstaged shown" else None
    _, b, _ = show(rig, MIX, p)
    if state != "collapsed":
        b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
        time.sleep(0.2)
    _expect_contrast(b, "page 2 " + state)
    allowed = {(255, 143, 122), (229, 96, 77), (220, 181, 130), (168, 133, 86)}  # the Summary's urgent and routine tokens
    hued = {tuple(c) for c in _contrast(b)["colours"] if _oklab_chroma(tuple(c)) >= CHROMA_MAX}
    assert hued <= allowed, hued - allowed
    assert hued  # the marker look is really in the measured page
    # the tier bar of a flagged effort is at least 3:1 against its surface
    ratio = b.js(
        CONTRAST_JS.replace(
            "return out;",
            "const li = document.querySelector('li.effort[data-flagged]'); return ratio(parse(getComputedStyle(li).borderLeftColor), bg(li.parentElement));",
        )
    )
    assert ratio >= MIN_NON_TEXT, ratio


@needs_chrome
def test_the_reason_and_label_text_meet_4_5_on_the_row_surface(rig):
    _, b, _ = show(rig, MIX)
    worst = b.js(
        CONTRAST_JS.replace(
            "return out;",
            "return Math.min(...[...document.querySelectorAll('li.effort .tier, li.effort .reason, li.effort .secondary, li.effort .lead, #init-hidden, h3.sub')].map((e) => ratio(over(parse(getComputedStyle(e).color), bg(e)), bg(e))));",
        )
    )
    assert worst >= MIN_TEXT, worst


# ---------------------------------------------------------------------------- hostile data, size, phones

HOSTILE = [
    "<img src=x onerror=alert(1)>", "</details><script>alert(1)</script>", "a\u202eb\u2066c\u2069", "line1\nline2\ttab\x00nul\x07bel",
    "__proto__", "constructor", "x" * 200, "\u200b\ufeff\u00ad", "&amp;&lt;b&gt;", "\U0001f600" * 60,
]


@needs_chrome
@pytest.mark.parametrize("text", HOSTILE)
def test_hostile_text_renders_as_text_only_in_every_field(rig, text):
    row = E(1, age=20, by=[text], waiting=[text], docs=[text.replace("\n", " ")[:200] or "x"], title=text[:200] or "x", component=text[:200] or "x")
    row["id"] = "GAL-F0001"
    server, b, _ = show(rig, [row])
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    assert _count(b, "#init-body img, #init-body script, #init-body iframe, #init-body style, #init-body b") == 0
    assert b.js("document.querySelector('li.effort dl').children.length") > 0
    assert b.js("[...document.querySelectorAll('li.effort *')].every(e => ['LI','DETAILS','SUMMARY','SPAN','DL','DT','DD'].includes(e.tagName))")
    assert b.js("getComputedStyle(document.querySelector('li.effort .lead')).unicodeBidi") == "isolate"
    assert b.console_problems() == []


@needs_chrome
@pytest.mark.parametrize("width", [320, 1366])
def test_long_unbroken_values_never_scroll_page_2_sideways(rig, width):
    server, b = rig
    _viewport(b, width, 700)
    try:
        long = "W" * 190
        rows = [E(1, age=20, by=[long, long], waiting=[long], docs=[long] * 3, title="T" * 140, component=long, more=3)]
        _fresh(rig, snapshot(rows), "#initiatives")
        assert b.wait("document.querySelectorAll('li.effort').length === 1")
        b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
        assert b.js("document.documentElement.scrollWidth") <= width
        assert b.js(STRAY_WIDE) == []
    finally:
        _viewport(b, 1366, 640)


@needs_chrome
def test_a_5_mb_field_or_10000_rows_fail_page_2_only_and_2000_rows_still_render(rig):
    server, b = rig
    big = [E(1, age=1)]
    big[0]["title"] = "x" * 5_000_000
    _fresh(rig, snapshot(big), "#initiatives")
    assert b.wait("document.getElementById('init-body').textContent === 'Cannot show initiatives: unexpected reply'", timeout=30)
    assert _count(b, ".area") == 3 and b.js("document.getElementById('banner').hidden") is True
    rows = [E(i, age=1 + i % 5) for i in range(1, 10_001)]
    _fresh(rig, snapshot(rows), "#initiatives")
    assert b.wait("document.getElementById('init-body').textContent === 'Cannot show initiatives: unexpected reply'", timeout=30)
    assert _count(b, ".area") == 3
    rows = [E(i, age=1 + i % 5) for i in range(1, 2001)]
    t0 = time.monotonic()
    _fresh(rig, snapshot(rows), "#initiatives")
    assert b.wait("document.querySelectorAll('li.effort').length === 2000", timeout=30)
    assert time.monotonic() - t0 < 30
    assert b.js("document.documentElement.scrollWidth") <= 1366
    assert b.js("document.scrollingElement.scrollHeight") > b.js("innerHeight")  # it scrolls vertically, as page 2 may
    assert b.console_problems() == []


@needs_chrome
@pytest.mark.parametrize("width", [320, 360, 390])
def test_page_2_with_rows_fits_a_phone(rig, width):
    server, b = rig
    _viewport(b, width, 700)
    try:
        _fresh(rig, "initiatives", "#initiatives")
        assert b.wait("document.querySelectorAll('li.effort').length > 0")
        b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
        assert b.js("document.documentElement.scrollWidth") <= width
        assert b.js(STRAY_WIDE) == []
        # the marker column does not eat the row: the lead keeps at least ~200 px at 320 px
        assert b.js("Math.min(...[...document.querySelectorAll('li.effort .lead')].map(e => e.getBoundingClientRect().width))") >= (200 if width == 320 else 230)
    finally:
        _viewport(b, 1366, 640)


# ---------------------------------------------------------------------------- the strict gate


def _good():
    return section(MIX[:8])


def _mut(fn):
    s = copy.deepcopy(_good())
    fn(s)
    return s


BAD = {
    "state unknown": lambda s: s.update(state="weird"),
    "staleDays zero": lambda s: s.update(staleDays=0),
    "staleDays string": lambda s: s.update(staleDays="14"),
    "rows object": lambda s: s.update(rows={}),
    "notices string": lambda s: s.update(notices="x"),
    "findings object": lambda s: s.update(findings={}),
    "coverage null": lambda s: s.update(coverage=None),
    "coverage total off": lambda s: s["coverage"].update(total=s["coverage"]["total"] + 1),
    "coverage stage off": lambda s: s["coverage"].update(stage=0),
    "coverage progress off": lambda s: s["coverage"].update(progress=s["coverage"]["progress"] + 1),
    "coverage blocked off": lambda s: s["coverage"].update(blocked=0),
    "coverage changed off": lambda s: s["coverage"].update(changed=0),
    "coverage extra key": lambda s: s["coverage"].update(extra=1),
    "coverage negative": lambda s: s["coverage"].update(stage=-1),
    "duplicate id": lambda s: s["rows"][1].update(id=s["rows"][0]["id"]),
    "id empty": lambda s: s["rows"][0].update(id=""),
    "title empty": lambda s: s["rows"][0].update(title=""),
    "title 201": lambda s: s["rows"][0].update(title="x" * 201),
    "component empty": lambda s: s["rows"][0].update(component=""),
    "component number": lambda s: s["rows"][0].update(component=5),
    "unknown stage": lambda s: s["rows"][0].update(stage="Shipped"),
    "state disagrees with stage": lambda s: s["rows"][0].update(state="delivered"),
    "delivered but open stage": lambda s: s["rows"][4].update(state="open") if len(s["rows"]) > 4 else None,
    "stale wrong for age": lambda s: s["rows"][3].update(stale=False),
    "stale wrong while another reason flags it": lambda s: s["rows"][2].update(stale=True),
    "not stale although old, flagged by a block": lambda s: s["rows"][2].update(changed="2026-11-01T00:00:00Z", ageDays=50),
    "flagged wrong": lambda s: s["rows"][0].update(flagged=True),
    "flagged missing": lambda s: s["rows"][2].update(flagged=False),
    "stale on delivered": lambda s: s["rows"][4].update(stale=True),
    "flagged on delivered": lambda s: s["rows"][4].update(flagged=True),
    "ageDays without changed": lambda s: s["rows"][6].update(ageDays=3),
    "changed without ageDays": lambda s: s["rows"][0].update(ageDays=None),
    "changed bad pattern": lambda s: s["rows"][0].update(changed="2026-12-20 09:30:00"),
    "changed not text": lambda s: s["rows"][0].update(changed=5),
    "ageDays negative": lambda s: s["rows"][0].update(ageDays=-1),
    "ageDays float": lambda s: s["rows"][0].update(ageDays=1.5),
    "progress key missing": lambda s: s["rows"][2]["progress"].pop("other"),
    "progress negative": lambda s: s["rows"][2]["progress"].update(done=-1),
    "progress float": lambda s: s["rows"][2]["progress"].update(done=1.5),
    "progress extra key": lambda s: s["rows"][2]["progress"].update(extra=1),
    "blocked without by": lambda s: s["rows"][2].update(blocked={}),
    "blocked by 6": lambda s: s["rows"][2].update(blocked={"by": ["a"] * 6}),
    "blocked by entry 201": lambda s: s["rows"][2].update(blocked={"by": ["x" * 201]}),
    "waiting 6": lambda s: s["rows"][0].update(waiting=["q"] * 6),
    "waiting number": lambda s: s["rows"][0].update(waiting=[1]),
    "docs 13": lambda s: s["rows"][0].update(docs=["d.md"] * 13),
    "docs empty entry": lambda s: s["rows"][0].update(docs=[""]),
    "docsMore negative": lambda s: s["rows"][0].update(docsMore=-1),
    "slug number": lambda s: s["rows"][0].update(slug=3),
    "stale not boolean": lambda s: s["rows"][0].update(stale=0),
    "finding without area": lambda s: s.update(findings=[{"id": "a", "kind": "k", "title": "t", "source": "s", "detail": {}, "cause": None}]),
    "finding detail number": lambda s: s.update(findings=[{"id": "a", "area": "execution", "kind": "k", "title": "t", "source": "s", "detail": {"a": 1}, "cause": None}]),
    "notice without text": lambda s: s.update(notices=[{"source": "git"}]),
    "unreadable with rows": lambda s: s.update(state="unreadable", notices=[{"source": "initiatives", "text": "x"}]),
    "unreadable without a notice": lambda s: (s.update(state="unreadable", rows=[], notices=[]), s.update(coverage={"total": 0, "stage": 0, "progress": 0, "blocked": 0, "changed": 0})),
    "2001 rows": lambda s: s.update(rows=[E(i)["id"] and E(i) for i in range(1, 2002)], coverage={"total": 2001, "stage": 2001, "progress": 0, "blocked": 0, "changed": 0}),
}


@needs_chrome
def test_the_gate_accepts_the_fixtures_and_a_planted_section(rig):
    server, b, _ = show(rig, MIX)
    for name in ("initiatives", "initiatives_unreadable"):
        assert b.js(f"Initiatives.valid({json.dumps(_load(name)['initiatives'])})") is True, name
    assert b.js(f"Initiatives.valid({json.dumps(_good())})") is True
    assert b.js(f"Initiatives.valid({json.dumps(section(MIX))})") is True


@needs_chrome
@pytest.mark.parametrize("name", sorted(BAD))
def test_the_gate_refuses_each_planted_violation(rig, name):
    server, b, _ = show(rig, MIX)
    s = _mut(BAD[name])
    assert b.js(f"Initiatives.valid({json.dumps(s)})") is False, name


@needs_chrome
def test_the_gate_refuses_non_objects_and_never_throws(rig):
    server, b, _ = show(rig, MIX)
    for raw in ("null", "[]", "5", '"x"', "true", "{}", '{"state":"ok"}', '{"__proto__":{"state":"ok"}}', '{"state":"ok","rows":[null],"coverage":{},"findings":[],"notices":[],"staleDays":14}'):
        assert b.js(f"(() => {{ try {{ return Initiatives.valid(JSON.parse({json.dumps(raw)})); }} catch (e) {{ return 'threw'; }} }})()") is False, raw


# ---------------------------------------------------------------------------- the page-1 contract is untouched


@needs_chrome
def test_the_summary_still_shows_no_effort_and_the_one_poll_serves_both_views(rig):
    server, b, _ = show(rig, MIX, hash_="")
    assert _count(b, "#areas li.effort") == 0 and _count(b, ".area") == 3
    assert b.js("document.getElementById('areas').textContent.includes('Effort')") is False
    assert _count(b, "li.effort") == len(wants(MIX, {})["open"]) + len(wants(MIX, {})["folded"])  # page 2 is built too, hidden
    assert b.js("getComputedStyle(document.getElementById('initiatives-view')).display") == "none"


def test_the_module_is_plain_script_text_with_no_global_beyond_initiatives():
    js = (WEB / "initiatives.js").read_text()
    assert js.startswith("// ") and "const Initiatives = (() => {" in js
    assert not re.search(r"\b(fetch|XMLHttpRequest|localStorage|sessionStorage|document\.cookie|innerHTML|createElement)\b", js)
