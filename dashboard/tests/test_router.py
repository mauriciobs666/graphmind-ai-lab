"""Page-2 shell (plan `docs/plans/dashboard4.md` section 2.6, unit U5): the hash route, the shared
poll, page 2's own gate and the remembered controls. Headless Chromium, the harness of
`test_web_page.py`; `web/initiatives.js` does not exist yet (U6), so page 2 shows the shell's notes.
"""

# ruff: noqa: E501, F811

from __future__ import annotations

import copy
import json
import re
import time

import pytest
from test_web_page import (  # noqa: F401  (fixtures are used by name)
    CHROMA_MAX,
    CONTRAST_JS,
    MIN_NON_TEXT,
    WEB,
    _contrast,
    _count,
    _expect_contrast,
    _load,
    _oklab_chroma,
    _open,
    _reload_data,
    _shared,
    needs_chrome,
    rig,
    violations,
)

KEY = "dashboard.initiatives.v1"
READY = "document.querySelectorAll('.area').length === 3 && document.getElementById('updated').textContent !== 'never'"
NOT_YET = "The initiatives list is not available in this version of the page."


def _route_state(b):
    return b.js("""(() => ({
      main: !document.getElementById('areas').hidden,
      view: !document.getElementById('initiatives-view').hidden,
      mainShown: document.getElementById('areas').getClientRects().length > 0,
      viewShown: document.getElementById('initiatives-view').getClientRects().length > 0,
      current: [...document.querySelectorAll('header nav a')].filter(a => a.getAttribute('aria-current') === 'page').map(a => a.getAttribute('href')),
    }))()""")


def _fresh(rig, mode, hash_="", store=None):
    """Load the page with `store` (a raw string, or None for nothing) already in localStorage."""
    server, b = rig
    server.mode = mode
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank' && document.readyState === 'complete'")
    if store is None:
        b.js(f"localStorage.removeItem({json.dumps(KEY)})")
    else:
        b.js(f"localStorage.setItem({json.dumps(KEY)}, {json.dumps(store)})")
    b.goto("/" + hash_)
    assert b.wait(READY), "page never rendered"
    return server, b


def _controls(b):
    return b.js("""({sort: document.getElementById('init-sort').value, stage: document.getElementById('init-stage').value,
      component: document.getElementById('init-component').value, attention: document.getElementById('init-attention').checked})""")


DEFAULTS = {"sort": "default", "stage": "default", "component": "all", "attention": False}

# ---------------------------------------------------------------------------- static shape


def test_index_has_a_static_nav_in_the_header_and_a_hidden_second_view():
    html = (WEB / "index.html").read_text()
    head = re.search(r"<header\b.*?</header>", html, re.S).group(0)
    nav = re.search(r"<nav aria-label=\"Pages\">(.*?)</nav>", head, re.S).group(1)
    assert re.findall(r'<a href="(#[a-z]+)"', nav) == ["#summary", "#initiatives"]
    assert 'aria-current="page"' in nav
    assert re.search(r'<section id="initiatives-view"[^>]*\bhidden\b', html)
    assert "<script" not in html.split("</head>")[1]
    assert "initiatives.js" not in html  # U6 adds it
    assert "default-src 'self'" not in html  # the CSP is the server's header, unchanged


@needs_chrome
def test_every_control_and_link_sits_in_the_menu_or_the_page_2_controls_and_stays_on_the_page(rig):
    """The page-wide scan that replaces the old `no control anywhere` one for the two pages (FR-8)."""
    _, b = _open(rig, "kinds")
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    sel = "button, form, [onclick], [role=button], a[href], input, select, textarea"
    stray = b.js(f"""[...document.querySelectorAll({json.dumps(sel)})]
      .filter(e => !e.closest('header nav') && !e.closest('#initiatives-view .controls')).map(e => e.outerHTML)""")
    assert stray == []
    assert b.js("[...document.querySelectorAll('a[href]')].map(a => a.getAttribute('href'))") == ["#summary", "#initiatives"]
    assert b.js("document.querySelectorAll('button, form, textarea, input:not([type=checkbox])').length") == 0


# ---------------------------------------------------------------------------- route


@needs_chrome
@pytest.mark.parametrize("hash_", ["", "#", "#summary", "#nope", "#Initiatives", "#initiatives2", "#__proto__", "#toString", "#%00", "#/initiatives"])
def test_an_empty_or_unknown_hash_is_the_summary(rig, hash_):
    _, b = _fresh(rig, "kinds", hash_)
    st = _route_state(b)
    assert st == {"main": True, "view": False, "mainShown": True, "viewShown": False, "current": ["#summary"]}, st
    assert b.js("document.activeElement === document.body")  # a load never steals focus
    assert b.console_problems() == []


@needs_chrome
def test_the_initiatives_hash_at_load_shows_page_2_without_moving_focus(rig):
    _, b = _fresh(rig, "clear", "#initiatives")
    st = _route_state(b)
    assert st == {"main": False, "view": True, "mainShown": False, "viewShown": True, "current": ["#initiatives"]}, st
    assert b.js("document.activeElement === document.body")


@needs_chrome
def test_hashchange_switches_views_marks_the_current_link_and_moves_focus_to_the_view(rig):
    server, b = _fresh(rig, "kinds")
    b.js("location.hash = '#initiatives'")
    assert b.wait("!document.getElementById('initiatives-view').hidden")
    st = _route_state(b)
    assert st["main"] is False and st["viewShown"] is True and st["current"] == ["#initiatives"], st
    assert b.js("document.activeElement.id") == "initiatives-h"
    b.js("location.hash = '#summary'")
    assert b.wait("!document.getElementById('areas').hidden")
    st = _route_state(b)
    assert st["view"] is False and st["mainShown"] is True and st["current"] == ["#summary"], st
    assert b.js("document.activeElement.id") == "areas"
    b.js("location.hash = '#bogus'")  # an unknown hash after a change is the summary too
    b.js("location.hash = '#initiatives'")
    assert b.wait("!document.getElementById('initiatives-view').hidden")
    b.js("location.hash = '#bogus'")
    assert b.wait("!document.getElementById('areas').hidden")
    assert _route_state(b)["current"] == ["#summary"]
    assert b.console_problems() == []


@needs_chrome
def test_the_nav_links_work_by_keyboard(rig):
    _, b = _fresh(rig, "kinds")
    b.js("document.querySelector('header nav a[href=\"#initiatives\"]').focus()")
    b.key("Enter", "Enter", "\r")
    assert b.wait("!document.getElementById('initiatives-view').hidden")
    assert b.js("location.hash") == "#initiatives"


@needs_chrome
def test_one_poll_serves_both_views_and_switching_makes_no_request(rig):
    server, b = _fresh(rig, "initiatives")
    time.sleep(0.5)
    mark = len(server.requests)
    for h in ("#initiatives", "#summary", "#initiatives", "#nope"):
        b.js(f"location.hash = {json.dumps(h)}")
        time.sleep(0.15)
    assert server.requests[mark:] == []  # not even the poll fell inside this window
    # one poll feeds both: the shared fetch repaints page 1 and page 2 together
    snap = copy.deepcopy(_load("initiatives"))
    snap["initiatives"]["rows"][0]["component"] = "zz-new-component"
    server.mode = snap
    mark = len(server.requests)
    _reload_data(b)
    assert b.wait("[...document.getElementById('init-component').options].some(o => o.value === 'zz-new-component')")
    assert not any(m != "GET" for m, _ in server.requests)


@needs_chrome
def test_the_first_tab_target_is_the_summary_link_then_the_menu_then_the_rows(rig):
    _, b = _fresh(rig, "kinds")
    seen = []
    for _ in range(3):
        b.key("Tab", "Tab")
        seen.append(b.js("document.activeElement.tagName + ':' + (document.activeElement.getAttribute('href') || '')"))
    assert seen == ["A:#summary", "A:#initiatives", "SUMMARY:"], seen
    # page 2: never a hidden page-1 row
    b.js("location.hash = '#initiatives'")
    assert b.wait("!document.getElementById('initiatives-view').hidden")
    # the hash change moved focus to the heading, so Tab goes straight to the four static controls
    assert b.js("document.activeElement.id") == "initiatives-h"
    seen = []
    for _ in range(4):
        b.key("Tab", "Tab")
        seen.append(b.js("document.activeElement.id"))
    assert seen == ["init-sort", "init-stage", "init-component", "init-attention"], seen


@needs_chrome
def test_the_banner_is_shared_across_views(rig):
    server, b = _fresh(rig, "stale", "#initiatives")
    assert b.wait("!document.getElementById('banner').hidden")
    assert b.js("document.getElementById('banner').getClientRects().length > 0")
    server.mode = "503"
    _reload_data(b)
    assert b.wait("document.getElementById('banner').textContent.includes('Cannot get current data')")
    assert b.js("document.getElementById('banner').getClientRects().length > 0")
    assert b.js("document.querySelector('#banner details').dataset.key") == "banner"


# ---------------------------------------------------------------------------- page 2 has its own gate


@needs_chrome
def test_without_the_module_a_good_section_shows_the_shell_note_and_feeds_the_component_list(rig):
    _, b = _fresh(rig, "initiatives", "#initiatives")
    assert b.wait(f"document.getElementById('init-body').textContent === {json.dumps(NOT_YET)}")
    comps = b.js("[...document.getElementById('init-component').options].map(o => o.value)")
    assert comps[0] == "all" and comps[1:] == sorted(set(comps[1:])) and len(comps) > 1
    assert b.console_problems() == []


@needs_chrome
def test_a_snapshot_without_the_section_says_so_on_page_2_only(rig):
    _, b = _fresh(rig, "clear", "#initiatives")
    assert b.wait("document.getElementById('init-body').textContent === 'No initiatives data from the server.'")
    assert _count(b, ".area") == 3


def _bad_sections():
    good = _load("initiatives")["initiatives"]
    cases = {}

    def bad(name, fn):
        s = copy.deepcopy(good)
        fn(s)
        cases[name] = s

    bad("state-unknown", lambda s: s.update(state="weird"))
    bad("rows-object", lambda s: s.update(rows={}))
    bad("row-no-id", lambda s: s["rows"][0].pop("id"))
    bad("row-component-number", lambda s: s["rows"][0].update(component=5))
    bad("notices-string", lambda s: s.update(notices="x"))
    bad("finding-detail-number", lambda s: s["findings"][0]["detail"].update(extra=3))
    bad("coverage-null", lambda s: s.update(coverage=None))
    cases["null"] = None
    cases["list"] = []
    return cases


@needs_chrome
@pytest.mark.parametrize("name", sorted(_bad_sections()))
def test_a_bad_section_fails_page_2_only_and_page_1_still_renders(rig, name):
    server, b = rig
    snap = copy.deepcopy(_load("initiatives"))
    snap["initiatives"] = _bad_sections()[name]
    server.mode = snap
    b.goto("/#initiatives")
    assert b.wait(READY), "page 1 did not render"
    assert b.js("document.getElementById('init-body').textContent") == "Cannot show initiatives: unexpected reply"
    assert b.js("document.getElementById('banner').hidden") is True  # no page-wide failure
    assert _count(b, ".area") == 3
    b.js("location.hash = '#summary'")
    assert b.wait("!document.getElementById('areas').hidden")
    assert _count(b, ".area") == 3 and _count(b, "li.finding") > 0
    assert b.console_problems() == []


@needs_chrome
def test_a_section_that_turns_bad_after_good_data_replaces_the_page_2_note(rig):
    server, b = _fresh(rig, "initiatives", "#initiatives")
    assert b.wait(f"document.getElementById('init-body').textContent === {json.dumps(NOT_YET)}")
    snap = copy.deepcopy(_load("initiatives"))
    snap["initiatives"]["rows"] = "no"
    server.mode = snap
    _reload_data(b)
    assert b.wait("document.getElementById('init-body').textContent === 'Cannot show initiatives: unexpected reply'")


@needs_chrome
def test_a_change_inside_the_section_between_two_polls_redraws_page_2(rig):
    """The signature covers `d.initiatives`: only the component set changes between the polls."""
    server, b = _fresh(rig, "initiatives")
    before = b.js("[...document.getElementById('init-component').options].map(o => o.value)")
    snap = copy.deepcopy(_load("initiatives"))
    snap["initiatives"]["rows"][0]["component"] = "brand-new"
    server.mode = snap
    _reload_data(b)
    assert b.wait("document.getElementById('init-component').options.length !== " + str(len(before)) + " || [...document.getElementById('init-component').options].some(o => o.value === 'brand-new')")
    assert "brand-new" in b.js("[...document.getElementById('init-component').options].map(o => o.value)")


@needs_chrome
def test_the_component_options_are_rebuilt_only_when_the_set_changes(rig):
    server, b = _fresh(rig, "initiatives")
    b.js("window.__opt = document.getElementById('init-component').options[1]")
    snap = copy.deepcopy(_load("initiatives"))
    snap["initiatives"]["rows"][0]["title"] = "a changed title"  # the signature changes, the component set does not
    server.mode = snap
    _reload_data(b)
    time.sleep(0.6)
    assert b.js("window.__opt === document.getElementById('init-component').options[1]")


# ---------------------------------------------------------------------------- remembered controls


@needs_chrome
def test_no_store_means_the_defaults_and_nothing_is_written_by_a_load(rig):
    _, b = _fresh(rig, "initiatives", "#initiatives", store=None)
    assert _controls(b) == DEFAULTS
    assert b.js(f"localStorage.getItem({json.dumps(KEY)})") is None


@needs_chrome
def test_a_valid_store_is_applied_and_the_component_waits_for_the_data(rig):
    comp = sorted({r["component"] for r in _load("initiatives")["initiatives"]["rows"] if r["component"]})[0]
    store = json.dumps({"v": 1, "sort": "stage", "stage": "Design", "component": comp, "attention": True})
    _, b = _fresh(rig, "initiatives", "#initiatives", store=store)
    assert _controls(b) == {"sort": "stage", "stage": "Design", "component": comp, "attention": True}


TAMPERED = {
    "garbage": "{not json",
    "empty": "",
    "array": "[1,2]",
    "string": '"sort"',
    "null": "null",
    "number": "7",
    "no-version": json.dumps({"sort": "stage"}),
    "version-2": json.dumps({"v": 2, "sort": "stage", "stage": "Design", "attention": True}),
    "version-string": json.dumps({"v": "1", "sort": "stage"}),
    "too-long": json.dumps({"v": 1, "sort": "stage", "pad": "x" * 600}),
}


@needs_chrome
@pytest.mark.parametrize("name", sorted(TAMPERED))
def test_a_tampered_store_gives_the_defaults_and_never_throws(rig, name):
    _, b = _fresh(rig, "initiatives", "#initiatives", store=TAMPERED[name])
    assert _controls(b) == DEFAULTS
    assert b.console_problems() == []


@needs_chrome
def test_each_out_of_set_field_falls_back_alone(rig):
    store = json.dumps({"v": 1, "sort": "<img src=x>", "stage": "Design", "component": "no-such-component", "attention": "true"})
    _, b = _fresh(rig, "initiatives", "#initiatives", store=store)
    assert _controls(b) == {**DEFAULTS, "stage": "Design"}
    store = json.dumps({"v": 1, "sort": "changed", "stage": ["Design"], "component": {"a": 1}, "attention": 1})
    _, b = _fresh(rig, "initiatives", "#initiatives", store=store)
    assert _controls(b) == {**DEFAULTS, "sort": "changed"}
    store = '{"v":1,"__proto__":{"sort":"stage"},"constructor":{"stage":"all"}}'
    _, b = _fresh(rig, "initiatives", "#initiatives", store=store)
    assert _controls(b) == DEFAULTS


@needs_chrome
def test_a_hostile_stored_name_is_never_put_in_the_page(rig):
    evil = "<img src=x onerror=alert(1)>"
    store = json.dumps({"v": 1, "component": evil})
    _, b = _fresh(rig, "initiatives", "#initiatives", store=store)
    assert b.js("document.getElementById('init-component').value") == "all"
    assert b.js(f"document.documentElement.outerHTML.includes({json.dumps(evil)})") is False
    assert _count(b, "img") == 0


@needs_chrome
def test_a_control_change_is_stored_under_the_versioned_key_and_survives_a_reload_and_a_poll(rig):
    server, b = _fresh(rig, "initiatives", "#initiatives", store=None)
    b.js("""(() => { const s = document.getElementById('init-sort'); s.value = 'changed'; s.dispatchEvent(new Event('change', {bubbles: true}));
      const c = document.getElementById('init-attention'); c.checked = true; c.dispatchEvent(new Event('change', {bubbles: true})); })()""")
    stored = json.loads(b.js(f"localStorage.getItem({json.dumps(KEY)})"))
    assert stored == {"v": 1, "sort": "changed", "stage": "default", "component": "all", "attention": True}
    _reload_data(b)
    time.sleep(0.4)
    assert _controls(b) == {**DEFAULTS, "sort": "changed", "attention": True}
    b.goto("/#initiatives")
    assert b.wait(READY)
    assert _controls(b) == {**DEFAULTS, "sort": "changed", "attention": True}
    assert [k for k in b.js("Object.keys(localStorage)") if k != KEY] == []


@needs_chrome
def test_a_stored_component_that_is_gone_from_the_data_becomes_all(rig):
    server, b = _fresh(rig, "initiatives", "#initiatives", store=json.dumps({"v": 1, "component": "dashboard"}))
    assert _controls(b)["component"] == "dashboard"
    snap = copy.deepcopy(_load("initiatives"))
    for r in snap["initiatives"]["rows"]:
        if r["component"] == "dashboard":
            r["component"] = "other"
    server.mode = snap
    _reload_data(b)
    assert b.wait("document.getElementById('init-component').value === 'all'")


@needs_chrome
def test_a_blocked_or_throwing_local_storage_is_harmless(rig):
    server, b = rig
    server.mode = "initiatives"
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank' && document.readyState === 'complete'")
    src = """
      Object.defineProperty(window, 'localStorage', { get() { throw new DOMException('blocked', 'SecurityError'); }, configurable: true });
    """
    ident = b.call("Page.addScriptToEvaluateOnNewDocument", {"source": src}, sess=True)["identifier"]
    try:
        b.goto("/#initiatives")
        assert b.wait(READY), "page did not render with blocked storage"
        assert _controls(b) == DEFAULTS
        b.js("""(() => { const s = document.getElementById('init-sort'); s.value = 'stage'; s.dispatchEvent(new Event('change', {bubbles: true})); })()""")
        assert _controls(b)["sort"] == "stage"  # in-memory only
        assert b.console_problems() == []
    finally:
        b.call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": ident}, sess=True)


@needs_chrome
def test_a_setitem_that_throws_is_harmless(rig):
    server, b = rig
    server.mode = "initiatives"
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank' && document.readyState === 'complete'")
    src = "Storage.prototype.setItem = function () { throw new DOMException('full', 'QuotaExceededError'); };"
    ident = b.call("Page.addScriptToEvaluateOnNewDocument", {"source": src}, sess=True)["identifier"]
    try:
        b.goto("/#initiatives")
        assert b.wait(READY)
        b.js("""(() => { const c = document.getElementById('init-attention'); c.checked = true; c.dispatchEvent(new Event('change', {bubbles: true})); })()""")
        assert _controls(b)["attention"] is True
        assert b.console_problems() == []
    finally:
        b.call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": ident}, sess=True)
        b.goto("/blank")


# ---------------------------------------------------------------------------- the theme on page 2


@needs_chrome
def test_page_2_shell_meets_contrast_and_stays_neutral(rig):
    _, b = _fresh(rig, "initiatives", "#initiatives")
    _expect_contrast(b, "page 2 shell")
    out = _contrast(b)
    assert any(t["tag"] in ("LABEL", "H2", "P") for t in out["text"]) and any(t["tag"] == "A" for t in out["text"])
    for rgb in {tuple(c) for c in out["colours"]}:
        assert _oklab_chroma(rgb) < CHROMA_MAX, rgb
    # the keyboard ring on a control is the 3 px accent, at least 3:1 against its surface
    b.js("document.getElementById('init-sort').blur(); document.getElementById('initiatives-h').focus()")
    b.key("Tab", "Tab")
    assert b.js("document.activeElement.id") == "init-sort"
    assert b.js("getComputedStyle(document.activeElement).outlineWidth") == "3px"
    ratio = b.js(
        CONTRAST_JS.replace(
            "return out;",
            "const e = document.activeElement; return ratio(parse(getComputedStyle(e).outlineColor), bg(e));",
        )
    )
    assert ratio >= MIN_NON_TEXT, ratio


# ---------------------------------------------------------------------------- the seam U6 plugs into


@needs_chrome
def test_the_view_module_gets_the_checked_prefs_and_the_shared_renderers(rig):
    """A stub `Initiatives` stands in for U6: what `render` receives is the contract."""
    server, b = rig
    stub = """window.Initiatives = { valid: () => true, render(section, view, prefs, ctx) {
      window.__seen = { section: section.id, state: view.state, prefs: {...prefs}, ctx: Object.keys(ctx).sort(), notCurrent: ctx.notCurrent,
        openIsSet: ctx.open instanceof Set, node: ctx.el('p', 'x', '<b>t</b>').textContent }; } };"""
    ident = b.call("Page.addScriptToEvaluateOnNewDocument", {"source": stub}, sess=True)["identifier"]
    try:
        for stored, want in (
            (json.dumps({"v": 1, "component": "no-such-component", "sort": "stage"}), {"component": "all", "sort": "stage"}),
            (json.dumps({"v": 1, "component": "dashboard"}), {"component": "dashboard", "sort": "default"}),
        ):
            _fresh(rig, "initiatives", "#initiatives", store=stored)
            assert b.wait("window.__seen !== undefined")
            seen = b.js("window.__seen")
            assert seen["section"] == "init-body" and seen["state"] == "ok" and seen["openIsSet"] is True
            assert seen["prefs"]["component"] == want["component"] and seen["prefs"]["sort"] == want["sort"], seen
            assert seen["ctx"] == sorted(["el", "details", "findingItem", "noticeItem", "guidanceFor", "clip", "open", "notCurrent"])
            assert seen["notCurrent"] is False and seen["node"] == "<b>t</b>"
        # a throwing module costs page 2 only
        b.js("Initiatives.render = () => { throw new Error('boom') }")
        snap = copy.deepcopy(_load("initiatives"))
        snap["initiatives"]["rows"][0]["title"] = "other"
        server.mode = snap
        _reload_data(b)
        assert b.wait("document.getElementById('init-body').textContent === 'Cannot show initiatives: unexpected reply'")
        assert _count(b, ".area") == 3
    finally:
        b.call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": ident}, sess=True)
        b.goto("/blank")


@needs_chrome
def test_only_own_properties_of_the_stored_object_are_read(rig):
    server, b = rig
    src = "Object.prototype.sort = 'stage'; Object.prototype.attention = true; Object.prototype.stage = 'Design';"
    ident = b.call("Page.addScriptToEvaluateOnNewDocument", {"source": src}, sess=True)["identifier"]
    try:
        _fresh(rig, "initiatives", "#initiatives", store=json.dumps({"v": 1}))
        assert _controls(b) == DEFAULTS
    finally:
        b.call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": ident}, sess=True)
        b.goto("/blank")
