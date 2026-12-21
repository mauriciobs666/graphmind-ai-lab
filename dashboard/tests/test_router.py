"""Page-2 shell (plan `docs/plans/dashboard4.md` section 2.6, unit U5): the hash route, the shared
poll, page 2's own gate and the remembered controls. Headless Chromium, the harness of
`test_web_page.py`; `web/initiatives.js` does not exist yet (U6), so page 2 shows the shell's notes.
"""

# ruff: noqa: E501, F811

from __future__ import annotations

import contextlib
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

KEY = "dashboard.initiatives.view.v1"  # plan dashboard4.md 2.6 is the design of record
READY = "document.querySelectorAll('.area').length === 3 && document.getElementById('updated').textContent !== 'never'"
NOT_YET = "The initiatives list is not available in this version of the page."
TAG = '<script src="/static/initiatives.js" defer></script>\n'
NO_MODULE = ({"index.html": [(TAG, "")]}, ("initiatives.js",))  # a page without the view module (_scratch_web arguments)


def _no_module(server):
    from test_guidance import _scratch_web

    return _scratch_web(server, NO_MODULE[0], remove=NO_MODULE[1])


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


DEFAULTS = {"sort": "default", "stage": "default", "component": "", "attention": False}  # "" = All components

# ---------------------------------------------------------------------------- static shape


def test_index_has_a_static_nav_in_the_header_and_a_hidden_second_view():
    html = (WEB / "index.html").read_text()
    head = re.search(r"<header\b.*?</header>", html, re.S).group(0)
    nav = re.search(r"<nav aria-label=\"Pages\">(.*?)</nav>", head, re.S).group(1)
    assert re.findall(r'<a href="(#[a-z]+)"', nav) == ["#summary", "#initiatives"]
    assert 'aria-current="page"' in nav
    assert re.search(r'<section id="initiatives-view"[^>]*\bhidden\b', html)
    assert "<script" not in html.split("</head>")[1]
    tags = re.findall(r'<script src="(/static/[a-z]+\.js)" defer></script>', html)
    assert tags == ["/static/guidance.js", "/static/initiatives.js", "/static/app.js"]  # the view module loads before app.js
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
    server, b = rig
    with _no_module(server):
        _fresh(rig, "initiatives", "#initiatives")
        assert b.wait(f"document.getElementById('init-body').textContent === {json.dumps(NOT_YET)}")
        comps = b.js("[...document.getElementById('init-component').options].map(o => o.value)")
        assert comps[0] == "" and comps[1:] == sorted(set(comps[1:])) and len(comps) > 1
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
@pytest.mark.parametrize("module", ["with-module", "module-absent"])
@pytest.mark.parametrize("name", sorted(_bad_sections()))
def test_a_bad_section_fails_page_2_only_and_page_1_still_renders(rig, name, module):
    """Run with and without `initiatives.js`: with it, `Initiatives.valid` answers first and shadows the
    shell's own gate (`validInitiativesShape`), which only a module-less page exercises."""
    server, b = rig
    snap = copy.deepcopy(_load("initiatives"))
    snap["initiatives"] = _bad_sections()[name]
    server.mode = snap
    with _no_module(server) if module == "module-absent" else contextlib.nullcontext():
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
    assert b.wait("document.querySelectorAll('#init-body li.effort').length > 0")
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
    assert b.js("document.getElementById('init-component').value") == ""
    assert b.js(f"document.documentElement.outerHTML.includes({json.dumps(evil)})") is False
    assert _count(b, "img") == 0


@needs_chrome
def test_a_control_change_is_stored_under_the_versioned_key_and_survives_a_reload_and_a_poll(rig):
    server, b = _fresh(rig, "initiatives", "#initiatives", store=None)
    b.js("""(() => { const s = document.getElementById('init-sort'); s.value = 'changed'; s.dispatchEvent(new Event('change', {bubbles: true}));
      const c = document.getElementById('init-attention'); c.checked = true; c.dispatchEvent(new Event('change', {bubbles: true})); })()""")
    stored = json.loads(b.js(f"localStorage.getItem({json.dumps(KEY)})"))
    assert stored == {"v": 1, "sort": "changed", "stage": "default", "component": "", "attention": True}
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
    assert b.wait("document.getElementById('init-component').value === ''")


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
    """A calm section (one unflagged effort, no problem): the shell and the row add no hue."""
    server, b = rig
    snap = copy.deepcopy(_load("clear"))
    snap["initiatives"] = {
        "state": "ok", "notices": [], "findings": [], "staleDays": 14,
        "coverage": {"total": 1, "stage": 1, "progress": 0, "blocked": 0, "changed": 1},
        "rows": [{"id": "GAL-F1", "title": "Calm", "slug": None, "component": "dashboard", "state": "open", "stage": "Design",
                  "progress": None, "blocked": None, "waiting": [], "changed": "2026-12-20T09:30:00Z", "ageDays": 1,
                  "stale": False, "flagged": False, "docs": ["docs/plans/x.md"], "docsMore": 0}],
    }
    _fresh(rig, snap, "#initiatives")
    assert b.wait("document.querySelectorAll('#init-body li.effort').length === 1")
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
    stack = _no_module(server)
    stack.__enter__()
    stub = """window.Initiatives = { valid: () => true, render(section, view, prefs, ctx) {
      window.__seen = { section: section.id, state: view.state, prefs: {...prefs}, ctx: Object.keys(ctx).sort(), notCurrent: ctx.notCurrent,
        openIsSet: ctx.open instanceof Set, node: ctx.el('p', 'x', '<b>t</b>').textContent }; } };"""
    ident = b.call("Page.addScriptToEvaluateOnNewDocument", {"source": stub}, sess=True)["identifier"]
    try:
        for stored, want in (
            (json.dumps({"v": 1, "component": "no-such-component", "sort": "stage"}), {"component": "", "sort": "stage"}),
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
        stack.__exit__(None, None, None)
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


# ---------------------------------------------------------------------------- phones (review M1)

PHONES = (320, 360, 375, 390)
STRAY_WIDE = """[...document.querySelectorAll('body *')].filter(e => e.getClientRects().length > 0)
  .map(e => [e.tagName + (e.id ? '#' + e.id : ''), e.getBoundingClientRect()])
  .filter(([, r]) => r.right > innerWidth + 0.5 || r.left < -0.5).map(([n, r]) => n + ' ' + Math.round(r.left) + '..' + Math.round(r.right))"""


def _viewport(b, width, height):
    b.call(
        "Emulation.setDeviceMetricsOverride",
        {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
        sess=True,
    )


@needs_chrome
@pytest.mark.parametrize("width", PHONES)
@pytest.mark.parametrize("hash_", ["", "#initiatives"])
@pytest.mark.parametrize("mode", ["kinds", "stale"])
def test_neither_page_scrolls_sideways_on_a_phone(rig, width, hash_, mode):
    _, b = rig
    _viewport(b, width, 700)
    try:
        _fresh(rig, mode, hash_)
        assert b.js("innerWidth") == width
        assert b.js("document.documentElement.scrollWidth") <= width
        assert b.js("document.body.scrollWidth") <= width
        assert b.js(STRAY_WIDE) == []  # nav links, "Updated" line, rows, controls: all inside the viewport
        links = b.js("[...document.querySelectorAll('header nav a')].map(a => Math.round(a.getBoundingClientRect().right))")
        assert len(links) == 2 and max(links) <= width
    finally:
        _viewport(b, 1366, 640)


@needs_chrome
def test_a_200_character_component_name_does_not_widen_page_2_on_a_phone(rig):
    snap = _load("initiatives")
    for r in snap["initiatives"]["rows"][:3]:
        r["component"] = "c" * 200  # one unbroken word: the worst case for wrapping
        r["title"] = "t" * 200
    _, b = rig
    _viewport(b, 360, 640)
    try:
        _fresh(rig, snap, "#initiatives")
        assert b.wait("document.querySelectorAll('#init-component option').length > 1")
        b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
        time.sleep(0.2)
        assert "c" * 200 in b.js("document.getElementById('init-body').textContent")
        assert "t" * 200 in b.js("document.getElementById('init-body').textContent")
        assert b.js("document.documentElement.scrollWidth") <= 360
        assert b.js(STRAY_WIDE) == []
    finally:
        _viewport(b, 1366, 640)


@needs_chrome
@pytest.mark.parametrize("height", [768, 640])
def test_the_header_is_still_one_row_and_the_clear_page_one_screen_on_a_laptop(rig, height):
    _, b = rig
    _viewport(b, 1366, height)
    try:
        _fresh(rig, "clear")
        m = b.js("""(() => { const r = (s) => document.querySelector(s).getBoundingClientRect();
          return {head: r('header.top').height, tops: ['header h1', 'header nav a', '.updated'].map((s) => Math.round(r(s).top)),
                  fit: document.scrollingElement.scrollHeight <= innerHeight}; })()""")
        assert m["head"] <= 62 and m["fit"] is True, m  # 62 px and fitting are the parent commit's figures
        assert max(m["tops"]) - min(m["tops"]) < 12, m  # one row: nothing wrapped
    finally:
        _viewport(b, 1366, 640)


# ---------------------------------------------------------------------------- the controls and requests are exactly the allowed ones (review m1, m6)

ALLOWED_IDS = ["init-sort", "init-stage", "init-component", "init-attention"]
INVENTORY = """(() => {
  const bad = [];
  const sel = 'button, form, [onclick], [role=button], a, area, input, select, textarea, [contenteditable], [ping], [download], [formaction], [target]';
  const nav = [...document.querySelectorAll('header nav a')];
  const ctl = [...document.querySelectorAll('#initiatives-view .controls select, #initiatives-view .controls input')];
  for (const e of document.querySelectorAll(sel)) {
    if (nav.includes(e)) continue;
    if (ctl.includes(e)) continue;
    bad.push('stray ' + e.outerHTML.slice(0, 80));
  }
  if (nav.map((a) => a.getAttribute('href')).join() !== '#summary,#initiatives') bad.push('nav hrefs');
  for (const a of nav) if (a.getAttributeNames().some((n) => !['href', 'aria-current'].includes(n))) bad.push('nav attribute');
  if (ctl.map((e) => e.id).join() !== %s) bad.push('control ids ' + ctl.map((e) => e.id).join());
  if (document.querySelectorAll('#initiatives-view select').length !== 3 || document.querySelectorAll('#initiatives-view input[type=checkbox]').length !== 1) bad.push('control counts');
  return bad;
})()""" % json.dumps(",".join(ALLOWED_IDS))
POLL_ONLY_PATHS = {"/", "/blank", "/static/style.css", "/static/guidance.js", "/static/initiatives.js", "/static/app.js", "/api/state"}


def _exercise(b):
    """Everything an owner can do: both routes, every control, every row open."""
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    for h in ("#initiatives", "#summary", "#initiatives"):
        b.js(f"location.hash = {json.dumps(h)}")
        time.sleep(0.1)
    b.js("""(() => { for (const id of ['init-sort', 'init-stage']) { const s = document.getElementById(id); s.selectedIndex = 1; s.dispatchEvent(new Event('change', {bubbles: true})); }
      const c = document.getElementById('init-attention'); c.checked = true; c.dispatchEvent(new Event('change', {bubbles: true})); })()""")
    time.sleep(0.2)


def _requests_ok(server):
    paths = [p.split("?")[0] for m, p in server.requests]
    methods_ok = all(m == "GET" for m, _ in server.requests)
    once = all(paths.count(p) == 1 for p in POLL_ONLY_PATHS - {"/api/state"} if p in paths)
    return methods_ok and set(paths) <= POLL_ONLY_PATHS and once


@needs_chrome
@pytest.mark.parametrize("mode", ["kinds", "stale", "503", "initiatives"])
@pytest.mark.parametrize("hash_", ["", "#initiatives"])
def test_both_pages_hold_exactly_the_allowed_controls_and_make_only_the_poll_request(rig, mode, hash_):
    server, b = rig
    server.requests.clear()
    if mode == "503":
        _fresh(rig, "clear", hash_)
        server.mode = "503"
        _reload_data(b)
        assert b.wait("!document.getElementById('banner').hidden")
    else:
        _fresh(rig, mode, hash_)
    _exercise(b)
    assert b.js(INVENTORY) == []
    assert _requests_ok(server), server.requests
    if mode != "503":  # the 503 answer is itself a logged console error
        assert b.console_problems() == []


def _plant(file, old, new):
    return {file: [(old, new)]}


PLANTS = {
    "a second select": (_plant("index.html", '<option value="all">Everything</option>', '<option value="all">Everything</option></select><select id="x"><option>1</option>'), "inventory"),
    "a second checkbox": (_plant("index.html", '<p id="init-hidden"', '<label><input type="checkbox" id="x">x</label><p id="init-hidden"'), "inventory"),
    "a ping on a nav link": (_plant("index.html", '<a href="#initiatives">', '<a href="#initiatives" ping="/x">'), "inventory"),
    "a target on a nav link": (_plant("index.html", '<a href="#initiatives">', '<a href="#initiatives" target="_blank">'), "inventory"),
    "a download on a nav link": (_plant("index.html", '<a href="#initiatives">', '<a href="#initiatives" download>'), "inventory"),
    "a third nav link": (_plant("index.html", "</nav>", '<a href="#elsewhere">x</a></nav>'), "inventory"),
    "a button in the view": (_plant("index.html", '<div id="init-body">', '<button>x</button><div id="init-body">'), "inventory"),
    "a GET to another URL": (_plant("app.js", "  refresh();\n  load();\n})();", "  refresh();\n  load();\n  fetch('/static/style.css', { method: 'GET' });\n})();"), "requests"),
    "a GET to a missing URL": (_plant("app.js", "  refresh();\n  load();\n})();", "  refresh();\n  load();\n  fetch('/elsewhere', { method: 'GET' });\n})();"), "requests"),
}


@needs_chrome
@pytest.mark.parametrize("name", sorted(PLANTS))
def test_a_planted_extra_control_or_request_turns_the_checks_red(rig, name):
    from test_guidance import _scratch_web

    server, b = rig
    edits, kind = PLANTS[name]
    with _scratch_web(server, edits):
        server.requests.clear()
        server.mode = "initiatives"
        b.goto("/#initiatives")
        assert b.wait(READY)
        time.sleep(0.4)
        _exercise(b)
        if kind == "inventory":
            assert b.js(INVENTORY) != []
        else:
            assert not _requests_ok(server), server.requests


STATIC_PLANTS = {
    "window.open": "window.open('/api/state');",
    "location.assign": "location.assign('/x');",
    "location.replace": "location.replace('/x');",
    "location.href": "location.href = '/x';",
    "new Image": "new Image().src = '/x';",
    "ping attribute": '<a href="#summary" ping="/x">',
    "target attribute": '<a href="#summary" target="_blank">',
    "download attribute": '<a href="#summary" download>',
    "formaction attribute": '<input formaction="/x">',
    "a GET to another URL": "fetch('/static/app.js', { method: 'GET' });",
    "a GET to an absolute URL": "fetch(`/x`);",
}


@pytest.mark.parametrize("name", sorted(STATIC_PLANTS))
def test_the_source_scan_goes_red_on_each_planted_navigation_or_request(name):
    from test_web_page import ASSETS

    assert violations(STATIC_PLANTS[name]) != [], name
    for asset in ASSETS:
        assert violations((WEB / asset).read_text()) == []


# ---------------------------------------------------------------------------- shell styling that the plan states (review m4)


@needs_chrome
def test_the_shell_focus_rings_text_and_accent_are_pinned_by_computed_style(rig):
    ring = """(() => { const cs = getComputedStyle(document.activeElement);
      return {id: document.activeElement.id, tag: document.activeElement.tagName, width: cs.outlineWidth, style: cs.outlineStyle, colour: cs.outlineColor}; })()"""
    # nav links: first Tab from a fresh page, the same ring as the summaries
    _, b = _fresh(rig, "initiatives", "")
    b.key("Tab", "Tab")
    link = b.js(ring)
    assert link["tag"] == "A" and link["width"] == "3px" and link["style"] == "solid" and link["colour"] == "rgb(138, 180, 255)", link
    # the checkbox: reached by keyboard on page 2 (heading, then the four controls)
    b.js("location.hash = '#initiatives'")
    assert b.wait("!document.getElementById('initiatives-view').hidden")
    for _ in range(4):
        b.key("Tab", "Tab")
    box = b.js(ring)
    assert box["id"] == "init-attention" and box["width"] == "3px" and box["style"] == "solid" and box["colour"] == "rgb(138, 180, 255)", box
    # selects: 3 px ring too
    b.js("document.getElementById('initiatives-h').focus()")
    b.key("Tab", "Tab")
    sel = b.js(ring)
    assert sel["id"] == "init-sort" and sel["width"] == "3px" and sel["colour"] == "rgb(138, 180, 255)", sel
    # the select's own text, the checkbox accent and the hover colour
    worst = b.js(
        CONTRAST_JS.replace(
            "return out;",
            "return Math.min(...['init-sort', 'init-stage', 'init-component'].map((id) => { const e = document.getElementById(id); return ratio(over(parse(getComputedStyle(e).color), bg(e)), bg(e)); }));",
        )
    )
    assert worst >= 4.5, worst
    accent = b.js("getComputedStyle(document.getElementById('init-attention')).accentColor")
    m = re.match(r"rgb\((\d+), (\d+), (\d+)\)", accent)
    assert m, accent
    assert _oklab_chroma(tuple(int(x) for x in m.groups())) < CHROMA_MAX, accent
    x, y = b.js("(() => { const r = document.querySelector('header nav a[href=\"#summary\"]').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()")
    b.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y}, sess=True)
    time.sleep(0.2)
    hover = b.js(
        CONTRAST_JS.replace(
            "return out;",
            "const e = document.querySelector('header nav a[href=\"#summary\"]'); return {hover: e.matches(':hover'), ratio: ratio(over(parse(getComputedStyle(e).color), bg(e)), bg(e))};",
        )
    )
    assert hover["hover"] is True and hover["ratio"] >= 4.5, hover


# ---------------------------------------------------------------------------- the remembered component (review m5, n3)


@needs_chrome
def test_a_remembered_component_survives_a_control_change_made_before_the_data_arrives(rig):
    server, b = rig
    server.mode = "503"
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank' && document.readyState === 'complete'")
    b.js(f"localStorage.setItem({json.dumps(KEY)}, {json.dumps(json.dumps({'v': 1, 'component': 'dashboard'}))})")
    b.goto("/#initiatives")
    assert b.wait("!document.getElementById('banner').hidden")
    b.js("""(() => { const s = document.getElementById('init-sort'); s.value = 'stage'; s.dispatchEvent(new Event('change', {bubbles: true})); })()""")
    assert json.loads(b.js(f"localStorage.getItem({json.dumps(KEY)})"))["component"] == "dashboard"
    server.mode = "initiatives"  # the data arrives: the choice is applied
    _reload_data(b)
    assert b.wait("document.getElementById('init-component').value === 'dashboard'")


@needs_chrome
def test_an_unreadable_section_with_no_rows_keeps_the_remembered_component_on_a_change(rig):
    _, b = _fresh(rig, "initiatives_unreadable", "#initiatives", store=json.dumps({"v": 1, "component": "dashboard"}))
    b.js("""(() => { const c = document.getElementById('init-attention'); c.checked = true; c.dispatchEvent(new Event('change', {bubbles: true})); })()""")
    assert json.loads(b.js(f"localStorage.getItem({json.dumps(KEY)})"))["component"] == "dashboard"


@needs_chrome
def test_a_component_literally_named_all_is_not_the_all_components_choice(rig):
    server, b = rig
    snap = copy.deepcopy(_load("initiatives"))
    snap["initiatives"]["rows"][0]["component"] = "all"
    server.mode = snap
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank' && document.readyState === 'complete'")
    b.js(f"localStorage.setItem({json.dumps(KEY)}, {json.dumps(json.dumps({'v': 1, 'component': 'all'}))})")
    b.goto("/#initiatives")
    assert b.wait(READY)
    assert b.js("document.getElementById('init-component').value") == "all"
    assert b.js("document.getElementById('init-component').selectedOptions[0].textContent") == "all"
    assert b.js("document.getElementById('init-component').options[0].value") == ""
    # and the real "All components" choice is still reachable and stored apart from it
    b.js("(() => { const s = document.getElementById('init-component'); s.value = ''; s.dispatchEvent(new Event('change', {bubbles: true})); })()")
    assert json.loads(b.js(f"localStorage.getItem({json.dumps(KEY)})"))["component"] == ""


def test_the_storage_key_is_the_plans_and_the_all_components_option_has_the_empty_value():
    js = (WEB / "app.js").read_text()
    assert "'dashboard.initiatives.view.v1'" in js and "dashboard.initiatives.v1'" not in js
    assert '<option value="" selected>All components</option>' in (WEB / "index.html").read_text()
