"""D6: the web page (plan 4.3, 3.1 'alarm', 3.5, 3.6, 6).

Three layers:
  * source guards over web/* (always run; each class has a planted-violation control),
  * fixture conformance against the golden schema (always run),
  * a real Chromium run over a throwaway 127.0.0.1 server (skipped when no Chromium is on the
    host). Chromium is driven over the DevTools protocol by the small stdlib client below, so
    the dashboard gains no dependency.
"""

# ruff: noqa: E501  (long JS expressions and regexes are clearer unsplit)

from __future__ import annotations

import base64
import glob
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import webscan

from dashboard.compose import AREA_TITLES
from dashboard.model import AREA_ORDER, FINDING_KINDS, MAX_AGE_S, REASON_CLASSES

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(
    os.environ.get("DASHBOARD_TEST_WEB_DIR") or ROOT / "dashboard" / "web"
)  # override: mutation runs
FIX = ROOT / "tests" / "fixtures"
ASSETS = ("index.html", "app.js", "guidance.js", "initiatives.js", "style.css")

# ---------------------------------------------------------------------------- source guards

# (label, regex). Applied to every web asset; comments are scanned too, so keep them clean.
GUARDS: list[tuple[str, str]] = [
    ("innerHTML", r"innerHTML"),
    ("outerHTML", r"outerHTML"),
    ("insertAdjacentHTML", r"insertAdjacent(HTML|Element|Text)"),
    ("document.write", r"document\s*\.\s*write(ln)?\b"),
    ("eval", r"\beval\s*\("),
    ("Function constructor", r"\bFunction\s*\("),
    ("setAttribute on*", r"setAttribute\(\s*['\"`]\s*on"),
    (
        "setAttribute href/src/style/srcdoc",
        r"setAttribute\(\s*['\"`]\s*(href|src|style|srcdoc|action)\b",
    ),
    ("javascript: url", r"javascript\s*:"),
    ("data: url", r"\bdata\s*:\s*text/html"),
    ("href/src assignment", r"\.\s*(href|src|srcdoc|action)\s*=(?!=)"),
    ("handler property", r"\.\s*on[a-z]+\s*=(?!=)"),
    # No asset holds a control, an embedding or a request-sending element in its text; index.html
    # is held to the exact allowlist below (`html_violations`), the scripts to `js_violations`.
    ("control or embedding element", r"<\s*(form|button|textarea|iframe|frame|frameset|object|embed|applet|base)\b"),
    ("meta refresh or prefetching link", r"http-equiv\s*=|\brel\s*=\s*['\"]?\s*(prefetch|preload|prerender|preconnect|dns-prefetch|modulepreload|next)\b"),
    ("css request", r"@import\b|\burl\s*\(|\bimage-set\s*\("),
    ("non-GET fetch method", r"method['\"]?\s*:\s*['\"`](?!GET['\"`])"),
    ("other transport", r"XMLHttpRequest|sendBeacon|WebSocket|EventSource"),
    ("inline handler attribute", r"<[^>]*\son[a-z]+\s*=\s*['\"]"),
    ("inline style attribute", r"<[^>]*\sstyle\s*=\s*['\"]"),
    ("inline script", r"<script(?![^>]*\bsrc=)"),
    ("external url", r"https?://"),
    ("string timer", r"set(Timeout|Interval)\s*\(\s*['\"`]"),
    ("module import", r"\bimport\s*\(|\bimport\s+[\w{*]"),
    # What may leave the page or send a request without a click on a data control (FR-8: nothing
    # changes data, no link leaves the dashboard, the one poll is the only request).
    ("window.open", r"\bwindow\s*\.\s*open\s*\(|\bopen\s*\(\s*['\"`]"),
    ("location navigation", r"\blocation\s*\.\s*(assign|replace|href)\b|\blocation\s*=(?!=)"),
    ("image or beacon request", r"new\s+Image\b|navigator\s*\.\s*sendBeacon"),
    (
        "link attribute that sends or leaves",
        r"<[^>]*\s(ping|target|download|formaction)\b(?!-)|\.\s*(ping|download|formAction)\s*=(?!=)"
        r"|setAttribute\(\s*['\"`]\s*(ping|target|download|formaction)\b",
    ),
    ("fetch of anything but the poll", r"\bfetch\s*\(\s*(?!API\b)"),
]

PLANTED = {
    "innerHTML": "el.innerHTML = x;",
    "outerHTML": "el.outerHTML = x;",
    "insertAdjacentHTML": "el.insertAdjacentHTML('beforeend', x);",
    "document.write": "document.write(x);",
    "eval": "eval(x);",
    "Function constructor": "const f = new Function('return 1');",
    "setAttribute on*": "el.setAttribute('onclick', x);",
    "setAttribute href/src/style/srcdoc": "el.setAttribute('href', x);",
    "javascript: url": "const u = 'javascript:alert(1)';",
    "data: url": "const u = 'data:text/html,x';",
    "href/src assignment": "a.href = state.url;",
    "handler property": "el.onclick = f;",
    "control or embedding element": "<form action='/x'>",
    "meta refresh or prefetching link": "<meta http-equiv='refresh' content='0;url=/x'>",
    "css request": "body { background: url(/x); }",
    "non-GET fetch method": "fetch(API, { method: 'POST' });",
    "other transport": "new XMLHttpRequest();",
    "inline handler attribute": "<body onload='x()'>",
    "inline style attribute": "<p style='color:red'>",
    "inline script": "<script>run()</script>",
    "external url": "<script src='https://cdn.example/x.js'>",
    "string timer": "setTimeout('run()', 5);",
    "module import": "import x from './x.js';",
    "window.open": "window.open('/api/state');",
    "location navigation": "location.assign('/elsewhere');",
    "image or beacon request": "new Image().src = '/x';",
    "link attribute that sends or leaves": "<a href='#summary' ping='/x'>",
    "fetch of anything but the poll": "fetch('/static/app.js', { method: 'GET' });",
}


CASE_SENSITIVE = {"eval", "Function constructor"}


def violations(text: str) -> list[str]:
    return [
        label for label, rx in GUARDS if re.search(rx, text, 0 if label in CASE_SENSITIVE else re.I)
    ]


def test_every_guard_has_a_planted_positive_control():
    assert set(PLANTED) == {label for label, _ in GUARDS}
    for label, sample in PLANTED.items():
        assert label in violations(sample), f"guard {label!r} misses its planted violation"


def test_guards_pass_on_a_get_fetch_and_textcontent():
    ok = "fetch(API, { method: 'GET', cache: 'no-store' }); node.textContent = x;"
    assert violations(ok) == []


@pytest.mark.parametrize("name", ASSETS)
def test_web_assets_have_no_forbidden_construct(name):
    assert (WEB / name).is_file()
    assert violations((WEB / name).read_text()) == []


@pytest.mark.parametrize("name", ASSETS)
def test_web_assets_meet_the_structural_allowlist(name):
    assert webscan.asset_violations(name, (WEB / name).read_text()) == []


# Bypass shapes (impl review U5 n1, m6; plan 5.2 item 10): each is planted into a copy of the real
# asset text and must turn the allowlist (or the text guards) red for its own reason.
IDX = "index.html"
TAIL = "\n"  # appended after the script's last line: the scan is textual, position is irrelevant
SHAPES: dict[str, tuple[str, str, str, str]] = {
    # name: (asset, old, new, expected label fragment); old "" appends `new`
    "extra button": (IDX, '<div id="init-body">', '<button>x</button><div id="init-body">', "control or embedding"),
    "extra button, uppercase": (IDX, '<div id="init-body">', '<BUTTON>x</BUTTON><div id="init-body">', "control or embedding"),
    "form": (IDX, '<div id="init-body">', '<form action="/x"></form><div id="init-body">', "control or embedding"),
    "link outside the nav": (IDX, '<h2 id="initiatives-h"', '<a href="#summary">x</a><h2 id="initiatives-h"', "outside header nav"),
    "external link in the nav": (IDX, '<a href="#initiatives">', '<a href="https://example.com">', "nav links"),
    "ping on a nav link": (IDX, '<a href="#initiatives">', '<a href="#initiatives" ping="/x">', "not on the allowlist"),
    "ping glued to a quote": (IDX, '<a href="#initiatives">', '<a href="#initiatives"/ping="/x">', "not on the allowlist"),
    "target on a nav link": (IDX, '<a href="#initiatives">', '<a href="#initiatives" target="_blank">', "not on the allowlist"),
    "second select": (IDX, "</select>\n    </label>\n    <label class=\"control check\"", '</select><select id="x"></select>\n    </label>\n    <label class="control check"', "selects are"),
    "second checkbox": (IDX, '<p id="init-hidden"', '<input type="checkbox" id="x"><p id="init-hidden"', "only input"),
    "text input": (IDX, '<p id="init-hidden"', '<input type="text" id="x"><p id="init-hidden"', "only input"),
    "textarea": (IDX, '<p id="init-hidden"', "<textarea></textarea><p id=\"init-hidden\"", "control or embedding"),
    "iframe": (IDX, '<div id="init-body">', '<iframe src="/x"></iframe><div id="init-body">', "control or embedding"),
    "object": (IDX, '<div id="init-body">', '<object data="/x"></object><div id="init-body">', "control or embedding"),
    "embed": (IDX, '<div id="init-body">', '<embed src="/x"><div id="init-body">', "control or embedding"),
    "base": (IDX, "<title>", '<base href="https://example.com/"><title>', "control or embedding"),
    "meta refresh": (IDX, "<title>", '<meta http-equiv="refresh" content="0;url=/x"><title>', "meta refresh"),
    "link prefetch": (IDX, "<title>", '<link rel="prefetch" href="/x"><title>', "prefetching link"),
    "img": (IDX, '<div id="init-body">', '<img src="/x"><div id="init-body">', "<img>"),
    "inline handler": (IDX, '<h2 id="initiatives-h"', '<h2 onclick="x()" id="initiatives-h"', "handler"),
    "script to another path": (IDX, '<script src="/static/app.js" defer>', '<script src="/static/other.js" defer></script><script src="/static/app.js" defer>', "scripts are"),
    "innerHTML": ("initiatives.js", "", "node.innerHTML = x;", "innerHTML"),
    "insertAdjacentHTML": ("initiatives.js", "", "node.insertAdjacentHTML('beforeend', x);", "insertAdjacent"),
    "outerHTML": ("initiatives.js", "", "node.outerHTML = x;", "outerHTML"),
    "document.write": ("initiatives.js", "", "document.write(x);", "document.write"),
    "helper-routed el('button')": ("initiatives.js", "", "const b = ctx.el('button', null, 'go');", "variable or interactive tag"),
    "helper-routed el with a computed tag": ("initiatives.js", "", "const b = ctx.el('but' + 'ton');", "variable or interactive tag"),
    "helper-routed el with a variable": ("initiatives.js", "", "const t = 'a'; const b = ctx.el(t);", "variable or interactive tag"),
    "el aliased": ("initiatives.js", "", "const make = ctx.el; make('button');", "aliased"),
    "createElement with a variable tag": ("initiatives.js", "", "const t = 'a'; document.createElement(t);", "createElement outside"),
    "createElement('button') in app.js": ("app.js", "", "const b2 = document.createElement('button');", "createElement outside"),
    "setAttribute href": ("initiatives.js", "", "node.setAttribute('href', x);", "setAttribute"),
    "setAttribute with a variable name": ("initiatives.js", "", "node.setAttribute(k, x);", "setAttribute"),
    "href assignment": ("initiatives.js", "", "node.href = x;", "navigation property"),
    "ping assignment": ("initiatives.js", "", "node.ping = x;", "navigation property"),
    "ping through brackets": ("initiatives.js", "", "a['ping'] = '/x';", "string-keyed"),
    "href through brackets": ("initiatives.js", "", "a['href'] = '/x';", "string-keyed"),
    "open through a variable": ("initiatives.js", "", "const u = '/x'; open(u);", "open()"),
    "window.open": ("initiatives.js", "", "window.open('/x');", "open()"),
    "window['open']": ("initiatives.js", "", "window['open']('/x');", "global alias"),
    "alias of window": ("initiatives.js", "", "const w = window; w.go();", "used as a value"),
    "globalThis": ("initiatives.js", "", "globalThis.x();", "global alias"),
    "history.pushState": ("initiatives.js", "", "history.pushState(null, '', '/x');", "history"),
    "history.replaceState": ("initiatives.js", "", "window.history.replaceState(null, '', '/x');", "history"),
    "location assignment": ("initiatives.js", "", "location = '/x';", "location"),
    "location.href": ("initiatives.js", "", "window.location.href = '/x';", "location"),
    "location.assign": ("initiatives.js", "", "location.assign('/x');", "location"),
    "document.location": ("initiatives.js", "", "document.location = '/x';", "location"),
    "top.location": ("initiatives.js", "", "top.location = '/x';", "location"),
    "location hash written": ("app.js", "", "window.location.hash = '#x';", "location used"),
    "fetch in initiatives.js": ("initiatives.js", "", "fetch('/x');", "network call"),
    "fetch of a variable": ("initiatives.js", "", "const u = '/x'; fetch(u);", "network call"),
    "aliased fetch": ("initiatives.js", "", "const f = fetch; f('/x');", "network call"),
    "window.fetch": ("initiatives.js", "", "window.fetch('/x');", "network call"),
    "second fetch in app.js": ("app.js", "", "fetch(API + '/x', { method: 'GET' });", "network call"),
    "fetch to another path in app.js": ("app.js", "", "fetch('/x', { method: 'GET' });", "network call"),
    "API reassigned": ("app.js", "", "API = '/x';", "network call"),
    "XMLHttpRequest": ("initiatives.js", "", "new XMLHttpRequest();", "transport"),
    "sendBeacon": ("initiatives.js", "", "navigator.sendBeacon('/x');", "transport"),
    "sendBeacon through brackets": ("initiatives.js", "", "navigator['sendBeacon']('/x');", "transport"),
    "EventSource": ("initiatives.js", "", "new EventSource('/x');", "transport"),
    "WebSocket": ("initiatives.js", "", "new WebSocket('ws://x');", "transport"),
    "Image beacon": ("initiatives.js", "", "new Image().src = '/x';", "transport"),
    "css url": ("style.css", "", "body { background: url(/x); }", "css request"),
    "css import": ("style.css", "", "@import '/x.css';", "css request"),
    "desync: return regex then history": ("initiatives.js", "", "function f(s) { return /'/.test(s); }\nhistory.pushState(null, '', '/x');", "history"),
    "desync: if-head regex then history": ("initiatives.js", "", "if (x) /'/.test(y);\nhistory.pushState(null, '', '/x');", "history"),
    "desync: typeof regex then history": ("initiatives.js", "", "const t = typeof /'/;\nhistory.pushState(null, '', '/x');", "history"),
    "desync: case regex then window.open": ("initiatives.js", "", "switch (k) { case /'/: window.open('/x'); }", "open()"),
    "duplicate href on a nav link": (IDX, '<a href="#initiatives">', '<a href="/api/state" href="#initiatives">', "duplicate attribute"),
    "duplicate script src": (IDX, '<script src="/static/app.js" defer>', '<script src="https://x.example/a.js" src="/static/app.js" defer>', "duplicate attribute"),
    "duplicate link href": (IDX, '<link rel="stylesheet" href="/static/style.css">', '<link rel="stylesheet" href="/x.css" href="/static/style.css">', "duplicate attribute"),
    "ctx['el']('button')": ("initiatives.js", "", "ctx['el']('button');", "string key"),
    "optional ctx?.['el']": ("initiatives.js", "", "ctx?.['el']('button');", "string key"),
    "setAttribute.call": ("initiatives.js", "", "a.setAttribute.call(a, 'href', x);", "setAttribute"),
    "Element.prototype.setAttribute.call": ("initiatives.js", "", "Element.prototype.setAttribute.call(a, 'href', x);", "setAttribute"),
    "(0, eval)": ("initiatives.js", "", "(0, eval)(x);", "eval or Function"),
    "eval aliased": ("initiatives.js", "", "const e = eval; e(x);", "eval or Function"),
    "Function aliased": ("initiatives.js", "", "const F = Function; F('return 1')();", "eval or Function"),
    "css escaped url": ("style.css", "", "body { background: \\75rl(/x); }", "css request"),
    "css src()": ("style.css", "", "body { background: src('/x'); }", "css request"),
    "css image()": ("style.css", "", "body { background: image('/x'); }", "css request"),
}  # fmt: skip


def _plant(asset: str, old: str, new: str) -> str:
    text = (WEB / asset).read_text()
    if not old:
        return text + TAIL + new + TAIL
    assert old in text, f"mutation target missing: {old!r}"
    return text.replace(old, new, 1)


@pytest.mark.parametrize("shape", SHAPES)
def test_each_bypass_shape_turns_the_allowlist_scan_red_for_its_own_reason(shape):
    asset, old, new, why = SHAPES[shape]
    planted = _plant(asset, old, new)
    found = webscan.asset_violations(asset, planted) + violations(planted)
    assert found, f"{shape}: not caught"
    assert any(why.lower() in f.lower() for f in found), (shape, found)


def test_a_comment_or_a_string_that_mentions_a_sink_is_not_a_violation():
    ok = "// open(x) and location = y and history.pushState\nconst t = 'window.open(x) fetch(y)';\nconst r = /'/g;\nd.open = true;\nconst h = window.location.hash.slice(1);"
    assert webscan.js_violations("initiatives.js", ok) == []


def test_a_native_open_property_and_literal_safe_tags_are_accepted():
    ok = "d.open = app.open.has(k); ctx.el('p', null, x); ctx.el(\"span\"); node.setAttribute('aria-current', 'page');"
    assert webscan.js_violations("initiatives.js", ok) == []


# What the text scan cannot see is named in `webscan.BLIND`; each name has one shape that passes the
# scan (the bound), and the run-time inventory in test_router.py covers it. The set is pinned.
BLIND_SHAPES = {
    "key from data": "const k = state.key; node[k] = x;",
    "concatenated key on a non-global object": "obj['hr' + 'ef'] = x;",
    "method call on an element": "node.click(); form.submit(); node.dispatchEvent(ev);",
    "clone of an existing element": "const c = nav.cloneNode(true);",
}
BLIND_NAMES = {
    "key from data",
    "concatenated key on a non-global object",
    "method call on an element",
    "clone of an existing element",
}


def test_the_blind_list_is_exactly_the_pinned_set_and_every_entry_has_a_shape_and_a_net():
    assert set(webscan.BLIND) == BLIND_NAMES == set(BLIND_SHAPES)
    assert all(webscan.BLIND.values())


@pytest.mark.parametrize("shape", sorted(BLIND_SHAPES))
def test_the_shapes_a_text_scan_cannot_see_are_still_named_as_blind(shape):
    assert webscan.js_violations("initiatives.js", BLIND_SHAPES[shape]) == [], shape


@pytest.mark.parametrize("shape", ["self.fetch('/x');", "self.open('/x');", "self.history.go(1);", "self['x'] = 1;"])
def test_self_aliases_are_caught_not_blind(shape):
    assert webscan.js_violations("initiatives.js", shape) != [], shape


@pytest.mark.parametrize("src", ["const s = 'abc;\nhistory.pushState();", "const t = `abc", "/* never closed", "const r = /abc\nx;", "const r = /ab"])
def test_the_scanner_fails_loudly_when_it_ends_inside_an_open_construct(src):
    with pytest.raises(webscan.ScanDesync):
        webscan.split_js(src)


def test_regex_after_a_keyword_or_an_if_head_keeps_the_scanner_in_sync():
    code, bare = webscan.split_js("function f(s) { return /'/.test(s); }\nif (x) /'/.test(y);\nconst d = (a + b) / 2; const q = 'x';")
    assert len(code) == len(bare) and "' '" in bare and "/'/" not in bare


def test_app_uses_the_required_mechanisms():
    js = (WEB / "app.js").read_text()
    assert "AbortController" in js and "visibilitychange" in js and "textContent" in js
    assert re.search(r"TIMEOUT_MS\s*=\s*8000", js)


# ---------------------------------------------------------------------------- fixtures

NAMES = ("clear", "problems", "unreadable", "stale", "kinds", "kinds_unreadable")


def _load(name):
    return json.loads((FIX / f"state_{name}.json").read_text())


def _shape(snap):
    area = snap["areas"][0]
    return set(snap), set(area)


@pytest.mark.parametrize("name", NAMES)
def test_fixture_conforms_to_golden_schema(name):
    golden, snap = _load("golden"), _load(name)
    assert _shape(snap) == _shape(golden)
    assert snap["schemaVersion"] == golden["schemaVersion"] and snap["pollS"] == golden["pollS"]
    assert [a["id"] for a in snap["areas"]] == list(AREA_ORDER)
    gfinding = golden["areas"][0]["findings"][0]
    for area in snap["areas"]:
        assert area["state"] in {"clear", "problems", "unreadable"}
        assert area["count"] == sum(1 for f in area["findings"] if f["cause"] is None) + len(
            area["notices"]
        )
        for f in area["findings"]:
            assert set(f) - {"paths"} == set(gfinding)
            if "paths" in f:  # optional, graph-drift only: a list of strings
                assert f["kind"] == "graph-drift"
                assert isinstance(f["paths"], list) and all(isinstance(x, str) for x in f["paths"])
            assert f["kind"] in FINDING_KINDS and f["area"] == area["id"]
            assert re.fullmatch(r"[0-9a-f]{12}", f["id"])
            assert f["cause"] is None or area["id"] == "health"
        for n in area["notices"]:
            assert set(n) == {"source", "text"} and any(r in n["text"] for r in REASON_CLASSES)
        if area["state"] == "clear":
            assert not area["findings"] and not area["notices"]


def test_fixture_semantics():
    assert all(not a["findings"] for a in _load("clear")["areas"])
    assert _load("stale")["stale"] is True and _load("stale")["ageS"] > MAX_AGE_S
    assert [a["state"] for a in _load("unreadable")["areas"]][:2] == ["unreadable"] * 2
    waiting = _load("problems")["areas"][0]
    assert len(waiting["findings"]) > 8  # exercises "N more"


# ---------------------------------------------------------------------------- browser harness

CSP = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"


def _chrome() -> str | None:
    found = sorted(
        glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome"))
    )
    return (
        os.environ.get("DASHBOARD_TEST_CHROME")
        or (found[-1] if found else None)
        or shutil.which("chromium")
        or shutil.which("google-chrome")
    )


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.web = WEB  # a test may point this at a scratch copy of web/
        self.mode = "clear"  # a fixture name, "503", or "hang"
        self.requests: list[tuple[str, str]] = []
        self.release = threading.Event()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _route(self):
        self.server.requests.append((self.command, self.path))
        if self.path == "/blank":
            return self._send(200, b"<!DOCTYPE html><title>blank</title>", "text/html")
        if self.path == "/":
            return self._send(
                200, (self.server.web / "index.html").read_bytes(), "text/html; charset=utf-8"
            )
        if (
            self.path.startswith("/static/")
            and self.path[8:] in ASSETS
            and (self.server.web / self.path[8:]).is_file()
        ):
            ctype = {"js": "text/javascript", "css": "text/css", "html": "text/html"}[
                self.path.rsplit(".", 1)[1]
            ]
            return self._send(200, (self.server.web / self.path[8:]).read_bytes(), ctype)
        if self.path == "/api/state":
            mode = self.server.mode
            if mode == "hang":
                self.server.release.wait(30)
                return
            if isinstance(mode, dict):  # an in-test snapshot
                return self._send(200, json.dumps(mode).encode(), "application/json")
            if mode == "503":
                return self._send(503, b"{}", "application/json")
            return self._send(200, (FIX / f"state_{mode}.json").read_bytes(), "application/json")
        self._send(404, b"nope", "text/plain")

    do_GET = _route

    def do_POST(self):
        self.server.requests.append((self.command, self.path))
        self._send(405, b"no", "text/plain")


class _WS:
    """Just enough RFC 6455 client for the DevTools protocol."""

    def __init__(self, url: str):
        m = re.match(r"ws://([^:/]+):(\d+)(/.*)", url)
        host, port, path = m.group(1), int(m.group(2)), m.group(3)
        self.sock = socket.create_connection((host, port), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            (
                f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ).encode()
        )
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        assert b" 101 " in buf.split(b"\r\n")[0]
        self.buf = buf.split(b"\r\n\r\n", 1)[1]

    def _read(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send(self, text: str):
        data = text.encode()
        head = bytearray([0x81])
        if len(data) < 126:
            head.append(0x80 | len(data))
        elif len(data) < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", len(data))
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", len(data))
        mask = os.urandom(4)
        self.sock.sendall(bytes(head) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def recv(self) -> str:
        payload = b""
        while True:
            b0, b1 = self._read(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            payload += self._read(n)
            if b0 & 0x80:
                return payload.decode()


class Browser:
    def __init__(self, exe: str, base: str, width=1366, height=640):
        self.profile = tempfile.mkdtemp(prefix="dash-chrome-")
        self.proc = subprocess.Popen(
            [
                exe,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--remote-debugging-port=0",
                f"--user-data-dir={self.profile}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        url = None
        for line in self.proc.stderr:
            m = re.search(r"DevTools listening on (ws://\S+)", line)
            if m:
                url = m.group(1)
                break
        assert url, "chromium did not start"
        self.ws = _WS(url)
        self.n = 0
        self.events: list[dict] = []
        tid = self.call("Target.createTarget", {"url": "about:blank"})["targetId"]
        self.sid = self.call("Target.attachToTarget", {"targetId": tid, "flatten": True})[
            "sessionId"
        ]
        for dom in ("Page", "Runtime", "Log"):
            self.call(f"{dom}.enable", sess=True)
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
            sess=True,
        )
        self.base = base

    def call(self, method, params=None, sess=False):
        self.n += 1
        msg = {"id": self.n, "method": method, "params": params or {}}
        if sess:
            msg["sessionId"] = self.sid
        self.ws.send(json.dumps(msg))
        while True:
            reply = json.loads(self.ws.recv())
            if reply.get("id") == self.n:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply.get("result", {})
            self.events.append(reply)

    def js(self, expr):
        r = self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
            sess=True,
        )
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def goto(self, path="/"):
        # Fire and forget: Chromium answers Page.navigate late on this host; poll the page instead.
        self.n += 1
        self.ws.send(
            json.dumps(
                {
                    "id": self.n,
                    "method": "Page.navigate",
                    "sessionId": self.sid,
                    "params": {"url": self.base + path},
                }
            )
        )

    def wait(self, expr, timeout=6.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.js(expr):
                return True
            time.sleep(0.05)
        return False

    def key(self, key, code, text=""):
        for typ in ("keyDown", "keyUp"):
            self.call(
                "Input.dispatchKeyEvent",
                {"type": typ, "key": key, "code": code, "text": text if typ == "keyDown" else ""},
                sess=True,
            )

    def console_problems(self) -> list[str]:
        # drain pending events without blocking
        self.ws.sock.settimeout(0.2)
        try:
            while True:
                self.events.append(json.loads(self.ws.recv()))
        except (TimeoutError, socket.timeout):
            pass
        finally:
            self.ws.sock.settimeout(30)
        out = []
        for e in self.events:
            if (
                e.get("method") == "Log.entryAdded"
                and e["params"]["entry"]["level"] == "error"
                and not e["params"]["entry"].get("url", "").endswith("/favicon.ico")
            ):
                out.append(e["params"]["entry"]["text"])
            if e.get("method") == "Runtime.exceptionThrown":
                out.append(str(e["params"]["exceptionDetails"].get("text")))
        return out

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.profile, ignore_errors=True)


needs_chrome = pytest.mark.skipif(_chrome() is None, reason="no Chromium on this host")


@pytest.fixture(scope="module")
def _shared():
    # One Chromium per module: its first navigation takes ~25 s on this host (WSL), later ones
    # are instant.
    server = _Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    browser = Browser(_chrome(), f"http://127.0.0.1:{server.server_address[1]}")
    browser.goto("/nonexistent")
    assert browser.wait(
        "document.readyState === 'complete' && location.pathname === '/nonexistent'", timeout=90
    )
    # Warm the page itself too (its scripts and styles): the first render can take longer than a test waits.
    browser.goto("/")
    assert browser.wait("document.getElementById('updated') && document.getElementById('updated').textContent !== 'never'", timeout=90)
    try:
        yield server, browser
    finally:
        server.release.set()
        browser.close()
        server.shutdown()
        server.server_close()


@pytest.fixture()
def rig(_shared):
    server, browser = _shared
    server.release.set()  # free a handler left hanging by the previous test
    server.release = threading.Event()
    server.mode = "clear"
    browser.goto("/blank")
    assert browser.wait("location.pathname === '/blank' && document.readyState === 'complete'")
    server.requests.clear()
    browser.events.clear()
    yield server, browser


def _open(rig, mode):
    server, b = rig
    server.mode = mode
    b.goto("/")
    assert b.wait(
        "document.querySelectorAll('.area').length === 3 && document.getElementById('updated').textContent !== 'never'"
    ), "page never rendered"
    return server, b


def _count(b, sel):
    return b.js(f"document.querySelectorAll({json.dumps(sel)}).length")


def _texts(b, sel):
    return b.js(f"[...document.querySelectorAll({json.dumps(sel)})].map(e => e.textContent)")


def _reload_data(b):
    b.js("document.dispatchEvent(new Event('visibilitychange'))")


@needs_chrome
def test_clear_shows_no_alarm_and_fits_one_screen(rig):
    _, b = _open(rig, "clear")
    assert _count(b, ".problem, .chip, .finding") == 0
    assert _texts(b, ".nothing") == ["Nothing to report"] * 3
    assert b.js("document.getElementById('banner').hidden") is True
    assert _texts(b, "h2:not(#initiatives-h)") == [AREA_TITLES[a] for a in AREA_ORDER]  # page 2 has its own (hidden) heading
    # No red/amber/any hue anywhere in main: every colour is neutral (channels within 40 of each other).
    colours = b.js(
        "[...document.querySelectorAll('main *')].map(e => getComputedStyle(e).color + '|' + getComputedStyle(e).backgroundColor + '|' + getComputedStyle(e).borderLeftColor + '|' + getComputedStyle(e).borderBottomColor + '|' + getComputedStyle(e).borderTopColor)"
    )
    for pair in colours:
        for c in pair.split("|"):
            nums = [int(x) for x in re.findall(r"\d+", c)[:3]]
            assert max(nums) - min(nums) < 40, f"coloured element {c}"
    assert b.js("innerWidth") == 1366
    assert b.js("document.scrollingElement.scrollHeight <= innerHeight") is True
    assert b.console_problems() == []


@needs_chrome
def test_clear_coverage_line_is_drill_down_only(rig):
    _, b = _open(rig, "clear")
    assert _count(b, "details.drill:not([open])") == 1
    assert b.js("document.querySelector('.drill').open") is False
    assert "Needs recorded on 0 of 3" in _texts(b, ".drill .coverage")[0]


@needs_chrome
def test_problems_render_order_chips_rows_and_more(rig):
    _, b = _open(rig, "problems")
    assert b.js("[...document.querySelectorAll('section.area')].map(s => s.dataset.area)") == list(
        AREA_ORDER
    )
    assert b.js("[...document.querySelectorAll('.chip')].map(c => c.textContent)") == [
        "10",
        "2",
        "1",
    ]  # caused finding not counted
    waiting_rows = b.js(
        "document.querySelectorAll('section[data-area=waiting] > ul.findings > li').length"
    )
    assert waiting_rows == 8
    assert (
        b.js("document.querySelector('section[data-area=waiting] .drill > summary').textContent")
        == "2 more"
    )
    assert (
        b.js("document.querySelectorAll('section[data-area=waiting] .drill li.finding').length")
        == 2
    )
    assert b.js("document.querySelectorAll('li.finding.caused').length") == 1
    assert _count(b, ".nothing") == 0
    assert b.console_problems() == []


@needs_chrome
def test_finding_drills_down_by_keyboard_with_visible_focus(rig):
    _, b = _open(rig, "problems")
    b.js("document.querySelector('section[data-area=waiting] .finding details > summary').focus()")
    b.key("Enter", "Enter", "\r")
    assert b.wait("document.querySelector('section[data-area=waiting] .finding details').open")
    text = b.js("document.querySelector('section[data-area=waiting] .finding details dl').textContent")
    assert "u1" in text and "docs/plans/x-coordination.md" in text and "coordination" in text
    # focus ring: Chromium draws :focus-visible for keyboard-initiated focus; our rule gives 3px
    width = b.js("getComputedStyle(document.activeElement).outlineWidth")
    assert width == "3px"
    # area drill-down expands to the rest of the list
    b.js("document.querySelector('section[data-area=waiting] .drill > summary').focus()")
    b.key("Enter", "Enter", "\r")
    assert b.wait("document.querySelector('section[data-area=waiting] .drill').open")
    assert (
        b.js("document.querySelector('section[data-area=execution] .drill > summary').textContent")
        == "Coverage"
    )


@needs_chrome
def test_open_details_survive_a_rerender_and_unchanged_data_keeps_dom(rig):
    server, b = _open(rig, "problems")
    b.js("document.querySelector('section[data-area=waiting] .finding details').open = true")
    b.js("window.__marker = document.querySelector('section[data-area=waiting]')")
    _reload_data(b)
    time.sleep(0.5)
    assert (
        b.js("window.__marker === document.querySelector('section[data-area=waiting]')") is True
    )  # no re-render
    server.mode = "stale"  # same first finding, different surroundings -> real re-render
    _reload_data(b)
    assert b.wait("!document.getElementById('banner').hidden")
    assert b.js("document.querySelector('section[data-area=waiting] .finding details').open") is True


@needs_chrome
def test_unreadable_areas_show_a_problem_notice_never_nothing(rig):
    _, b = _open(rig, "unreadable")
    notices = _texts(b, ".notice.problem > details > summary")
    assert notices == ["\u25b2 Urgent Cannot read coordination graph-unreadable"] * 2
    assert _count(b, ".nothing") == 0
    assert b.js("[...document.querySelectorAll('.chip')].map(c => c.textContent)") == [
        "1",
        "1",
        "1",
    ]
    assert b.console_problems() == []


@needs_chrome
def test_stale_snapshot_shows_alert_banner_and_hides_nothing_lines(rig):
    _, b = _open(rig, "stale")
    assert b.js("document.getElementById('banner').hidden") is False
    assert b.js("document.getElementById('banner').getAttribute('role')") == "alert"
    assert "out of date" in b.js("document.querySelector('#banner summary').textContent")
    assert _count(b, ".nothing") == 0
    assert _texts(b, "section[data-area=execution] > p") == ["Status not current"]


@needs_chrome
def test_failed_fetch_shows_banner_and_no_all_clear(rig):
    _, b = _open(rig, "clear")
    server, _ = rig
    server.mode = "503"
    _reload_data(b)
    assert b.wait("!document.getElementById('banner').hidden")
    assert "server answered 503" in b.js("document.querySelector('#banner summary').textContent")
    assert _count(b, ".nothing") == 0  # a clear page must not outlive a failed fetch
    server.mode = "clear"
    _reload_data(b)  # recovery
    assert b.wait("document.getElementById('banner').hidden")
    assert _count(b, ".nothing") == 3


@needs_chrome
def test_first_load_failure_shows_banner_and_no_data(rig):
    server, b = rig
    server.mode = "503"
    b.goto("/")
    assert b.wait("!document.getElementById('banner').hidden")
    assert _count(b, ".nothing") == 0 and _count(b, ".chip") == 0
    assert set(_texts(b, "section.area > p")) == {"No data"}


@needs_chrome
def test_never_resolving_fetch_shows_banner_by_8s(rig):
    server, b = rig
    server.mode = "hang"
    t0 = time.monotonic()
    b.goto("/")
    assert b.js("1")  # page navigated
    assert b.wait(
        "document.getElementById('banner') && !document.getElementById('banner').hidden", timeout=11
    )
    elapsed = time.monotonic() - t0
    assert 7.0 <= elapsed <= 10.5, elapsed
    assert "no answer within 8 s" in b.js("document.querySelector('#banner summary').textContent")
    assert _count(b, ".nothing") == 0


@needs_chrome
def test_visibilitychange_refetches_immediately_and_only_get_is_sent(rig):
    server, b = _open(rig, "clear")
    before = [r for r in server.requests if r[1] == "/api/state"]
    _reload_data(b)
    time.sleep(0.6)
    after = [r for r in server.requests if r[1] == "/api/state"]
    assert len(after) == len(before) + 1  # well inside the 10 s poll
    assert {m for m, _ in server.requests} == {"GET"}
    assert {p for _, p in server.requests} <= {
        "/",
        "/api/state",
        "/static/app.js",
        "/static/guidance.js",
        "/static/initiatives.js",
        "/static/style.css",
        "/favicon.ico",
    }
    assert b.console_problems() == []  # also proves the CSP (no inline script/style) is honoured


# ---------------------------------------------------------------------------- hardening (analyst D6)


def _snap(name="clear"):
    return json.loads((FIX / f"state_{name}.json").read_text())


def _area(snap, id):
    return next(a for a in snap["areas"] if a["id"] == id)


def _break_empty(s):
    s["areas"] = []


def _break_missing(s):
    s["areas"] = s["areas"][:1]


def _break_dup(s):
    s["areas"][1]["id"] = "waiting"


def _break_state(s):
    s["areas"][0]["state"] = "weird"
    s["areas"][0]["notices"] = [{"source": "coordination", "text": "graph-unreadable"}]


def _break_extra_area(s):
    s["areas"].append(dict(s["areas"][0], id="extra"))


def _break_unreadable_no_notice(s):
    s["areas"][0]["state"] = "unreadable"


def _break_problems_no_findings(s):
    s["areas"][0]["state"] = "problems"


def _break_clear_with_notice(s):
    s["areas"][0]["notices"] = [{"source": "coordination", "text": "graph-unreadable"}]


def _break_count_problems(s):
    s["areas"][0]["state"] = "problems"
    s["areas"][0]["count"] = 2
    s["areas"][0]["findings"] = [dict(_area(_snap("problems"), "waiting")["findings"][0])]


def _break_count(s):
    s["areas"][0]["count"] = 3


def _break_age_null(s):
    s["ageS"] = None


def _break_age_negative(s):
    s["ageS"] = -5


def _break_age_string(s):
    s["ageS"] = "NaN"


def _break_findings_object(s):
    s["areas"][0]["findings"] = {"slice": 1}


def _break_detail_null(s):
    s["areas"][0]["state"] = "problems"
    s["areas"][0]["count"] = 1
    s["areas"][0]["findings"] = [
        dict(_area(_snap("problems"), "waiting")["findings"][0], detail=None)
    ]


BREAKS = [
    _break_empty, _break_missing, _break_dup, _break_state, _break_extra_area, _break_unreadable_no_notice,
    _break_problems_no_findings, _break_clear_with_notice, _break_count, _break_count_problems, _break_age_null,
    _break_age_negative, _break_age_string, _break_findings_object, _break_detail_null,
]  # fmt: skip


@needs_chrome
@pytest.mark.parametrize("brk", BREAKS, ids=lambda f: f.__name__[7:])
def test_contract_violation_is_an_unexpected_reply_never_an_all_clear(rig, brk):
    server, b = rig
    snap = _snap("clear")
    brk(snap)
    server.mode = snap
    b.goto("/")
    assert b.wait("!document.getElementById('banner').hidden")
    assert "unexpected reply" in b.js("document.querySelector('#banner summary').textContent")
    assert _count(b, ".nothing") == 0 and _count(b, ".chip") == 0
    assert set(_texts(b, "section.area > p")) == {"No data"}


@needs_chrome
def test_a_violation_after_good_data_replaces_the_old_all_clear(rig):
    server, b = _open(rig, "clear")
    assert _count(b, ".nothing") == 3
    bad = _snap("clear")
    bad["areas"] = []
    server.mode = bad
    _reload_data(b)
    assert b.wait("!document.getElementById('banner').hidden")
    assert (
        _count(b, ".nothing") == 0
    )  # the previous snapshot's lines are gone, not left under the banner


@needs_chrome
def test_old_age_with_stale_false_is_still_not_current(rig):
    server, b = rig
    snap = _snap("clear")
    snap["ageS"] = 99999
    server.mode = snap
    b.goto("/")
    assert b.wait("!document.getElementById('banner').hidden")
    assert "out of date" in b.js("document.querySelector('#banner summary').textContent")
    assert _count(b, ".nothing") == 0


@needs_chrome
# Known surviving mutant (accepted, defence in depth): deleting the try/catch around render() in
# app.js. valid() rejects everything that could make render throw, so no snapshot reaches it.
def test_poll_interval_is_clamped(rig):
    server, b = rig
    snap = _snap("clear")
    snap["pollS"] = 0.01
    server.mode = snap
    b.goto("/")
    assert b.wait("document.getElementById('updated').textContent !== 'never'")
    time.sleep(2.0)
    assert len([r for r in server.requests if r[1] == "/api/state"]) == 1  # not a flood


@needs_chrome
def test_hostile_content_is_inert_text(rig):
    server, b = rig
    evil = '<script>window.__pwn=1</script><img src=x onerror="window.__pwn=2">javascript:alert(1)\u202e'
    snap = _snap("problems")
    f = _area(snap, "waiting")["findings"][0]
    f["title"] = evil
    f["detail"] = {"__proto__": evil, "constructor": evil, "toString": evil, "x" * 600: "y" * 600}
    f["source"] = evil
    server.mode = snap
    b.goto("/")
    assert b.wait("document.querySelectorAll('.finding').length > 0")
    b.js("document.querySelector('section[data-area=waiting] .finding details').open = true")
    assert b.js("window.__pwn === undefined") is True
    assert b.js("document.querySelectorAll('img, iframe, object, embed, main script').length") == 0
    assert evil in _texts(b, "section[data-area=waiting] summary")[0]
    assert (
        b.js(
            "document.querySelector('section[data-area=waiting] dl').textContent.includes('<script>')"
        )
        is True
    )
    assert b.console_problems() == []


@needs_chrome
def test_focus_survives_a_rerender_without_scrolling(rig):
    server, b = _open(rig, "problems")
    b.js(
        "document.querySelectorAll('section[data-area=waiting] .finding details').forEach(d => { d.open = true })"
    )
    time.sleep(0.3)  # let the toggle events record the open state
    assert (
        b.js("document.scrollingElement.scrollHeight > innerHeight + 100") is True
    )  # the page scrolls
    key = b.js("document.querySelector('section[data-area=health] .finding details').dataset.key")
    b.js(
        "document.querySelector('section[data-area=health] .finding details > summary').focus({preventScroll: true})"
    )
    b.js("window.scrollTo(0, 0)")
    assert b.js(
        "document.querySelector('section[data-area=health] .finding details').getBoundingClientRect().top > innerHeight"
    )
    snap = _snap("problems")
    _area(snap, "waiting")["findings"][0]["title"] = (
        "A changed question"  # a different area changes
    )
    server.mode = snap
    _reload_data(b)
    assert b.wait(
        "document.querySelector('section[data-area=waiting] summary .lead').textContent === 'A changed question'"
    )
    assert b.js("document.activeElement.parentElement.dataset.key") == key
    assert b.js("window.scrollY") == 0  # focus came back without yanking the view


# ---------------------------------------------------------------------------- against the real server


@pytest.fixture()
def real(_shared):
    """The real `DashboardServer` (routes, headers, CSP) over the real `compose` and fake checks."""
    from dashboard.compose import compose
    from dashboard.model import CheckResult
    from dashboard.server import DashboardServer
    from tests.fakes import FakeCheck, finding

    _, b = _shared
    now = time.monotonic()
    checks = {
        "coordination": FakeCheck("coordination", areas=("waiting", "execution")),
        "falkordb-dev": FakeCheck("falkordb-dev"),
    }

    class Store:
        results: dict = {}

        def latest(self):
            return dict(self.results)

        def sources(self):
            return checks

    store = Store()
    store.results = {s: CheckResult(s, now, (), None) for s in checks}
    server = DashboardServer(("127.0.0.1", 0), store, compose)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    saved = b.base
    b.base = f"http://127.0.0.1:{server.server_address[1]}"
    b.goto("/blank")
    assert b.wait("document.readyState === 'complete'")
    b.events.clear()
    try:
        yield store, b, now, CheckResult, finding
    finally:
        b.base = saved
        server.shutdown()
        server.server_close()


@needs_chrome
def test_real_server_clear_page_renders_with_real_headers_and_clean_console(real):
    store, b, *_ = real
    b.goto("/")
    assert b.wait("document.querySelectorAll('.nothing').length === 3")
    csp = b.js("fetch('/').then(r => r.headers.get('content-security-policy'))")
    assert csp and "default-src 'self'" in csp
    assert _count(b, ".problem, .chip, .finding") == 0
    assert b.js("document.scrollingElement.scrollHeight <= innerHeight") is True
    assert b.console_problems() == []


@needs_chrome
def test_real_compose_problem_and_stale_snapshots_pass_the_page_contract(real):
    store, b, now, CheckResult, finding = real
    store.results["falkordb-dev"] = CheckResult(
        "falkordb-dev", now, (finding("falkordb-dev", title="falkordb-dev is unhealthy"),), None
    )
    b.goto("/")
    assert b.wait("document.querySelectorAll('.finding').length === 1")
    assert b.js("document.getElementById('banner').hidden") is True
    store.results["falkordb-dev"] = CheckResult(
        "falkordb-dev", now - 120, (), None
    )  # a dead poller
    _reload_data(b)
    assert b.wait(
        "!document.getElementById('banner').hidden || document.querySelectorAll('.notice').length > 0"
    )
    assert _count(b, ".nothing") == 0 or not b.js("document.getElementById('banner').hidden")
    assert "unexpected reply" not in b.js("document.querySelector('#banner summary').textContent")
    assert b.console_problems() == []


def test_placeholder_headings_match_the_real_area_titles():
    js = (WEB / "app.js").read_text()
    found = dict(re.findall(r"placeholderArea\('(\w+)', '([^']+)'", js))
    assert found == dict(AREA_TITLES)


def test_fixture_titles_match_the_real_area_titles():
    for name in NAMES:
        assert {a["id"]: a["title"] for a in _load(name)["areas"]} == dict(AREA_TITLES)


@needs_chrome
def test_heading_is_the_title_only_and_the_count_is_exposed_separately(rig):
    _, b = _open(rig, "problems")
    assert _texts(b, "h2:not(#initiatives-h)") == [AREA_TITLES[a] for a in AREA_ORDER]  # no count glued on
    assert b.js("document.querySelectorAll('h2 .chip, h2 *').length") == 0
    chips = b.js(
        "[...document.querySelectorAll('.chip')].map(c => [c.getAttribute('role'), c.getAttribute('aria-label'), c.closest('section').getAttribute('aria-describedby') === c.id])"
    )
    assert chips == [
        ["img", "10 problems, 8 urgent", True],
        ["img", "2 problems, 1 urgent", True],
        ["img", "1 problem, 1 urgent", True],
    ]


# ---------------------------------------------------------------------------- restyle R1 (FR-13, FR-14)

import math  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
import gen_fixtures  # noqa: E402

PATHISH = re.compile(r"\S*/\S*/\S*|\S+/\S+\.[A-Za-z0-9]{1,8}\b")

# The test's own oracle for urgency (independent of app.js): kind -> tier.
EXPECTED_TIER = {
    "question": "Urgent",
    "service-unhealthy": "Urgent",
    "graph-drift": "Urgent",
    "test-seams-enabled": "Urgent",
    "spend-warning": "Urgent",
    "spend-unknown": "Urgent",
    "unplanned-requirement": "Routine",
    "needs-changes": "Routine",
    "blocked-unit": "Routine",
    "blocked-item": "Routine",
}
GLYPH = {"Urgent": "\u25b2", "Routine": "\u25cb"}
# kind -> detail keys whose full value must appear on the secondary line
SECONDARY_KEYS = {
    "question": ("unit", "ledger"),
    "unplanned-requirement": ("requirement",),
    "needs-changes": ("review",),
    "blocked-unit": ("unit", "waiting on"),
    "blocked-item": ("ref", "waiting on"),
    "graph-drift": ("count",),
    "service-unhealthy": ("reason",),
    "test-seams-enabled": ("hint",),
}
# kinds with everything the closed row must say, the total included, in the title itself
TITLE_ONLY = {"spend-warning", "spend-unknown"}


@pytest.mark.parametrize("name,unreadable", [("kinds", False), ("kinds_unreadable", True)])
def test_kinds_fixtures_are_exactly_what_the_real_checks_produce_now(name, unreadable):
    assert (FIX / f"state_{name}.json").read_text(encoding="utf-8") == gen_fixtures.render(
        unreadable
    ), f"state_{name}.json is stale: run `python tests/gen_fixtures.py` and review the diff"


def test_kinds_fixture_covers_every_finding_kind_and_a_notice():
    snap = _load("kinds")
    kinds = {f["kind"] for a in snap["areas"] for f in a["findings"]}
    assert kinds == set(EXPECTED_TIER)
    assert set(FINDING_KINDS) == kinds | {
        "source-unreadable"
    }  # that one reaches the page as a notice
    assert any(a["notices"] for a in snap["areas"])
    assert any(f["cause"] for a in snap["areas"] for f in a["findings"])
    assert max(len(a["findings"]) for a in snap["areas"]) > 8  # exercises "N more"


def _rows(b):
    return b.js(
        """[...document.querySelectorAll('li.finding, li.notice')].map(li => ({
          area: li.closest('section').dataset.area, kind: li.dataset.kind || 'notice', id: li.dataset.id || null,
          caused: li.classList.contains('caused'),
          tier: li.querySelector('.tier').textContent,
          lead: li.querySelector('.lead').textContent,
          secondary: li.querySelector('.secondary') ? li.querySelector('.secondary').textContent : null,
          text: li.textContent,
        }))"""
    )


@needs_chrome
def test_urgent_and_routine_differ_by_text_glyph_and_position_not_colour(rig):
    server, b = _open(rig, "kinds")
    b.call(
        "Emulation.setEmulatedVisionDeficiency", {"type": "achromatopsia"}, sess=True
    )  # colour removed
    try:
        rows = _rows(b)
        assert rows
        for r in rows:
            want = (
                "Urgent"
                if r["kind"] == "notice"
                else ("Routine" if r["caused"] else EXPECTED_TIER[r["kind"]])
            )
            assert r["tier"] == f"{GLYPH[want]} {want}", r
        for area in ("waiting", "execution", "health"):
            seq = [r for r in rows if r["area"] == area and not r["caused"]]
            tiers = [r["tier"].split()[-1] for r in seq]
            assert tiers == sorted(tiers, key=["Urgent", "Routine"].index), (
                area,
                tiers,
            )  # urgent first
        # a caused finding sits directly under its root and is muted
        health = [r for r in rows if r["area"] == "health" and r["kind"] != "notice"]
        i = next(i for i, r in enumerate(health) if r["caused"])
        assert (
            health[i - 1]["kind"] == "service-unhealthy" and "falkordb-dev" in health[i - 1]["lead"]
        )
        caused = b.js("getComputedStyle(document.querySelector('li.caused .lead')).color")
        for other in ("li.tier-urgent:not(.caused) .lead", "li.tier-routine:not(.caused) .lead"):
            assert caused != b.js(f"getComputedStyle(document.querySelector('{other}')).color"), (
                other
            )
        # the cap applies after sorting: waiting shows all 6 urgent rows before "N more"
        waiting_visible = b.js(
            "[...document.querySelectorAll('section[data-area=waiting] > ul.findings > li')].map(l => l.querySelector('.tier').textContent)"
        )
        assert len(waiting_visible) == 8 and waiting_visible.count("\u25b2 Urgent") == 6
    finally:
        b.call("Emulation.setEmulatedVisionDeficiency", {"type": "none"}, sess=True)


@needs_chrome
def test_every_row_leads_short_with_the_full_path_or_ref_secondary(rig):
    server, b = _open(rig, "kinds")
    snap = _load("kinds")
    by_id = {f["id"]: f for a in snap["areas"] for f in a["findings"]}
    rows = _rows(b)
    assert len(rows) == sum(len(a["findings"]) + len(a["notices"]) for a in snap["areas"])
    for r in rows:
        assert 0 < len(r["lead"]) <= 80 and not PATHISH.search(r["lead"]), r
        assert r["kind"] in ("question", "notice") or "/" not in r["lead"], (
            r
        )  # only prose may hold a slash
        if r["kind"] in TITLE_ONLY:
            assert (r["lead"], r["secondary"]) == (by_id[r["id"]]["title"], None), r
            continue
        assert r["secondary"], r
        if r["kind"] == "notice":
            assert r["lead"].startswith("Cannot read ") and ": " not in r["lead"]
            continue
        f = by_id[r["id"]]
        for key in SECONDARY_KEYS[f["kind"]]:
            assert f["detail"][key] in r["secondary"], (
                f["kind"],
                key,
            )  # full value, never truncated
    # each repeated label carries the short subject, so a column of them can be scanned
    for r in rows:
        if r["kind"] == "needs-changes":
            stem = by_id[r["id"]]["detail"]["review"].rsplit("/", 1)[-1].removesuffix(".md")
            assert r["lead"] == f"Review needs changes \u00b7 {stem}"[:80], r
        if r["kind"] in ("blocked-unit", "blocked-item"):
            d = by_id[r["id"]]["detail"]
            assert r["lead"] == f"Blocked work \u00b7 {d.get('unit') or d.get('ref')}", r
    # the long path survives unaltered next to a short lead
    long = next(r for r in rows if r["kind"] == "unplanned-requirement")
    stem = by_id[long["id"]]["detail"]["requirement"].rsplit("/", 1)[-1].removesuffix(".md")
    text = f"Requirement has no plan \u00b7 {stem}"
    assert long["lead"] == (text if len(text) <= 80 else text[:79] + "\u2026")
    assert long["secondary"].endswith(".md")
    assert len(long["secondary"]) > 80


@needs_chrome
def test_unrecognised_shapes_fall_back_to_the_full_title_never_a_blank_row(rig):
    server, b = rig
    snap = _load("kinds")
    waiting = _area(snap, "waiting")
    req = next(f for f in waiting["findings"] if f["kind"] == "unplanned-requirement")
    req["detail"] = {"req": req["detail"]["requirement"]}  # a renamed key
    odd = next(f for f in waiting["findings"] if f["kind"] == "needs-changes")
    odd["kind"] = "brand-new-kind"  # a kind the page does not know
    server.mode = snap
    b.goto("/")
    assert b.wait("document.querySelectorAll('li.finding').length > 0")
    rows = {r["id"]: r for r in _rows(b)}
    r = rows[req["id"]]
    assert r["lead"] == req["title"] and r["secondary"] is None and r["tier"].endswith("Routine")
    o = rows[odd["id"]]
    assert o["lead"] == odd["title"] and o["tier"] == "\u25b2 Urgent"  # unknown kind fails loud
    assert b.js("[...document.querySelectorAll('.lead')].every(e => e.textContent.trim() !== '')")


@needs_chrome
def test_a_clear_area_shows_no_tier_label_glyph_or_accent(rig):
    _, b = _open(rig, "clear")
    assert _count(b, ".tier, .chip, .secondary, .notice") == 0
    text = b.js("document.body.textContent")
    assert (
        "\u25b2" not in text
        and "\u25cb" not in text
        and "Urgent" not in text
        and "Routine" not in text
    )


# ---- contrast, chroma, typography ----

CONTRAST_JS = """(() => {
  const parse = (s) => { const m = s.match(/[\\d.]+/g).map(Number); return {r: m[0], g: m[1], b: m[2], a: m.length > 3 ? m[3] : 1}; };
  const lin = (c) => { c /= 255; return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
  const lum = (c) => 0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b);
  const over = (t, b) => ({r: t.r * t.a + b.r * (1 - t.a), g: t.g * t.a + b.g * (1 - t.a), b: t.b * t.a + b.b * (1 - t.a), a: 1});
  const bg = (el) => { const chain = []; for (let e = el; e; e = e.parentElement) chain.push(parse(getComputedStyle(e).backgroundColor));
    let base = {r: 255, g: 255, b: 255, a: 1}; for (const c of chain.reverse()) base = over(c, base); return base; };
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  const out = {text: [], bars: [], colours: []};
  const visible = (e) => e.getClientRects().length > 0 && getComputedStyle(e).visibility !== 'hidden';
  for (const e of document.body.querySelectorAll('*')) {
    if (!visible(e)) continue;
    const cs = getComputedStyle(e);
    const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim() !== '');
    const b = bg(e);
    if (own) { const fg = over(parse(cs.color), b); out.text.push({tag: e.tagName, cls: e.className, text: e.textContent.trim().slice(0, 30), ratio: ratio(fg, b)}); }
    const cols = [cs.color, cs.backgroundColor];
    for (const side of ['Top', 'Right', 'Bottom', 'Left']) if (parseFloat(cs['border' + side + 'Width']) > 0) cols.push(cs['border' + side + 'Color']);
    for (const pseudo of ['::before', '::after']) {
      const ps = getComputedStyle(e, pseudo);
      if (ps.content === 'none' || ps.content === 'normal' || ps.content === '""') continue;
      const fgp = over(parse(ps.color), b);
      out.text.push({tag: e.tagName + pseudo, cls: e.className, text: ps.content, ratio: ratio(fgp, b)});
    }
    out.colours.push(...cols.map(parse).filter((c) => c.a > 0).map((c) => [c.r, c.g, c.b]));
    if (e.classList.contains('chip')) out.bars.push({what: 'chip edge', ratio: ratio(parse(cs.borderTopColor), bg(e.parentElement))});
    if (e.matches('li.finding:not(.caused), li.notice')) out.bars.push({what: 'tier bar', ratio: ratio(parse(cs.borderLeftColor), bg(e.parentElement))});
  }
  return out;
})()"""

MIN_TEXT = 4.5
MIN_NON_TEXT = 3.0


def _contrast(b):
    out = b.js(CONTRAST_JS)
    assert out["text"], "no text elements measured"
    return out


def _worst(out):
    return min(out["text"], key=lambda t: t["ratio"])


def _expect_contrast(b, label):
    out = _contrast(b)
    worst = _worst(out)
    assert worst["ratio"] >= MIN_TEXT, (label, worst)
    for bar in out["bars"]:
        assert bar["ratio"] >= MIN_NON_TEXT, (label, bar)
    return out


def _oklab_chroma(rgb):
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, bl = (lin(c) for c in rgb)
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * bl) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * bl) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * bl) ** (1 / 3)
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    bb = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return math.hypot(a, bb)


CHROMA_MAX = 0.03  # near-neutral; amber and red are around 0.1 or more


def test_the_chroma_measure_sees_amber_and_red_and_passes_greys():
    assert _oklab_chroma((255, 180, 84)) > 0.1 and _oklab_chroma((229, 96, 77)) > 0.1
    assert _oklab_chroma((20, 23, 28)) < CHROMA_MAX and _oklab_chroma((163, 173, 186)) < CHROMA_MAX


def test_the_contrast_ratio_is_computed_correctly():
    # planted 4.4:1 control for the JS routine's arithmetic: grey #777 on white is 4.48:1, #7a7a7a 4.3:1
    def lum(c):
        def lin(v):
            v /= 255
            return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

        return 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2])

    assert round((1.05) / (lum((0x77,) * 3) + 0.05), 2) == 4.48


@needs_chrome
def test_the_contrast_check_flags_a_planted_low_contrast_element(rig):
    _, b = _open(rig, "clear")
    ok = _worst(_contrast(b))["ratio"]
    assert ok >= MIN_TEXT
    b.js("""(() => { const p = document.createElement('p'); p.id = 'planted'; p.textContent = 'faint';
      p.style.color = '#6b7280'; p.style.background = '#1b1f26'; document.getElementById('areas').appendChild(p); })()""")
    planted = next(t for t in _contrast(b)["text"] if t["text"] == "faint")
    assert planted["ratio"] < MIN_TEXT  # the harness would fail this page


@needs_chrome
def test_contrast_meets_aa_in_every_state(rig):
    server, b = _open(rig, "clear")
    _expect_contrast(b, "clear")
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank'")
    server.mode = "kinds"
    b.goto("/")
    assert b.wait("document.querySelectorAll('li.finding').length > 3")
    b.js(
        "document.querySelectorAll('details').forEach(d => { d.open = true })"
    )  # N more + every finding open
    _expect_contrast(b, "problems, everything open")
    # keyboard focus on a row: text contrast holds and the ring is a visible, 3:1 accent
    b.js("document.activeElement && document.activeElement.blur()")
    for _ in range(3):  # the two menu links come first (plan dashboard4.md 2.6), then the first row
        b.key("Tab", "Tab")
    ring = b.js("""(() => { const e = document.activeElement; const cs = getComputedStyle(e);
      return {tag: e.tagName, width: parseFloat(cs.outlineWidth), style: cs.outlineStyle, colour: cs.outlineColor}; })()""")
    assert ring["tag"] == "SUMMARY" and ring["style"] == "solid" and ring["width"] >= 2, ring
    focus_ratio = b.js(
        CONTRAST_JS.replace(
            "return out;",
            "const e = document.activeElement; return ratio(parse(getComputedStyle(e).outlineColor), bg(e));",
        )
    )
    assert focus_ratio >= MIN_NON_TEXT, focus_ratio
    for mode in ("unreadable", "stale"):
        server.mode = mode
        b.goto("/blank")
        assert b.wait("location.pathname === '/blank'")
        b.goto("/")
        assert b.wait("document.getElementById('updated').textContent !== 'never'")
        _expect_contrast(b, mode)
    assert not b.js(
        "document.getElementById('banner').hidden"
    )  # the stale banner was in the measured page
    server.mode = "503"
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank'")
    b.goto("/")
    assert b.wait("!document.getElementById('banner').hidden")
    _expect_contrast(b, "failure and no data")


@needs_chrome
def test_banners_are_unmistakable_full_width_alerts_with_a_glyph(rig):
    server, b = _open(rig, "stale")
    info = b.js("""(() => { const e = document.getElementById('banner'); const r = e.getBoundingClientRect();
      return {role: e.getAttribute('role'), text: e.querySelector('summary').textContent, left: r.left, width: r.width, vw: innerWidth,
              top: r.top, below: document.querySelector('header').getBoundingClientRect().top >= r.bottom - 1}; })()""")
    assert info["role"] == "alert" and info["text"].startswith("\u26a0 ")
    assert info["left"] == 0 and info["width"] == info["vw"] and info["top"] == 0 and info["below"]


@needs_chrome
@pytest.mark.parametrize("scheme", ["dark", "light"])
def test_the_page_is_dark_under_both_colour_scheme_preferences(rig, scheme):
    server, b = rig
    b.call(
        "Emulation.setEmulatedMedia",
        {"features": [{"name": "prefers-color-scheme", "value": scheme}]},
        sess=True,
    )
    try:
        server.mode = "clear"
        b.goto("/")
        assert b.wait("document.getElementById('updated').textContent !== 'never'")
        lum = b.js(
            """(() => { const c = getComputedStyle(document.body).backgroundColor.match(/\\d+/g).map(Number);
            const l = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
            return 0.2126 * l(c[0]) + 0.7152 * l(c[1]) + 0.0722 * l(c[2]); })()"""
        )
        assert lum < 0.05
        assert b.js("getComputedStyle(document.documentElement).colorScheme") == "dark"
    finally:
        b.call("Emulation.setEmulatedMedia", {"features": []}, sess=True)


@needs_chrome
def test_a_clear_page_has_no_chroma_beyond_neutral_greys(rig):
    _, b = _open(rig, "clear")
    colours = {tuple(c) for c in _contrast(b)["colours"]}
    assert colours
    for rgb in colours:
        assert _oklab_chroma(rgb) < CHROMA_MAX, rgb
    # and the same page with problems does use colour (the check can fail)
    server, _ = rig
    server.mode = "kinds"
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank'")
    b.goto("/")
    assert b.wait("document.querySelectorAll('li.finding').length > 3")
    assert max(_oklab_chroma(tuple(c)) for c in _contrast(b)["colours"]) > 0.1


@needs_chrome
def test_type_and_spacing_follow_one_scale(rig):
    server, b = _open(rig, "clear")
    server.mode = "kinds"
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank'")
    b.goto("/")
    assert b.wait("document.querySelectorAll('li.finding').length > 3")
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    m = b.js("""(() => { const fam = new Set(), sizes = new Set(), bad = [];
      for (const e of document.body.querySelectorAll('*')) { if (e.getClientRects().length === 0) continue;
        const cs = getComputedStyle(e); fam.add(cs.fontFamily); sizes.add(cs.fontSize);
        for (const p of ['marginTop','marginRight','marginBottom','marginLeft','paddingTop','paddingRight','paddingBottom','paddingLeft','rowGap','columnGap']) {
          const v = cs[p]; if (v === 'normal' || v === 'auto') continue; const n = parseFloat(v);
          if (n % 4 !== 0) bad.push(e.tagName + '.' + e.className + ' ' + p + '=' + v); } }
      return {fam: [...fam], sizes: [...sizes], bad}; })()""")
    # Two families since the guidance round: the system sans stack, and one monospace stack on
    # the command text (`.cmd`) only; every other element keeps the sans stack.
    mono = [f for f in m["fam"] if f.endswith("monospace")]
    sans = [f for f in m["fam"] if f not in mono]
    assert len(m["fam"]) == 2 and len(mono) == 1 and len(sans) == 1, m["fam"]
    assert "serif" not in sans[0].replace("sans-serif", ""), m["fam"]
    assert b.js("""[...document.querySelectorAll('.cmd')].length > 0 &&
      [...document.querySelectorAll('body *')].filter(e => e.getClientRects().length > 0 && getComputedStyle(e).fontFamily.endsWith('monospace')).every(e => e.classList.contains('cmd'))""")
    assert len(m["sizes"]) <= 6, m["sizes"]
    assert m["bad"] == [], m["bad"]


# ---- review findings on R1: lead rule, drill label, drift summary, chip, glyph contrast ----


def _leads(b):
    return {r["id"]: r for r in _rows(b)}


@needs_chrome
def test_a_question_keeps_slashes_in_prose_but_not_a_path_in_the_lead(rig):
    server, b = rig
    snap = _load("kinds")
    qs = [f for f in _area(snap, "waiting")["findings"] if f["kind"] == "question"]
    prose, with_path, with_dir = qs[0], qs[1], qs[2]
    for f, text in (
        (prose, "Should the report be A/B or either/or, and/or both?"),
        (with_path, "Is docs/plans/x.md still the right plan?"),
        (with_dir, "Look at a/b/c before deciding?"),
    ):
        f["title"] = f"{f['detail']['unit']}: {text}"
        f["detail"]["question"] = text
    server.mode = snap
    b.goto("/")
    assert b.wait("document.querySelectorAll('li.finding').length > 0")
    rows = _leads(b)
    assert rows[prose["id"]]["lead"] == "Should the report be A/B or either/or, and/or both?"
    for f in (with_path, with_dir):
        assert rows[f["id"]]["lead"] == f"Question from {f['detail']['unit']}"
        assert rows[f["id"]]["secondary"].startswith(f["detail"]["unit"])


@needs_chrome
def test_the_overflow_label_names_hidden_urgent_rows(rig):
    server, b = _open(rig, "kinds")
    assert (
        b.js("document.querySelector('section[data-area=waiting] .drill > summary').textContent")
        == "6 more"
    )
    snap = _load("kinds")
    for f in _area(snap, "waiting")["findings"]:
        f["kind"] = "question"  # fourteen urgent rows: six are hidden
    server.mode = snap
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank'")
    b.goto("/")
    assert b.wait("document.querySelectorAll('li.finding').length > 3")
    label = b.js(
        "document.querySelector('section[data-area=waiting] .drill > summary').textContent"
    )
    assert label == "6 more (6 urgent)"


@needs_chrome
def test_a_drift_row_summarises_the_count_and_keeps_the_file_list_in_the_drill_down(rig):
    _, b = _open(rig, "kinds")
    snap = _load("kinds")
    drift = next(f for f in _area(snap, "execution")["findings"] if f["kind"] == "graph-drift")
    row = _leads(b)[drift["id"]]
    assert drift["detail"]["files"] not in row["secondary"] and len(row["secondary"]) < 60
    assert str(drift["detail"]["count"]) in row["secondary"]
    # the full list is still one click away, unaltered
    b.js(f"document.querySelector('li.finding[data-id=\"{drift['id']}\"] details').open = true")
    dl = b.js(f"document.querySelector('li.finding[data-id=\"{drift['id']}\"] dl').textContent")
    assert drift["detail"]["files"] in dl


@needs_chrome
def test_the_expanded_detail_repeats_no_title_unless_the_lead_was_clipped(rig):
    _, b = _open(rig, "kinds")
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    rows = b.js(
        """[...document.querySelectorAll('li.finding')].map(li => ({lead: li.querySelector('.lead').textContent,
          dts: [...li.querySelectorAll('dt')].map(d => d.textContent)}))"""
    )
    assert rows
    for r in rows:
        if r["lead"].startswith(
            "Blocked work"
        ):  # producer detail of its own, not the page's repeat
            continue
        assert ("title" in r["dts"]) == r["lead"].endswith("\u2026"), r


@needs_chrome
def test_the_chip_is_red_only_when_the_area_holds_an_urgent_row(rig):
    server, b = rig
    snap = _load("kinds")
    waiting = _area(snap, "waiting")
    waiting["findings"] = [
        f for f in waiting["findings"] if f["kind"] in ("needs-changes", "unplanned-requirement")
    ]
    waiting["count"] = len(waiting["findings"])
    server.mode = snap
    b.goto("/")
    assert b.wait("document.querySelectorAll('li.finding').length > 0")
    chips = b.js(
        """[...document.querySelectorAll('.chip')].map(c => [c.closest('section').dataset.area, c.className,
          getComputedStyle(c).borderTopColor, c.textContent, c.getAttribute('aria-label')])"""
    )
    by_area = {c[0]: c for c in chips}
    assert "tier-routine" in by_area["waiting"][1] and "urgent" not in by_area["waiting"][4]
    assert "tier-urgent" in by_area["execution"][1] and "urgent" in by_area["execution"][4]
    # not red: the routine chip is amber/sand, the urgent one coral; and the count text is the cue
    r1, g1, b1 = (int(x) for x in re.findall(r"\d+", by_area["waiting"][2])[:3])
    r2, g2, b2 = (int(x) for x in re.findall(r"\d+", by_area["execution"][2])[:3])
    assert g1 > g2 + 20 and by_area["waiting"][3] == str(waiting["count"])


@needs_chrome
def test_the_contrast_check_reads_pseudo_element_glyphs(rig):
    _, b = _open(rig, "kinds")
    out = _contrast(b)
    glyphs = [t for t in out["text"] if "::before" in t["tag"]]
    assert glyphs and all(g["ratio"] >= MIN_TEXT for g in glyphs)
    # planted: a 1.3:1 glyph colour is caught (the mutant the analyst named)
    # CSSOM insert: an inline <style> element would be refused by the page's CSP
    b.js(
        "document.styleSheets[0].insertRule('.finding summary::before { color: #3a4049 !important }', 0)"
    )
    worst = min(
        (t for t in _contrast(b)["text"] if "::before" in t["tag"]), key=lambda t: t["ratio"]
    )
    assert worst["ratio"] < 1.6
