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

from dashboard.compose import AREA_TITLES
from dashboard.model import AREA_ORDER, FINDING_KINDS, MAX_AGE_S, REASON_CLASSES

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(
    os.environ.get("DASHBOARD_TEST_WEB_DIR") or ROOT / "dashboard" / "web"
)  # override: mutation runs
FIX = ROOT / "tests" / "fixtures"
ASSETS = ("index.html", "app.js", "style.css")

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
    ("form element", r"<\s*form\b"),
    ("button element", r"<\s*button\b"),
    ("non-GET fetch method", r"method['\"]?\s*:\s*['\"`](?!GET['\"`])"),
    ("other transport", r"XMLHttpRequest|sendBeacon|WebSocket|EventSource"),
    ("inline handler attribute", r"<[^>]*\son[a-z]+\s*=\s*['\"]"),
    ("inline style attribute", r"<[^>]*\sstyle\s*=\s*['\"]"),
    ("inline script", r"<script(?![^>]*\bsrc=)"),
    ("external url", r"https?://"),
    ("string timer", r"set(Timeout|Interval)\s*\(\s*['\"`]"),
    ("module import", r"\bimport\s*\(|\bimport\s+[\w{*]"),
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
    "form element": "<form action='/x'>",
    "button element": "<button>go</button>",
    "non-GET fetch method": "fetch(API, { method: 'POST' });",
    "other transport": "new XMLHttpRequest();",
    "inline handler attribute": "<body onload='x()'>",
    "inline style attribute": "<p style='color:red'>",
    "inline script": "<script>run()</script>",
    "external url": "<script src='https://cdn.example/x.js'>",
    "string timer": "setTimeout('run()', 5);",
    "module import": "import x from './x.js';",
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


def test_app_uses_the_required_mechanisms():
    js = (WEB / "app.js").read_text()
    assert "AbortController" in js and "visibilitychange" in js and "textContent" in js
    assert re.search(r"TIMEOUT_MS\s*=\s*8000", js)


# ---------------------------------------------------------------------------- fixtures

NAMES = ("clear", "problems", "unreadable", "stale")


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
            assert set(f) == set(gfinding)
            assert f["kind"] in FINDING_KINDS and f["area"] == area["id"]
            assert re.fullmatch(r"[0-9a-f]{12}", f["id"])
            assert f["cause"] is None or area["id"] == "health"
        for n in area["notices"]:
            assert set(n) == {"source", "text"} and n["text"] in REASON_CLASSES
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
            return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path.startswith("/static/") and self.path[8:] in ASSETS:
            ctype = {"js": "text/javascript", "css": "text/css", "html": "text/html"}[
                self.path.rsplit(".", 1)[1]
            ]
            return self._send(200, (WEB / self.path[8:]).read_bytes(), ctype)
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
    assert _texts(b, "h2") == [AREA_TITLES[a] for a in AREA_ORDER]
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
    b.js("document.querySelector('section[data-area=waiting] details > summary').focus()")
    b.key("Enter", "Enter", "\r")
    assert b.wait("document.querySelector('section[data-area=waiting] details').open")
    text = b.js("document.querySelector('section[data-area=waiting] details dl').textContent")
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
    b.js("document.querySelector('section[data-area=waiting] details').open = true")
    b.js("window.__marker = document.querySelector('section[data-area=waiting]')")
    _reload_data(b)
    time.sleep(0.5)
    assert (
        b.js("window.__marker === document.querySelector('section[data-area=waiting]')") is True
    )  # no re-render
    server.mode = "stale"  # same first finding, different surroundings -> real re-render
    _reload_data(b)
    assert b.wait("!document.getElementById('banner').hidden")
    assert b.js("document.querySelector('section[data-area=waiting] details').open") is True


@needs_chrome
def test_unreadable_areas_show_a_problem_notice_never_nothing(rig):
    _, b = _open(rig, "unreadable")
    notices = _texts(b, ".notice.problem")
    assert notices == ["Cannot read coordination: graph-unreadable"] * 2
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
    assert "out of date" in b.js("document.getElementById('banner').textContent")
    assert _count(b, ".nothing") == 0
    assert _texts(b, "section[data-area=execution] > p") == ["Status not current"]


@needs_chrome
def test_failed_fetch_shows_banner_and_no_all_clear(rig):
    _, b = _open(rig, "clear")
    server, _ = rig
    server.mode = "503"
    _reload_data(b)
    assert b.wait("!document.getElementById('banner').hidden")
    assert "server answered 503" in b.js("document.getElementById('banner').textContent")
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
    assert "no answer within 8 s" in b.js("document.getElementById('banner').textContent")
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
    assert "unexpected reply" in b.js("document.getElementById('banner').textContent")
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
    assert "out of date" in b.js("document.getElementById('banner').textContent")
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
    b.js("document.querySelector('section[data-area=waiting] details').open = true")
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
        "document.querySelectorAll('section[data-area=waiting] details').forEach(d => { d.open = true })"
    )
    time.sleep(0.3)  # let the toggle events record the open state
    assert (
        b.js("document.scrollingElement.scrollHeight > innerHeight + 100") is True
    )  # the page scrolls
    key = b.js("document.querySelector('section[data-area=health] details').dataset.key")
    b.js(
        "document.querySelector('section[data-area=health] details > summary').focus({preventScroll: true})"
    )
    b.js("window.scrollTo(0, 0)")
    assert b.js(
        "document.querySelector('section[data-area=health] details').getBoundingClientRect().top > innerHeight"
    )
    snap = _snap("problems")
    _area(snap, "waiting")["findings"][0]["title"] = (
        "A changed question"  # a different area changes
    )
    server.mode = snap
    _reload_data(b)
    assert b.wait(
        "document.querySelector('section[data-area=waiting] summary').textContent === 'A changed question'"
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
    assert "unexpected reply" not in b.js("document.getElementById('banner').textContent")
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
    assert _texts(b, "h2") == [AREA_TITLES[a] for a in AREA_ORDER]  # no count glued on
    assert b.js("document.querySelectorAll('h2 .chip, h2 *').length") == 0
    chips = b.js(
        "[...document.querySelectorAll('.chip')].map(c => [c.getAttribute('role'), c.getAttribute('aria-label'), c.closest('section').getAttribute('aria-describedby') === c.id])"
    )
    assert chips == [
        ["img", "10 problems", True],
        ["img", "2 problems", True],
        ["img", "1 problem", True],
    ]
