"""Structural allowlist scan of `dashboard/web/*` (plan `docs/plans/dashboard4.md` section 5.2 item 10).

Pure text analysis, no browser. What may exist is stated as an allowlist and each member is pinned
by id or attribute: the two nav links and the four static controls in `index.html`; in the scripts
one element helper whose callers pass a literal non-interactive tag, one `fetch` (the poll), and
reads of `window.location.hash` only. Everything else is a violation.

A text scan is a bound by nature. What it cannot see is listed in `BLIND` (with the runtime check
that covers it) and pinned by a test, so the list cannot go stale unnoticed.
"""

# ruff: noqa: E501

from __future__ import annotations

import re
from html.parser import HTMLParser

# ---------------------------------------------------------------------------- index.html

SCRIPTS = ("/static/guidance.js", "/static/initiatives.js", "/static/app.js")
STYLE = "/static/style.css"
NAV_HREFS = ("#summary", "#initiatives")
SELECT_IDS = ("init-sort", "init-stage", "init-component")
CHECKBOX_ID = "init-attention"

TAGS = {
    "html", "head", "meta", "title", "link", "script", "body", "div", "header", "h1", "nav", "a",
    "p", "time", "main", "noscript", "section", "h2", "label", "select", "option", "input",
}  # fmt: skip
GLOBAL_ATTRS = {"id", "class", "role", "hidden", "tabindex", "lang", "for"}
TAG_ATTRS = {
    "meta": {"charset", "name", "content"},
    "link": {"rel", "href"},
    "script": {"src", "defer"},
    "a": {"href"},
    "option": {"value", "selected"},
    "input": {"type"},
}  # fmt: skip
META_NAMES = {"viewport", "color-scheme"}
VOID = {"meta", "link", "input"}


class _Html(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.problems: list[str] = []
        self.stack: list[tuple[str, dict[str, str | None]]] = []
        self.links: list[str] = []
        self.scripts: list[str] = []
        self.selects: list[str] = []
        self.inputs: list[dict[str, str | None]] = []
        self.styles: list[str] = []

    def _inside(self, tag: str) -> bool:
        return any(t == tag for t, _ in self.stack)

    def _in_class(self, cls: str) -> bool:
        return any(cls in (a.get("class") or "").split() for _, a in self.stack)

    def handle_starttag(self, tag, attrs):  # noqa: C901 - one flat allowlist reads better split nowhere
        a = dict(attrs)
        if tag not in TAGS:
            self.problems.append(f"element <{tag}> is not on the allowlist")
        for name in a:
            if not (name in GLOBAL_ATTRS or name.startswith("aria-") or name in TAG_ATTRS.get(tag, ())):
                self.problems.append(f"attribute {name} on <{tag}> is not on the allowlist")
        if tag == "a":
            if not (self._inside("nav") and self._inside("header")) or self._inside("details"):
                self.problems.append("a link outside header nav")
            self.links.append(a.get("href") or "")
            if set(a) - {"href", "aria-current"}:
                self.problems.append("a nav link carries an attribute beyond href and aria-current")
        elif tag == "select":
            self.selects.append(a.get("id") or "")
            if not self._in_class("controls") or self._inside("details") or set(a) != {"id"}:
                self.problems.append("a select outside .controls or with extra attributes")
        elif tag == "input":
            self.inputs.append(a)
            if not self._in_class("controls") or self._inside("details"):
                self.problems.append("an input outside .controls")
        elif tag == "script":
            self.scripts.append(a.get("src") or "")
            if "defer" not in a:
                self.problems.append("a script without defer or src")
        elif tag == "link":
            if a.get("rel") != "stylesheet":
                self.problems.append("a link that is not the stylesheet")
            self.styles.append(a.get("href") or "")
        elif tag == "meta" and not ("charset" in a or a.get("name") in META_NAMES):
            self.problems.append("a meta beyond charset, viewport and color-scheme")
        if tag not in VOID:
            self.stack.append((tag, a))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        if self.stack and self.stack[-1][0] == "script" and data.strip():
            self.problems.append("an inline script")


def html_violations(text: str) -> list[str]:
    p = _Html()
    p.feed(text)
    p.close()
    out = list(p.problems)
    if tuple(p.links) != NAV_HREFS:
        out.append(f"nav links are {p.links}, not {list(NAV_HREFS)}")
    if tuple(p.selects) != SELECT_IDS:
        out.append(f"selects are {p.selects}, not {list(SELECT_IDS)}")
    boxes = [i for i in p.inputs if i.get("type") == "checkbox" and i.get("id") == CHECKBOX_ID]
    if len(p.inputs) != 1 or len(boxes) != 1 or set(p.inputs[0]) != {"type", "id"}:
        out.append("the only input must be the one checkbox")
    if tuple(p.scripts) != SCRIPTS:
        out.append(f"scripts are {p.scripts}, not {list(SCRIPTS)}")
    if p.styles != [STYLE]:
        out.append(f"stylesheets are {p.styles}")
    return out


# ---------------------------------------------------------------------------- scripts


def _blank(s: str) -> str:
    return "".join(c if c == "\n" else " " for c in s)


_REGEX_AFTER = set("(,=:[!&|?{};+-*%<>~^")


def split_js(src: str) -> tuple[str, str]:
    """(code, bare): comments removed in both; in `bare` string and regex contents are blanked too.

    The two strings have the same length, so a position in one is a position in the other.
    """
    code: list[str] = []
    bare: list[str] = []
    i, n = 0, len(src)
    last = ""  # last significant character, to tell a division from a regex literal

    def put(c: str, b: str | None = None) -> None:
        code.append(c)
        bare.append(c if b is None else b)

    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            j = src.find("\n", i)
            j = n if j < 0 else j
            put(_blank(src[i:j]))
            i = j
        elif c == "/" and nxt == "*":
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            put(_blank(src[i:j]))
            i = j
        elif c in "'\"`":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            put(src[i:j], c + _blank(src[i + 1 : j - 1]) + (c if j - 1 > i else ""))
            last = c
            i = j
        elif c == "/" and (last == "" or last in _REGEX_AFTER):
            j, cls = i + 1, False
            while j < n and (cls or src[j] != "/") and src[j] != "\n":
                if src[j] == "\\":
                    j += 1
                elif src[j] == "[":
                    cls = True
                elif src[j] == "]":
                    cls = False
                j += 1
            j = min(j + 1, n)
            put(src[i:j], "/" + _blank(src[i + 1 : j - 1]) + "/")
            last = "/"
            i = j
        else:
            put(c)
            if not c.isspace():
                last = c
            i += 1
    return "".join(code), "".join(bare)


SAFE_TAGS = {"p", "span", "ul", "li", "summary", "details", "section", "h2", "h3", "dt", "dl", "dd", "div", "option", "code"}
SAFE_ATTR = r"(?:role|aria-[a-z]+)"
SINKS = (
    "open|ping|href|src|srcdoc|action|innerHTML|outerHTML|insertAdjacent\\w*|location|history|fetch|"
    "eval|Function|write|writeln|createElement\\w*|setAttribute\\w*|sendBeacon|XMLHttpRequest|"
    "formAction|download|target|constructor|navigator|document|window|pushState|replaceState|"
    "assign|replace|postMessage"
)

# (label, regex) over `bare` (string contents blanked): a token or call shape that has no business here.
BARE_BANS: list[tuple[str, str]] = [
    ("history API", r"\bhistory\b|\bpushState\b|\breplaceState\b"),
    ("open() call", r"\bopen\s*\("),
    (
        "transport, worker or channel",
        r"\b(navigator|Worker|SharedWorker|ServiceWorker|BroadcastChannel|MessageChannel|postMessage|importScripts"
        r"|RTCPeerConnection|Request|XMLHttpRequest|WebSocket|EventSource|sendBeacon|Image|Audio|Option)\b",
    ),
    ("window or document used as a value", r"\b(window|document)\b(?!\s*\.)"),
    ("global alias", r"\b(globalThis|opener|frames)\b|\b(top|parent|self|window|document|location|history)\s*\["),
    ("reflection", r"\b(Reflect|Proxy|__proto__)\b|\.\s*constructor\b|\bwith\s*\("),
    (
        "attribute or markup API",
        r"\b(setAttributeNS|setAttributeNode|toggleAttribute|attributes|DOMParser|createContextualFragment|importNode|execCommand)\b"
        r"|Object\s*\.\s*(assign|defineProperty|defineProperties)\b",
    ),
    ("write to a link or navigation property", r"\.\s*(target|formTarget|rel|ping|download|formAction|action|href|src|srcdoc)\s*=(?!=)"),
    ("location assignment", r"\blocation\s*=(?!=)|\blocation\s*\.\s*(assign|replace|href|reload|pathname|search|protocol|host|origin)\b"),
]
# (label, regex) over `code` (string contents kept).
CODE_BANS: list[tuple[str, str]] = [
    ("string-keyed access to a sink", rf"\[\s*['\"`]\s*(?:{SINKS})\s*['\"`]\s*\]"),
]


def js_violations(name: str, src: str) -> list[str]:
    code, bare = split_js(src)
    out = [label for label, rx in BARE_BANS if re.search(rx, bare)]
    out += [label for label, rx in CODE_BANS if re.search(rx, code)]

    # element creation: one helper in app.js; every caller passes a literal, non-interactive tag
    made = list(re.finditer(r"\bcreateElement\w*\b", bare))
    helper = re.findall(r"\bdocument\.createElement\(tag\)", code)
    if name in ("app.js", "guidance.js"):
        if len(made) != 1 or len(helper) != 1:
            out.append("createElement outside the one element helper")
    elif made:
        out.append("createElement outside the one element helper")
    for m in re.finditer(r"(?<![\w$.])(?:[\w$]+\s*\.\s*)?(?:el|element)\s*\(", bare):
        head = bare[max(0, m.start() - 10) : m.start()]
        if re.search(r"function\s*$", head):
            continue
        arg = re.match(r"\s*(['\"`])([A-Za-z0-9]+)\1\s*[,)]", code[m.end() :])
        if not arg or arg.group(2) not in SAFE_TAGS:
            out.append("el() with a variable or interactive tag")
            break
    for m in re.finditer(r"\b(?:el|element)\b(?!\s*\()", bare):
        ahead = bare[m.end() : m.end() + 3].strip()
        before = bare[max(0, m.start() - 9) : m.start()]
        if re.search(r"function\s*$", before) or (name == "app.js" and re.search(r"\{\s*$", before) and ahead.startswith(",")):
            continue
        out.append("el helper passed around or aliased")
        break

    # attributes: literal role or aria-* only
    calls = len(re.findall(r"\.\s*setAttribute\s*\(", bare))
    safe = len(re.findall(rf"\.\s*setAttribute\(\s*(['\"`]){SAFE_ATTR}\1\s*,", code))
    if calls != safe:
        out.append("setAttribute with a name other than role or aria-*")

    # network: one GET of the one API path, in app.js
    fetches = re.findall(r"\bfetch\b", bare)
    if name == "app.js":
        poll = re.findall(r"\bfetch\(API,\s*\{\s*method:\s*'GET'", code)
        defs = re.findall(r"\bconst API = '/api/state';", code)
        assigns = re.findall(r"\bAPI\s*=(?!=)", bare)
        if len(fetches) != 1 or len(poll) != 1 or len(defs) != 1 or len(assigns) != 1:
            out.append("a network call other than the one poll")
    elif fetches:
        out.append("a network call other than the one poll")

    # location: a read of window.location.hash and nothing else
    uses = len(re.findall(r"\blocation\b", bare))
    reads = len(re.findall(r"\bwindow\.location\.hash\b(?!\s*=(?!=))", bare))
    if uses != reads:
        out.append("location used other than as a hash read")
    return sorted(set(out))


def css_violations(src: str) -> list[str]:
    return [m for m, rx in (("css request", r"@import\b|\burl\s*\(|\bimage-set\s*\("),) if re.search(rx, src, re.I)]


def asset_violations(name: str, text: str) -> list[str]:
    if name.endswith(".html"):
        return html_violations(text)
    if name.endswith(".js"):
        return js_violations(name, text)
    return css_violations(text)


# What a text scan cannot see; each is covered at run time by `test_router.py` (the control
# inventory and the request inventory: GET only, one path set, no console problem), or is inert.
BLIND = {
    "a key assembled from data at run time: `el2[k] = v` with k = 'href'": "the control inventory (an `a` with href outside the nav is stray)",
    "`const w = self; w[k]` style aliases of a global through a property read": "the request inventory",
    "a popup or a `ping` sent by a link: a popup is blocked in headless Chromium and a `ping` on a non-link sends nothing": "the attribute scan of index.html and the inventory (`[ping]`) catch the markup forms; the pure-JS forms are bounded by the bare bans above",
    "a decision taken from data (a hostile hash) that reaches a sink only through concatenation in another expression": "the hostile-input tests (no markup from data, textContent only)",
}  # fmt: skip
