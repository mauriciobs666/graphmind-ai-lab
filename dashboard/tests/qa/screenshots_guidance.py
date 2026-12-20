"""Screenshot evidence for the problem-guidance review (human review; no pixel baseline).

    cd dashboard && .venv/bin/python tests/qa/screenshots_guidance.py [outdir]

Same recipe as `screenshots.py` (fixtures served from a throwaway 127.0.0.1 server, `Date`
pinned before load, DPR 1, one browser per size), at laptop width, four expanded states:
a `ccg-falkordb` refused row, a graph-drift row (fixture `state_drift.json`: commands for whole
files, words for the rest), the stale banner, a notice.
"""

# ruff: noqa: E501
from __future__ import annotations

import base64
import copy
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import test_web_page as harness  # noqa: E402
from qa.screenshots import PIN  # noqa: E402

DEFAULT_OUT = ROOT.parent / "docs" / "test-reports" / "dashboard-guidance-evidence"
SIZE = (1366, 768)  # laptop
FIX = ROOT / "tests" / "fixtures"


def _load(name):
    return json.loads((FIX / f"state_{name}.json").read_text())


def _ccg_refused() -> dict:
    snap = _load("clear")
    health = next(a for a in snap["areas"] if a["id"] == "health")
    finding = {
        "area": "health", "cause": None, "id": "ccg000000001", "kind": "service-unhealthy",
        "source": "ccg-falkordb", "title": "ccg-falkordb is unhealthy: refused",
        "detail": {"reason": "refused", "hint": "connection refused or unreachable"},
    }  # fmt: skip
    health.update(state="problems", count=1, findings=[finding])
    return snap


def _states():
    stale = copy.deepcopy(_load("kinds"))
    stale["stale"], stale["ageS"] = True, 74.2
    # (name, snapshot, JS that opens what is shown)
    return [
        ("ccg-falkordb-refused", _ccg_refused(), "document.querySelector('li.finding details').open = true"),
        ("graph-drift", _load("drift"), "document.querySelector('section[data-area=execution] li.finding details').open = true"),
        ("stale-banner", stale, "document.querySelector('#banner details').open = true"),
        ("notice", _load("kinds_unreadable"), "document.querySelector('li.notice details').open = true"),
    ]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    server = harness._Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    manifest = {"frozenClockUtc": "2026-12-20T09:00:00Z", "dpr": 1, "viewport": list(SIZE), "files": {}}
    width, height = SIZE
    browser = harness.Browser(harness._chrome(), base, width=width, height=height)
    try:
        browser.call("Emulation.setTimezoneOverride", {"timezoneId": "UTC"}, sess=True)
        browser.call("Page.addScriptToEvaluateOnNewDocument", {"source": PIN}, sess=True)
        browser.goto("/blank")
        assert browser.wait("location.pathname === '/blank'", 120)
        for name, snap, opener in _states():
            server.mode = snap
            browser.goto("/blank")
            assert browser.wait("location.pathname === '/blank'")
            browser.goto("/")
            assert browser.wait("document.getElementById('updated').textContent !== 'never'")
            browser.js(opener)
            time.sleep(0.4)
            browser.js("document.querySelector('details[open]').scrollIntoView({block: 'start'}); window.scrollBy(0, -80)")
            time.sleep(0.2)
            shot = browser.call("Page.captureScreenshot", {"format": "png"}, sess=True)["data"]
            fname = f"{name}-{width}x{height}.png"
            (out / fname).write_bytes(base64.b64decode(shot))
            manifest["files"][fname] = {
                "updatedText": browser.js("document.getElementById('updated').textContent"),
                "commands": browser.js("[...document.querySelectorAll('.cmd')].length"),
                "consoleProblems": browser.console_problems(),
            }
        manifest["chromium"] = browser.call("Browser.getVersion")["product"]
        manifest["fontStack"] = browser.js("getComputedStyle(document.body).fontFamily")
        manifest["commandFontStack"] = browser.js("getComputedStyle(document.querySelector('.cmd') || document.body).fontFamily")
    finally:
        browser.close()
        server.shutdown()
        server.server_close()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(manifest['files'])} screenshots and manifest.json to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
