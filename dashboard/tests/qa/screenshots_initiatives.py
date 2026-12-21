"""Screenshot evidence for the initiatives page (human review; no pixel baseline).

    cd dashboard && .venv/bin/python tests/qa/screenshots_initiatives.py [--fixtures] [outdir] > run.log 2>&1

Default source is the REAL check output: this script starts a read-only dashboard server of its
own (`run.sh`, bound to 127.0.0.1 on a free scratch port, never 8300), reads `/api/state` and
screenshots the page against it, and stops exactly that process afterwards. `--fixtures` (or an
unreachable real tree: the server never answers with initiatives) uses
`tests/fixtures/state_initiatives.json` through the harness server with `Date` pinned; the
manifest says which source was used. Sizes: 1366x768 (`<name>.png`) and 360x640
(`<name>-360x640.png`). States: `page1-with-menu`, `page2-default`, `page2-filter-hidden-count`
(one component chosen, the page counts what it hides), `page2-show-no-stage` (Stage = No recorded
stage). Re-runnable: it overwrites its own files and `manifest.json`.
"""

# ruff: noqa: E501
from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import test_web_page as harness  # noqa: E402
from qa.screenshots import PIN  # noqa: E402

DEFAULT_OUT = ROOT.parent / "docs" / "test-reports" / "dashboard-initiatives-evidence"
SIZES = (((1366, 768), ""), ((360, 640), "-360x640"))
KEY = "dashboard.initiatives.view.v1"
READY = "document.querySelectorAll('.area').length === 3 && document.getElementById('updated').textContent !== 'never'"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_real() -> tuple[subprocess.Popen, str] | None:
    """A read-only dashboard of our own on a scratch port; None when it never serves initiatives."""
    port = _free_port()
    assert port != 8300
    env = {k: v for k, v in os.environ.items() if not k.startswith("COORDGRAPH_")}
    env.update({"DASHBOARD_BIND": "127.0.0.1", "DASHBOARD_PORT": str(port)})
    proc = subprocess.Popen([str(ROOT / "run.sh")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 90
    while time.time() < deadline and proc.poll() is None:
        try:
            snap = json.load(urllib.request.urlopen(base + "/api/state", timeout=5))
            if snap.get("initiatives", {}).get("state") == "ok" and snap["initiatives"]["rows"]:
                return proc, base
        except Exception:
            pass
        time.sleep(2)
    _stop(proc)
    return None


def _stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _prefs(component: str, stage: str) -> str:
    return json.dumps({"v": 1, "sort": "default", "stage": stage, "component": component, "attention": False})


def main(out: Path, use_fixtures: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    real = None if use_fixtures else _start_real()
    server = None
    if real:
        base, source = real[1], "real check output (own read-only server, scratch port)"
    else:
        server = harness._Server()
        server.mode = "initiatives"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        source = "fixture tests/fixtures/state_initiatives.json (" + ("requested" if use_fixtures else "the real tree could not be read") + ")"
    manifest: dict = {"source": source, "dpr": 1, "files": {}}
    browser = None
    try:
        for (width, height), suffix in SIZES:
            browser = harness.Browser(harness._chrome(), base, width=width, height=height)
            browser.call("Emulation.setTimezoneOverride", {"timezoneId": "UTC"}, sess=True)
            if not real:
                browser.call("Page.addScriptToEvaluateOnNewDocument", {"source": PIN}, sess=True)
            browser.goto("/blank")
            assert browser.wait("location.pathname === '/blank'", 120)
            manifest.setdefault("chromium", browser.call("Browser.getVersion")["product"])
            # one component for the filter shot: the first one the data offers, read from the real page
            browser.goto("/#initiatives")
            assert browser.wait(READY, 120)
            assert browser.wait("document.querySelectorAll('#init-component option').length > 1")
            component = browser.js("document.querySelectorAll('#init-component option')[1].value")
            states = {
                "page1-with-menu": ("", None),
                "page2-default": ("#initiatives", None),
                "page2-filter-hidden-count": ("#initiatives", _prefs(component, "default")),
                "page2-show-no-stage": ("#initiatives", _prefs("", "none")),
            }
            for name, (hash_, store) in states.items():
                browser.goto("/blank")
                assert browser.wait("location.pathname === '/blank'")
                if store is None:
                    browser.js(f"localStorage.removeItem({json.dumps(KEY)})")
                else:
                    browser.js(f"localStorage.setItem({json.dumps(KEY)}, {json.dumps(store)})")
                browser.goto("/" + hash_)
                assert browser.wait(READY, 120)
                if hash_:
                    assert browser.wait("document.querySelectorAll('#init-body li').length > 0 || document.querySelector('#init-hidden:not([hidden])')")
                time.sleep(0.5)
                shot = browser.call("Page.captureScreenshot", {"format": "png"}, sess=True)["data"]
                fname = f"{name}{suffix}.png"
                (out / fname).write_bytes(base64.b64decode(shot))
                manifest["files"][fname] = {
                    "viewport": [width, height],
                    "pageHeight": browser.js("document.scrollingElement.scrollHeight"),
                    "hiddenLine": browser.js("(document.getElementById('init-hidden') || {}).textContent || ''") if hash_ else None,
                    "component": component if "filter" in name else None,
                }
            browser.js(f"localStorage.removeItem({json.dumps(KEY)})")
            browser.close()
            browser = None
    finally:
        if browser:
            browser.close()
        if server:
            server.shutdown()
            server.server_close()
        if real:
            _stop(real[0])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(manifest['files'])} screenshots and manifest.json to {out} (source: {source})")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(Path(args[0]) if args else DEFAULT_OUT, "--fixtures" in sys.argv)
