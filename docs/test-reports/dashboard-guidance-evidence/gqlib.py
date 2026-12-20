"""QA helpers for the dashboard guidance round (docs/test-reports/dashboard-report.md "Guidance round").

Run every script with `dashboard/.venv/bin/python -I <script>` (they add the paths they need themselves).
Layer A (`FixtureDash`): the REAL `DashboardServer` (routes, headers, CSP, 405s) and the REAL `dashboard/web` assets on a free
port, with a snapshot QA controls (compose is injected). Layer B (`gq_real_stack.py`): the real `run.sh` process over a scratch
coordination graph. Neither touches 8300, 6379, 6390, 8200 or any shared graph.
"""
from __future__ import annotations
import base64, json, os, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DASH = REPO / "dashboard"
EVID_NEW = Path(__file__).resolve().parent
sys.path.insert(0, str(DASH))
sys.path.insert(0, str(REPO / "docs/test-reports/dashboard-evidence"))
os.environ.setdefault("QA_OUT", str(EVID_NEW))
os.environ.setdefault("QA_DIR", "/tmp/claude-1000/s/633203830962/scratchpad/qa")
import qalib  # noqa: E402  (stdlib CDP client `Chrome`, `pick_port`)
from qalib import Chrome, pick_port  # noqa: E402

from dashboard.server import DashboardServer  # noqa: E402

FIX = DASH / "tests" / "fixtures"


def head_web(dest=Path(os.environ["QA_DIR"]) / "head-web"):
    """The page under test = `git HEAD`'s dashboard/dashboard/web (the working tree may be edited concurrently by others)."""
    import shutil, subprocess
    shutil.rmtree(dest, ignore_errors=True); dest.mkdir(parents=True)
    tar = subprocess.run(["git", "-C", str(REPO), "archive", "HEAD", "dashboard/dashboard/web"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)
    return dest / "dashboard/dashboard/web"


HEAD_SHA = __import__("subprocess").run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
FALLBACK = "No specific guidance for this kind of problem yet. See dashboard/README.md."
SYNC = "coordination-graph/coordgraph.sh sync --confirm coordination "
PIN_MS = 1766221200000
PIN = ("(() => { const R = Date; const T = %d; class D extends R { constructor(...a) { a.length ? super(...a) : super(T); } "
       "static now() { return T; } } window.Date = D; })();" % PIN_MS)


def fixture(name):
    return json.loads((FIX / f"state_{name}.json").read_text())


class _Store:
    def latest(self): return {}
    def sources(self): return {}


class FixtureDash:
    """Real DashboardServer on a free port; /api/state answers `self.snap` (a dict)."""

    def __init__(self, snap=None, web_dir=None):
        self.snap = snap or fixture("clear")
        self.hits = 0
        self.port = pick_port()
        outer = self

        class S(DashboardServer):
            def snapshot(self_):  # noqa: N805
                outer.hits += 1
                return outer.snap

        self.srv = S(("127.0.0.1", self.port), _Store(), lambda *a: outer.snap, web_dir=web_dir or head_web())
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.port}"

    def close(self):
        self.srv.shutdown(); self.srv.server_close()


class Page(Chrome):
    """qalib.Chrome plus a network log (CDP) and a console log."""

    def __init__(self, width=1366, height=768):
        super().__init__(width, height)
        self.cmd("Network.enable")
        self.cmd("Page.addScriptToEvaluateOnNewDocument", source=PIN)

    def drain(self):
        s = self.ws.s; s.settimeout(0.3)
        try:
            while True:
                self.events.append(json.loads(self.ws.recv()))
        except (TimeoutError, OSError):
            pass
        finally:
            s.settimeout(30)

    def requests(self, clear=False):
        self.drain()
        out = [(e["params"]["request"]["method"], e["params"]["request"]["url"])
               for e in self.events if e.get("method") == "Network.requestWillBeSent"]
        if clear:
            self.events.clear()
        return out

    def console_problems(self):
        self.drain()
        out = []
        for e in self.events:
            if e.get("method") == "Log.entryAdded" and e["params"]["entry"]["level"] == "error" and not e["params"]["entry"].get("url", "").endswith("/favicon.ico"):
                out.append(e["params"]["entry"]["text"])
            if e.get("method") == "Runtime.exceptionThrown":
                out.append(str(e["params"]["exceptionDetails"].get("text")))
        return out

    def load(self, base, path="/", ready="document.getElementById('updated') && document.getElementById('updated').textContent !== 'never'", limit=8):
        self.cmd("Page.navigate", url=base + path)
        end = time.time() + limit
        while time.time() < end:
            try:
                if self.js(ready): return True
            except RuntimeError:
                pass
            time.sleep(0.1)
        return False

    def png(self, path):
        Path(path).write_bytes(base64.b64decode(self.cmd("Page.captureScreenshot", format="png")["data"]))


def finding(i, area, kind, source, title, detail=None, cause=None, paths=None):
    f = {"area": area, "cause": cause, "detail": detail or {}, "id": f"qa{i:010d}", "kind": kind, "source": source, "title": title}
    if paths is not None:
        f["paths"] = paths
    return f


def snapshot_with(findings=(), notices=(), stale=False, age=3.0):
    """Clear snapshot with `findings` (area taken from each) and `notices` [(area, source, text)] placed in."""
    s = fixture("clear")
    s["stale"], s["ageS"] = stale, age
    for a in s["areas"]:
        fs = [f for f in findings if f["area"] == a["id"]]
        ns = [{"source": src, "text": t} for ar, src, t in notices if ar == a["id"]]
        a["findings"], a["notices"] = fs, ns
        a["count"] = sum(1 for f in fs if f["cause"] is None) + len(ns)
        a["state"] = "unreadable" if ns else "problems" if fs else "clear"
    return s


def write_json(name, obj):
    (EVID_NEW / name).write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
