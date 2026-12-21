"""QA helpers for the initiatives-round pass (docs/test-plans/dashboard.md `## Initiatives round`).

Not a product file. Reuses the repo's stdlib CDP client (`dashboard/tests/test_web_page.py: Browser`) and
`docs/test-reports/dashboard-evidence/qalib.py` (scratch FalkorDB, scratch repo). Run with
`dashboard/.venv/bin/python -I <script>`. Every process it starts is its own and is stopped by pid/name.
"""
import json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

REPO = Path("/home/mauricio/prg/graphmind-ai-lab")
HERE = REPO / "docs/test-reports/dashboard-initiatives-evidence"
sys.path[:0] = [str(REPO / "dashboard"), str(REPO / "dashboard/tests"), str(REPO / "dashboard/.venv/lib/python3.12/site-packages")]
import test_web_page as W  # noqa: E402  (the repo's CDP client)

CHROME = W._chrome()
RESULTS = []


def check(name, ok, info=None):
    RESULTS.append({"name": name, "ok": bool(ok), "info": info})
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "  :: " + str(info)[:700]), flush=True)
    return ok


def get(base, path="/api/state", method="GET", headers=None, timeout=8):
    req = urllib.request.Request(base + path, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def state(base):
    return json.loads(get(base)[2])


def init(base):
    return state(base)["initiatives"]


class Page:
    """One Chromium (own profile = a 'fresh browser context') on `base`."""

    def __init__(self, base, width=1366, height=768, mobile=False):
        self.b = W.Browser(CHROME, base, width, height)
        self.base = base
        self.b.call("Network.enable", sess=True)
        if mobile:
            self.viewport(width, height, True)
        self.b.goto("/nonexistent")
        self.b.wait("document.readyState==='complete'", 90)

    def viewport(self, w, h, mobile=False):
        self.b.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": mobile}, sess=True)

    def open(self, path="/", ready="document.getElementById('updated')&&document.getElementById('updated').textContent!=='never'", timeout=60):
        self.b.goto(path)
        ok = self.b.wait(ready, timeout)
        time.sleep(0.4)
        return ok

    def js(self, e):
        return self.b.js(e)

    def wait(self, e, t=10):
        return self.b.wait(e, t)

    def shot(self, name):
        r = self.b.call("Page.captureScreenshot", {"format": "png"}, sess=True)
        import base64
        (HERE / name).write_bytes(base64.b64decode(r["data"]))

    def requests(self):
        out = []
        for e in self.b.events:
            if e.get("method") == "Network.requestWillBeSent":
                p = e["params"]
                out.append((p["request"]["method"], p["request"]["url"]))
        return out

    def close(self):
        self.b.close()


INIT_READY = "document.querySelectorAll('#init-body li.effort').length>0 || /Cannot|No registered|Status not current/.test(document.getElementById('init-body').textContent)"


def go_init(pg, extra_ready=None):
    pg.open("/")
    pg.js("location.hash='#initiatives'")
    return pg.wait(extra_ready or INIT_READY, 40)


SET = """((id,v)=>{const e=document.getElementById(id); if(e.type==='checkbox') e.checked=!!v; else e.value=v;
 e.dispatchEvent(new Event('change',{bubbles:true}));return e.type==='checkbox'?e.checked:e.value})"""


def setctl(pg, **kw):
    for k, v in kw.items():
        pg.js(f"({SET})({json.dumps('init-' + k)},{json.dumps(v)})")
    time.sleep(0.15)


READ = """(()=>{const li=[...document.querySelectorAll('#init-body li.effort')];
 const sec=document.querySelector('#init-body details[data-key="init:section"]');
 return {rows:li.map(x=>({id:x.dataset.id,state:x.dataset.state,flagged:x.dataset.flagged==='true',folded:!!(sec&&sec.contains(x)),
   text:x.querySelector('summary').innerText.replace(/\\s+/g,' '),tier:!!x.querySelector('.tier'),reason:(x.querySelector('.reason')||{}).textContent||''})),
  hidden:document.getElementById('init-hidden').hidden?'':document.getElementById('init-hidden').textContent,
  heads:[...document.querySelectorAll('#init-body h3')].map(h=>h.textContent),
  secTitle:sec?sec.querySelector('summary').textContent:null, secOpen:sec?sec.open:null,
  coverage:(document.querySelector('#init-body details[data-key="init:coverage"] summary')||{}).textContent||null,
  notices:[...document.querySelectorAll('#init-body .notices li')].map(x=>x.innerText.replace(/\\s+/g,' ')),
  findings:[...document.querySelectorAll('#init-body .findings li')].map(x=>x.innerText.replace(/\\s+/g,' ')),
  muted:[...document.querySelectorAll('#init-body > p.muted')].map(x=>x.textContent),
  ctl:{sort:document.getElementById('init-sort').value,stage:document.getElementById('init-stage').value,
       component:document.getElementById('init-component').value,attention:document.getElementById('init-attention').checked},
  comps:[...document.getElementById('init-component').options].map(o=>o.value)}})()"""


def read(pg):
    return pg.js(READ)


# the independent model of FR-5 / FR-9 / FR-10 (written from the requirements, not from initiatives.js)
PIPE = ["Requirements", "Design", "Building", "Testing", "Delivered", "Archived"]


def attention(r):
    return bool(r["waiting"]) or (r["blocked"] is not None and bool(r["blocked"]["by"]))


def model(rows, sort="default", stage="default", component="", att=False):
    def comp_att(r):
        return (component == "" or r["component"] == component) and (not att or attention(r))
    shown, nostage, other = [], [], 0
    for r in rows:
        if stage == "default":
            ok = r["stage"] is not None and comp_att(r)
        elif stage == "all":
            ok = comp_att(r)
        elif stage == "none":
            ok = r["stage"] is None and comp_att(r)
        else:
            ok = r["stage"] == stage and comp_att(r)
        if ok:
            shown.append(r)
        elif stage == "default" and r["stage"] is None and comp_att(r):
            nostage.append(r)
        else:
            other += 1
    return shown, nostage, other


def key_ok(sort, seq):
    """True when `seq` (rows of one section, in displayed order) is consistent with the explicit sort/default order."""
    def ch(r):
        return r["changed"] or ""
    for a, b in zip(seq, seq[1:]):
        if sort == "default":
            if a["flagged"] != b["flagged"] and not a["flagged"]:
                return False
            if a["flagged"] == b["flagged"]:
                if (a["changed"] is None) != (b["changed"] is None) and a["changed"] is None:
                    return False
                if a["changed"] and b["changed"] and a["changed"] < b["changed"]:
                    return False
        elif sort == "changed":
            if (a["changed"] is None) != (b["changed"] is None) and a["changed"] is None:
                return False
            if a["changed"] and b["changed"] and a["changed"] < b["changed"]:
                return False
        elif sort == "stage":
            ia = PIPE.index(a["stage"]) if a["stage"] else 99
            ib = PIPE.index(b["stage"]) if b["stage"] else 99
            if ia > ib:
                return False
        elif sort == "component":
            if a["component"].lower() > b["component"].lower():
                return False
    return True


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1, default=str))


def finish(name):
    dump(name, RESULTS)
    bad = [r for r in RESULTS if not r["ok"]]
    print(f"\n{len(RESULTS) - len(bad)} pass, {len(bad)} fail")
    return 1 if bad else 0
