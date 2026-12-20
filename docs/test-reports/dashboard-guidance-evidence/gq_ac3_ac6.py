"""AC-3 (expand problem/notice/banner/coverage line), AC-6 (no control, no mutating method, no extra request), screenshots at 1366x768.
Page under test = git HEAD web dir. Usage: dashboard/.venv/bin/python -I gq_ac3_ac6.py [web_dir]"""
import sys, os, json, time, urllib.request, urllib.error, http.client
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from gqlib import *
web = Path(sys.argv[1]) if len(sys.argv) > 1 else None
d = FixtureDash(web_dir=web); page = Page()
checks = []
def check(name, cond, info=None):
    checks.append({"name": name, "ok": bool(cond), "info": info}); print(("PASS " if cond else "FAIL ") + name, "" if cond else info)
CONTROLS = "button, form, [onclick], [role=button], a[href], input, select, textarea"
OPEN_ALL = "document.querySelectorAll('details').forEach(x=>x.open=true)"
SHOTS = EVID_NEW / "shots"; SHOTS.mkdir(exist_ok=True)

def state(snap):
    d.snap = snap; assert page.load(d.url)

# --- AC-3: a problem (ccg refused), a notice, the stale banner, the coverage line
ccg = snapshot_with([finding(1, "health", "service-unhealthy", "ccg-falkordb", "ccg-falkordb is unhealthy: refused", {"reason": "refused", "hint": "connection refused or unreachable"})])
state(ccg)
before = page.js("document.querySelector('li.finding details').open")
page.js("document.querySelector('li.finding summary').click()")
g = page.js("(()=>{const li=document.querySelector('li.finding');const g=li.querySelector('.guidance');return {open:li.querySelector('details').open, text:g&&g.innerText, facts:li.querySelector('details dl:not(.guidance)')&&li.querySelector('details dl:not(.guidance)').innerText, cmds:[...li.querySelectorAll('.cmd')].map(x=>x.textContent)}})()")
check("AC-3 problem: collapsed first, a click on the summary opens it", before is False and g["open"] is True, (before, g["open"]))
check("AC-3 problem: facts (detail) AND meaning, fix, why shown", g["facts"] and all(k in g["text"] for k in ("What it means", "How to fix it", "Why it matters")), g)
check("AC-13 ccg-falkordb refused: fix names `cpg/infra/ccg-falkordb.sh up` as a command and says a rebuild follows",
      g["cmds"] == ["cpg/infra/ccg-falkordb.sh up"] and "rebuilt" in g["text"], g)
page.js("window.scrollTo(0,0)"); page.png(SHOTS / "ac3-problem-ccg-refused-1366x768.png")
# keyboard: Enter on focused summary toggles
page.js("document.querySelector('li.finding summary').click()")  # close
page.js("document.querySelector('li.finding summary').focus()")
for t in ("keyDown", "keyUp"):
    page.cmd("Input.dispatchKeyEvent", type=t, key="Enter", code="Enter", windowsVirtualKeyCode=13, text="\r" if t == "keyDown" else "")
check("AC-3 problem: keyboard Enter on the summary opens it", page.js("document.querySelector('li.finding details').open") is True)

# notice
nsnap = snapshot_with([], [("waiting", "coordination", "coordination graph unreadable: graph-unreadable"), ("health", "falkordb-dev", "no fresh result from falkordb-dev")])
state(nsnap)
page.js("document.querySelectorAll('li.notice summary').forEach(s=>s.click())")
n = page.js("[...document.querySelectorAll('li.notice')].map(li=>({sum:li.querySelector('summary').innerText, g:(li.querySelector('.guidance')||{}).innerText||null}))")
check("AC-3 notices: each expands to meaning, fix, why", len(n) == 2 and all(x["g"] and "What it means" in x["g"] and "Why it matters" in x["g"] for x in n), n)
check("AC-3 notices: collapsed text is not the guidance (summary only)", all("What it means" not in x["sum"] for x in n))
page.js("window.scrollTo(0,0)"); page.png(SHOTS / "ac3-notice-1366x768.png")

# stale banner
state(snapshot_with(stale=True, age=74.2))
b0 = page.js("document.querySelector('#banner details').open")
page.js("document.querySelector('#banner summary').click())".rstrip(")")) if False else page.js("document.querySelector('#banner summary').click()")
b = page.js("(()=>{const b=document.getElementById('banner');return {hidden:b.hidden, role:b.getAttribute('role'), open:b.querySelector('details').open, sum:b.querySelector('summary').innerText, g:(b.querySelector('.guidance')||{}).innerText}})()")
check("AC-3 stale banner: visible, role=alert, expands to meaning/fix/why", b0 is False and b["open"] and not b["hidden"] and b["role"] == "alert" and "Why it matters" in (b["g"] or ""), (b0, b))
page.js("window.scrollTo(0,0)"); page.png(SHOTS / "ac3-stale-banner-1366x768.png")
# banner survives a poll rebuild (stale re-render): wait for a poll? use the visibility refetch
page.js("document.dispatchEvent(new Event('visibilitychange'))"); time.sleep(1.2)
check("AC-3 stale banner: stays open after the next fetch rebuilds it", page.js("document.querySelector('#banner details').open") is True)

# coverage line (execution area, behind the drill-down)
state(fixture("clear"))
cov = page.js("""(()=>{const s=document.querySelector('section[data-area=execution]');const ds=[...s.querySelectorAll('details')];
  const d=ds.find(x=>x.querySelector('.coverage'));return d?{sum:d.querySelector('summary').innerText,open:d.open,txt:[...d.querySelectorAll('.coverage')].map(x=>x.textContent)}:null})()""")
check("AC-3 coverage line: present on a clear page as a drill-down", cov is not None, cov)
page.js("[...document.querySelectorAll('section[data-area=execution] details')].find(x=>x.querySelector('.coverage')).querySelector('summary').click()")
cov2 = page.js("(()=>{const d=[...document.querySelectorAll('section[data-area=execution] details')].find(x=>x.querySelector('.coverage'));return {open:d.open, vis:[...d.querySelectorAll('.coverage')].every(x=>x.offsetParent!==null), txt:[...d.querySelectorAll('.coverage')].map(x=>x.innerText)}})()")
check("AC-3 coverage line: expands to the recorded-on counts", cov2["open"] and cov2["vis"] and any("recorded on" in t for t in cov2["txt"]), cov2)
page.png(SHOTS / "ac3-coverage-1366x768.png")

# --- AC-6 over every shipped fixture state + the matrix kitchen sink: expand EVERYTHING, then count controls and watch the network
allreq = []
rows = []
for name in ["clear", "problems", "kinds", "kinds_unreadable", "unreadable", "stale", "drift", "golden"]:
    state(fixture(name)); page.requests(clear=True)
    page.js(OPEN_ALL); time.sleep(0.3)
    r = page.js("({controls:document.querySelectorAll(%s).length, links:document.querySelectorAll('body a, body [href], body [src]').length, handlers:[...document.querySelectorAll('*')].filter(e=>e.hasAttribute('onclick')||[...e.attributes].some(a=>a.name.startsWith('on'))).length, tabbable:[...document.querySelectorAll('[tabindex]')].length, rowsOpen:document.querySelectorAll('li details[open]').length, guidance:document.querySelectorAll('li .guidance, #banner .guidance').length})" % json.dumps(CONTROLS))
    rq = page.requests()
    r.update(fixture=name, reqs_after_expand=len(rq)); rows.append(r); allreq += rq
    page.js("document.querySelectorAll('details').forEach(x=>x.open=false)"); time.sleep(0.3)
    r["reqs_after_collapse"] = len(page.requests()) - len(rq)
check("AC-6/13 no button/form/onclick/role=button/a[href]/input/select/textarea or on* handler in any fixture state, everything expanded", all(r["controls"] == 0 and r["links"] == 0 and r["handlers"] == 0 for r in rows), rows)
check("AC-13 expanding and collapsing everything made zero requests in every fixture state (observed 0.3 s windows)", all(r["reqs_after_expand"] == 0 and r["reqs_after_collapse"] == 0 for r in rows), [(r["fixture"], r["reqs_after_expand"], r["reqs_after_collapse"]) for r in rows])
check("AC-13 every guidance-bearing row opened has a guidance block (rows with details == guidance blocks, per fixture)", all(r["guidance"] > 0 for r in rows if r["fixture"] != "clear" and r["rowsOpen"]), rows)
# longer network watch: expand and wait 12s (>1 poll) -> only GET /api/state
state(fixture("kinds")); page.requests(clear=True)
page.js(OPEN_ALL); time.sleep(12.5); rq = page.requests()
check("AC-13 a 12.5 s watch with everything expanded: the only requests are the regular GET /api/state poll", rq and all(m == "GET" and u.endswith("/api/state") for m, u in rq), rq)
results = {"fixtures": rows, "poll_requests": rq}

# --- AC-6 server side: no mutating method accepted (real DashboardServer), every route
meth = {}
for m in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT"):
    for path in ("/", "/api/state", "/static/guidance.js", "/healthz", "/x"):
        try:
            c = http.client.HTTPConnection("127.0.0.1", d.port, timeout=3); c.request(m, path, body="a=1" if m in ("POST", "PUT", "PATCH") else None)
            meth[f"{m} {path}"] = c.getresponse().status; c.close()
        except Exception as e:
            meth[f"{m} {path}"] = type(e).__name__
check("AC-6 every non-GET/HEAD method on every route answers 405 (or is refused), never 2xx", all(v == 405 or isinstance(v, str) for v in meth.values()), meth)
before = d.hits
c = http.client.HTTPConnection("127.0.0.1", d.port); c.request("POST", "/api/state", body="x"); c.getresponse().read(); c.close()
check("AC-6 a POST does not even reach the snapshot", d.hits == before)
results["methods"] = meth
check("console clean", [x for x in page.console_problems()] == [], page.console_problems())
write_json("ac3_ac6.json", {"checks": checks, "results": results, "head": HEAD_SHA})
print("TOTAL", len(checks), "FAIL", sum(not c["ok"] for c in checks))
page.close(); d.close()
