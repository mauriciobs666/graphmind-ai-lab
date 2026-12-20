"""AC-13 pair matrix, black-box. Enumeration derived from the code (registry, model, compose._notice); oracle = the plan's §4 table
keys parsed from docs/plans/dashboard3.md (independent of guidance.js). Usage: .venv/bin/python -I gq_ac13_matrix.py [web_dir] [out.json]
web_dir lets a mutant copy of dashboard/web be served instead of the real one."""
import re, sys, json, shutil, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from gqlib import *
from dashboard.config import load
from dashboard.model import FINDING_KINDS, REASON_CLASSES
from dashboard.registry import SEAMS_SOURCE, build_checks
from dashboard.compose import _notice
import dashboard.server as srvmod

web = Path(sys.argv[1]) if len(sys.argv) > 1 else None
out = sys.argv[2] if len(sys.argv) > 2 else "ac13_matrix.json"
checks = build_checks(load({}))
areas_of = {c.source: c.areas for c in checks}; areas_of[SEAMS_SOURCE] = ("health",)
health = [c.source for c in checks if "health" in c.areas] + [SEAMS_SOURCE]
every = list(areas_of)
plan = (REPO / "docs/plans/dashboard3.md").read_text()
keys = set(re.findall(r"^\| `((?:finding|notice|banner):[^`]+?)` \|", plan.replace("\\|", "|"), re.M))
print("plan keys:", len(keys))
KIND_AREA = {"question": "waiting", "unplanned-requirement": "waiting", "needs-changes": "waiting", "blocked-unit": "execution",
             "blocked-item": "execution", "graph-drift": "execution", "source-unreadable": "execution", "test-seams-enabled": "health"}

def expected(cands): return next((k for k in cands if k in keys), None)

pairs = []
for s in health:
    for r in sorted(REASON_CLASSES):
        pairs.append(("service", s, r, [f"finding:{s}|{r}", f"finding:*|{r}"]))
for s in every:
    for k in sorted(FINDING_KINDS - {"service-unhealthy"}):
        pairs.append(("kind", s, k, [f"finding:{s}|{k}"]))
    for r in sorted(REASON_CLASSES):
        pairs.append(("notice", s, r, [f"notice:{s}|{r}", f"notice:*|{r}"]))
# a couple of pairs outside the enumeration and unknown shapes
pairs += [("service", "no-such-source", "refused", ["finding:no-such-source|refused", "finding:*|refused"]),
          ("service", "falkordb-dev", "brand-new-reason", ["finding:falkordb-dev|brand-new-reason", "finding:*|brand-new-reason"]),
          ("kind", "coordination", "brand-new-kind", ["finding:coordination|brand-new-kind"]),
          ("notice", "coordination", "brand-new-reason", ["notice:coordination|brand-new-reason", "notice:*|brand-new-reason"])]

def build(pair, i):
    kind, s, last, _ = pair
    if kind == "service":
        return snapshot_with([finding(i, "health", "service-unhealthy", s, f"{s} is unhealthy: {last}", {"reason": last, "hint": "h"})])
    if kind == "kind":
        ar = KIND_AREA.get(last, "execution")
        return snapshot_with([finding(i, ar, last, s, f"title {last}", {"count": "1", "files": "x.md (changed)"} if last == "graph-drift" else {})])
    ar = areas_of.get(s, ("execution",))[0]
    text = _notice(s, last)["text"]
    return snapshot_with([], [(ar, s, text)])

kw = {}
d = FixtureDash(web_dir=web)
if web:
    d.srv.web_dir = web
page = Page()
results, fails = [], []
READ = """(()=>{const ds=[...document.querySelectorAll('li.finding details, li.notice details')];
ds.forEach(d=>d.open=true);
const g=[...document.querySelectorAll('li.finding details .guidance, li.notice details .guidance')];
return {rows:ds.length, blocks:g.map(n=>({tag:n.tagName, cls:n.className, text:n.textContent, labels:[...n.querySelectorAll('dt')].map(x=>x.textContent), dds:[...n.querySelectorAll('dd')].map(x=>x.textContent)}))}})()"""
seen_text = {}
for i, pair in enumerate(pairs):
    d.snap = build(pair, i)
    assert page.load(d.url), pair
    page.js("1"); 
    ready = page.js("document.querySelectorAll('li.finding, li.notice').length")
    r = page.js(READ)
    exp = expected(pair[3])
    rec = {"pair": pair[:3], "expectedKey": exp, "rows": r["rows"], "nblocks": len(r["blocks"])}
    ok = r["rows"] == 1 and len(r["blocks"]) == 1
    if ok:
        b = r["blocks"][0]
        if exp is None:
            ok = b["text"] == FALLBACK and b["tag"] == "P"
            rec["got"] = "fallback" if ok else b["text"][:80]
        else:
            ok = (b["tag"] == "DL" and b["labels"] == ["What it means", "How to fix it", "Why it matters"] and all(x.strip() for x in b["dds"]))
            rec["got"] = "guidance" if ok else b["text"][:80]
            if ok:
                if "*" not in exp:
                    if b["text"] in seen_text and seen_text[b["text"]] != exp:
                        ok = False; rec["got"] = f"same text as {seen_text[b['text']]}"
                    seen_text[b["text"]] = exp
    rec["ok"] = ok
    results.append(rec)
    if not ok: fails.append(rec)
print("pairs:", len(pairs), "ok:", sum(r["ok"] for r in results), "fail:", len(fails))
for f in fails[:15]: print(" FAIL", f)

# banners
banners = {}
for name, snap, expect_key in [("stale", snapshot_with(stale=True, age=74.2), "banner:stale")]:
    d.snap = snap; page.load(d.url)
    page.js("document.querySelector('#banner details').open = true")
    banners[name] = page.js("(()=>{const g=document.querySelector('#banner .guidance');return g?{tag:g.tagName,text:g.textContent,labels:[...g.querySelectorAll('dt')].map(x=>x.textContent)}:null})()")
d.snap = snapshot_with(); page.load(d.url, ready="1"); 
page.js("window.__x=1")
# fetch-failed: stop answering with 503
d.snap = None
page.cmd("Page.navigate", url=d.url); import time; time.sleep(0.5)
srv_snapshot = d.srv.snapshot
d.srv.snapshot = lambda: (_ for _ in ()).throw(RuntimeError("boom"))  # real server answers 500
page.load(d.url, ready="document.getElementById('banner') && !document.getElementById('banner').hidden")
page.js("document.querySelector('#banner details') && (document.querySelector('#banner details').open = true)")
banners["fetch-failed"] = page.js("(()=>{const g=document.querySelector('#banner .guidance');return g?{tag:g.tagName,text:g.textContent,labels:[...g.querySelectorAll('dt')].map(x=>x.textContent)}:null})()")
banners["fetch-failed-summary"] = page.js("(document.querySelector('#banner summary')||{}).textContent")
print("banners:", json.dumps(banners)[:700])
write_json(out, {"web": str(web) if web else "real", "plan_keys": sorted(keys), "pairs": len(pairs), "fail": len(fails), "failures": fails, "results": results, "banners": banners, "console": page.console_problems()})
page.close(); d.close()
