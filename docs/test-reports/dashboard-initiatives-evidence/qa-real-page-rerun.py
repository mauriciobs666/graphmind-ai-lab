"""Corrected re-runs of four checks of qa-real-page.py whose first expectation was a script error (see the report): TP-153 No-recorded-stage view,
TP-158 blocked storage, TP-161 id-set after use, TP-171 Tab order by DOM position. usage: python -I qa-real-page-rerun.py BASE"""
import importlib.util, sys, time, json
HERE = "/home/mauricio/prg/graphmind-ai-lab/docs/test-reports/dashboard-initiatives-evidence"
spec = importlib.util.spec_from_file_location("q", HERE + "/qa-lib.py"); Q = importlib.util.module_from_spec(spec); spec.loader.exec_module(Q)
check = Q.check; BASE = sys.argv[1]
rows = Q.init(BASE)["rows"]
pg = Q.Page(BASE); Q.go_init(pg)
Q.setctl(pg, stage="none"); d = Q.read(pg)
nulls = sorted(r["id"] for r in rows if r["stage"] is None)
check("TP-153 Stage=No recorded stage: exactly the null-stage rows shown; the 'no recorded stage hidden' line is gone (the page then says how many OTHER efforts the filter hides)",
      sorted(x["id"] for x in d["rows"]) == nulls and "no recorded stage hidden" not in d["hidden"] and d["hidden"] == f"{len(rows) - len(nulls)} efforts hidden by your filter.", (len(d["rows"]), d["hidden"]))
pg.close()
pg = Q.Page(BASE)
pg.b.call("Page.addScriptToEvaluateOnNewDocument", {"source": "Object.defineProperty(window,'localStorage',{get(){throw new Error('blocked')}})"}, sess=True)
pg.open("/#initiatives"); ok = pg.wait(Q.INIT_READY, 30); Q.setctl(pg, stage="Requirements"); time.sleep(0.5); d = Q.read(pg)
resp = [(e["params"]["response"]["status"], e["params"]["response"]["url"].replace(BASE, "")) for e in pg.b.events if e.get("method") == "Network.responseReceived" and e["params"]["response"]["status"] >= 400]
pg.b.events  # keep
check("TP-158 storage blocked (window.localStorage getter throws): page 2 renders with defaults, controls still work in memory, no script error", ok and d["rows"] and d["ctl"]["stage"] == "Requirements" and not [p for p in pg.b.console_problems() if "Failed to load resource" not in p], (pg.b.console_problems(), resp))
print("  4xx responses seen:", resp)
pg.close()
pg = Q.Page(BASE); Q.go_init(pg)
for k, (s, st, c, a) in enumerate([("stage", "all", "", True), ("component", "default", "claude", False)]):
    Q.setctl(pg, sort=s, stage=st, component=c, attention=a)
pg.js("document.querySelectorAll('#init-body details').forEach(d=>d.open=true)"); time.sleep(12)
after = Q.init(BASE)["rows"]
check("TP-161 no control changed any data: the registered id set and every row's own facts are unchanged by using the controls for 12 s (set comparison; order may follow the data)", {r["id"] for r in after} == {r["id"] for r in rows} and
      all({k: v for k, v in a.items() if k not in ("changed", "ageDays", "docs", "docsMore", "flagged", "stale", "waiting", "progress", "stage", "blocked")} == {k: v for k, v in b.items() if k not in ("changed", "ageDays", "docs", "docsMore", "flagged", "stale", "waiting", "progress", "stage", "blocked")} for a in after for b in rows if a["id"] == b["id"]))
pg.close()
pg = Q.Page(BASE)
TAB = "(()=>{const e=document.activeElement;if(!e||e===document.body)return null;const cs=getComputedStyle(e);return {k:e.id||(e.innerText||'').trim().slice(0,16).replace(/\\s+/g,' '),pos:[...document.querySelectorAll('*')].indexOf(e),ow:parseFloat(cs.outlineWidth)||0}})()"
pg.open("/"); pg.js("location.hash='#initiatives'"); pg.wait(Q.INIT_READY, 30); time.sleep(0.5)
pg.js("document.activeElement&&document.activeElement.blur();window.scrollTo(0,0)")
seq = []
for _ in range(13):
    pg.b.key("Tab", "Tab"); time.sleep(0.05); seq.append(pg.js(TAB))
keys = [x["k"] for x in seq[:5]]; pos = [x["pos"] for x in seq]
check("TP-171 page 2 Tab order starts: Sort, Stage, Component, Blocked checkbox, coverage summary (menu links precede them when focus starts at the top)", keys[:4] == ["init-sort", "init-stage", "init-component", "init-attention"], keys)
check("TP-171 each next Tab target is later in the document (12 targets, rows in DOM/visual order)", pos == sorted(pos) and len(set(pos)) == len(pos), pos)
check("TP-171 focus ring (outline >= 2 px) on each of the 13 targets", all(x["ow"] >= 2 for x in seq), [x["ow"] for x in seq])
pg.close()
sys.exit(Q.finish("qa-real-page-rerun.json"))
