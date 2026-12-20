"""TP-042 (definition set), TP-030 (disclosures/coverage), TP-060 on scratch (body + graph counts), TP-020 placeholder, TP-111 (hidden tab)."""
import json, sys, time, subprocess
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees
out = {}
def rc(port, *a): return subprocess.run(["redis-cli", "-p", str(port), *a], capture_output=True, text=True).stdout.strip()
def counts(st): return [rc(st.p_coord, "GRAPH.RO_QUERY", "coordination", "MATCH (n) RETURN count(n)"), rc(st.p_coord, "GRAPH.RO_QUERY", "coordination", "MATCH ()-[e]->() RETURN count(e)"), rc(st.p_coord, "GRAPH.LIST"), rc(st.p_dev, "GRAPH.LIST")]
with Stack("defs", tp_trees.DEFS) as st:
    s = st.wait_ready(lambda s: complete(s) and any(f["kind"] == "question" for f in findings(s)))
    time.sleep(16); s = api(st.dash_port)
    def label(f):
        d = f["detail"]
        return {"question": lambda: "question:" + f["title"].split(":")[0], "unplanned-requirement": lambda: "unplanned:" + d["requirement"], "needs-changes": lambda: "needs-changes:" + d["review"],
                "blocked-unit": lambda: "blocked-unit:" + str(d.get("unit")), "blocked-item": lambda: "blocked-item:" + str(d.get("ref"))}.get(f["kind"], lambda: f["kind"] + ":" + f["title"])()
    got = {a["id"]: {label(f) for f in a["findings"]} for a in s["areas"]}
    out["tp042"] = {"got": {k: sorted(v) for k, v in got.items()}, "expected": {k: sorted(v) for k, v in tp_trees.DEFS_EXPECT.items()}, "notices": [a["notices"] for a in s["areas"]], "coverage": area(s, "execution")["coverage"],
                    "nosubj_detail": [f["detail"] for f in findings(s, "waiting") if f["kind"] == "needs-changes" and "rv-nosubj" in f["title"]],
                    "match": all(got.get(k, set()) == v for k, v in tp_trees.DEFS_EXPECT.items()) and not got.get("health")}
    print(json.dumps(out["tp042"], indent=1), flush=True)
    # TP-060 on scratch: body, counts
    before = counts(st)
    subprocess.run(["python3", str(EVID / "tp_http.py"), str(st.dash_port), "e2"], cwd=EVID, capture_output=True)
    after = counts(st); out["tp060_e2"] = {"before": before, "after": after, "equal": before == after}
    # TP-030: 10 paused + 3 drift
    rows = "".join(f'| P{i} | coder | **paused** | none | ⏸ "question number {i}?" — relayed 2026-12-{10+i} |\n' for i in range(10))
    base = tp_trees.DEFS["a/docs/plans/x-coordination.md"] + rows
    build(st.repo, {"a/docs/plans/x-coordination.md": base}); st.sync()
    for f in ("a/docs/requirements/rq4.md", "a/docs/reviews/rv-ok.md", "a/docs/BACKLOG.md"):
        p = st.repo / f; p.write_text(p.read_text() + "\nedited without sync\n")
    time.sleep(2); st.wait_ready(lambda s: sum(1 for f in findings(s, "waiting") if f["kind"] == "question") == 11 and any(f["kind"] == "graph-drift" for f in findings(s, "execution")), 100)
    ch = Chrome(1366, 2600); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 6)
    summ = ch.js("[...document.querySelectorAll('section')].map(s=>({h:s.querySelector('h2')?.innerText, rows:s.querySelectorAll(':scope > ul > li, :scope > .findings > *, :scope .finding').length}))")
    out["tp030_summary_structure"] = summ
    out["tp030_dom_waiting_html"] = ch.js("document.querySelector('section')?.outerHTML.slice(0,1500)")
    ch.js("document.querySelectorAll('details').forEach(d=>d.open=true)"); time.sleep(1)
    out["tp030_text_open"] = ch.js("document.body.innerText")
    ch.shot(EVID / "shots/tp030-open.png")
    out["tp030_drift_json"] = [f for f in findings(api(st.dash_port), "execution") if f["kind"] == "graph-drift"]
    out["tp030_coverage_json"] = area(api(st.dash_port), "execution")["coverage"]
    out["tp030_cov_el"] = ch.js("[...document.querySelectorAll('details')].filter(d=>/Coverage/.test(d.innerText)).map(d=>({cls:d.className,color:getComputedStyle(d).color,inner:d.innerText}))")
    ch.close()
    # TP-020 placeholder
    ch = Chrome(1366, 768)
    ch.cmd("Network.enable"); ch.cmd("Network.setBlockedURLs", urls=["*api/state*"])
    ch.goto(f"http://127.0.0.1:{st.dash_port}/", 6)
    out["tp020_placeholder"] = {"h2": ch.js("[...document.querySelectorAll('h2')].map(e=>e.textContent.trim())"), "text": ch.js("document.body.innerText"), "nothing_visible": ch.js("[...document.querySelectorAll('*')].filter(e=>/Nothing to report/.test(e.textContent)&&e.children.length==0&&e.offsetParent!==null&&getComputedStyle(e).visibility!=='hidden').length")}
    ch.shot(EVID / "shots/tp020-placeholder.png"); ch.close()
    # TP-111 hidden tab
    ch = Chrome(1366, 768); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 5)
    t2 = json.load(urllib.request.urlopen(f"http://127.0.0.1:{ch.port}/json/new?about:blank", method="PUT")) if False else None
    ch.cmd("Target.createTarget", url="about:blank")
    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{ch.port}/json/list")); other = [t for t in tabs if t["type"] == "page" and t["url"] == "about:blank"][0]
    first = [t for t in tabs if "127.0.0.1" in t["url"]][0]
    urllib.request.urlopen(f"http://127.0.0.1:{ch.port}/json/activate/{other['id']}").read()
    time.sleep(2); out["tp111_vis_after_switch"] = ch.js("document.visibilityState")
    mk = f"qa-hidden-{int(time.time())}"
    build(st.repo, {"a/docs/plans/x-coordination.md": base.replace("which port?", mk)}); st.sync()
    time.sleep(90 if out["tp111_vis_after_switch"] == "hidden" else 5)
    out["tp111_hidden_dom_has_marker"] = ch.js(f"document.body.innerText.includes({json.dumps(mk)})")
    urllib.request.urlopen(f"http://127.0.0.1:{ch.port}/json/activate/{first['id']}").read(); t0 = time.time()
    seen = None
    while time.time() - t0 < 30:
        if ch.js(f"document.body.innerText.includes({json.dumps(mk)})"): seen = time.time() - t0; break
        time.sleep(0.5)
    out["tp111_visible_after_s"] = seen; out["tp111_vis_final"] = ch.js("document.visibilityState"); ch.close()
json.dump(out, open(EVID / "defs.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("tp030_text_open", "tp042", "tp030_dom_waiting_html")}, indent=1, default=str)[:6000])
