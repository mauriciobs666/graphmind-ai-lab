"""TP-040 (all-clear), TP-020 (layout/order, placeholder), TP-011 (no reload), TP-062 (no form/button/innerHTML), TP-041. Output: clear.json + screenshots."""
import json, sys, time, re, urllib.request
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *

TREE = {
 "a/docs/plans/x-coordination.md": ledger("active", "| U1 | coder | **queued** | none | first |\n| U2 | coder | **accepted** | none | done |\n"),
 "a/docs/requirements/r.md": doc("Ready for design"), "a/docs/plans/r.md": doc("active"),
 "a/docs/reviews/r.md": doc("active", "## Pass 1\n\nVerdict: approve\n"),
}
out = {}
with Stack("clr", TREE) as st:
    s = st.wait_ready(lambda s: complete(s) and all(a["state"] != "unreadable" for a in s["areas"]))
    out["state_json"] = s
    print(json.dumps(s)[:1500])
    out["clear_status"] = [(a["id"], a["state"], a.get("count"), len(a["findings"])) for a in s["areas"]]
    ch = Chrome(1366, 768)
    try:
        url = f"http://127.0.0.1:{st.dash_port}/"
        ch.goto(url, 6)
        out["h2"] = ch.js("[...document.querySelectorAll('h2')].map(e=>e.textContent.trim())")
        out["h2y"] = ch.js("[...document.querySelectorAll('h2')].map(e=>Math.round(e.getBoundingClientRect().top))")
        out["scroll768"] = ch.js("[document.documentElement.scrollHeight, window.innerHeight]")
        out["probs"] = ch.js("[...document.querySelectorAll('.problem,.chip,.finding')].length")
        out["nothing"] = ch.js("[...document.querySelectorAll('*')].filter(e=>e.children.length==0 && /Nothing to report/.test(e.textContent)).length")
        out["colors"] = ch.js("""(()=>{const bad=[];for(const e of document.querySelectorAll('body *')){const c=getComputedStyle(e);for(const p of ['color','backgroundColor','borderTopColor']){const m=c[p].match(/rgba?\\((\\d+), (\\d+), (\\d+)/);if(m){const [r,g,b]=[+m[1],+m[2],+m[3]];if(r>150&&g<110&&b<110)bad.push([e.tagName,p,c[p]]);if(r>200&&g>120&&b<80)bad.push([e.tagName,p,c[p]]);}}}return bad.slice(0,10)})()""")
        out["coverage_cls"] = ch.js("[...document.querySelectorAll('*')].filter(e=>/Coverage/.test(e.textContent)&&e.children.length<3).map(e=>e.tagName+'.'+e.className+' '+getComputedStyle(e).color).slice(0,6)")
        ch.shot(EVID / "shots/tp040-clear-768.png") if (EVID/"shots").mkdir(exist_ok=True) is None else None
        # TP-011
        ch.js("window.__m=1"); u1 = ch.js("document.body.innerText.match(/\\d\\d:\\d\\d:\\d\\d/)?.[0]")
        time.sleep(33); u2 = ch.js("document.body.innerText.match(/\\d\\d:\\d\\d:\\d\\d/)?.[0]")
        out["tp011"] = {"m": ch.js("window.__m"), "t1": u1, "t2": u2}
        # TP-062
        html = urllib.request.urlopen(url).read().decode(); js = urllib.request.urlopen(url + "static/app.js").read().decode()
        out["tp062_static"] = {"html_len": len(html), "js_len": len(js),
            "form/button/input in html": [t for t in ("<form", "<button", "<input") if t in html.lower()],
            "innerHTML in js": "innerHTML" in js, "fetch(": re.findall(r"fetch\([^)]*\)", js)[:5],
            "href=/src= in js": re.findall(r"(?:href|src)\W{0,6}=", js)[:5]}
        out["tp062_dom"] = ch.js("({form:document.querySelectorAll('form').length,button:document.querySelectorAll('button').length,input:document.querySelectorAll('input,textarea,select').length,a:[...document.querySelectorAll('a')].map(a=>a.href),src:[...document.querySelectorAll('[src]')].map(a=>a.src)})")
        ch.set_viewport(1366, 640); time.sleep(1)
        out["scroll640"] = ch.js("[document.documentElement.scrollHeight, window.innerHeight]")
        ch.shot(EVID / "shots/tp040-clear-640.png")
        ch.set_viewport(1366, 768)
        # TP-041
        build(st.repo, {"a/docs/plans/x-coordination.md": ledger("active", '| U1 | coder | **queued** | none | first |\n| U3 | coder | **paused** | none | ⏸ "which port?" — relayed 2026-12-20 |\n')})
        st.sync(); st.ccg_down(); t0 = time.time()
        def p41(s): 
            return any(f["kind"]=="question" for f in findings(s,"waiting")) and any(f["kind"]=="service-unhealthy" and "ccg" in f["source"] for f in findings(s,"health"))
        while time.time()-t0 < 90:
            s = api(st.dash_port)
            if p41(s): break
            time.sleep(1)
        out["tp041_secs"] = round(time.time()-t0,1)
        out["tp041_findings"] = [(a["id"], [(f["kind"], f.get("source") or f.get("title")) for f in a["findings"]], a["notices"]) for a in s["areas"]]
        time.sleep(3); ch.js("1"); ch.shot(EVID / "shots/tp041.png")
        out["console"] = [e for e in ch.events if e.get("method") in ("Log.entryAdded","Runtime.exceptionThrown")][:10]
    finally:
        ch.close()
json.dump(out, open(EVID / "clear.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != "state_json"}, indent=1, default=str))
