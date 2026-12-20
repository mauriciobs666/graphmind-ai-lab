"""TP-055 DOM recheck after one poll; EX-1 extra hostile (review verdict markup, odd filenames); EX-4 start before sources exist / docker unreachable."""
import json, sys, time, os
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees
out = {}
def dom(ch): return ch.js("({nothing:[...document.querySelectorAll('*')].filter(e=>/Nothing to report/.test(e.textContent)&&e.children.length==0&&e.offsetParent!==null).length,text:document.body.innerText})")
hostile_review = doc("active", "## Pass 1\n\nVerdict: needs changes <img src=x onerror=\"window.__pwn=9\"> <script>window.__pwn=8</script> javascript:window.__pwn=7 ]]> `x`\n")
tree = dict(tp_trees.CLEAR); tree["a/docs/reviews/rv-<i>x.md"] = hostile_review; tree["a/docs/plans/rv-<i>x.md"] = doc("active"); tree["a/docs/reviews/rv-\"q'.md"] = hostile_review
with Stack("misc", tree) as st:
    st.wait_ready(lambda s: complete(s) and sum(1 for f in findings(s) if f["kind"] == "needs-changes") >= 2)
    ch = Chrome(); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 6); ch.js("document.querySelectorAll('details').forEach(d=>d.open=true)")
    out["ex1_review"] = {"pwn": ch.js("window.__pwn===undefined?null:window.__pwn"), "imgs": ch.js("document.images.length"), "scripts": ch.js("document.scripts.length"), "onattr": ch.js("[...document.querySelectorAll('*')].filter(e=>[...e.attributes].some(a=>/^on/i.test(a.name))).length"),
        "titles": [f["title"] for f in findings(api(st.dash_port), "waiting")], "verdicts": [f["detail"].get("verdict") for f in findings(api(st.dash_port), "waiting")]}
    ch.shot(EVID / "shots/ex1-review-markup.png")
    # TP-055 DOM after one poll
    stop_c(st.n_coord); t0 = time.time(); dd = None
    while time.time() - t0 < 40:
        d = dom(ch)
        if d["nothing"] == 1 and "Cannot read coordination" in d["text"]: dd = round(time.time() - t0, 1); break   # only Health says Nothing to report
        time.sleep(1)
    out["tp055_dom_after_stop"] = {"secs_to_dom": dd, "text": dom(ch)["text"][:400]}
    ch.shot(EVID / "shots/tp055-dom.png"); ch.close()
    # EX-4a: dashboard restarted with sources gone (coordination stopped above, dev stopped, chat killed)
    stop_c(st.n_dev); st.chat.kill(); st.stop_dash(); st.start_dash(); time.sleep(20)
    s = api(st.dash_port); out["ex4_all_sources_down"] = {"states": [(a["id"], a["state"], a["count"], [n["text"] for n in a["notices"]]) for a in s["areas"]], "health": [(f["source"], f["detail"].get("reason")) for f in findings(s, "health")], "proc_alive": st.proc.poll() is None,
        "healthz": urllib.request.urlopen(f"http://127.0.0.1:{st.dash_port}/healthz").status}
    # EX-4b: docker unreachable
    st.stop_dash(); st.start_dash(DASHBOARD_DOCKER_HOST="unix:///nonexistent.sock"); time.sleep(25)
    s = api(st.dash_port); out["ex4_docker_unreachable"] = [(f["source"], f["detail"].get("reason")) for f in findings(s, "health") if f["source"] == "cypher-mcp"]
    out["ex4_docker_children"] = sh("pgrep", "-af", "docker run", check=False).stdout[-300:]
    st.stop_dash(); time.sleep(2); out["ex4_zombies"] = sh("bash", "-c", "ps -eo stat,ppid,cmd | awk '$1 ~ /Z/' | head -3", check=False).stdout
json.dump(out, open(EVID / "misc.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)[:4000])
