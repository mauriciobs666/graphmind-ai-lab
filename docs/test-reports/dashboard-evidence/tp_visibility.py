"""TP-111: tab hidden 90 s while the state changes; then visible. Second tab activated via /json/activate. Output: visibility.json"""
import json, sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees
out = {}
with Stack("vis", tp_trees.CLEAR) as st:
    st.wait_ready(lambda s: complete(s) and not findings(s))
    ch = Chrome(); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 5); ch.js("window.__m='alive'")
    ch.cmd("Target.createTarget", url="about:blank"); time.sleep(1)
    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{ch.port}/json/list"))
    first = [t for t in tabs if "127.0.0.1" in t["url"]][0]; other = [t for t in tabs if t["type"] == "page" and t["url"] == "about:blank"][0]
    urllib.request.urlopen(f"http://127.0.0.1:{ch.port}/json/activate/{other['id']}").read(); time.sleep(2)
    out["vis_hidden"] = ch.js("document.visibilityState")
    mk = f"qa-hidden-{int(time.time())}"
    build(st.repo, {"a/docs/plans/x-coordination.md": ledger("active", f'| U1 | coder | **queued** | none | first |\n| U3 | coder | **paused** | none | ⏸ "{mk}?" — relayed 2026-12-20 |\n')}); st.sync()
    time.sleep(90)
    out["api_has_marker_while_hidden"] = mk in json.dumps(api(st.dash_port)); out["dom_has_marker_after_90s_hidden"] = ch.js(f"document.body.innerText.includes({json.dumps(mk)})")
    t0 = time.time(); urllib.request.urlopen(f"http://127.0.0.1:{ch.port}/json/activate/{first['id']}").read(); seen = None
    while time.time() - t0 < 30:
        if ch.js(f"document.body.innerText.includes({json.dumps(mk)})"): seen = round(time.time() - t0, 1); break
        time.sleep(0.5)
    out["visible_state"] = ch.js("document.visibilityState"); out["dom_shows_marker_after_visible_s"] = seen; out["tab_never_reloaded"] = ch.js("window.__m"); ch.close()
json.dump(out, open(EVID / "visibility.json", "w"), indent=1); print(json.dumps(out, indent=1))
