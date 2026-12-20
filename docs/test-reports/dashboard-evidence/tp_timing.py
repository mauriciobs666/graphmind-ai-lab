"""Latency samples (AC-1, AC-5, AC-9): N samples per item, random pre-fault delay (cycle phase), open Chromium tab never reloaded.

Re-runnable:  dashboard/.venv/bin/python tp_timing.py <group> [N]    groups: ac1_ac9 | dev | ccg_chat
Writes latency-<group>.json next to this file. t0 definitions are in the plan (docs/test-plans/dashboard.md 5.2, 5.4, 5.7).
Own containers/processes only (qa-dash-*, ccg-falkordb-tw-<own port>, own stub, own dashboard)."""
import json, random, statistics, sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees

LIMIT = 120

def poll(st, ch, api_pred, dom_text, want_present, t0):
    """seconds from t0 until the API (and the open tab's DOM) first show the condition; None if > LIMIT."""
    t_api = t_dom = None
    while time.time() - t0 < LIMIT and (t_api is None or t_dom is None):
        now = time.time() - t0
        if t_api is None:
            try:
                if api_pred(api(st.dash_port)): t_api = now
            except Exception: pass
        if t_dom is None:
            try:
                if bool(ch.js(f"document.body.innerText.includes({json.dumps(dom_text)})")) == want_present: t_dom = now
            except Exception: pass
        time.sleep(1)
    return t_api, t_dom

def dom_present(s, source):  # health finding naming the service
    return any(f["kind"] == "service-unhealthy" and f["source"] == source for f in findings(s, "health"))

def summarize(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return {"n": len(rows), "got": len(v), "p50": round(statistics.median(v), 1) if v else None, "max": round(max(v), 1) if v else None, "min": round(min(v), 1) if v else None}

def run_group(group, N):
    res = {"group": group, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "limit_s": LIMIT, "samples": {}}
    files = tp_trees.CLEAR
    with Stack(group[:4], files, extra_env={}) as st:
        if group == "dev": st.chat_mode(f"follow:{st.p_dev}")
        st.wait_ready(lambda s: complete(s) and not findings(s))
        ch = Chrome(); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 5); ch.js("window.__m='alive'")
        led = "a/docs/plans/x-coordination.md"
        try:
            if group == "ac1_ac9":
                A1, D1, A9, D9 = [], [], [], []
                for i in range(N):
                    marker = f"qa-marker-{i}-{random.randint(1000,9999)}"
                    time.sleep(random.uniform(0, 15)); ph = None
                    build(st.repo, {led: ledger("active", f'| U1 | coder | **queued** | none | first |\n| U3 | coder | **paused** | none | ⏸ "{marker}?" — relayed 2026-12-20 |\n')})
                    st.sync(); t0 = time.time()
                    a, d = poll(st, ch, lambda s: marker in json.dumps(s), marker, True, t0)
                    A1.append({"i": i, "api_s": a, "dom_s": d})
                    time.sleep(random.uniform(0, 15))
                    build(st.repo, {led: ledger("active", "| U1 | coder | **queued** | none | first |\n")})
                    st.sync(); t0 = time.time()
                    a, d = poll(st, ch, lambda s: marker not in json.dumps(s), marker, False, t0)
                    D1.append({"i": i, "api_s": a, "dom_s": d})
                    print("ac1", i, A1[-1], D1[-1], flush=True)
                res["samples"]["TP-010 appearance (t0 = sync exit)"] = A1
                res["samples"]["TP-010 disappearance (t0 = sync exit)"] = D1
                for i in range(N):
                    time.sleep(random.uniform(0, 15))
                    build(st.repo, {led: ledger("active", f"| U1 | coder | **queued** | none | first edit {i} |\n")})
                    t0 = time.time()
                    a, d = poll(st, ch, lambda s: any(f["kind"] == "graph-drift" for f in findings(s, "execution")), "behind the files", True, t0)
                    A9.append({"i": i, "api_s": a, "dom_s": d})
                    if i == 0:
                        s = api(st.dash_port); res["drift_finding_sample"] = [f for f in findings(s, "execution") if f["kind"] == "graph-drift"]
                        ch.shot(EVID / "shots/tp090-drift.png")
                    st.sync(); t0 = time.time()
                    a, d = poll(st, ch, lambda s: not any(f["kind"] == "graph-drift" for f in findings(s, "execution")), "behind the files", False, t0)
                    D9.append({"i": i, "api_s": a, "dom_s": d})
                    print("ac9", i, A9[-1], D9[-1], flush=True)
                res["samples"]["TP-090 drift appears (t0 = file write)"] = A9
                res["samples"]["TP-090 drift clears (t0 = sync exit)"] = D9
            elif group == "dev":
                S50, R50, S51, R51, ext = [], [], [], [], []
                for i in range(N):  # TP-050 stop/start
                    time.sleep(random.uniform(0, 15))
                    sh("docker", "stop", "-t", "1", st.n_dev); t0 = time.time()
                    a, d = poll(st, ch, lambda s: dom_present(s, "falkordb-dev"), "falkordb-dev is unhealthy", True, t0)
                    S50.append({"i": i, "api_s": a, "dom_s": d})
                    s = api(st.dash_port)
                    if i == 0:
                        time.sleep(20); s = api(st.dash_port)
                        ext.append([{k: f[k] for k in ("source", "title", "cause", "detail")} for f in findings(s, "health")]); ext.append({"counts": [(a_["id"], a_["count"]) for a_ in s["areas"]], "proc_alive": st.proc.poll() is None})
                        ch.shot(EVID / "shots/tp050-dev-down.png")
                    start_fdb(st.n_dev, st.p_dev, bridge=True); seed_dev(st.p_dev); t0 = time.time()
                    a, d = poll(st, ch, lambda s: not any(f["kind"] == "service-unhealthy" for f in findings(s, "health")), "is unhealthy", False, t0)
                    R50.append({"i": i, "api_s": a, "dom_s": d})
                    print("dev50", i, S50[-1], R50[-1], flush=True)
                for i in range(N):  # TP-051 pause/unpause
                    time.sleep(random.uniform(0, 15))
                    sh("docker", "pause", st.n_dev); t0 = time.time()
                    a, d = poll(st, ch, lambda s: dom_present(s, "falkordb-dev"), "falkordb-dev is unhealthy", True, t0)
                    rsn = [f["detail"].get("reason") for f in findings(api(st.dash_port), "health") if f["source"] == "falkordb-dev"]
                    hz = urllib.request.urlopen(f"http://127.0.0.1:{st.dash_port}/healthz", timeout=5).status
                    S51.append({"i": i, "api_s": a, "dom_s": d, "reason": rsn, "healthz": hz, "proc_alive": st.proc.poll() is None})
                    sh("docker", "unpause", st.n_dev); t0 = time.time()
                    a, d = poll(st, ch, lambda s: not any(f["kind"] == "service-unhealthy" for f in findings(s, "health")), "is unhealthy", False, t0)
                    R51.append({"i": i, "api_s": a, "dom_s": d})
                    print("dev51", i, S51[-1], R51[-1], flush=True)
                res["samples"].update({"TP-050 stop -> unhealthy": S50, "TP-050 restart -> clear": R50, "TP-051 pause -> unhealthy": S51, "TP-051 unpause -> clear": R51}); res["tp050_detail"] = ext
            elif group == "ccg_chat":
                S52, R52, S53, R53 = [], [], [], []
                for i in range(N):
                    time.sleep(random.uniform(0, 15))
                    st.ccg_down(); t0 = time.time()
                    a, d = poll(st, ch, lambda s: dom_present(s, "ccg-falkordb"), "ccg-falkordb is unhealthy", True, t0)
                    S52.append({"i": i, "api_s": a, "dom_s": d})
                    st.ccg_up(); t0 = time.time()
                    a, d = poll(st, ch, lambda s: not any(f["kind"] == "service-unhealthy" for f in findings(s, "health")), "is unhealthy", False, t0)
                    R52.append({"i": i, "api_s": a, "dom_s": d})
                    print("ccg", i, S52[-1], R52[-1], flush=True)
                modes = (["503"] * 4 + ["hang"] * 3 + ["kill"] * 3) * (N // 10 + 1)
                for i in range(N):
                    m = modes[i]; time.sleep(random.uniform(0, 15))
                    if m == "kill":
                        st.chat.kill(); st.chat.wait()
                    else:
                        st.chat_mode(m)
                    t0 = time.time()
                    a, d = poll(st, ch, lambda s: dom_present(s, "falkor-chat"), "falkor-chat is unhealthy", True, t0)
                    s = api(st.dash_port); f = [f for f in findings(s, "health") if f["source"] == "falkor-chat"]
                    S53.append({"i": i, "mode": m, "api_s": a, "dom_s": d, "cause": [x["cause"] for x in f], "reason": [x["detail"].get("reason") for x in f], "n_unhealthy": len(findings(s, "health"))})
                    if m == "kill": st.chat_start("200")
                    else: st.chat_mode("200")
                    t0 = time.time()
                    a, d = poll(st, ch, lambda s: not any(f["kind"] == "service-unhealthy" for f in findings(s, "health")), "is unhealthy", False, t0)
                    R53.append({"i": i, "mode": m, "api_s": a, "dom_s": d})
                    print("chat", i, S53[-1], R53[-1], flush=True)
                res["samples"].update({"TP-052 ccg down -> unhealthy": S52, "TP-052 ccg up -> clear (t0 = up returns)": R52, "TP-053 chat fault -> unhealthy": S53, "TP-053 chat restore -> clear": R53})
            res["tab_never_reloaded"] = ch.js("window.__m")
        finally:
            ch.close()
    res["summary"] = {k: {"api": summarize(v, "api_s"), "dom": summarize(v, "dom_s")} for k, v in res["samples"].items()}
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    json.dump(res, open(EVID / f"latency-{group}.json", "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))

if __name__ == "__main__":
    run_group(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10)
