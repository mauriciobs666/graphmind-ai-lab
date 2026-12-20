"""Restyle: own dashboard instance on the REAL tree (read-only defaults, own free port, never :8300), problems-state screenshots (frozen clock) + row analysis."""
import sys, json, subprocess, os, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
src = open(__file__.replace("tp_realshot.py", "tp_restyle.py")).read()
seg = src[src.index("FROZEN_MS"):src.index("def png")] + src[src.index("def frozen_shot"):src.index("out = {")]
import socket, base64
exec(seg)
port = pick_port()
p = subprocess.Popen([str(DASH / "run.sh")], env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": os.environ["HOME"], "DASHBOARD_PORT": str(port), "DASHBOARD_BIND": "127.0.0.1"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd="/")
res = {"port": port, "pid": p.pid}
try:
    end = time.time() + 90
    while time.time() < end:
        try:
            s = api(port)
            if not any(a["state"] == "unreadable" for a in s["areas"]) and s["ageS"] < 20: break
        except Exception: pass
        time.sleep(1)
    time.sleep(12)
    res["counts"] = [(a["id"], a["state"], a["count"]) for a in api(port)["areas"]]
    res["shot"] = frozen_shot(port, OUT / "qa-realtree-problems-1366x768.png", opener="document.querySelector('li.finding details').open = true")
    frozen_shot(port, OUT / "qa-realtree-problems-1280x720.png", 1280, 720)
    ch = Chrome(1366, 768); ch.goto(f"http://127.0.0.1:{port}/", 6)
    res["rows"] = ch.js("[...document.querySelectorAll('li.finding,li.notice')].map(li=>[(li.querySelector('.tier')||{}).textContent,(li.querySelector('.lead')||{}).textContent,(li.querySelector('.secondary')||{}).textContent])")
    res["fit"] = ch.js("[document.documentElement.scrollHeight, innerHeight]"); ch.close()
finally:
    assert p.pid > 1; p.terminate(); p.wait(20)
json.dump(res, open(OUT / "realtree.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1)[:2500])
