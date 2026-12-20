"""E1 (real tree, defaults, read-only observation): Chromium on the LAN-IP and g15 URLs; day-one page order and screenshot."""
import json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
ch = Chrome(1366, 768); out = {}
try:
    for name, url in (("lanip", "http://192.168.0.65:8300/"), ("g15", "http://g15:8300/"), ("localhost", "http://localhost:8300/")):
        ch.goto(url, 8)
        out[name] = {"title": ch.js("document.title"), "h2": ch.js("[...document.querySelectorAll('h2')].map(e=>e.textContent.trim().replace(/\\s+/g,' '))"),
                     "updated": ch.js("document.body.innerText.match(/Updated [^\\n]*/)?.[0]"), "loc": ch.js("location.href"),
                     "chips": ch.js("[...document.querySelectorAll('.chip,.count')].map(e=>e.textContent)")}
        ch.shot(EVID / f"shots/tp070-e1-{name}.png")
    ch.js("window.scrollTo(0,0)")
    out["health_text"] = ch.js("document.body.innerText.slice(-600)")
finally:
    ch.close()
json.dump(out, open("e1-chromium.json", "w"), indent=1); print(json.dumps(out, indent=1))
