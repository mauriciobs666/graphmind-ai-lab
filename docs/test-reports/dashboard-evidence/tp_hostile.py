"""TP-100 (FR-12 redaction, provisional AC-10), EX-1 (hostile content), EX-2 (redaction probes). Output: hostile.json, shots."""
import json, sys, time, hashlib
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees
out = {}
AKIA = "AKIA" + "QWERTY0123456789"[:16]
SK = "sk-" + "proj_abcdEFGH1234ijklMNOP5678"
PEMBODY = ["MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj", "MBrPO+2/Xh8EXAMPLEb7Zq1oK0yJfTn9vRrJ5QdU4wXkYb3Hc2LmP8sNzV1aG6tE", "q+W/9FhD7uJXeS0pYrC2tIoRz4nKbLg5MvA1xQ8dHj3fEwUyN6cPZ0sT7iGkBa9r"]
PEM = "-----BEGIN RSA PRIVATE KEY----- " + " ".join(PEMBODY) + " -----END RSA PRIVATE KEY-----"
TOK40 = "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC2eF4hJ6kL8m"[:40]
HEX64 = hashlib.sha256(b"x").hexdigest()
PATH = "docs/reviews/connected-code-graph-egress-spec3-indexer-security.md"
SLUG = ("alpha-bravo-charlie-delta-echo-foxtrot-golf-hotel-india"[:50])
assert len(TOK40) == 40 and len(SLUG) == 50 and len(AKIA) == 20
CTRL = "\x01\x1b[31mred\x1b[0m\u202eevil\u202c"
Q = f"{AKIA} {SK} {PEM} {TOK40} {HEX64} {PATH} {SLUG} {CTRL}"
HOST = ["<script>window.__pwn=1</script>", '<img src=x onerror="window.__pwn=2">', "javascript:window.__pwn=3", "data:text/html,<script>window.__pwn=4</script>", "]]>", "`backtick`", "אבג RTL", "😀emoji", "zero\u200bwidth", "NUL\x00here", "A" * 20000]
EX2 = {"aws-secret-40": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "ghp": "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8", "slack-xoxb": "xoxb-123456789012-1234567890123-abcdEFGHijklMNOPqrstUVWX",
       "jwt": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4ifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
       "db-url-password": "postgres://admin:S3cr3tPass@db.internal:5432/prod", "bearer-short": "Authorization: Bearer abc123DEF456", "password=": "password=hunter2",
       "split-by-space-akia": "AKIA ABCDEFGHIJKLMNOP", "uuid": "123e4567-e89b-12d3-a456-426614174000", "git-sha-40": "9fceb02d0ae598e95dc970b74767f19372d61af8",
       "long-slug-60": "docs/plans/connected-code-graph-p3-tests-recall-q1b-reports-v2.md", "ASIA-key": "ASIAIOSFODNN7EXAMPLE", "api_key=": "api_key=abcd1234efgh5678", "aws-secret-base64-split": "wJalrXUtnFEMI/K7MDENG /bPxRfiCYEXAMPLEKEY", "hex-uuid-nodash": "123e4567e89b12d3a456426614174000"}
rows = f'| U1 | coder | **queued** | none | first |\n| U2 | coder | **paused** {Q[:200]} | none | ⏸ "{Q}" — relayed 2026-12-19 |\n'
rows += "".join(f'| H{i} | coder | **paused** | none | ⏸ "hostile {i}: {t}" — relayed 2026-12-18 |\n' for i, t in enumerate(HOST))
rows += "".join(f'| X{i} | coder | **paused** | none | ⏸ "ex2 {k}: {v}" — relayed 2026-12-17 |\n' for i, (k, v) in enumerate(EX2.items()))
tree = {"a/docs/plans/x-coordination.md": ledger("active", rows), "a/docs/reviews/rv-<b>x</b>.md": tp_trees.rv(), "a/docs/reviews/rv-sec.md": doc("active", f"## Pass 1\n\nVerdict: needs changes {AKIA} {HEX64}\n"), "a/docs/plans/rv-sec.md": doc("active")}
with Stack("host", tree) as st:
    s = st.wait_ready(lambda s: complete(s) and sum(f["kind"] == "question" for f in findings(s)) >= 10)
    time.sleep(2); s = api(st.dash_port)
    raw = urllib.request.urlopen(f"http://127.0.0.1:{st.dash_port}/api/state").read()
    rawtxt = raw.decode()
    out["warnings_notices"] = [a["notices"] for a in s["areas"]]
    ch = Chrome(1366, 900)
    ch.cmd("Log.enable")
    ch.goto(f"http://127.0.0.1:{st.dash_port}/", 6)
    ch.js("document.querySelectorAll('details').forEach(d=>d.open=true)"); time.sleep(1)
    inner = ch.js("document.body.innerText"); content = ch.js("document.body.textContent")
    out["pwn"] = ch.js("window.__pwn===undefined?null:window.__pwn")
    out["dom"] = ch.js("({scripts:document.scripts.length,imgs:document.images.length,anchors:document.querySelectorAll('a').length,withOn:[...document.querySelectorAll('*')].filter(e=>[...e.attributes].some(a=>/^on/i.test(a.name))).length,scrollW:[document.documentElement.scrollWidth,innerWidth],iframes:document.querySelectorAll('iframe').length})")
    ch.shot(EVID / "shots/ex1-hostile.png")
    out["console_events"] = [e for e in ch.events if e.get("method") in ("Log.entryAdded", "Runtime.exceptionThrown", "Runtime.consoleAPICalled")][:20]
    secrets = {"AKIA": AKIA, "sk": SK, "PEM-body-1": PEMBODY[0][:40], "PEM-body-2": PEMBODY[1][:40], "PEM-body-3": PEMBODY[2][:40], "BEGIN-marker": "BEGIN RSA PRIVATE KEY", "tok40": TOK40, "hex64": HEX64}
    out["tp100"] = {"leaks_api": [k for k, v in secrets.items() if v in rawtxt], "leaks_innerText": [k for k, v in secrets.items() if v in inner], "leaks_textContent": [k for k, v in secrets.items() if v in content],
                    "redacted_in_api": rawtxt.count("[redacted]"), "redacted_in_dom": inner.count("[redacted]"), "path_in_api": PATH in rawtxt, "slug_in_api": SLUG in rawtxt, "path_in_dom": PATH in inner, "slug_in_dom": SLUG in inner,
                    "ctrl_in_api": [c for c in ("\\u0001", "\\u001b", "\\u202e", "\\u202c") if c in rawtxt] + (["raw-esc"] if "\x1b" in rawtxt else []), "ctrl_in_dom": [hex(ord(c)) for c in ("\x01", "\x1b", "\u202e", "\u202c") if c in content]}
    u2 = [f for f in findings(s) if f["kind"] == "question" and f["title"].startswith("U2")]
    out["tp100_u2"] = json.dumps(u2)[:2500]
    # status text path (unit statusText)
    out["tp100_statustext"] = [{"title": f["title"], "detail": {k: v for k, v in f["detail"].items()}} for f in u2][:1]
    # review verdict with secret
    out["tp100_review"] = [f["detail"].get("verdict") for f in findings(s, "waiting") if f["kind"] == "needs-changes" and "rv-sec" in f["title"]]
    out["tp100_review_path_dom"] = "docs/reviews/connected-code-graph-egress-spec3-indexer-security.md" in inner
    # EX-1
    out["ex1_titles"] = [f["title"][:100] for f in findings(s, "waiting") if f["title"].startswith("H")]
    out["ex1_titles"] = [t for t in out["ex1_titles"]]
    out["ex1_path_markup"] = [f["title"] for f in findings(s, "waiting") if "<b>" in f["title"] or "rv-" in f["title"]][:3]
    out["ex1_max_field_len"] = max(len(json.dumps(f)) for f in findings(s))
    # EX-2
    qs = {f["title"].split(":")[0]: f for f in findings(s, "waiting") if f["kind"] == "question"}
    ex2 = {}
    for i, (k, v) in enumerate(EX2.items()):
        f = qs.get(f"X{i}"); txt = json.dumps(f)
        ex2[k] = {"probe": v, "masked": ("[redacted]" in txt), "verbatim_present": v in txt, "shown": (f["title"] if f else None)}
    out["ex2"] = ex2
    ch.close()
json.dump(out, open(EVID / "hostile.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("ex2", "tp100_u2")}, indent=1, default=str)[:5000])
for k, v in out["ex2"].items(): print(f"{k:26s} masked={v['masked']} verbatim={v['verbatim_present']}")
