# exec'd by qa-scratch-stack.py. TP-169 redaction on page 2, TP-175 Host/verbs. Credential-shaped strings are built from fragments (placeholders in the report).
import socket, re
A = "AK" + "IA" + "QWERTY0123456789"[:16]                       # AWS-style key id shape (placeholder)
SK = "sk" + "-" + "proj_abcdEFGH1234ijklMNOP5678"
TOK = "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC2eF4hJ6kL8m"
PEMBODY = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj"
PEM = "-----BEGIN " + "RSA PRIVATE KEY----- " + PEMBODY + " -----END " + "RSA PRIVATE KEY-----"
SECRETS = [A, SK, TOK, PEMBODY]
from wilib import alloc
root = stk.repo
tid = alloc.new(root, "F", slug="s-secret", title=f"Title {A} and {SK} {TOK}", home="a")
bk = root / "a/docs/BACKLOG.md"
bk.write_text(bk.read_text() + f"\n### {tid} \u2014 secret item\n\n- **Status:** \U0001F535 proposed\n- **Depends on:** {ids['s-blocker']} then {SK} {A}\n\nbody\n")
(root / "a/docs/requirements/s-secret.md").write_text(doc("s-secret", "active", tid, tid))
(root / "a/docs/plans/s-secret-coordination.md").write_text(ledger("s-secret ledger", "active", tid, f'| U1 | coder | paused | none | \u23F8 "Use {A} {SK} {PEM} {TOK}?" \u2014 relayed 2026-12-20 |\n'))
stk.sync()
s = _wait(lambda s: tid in {r["id"] for r in s["initiatives"]["rows"]} and [r for r in s["initiatives"]["rows"] if r["id"] == tid][0]["waiting"], 80, "secret row")
raw = json.dumps(s, ensure_ascii=False)
check("TP-169 credential-shaped text in a registry title, a backlog dependency and a ledger question: none of the 4 secrets is present anywhere in /api/state", not [x for x in SECRETS if x in raw], [x[:6] for x in SECRETS if x in raw])
check("TP-169 '[redacted]' is present in the title and waiting (the backlog dependency's free text is not shown at all: blocked.by lists only resolved unmet references) of that effort", all("[redacted]" in str(v) for v in (s["initiatives"]["rows"][[r["id"] for r in s["initiatives"]["rows"]].index(tid)][k] for k in ("title", "waiting"))), [r for r in s["initiatives"]["rows"] if r["id"] == tid])
pg = Q.Page(base); pg.open("/#initiatives"); pg.wait(Q.INIT_READY, 30)
Q.setctl(pg, stage="all")
pg.js("document.querySelectorAll('#init-body details').forEach(d=>d.open=true)"); time.sleep(0.5)
body = pg.js("document.body.innerText + document.body.innerHTML")
check("TP-169 none of the 4 secrets in page 2 text or HTML (rows expanded, filter Everything)", not [x for x in SECRETS if x in body], [x[:6] for x in SECRETS if x in body])
pg.js("location.hash='#summary'"); time.sleep(0.5)
pg.js("document.querySelectorAll('#areas details').forEach(d=>d.open=true)"); time.sleep(0.3)
body1 = pg.js("document.body.innerText + document.body.innerHTML")
check("TP-169 page 1 (same ledger question as a Waiting finding, expanded) also free of the secrets", not [x for x in SECRETS if x in body1], [x[:6] for x in SECRETS if x in body1])
pg.close()
# ---- TP-175 http
def raw_req(data, port=stk.dash_port):
    sk = socket.create_connection(("127.0.0.1", port), timeout=5); sk.sendall(data); sk.settimeout(3); out = b""
    try:
        while True:
            c = sk.recv(65536)
            if not c: break
            out += c
    except OSError: pass
    sk.close(); return out
def status(b): return int(b.split(b" ", 2)[1]) if b.startswith(b"HTTP/") else None
port = stk.dash_port
hosts = {"127.0.0.1": 200, "localhost": 200, f"127.0.0.1:{port}": 200, "LOCALHOST": 200, "evil.example": 421, "127.0.0.1.evil.example": 421, "192.168.0.65.evil.example": 421}
bad = {}
for h, exp in hosts.items():
    r = raw_req(f"GET /api/state HTTP/1.1\r\nHost: {h}\r\nConnection: close\r\n\r\n".encode())
    if status(r) != exp: bad[h] = status(r)
    if b"www-authenticate" in r.lower() or b"set-cookie" in r.lower(): bad[h + "-auth"] = True
r = raw_req(b"GET /api/state HTTP/1.0\r\n\r\n"); 
if status(r) != 421: bad["no-host"] = status(r)
r = raw_req(f"GET /api/state HTTP/1.1\r\nHost: a\r\nHost: b\r\nConnection: close\r\n\r\n".encode())
if status(r) != 421: bad["dup-host"] = status(r)
check("TP-175 Host matrix (IP, localhost, LOCALHOST, look-alikes, missing, duplicate): 200 / 421 as designed, never a login challenge or cookie", not bad, bad)
nonget = {}
for path in ("/", "/api/state", "/static/initiatives.js"):
    for v in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE"):
        r = raw_req(f"{v} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode())
        if status(r) not in (405, 501, 400): nonget[(v, path)] = status(r)
check("TP-175 POST/PUT/PATCH/DELETE/OPTIONS/TRACE on '/', '/api/state', '/static/initiatives.js' all refused (405/4xx), none 2xx", not nonget, nonget)
st, hd, body = Q.get(base, "/static/initiatives.js")
hl = {k.lower(): v for k, v in hd.items()}
check("TP-175 the new static file is served with the pinned headers (nosniff, no-store, CSP default-src 'self'), no CORS", st == 200 and hl.get("x-content-type-options") == "nosniff" and "no-store" in hl.get("cache-control", "") and "default-src 'self'" in hl.get("content-security-policy", "") and "access-control-allow-origin" not in hl, hl)
st, hd, body = Q.get(base, "/initiatives")
check("TP-175 no new route: '/initiatives' is a 404 (the hash route needs no server surface)", st == 404, st)
