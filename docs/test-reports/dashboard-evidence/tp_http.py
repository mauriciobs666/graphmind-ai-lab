"""TP-070 (host matrix, LAN-IP, no auth challenge) and TP-060 (method matrix) against a running dashboard.
Usage: tp_http.py <port> <label> [lanip]   Output: http-<label>.json. Raw sockets so CONNECT / invented verbs / duplicate Host are sendable."""
import json, socket, sys, re
port, label = int(sys.argv[1]), sys.argv[2]
lan = sys.argv[3] if len(sys.argv) > 3 else None

def raw(req: bytes, host="127.0.0.1", timeout=6):
    s = socket.create_connection((host, port), timeout=timeout); s.settimeout(timeout); s.sendall(req); data = b""
    try:
        while True:
            c = s.recv(65536)
            if not c: break
            data += c
            if b"\r\n\r\n" in data:
                head, _, body = data.partition(b"\r\n\r\n"); m = re.search(rb"(?i)content-length:\s*(\d+)", head)
                if m and len(body) >= int(m.group(1)): break
                if not m: break
    except (socket.timeout, ConnectionResetError): pass
    s.close(); head, _, body = data.partition(b"\r\n\r\n")
    lines = head.decode("latin1").split("\r\n")
    return {"status": lines[0], "headers": {l.split(":", 1)[0].lower(): l.split(":", 1)[1].strip() for l in lines[1:] if ":" in l}, "body_len": len(body)}

SEC = ["cache-control", "x-content-type-options", "content-security-policy", "referrer-policy", "cross-origin-resource-policy"]
def sec_ok(h): return all(k in h for k in SEC) and h["cache-control"] == "no-store" and h["x-content-type-options"] == "nosniff"
out = {"hosts": {}, "methods": {}}
H = lambda host: f"Host: {host}\r\n"
cases = {"127.0.0.1": H(f"127.0.0.1:{port}"), "localhost": H(f"localhost:{port}"), "LOCALHOST": H(f"LOCALHOST:{port}"), "g15": H(f"g15:{port}"),
         "evil.example": H("evil.example"), "127.0.0.1.evil.example": H("127.0.0.1.evil.example"), "192.168.0.65.evil.example": H("192.168.0.65.evil.example"),
         "two Host headers": H("127.0.0.1") + H("evil.example"), "localhost. (trailing dot)": H("localhost.")}
for name, h in cases.items():
    out["hosts"][name] = raw(f"GET / HTTP/1.1\r\n{h}Connection: close\r\n\r\n".encode())
out["hosts"]["no Host (HTTP/1.0)"] = raw(b"GET / HTTP/1.0\r\n\r\n")
if lan:
    out["hosts"][f"LAN ip {lan}"] = raw(f"GET / HTTP/1.1\r\nHost: {lan}:{port}\r\nConnection: close\r\n\r\n".encode(), host=lan)
    out["hosts"][f"LAN ip healthz"] = raw(f"GET /healthz HTTP/1.1\r\nHost: {lan}:{port}\r\nConnection: close\r\n\r\n".encode(), host=lan)
for n, r in out["hosts"].items():
    r["security_headers_ok"] = sec_ok(r["headers"]); r["www-authenticate"] = "www-authenticate" in r["headers"]; r["set-cookie"] = "set-cookie" in r["headers"]
verbs = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT", "QAINVENT"]
for path in ["/", "/api/state", "/healthz", "/static/app.js", "/nope"]:
    for v in verbs:
        tgt = f"127.0.0.1:{port}" if v == "CONNECT" else path
        body = b'{"x":1}' if v in ("POST", "PUT", "PATCH", "DELETE") else b""
        req = f"{v} {tgt} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n".encode() + (f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n".encode() if body else b"") + b"\r\n" + body
        r = raw(req); r["sec_ok"] = sec_ok(r["headers"]); r["cors"] = any(k.startswith("access-control-") for k in r["headers"])
        out["methods"][f"{v} {path}"] = {"status": r["status"], "sec_ok": r["sec_ok"], "cors": r["cors"], "allow": r["headers"].get("allow")}
json.dump(out, open(f"http-{label}.json", "w"), indent=1)
for n, r in out["hosts"].items(): print(f"{n:32s} {r['status']:28s} sec={r['security_headers_ok']} auth={r['www-authenticate']} cookie={r['set-cookie']}")
bad = {k: v for k, v in out["methods"].items() if not (k.split()[0] in ("GET", "HEAD") and not k.endswith("/nope") and v["status"].split()[1] == "200") and not (v["status"].split()[1] in ("404", "405", "400", "501") or v["status"].split()[1].startswith("4"))}
print("method rows:", len(out["methods"]), "unexpected:", bad)
ok2xx = [k for k, v in out["methods"].items() if v["status"].split()[1].startswith("2")]
print("2xx rows:", ok2xx)
print("rows without security headers:", [k for k, v in out["methods"].items() if not v["sec_ok"]])
print("cors rows:", [k for k, v in out["methods"].items() if v["cors"]])
