"""TP-061 recording proxy: logs the first token of every RESP command the dashboard sends to coord (scratch), dev (scratch) and a fake ccg.
Phase A record+forward, phase B deny-by-allowlist; >= 6 cycles and one drift flip (AC-9) each; hand-issued write probes through the proxy prove the recorder sees writes.
Output: proxy.json"""
import json, socket, sys, threading, time, subprocess, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees
ALLOW = {"GRAPH.RO_QUERY", "GRAPH.LIST", "PING", "HELLO", "INFO", "CLIENT"}
LOG = []; LOCK = threading.Lock(); MODE = {"deny": False}

def parse_cmds(buf):
    """yield (token, raw) for each complete command in buf; return remainder."""
    cmds = []
    while buf:
        if buf[:1] == b"*":
            i = buf.find(b"\r\n")
            if i < 0: break
            n = int(buf[1:i]); pos = i + 2; args = []; ok = True
            for _ in range(n):
                j = buf.find(b"\r\n", pos)
                if j < 0 or buf[pos:pos+1] != b"$": ok = False; break
                ln = int(buf[pos+1:j]); end = j + 2 + ln + 2
                if len(buf) < end: ok = False; break
                args.append(buf[j+2:j+2+ln]); pos = end
            if not ok: break
            cmds.append((args[0].decode(errors="replace").upper() if args else "", buf[:pos], [a[:60].decode(errors="replace") for a in args[:2]])); buf = buf[pos:]
        else:
            i = buf.find(b"\r\n")
            if i < 0: break
            line = buf[:i]; cmds.append((line.split(b" ")[0].decode(errors="replace").upper(), buf[:i+2], [line.decode(errors="replace")])); buf = buf[i+2:]
    return cmds, buf

def serve(listen, target, name, fake=False):
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", listen)); srv.listen(32)
    def handle(c):
        up = None if fake else socket.create_connection(("127.0.0.1", target))
        first = [True]
        def back():
            try:
                while True:
                    d = up.recv(65536)
                    if not d: break
                    c.sendall(d)
            except OSError: pass
            finally:
                try: c.shutdown(socket.SHUT_WR)
                except OSError: pass
        if up: threading.Thread(target=back, daemon=True).start()
        buf = b""
        try:
            while True:
                d = c.recv(65536)
                if not d: break
                if first[0]:
                    with LOCK: LOG.append({"t": time.time(), "port": name, "raw_first": d[:48].decode("latin1"), "mode": "deny" if MODE["deny"] else "record"}); first[0] = False
                buf += d; cmds, buf = parse_cmds(buf)
                if not cmds and fake: c.sendall(b"-NOAUTH Authentication required.\r\n"); continue
                for tok, raw, a in cmds:
                    with LOCK: LOG.append({"t": time.time(), "port": name, "token": tok, "args": a, "mode": "deny" if MODE["deny"] else "record"})
                    if fake: c.sendall(b"-NOAUTH Authentication required.\r\n")
                    elif MODE["deny"] and tok not in ALLOW: c.sendall(b"-ERR qa-proxy denied\r\n")
                    else: up.sendall(raw)
        except OSError: pass
        finally:
            c.close()
            if up: up.close()
    def loop():
        while True:
            c, _ = srv.accept(); threading.Thread(target=handle, args=(c,), daemon=True).start()
    threading.Thread(target=loop, daemon=True).start()

out = {}
st = Stack("prox", tp_trees.CLEAR, with_ccg=False)
try:
    st.up(dashboard=False)
    pc, pd, pg = pick_port(), pick_port(), pick_port()
    serve(pc, st.p_coord, "coord"); serve(pd, st.p_dev, "dev"); serve(pg, None, "ccg", fake=True)
    ov = dict(DASHBOARD_COORD_PORT=str(pc), DASHBOARD_FALKORDB_DEV_PORT=str(pd), DASHBOARD_CCG_PORT=str(pg))
    st.start_dash(**ov)
    st.wait_ready(lambda s: not any(a["state"] == "unreadable" for a in s["areas"]) and not any(f["source"] == "falkordb-dev" for f in findings(s, "health")), 100)
    led = "a/docs/plans/x-coordination.md"
    for phase in ("record", "deny"):
        MODE["deny"] = phase == "deny"; i0 = len(LOG); t0 = time.time(); states = []
        time.sleep(40)
        build(st.repo, {led: ledger("active", "| U1 | coder | **queued** | none | first edit |\n")}); time.sleep(25)   # drift appears
        states.append(("drift", any(f["kind"] == "graph-drift" for f in findings(api(st.dash_port), "execution"))))
        st.sync(); time.sleep(30)
        states.append(("clear after sync", not any(f["kind"] == "graph-drift" for f in findings(api(st.dash_port), "execution"))))
        s = api(st.dash_port); states.append(("coord/dev healthy", not any(f["source"] in ("falkordb-dev",) for f in findings(s, "health")) and not any(a["state"] == "unreadable" for a in s["areas"])))
        el = time.time() - t0; seg = LOG[i0:]
        out[phase] = {"elapsed_s": round(el), "cycles_approx": round(el / 15, 1), "tokens": {f"{k[0]}:{k[1]}": v for k, v in collections.Counter((e["port"], e["token"]) for e in seg if "token" in e).items()},
                      "raw_first_by_port": {p: sorted({e["raw_first"] for e in seg if e["port"] == p and "raw_first" in e}) for p in ("coord", "dev", "ccg")}, "states": states,
                      "outside_allowlist": sorted({e["token"] for e in seg if "token" in e and e["token"] not in ALLOW and e["port"] != "ccg"})}
        print(phase, json.dumps(out[phase]), flush=True)
    # hand-issued write probes through the proxy (deny mode)
    i0 = len(LOG)
    for cmd in (["SET", "qa", "1"], ["GRAPH.QUERY", "coordination", "CREATE (:X)"], ["AUTH", "pw"], ["GRAPH.RO_QUERY", "coordination", "RETURN 1"]):
        r = subprocess.run(["redis-cli", "-p", str(pc), *cmd], capture_output=True, text=True); out.setdefault("manual_probe", {})[" ".join(cmd[:2])] = (r.stdout + r.stderr).strip()
    time.sleep(1); out["manual_seen_by_recorder"] = [e["token"] for e in LOG[i0:] if "token" in e and e["port"] == "coord" and e["token"] in ("SET", "GRAPH.QUERY", "AUTH", "GRAPH.RO_QUERY")]
    out["scratch_unchanged"] = subprocess.run(["redis-cli", "-p", str(st.p_coord), "GET", "qa"], capture_output=True, text=True).stdout.strip() or "(nil)"
    out["all_tokens"] = sorted({e["port"] + ":" + e["token"] for e in LOG if "token" in e})
finally:
    st.down()
json.dump(out, open(EVID / "proxy.json", "w"), indent=1, default=str)
