#!/usr/bin/env python3
"""Cost of a background save of the main database (plan 4.2): one throwaway container, small requests
without and with saves, with part of its memory swapped out. Standard library only.

  measure_save.py <result.json> <resident share after swapping out, e.g. 0.5>

Swapping out: `docker update --memory` on the throwaway only (its own cgroup), then raised again.
Stops when the machine's available memory falls below 1.5 GB. Removes its container and volume.
"""
import json, multiprocessing, os, random, socket, statistics, subprocess, sys, threading, time

mp = multiprocessing.get_context("fork")
IMAGE = "falkordb/falkordb@sha256:2496643cabd67e87fd82458383400c049324daec1fe674ba0db4c5bdaca5d25f"
ARGS = ("THREAD_COUNT 8 OMP_THREAD_COUNT 1 CACHE_SIZE 25 MAX_QUEUED_QUERIES 320 "
        "QUERY_MEM_CAPACITY 67108864 ASYNC_DELETE yes TIMEOUT 1000 RESULTSET_SIZE 10000")
NAME = f"devops-v10-measure-{os.getpid()}"
VOLUME = NAME + "-data"
FLOOR_KB = 1_500_000
DIM, GRAPHS, NODES, WANT = 1024, 8, 1500, 130 * 2**20
OUT, SHARE = sys.argv[1], float(sys.argv[2])
SAVES, QUIET_S = 10, 60


def sh(*a, check=True):
    p = subprocess.run(a, capture_output=True, text=True)
    if check and p.returncode:
        raise SystemExit(f"{a}: {p.stderr}")
    return p.stdout.strip()


def available_kb():
    with open("/proc/meminfo") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))


class Redis:
    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port), 120)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.s.makefile("rb")

    def __call__(self, *a):
        a = [x if isinstance(x, bytes) else str(x).encode() for x in a]
        self.s.sendall(b"*%d\r\n" % len(a) + b"".join(b"$%d\r\n%s\r\n" % (len(x), x) for x in a))
        r = self._read()
        if isinstance(r, Exception):
            raise r
        return r

    def _read(self):
        line = self.f.readline()
        k, v = line[:1], line[1:-2]
        if k == b"+": return v.decode()
        if k == b"-": return RuntimeError(v.decode())
        if k == b":": return int(v)
        if k == b"$":
            if v == b"-1": return None
            return self.f.read(int(v) + 2)[:-2]
        if k == b"*": return [self._read() for _ in range(max(0, int(v)))]
        raise RuntimeError(f"reply {line!r}")

    def info(self, section):
        t = self("INFO", section).decode()
        return dict(l.split(":", 1) for l in t.splitlines() if ":" in l)


def client(port, kind, stop, q):
    r, rnd, rows, n = Redis(port), random.Random(kind), [], 0
    vecs = ["[" + ",".join(f"{rnd.random():.4f}" for _ in range(DIM)) + "]" for _ in range(10)]
    while not stop.is_set():
        n += 1
        g, i = f"g{rnd.randrange(GRAPHS)}", rnd.randrange(1, NODES)
        cmd = {
            "ping": ("PING",),
            "key read": ("GET", f"k{rnd.randrange(5000)}"),
            "key write": ("SET", f"k{rnd.randrange(5000)}", "v" * 200 + str(n)),
            "graph read": ("GRAPH.QUERY", g, f"MATCH (c:Chunk {{id:{i}}})-[:NEXT*1..3]->(d) RETURN d.id, d.text"),
            "graph write": ("GRAPH.QUERY", g, f"MATCH (c:Chunk {{id:{i}}}) CREATE (c)-[:SAID]->(:Msg {{n:{n}, t:'hello'}})"),
            "vector search": ("GRAPH.QUERY", g, "CALL db.idx.vector.queryNodes('Chunk','embedding',5,"
                              f"vecf32({vecs[n % 10]})) YIELD node, score RETURN node.id, score"),
        }[kind]
        t = time.monotonic()
        try:
            r(*cmd); ok = True
        except RuntimeError as e:
            ok = str(e)
        rows.append((t, time.monotonic() - t, ok))
        time.sleep(0.02)
    q.put((kind, rows))


def proc_mem(pid):
    with open(f"/proc/{pid}/status") as f:
        d = {l.split(":")[0]: int(l.split()[1]) for l in f if l.startswith(("VmRSS", "VmSwap"))}
    return d["VmRSS"], d["VmSwap"]


def swap_out(pid):
    """Lowers the limit of our own cgroup until only SHARE of the process is resident, then lifts it."""
    rss, swp = proc_mem(pid)
    total, limit = rss + swp, None
    for extra in (30, 20, 10, 5):   # MB for what else is in the cgroup
        limit = int(total / 1024 * SHARE) + extra
        sh("docker", "update", "--memory", f"{max(limit, 24)}m", "--memory-swap", "6g", NAME)
        time.sleep(1)
        rss, swp = proc_mem(pid)
        if rss <= (rss + swp) * SHARE * 1.02:
            break
    sh("docker", "update", "--memory", "3g", "--memory-swap", "6g", NAME)
    return rss, swp


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))] * 1000 if v else None


def main():
    if available_kb() < FLOOR_KB + 700_000:
        raise SystemExit("not enough memory available")
    res = {"started": time.strftime("%FT%T%z"), "share_wanted": SHARE, "load_start": os.getloadavg(), "cpus": os.cpu_count()}
    sh("docker", "volume", "create", VOLUME)
    guard = {"stop": False, "low": None, "rows": []}
    try:
        sh("docker", "run", "-d", "--name", NAME, "-p", "127.0.0.1:0:6379", "-e", f"FALKORDB_ARGS={ARGS}", "-e", "BROWSER=0",
           "-e", "REDIS_ARGS=--save 86400 1000000000", "--memory", "3g", "--memory-swap", "6g",
           "-v", f"{VOLUME}:/var/lib/falkordb/data", IMAGE)
        port = int(sh("docker", "port", NAME, "6379").splitlines()[0].rsplit(":", 1)[1])
        cid, pid = sh("docker", "inspect", "-f", "{{.Id}} {{.State.Pid}}", NAME).split()
        cg = f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/memory.current"

        def watch():
            while not guard["stop"]:
                a = available_kb()
                try: c = int(open(cg).read()) // 1024
                except OSError: c = None
                guard["rows"].append((time.monotonic(), a, c))
                if a < FLOOR_KB:
                    guard["low"] = a
                    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
                    os._exit(3)
                time.sleep(0.1)
        threading.Thread(target=watch, daemon=True).start()

        for _ in range(120):
            try:
                r = Redis(port); r("PING"); break
            except (OSError, RuntimeError): time.sleep(0.5)
        for k in range(5000): r("SET", f"k{k}", "v" * 200)
        for g in range(GRAPHS):
            q = lambda c: r("GRAPH.QUERY", f"g{g}", c)
            q("CREATE INDEX FOR (c:Chunk) ON (c.id)")
            q(f"CREATE VECTOR INDEX FOR (c:Chunk) ON (c.embedding) OPTIONS {{dimension:{DIM}, similarityFunction:'cosine'}}")
            for a in range(1, NODES, 100):
                q(f"UNWIND range({a},{a+99}) AS i CREATE (:Chunk {{id:i, text:'chunk '+toString(i)+' {'x'*400}', embedding:vecf32([x IN range(1,{DIM})|rand()])}})")
            q("MATCH (a:Chunk) MATCH (b:Chunk {id:a.id+1}) CREATE (a)-[:NEXT]->(b)")
            if g >= 3 and int(r.info("memory")["used_memory"]) > WANT:
                res["graphs"] = g + 1; break
        globals()["GRAPHS"] = res.setdefault("graphs", GRAPHS)
        m = r.info("memory")
        res["used_memory_MB"] = int(m["used_memory"]) / 2**20
        r("SAVE")
        res["rdb_MB"] = int(sh("docker", "exec", NAME, "stat", "-c", "%s", "/var/lib/falkordb/data/dump.rdb")) / 2**20
        res["resident_swapped_MB_before"] = [x / 1024 for x in proc_mem(pid)]

        stop, q = mp.Event(), mp.Queue()
        kinds = ["ping", "key read", "key write", "graph read", "graph write", "vector search"]
        ps = [mp.Process(target=client, args=(port, k, stop, q)) for k in kinds]
        windows = {"quiet": [], "save": []}
        for p in ps: p.start()
        res["first_swap_out_MB"] = [x / 1024 for x in swap_out(pid)]
        time.sleep(8)
        t = time.monotonic(); time.sleep(QUIET_S); windows["quiet"].append((t, time.monotonic()))
        # Positive control: a stall of 700 ms that the clients must see.
        t = time.monotonic(); r("CLIENT", "PAUSE", 700, "ALL"); time.sleep(2); planted = (t, time.monotonic())
        saves = []
        r("CONFIG", "SET", "latency-monitor-threshold", 40)
        press = lambda: {n_: sum(int(l.rsplit("total=", 1)[1]) for l in open(f"{os.path.dirname(cg)}/{n_}.pressure") if l.startswith("some")) / 1000 for n_ in ("cpu", "io", "memory")}
        for n in range(SAVES):
            before = swap_out(pid)
            time.sleep(6)
            qs = time.monotonic(); warm = proc_mem(pid); time.sleep(5); windows["quiet"].append((qs, time.monotonic()))
            av0 = statistics.median(a for t_, a, _ in guard["rows"][-20:])
            cg0 = guard["rows"][-1][2]
            p0 = press(); r("LATENCY", "RESET")
            t = time.monotonic(); r("BGSAVE")
            while r.info("persistence")["rdb_bgsave_in_progress"] == "1": time.sleep(0.05)
            e = time.monotonic(); time.sleep(1)
            pi, st = r.info("persistence"), r.info("stats")
            windows["save"].append((t, e + 0.5))
            inside = [x for x in guard["rows"] if t <= x[0] <= e + 0.5]
            p1 = press()
            saves.append({"latency_events_ms": {x[0].decode(): x[3] for x in r("LATENCY", "LATEST")},
                          "waited_ms": {k_: p1[k_] - p0[k_] for k_ in p1}, "ok": pi["rdb_last_bgsave_status"], "length_s": e - t, "fork_ms": int(st["latest_fork_usec"]) / 1000,
                          "cow_MB": int(pi["rdb_last_cow_size"]) / 2**20, "resident_swapped_MB": [x / 1024 for x in warm],
                          "after_swap_out_MB": [x / 1024 for x in before],
                          "available_drop_MB": (av0 - min(x[1] for x in inside)) / 1024 if inside else None,
                          "own_cgroup_rise_MB": (max(x[2] for x in inside) - cg0) / 1024 if inside else None,
                          "load": os.getloadavg()[0]})
        stop.set()
        rows = dict(q.get(timeout=60) for _ in ps)
        for p in ps: p.join()
        res["saves"] = saves
        res["load_end"] = os.getloadavg()
        table = {}
        for k in kinds + ["all"]:
            data = rows[k] if k != "all" else [x for v in rows.values() for x in v]
            hit = lambda w: [d for t, d, ok in data if any(t < b and t + d > a for a, b in w)]
            table[k] = {}
            for w in ("quiet", "save"):
                v = hit(windows[w])
                table[k][w] = {"n": len(v), "p50": pct(v, .5), "p95": pct(v, .95), "p99": pct(v, .99), "max": max(v) * 1000 if v else None}
            table[k]["planted_max"] = max(hit([planted]), default=0) * 1000
            bad = [(t, d, ok) for t, d, ok in data if ok is not True]
            table[k]["errors"] = {w: sum(any(t < b and t + d > a for a, b in windows[w]) for t, d, _ in bad) for w in windows}
            table[k]["errors"]["while swapping out"] = len(bad) - sum(table[k]["errors"].values())
            table[k]["error_texts"] = sorted({ok for *_, ok in bad})
        res["requests_ms"] = table
        for s_, (a, b) in zip(saves, windows["save"]):
            s_["longest"] = sorted(((round(d * 1000), k, round(t - a, 2)) for k, v in rows.items() for t, d, _ in v if t < b and t + d > a), reverse=True)[:6]
        res["per_save_max_ms"] = [max((d * 1000 for v in rows.values() for t, d, _ in v if t < b and t + d > a), default=0) for a, b in windows["save"]]
        res["per_quiet_max_ms"] = [max((d * 1000 for v in rows.values() for t, d, _ in v if t < b and t + d > a), default=0) for a, b in windows["quiet"]]
        with open(OUT, "w") as f: json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
    finally:
        guard["stop"] = True
        sh("docker", "rm", "-f", NAME, check=False)
        sh("docker", "volume", "rm", VOLUME, check=False)


if __name__ == "__main__":
    main()
