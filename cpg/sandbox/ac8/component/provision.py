"""provision.py -- loads the AC-8 scenario's REAL store (CO-10, spec3 §8.1 (a)), from inside the scenario network.

Runs in the component image as a one-shot container on the scenario network (no route out), before the window opens:

    python provision.py --host <store ip> --port 6390 --system <name> --admin-pass-file /ac8/store/admin.pass

The host cannot reach the store (the scenario bridge carries no address), so everything that writes to it happens here: the module config the
instance gets in production (`TIMEOUT_MAX`, `MAX_INFO_QUERIES`, `QUERY_MEM_CAPACITY`), the four per-system ACL users (`ccg.store.acl.create_users`, credentials
into `$CCG_CREDENTIALS_DIR`), and one small assembled graph (`make_rows.py`'s JSON: the engine's own live-test world) loaded by
`ccg.store.loader.load` as the `build` user and renamed live. It also probes the four commands the harness disables (`REPLICAOF`, `SLAVEOF`,
`MIGRATE`, `MODULE`): each must answer "unknown command", and the result is printed as `HARDEN <cmd> <ok|FAIL>` lines.
Prints `PROVISION-DONE` on success; any failure exits non-zero. No password is printed.
"""
from __future__ import annotations

import argparse
import sys
import time


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--admin-pass-file", required=True)
    ap.add_argument("--rows", default="/ac8/rows.json", help="the graph, from make_rows.py")
    a = ap.parse_args(argv)
    import json
    from ccg import sysname
    from ccg.store import acl, loader as L
    from ccg.assemble.rows import GraphRows

    pw = open(a.admin_pass_file).read().strip()
    admin = None
    for _ in range(100):
        try:
            admin = L.connect(a.host, a.port, username=None, password=pw)
            admin.connection.execute_command("PING")
            break
        except Exception:  # noqa: BLE001 - the store is still starting
            time.sleep(0.3)
    else:
        print("PROVISION-FAIL the store did not answer", file=sys.stderr)
        return 1
    c = admin.connection
    for k, v in (("TIMEOUT_MAX", 10000), ("MAX_INFO_QUERIES", 0), ("QUERY_MEM_CAPACITY", 268435456)):
        r = c.execute_command("GRAPH.CONFIG", "SET", k, v)
        if r not in (b"OK", "OK"):
            print(f"PROVISION-FAIL GRAPH.CONFIG SET {k} replied {r!r}", file=sys.stderr)
            return 1
    bad = 0
    for cmd in (("REPLICAOF", "127.0.0.1", "1"), ("SLAVEOF", "127.0.0.1", "1"), ("MIGRATE", "127.0.0.1", "1", "k", "0", "10"), ("MODULE", "LIST")):
        try:
            c.execute_command(*cmd)
            ok = False
        except Exception as exc:  # noqa: BLE001
            ok = "unknown command" in str(exc).lower()
        bad += not ok
        print(f"HARDEN {cmd[0]} {'ok' if ok else 'FAIL'}")
    system = a.system
    doc = json.load(open(a.rows))
    rows = GraphRows()
    rows.nodes = doc["nodes"]
    rows.edges = {(s_, t_, d_): r_ for s_, t_, d_, r_ in doc["edges"]}
    from ccg import ids
    rows.snapshot = {"snapshotId": ids.tuple_id(["snapshot", system, "ac8"]), "systemId": system, "graphModelVersion": "1.1", "bundleSchemaVersion": "1.1",
                     "vocabVersion": "1", "manifestHash": "m" * 64, "packSetHash": "p" * 32, "codeHash": "c" * 64, "auditSetHash": "a" * 64,
                     "verdictLogOffset": 0, "verdictLogHash": "c482b1cf54631b37eb4572dc86a68fb1"}   # the empty verdict log's stamp (answer spec §4.2)
    users = acl.create_users(admin, system)
    creds = acl.read_credentials(system)
    build_db = L.connect(a.host, a.port, username=sysname.acl_user("build", system), password=creds["build"])
    report = L.load(L.LiveStore(build_db, system), rows, system)
    c.rename(report.build_key, sysname.live_key(system))
    print(f"PROVISION-DONE users={len(users)} key={sysname.live_key(system)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
