"""provision.py -- loads the AC-8 scenario's REAL store (CO-10, spec3 §8.1 (a)), from inside the scenario network.

Runs in the component image as a one-shot container on the scenario network (no route out), before the window opens:

    python provision.py --host <store ip> --port 6390 --system <name> --admin-pass-file /ac8/store/admin.pass

The host cannot reach the store (the scenario bridge carries no address), so everything that writes to it happens here: the module config the
instance gets in production (`TIMEOUT_MAX`, `MAX_INFO_QUERIES`, `QUERY_MEM_CAPACITY`), the four per-system ACL users (`ccg.store.acl.create_users`, credentials
into `$CCG_CREDENTIALS_DIR`), and one small assembled graph (`make_rows.py`'s JSON: the engine's own live-test world) loaded by
`ccg.store.loader.load` as the `build` user and renamed live. It also probes the four commands the harness disables (`REPLICAOF`, `SLAVEOF`,
`MIGRATE`, `MODULE`): each must answer "unknown command", and the result is printed as `HARDEN <cmd> <ok|FAIL>` lines.
With `--overlay-id` it also loads the same graph as a preview head overlay (`ccg.store.loader.load_overlay`, the key `ccg_<system>__ov_<id>`), so
`ask --overlay <id>` has a graph to read (C-1001 P3 D4b).

    python provision.py --plant-record <work root> --system <name> --overlay-id <id>

is the other mode, run INSIDE the front component container by `run.sh` (`docker exec -i ... python - ... < provision.py`, the file travels on stdin so
the component gains no mount): it creates the work root (`CCG_WORK_ROOT`, mode 0700, owned by the caller: a root not named `.ccg-work` is refused otherwise)
and writes the preview record through the store's own API (`ccg.previews.Previews.begin`, then `finish` with that overlay's id). No store is touched.
Prints `PROVISION-DONE` on success; any failure exits non-zero. No password is printed.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

PREVIEW_TTL_S = 24 * 3600


def plant_record(work_root: str, system: str, overlay_id: str, *, now: float | None = None) -> None:
    """Create ``work_root`` (private, 0700) and record ``overlay_id`` as a ready preview of ``system`` there, through ``ccg.previews.Previews``."""
    from ccg.previews import Previews
    root = os.path.abspath(work_root)
    os.makedirs(root, mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    when = time.time() if now is None else now
    previews = Previews(root)
    begun = previews.begin(system, overlay_id, now=when, ttl_s=PREVIEW_TTL_S)
    if not begun.current and not previews.finish(system, overlay_id, now=when, changed=[], ttl_s=PREVIEW_TTL_S):
        raise SystemExit("PROVISION-FAIL the preview record was not written")


def head_overlay_rows(rows, system: str, overlay_id: str):
    """``rows`` (the live graph's) stamped as a preview head: the flat ``overlay*`` properties of ``ccg.overlay``, base snapshot = the live one, nothing changed."""
    stamped = dict(rows.snapshot)
    stamped.update({"overlayId": overlay_id, "overlayBaseSnapshotId": rows.snapshot["snapshotId"], "overlayChangedUnits": [], "overlayBuiltAt": "2026-01-01T00:00:00Z"})
    out = type(rows)()
    out.nodes, out.edges, out.snapshot = rows.nodes, rows.edges, stamped
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--system", required=True)
    ap.add_argument("--admin-pass-file")
    ap.add_argument("--rows", default="/ac8/rows.json", help="the graph, from make_rows.py")
    ap.add_argument("--overlay-id", help="also load the graph as this preview's head overlay (with --plant-record: the id the record is written for)")
    ap.add_argument("--plant-record", metavar="WORK_ROOT", help="only create the work root and write the preview record (run inside the component container)")
    a = ap.parse_args(argv)
    if a.plant_record is not None:
        if not a.overlay_id:
            ap.error("--plant-record needs --overlay-id")
        plant_record(a.plant_record, a.system, a.overlay_id)
        print(f"PROVISION-DONE record={a.overlay_id}")
        return 0
    if not (a.host and a.port and a.admin_pass_file):
        ap.error("--host, --port and --admin-pass-file are required")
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
    if a.overlay_id:
        ov = L.load_overlay(L.LiveStore(build_db, system), head_overlay_rows(rows, system, a.overlay_id), system, a.overlay_id, ttl_s=PREVIEW_TTL_S)
        print(f"OVERLAY {ov.build_key}")
    print(f"PROVISION-DONE users={len(users)} key={sysname.live_key(system)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
