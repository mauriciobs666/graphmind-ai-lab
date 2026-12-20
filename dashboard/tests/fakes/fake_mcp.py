#!/usr/bin/env python3
"""Stub MCP server run as a subprocess by the cypher-probe tests.

usage: fake_mcp.py MODE [ARG]
  ok [LOG]        answers initialize / GRAPHS / RETURN 1; appends each tool call to LOG (jsonl)
  first [LOG]     as ok, but GRAPHS lists only `alpha` (no `coordination`)
  err2 TEXT       second tool call returns isError with TEXT
  silent          reads stdin, never answers (hangs)
  exit TEXT       writes TEXT to stderr and exits 1 at once
  garbage         answers the first line with non-JSON
  stubborn PIDS   forks a sleeping descendant, ignores SIGTERM and stdin close, never answers;
                  writes "<own pid> <descendant pid>" to the file PIDS
  noisy TEXT      as ok, with TEXT on stderr throughout
  termonly FILE   as ok, but ignores stdin close and exits only on SIGTERM (writes FILE)
  foreignid       before each real answer, sends one with id 99 (a tool error)
  needinit        tool calls fail unless `notifications/initialized` was received
  badbytes        as ok, with raw non-UTF-8 bytes on stderr and in the initialize reply
  envlog FILE     as ok, writes $X_SEAM (or "unset") to FILE
  unreach N       the Nth tool call answers (isError false) "FalkorDB unreachable at h:1."
  nographs        GRAPHS answers `graphs=0` (the server cannot reach FalkorDB)
  closeout SECS   after SECS closes stdout, ignores SIGTERM and stdin close, lives on
  manylines       writes 9 MB of short notification lines, then hangs
  flood           writes 20 MB with no newline, then hangs
"""

import json
import os
import signal
import subprocess
import sys
import time

mode = sys.argv[1]
arg = sys.argv[2] if len(sys.argv) > 2 else None


def send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def tool(i: int, text: str, is_error: bool = False) -> None:
    send(
        {
            "jsonrpc": "2.0",
            "id": i,
            "result": {"content": [{"type": "text", "text": text}], "isError": is_error},
        }
    )


if mode == "exitbytes":
    sys.stderr.buffer.write(b"\xff\xfe junk\nDocker daemon not reachable \xc3\n")
    sys.stderr.buffer.flush()
    sys.exit(1)

if mode == "exit":
    sys.stderr.write((arg or "") + "\n")
    sys.exit(1)

if mode == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen(["sleep", "300"])
    with open(arg, "w") as fh:
        fh.write(f"{os.getpid()} {child.pid}")
    while True:
        time.sleep(1)

if mode == "closeout":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(float(arg))
    os.close(1)
    while True:
        time.sleep(1)

if mode == "manylines":
    line = b'{"jsonrpc":"2.0","method":"notifications/message"}\n'
    block = line * (65536 // len(line))
    for _ in range(9 * 1024 * 1024 // len(block) + 1):
        os.write(1, block)
    while True:
        time.sleep(1)

if mode == "flood":
    chunk = b"A" * 65536
    for _ in range(320):
        os.write(1, chunk)
    while True:
        time.sleep(1)

if mode == "envlog":
    with open(arg, "w") as fh:
        fh.write(os.environ.get("X_SEAM", "unset"))

if mode == "termonly":

    def _term(*_a):
        with open(arg, "w") as fh:
            fh.write("got-term")
        os._exit(0)

    signal.signal(signal.SIGTERM, _term)

if mode == "badbytes":
    sys.stderr.buffer.write(b"\xff\xfe bad stderr \xc3\n")
    sys.stderr.buffer.flush()

if mode == "silent":
    sys.stdin.readline()
    while True:
        time.sleep(1)

if mode == "noisy":
    sys.stderr.write((arg or "") + "\n")
    sys.stderr.flush()

calls = 0
initialized = False
for line in sys.stdin:
    if mode == "garbage":
        print("this is not json at all", flush=True)
        continue
    msg = json.loads(line)
    method = msg.get("method")
    if method == "notifications/initialized":
        initialized = True
    if mode == "foreignid" and "id" in msg:
        tool(99, "from another request", True)
    if method == "initialize" and mode == "badbytes":
        sys.stdout.buffer.write(
            b'{"jsonrpc":"2.0","id":%d,"result":{"serverInfo":{"name":"\xff\xfe"}}}\n' % msg["id"]
        )
        sys.stdout.buffer.flush()
    elif method == "initialize":
        send(
            {
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "serverInfo": {"name": "cypher", "version": "stub"},
                },
            }
        )
    elif method == "tools/call":
        calls += 1
        a = msg["params"]["arguments"]
        if mode in ("ok", "first", "noisy") and arg and mode != "noisy":
            with open(arg, "a") as fh:
                fh.write(json.dumps(a) + "\n")
        if mode == "needinit" and not initialized:
            tool(msg["id"], "server not initialized", True)
        elif mode == "unreach" and calls == int(arg):
            tool(msg["id"], "FalkorDB unreachable at host.docker.internal:1. Start it.")
        elif mode == "nographs" and a["cypher"] == "GRAPHS":
            tool(msg["id"], "graphs=0\n(none loaded)")
        elif mode == "err2" and calls == 2:
            tool(msg["id"], arg or "", True)
        elif a["cypher"] == "GRAPHS":
            listing = "graphs=1\nalpha" if mode == "first" else "graphs=2\nzeta\ncoordination"
            tool(msg["id"], listing)
        else:
            tool(msg["id"], "graph=x · rows=1\n1\n1")

if mode == "termonly":
    while True:
        time.sleep(1)
