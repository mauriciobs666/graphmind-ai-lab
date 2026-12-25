"""add_container.py <containers.json> <fixture name> <name> <port> [<volume>]: idempotent by name."""
import json
import os
import sys

path, kind, name, port, *volume = sys.argv[1:]
fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inspect.json")
with open(path) as f:
    containers = json.load(f)
if not any(c["Name"] == f"/{name}" for c in containers):
    (new,) = [c for c in json.load(open(fixture)) if c["Name"] == f"/{kind}"]
    new["Id"] = os.urandom(32).hex()
    new["Name"] = f"/{name}"
    new["NetworkSettings"]["Ports"] = {"6379/tcp": [{"HostIp": "127.0.0.1", "HostPort": port}]}
    if volume:
        new["Mounts"][0]["Name"] = volume[0]
    with open(path + ".new", "w") as f:
        json.dump([*containers, new], f)
    os.replace(path + ".new", path)
