"""`cypher-mcp/docker-run.sh`: its container carries the process that started it, so that `stop` can tell
whose it is, and it always uses this machine's Docker. With a stub `docker`: nothing is started.

It is here and not in `cypher-mcp/tests/`, because every file there is part of that image's content
hash, and a new one makes every session rebuild the image when it opens."""

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.support import HERE, SCRATCH

SOURCE = HERE.parents[1] / "cypher-mcp"
DOCKER = """#!/usr/bin/python3 -I
import json, os, sys
here = os.path.dirname(os.path.realpath(sys.argv[0]))
with open(os.path.join(here, "calls.jsonl"), "a") as f:
    print(json.dumps({"argv": sys.argv[1:], "pid": os.getpid(), "path": os.environ["PATH"],
                      "docker": sorted(k for k in os.environ if k.startswith("DOCKER_")),
                      "stdin": sys.stdin.read()}), file=f)
if sys.argv[1] == "context":
    answer = open(os.path.join(here, "endpoint")).read()
    print(answer)
    sys.exit(not answer)
"""
FIXED_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
LOCAL = "unix:///var/run/docker.sock"


class DockerRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.tree, self.bin, self.planted = (Path(tmp.name, d) for d in ("cypher-mcp", "bin", "planted"))
        shutil.copytree(SOURCE, self.tree, ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache"))
        for folder in (self.bin, self.planted):
            folder.mkdir()
            (folder / "docker").write_text(DOCKER)
            (folder / "docker").chmod(0o755)
        # The script takes no PATH from outside, so the copy gets the stub's folder written into it.
        script = self.tree / "docker-run.sh"
        text = script.read_text()
        self.assertEqual(text.count(f"\nexport PATH={FIXED_PATH}\n"), 1, "the fixed PATH")
        script.write_text(text.replace(f"\nexport PATH={FIXED_PATH}\n", f"\nexport PATH={self.bin}:/usr/bin:/bin\n"))

    def run_it(self, endpoint=LOCAL, **env):
        (self.bin / "endpoint").write_text(endpoint)
        (self.bin / "calls.jsonl").unlink(missing_ok=True)
        p = subprocess.Popen([self.tree / "docker-run.sh"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True,
                             env={"PATH": f"{self.planted}:/usr/bin:/bin", "FALKORDB_PORT": "1"} | env)
        out, err = p.communicate("the handshake\n", timeout=60)
        self.assertEqual(out, "")  # it belongs to the MCP connection
        self.assertFalse((self.planted / "calls.jsonl").exists(), "the PATH from outside was used")
        calls = [json.loads(ln) for ln in (self.bin / "calls.jsonl").read_text().splitlines()]
        return p.pid, p.returncode, err, calls

    def test_the_call(self):
        pid, code, err, calls = self.run_it()
        self.assertEqual((code, err), (0, ""))
        run = calls[-1]
        self.assertEqual(run["pid"], pid)
        self.assertEqual(run["stdin"], "the handshake\n")  # nothing before it may read this
        self.assertEqual(run["argv"][:-1], [
            "run", "-i", "--rm", "--init", "--label", "cypher-mcp=1", "--label", f"cypher-mcp.client-pid={pid}",
            "--pull=never", "--read-only", "--tmpfs", "/tmp", "--add-host=host.docker.internal:host-gateway",
            "-e", "FALKORDB_PORT=1"])
        self.assertRegex(run["argv"][-1], r"^cypher-mcp:\w+$")

    def test_a_projects_docker_settings_have_no_effect(self):
        planted = dict.fromkeys(("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_TLS_VERIFY",
                                 "DOCKER_CERT_PATH", "DOCKER_DEFAULT_PLATFORM"), "ssh://prod.example")
        _, code, err, calls = self.run_it(**planted, CYPHER_MCP_IMAGE="mine:1")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual([c["argv"][0] for c in calls], ["context", "info", "image", "run"])
        self.assertEqual([c["docker"] for c in calls], [[]] * 4)
        self.assertEqual(calls[-1]["argv"][-1], "mine:1")  # the variables it documents still count

    def test_docker_on_another_machine_is_refused(self):
        """Chosen with `docker context use`, which is no variable."""
        for endpoint, shown in (("ssh://prod.example", "ssh://prod.example"), ("tcp://127.0.0.1:2375", "tcp://127"),
                                ("xunix:///var/run/docker.sock", "xunix"), ("", "a place that is not told")):
            with self.subTest(endpoint):
                _, code, err, calls = self.run_it(endpoint)
                self.assertEqual(code, 1)
                self.assertRegex(err, rf"^cypher-mcp/docker-run\.sh: .*{re.escape(shown)}")
                self.assertEqual([c["argv"][0] for c in calls], ["context"])  # nothing else is asked there


if __name__ == "__main__":
    unittest.main()
