"""The shipped entry: its own path set-up under -I, its repository and its environment.

It is loaded with `cli.main` replaced by one that prints what it was given. `start` and `status` are
never given to it: they would act on the live environment.
"""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.support import SCRATCH

from devenv.config import fixed_environment

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "dev-env"

# The import is watched, because only the entry itself may put its folder on the path.
LOAD = """
import builtins, json, os, runpy, sys
real = builtins.__import__
def watched(name, *a, **k):
    got = real(name, *a, **k)
    cli = sys.modules.get("devenv.cli")
    if cli and hasattr(cli, "main"):
        cli.main = lambda argv, cfg: print(json.dumps([argv, cfg.repo, cfg.state_dir, dict(os.environ)]))
    return got
builtins.__import__ = watched
sys.path[:] = [p for p in sys.path if "dev-env" not in p]
sys.argv = [sys.argv[1], "--help"]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


class Entry(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.addCleanup(self.dir.cleanup)
        self.planted = {name: f"/planted/{name}" for name in (
            "HOME", "PATH", "USER", "XDG_RUNTIME_DIR", "PYTHONPATH", "DOCKER_HOST", "DOCKER_CONTEXT",
            "HTTPS_PROXY", "SSL_CERT_FILE", "FALKORCHAT_WS_ID", "TMPDIR")}

    def test_it_passes_its_own_repository_and_nothing_of_the_callers_environment(self):
        link = Path(self.dir.name, "dev-env")
        link.symlink_to(ENTRY)
        env = self.planted | {"LANG": "C.UTF-8", "CLAUDE_CODE_SESSION_ID": "planted-session"}
        for entry in (ENTRY, link):
            with self.subTest(entry):
                done = subprocess.run(["/usr/bin/python3", "-I", "-c", LOAD, entry], env=env,
                                      cwd=self.dir.name, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                argv, repo, state, seen = json.loads(done.stdout)
                self.assertEqual((argv, repo), (["--help"], str(ROOT.parent)))
                self.assertEqual(seen, fixed_environment(env))
                self.assertNotIn("/planted", " ".join(seen.values()))
                self.assertEqual(state, f"{seen['HOME']}/.local/state/graphmind-ai-lab")

    def test_it_runs_by_itself(self):
        self.assertEqual(ENTRY.read_text().splitlines()[0], "#!/usr/bin/python3 -I")
        done = subprocess.run([ENTRY, "--help"], env=self.planted, cwd=self.dir.name, capture_output=True,
                              text=True)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertIn("start", done.stdout)


if __name__ == "__main__":
    unittest.main()
