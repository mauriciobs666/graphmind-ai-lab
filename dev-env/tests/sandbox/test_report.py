"""What `status` reads of ccg, from ccg's own code: the report of a refresh, and whether its store can be
read. No refresh runs, and there is no store."""

import subprocess
import unittest
from pathlib import Path

from tests.sandbox.test_real import REPO
from tests.support import Sandbox

from devenv import ccg, launch, units

# ccg's client and command line are real; only the refresh itself is replaced by its result.
PRINT = """
import sys
from ccg import refresh
from clients import common
from clients.cli import main
units = [refresh.UnitReport(f"u{n}", "r", f"dir{n}", "python", status, fail_reason=None if status == "fresh" else "extract:failed")
         for n, status in enumerate(sys.argv[1:])]
refresh.refresh = lambda system, scope=None, **kw: refresh.RefreshReport(system, snapshot_id="s", units=units)
common._credential = lambda *a: "x"
client = common.Client("some-system", host="127.0.0.1", port=1, connect=lambda *a, **k: object())
sys.exit(main.main(["refresh"], client_factory=lambda system: client))
"""


class Report(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.addCleanup(self.box.close)
        Path(self.box.cfg.ccg_work_root).mkdir(0o700)  # ccg takes no other kind of folder
        self.log = Path(self.box.cfg.state_dir, "x.log")

    def read(self, *statuses):
        env = dict(launch.ccg_systems(self.box.cfg, self.box.environ()).env)
        done = subprocess.run([f"{REPO}/cpg/.venv/bin/python", "-I", "-B", "-c", PRINT, *statuses], env=env,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)  # whatever became of the parts
        launch.open_log(self.log, "start launches the rebuild of x" + ccg._marked(5.25))
        with open(self.log, "a") as f:
            f.write(done.stderr + done.stdout)
        return ccg._Reports(self.log).of(units.End(9, "i", "success", "exited", "0", 5.25))

    def test_it_is_read(self):
        self.assertEqual(self.read("fresh", "fresh"), ({"rebuilt": 2, "all": 2}, []))
        self.log.unlink()
        self.assertEqual(self.read("fresh", "stale-kept", "not-mapped"), (
            {"rebuilt": 1, "all": 3}, ["stale-kept u1 python dir1 extract:failed",
                                       "not-mapped u2 python dir2 extract:failed"]))


class Graphs(unittest.TestCase):
    def test_the_question_of_status_never_makes_passwords(self):
        """Without credentials `ccg.store.ready` alone would go on to make them."""
        box = Sandbox(str(REPO))
        self.addCleanup(box.close)
        what = launch.ccg_graphs(box.cfg, box.environ())
        self.assertEqual((what.env["CCG_FALKORDB_PORT"], what.env["CCG_CREDENTIALS_DIR"]),
                         (str(box.cfg.ccg_port), box.cfg.ccg_credentials_dir))
        self.assertTrue(box.cfg.ccg_credentials_dir.startswith(str(box.tmp)))
        found, why = ccg.graphs(launch.as_child(what, 60, log=False))
        self.assertEqual(set(found.values()), {"unknown"})
        self.assertIn("store-auth", why)
        self.assertIn("--check", why)
        self.assertFalse(Path(box.cfg.ccg_credentials_dir).exists())


if __name__ == "__main__":
    unittest.main()
