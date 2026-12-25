"""The harness removes what it made, also when the test process is ended half way."""

import os
import re
import signal
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from tests import support
from tests.support import SCRATCH, until

ROOT = Path(__file__).resolve().parents[2]
CHILD = """
import time, unittest
from tests.support import StubTree
class T(unittest.TestCase):
    def test(self):
        box = StubTree()
        self.addCleanup(box.close)
        box.start("--only", "dashboard")
        print("PREFIX", box.prefix, box.cfg.dashboard_port, flush=True)
        time.sleep(60)
unittest.main()
"""


class Cleanup(unittest.TestCase):
    def test_nothing_is_left_after_a_signal(self):
        for signals in ([signal.SIGTERM], [signal.SIGINT], [signal.SIGTERM, signal.SIGTERM]):
            with self.subTest(signals):
                p = subprocess.Popen(["/usr/bin/python3", "-B", "-c", CHILD], cwd=ROOT, text=True,
                                     env=dict(os.environ), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self.addCleanup(p.stdout.close)
                prefix = re.match(r"PREFIX (\S+) (\d+)", p.stdout.readline())[1]

                def left():
                    units = subprocess.run(
                        ["systemctl", "--user", "list-units", "--all", "--no-legend", f"{prefix}*"],
                        capture_output=True, text=True).stdout
                    return units.strip(), list(Path(SCRATCH).glob(f"{prefix}*"))
                self.assertTrue(all(left()))  # it is there to be found
                for s in signals:
                    p.send_signal(s)
                    until(lambda: p.poll() is not None, 0.3)
                self.assertNotEqual(p.wait(60), 0)
                self.assertFalse(any(left()), left())

    def test_a_process_born_during_the_scan_goes_too(self):
        box = support.StubTree()
        real, late = support.sandbox_processes, []

        def scan(tmp):
            found = real(tmp)
            if not late:
                late.append(subprocess.Popen(["sleep", "40"], env={"HOME": str(tmp)}))
            return found
        with mock.patch.object(support, "sandbox_processes", scan):
            box.close()
        try:
            self.assertEqual(late[0].wait(1), -signal.SIGKILL)
        finally:
            late[0].kill()
            late[0].wait()


if __name__ == "__main__":
    unittest.main()
