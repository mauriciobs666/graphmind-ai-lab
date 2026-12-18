"""Test seam of test-ccg-refresh.sh: the REAL ``clients.cli.main`` refresh path (CLI -> Client.refresh -> ccg.refresh.refresh) with the store faked and
the work directory at ``$CCG_TEST_WORK``. It can never build or touch a store: the stage after the lock raises ``ran`` (exit 2), so only a refresh that
was refused by the lock (``refresh-running``, the script's exit 75) looks different. Not a production entry point."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os

from ccg import atrest
from ccg import refresh as RF
from clients import common
from clients.cli import main as cli


def _ran(*a, **k):
    raise RuntimeError("ran")                                              # reached only when the lock did not stop the refresh


atrest.WORK_ROOT = Path(os.environ["CCG_TEST_WORK"])
common._credential = lambda system, role: "pw"
RF._run = _ran
sys.exit(cli.main(sys.argv[1:], client_factory=lambda s: common.Client(s, host="127.0.0.1", port=16399, connect=lambda *a, **k: SimpleNamespace(),
                                                                       work_root=atrest.WORK_ROOT)))
