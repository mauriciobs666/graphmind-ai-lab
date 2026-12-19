"""Launcher-shaped child: its own SIGTERM handler and a hard `os._exit`, like llm-gateway's service_launcher.py."""
import importlib
import os
import signal
import sys
import time


def _term(signum, frame):
    os._exit(0)


signal.signal(signal.SIGTERM, _term)
getattr(importlib.import_module(sys.argv[1]), "work")()
sys.stdout.write("ready\n")
sys.stdout.flush()
while True:
    time.sleep(0.05)
