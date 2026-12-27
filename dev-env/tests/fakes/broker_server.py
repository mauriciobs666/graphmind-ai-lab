"""The stub broker: a process with the real one's command line, and nothing else. behaviour/broker-server in the
tree may hold "deaf": it ignores the signal of a stop."""
import os
import signal
import time

tree = os.path.abspath(__file__).split("/cpg/.venv/")[0]
if os.path.exists(f"{tree}/behaviour/broker-server"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(600)
