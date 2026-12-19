import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ["CHILDCOV_PY"]
SCRUBBED = {"PATH": "/usr/bin:/bin"}


def script(name):
    return os.path.join(ROOT, name)


def run_child(name, module, env=SCRUBBED):
    subprocess.run([PY, script(name), module], env=dict(env), check=True)


def start_launcher(module, env=SCRUBBED):
    p = subprocess.Popen([PY, script("launcher.py"), module], env=dict(env), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    return p
