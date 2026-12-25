"""Test launcher: the broker as its own process in the simple key mode, with a private home, the real private folder blocked
(``llm-gateway/tests/private_dir_block.py``) and the provider's address leading to a stand-in on 127.0.0.1.

    python -I simple_key_launcher.py '{"home": ..., "argv": [...], "port": 0, "ca": "...", "code_check": null | "<cause>"}'

``"module": true`` runs ``ccg.broker.server`` as ``__main__`` instead, with nothing injected but the home. ``"touch": true`` opens a file in the real
private folder, to prove the block. No option or variable of the product reaches any of this."""
import json
import os
import pwd
import runpy
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "llm-gateway" / "tests"))
import private_dir_block  # noqa: E402

private_dir_block.install_in_child()
sys.path[0] = str(HERE.parent)

spec = json.loads(sys.argv[1])
real = pwd.getpwuid(os.getuid())
if spec.get("touch"):
    open(os.path.join(real.pw_dir, ".config", "llmgateway", "no-such-file"))
    sys.exit(0)
entry = pwd.struct_passwd((*real[:5], spec["home"], real[6]))
pwd.getpwuid = lambda uid: entry

if spec.get("module"):
    sys.argv = ["ccg.broker.server", *spec["argv"]]
    runpy.run_module("ccg.broker.server", run_name="__main__")
    sys.exit(0)

from ccg.broker import addr, server, structured  # noqa: E402

PUBLIC = "93.184.216.34"


def dial(address, timeout=None):
    assert address == (PUBLIC, 443)
    return socket.create_connection(("127.0.0.1", spec["port"]), timeout=timeout)


def exchanger(*args, **kw):
    return structured.exchange(*args, connect=dial, **kw)


options = {"key_path": os.path.join(spec["home"], ".config", "llmgateway", "simple", "simple-mode.key"), "resolver": lambda name: [PUBLIC],
           "iface": lambda: addr.IfaceData(), "exchanger": exchanger,
           "tls_factory": lambda: structured.make_tls_context(lambda cafile: __import__("ssl").create_default_context(cafile=spec["ca"]))}
sys.exit(server.main(spec["argv"], simple_key=options if "--simple-key" in spec["argv"] else None, code_check=lambda: spec.get("code_check")))
