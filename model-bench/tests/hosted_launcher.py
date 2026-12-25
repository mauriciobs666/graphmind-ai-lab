"""Runs the model-bench command line in its own process with a private home and the test's stand-in
provider. The command itself has no option or environment variable for this
(docs/plans/simple-hosted-key.md §6). It changes the process: the real private folder is blocked,
and the password database names the given home.

    python hosted_launcher.py <settings.json> [argument ...]

The settings: `home`, and `options` for the gateway's client, `cafile` in place of `tls`.
"""

import json
import os
import pathlib
import pwd
import ssl
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
GATEWAY = HERE.parents[1] / "llm-gateway"
sys.path[0] = str(HERE.parent)
sys.path += [str(GATEWAY / "src"), str(GATEWAY / "tests")]

import private_dir_block  # noqa: E402

private_dir_block.install_in_child()

settings = json.loads(pathlib.Path(sys.argv[1]).read_text())
_real = pwd.getpwuid(os.getuid())
_owner = pwd.struct_passwd((*_real[:5], settings["home"], _real[6]))
pwd.getpwuid = lambda uid: _owner

from modelbench import cli  # noqa: E402

options = settings.get("options")
if options is not None:
    options["tls"] = ssl.create_default_context(cafile=options.pop("cafile"))
    options |= {"environ": {}, "sleep": lambda seconds: None}
sys.exit(cli.main(sys.argv[2:], hosted_options=options))
