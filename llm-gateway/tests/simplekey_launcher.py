"""Test launcher for `bin/simple-key`: runs the script as `__main__` in its own process, with the
password database giving a private home, the owner check of ccg's settings starting
at it, and the installed guard's test calls going through
`guard_launcher.py` with the same home. The command itself has no option or environment variable
for this (docs/plans/simple-hosted-key.md §6).

    /usr/bin/python3 -I simplekey_launcher.py <home> <simple-key script> [argument ...]
"""

import functools
import os
import pathlib
import pwd
import runpy
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import private_dir_block  # noqa: E402

private_dir_block.install_in_child()

home, script, *arguments = sys.argv[1:]
_real = pwd.getpwuid(os.getuid())
_owner = pwd.struct_passwd(("owner", "x", _real.pw_uid, _real.pw_gid, "", home, _real.pw_shell))
pwd.getpwuid = lambda uid: _owner
sys.path[0] = str(pathlib.Path(script).resolve().parents[1] / "src")

from llmgateway import simplekey_cli  # noqa: E402

simplekey_cli.main.__kwdefaults__["interpreter"] = (
    "/usr/bin/python3", "-I", str(HERE / "guard_launcher.py"), home,
)  # fmt: skip
# The folders above a test's home are not the owner's alone.
simplekey_cli.read_owner_file = functools.partial(simplekey_cli.read_owner_file, anchor=home)
sys.path.pop(0)  # the script finds its own source
sys.argv = [script, *arguments]
runpy.run_path(script, run_name="__main__")
