"""Test launcher for the hosted-key guard: runs the guard file as `__main__` in its own process,
with the password database giving a private home. The guard itself has no option or environment
variable for this (docs/plans/simple-hosted-key.md §6).

    /usr/bin/python3 -I guard_launcher.py <home> <guard file>
    /usr/bin/python3 -I guard_launcher.py <home> <guard file> <file of inputs, one JSON per line>

`<home>` is `-` for the account's own home. The second form judges many inputs, each in a process of
its own that starts from the compiled guard and reads one input on stdin; it prints one JSON line
`[status, stderr, stdout, seconds]` for each.
"""

import json
import os
import pathlib
import pwd
import runpy
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import private_dir_block  # noqa: E402

private_dir_block.install_in_child()

home, guard, *many = sys.argv[1:]
if home != "-":
    _real = pwd.getpwuid(os.getuid())
    _owner = pwd.struct_passwd(("owner", "x", _real.pw_uid, _real.pw_gid, "", home, _real.pw_shell))
    pwd.getpwuid = lambda uid: _owner
    pwd.getpwnam = lambda name: (
        _owner if name == "owner" else (_ for _ in ()).throw(KeyError(name))
    )
sys.path.pop(0)
sys.argv = [guard]


def judge_one(code, line: bytes) -> list:
    with tempfile.TemporaryFile() as given, tempfile.TemporaryFile() as out:
        with tempfile.TemporaryFile() as err:
            given.write(line)
            given.seek(0)
            started = time.monotonic()
            child = os.fork()
            if child == 0:
                status = 1
                try:
                    for number, file in enumerate((given, out, err)):
                        os.dup2(file.fileno(), number)
                    exec(code, {"__name__": "__main__", "__file__": guard})
                    status = 0
                except SystemExit as end:
                    status = end.code or 0
                except BaseException:
                    traceback.print_exc()
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(status)
            status = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
            took = time.monotonic() - started
            texts = []
            for file in (err, out):
                file.seek(0)
                texts.append(file.read().decode())
            return [status, *texts, round(took, 4)]


if many:
    compiled = compile(pathlib.Path(guard).read_bytes(), guard, "exec")
    for each in pathlib.Path(many[0]).read_bytes().splitlines():
        print(json.dumps(judge_one(compiled, each)), flush=True)
else:
    runpy.run_path(guard, run_name="__main__")
