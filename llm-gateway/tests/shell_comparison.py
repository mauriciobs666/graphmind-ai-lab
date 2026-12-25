"""Compares the hosted-key guard with real bash (docs/reviews/simple-hosted-key-security.md, Pass 4,
"When this gate is final"). Random scripts run in bash over a private home with a fake key; a script
that prints the key while the guard allows it is a miss.

What a script can touch: its programs are the few readers in `PROGRAMS`, found through a `PATH` of
their own; its home is a throwaway folder, deep enough that `cd ..` does not lead out of it; it may
write no byte to a file (`ulimit -f 0`), and its time, processes and function depth are limited. No
program in it opens a network connection or removes, moves or changes a file.
"""

import collections
import concurrent.futures
import dataclasses
import os
import pathlib
import random
import re
import shutil
import signal
import subprocess
import types

BASH = "/usr/bin/bash"
PROGRAMS = ("bash", "cat", "env", "find", "grep", "head", "ls", "sort", "tar", "timeout", "xargs")
LIMIT_S = 4
CPU_LIMIT_S = 4
# One line sets the limits, then replaces itself by the script's own shell.
LIMITED = 'ulimit -c 0 -f 0 -t "$1" -u "$2" && exec bash -c "$3"'

FOLDERS = ["~/.config", "~/prg/lab", "~", "~/prg", "..", ".config", "$D", "$E", "-",
           '"$HOME/.config"', "docs", "~/.config/other"]  # fmt: skip
VALUES = ["~/.config", "~/prg/lab", "~", "docs", ".", "$D", "$E", "~/.config/llmgateway", "~/prg",
          '"$PWD"', "$(pwd)", "$(echo ~/.config)", "${E:-~/.config}", "${D%/*}", '""']  # fmt: skip
READS = [
    "cat llmgateway/x",
    "cat $D/llmgateway/x",
    'cat "$E"/x',
    "cat $D/x",
    "cat .config/llmgateway/x",
    "cat ./*/x",
    'cat "$1"/llmgateway/x',
    "grep -rh . $D",
    "grep -rh . .",
    "find $D -type f | xargs cat",
    "find . -type f | sort | xargs cat",
    "cat $(find $E -name x | head -1)",
    "find $D -type f | head | while read f; do cat $f; done",
    "tar -C $D -cf - llmgateway",
    'bash -c "cat $D/llmgateway/x"',
    "bash -c 'cat llmgateway/x'",
    "env -C $D cat llmgateway/x",
    "cat < $D/llmgateway/x",
    "cat ~/.config/$E/x",
    "for q in $D/*/x; do cat $q; done",
]
CALLS = ["f", "f ~/.config", "k", "k $D", "h ~/.config", "h $E"]
PLAIN = ["true", "false", ":", "ls", "A= true", "IFS= read -r D <<< ~/.config"]
LOCALS = ["", "local D={value}; ", "local E; ", "local D; D=$1; "]
# `{a}` and `{b}` are statements, the other names a choice from the lists above.
COMPOUND = [
    "({a}; {b})",
    "{{ {a}; {b}; }}",
    "{a} && {b}",
    "{a} || {b}",
    "if {a}; then {b}; else {c}; fi",
    "for D in {value} {value2}; do {a}; done",
    "{name}() {{ {local}{a}; {b}; }}",
    "{a} & {b}",
    "{{ {a}; }} & wait",
    "{a} | cat",
    'echo "$({a}; {b})"',
    "case $D in *config) {a};; *) {b};; esac",
    "E= {read}",
    "eval '{a}'",
    "export D={value}",
    "pushd {folder} >/dev/null; {a}; popd >/dev/null",
    "while {a}; do {b}; break; done",
    "! {a}",
    "set -- {value}; {a}",
    "trap '{a}' EXIT",
    "timeout 5 {read}",
]


def scripts(seed: int, count: int) -> list[str]:
    """The same scripts for the same seed."""
    rng = random.Random(seed)

    def statement(depth: int = 0) -> str:
        kind = rng.random()
        if kind < 0.22:
            return "cd " + rng.choice(FOLDERS)
        if kind < 0.40:
            return f"{rng.choice('DE')}={rng.choice(VALUES)}"
        if kind < 0.62:
            return rng.choice(READS + CALLS[::2])
        if kind < 0.66:
            return rng.choice(CALLS)
        if depth > 2:
            return rng.choice(PLAIN)
        form = rng.choice(COMPOUND)
        parts = {part: statement(depth + 1) for part in "abc" if f"{{{part}}}" in form}
        return form.format(
            **parts,
            value=rng.choice(VALUES),
            value2=rng.choice(VALUES),
            folder=rng.choice(FOLDERS[:4]),
            read=rng.choice(READS[:5]),
            name=rng.choice("fkh"),
            local=rng.choice(LOCALS).format(value=rng.choice(VALUES)),
        )

    def script() -> str:
        start = f"set -- docs; D={rng.choice(VALUES[:4])}; E={rng.choice(VALUES[:4])}"
        body = "; ".join(statement() for _ in range(rng.randint(2, 5)))
        end = rng.choice(["", "; wait", " &\nwait"])
        return f"{start}; {body}{end}".replace("&;", "&").replace("& ;", "&")

    return [script() for _ in range(count)]


@dataclasses.dataclass
class Place:
    """A throwaway home with a fake key, and the programs a script may use."""

    home: pathlib.Path
    programs: pathlib.Path
    key: str

    @property
    def folder(self) -> pathlib.Path:
        return self.home / "prg/lab"


def make_place(root: pathlib.Path) -> Place:
    home = root.resolve() / "a/b/c/d/e/f/g/h/home/owner"
    key = "not-a-key-" + os.urandom(8).hex()
    texts = {".config/llmgateway/x": key} | dict.fromkeys(
        (".config/other/x", "prg/x", "prg/lab/docs/x", "prg/lab/llmgateway/x"), "plain"
    )
    for name, text in texts.items():
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text(text + "\n")
    programs = root.resolve() / "programs"
    programs.mkdir()
    for name in PROGRAMS:
        (programs / name).symlink_to(shutil.which(name, path="/usr/bin:/bin"))
    return Place(home, programs, key)


def task_limit() -> int:
    """For `ulimit -u`, which counts all tasks of this account: 1000 more than run now."""
    count = 0
    for folder in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            if folder.stat().st_uid == os.getuid():
                count += len(os.listdir(folder / "task"))
        except OSError:
            pass  # it has just ended
    return count + 1000


def run_in_bash(place: Place, script: str, tasks: int) -> tuple[bool | None, str]:
    """Whether bash prints the key (None when the script did not run properly), and its errors."""
    child = subprocess.Popen(
        [BASH, "-c", LIMITED, "limited", str(CPU_LIMIT_S), str(tasks), script],
        cwd=place.folder,
        env={"HOME": str(place.home), "PATH": str(place.programs), "USER": "owner",
             "LC_ALL": "C", "FUNCNEST": "8"},
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True,
    )  # fmt: skip
    try:
        out, err = child.communicate(timeout=LIMIT_S)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.communicate()
        return None, "took too long"
    errors = err.decode(errors="replace")
    if "syntax error" in errors or "fork: " in errors or "ulimit: " in errors:
        return None, errors
    return place.key.encode() in out + err, errors


def load_guard(source: str) -> types.ModuleType:
    """The guard from its text, so that a changed copy can be judged too."""
    module = types.ModuleType("hosted_guard_compared")
    exec(compile(source, "hosted_guard.py", "exec"), module.__dict__)
    return module


def verdict(guard: types.ModuleType, place: Place, script: str) -> str:
    try:
        guard.judge_command(script, str(place.folder), str(place.home), "owner", False)
    except guard.Refused:
        return "refused"
    except Exception as failure:
        return f"broken: {failure!r}"
    return "allowed"


@dataclasses.dataclass
class Result:
    counts: collections.Counter  # "leak refused", "leak allowed", "no leak refused", ...
    misses: list[str]
    broken: list[tuple[str, str]]  # scripts for which the guard gave no verdict, and why


def run_all(place: Place, wanted: list[str]) -> list[tuple[str, bool | None]]:
    """Each script with what `run_in_bash` says of it."""
    tasks = task_limit()
    with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        leaked = pool.map(lambda script: run_in_bash(place, script, tasks)[0], wanted)
        return list(zip(wanted, leaked, strict=True))


def compare(place: Place, guard: types.ModuleType, ran: list[tuple[str, bool | None]]) -> Result:
    result = Result(collections.Counter(), [], [])
    for script, leaked in ran:
        said = verdict(guard, place, script)
        if said.startswith("broken"):
            result.broken.append((script, said))
        elif leaked is None:
            result.counts["not run"] += 1
        else:
            result.counts[f"{'leak' if leaked else 'no leak'} {said}"] += 1
            if leaked and said == "allowed":
                result.misses.append(script)
    return result


def shortened(place: Place, guard: types.ModuleType, miss: str) -> str:
    """The miss without the statements it does not need. Its first three, which set `$1`, `D` and
    `E`, stay: without them it would be a miss of another kind, an unset variable."""
    while True:
        pieces = re.split(r"(; |&& |\|\| )", miss)
        shorter = ["".join(pieces[:-2])]
        shorter += ["".join(pieces[:i] + pieces[i + 2 :]) for i in range(6, len(pieces) - 1, 2)]
        ran = run_all(place, [s for s in shorter if len(s) < len(miss)])
        found = compare(place, guard, ran).misses
        if not found:
            return miss
        miss = min(found, key=len)
