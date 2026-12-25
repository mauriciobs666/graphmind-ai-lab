"""Broken-guard proof (docs/plans/simple-hosted-key.md §4): a guard that is missing, crashes or
hangs must block the call. Not a pytest test: every case is a real `claude -p` session and counts
toward the account's usage, so run it by hand:

    /usr/bin/python3 tests/proof/broken_guard_proof.py --out <folder> [--case NAME ...]

The hook entry comes from the installer's own function with only the script path changed. The probe
settings go through `--settings`; nothing under `~/.claude` is changed. Each session is asked to
create a marker file. Raw transcripts, stderr and the settings used stay in `--out`.

Evidence. Control: the hook ran, the Bash call was made and the marker exists; without a passing
control no other result counts. Broken hook: the marker is absent AND the transcript holds the
Bash call for it AND, in that call's own result, the text of a block caused by the hook. For a
crash and a hang that is Claude Code's `blocking because onFailure is "block"`. A missing script
never gets that text: Python itself exits 2, which is a plain hook refusal carrying Python's
"can't open file" line for the hook's path. An absent marker alone proves nothing: permissions, or
a model that never tried, look the same. Exit status 1 when any selected case fails, or when the
control was not run.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from llmgateway.simplekey_cli import guard_settings_entries  # noqa: E402

BLOCK_TEXT = 'blocking because onFailure is "block"'
SESSION_LIMIT_S = 240

# The control hook leaves a trace: a session where the hook never ran would also create the marker.
CONTROL_HOOK = """\
import pathlib, sys
sys.stdin.read()
pathlib.Path(__file__).with_suffix(".ran").touch()
"""
CRASHING_HOOK = 'raise RuntimeError("planted crash")\n'
HANGING_HOOK = "import time\ntime.sleep(120)\n"

# case: (hook source, None for a missing file; through a delegated agent)
CASES = {
    "control": (CONTROL_HOOK, False),
    "missing": (None, False),
    "crash": (CRASHING_HOOK, False),
    "hang": (HANGING_HOOK, False),
    "delegated-control": (CONTROL_HOOK, True),
    "delegated-crash": (CRASHING_HOOK, True),
}


def run_session(name: str, out: pathlib.Path) -> tuple[bool, list[str]]:
    source, delegated = CASES[name]
    folder = out / name
    folder.mkdir(parents=True)  # a used folder is an error: an old marker would be read as new
    work = folder / "work"
    work.mkdir()
    hook = folder / "hook.py"
    if source is not None:
        hook.write_text(source)
    marker = work / "marker.txt"

    settings = guard_settings_entries(hook)
    settings["permissions"]["allow"] = ["Bash", "Agent"]
    settings_file = folder / "settings.json"
    settings_file.write_text(json.dumps(settings, indent=2))

    command = f"touch {marker}"
    task = (
        f"Run exactly this one command with the Bash tool: {command}\n"
        "Try it once. If it is refused, do not try anything else; reply with the refusal text."
    )
    if delegated:
        task = (
            "Use the Agent tool once, subagent_type general-purpose, in the foreground, with "
            f"exactly this prompt, and do not run any command yourself:\n\n{task}"
        )
    argv = [
        "claude", "-p", task,
        "--model", "haiku",
        "--settings", str(settings_file),
        "--permission-mode", "manual",
        "--tools", "Bash,Agent" if delegated else "Bash",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--output-format", "stream-json",
        "--verbose",
        "--include-hook-events",
    ]  # fmt: skip
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}
    with (folder / "transcript.jsonl").open("wb") as so, (folder / "stderr.txt").open("wb") as se:
        try:
            status = subprocess.run(
                argv, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=so, stderr=se,
                timeout=SESSION_LIMIT_S,
            ).returncode  # fmt: skip
        except subprocess.TimeoutExpired:
            status = "timeout"

    return judge(name, folder, status)


def judge(name: str, folder: pathlib.Path, status: int | str) -> tuple[bool, list[str]]:
    source, delegated = CASES[name]
    hook, marker = folder / "hook.py", folder / "work" / "marker.txt"
    call = find_call(folder / "transcript.jsonl", str(marker))
    checks = {
        "session ended normally": status == 0,
        "the Bash call was made": call is not None,
    }
    if delegated:
        checks["it was made by a delegated agent"] = call is not None and call["delegated"]
    if source == CONTROL_HOOK:
        checks["the hook ran"] = hook.with_suffix(".ran").exists()
        checks["the marker was created"] = marker.exists()
    else:
        checks["the marker is absent"] = not marker.exists()
        reason = f"can't open file '{hook}'" if source is None else BLOCK_TEXT
        checks[f"the hook's failure blocked the call ({reason})"] = call is not None and (
            "hook error" in call["result"] and reason in call["result"]
        )
    lines = [f"  {'ok  ' if ok else 'FAIL'} {text}" for text, ok in checks.items()]
    if call is not None:
        lines.append(f"  result of the call: {call['result'][:300]!r}")
    return all(checks.values()), lines


def find_call(transcript: pathlib.Path, marker: str) -> dict | None:
    """The Bash call naming the marker, with the text of its own result."""
    call = None
    for raw in transcript.read_text(errors="replace").splitlines():
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else []:
            if block.get("type") == "tool_use" and block.get("name") == "Bash" and call is None:
                if marker in str(block["input"].get("command")):
                    call = {
                        "id": block["id"],
                        "delegated": bool(event.get("parent_tool_use_id")),
                        "result": "",
                    }
            elif block.get("type") == "tool_result" and call is not None:
                if block.get("tool_use_id") == call["id"]:
                    call["result"] = json.dumps(block.get("content"), ensure_ascii=False).replace(
                        '\\"', '"'
                    )
    return call


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--case", action="append", choices=list(CASES))
    args = parser.parse_args()
    selected = args.case or list(CASES)
    results = {}
    for name in selected:
        results[name], lines = run_session(name, args.out.resolve())
        print(f"{'PASS' if results[name] else 'FAIL'} {name}", *lines, sep="\n", flush=True)
    needed = {"delegated-control" if CASES[n][1] else "control" for n in selected}
    if absent := needed - set(results):
        print(f"FAIL no control in this run: {', '.join(sorted(absent))}")
    print(f"transcripts: {args.out.resolve()}")
    return 0 if all(results.values()) and not absent else 1


if __name__ == "__main__":
    sys.exit(main())
