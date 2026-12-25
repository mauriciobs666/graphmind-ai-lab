"""``cpg/infra/ccg-broker.sh start|stop|restart|status``: the one fixed way to run the broker
(``docs/plans/simple-hosted-key.md`` §3.6). It takes the verb and nothing else, and never reads the key.

Output: one line of ``name=value`` fields, always these and in this order, separated by one space:

    state    start, restart: started | already-running | not-ready | still-stopping (restart); status: running | not-running;
             stop: stopped | not-running | still-stopping | not-stopped
    socket   the broker's address (a space in it is written %20)
    hosted   on | off | unknown (no answer from a broker, and it is not known that none runs)
    reason   why hosted use is off, or why the verb failed; - when there is nothing to say
    open     calls open now; after a stop those seen before it; unknown as for hosted
    cut      calls that a stop cut off, else 0; unknown when they cannot be counted
    settings applied | not-applied | not-set-up | unsafe | invalid | unknown; - when not looked at (stop)
    guard    ok | missing | changed | unknown; - when not looked at (stop)

A second line follows when something is to be done or known; it holds the exact command. Waiting for another caller is told on
the error output. Exit codes: 0; 3 not running (status); 4 not ready; 5 still stopping; 64 wrong use.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import pwd
import re
import resource
import select
import shlex
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from ccg.broker import codecheck, framing

EXIT_OK, EXIT_NOT_RUNNING, EXIT_NOT_READY, EXIT_STILL_STOPPING, EXIT_USAGE = 0, 3, 4, 5, 64
VERBS = ("start", "stop", "restart", "status")
LOCK_LIMIT_S = 25.0
START_LIMIT_S = 10.0  # from holding the lock
STOP_LIMIT_S = 10.0  # the broker gives its open calls 8 s (`server.SHUTDOWN_LIMIT_S`)
ANSWER_LIMIT_S = 5.0  # for `status`; an idle broker answers at once
GIT_LIMIT_S = 3.0
POLL_S = 0.05

CPG = Path(__file__).resolve().parents[2]
ROOT = CPG.parent
MODULE = "ccg.broker.server"
SCRIPT = "cpg/infra/ccg-broker.sh"
GUARD_SOURCE = "llm-gateway/guard/hosted_guard.py"
SETUP = "`llm-gateway/bin/simple-key setup`"

NOT_SET_UP = f"not set up: the owner runs {SETUP}."
NOT_APPLIED = f"ccg settings changed; the owner has not applied them: {SETUP}."
GUARD_BAD = {"missing": "the guard of the saved key is not installed: the owner runs `llm-gateway/bin/simple-key guard`.",
             "changed": "the installed guard of the saved key is not the one of the last commit: the owner runs "
                        "`llm-gateway/bin/simple-key guard`."}


class Failed(Exception):
    """The verb did not do its work. ``reason`` is the field's value; the text says what is to be done. ``none_runs``: it is
    known that there is no broker; else nothing is claimed about one."""

    def __init__(self, reason: str, todo: str, *, none_runs: bool = False):
        super().__init__(todo)
        self.reason, self.todo, self.cut, self.none_runs = reason, todo, "0", none_runs


class Places:
    """Every path. The home comes from the password database, never from the caller."""

    def __init__(self) -> None:
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        self.home = home
        self.folder = home / ".local" / "state" / "ccg" / "broker"
        self.socket, self.log = self.folder / "broker.sock", self.folder / "broker.log"
        self.lock = self.folder / "control.lock"  # start, stop and restart
        self.broker_lock = self.folder / "broker.lock"  # a broker takes it near the end of its start and holds it to its end
        self.launch_lock = self.folder / "launch.lock"  # held from the launch on, by a broker that `start` launched
        self.applied = home / ".config" / "llmgateway" / "simple" / "ccg-system.yaml"
        self.tracked = CPG / "ccg" / "system.yaml"
        self.guard = home / ".claude" / "hooks" / "hosted_guard.py"
        self.claude_settings = home / ".claude" / "settings.json"


# ------------------------------------------------------------------ who is behind the socket


def is_broker(pid: int) -> bool:
    """Whether the process was started as ``<python> <options> -m ccg.broker.server ...``. ``exe`` is not readable once the
    broker has hardened itself; ``cmdline`` is."""
    try:
        words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    if not os.path.basename(words[0]).startswith(b"python") or b"-m" not in words:
        return False
    at = words.index(b"-m")
    return all(w.startswith(b"-") for w in words[1:at]) and words[at + 1] == MODULE.encode()


@dataclass
class Seen:
    """One look at the socket. ``process`` is a handle on this user's broker, which cannot come to mean another process when
    the number is used again; ``other`` says that the listener is something else. Listening with neither: it takes no
    connection."""

    listening: bool = False
    pid: int = 0
    process: "int | None" = None
    reply: "dict[str, Any] | None" = None
    other: bool = False

    def close(self) -> None:
        if self.process is not None:
            os.close(self.process)
            self.process = None


def _peer(conn: socket.socket) -> "tuple[int, int]":
    pid, uid, _gid = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
    return pid, uid


def _handle_on_broker(pid: int, uid: int) -> "int | None":
    """The number is looked at only after the handle exists, so what was looked at is what the handle means."""
    if uid != os.getuid() or pid <= 0:  # 0: a process outside this one's view
        return None
    try:
        process = os.pidfd_open(pid)
    except OSError:
        return None
    if is_broker(pid):
        return process
    os.close(process)
    return None


def _ask_status(conn: socket.socket) -> "dict[str, Any] | None":
    try:
        conn.sendall(framing.encode({"op": "status"}))
        reply = framing.read_frame(conn.recv, framing.max_reply_frame())
    except (OSError, EOFError, framing.FrameError):
        return None
    good = isinstance(reply, dict) and type(reply.get("hosted")) is bool and type(reply.get("openCalls")) is int
    return reply if good else None


def look(path: Path, timeout: float) -> Seen:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(max(0.05, timeout))
        try:
            conn.connect(str(path))
        except (TimeoutError, BlockingIOError):  # someone listens and takes no connection
            return Seen(listening=True)
        except OSError:  # no socket, or one that a dead broker left; the next broker removes it
            return Seen()
        pid, uid = _peer(conn)
        process = _handle_on_broker(pid, uid)
        if process is not None:
            seen = Seen(True, pid, process, _ask_status(conn))
            if seen.reply is not None or not select.select([process], [], [], 0)[0]:
                return seen
            seen.close()  # it ended instead of answering
            return Seen()
        if pid > 0 and not os.path.exists(f"/proc/{pid}"):  # it ended just now
            return Seen()
        return Seen(True, pid, other=True)


def _flock_held(path: Path) -> bool:
    """Whether any process holds the lock, without touching it: to try it could make a starting broker fail."""
    try:
        inode = os.lstat(path).st_ino
        locks = Path("/proc/locks").read_text("ascii")
    except OSError:
        return False
    return any(f[1] == "FLOCK" and f[5].rpartition(":")[2] == str(inode) for f in map(str.split, locks.splitlines()) if len(f) > 5)


def _launch_held(path: Path) -> bool:
    """Whether a launched broker lives, or one is being launched. A shared lock for an instant: a `start` that meets it tries
    again."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


# ------------------------------------------------------------------ the owner's settings and the guard


def _manifest_part(text: bytes) -> tuple:
    """What a changed manifest is judged by: ``egress`` and each repository's id and policy."""
    import yaml

    try:
        doc = yaml.safe_load(text)
        return doc["egress"], sorted((str(repo["repoId"]), json.dumps(repo["policy"], sort_keys=True)) for repo in doc["repos"])
    except (yaml.YAMLError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError(type(exc).__name__) from None  # the message of the parser would quote the file


def settings_state(places: Places) -> "tuple[str, str]":
    """The value of the field, and for an unsafe file what is wrong with it."""
    if not os.path.lexists(places.applied):
        return "not-set-up", ""
    from ccg.broker import ownerprot

    applied = ownerprot.read_owner_file(places.applied, {0, os.getuid()})
    if not applied.ok:
        return "unsafe", applied.reason
    try:
        mine = _manifest_part(applied.data)
    except ValueError:
        return "invalid", ""
    try:
        return ("applied" if mine == _manifest_part(places.tracked.read_bytes()) else "not-applied"), ""
    except (OSError, ValueError):
        return "unknown", ""


def _guard_hooks(settings: Any, guard: Path) -> "list[tuple[str, set[str]]]":
    """(event, the names of the matcher) of each hook that runs the guard and blocks when it fails."""
    found = []
    for event, groups in settings["hooks"].items():
        for group in groups:
            for hook in group["hooks"]:
                if (hook.get("type") == "command" and hook.get("onFailure") == "block"
                        and shlex.split(hook.get("command", ""))[-1:] == [str(guard)]):
                    found.append((event, set(group["matcher"].split("|"))))
    return found


def guard_state(places: Places) -> str:
    """``missing`` when the guard or one of its hooks is not there, ``changed`` when the file is not that of the last commit.
    ``llm-gateway/bin/simple-key check`` says the details."""
    try:
        if not stat.S_ISREG(os.lstat(places.guard).st_mode):
            return "missing"
        settings = json.loads(places.claude_settings.read_bytes())
        hooks = _guard_hooks(settings, places.guard)
        wanted = (("PreToolUse", "Bash"), ("PreToolUse", "Read"), ("PreToolUse", "mcp__.*"), ("PreSkillShellCommand", "Bash"))
        if settings.get("disableAllHooks") or not all(any(e == event and name in names for e, names in hooks) for event, name in wanted):
            return "missing"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return "missing"
    try:
        then = codecheck.committed(ROOT, [GUARD_SOURCE], GIT_LIMIT_S)[GUARD_SOURCE]
    except (OSError, KeyError, ValueError, subprocess.SubprocessError):
        return "unknown"
    return "ok" if codecheck.is_content_of(places.guard, then) else "changed"


# ------------------------------------------------------------------ the new process


def broker_environment(places: Places) -> dict[str, str]:
    """Exactly what the broker wants (`server.closed_environment`); with anything else it would start itself again."""
    return {"PATH": "/usr/bin:/bin", "HOME": str(places.home), "LANG": "C.UTF-8"}


_FILES_NEEDED, _FILES_WANTED, _STACK = 256, 4096, 8 << 20


def _under(hard: int, wanted: int) -> int:
    return wanted if hard == resource.RLIM_INFINITY else min(hard, wanted)


def _check_limits() -> None:
    """Only an administrator lifts a hard limit, so one that would end the broker or stop its records is an error."""
    files = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    unlimited = all(resource.getrlimit(r)[1] == resource.RLIM_INFINITY for r in (resource.RLIMIT_CPU, resource.RLIMIT_FSIZE))
    if not unlimited or _under(files, _FILES_NEEDED) < _FILES_NEEDED:
        raise Failed("limits", "this shell limits the processor time, the file size or the open files (`ulimit -H -a`), and the broker "
                               f"would inherit that: run `{SCRIPT} start` from another shell.")


def _clean_process() -> None:
    """In the new process, before the broker: what a clean environment does not reset."""
    for number in signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP}:
        with contextlib.suppress(OSError, ValueError):
            signal.signal(number, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_SETMASK, ())
    for name in ("CPU", "FSIZE", "DATA", "AS", "RSS", "NPROC"):
        limit = getattr(resource, f"RLIMIT_{name}")
        resource.setrlimit(limit, (resource.getrlimit(limit)[1],) * 2)
    for limit, wanted in ((resource.RLIMIT_NOFILE, _FILES_WANTED), (resource.RLIMIT_STACK, _STACK), (resource.RLIMIT_CORE, 0)):
        hard = resource.getrlimit(limit)[1]
        resource.setrlimit(limit, (_under(hard, wanted), hard))


def _own_folder(places: Places) -> None:
    """The broker demands the same, and more, when it starts; here so that no file is made in a wrong place."""
    try:
        os.makedirs(places.folder, mode=0o700, exist_ok=True)
        st = os.lstat(places.folder)
        wrong = not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o700
    except OSError:
        wrong = True
    if wrong:
        raise Failed("state-folder", f"{places.folder} must be a folder of your own with mode 0700, not a link: correct it, then run "
                                     f"`{SCRIPT} start` again.")


def _open_own(path: Path, flags: int) -> int:
    """A regular file of this user's in the state folder, mode 0600, made when missing. Raises OSError for anything else."""
    fd = os.open(path, flags | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_nlink != 1:
        os.close(fd)
        raise OSError(errno.EPERM, "not a plain file of your own")
    os.fchmod(fd, 0o600)
    return fd


def _open_log(places: Places) -> int:
    try:
        return _open_own(places.log, os.O_WRONLY | os.O_APPEND)
    except OSError as exc:
        raise Failed("log", f"{places.log} cannot be written ({exc.strerror}): remove it, then run `{SCRIPT} start` again.") from None


def _spawn(places: Places, launch: int) -> subprocess.Popen:
    """A broker that outlives the caller and takes nothing from it but ``launch``, the descriptor that holds `launch.lock`: so
    the kernel holds the lock exactly as long as the caller launches or the broker lives, whichever of them is killed."""
    _check_limits()
    command = [str(CPG / ".venv" / "bin" / "python"), "-I", "-m", MODULE, "--system"]
    command += [str(places.applied), "--simple-key"] if os.path.lexists(places.applied) else [str(places.tracked)]
    log = _open_log(places)
    try:
        return subprocess.Popen(command, env=broker_environment(places), cwd="/", stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                pass_fds=(launch,), start_new_session=True, preexec_fn=_clean_process)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Failed("not-launched", f"the broker could not be launched ({type(exc).__name__}): see cpg/README.md for the environment.") from None
    finally:
        os.close(log)


# ------------------------------------------------------------------ the verbs


@dataclass
class Outcome:
    """What the output says. ``reply`` is the broker's own status; without one, ``hosted`` and ``open`` say what is known."""

    code: int
    state: str
    reply: "dict[str, Any] | None" = None
    reason: str = "-"
    todo: str = ""
    hosted: str = "off"
    open: str = "0"
    cut: str = "0"


class Control:
    def __init__(self, places: Places, tell: Callable[[str], None]):
        self.places, self.tell = places, tell
        self._about: "tuple[str, str, str] | None" = None

    @staticmethod
    def _open_lock(path: Path) -> int:
        try:
            return _open_own(path, os.O_RDWR)
        except OSError as exc:
            raise Failed("state-folder", f"{path} cannot be opened ({exc.strerror}): correct it, then run the command again.") from None

    @contextlib.contextmanager
    def _alone(self) -> Iterator[None]:
        """`start`, `stop` and `restart` never overlap. No child inherits the lock."""
        fd = self._open_lock(self.places.lock)
        try:
            deadline, told = time.monotonic() + LOCK_LIMIT_S, False
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if not told:
                        self.tell(f"waiting for another start, stop or restart of the broker, for at most {LOCK_LIMIT_S:.0f} s")
                        told = True
                    if time.monotonic() >= deadline:
                        raise Failed("busy", f"another start, stop or restart was not done after {LOCK_LIMIT_S:.0f} s: run the command again.") from None
                    time.sleep(POLL_S)
            yield
        finally:
            os.close(fd)

    def about(self) -> "tuple[str, str, str]":
        """The settings field, what is wrong with an unsafe file, the guard field. Looked at once."""
        if self._about is None:
            self._about = (*settings_state(self.places), guard_state(self.places))
        return self._about

    def _coming_or_going(self) -> bool:
        """Whether a broker lives, also when nobody listens on the socket: it is starting, or almost ended."""
        return _launch_held(self.places.launch_lock) or _flock_held(self.places.broker_lock)

    # -- start

    def start(self) -> Outcome:
        _own_folder(self.places)
        with self._alone():
            return self._start()

    def _start(self) -> Outcome:
        deadline = time.monotonic() + START_LIMIT_S
        child: "subprocess.Popen | None" = None
        while True:
            left = deadline - time.monotonic()
            seen = look(self.places.socket, left)
            seen.close()
            if seen.reply is not None:
                return Outcome(EXIT_OK, "started" if child is not None and child.pid == seen.pid else "already-running", seen.reply)
            if seen.other:
                raise self._other_program(seen)
            waiting = seen.listening or self._coming_or_going()
            if child is None and not waiting and (child := self._launch()) is not None:
                self.about()  # meanwhile
                continue
            if child is not None and child.poll() is not None and not waiting:
                raise self._ended(child.returncode)
            if left <= 0:
                raise self._late(seen.listening)
            time.sleep(POLL_S)

    def _launch(self) -> "subprocess.Popen | None":
        """The new broker, or None when `status` looked at the lock at this very moment."""
        first = self._open_lock(self.places.launch_lock)
        launch = fcntl.fcntl(first, fcntl.F_DUPFD_CLOEXEC, 3)  # the first three numbers are the broker's own files
        os.close(first)
        try:
            fcntl.flock(launch, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return _spawn(self.places, launch)
        except BlockingIOError:
            return None
        except Failed as exc:
            exc.none_runs = True
            raise
        finally:
            os.close(launch)

    @staticmethod
    def _other_program(seen: Seen) -> Failed:
        return Failed("other-program", f"process {seen.pid} listens on the broker's socket and is not this account's broker; it was left "
                                       f"alone. Look at it with `ps -fp {seen.pid}`.")

    def _see_log(self) -> str:
        return f"`tail -n 3 {shlex.quote(str(self.places.log))}`"

    def _bad_settings(self) -> "Failed | None":
        state, why, _guard = self.about()
        if state not in ("unsafe", "invalid"):
            return None
        what = f"is not safe to use ({why})" if state == "unsafe" else "cannot be read as a manifest"
        return Failed(f"settings-{state}", f"{self.places.applied} {what}: the owner corrects that, or runs {SETUP}.")

    def _ended(self, code: int) -> Failed:
        """The broker ended while it started."""
        if bad := self._bad_settings():
            bad.none_runs = True
            return bad
        reason = {64: "configuration", 69: "precondition"}.get(code, "ended")
        return Failed(reason, f"the broker ended while it started (exit code {code}): {self._see_log()} shows the cause.", none_runs=True)

    def _late(self, listening: bool) -> Failed:
        if listening:
            return Failed("no-answer", f"a broker runs and does not answer; it may still be stopping: run `{SCRIPT} restart`.")
        return Failed("still-starting", f"the broker did not answer within {START_LIMIT_S:.0f} s and is still starting: run `{SCRIPT} start` "
                                        f"again; {self._see_log()} shows its messages.")

    # -- stop

    def stop(self) -> Outcome:
        if not os.path.lexists(self.places.folder):
            return Outcome(EXIT_OK, "not-running")
        with self._alone():
            return self._stop()

    def _running_broker(self, deadline: float) -> "Seen | None":
        """The broker, or None when there is none. One that is only starting is waited for."""
        while True:
            left = deadline - time.monotonic()
            seen = look(self.places.socket, min(left, 3))
            if seen.process is not None:
                return seen
            if seen.other:
                raise self._other_program(seen)
            if not seen.listening and not self._coming_or_going():
                return None
            if left <= 0:
                raise Failed("no-answer", f"a broker is starting or stopping and does not answer: run `{SCRIPT} stop` again.")
            time.sleep(POLL_S)

    def _stop(self) -> Outcome:
        began = time.monotonic()
        seen = self._running_broker(began + STOP_LIMIT_S)
        if seen is None:
            return Outcome(EXIT_OK, "not-running")
        calls = "unknown" if seen.reply is None else str(seen.reply["openCalls"])
        try:
            logged = self._log_size()
            with contextlib.suppress(ProcessLookupError):
                signal.pidfd_send_signal(seen.process, signal.SIGTERM)
            ended = select.select([seen.process], [], [], max(0.0, began + STOP_LIMIT_S - time.monotonic()))[0]
        finally:
            seen.close()
        waited = time.monotonic() - began
        if not ended:
            return Outcome(EXIT_STILL_STOPPING, "still-stopping", todo=f"still stopping, {waited:.0f} s waited: run `{SCRIPT} stop` again.",
                           hosted="unknown", open=calls)
        cut = self._cut_calls(logged)
        if cut is None:  # not in our log: a broker that was started in another way
            cut = "0" if calls == "0" or waited < STOP_LIMIT_S / 2 else "unknown"
        todo = "" if cut == "0" else (f"calls cut off: {cut}. A hosted one stays \"unknown\" in the spending record: "
                                      "`python3 llm-gateway/bin/spend`.")
        return Outcome(EXIT_OK, "stopped", todo=todo, open=calls, cut=cut)

    def _log_size(self) -> int:
        try:
            return os.lstat(self.places.log).st_size
        except OSError:
            return 0

    def _cut_calls(self, since: int) -> "str | None":
        """What the broker wrote about it since that position."""
        try:
            with open(os.open(self.places.log, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC), "rb") as log:
                log.seek(since)
                found = re.findall(rb"^ccg-broker: stopping with ([0-9]+) open call", log.read(1 << 20), re.M)
        except OSError:
            return None
        return found[-1].decode() if found else None

    # -- restart

    def restart(self) -> Outcome:
        _own_folder(self.places)
        with self._alone():
            if bad := self._bad_settings():  # looked at first: the old one goes on
                bad.todo += " Nothing was stopped."
                raise bad
            try:
                old = self._stop()
            except Failed as exc:
                if exc.reason != "no-answer":
                    raise
                return Outcome(EXIT_STILL_STOPPING, "still-stopping", reason=exc.reason, hosted="unknown", open="unknown",
                               todo=f"the old one is starting or stopping and does not answer, and no new one was started: run `{SCRIPT} restart` again.")
            if old.code == EXIT_STILL_STOPPING:
                old.todo = f"the old one is still stopping and no new one was started: run `{SCRIPT} start` again."
                return old
            try:
                new = self._start()
            except Failed as exc:
                exc.cut, exc.todo = old.cut, " ".join(filter(None, (exc.todo, old.todo)))
                raise
            new.cut, new.todo = old.cut, old.todo
            return new

    # -- status

    def status(self) -> Outcome:
        """Takes no lock and makes no file."""
        seen = look(self.places.socket, ANSWER_LIMIT_S)
        seen.close()
        if seen.reply is not None:
            return Outcome(EXIT_OK, "running", seen.reply)
        if seen.other:
            raise self._other_program(seen)
        if seen.listening:
            return Outcome(EXIT_OK, "running", reason="no-answer", hosted="unknown", open="unknown",
                           todo=f"the broker does not answer; it may be stopping: run `{SCRIPT} restart`.")
        if self._coming_or_going():
            raise Failed("starting", f"a broker is starting or stopping: run `{SCRIPT} status` again.")
        raise Failed("-", f"not running: run `{SCRIPT} start`.", none_runs=True)

    # -- the output

    def _hosted_todo(self, outcome: Outcome, settings: str) -> str:
        """What is to be done about hosted use that is off."""
        reply = outcome.reply
        if reply is None or reply["hosted"]:
            return ""
        reason, detail = reply.get("reason"), codecheck.clean(str(reply.get("detail") or ""), 300)
        if reason == "not-enabled":  # the settings say the rest, unless they came after the start
            return "" if settings == "not-set-up" else f"the broker was started before the settings were applied: run `{SCRIPT} restart`."
        if reason == "audit-unwritable":
            return f"the broker cannot write its audit file and refuses every call: run `{SCRIPT} restart`."
        return detail

    def lines(self, verb: str, outcome: Outcome) -> list[str]:
        reply, settings, guard = outcome.reply, "-", "-"
        todo = [outcome.todo]
        if verb != "stop":
            settings, why, guard = self.about()
            todo.append(self._hosted_todo(outcome, settings))
            if settings == "not-set-up":
                todo.append(NOT_SET_UP)
            else:
                if settings == "not-applied":
                    todo.append(NOT_APPLIED)
                elif settings in ("unsafe", "invalid") and not outcome.reason.startswith("settings-"):
                    todo.append(self._bad_settings().todo)
                todo.append(GUARD_BAD.get(guard, ""))
        if reply is not None:
            outcome.hosted, outcome.open = "on" if reply["hosted"] else "off", str(reply["openCalls"])
            outcome.reason = "-" if reply["hosted"] else str(reply.get("reason"))
        address = urllib.parse.quote(str(self.places.socket), safe="/")
        values = {"state": outcome.state, "socket": address, "hosted": outcome.hosted, "reason": outcome.reason, "open": outcome.open,
                  "cut": outcome.cut, "settings": settings, "guard": guard}
        first = " ".join(f"{name}={re.sub('[^!-~]', '?', value) or '-'}" for name, value in values.items())
        second = codecheck.clean(" ".join(filter(None, todo)), 2000)
        return [first, second] if second else [first]


def _say(fd: int, line: str) -> None:
    with contextlib.suppress(OSError):  # nobody listens any more: the work is done all the same
        os.write(fd, f"{line}\n".encode())


def _own_checkout() -> bool:
    """Whether the installed ``ccg`` is the one beside this file: a borrowed ``.venv`` would start another checkout's broker."""
    return os.path.realpath(os.path.dirname(framing.__file__)) == os.path.dirname(os.path.realpath(__file__))


def run(verb: str, control: Control) -> Outcome:
    failed = {"stop": EXIT_STILL_STOPPING, "status": EXIT_NOT_RUNNING}.get(verb, EXIT_NOT_READY)
    try:
        if not _own_checkout():
            raise Failed("no-python", "cpg/.venv belongs to another checkout: make one here, as cpg/README.md says.")
        return getattr(control, verb)()
    except Failed as exc:
        state = {"stop": "not-stopped", "status": "not-running"}.get(verb, "not-ready")
        known = {} if exc.none_runs else {"hosted": "unknown", "open": "unknown"}
        return Outcome(failed, state, reason=exc.reason, todo=exc.todo, cut=exc.cut, **known)


def main(argv: "list[str] | None" = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in VERBS:
        _say(2, "usage: ccg-broker.sh start|stop|restart|status")
        return EXIT_USAGE
    os.umask(0o077)
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)  # while it is ignored, a failed git looks like a successful one
    control = Control(Places(), lambda text: _say(2, text))
    outcome = run(argv[0], control)
    for line in control.lines(argv[0], outcome):
        _say(1, line)
    return outcome.code


if __name__ == "__main__":
    sys.exit(main())
