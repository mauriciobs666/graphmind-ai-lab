"""Ending the servers, the dashboard, a ccg rebuild and ccg's database (plan 3.5, steps 6 and 7).

Each one is looked at again first. A process is signalled, or its unit stopped, only when what the
kernel or systemd says of it proves where it belongs: its command line and environment are signs that
a program chooses for itself.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from devenv import broker, ccg, identity, launch, lock, tools, units
from devenv.clock import Clock
from devenv.config import CCG, DASHBOARD, Config
from devenv.services import Starter
from devenv.sessions import ancestors
from devenv.text import quoted

KILLED_WAIT_S = 10   # after SIGKILL


@dataclass
class Ended:
    """What became of one service or rebuild. `texts` are for the owner, to follow its name."""

    title: str
    was_there: bool = False
    texts: list[str] = field(default_factory=list)
    left: str = ""           # why it, or something that becomes it, still runs
    unwritable: str = ""     # a file that this end could not write
    failed: bool = True      # whether what is left means that `stop` has not done all

    @property
    def stopped(self) -> bool:
        return self.was_there and not self.left


# The servers and the dashboard

class Server:
    """`listed`: what the list found, before the question and the wait."""

    def __init__(self, cfg: Config, starter: Starter, name: str, title: str, listed: identity.Finding):
        self.cfg, self.starter, self.name, self.listed = cfg, starter, name, listed
        self.unit = cfg.unit(name)
        self.result = Ended(title)

    def end(self) -> Ended:
        state = self._state()
        if state is units.SILENT:
            self.result.left = "systemd does not answer, so it was left as it is"
            self.result.was_there = self.listed.kind == identity.OURS
            return self.result
        if state.alive:
            left = not_this_checkouts(self.cfg, self.unit, state, self.starter.look(self.name))
            self.result.left = f"{left}was left alone" if left else ""
            if not self.result.left:
                end_unit(self.cfg, self.starter.env, self.unit, state, self.result)
            if self.result.left:
                return self.result
        limit = Clock(self.cfg.stop_wait_s + KILLED_WAIT_S)
        while True:
            found = self.starter.look(self.name)
            if found.kind != identity.OURS:
                break
            if self._not_ours_to_end(found.process):
                return self.result
            self.result.was_there = True
            if not limit.left():
                self.result.left = f"process {found.process.pid} has not ended"
                return self.result
            self._signal(found.process)
        if found.what:
            self.result.texts.append(f"{found.what}: left alone")
        self.result.left = started_by_hand(self.cfg, self.name) or orphan(self.cfg, self.name)
        return self.result

    def _state(self) -> units.State:
        return units.state(self.cfg, self.starter.env, self.unit)

    def _not_ours_to_end(self, p: identity.Process) -> bool:
        """Its unit, if it had one, has ended by now."""
        within = units.unit_of(p.pid)
        if within.startswith(self.cfg.unit_prefix):
            self.result.left = f"process {p.pid} runs in the unit {within}, which is not its own, and was left alone"
        elif p != self.listed.process:
            self.result.left = f"process {p.pid} came up by hand after the list was made, and was left alone"
        return bool(self.result.left)

    def _signal(self, p: identity.Process) -> None:
        """With --reload or several workers it has children that listen too, and one may outlive it. A
        child's command line shows nothing, so it is known by the port and its parent, before both go."""
        children = [c for c in self._on_port() if c != p.pid and p.pid in ancestors(c)]
        end_process(self.cfg, p.pid, lambda: identity.process(p.pid) == p, self.result,
                    [(c, lambda c=c: c in self._on_port() and p.pid in ancestors(c)) for c in children])

    def _on_port(self) -> set[int]:
        bind = self.cfg.dashboard_bind if self.name == DASHBOARD else "127.0.0.1"
        return {pid for ln in identity.listeners(self.cfg.port(self.name), bind) for pid in ln.pids}


def not_this_checkouts(cfg: Config, unit: str, state: units.State, found: identity.Finding) -> str:
    """Why the unit with our name does not hold our service, to go before "is left alone", or ""."""
    foreign = found.kind != identity.OURS and found.process and units.holds(state, unit, found.process.pid)
    return units.elsewhere(cfg, state) or (f"{found.what} in its unit, and " if foreign else "")


def started_by_hand(cfg: Config, name: str) -> str:
    """A start script or a server on its way up outside our units, or ""."""
    found = identity.coming_up_by_hand(cfg, name)
    if found:
        return f"{found} is starting it by hand, and was left alone"
    if lock.is_held(cfg.fallback_lock_file(name)):
        return "it is still starting, outside a unit, and was left alone"
    return ""


def orphan(cfg: Config, name: str) -> str:
    """The child of a server with --reload or several workers goes on answering when its parent is killed.
    Only its program shows where it belongs, which is too little to signal it. Or ""."""
    p = identity.orphan(cfg, name)
    return f"{p} holds its port and runs from its folder, and was left alone" if p else ""


Still = Callable[[], bool]


def end_process(cfg: Config, pid: int, still_it: Still, result: Ended,
                children: Sequence[tuple[int, Still]] = ()) -> None:
    """SIGTERM and, after the limit, SIGKILL; then the same for those of `children` that are left. A
    number could be another process's by now: the handle is taken first and `still_it` asked after that."""
    with contextlib.ExitStack() as handles:
        held = []
        for each, still in ((pid, still_it), *children):
            with contextlib.suppress(ProcessLookupError):
                handle = handles.enter_context(tools.Handle(each))
                if still():
                    held.append(handle)
                elif each == pid:
                    return
        for handle in held:
            if handle.ended(0 if handle.pid == pid else 1):  # a child ends with its parent, a little later
                continue
            handle.send(signal.SIGTERM)
            if handle.ended(cfg.stop_wait_s):
                continue
            handle.send(signal.SIGKILL)
            if handle.ended(KILLED_WAIT_S):
                result.texts.append(f"ended by force: it had not ended {cfg.stop_wait_s:.0f} s after it was told to")


def end_unit(cfg: Config, env: Mapping[str, str], unit: str, before: units.State, result: Ended) -> None:
    """How it ended is read from its own record: `systemctl stop` says 0 after a forced end too."""
    began = time.time()
    result.was_there = True
    try:
        subprocess.run([cfg.systemctl, "--user", "stop", f"{unit}.service"], env=units.manager_environment(env),
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=cfg.unit_stop_wait_s)
    except (OSError, subprocess.TimeoutExpired):
        pass  # what counts is the unit's state
    state = units.state(cfg, env, unit)
    if state.alive or state is units.SILENT:
        result.left = "it has not ended" if state.alive else "systemd does not answer, so it may still run"
        return
    ends = [e for e in units.read_ends(cfg.ends_file(unit)) if e.at >= began]
    if ends:
        how = _how(ends[-1])
    else:
        how = "it ended, not known how" if before.main_pid else ""
    if how:
        result.texts.append(how)


def _how(end: units.End) -> str:
    """Systemd's result before the signal: an end for lack of memory is `oom-kill` with status TERM."""
    if end.result == "success":
        return ""
    if end.result == "timeout":
        return "ended by force: it had not ended in time"
    return f"it did not end cleanly: {end.result or 'no result'} ({end.code or 'nothing ran'} {end.status})".rstrip()


# The broker, by its own verb and never by force

def end_broker(cfg: Config, environ: Mapping[str, str], listed: broker.Look | None, title: str) -> Ended:
    """`listed`: as the list found it; None: that look failed. What it cut off is in its answer. It
    is stopped only when the answer says so and no process of it is left. Its command stops any broker of
    this user, so whose it is is asked again just before that."""
    result, address = Ended(title), listed.reply.address if listed and listed.reply else None
    where = broker.elsewhere(broker.brokers(cfg, address)[1])
    now = broker.Look(broker.ELSEWHERE, where) if where else broker.look(cfg, environ, cfg.command_limit_s)
    address = now.reply.address if now.reply and now.reply.address else address
    ours, others = broker.brokers(cfg, address)
    if now.kind == broker.ELSEWHERE or others:
        result.was_there, result.left = True, f"{broker.elsewhere(others) or now.what}was left alone"
        return result
    if not os.path.isfile(cfg.broker_entry):
        result.was_there = bool(ours)
        if ours:
            result.left = f"its entry point is missing, and process {ours[0].pid} still runs"
        else:
            result.texts.append("its entry point is not there")
        return result
    if trouble := broker.not_known_whose(cfg, address, now, ours):
        result.was_there, result.left = True, f"{trouble}, so it was left alone"
        return result
    try:
        reply = broker.ask(cfg, environ, "stop", cfg.broker_call_wait_s)
    except (tools.NoAnswer, launch.TooSlow) as exc:
        result.was_there, result.left = True, f"{exc}, so it may still run"
        return result
    result.was_there = reply.state != "not-running"
    ours, _ = broker.brokers(cfg, reply.address or address)
    if reply.code:
        result.left = ("it is still stopping" if reply.state == "still-stopping" else
                       f"its stop says {quoted(reply.reason)}")
    elif ours:
        result.was_there, result.left = True, f"process {ours[0].pid} still runs"
    elif reply.cut.isdigit() and int(reply.cut):
        n = int(reply.cut)
        result.texts.append(f"{n} open call{' was' if n == 1 else 's were'} cut off")
    elif reply.cut != "0":
        result.texts.append("whether open calls were cut off is not known")
    result.texts += broker.advice(reply)
    return result


# ccg: its rebuilds, then its database

def end_rebuild(cfg: Config, env: Mapping[str, str], system: str, session: Callable[[int], str]) -> Ended:
    """`session`: the project of the agent session that a process belongs to, or ""."""
    result = Ended(f"Rebuild of ccg's graph of {system}")
    unit = cfg.unit(ccg.service(system))
    state = units.state(cfg, env, unit)
    if _is_elsewhere(cfg, state, result):
        return result
    for pid in lock.holders(cfg.ccg_lock_file(system)):
        result.was_there = True
        if is_refresh(cfg, pid):
            _end_refresh(cfg, pid, lambda pid=pid: pid in lock.holders(cfg.ccg_lock_file(system)), result)
            continue
        project = session(pid)
        whose = f"the agent session of {quoted(project)}" if project else "an agent session or another program"
        result.failed = False
        result.left = (f"it runs in {whose} (process {pid}) and was left alone. It is lost with the graph; "
                       "closing that session frees its memory")
    state = units.state(cfg, env, unit)  # the first answer can have been missing, or be out of date
    if _is_elsewhere(cfg, state, result):
        return result
    if state.alive:
        end_unit(cfg, env, unit, state, result)
    elif state is units.SILENT and cfg.launched_file(unit).exists():
        result.failed, result.left = True, "systemd does not answer, so it may still run in its unit"
    if result.stopped:
        result.texts.append("ended before it had finished")
    return result


def _is_elsewhere(cfg: Config, state: units.State, result: Ended) -> bool:
    where = units.elsewhere(cfg, state)
    if where:
        result.was_there = result.failed = True
        result.left = f"{where}was left alone; it is lost with the graph"
    return bool(where)


def rebuilt_systems(cfg: Config, known: Sequence[str] | None) -> list[str]:
    """All that can have a rebuild; `known`: those that ccg names, None when it cannot say."""
    return list(dict.fromkeys([*(known or ()), *ccg.ever_rebuilt(cfg)]))


def end_other_rebuilds(cfg: Config) -> list[Ended]:
    """Those that no lock file and no launch tells of: the processes themselves are looked at."""
    results = []
    for p in identity.processes():
        if is_refresh(cfg, p.pid):
            results.append(Ended(f"Another rebuild of ccg's graph (process {p.pid})", True))
            _end_refresh(cfg, p.pid, lambda: True, results[-1])
    return results


def _end_refresh(cfg: Config, pid: int, still_it: Still, result: Ended) -> None:
    """With all that it has started: they would go on with a graph that is gone."""
    begun = [p.pid for p in identity.processes() if pid in ancestors(p.pid)]
    end_process(cfg, pid, lambda: is_refresh(cfg, pid) and still_it(), result,
                [(c, lambda c=c: pid in ancestors(c)) for c in begun])
    if identity.process(pid) and is_refresh(cfg, pid):
        result.left = f"process {pid} has not ended"


def is_refresh(cfg: Config, pid: int) -> bool:
    """This repository's own refresh command. In a unit, it has to be in the unit of a rebuild."""
    p = identity.process(pid)
    if not p or p.uid != os.getuid() or not p.argv or not identity._runs_from(Path(cfg.repo, "cpg/.venv"), p):
        return False
    module = any(p.argv[i:i + 2] == ("-m", "clients.cli.main") for i in range(1, len(p.argv)))
    within = units.unit_of(pid)
    return module and "refresh" in p.argv and (
        not within.startswith(cfg.unit_prefix) or within.startswith(cfg.unit(ccg.service(""))))


def end_ccg(cfg: Config, environ: Mapping[str, str], find, listed: identity.Finding, title: str) -> Ended:
    result, found = Ended(title), find(CCG)
    if found.kind != identity.OURS:
        if found.kind == identity.UNKNOWN:
            result.left = f"it cannot be told whether it runs: {found.what}"
        elif identity.left_running(cfg, found):
            result.was_there, result.left = True, f"{found.what}, and was left as it is"
        elif found.what:
            result.texts.append(f"{found.what}: left alone")
        return result
    result.was_there = True
    if listed.kind != identity.OURS or found.container.id != listed.container.id:
        result.left = ("the list could not tell which container it was" if listed.kind == identity.UNKNOWN
                       else "another container has taken its place since the list") + "; it was left alone"
        return result
    what = launch.ccg_down(cfg, environ)
    try:
        launch.open_log(what.log, f"stop ends {CCG}")
    except OSError as exc:  # a full disk is no reason to leave everything running
        result.unwritable = f"its log {what.log} cannot be written: {exc.strerror}"
        result.texts.append(result.unwritable)
    failed = ""
    try:
        done = launch.as_child(what, cfg.unit_stop_wait_s, log=not result.unwritable)
        if done.returncode:
            failed = f"its script failed (exit status {done.returncode}); its log: {what.log}"
    except launch.TooSlow as exc:
        failed = str(exc)
    except OSError as exc:
        failed = f"{exc.strerror}: {exc.filename}"
    now = find(CCG)
    if now.kind in (identity.OURS, identity.UNKNOWN):
        result.left = failed or "it still runs"
    return result
