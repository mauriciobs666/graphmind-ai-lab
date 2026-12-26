"""``ccg-broker``: the egress broker process (C-1001 P1-29). Spec: ``docs/plans/connected-code-graph-egress-spec3.md``
section 2.0-2.6, 3, 5.

    python -m ccg.broker.server --system <manifest.yaml> [--system ...] [--socket <path>]
        [--require-owner-protected] [--key-holder-socket <path> --holder-uid <uid> [--holder-cred <file>] | --simple-key]

Environment: ``CCG_AUDIT_DIR`` only. Exit codes: 0 clean stop, 64 usage or configuration error (incl. a malformed
credential), 69 precondition failure (lock held, live socket, directory, audit-file, owner-protection or credential-file
check, or ``--simple-key`` in an agent's session). `Broker` is the socket-free core (``handle`` maps one request message to one reply); `BrokerServer` is the
Unix-socket listener; `main` is the process. The hosted forward's start-up is ``docs/plans/connected-code-graph-egress-spec5.md`` s1;
``--simple-key`` (the owner's saved key, `ccg.broker.simplekey`) is ``docs/plans/simple-hosted-key.md`` s3.5.
"""
# The closed-environment re-exec must run before anything else is imported, so a planted module in the working
# directory or on PYTHONPATH can never be imported by the broker (section 2.0). Hence the early block, and E402 below.
import os
import pwd
import sys

STATE_REL = (".local", "state", "ccg", "broker")
_MODULE = "ccg.broker.server"


def passwd_home() -> str:
    return pwd.getpwuid(os.getuid()).pw_dir


def closed_environment(audit_dir: "str | None") -> "dict[str, str]":
    env = {"PATH": "/usr/bin:/bin", "HOME": passwd_home(), "LANG": "C.UTF-8"}
    if audit_dir is not None:
        env["CCG_AUDIT_DIR"] = audit_dir
    return env


def reexec_if_needed(argv, environ=None, *, execve=os.execve, executable=None, isolated=None) -> bool:
    """Re-execute as ``<sys.executable> -I -m ccg.broker.server ...`` under the closed environment; skipped only when
    the environment and the flags are already exactly that. Returns False when it skipped (``execve`` normally never
    returns)."""
    environ = os.environ if environ is None else environ
    executable = executable or sys.executable
    isolated = sys.flags.isolated if isolated is None else isolated
    want = closed_environment(environ.get("CCG_AUDIT_DIR"))
    if isolated and dict(environ) == want:
        return False
    execve(executable, [executable, "-I", "-m", _MODULE, *argv], want)
    return True


AGENT_START = ("--simple-key is not started directly from an agent's session; the fixed way to run the broker is "
               "`cpg/infra/ccg-broker.sh start`")


def refused_in_agent_session(argv, environ) -> bool:
    """A direct ``--simple-key`` start (argparse also takes it cut to ``--si``) from a command that an agent runs. Checked
    before the re-exec, which drops the variable. The entry point passes: it starts the broker with a closed environment."""
    return "CLAUDE_CODE_CHILD_SESSION" in environ and any(a.startswith("--si") for a in argv)


if __name__ == "__main__" and refused_in_agent_session(sys.argv[1:], os.environ):
    print(f"ccg-broker: precondition failed: {AGENT_START}", file=sys.stderr)
    sys.exit(69)
if __name__ == "__main__":
    reexec_if_needed(sys.argv[1:])


def record_code(running) -> "dict[str, bytes]":
    """``{file: marshalled code}`` of this program, whose module code is ``running``, and of each ``ccg`` module, filled as they
    are loaded: what `codecheck` compares. The two packages above this file are loaded before it, so theirs is read again."""
    import marshal
    from importlib.machinery import SourceFileLoader
    load, ran = SourceFileLoader.get_code, {__file__: marshal.dumps(running)}

    def recording(self, name):
        code = load(self, name)
        if name.split(".")[0] == "ccg":
            ran[self.path] = marshal.dumps(code)
        return code

    SourceFileLoader.get_code = recording
    for name in ("ccg", "ccg.broker"):
        sys.modules[name].__spec__.loader.get_code(name)
    return ran


_ran = record_code(sys._getframe().f_code) if __name__ == "__main__" else None

# ruff: noqa: E402
import argparse
import base64
import contextlib
import fcntl
import hashlib
import re
import signal
import socket
import stat
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from ccg import manifest as manifest_mod
from ccg.broker import addr as addr_mod
from ccg.broker import audit as audit_mod
from ccg.broker import codecheck, framing, ownerprot, policy, simplekey, structured
from ccg.broker.audit import AuditUnwritable, AuditWriter, PreconditionError
from ccg.broker.holderclient import HolderClient
from ccg.broker.runs import RunTable

EXIT_OK, EXIT_USAGE, EXIT_PRECONDITION = 0, 64, 69
READ_TIMEOUT_S = 30
SHUTDOWN_LIMIT_S = 8  # for all open calls together; `stop` waits 10 s for the process


def _default_log(msg: str) -> None:
    """A message that cannot be written (a full disk under the log, a closed terminal) is dropped: it must not cost a reply
    or an audit record."""
    with contextlib.suppress(OSError, ValueError):
        print(f"ccg-broker: {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------ the core


class Broker:
    """Run table, rule evaluation, the upstream exchange and the audit trail. No sockets: ``handle`` maps one
    decoded message to one reply, so tests drive it with injected resolver, interface reader, TLS factory and clock.
    An R7 allow never connects from here: ``hosted_exchanger`` (`ccg.broker.holderclient.HolderClient`) forwards it to the
    key holder, or (`ccg.broker.simplekey.SimpleKeyExchanger`) sends it with the owner's saved key; with none configured it
    closes ``upstream-error`` (``docs/plans/connected-code-graph-egress-spec5.md`` s3)."""

    def __init__(self, systems: dict[str, policy.LoadedSystem], audit: AuditWriter, *,
                 resolver: Callable[[str], list[str]] = addr_mod.default_resolver,
                 iface: Callable[[], addr_mod.IfaceData] = addr_mod.read_interfaces,
                 tls_factory: Callable[[], Any] = structured.make_tls_context,
                 clock: Callable[[], float] = time.monotonic,
                 exchanger: Callable[..., structured.Exchange] = structured.exchange,
                 hosted_exchanger: "Callable[..., structured.Exchange] | None" = None,
                 log: Callable[[str], None] = _default_log):
        self.systems, self.audit = systems, audit
        self.resolver, self.iface, self.tls_factory = resolver, iface, tls_factory
        self.clock, self.exchanger, self.log = clock, exchanger, log
        self.hosted_exchanger = hosted_exchanger  # R7 only: the key-holder client, the simple key's exchanger, or None
        self.runs = RunTable(clock)
        self._open_calls, self._open_lock = 0, threading.Lock()

    # -- dispatch

    def handle(self, msg: Any) -> dict:
        """The reply to one message. Raises `framing.FrameError` for a message that is not a known operation."""
        if not isinstance(msg, dict):
            raise framing.FrameError("message is not an object")
        op = msg.get("op")
        if op == "open_run":
            return self.open_run(msg)
        if op == "request":
            with self._open_call():
                return self.request(msg)
        if op == "close_run":
            self.runs.close(msg.get("token"))
            return {"ok": True}
        if op == "status":
            return self.status()
        raise framing.FrameError(f"unknown op {framing.clip(op)}")

    @contextlib.contextmanager
    def _open_call(self):
        with self._open_lock:
            self._open_calls += 1
        try:
            yield
        finally:
            with self._open_lock:
                self._open_calls -= 1

    @property
    def open_calls(self) -> int:
        """The requests being handled now, to a local or a hosted endpoint: what a stop would cut off."""
        return self._open_calls

    def status(self) -> dict:
        """Whether hosted use is on, else why not, and the open calls (simple-hosted-key.md s3.6). On is no promise that a call
        goes through: the spending record and the provider's address are checked by the call alone. It changes nothing and
        leaves no audit record. ``reason`` is ``not-enabled``, ``audit-unwritable`` or a `simplekey.REASONS` name."""
        reason = detail = None
        if self.audit.latched:
            reason, detail = "audit-unwritable", "the broker's audit writer is latched; restart it"
        elif self.hosted_exchanger is None:
            reason, detail = "not-enabled", "the broker was started without hosted use"
        elif isinstance(self.hosted_exchanger, simplekey.SimpleKeyExchanger):
            reason, detail = self.hosted_exchanger.state()
        return {"ok": True, "hosted": reason is None, "reason": reason, "detail": detail, "openCalls": self.open_calls}

    @staticmethod
    def _err(code: str, message: str = "") -> dict:
        return {"ok": False, "error": code, "message": message}

    # -- open_run (section 2.1)

    def open_run(self, msg: dict) -> dict:
        if self.audit.latched:
            return self._err("audit-unwritable", "the broker's audit writer is latched; restart it")
        kind, sid, cbs, override = msg.get("runKind"), msg.get("systemId"), msg.get("codebases"), msg.get("override")
        system = self.systems.get(sid) if isinstance(sid, str) else None
        problem = None
        if kind not in policy.RUN_KINDS:
            problem = "runKind"
        elif system is None:
            problem = "systemId"
        elif override not in (None, "local", "hosted"):
            problem = "override"
        elif kind == "vulndb":
            if cbs != []:
                problem = "codebases (a vulndb run has none)"
        elif cbs == "*":
            cbs = list(system.modes)
        elif (not isinstance(cbs, list) or not cbs or not all(isinstance(c, str) for c in cbs)
              or len(set(cbs)) != len(cbs) or not set(cbs) <= set(system.modes)):
            problem = "codebases"
        if problem:
            self.log(f"open-run-invalid: {problem}")
            return self._err("open-run-invalid", problem)
        rows, refused, local_only = policy.resolve_modes(system, cbs, override)
        run_id = self.runs.new_run_id()
        rec = self.audit.record(
            "policy", runId=run_id, runKind=kind, systemId=system.system, codebases=list(cbs), override=override,
            modes=rows, overrideRefused=refused, systemLocalOnly=local_only, allowListDigest=system.digest,
            auditDir=str(self.audit.audit_dir))
        try:
            self.audit.append(rec)
        except AuditUnwritable as exc:
            return self._err("audit-unwritable", str(exc))
        effective = {r["repoId"]: r["effective"] for r in rows}
        token, run = self.runs.create(run_id, kind, system.system, cbs, effective, local_only)
        return {"ok": True, "grant": {"runId": run_id, "token": token, "effective": effective,
                                      "systemLocalOnly": local_only, "auditId": rec["auditId"]}}

    # -- request (section 2.2, 2.3, 3.3, 3.4)

    def request(self, msg: dict) -> dict:
        if self.audit.latched:
            return self._err("audit-unwritable", "the broker's audit writer is latched; restart it")
        run = self.runs.lookup(msg.get("token"))
        system = self.systems[run.system_id] if run else next(iter(self.systems.values()))
        repo_count = len(system.modes) if run else max(len(s.modes) for s in self.systems.values())
        clean, rejected = policy.sanitize(msg.get("request"), repo_count)
        body = msg.get("body")
        try:
            body_bytes = structured.serialize_body(body) if body is not None else None
        except (UnicodeEncodeError, ValueError):  # a body the frame parser would have refused: no record
            raise framing.FrameError("body is not serializable as UTF-8 JSON") from None
        verdict = policy.evaluate(system, run, clean, body, body_bytes)
        validated = None
        if verdict.decision == "allow" and verdict.section != "hosted":  # R7 is the holder's to resolve (spec5 s3)
            try:
                validated = addr_mod.validate(system.egress, verdict.section, verdict.entry,
                                              resolver=self.resolver, iface=self.iface)
            except addr_mod.AddressDenied as exc:
                verdict = policy.Verdict("R0-INVALID", "deny", exc.reason, verdict.mode)
        allow = verdict.decision == "allow"
        fields = structured.payload_fields(body, clean["payloadClass"]) if allow and body is not None else (
            [] if allow else None)
        if fields and any(len(f) > structured.MAX_FIELD_CHARS for f in fields):
            # a body key that does not fit the record's field: null, with the digest of the list (section 5.1)
            rejected = {**rejected, "payloadFields": policy._digest(fields)}
            fields = None
        dec = self.audit.record(
            "decision", runId=run.run_id if run else None, component=clean["component"], purpose=clean["purpose"],
            payloadClass=clean["payloadClass"], target={"method": clean["method"], "path": clean["path"]},
            endpoint=clean["endpoint"], codebases=clean["codebases"], rejected=rejected,
            resolvedAddr=validated.addr if validated else None, privateAddress=bool(validated and validated.private),
            requestMode=verdict.mode, decision=verdict.decision, rule=verdict.rule, reason=verdict.reason,
            transport="structured",
            payloadFields=fields,
            bytes=len(body_bytes) if body_bytes is not None else 0,
            bodySha256=hashlib.sha256(body_bytes).hexdigest() if body_bytes is not None else None)
        try:
            self.audit.append(dec)  # durable before any upstream byte
        except AuditUnwritable as exc:
            return self._err("audit-unwritable", str(exc))
        decision = {"decision": verdict.decision, "rule": verdict.rule, "reason": verdict.reason,
                    "auditId": dec["auditId"]}
        if not allow:
            return {"ok": True, "decision": decision, "response": None}
        return self._upstream(run, clean, verdict, validated, body_bytes, decision)

    def _upstream(self, run, clean, verdict, validated, body_bytes, decision) -> dict:
        parts = urlsplit(verdict.entry["endpoint"])
        path = next(p for p in verdict.entry["paths"] if p == clean["path"])  # the entry's string, never the caller's
        t0 = self.clock()
        try:  # an allow is durable: whatever fails from here on still ends in a `close` record (section 5.2)
            if verdict.rule == "R7-HOSTED-SERVICE":  # the hosted exchanger's: it resolves the address itself (spec5 s3)
                if self.hosted_exchanger is None:
                    ex = structured.Exchange("upstream-error", None, None, None, 0, 0)
                else:
                    ex = self.hosted_exchanger(verdict.entry["endpoint"], clean["method"], path, body_bytes,
                                               clean["gatewayRunId"])
            else:
                ctx = self.tls_factory() if parts.scheme == "https" else None
                ex = self.exchanger(parts.scheme, parts.hostname, parts.port, validated.addr, clean["method"], path,
                                    body_bytes, tls_context=ctx)
        except Exception as exc:
            self.log(f"upstream setup failed: {type(exc).__name__}")
            ex = structured.Exchange("upstream-error", None, None, None, 0, 0)
        close = self.audit.record(
            "close", decisionAuditId=decision["auditId"], runId=run.run_id, bytesOut=ex.bytes_out,
            bytesIn=ex.bytes_in, httpStatus=ex.status, durationMs=int((self.clock() - t0) * 1000),
            closeReason=ex.close_reason)
        try:
            self.audit.append(close)
        except AuditUnwritable:
            pass  # the writer is latched: the response still returns (section 2.5), later calls are refused
        response = None
        if ex.close_reason == "completed":
            response = {"status": ex.status, "contentType": ex.content_type,
                        "bodyB64": base64.b64encode(ex.body).decode("ascii")}
        return {"ok": True, "decision": decision, "response": response, "closeReason": ex.close_reason}


# ------------------------------------------------------------------ the listener


def so_peercred_uid(conn: socket.socket) -> int:
    _pid, uid, _gid = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
    return uid


_NONE = object()  # not None, which a message may be


class BrokerServer:
    """One Unix-domain stream socket and nothing else; one request and one reply per connection."""

    def __init__(self, broker: Broker, sock_path: Path, *, peer_uid: Callable[[socket.socket], int] = so_peercred_uid,
                 log: Callable[[str], None] = _default_log):
        self.broker, self.sock_path, self.peer_uid, self.log = broker, Path(sock_path), peer_uid, log
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._unasked: set[socket.socket] = set()  # the connections whose question is not here yet
        self.sock = self._bind()

    def _bind(self) -> socket.socket:
        p = str(self.sock_path)
        if os.path.lexists(p):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(p)
            except OSError:
                if not stat.S_ISSOCK(os.lstat(p).st_mode):
                    raise PreconditionError(f"{p} exists and is not a socket") from None
                os.unlink(p)  # nothing answered: a leftover file
            else:
                raise PreconditionError(f"a broker is already listening on {p}")
            finally:
                probe.close()
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            s.bind(p)
        finally:
            os.umask(old)
        s.listen(16)
        s.settimeout(0.2)
        return s

    def serve_forever(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._unasked.add(conn)
            t = threading.Thread(target=self._serve_one, args=(conn,), daemon=True)
            t.start()
            self._threads = [x for x in self._threads if x.is_alive()] + [t]

    def _serve_one(self, conn: socket.socket) -> None:
        with conn:
            try:
                try:
                    msg = self._question(conn)
                finally:
                    self._unasked.discard(conn)
                if msg is _NONE:
                    return
                try:
                    reply = self.broker.handle(msg)
                except framing.FrameError as exc:
                    self.log(f"malformed message: {str(exc)[:160]}")
                    return
                except Exception as exc:  # a handler defect: visible in the log, the connection closes, no reply
                    self.log(f"handler failed: {type(exc).__name__}")
                    return
                conn.settimeout(None)
                try:
                    conn.sendall(framing.encode(reply, framing.max_reply_frame()))
                except framing.FrameError as exc:
                    self.log(f"reply too large: {exc}")
            except Exception as exc:  # never let a connection thread die silently
                self.log(f"connection error: {type(exc).__name__}")

    def _question(self, conn: socket.socket) -> Any:
        """The message, or `_NONE` when there is none to answer."""
        if self.peer_uid(conn) != os.getuid():
            self.log("closed a connection from another uid")  # no reply, no record
            return _NONE
        conn.settimeout(READ_TIMEOUT_S)
        try:
            return framing.read_frame(conn.recv, framing.max_request_frame())
        except EOFError:
            return _NONE
        except (framing.FrameError, OSError) as exc:
            self.log(f"malformed frame: {str(exc)[:160]}")
            return _NONE

    def shutdown(self) -> None:
        """Stop, after at most `SHUTDOWN_LIMIT_S` for all open calls together. A call that is still open is cut off when the
        process ends; a hosted one stays unknown in the spending record. A connection that has asked nothing is not waited for:
        its input ends now, and a question that is already here as a whole is still answered."""
        self._stop.set()
        for conn in list(self._unasked):
            with contextlib.suppress(OSError):  # it ended meanwhile
                conn.shutdown(socket.SHUT_RD)
        deadline = time.monotonic() + SHUTDOWN_LIMIT_S
        for t in self._threads:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        if cut := self.broker.open_calls:
            self.log(f"stopping with {cut} open call(s) cut off")
        try:
            self.sock.close()
        finally:
            try:
                os.unlink(self.sock_path)
            except OSError:
                pass


# ------------------------------------------------------------------ the process


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse's own exit code is 2
        raise SystemExit(self._usage_error(message))

    @staticmethod
    def _usage_error(message: str) -> int:
        print(f"ccg-broker: usage error: {message}", file=sys.stderr)
        return EXIT_USAGE


class UsageError(Exception):
    """A start-up argument or credential content error: the broker exits 64."""


def _check_hosted_entries(egress, iface: Callable[[], addr_mod.IfaceData]) -> list[str]:
    """Resolution-free static check of ``egress.hosted[]`` (spec5 s1): https, and an IP-literal host not forbidden by
    ``addr._forbidden`` with ``private_ok`` false (``privateAddress`` has no effect on R7, the holder's ``allow_private``
    governs). A name host passes: only the holder can resolve it. One message per violation."""
    bad, data, local_addrs = [], None, None
    for e in egress["hosted"]:
        parts = urlsplit(e["endpoint"])
        if parts.scheme != "https":
            bad.append(f"hosted endpoint {e['endpoint']} ({e['id']}) must be https")
            continue
        ip = addr_mod._literal(parts.hostname or "")
        if ip is None:
            continue
        if data is None:  # the interface data is read only for a hosted IP literal
            data = iface()
            local_addrs = {a for a in (addr_mod._literal(urlsplit(le["endpoint"]).hostname or "")
                                       for le in egress["local"]) if a is not None}
        if addr_mod._forbidden(ip, data, local_addrs, False):
            bad.append(f"hosted endpoint {e['endpoint']} ({e['id']}) is a forbidden address literal")
    return bad


def load_systems(paths: list[str], iface: Callable[[], addr_mod.IfaceData], *, require_owner_protected: bool = False,
                 trusted_uids: "frozenset[int]" = frozenset({0}), check_hosted_entries: bool = True,
                 ) -> dict[str, policy.LoadedSystem]:
    """Each manifest through the manifest checks (S1-S5), then S6 and, unless ``check_hosted_entries`` is False (a
    Python keyword seam for loopback-hosted test fixtures; no option or variable reaches it), the static hosted-entry
    check. With ``require_owner_protected`` the manifest is read once through `ownerprot` and parsed from those verified
    bytes; a failure there is `PreconditionError` (exit 69). `manifest_mod.ManifestError` names the file."""
    systems: dict[str, policy.LoadedSystem] = {}
    for p in paths:
        try:
            if require_owner_protected:
                m = manifest_mod.load_manifest_text(ownerprot.require_owner_file(p, trusted_uids).decode("utf-8"))
            else:
                m = manifest_mod.load_manifest(p)
            bad = addr_mod.check_local_entries(m.egress, iface)
            if check_hosted_entries:
                bad += _check_hosted_entries(m.egress, iface)
            if bad:
                raise manifest_mod.ManifestError("; ".join(bad))
            ls = policy.LoadedSystem.from_manifest(m)
        except addr_mod.IfaceUnavailable as exc:
            raise manifest_mod.ManifestError(f"{p}: the checks need the interface data: {exc}") from None
        except (manifest_mod.ManifestError, OSError) as exc:
            raise manifest_mod.ManifestError(f"{p}: {exc}") from None
        except UnicodeDecodeError:  # on both paths: the bytes of a manifest are UTF-8 or it is a configuration error
            raise manifest_mod.ManifestError(f"{p}: manifest is not valid UTF-8") from None
        if ls.system in systems:
            raise manifest_mod.ManifestError(f"{p}: system {ls.system!r} is loaded twice")
        systems[ls.system] = ls
    return systems


_HEX64 = re.compile(r"[0-9a-fA-F]{64}")


def default_holder_cred() -> str:
    return str(Path(passwd_home()) / ".config" / "llmgateway" / "callers" / "broker.cred")


def read_credential(path: str) -> bytes:
    """The broker's holder credential (spec5 s1): read here, once, by `main`, never again. Opened ``O_NOFOLLOW``, a
    regular file owned by this uid, ``mode & 0o077 == 0``, one link (else `PreconditionError`, exit 69); content is the
    hex of exactly 32 bytes (else `UsageError`, exit 64). No message carries any byte of the content."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise PreconditionError(f"{path}: cannot open the holder credential: {exc.strerror}") from None
    try:
        st = os.fstat(fd)
        for ok, why in ((stat.S_ISREG(st.st_mode), "is not a regular file"),
                        (st.st_uid == os.getuid(), "is not owned by the broker's uid"),
                        (not st.st_mode & 0o077, "is accessible to group or other (mode must be 0600)"),
                        (st.st_nlink == 1, "has more than one link")):
            if not ok:
                raise PreconditionError(f"{path}: the holder credential {why}")
        raw = os.read(fd, 4097)
    except OSError as exc:
        raise PreconditionError(f"{path}: cannot read the holder credential: {exc.strerror}") from None
    finally:
        os.close(fd)
    try:
        text = raw.decode("ascii").strip() if len(raw) <= 4096 else ""
    except UnicodeDecodeError:
        text = ""
    if not _HEX64.fullmatch(text):
        raise UsageError(f"{path}: the holder credential must be the hex of exactly 32 bytes")
    return bytes.fromhex(text)


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = _Parser(prog="ccg-broker", description=__doc__.split("\n\n")[0])
    ap.add_argument("--system", action="append", required=True, metavar="MANIFEST")
    ap.add_argument("--socket", metavar="PATH")
    ap.add_argument("--key-holder-socket", metavar="PATH")
    ap.add_argument("--holder-uid", type=int, metavar="UID")
    ap.add_argument("--holder-cred", metavar="FILE")
    ap.add_argument("--simple-key", action="store_true")
    ap.add_argument("--require-owner-protected", action="store_true")
    args = ap.parse_args(argv)
    if args.simple_key and args.key_holder_socket is not None:
        ap.error("--simple-key and --key-holder-socket exclude each other")
    if args.key_holder_socket is None:
        for given, name in ((args.holder_uid is not None, "--holder-uid"), (args.holder_cred is not None, "--holder-cred")):
            if given:
                ap.error(f"{name} is valid only with --key-holder-socket")
    else:
        if args.holder_uid is None:
            ap.error("--key-holder-socket needs --holder-uid")
        if not args.require_owner_protected:
            ap.error("--key-holder-socket needs --require-owner-protected")
        if args.holder_uid < 0 or args.holder_uid == os.getuid():
            ap.error("--holder-uid must be a uid other than the broker's own")
    return args


def uncommitted_code() -> "str | None":
    """Why hosted use is paused because of the state of the broker's own code, or None (simple-hosted-key.md s3.6). It runs
    after every module of the broker is loaded, and nothing of ``ccg`` is loaded later, so what was compared is what runs.
    That stays the same, so it is compared once; asked again, only the files are looked at."""
    global _ran
    ran, _ran = _ran, None
    return codecheck.pause_cause(loaded=codecheck.loaded_files(), ran=ran, log=_default_log)


def _simple_key_exchanger(systems: dict[str, policy.LoadedSystem], options: "Mapping[str, Any] | None",
                          code_check: "Callable[[], str | None]") -> simplekey.SimpleKeyExchanger:
    """Paused or not is decided here, once: with a cause now, only a new start ends the pause. The check that is asked again
    then gives the text that is right at that moment."""
    local = [e for s in systems.values() for e in s.egress["local"]]
    paused = None if code_check() is None else (lambda: code_check() or codecheck.CLEAN_AGAIN)
    return simplekey.SimpleKeyExchanger(local, paused=paused, log=_default_log, **(options or {}))


def main(argv: list[str] | None = None, *, trusted_uids: "frozenset[int]" = frozenset({0}),
         check_hosted_entries: bool = True, simple_key: "Mapping[str, Any] | None" = None,
         code_check: "Callable[[], str | None]" = uncommitted_code) -> int:
    """``trusted_uids``, ``check_hosted_entries``, ``simple_key`` (`simplekey.SimpleKeyExchanger`'s arguments for tests) and
    ``code_check`` are Python keyword seams for tests: no option or environment variable reaches any of them, and the process
    entry point always runs with the defaults. With ``--simple-key`` the manifests must be owner-protected, and the
    account's own files count as such."""
    argv = sys.argv[1:] if argv is None else argv
    try:
        args = _parse(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE
    hosted, owner_protected = None, args.require_owner_protected
    try:
        if args.simple_key:
            if simplekey.AGENT_SESSION in os.environ:
                raise PreconditionError(AGENT_START)
            simplekey.harden()
            owner_protected, trusted_uids = True, trusted_uids | {os.getuid()}
        if args.key_holder_socket is not None:  # once, here: `reexec_if_needed` ran in the `__main__` guard before `main`
            secret = read_credential(args.holder_cred or default_holder_cred())
            hosted = HolderClient(args.key_holder_socket, args.holder_uid, secret)
            del secret
        systems = load_systems(args.system, addr_mod.read_interfaces, require_owner_protected=owner_protected,
                               trusted_uids=trusted_uids, check_hosted_entries=check_hosted_entries)
        if args.simple_key:
            hosted = _simple_key_exchanger(systems, simple_key, code_check)
    except UsageError as exc:
        print(f"ccg-broker: usage error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except manifest_mod.ManifestError as exc:
        print(f"ccg-broker: configuration error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except PreconditionError as exc:
        print(f"ccg-broker: precondition failed: {exc}", file=sys.stderr)
        return EXIT_PRECONDITION
    lock_fd = -1
    try:
        bdir = Path(args.socket).parent if args.socket else Path(passwd_home()).joinpath(*STATE_REL)
        sock_path = Path(args.socket) if args.socket else bdir / "broker.sock"
        audit_mod.require_dir(bdir, exact_mode=0o700, create=True, check_ancestors=True)  # strict: no sticky exemption
        try:
            lock_fd = os.open(bdir / "broker.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        except OSError as exc:
            raise PreconditionError(f"{bdir / 'broker.lock'}: {exc.strerror}") from None
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise PreconditionError(f"another broker holds {bdir / 'broker.lock'}") from None
        audit = AuditWriter(os.environ.get("CCG_AUDIT_DIR") or audit_mod.DEFAULT_AUDIT_DIR, log=_default_log)
        server = BrokerServer(Broker(systems, audit, hosted_exchanger=hosted), sock_path)
    except PreconditionError as exc:
        print(f"ccg-broker: precondition failed: {exc}", file=sys.stderr)
        return EXIT_PRECONDITION
    signal.signal(signal.SIGTERM, lambda *_: server._stop.set())
    signal.signal(signal.SIGINT, lambda *_: server._stop.set())
    _default_log(f"listening on {sock_path}; audit {audit.audit_dir}")
    try:
        server.serve_forever()
    finally:
        server.shutdown()
        audit.close()
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
