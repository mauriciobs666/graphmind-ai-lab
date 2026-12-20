"""Plan 5.2, FR-8 suite (AC-5): the hosted key never leaves the holder, and every holder refusal reaches ccg with its class.

Two assemblies, both with the real key holder and a fake key `sk-ant-FAKE-...` that is planted in the holder's key file only:

* `Procs`: the holder, the service and the broker as three real subprocesses, an HTTPS logging stand-in as the provider; hosted
  calls go once through the service and once through ccg's Gateway -> `BrokerTransport` -> broker. Items 1-3 (the whole-tree search).
* `HolderStack` (`gateway_suite_helpers`): the holder in this process behind a real broker and real `HolderClient`, so each
  refusal of the section 3.3 table can be provoked by configuration and read as the Gateway reports it. Items 4, 6, 8.

Items 5, 7, 9, 9b and 10 are executed at their own seam in `llm-gateway/tests` (`test_holder_core`, `test_holder_process`,
`test_holder_validation`, `test_deployment`, `test_install_sh`, `test_hosted_seams`); the tier-2 probe needs a real install.
Numbers in the test names follow docs/plans/llm-gateway.md section 5.2 (FR-8 items 1-10)."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

import gateway_suite_helpers as H
import holder_harness
import service_harness
from broker_helpers import hosted_egress, write_manifest
from ccg.broker.client import BrokerClient
from ccg.broker.holderclient import HolderClient
from ccg.gateway.brokertransport import BrokerTransport
from ccg.gateway.manifestmarkers import ManifestMarkers
from gateway_suite_helpers import HolderStack, UID, gateway_toml
from gwstandin import write_config
from holder_harness import CALLER_SECRET, MODEL, OTHER_SECRET, Env, HolderProc, StandIn, anthropic_ok, make_cert
from llmgateway.engine import AttemptsFailed, Gateway
from llmgateway.records import RecordStore
from llmgateway.types import FailureClass as F
from llmgateway.types import Request

CPG = Path(__file__).resolve().parent.parent
BROKER_LAUNCHER = Path(__file__).resolve().parent / "broker_launcher.py"
HOLDER_LAUNCHER = Path(__file__).resolve().parent / "holder_resolving_launcher.py"
HOST = "provider.example.test"
SECRET_HEX = CALLER_SECRET.hex()


@pytest.fixture(scope="module")
def cert(tmp_path_factory):
    return make_cert(tmp_path_factory.mktemp("tls"))


@pytest.fixture
def named_cert(tmp_path_factory):
    d = tmp_path_factory.mktemp("tlsname")
    cert, key = d / "server.pem", d / "server.key"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert), "-days", "2",
                    "-subj", f"/CN={HOST}", "-addext", f"subjectAltName=DNS:{HOST},IP:127.0.0.1"], check=True, capture_output=True)
    return str(cert), str(key)


@pytest.fixture
def home_tmp():
    """A temp directory under the user's cache (a sticky `/tmp` ancestor fails the broker's own directory check)."""
    base = Path.home() / ".cache" / "ccg-broker-tests"
    base.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=base))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          env={"PATH": os.environ["PATH"], "HOME": str(cwd)}).stdout


def _walk_error(exc: OSError) -> None:
    raise exc                                              # an unreadable directory is a hole in the search, never a silent skip


def tree_search(roots, needle: bytes, *, min_files: int = 1) -> list[str]:
    """Every regular file under `roots` holding `needle` (sockets, pipes and symlinks are not opened); an unreadable directory raises, and fewer than `min_files`
    regular files scanned fails (a search over an empty or wrong root finds nothing and proves nothing)."""
    hits, scanned = [], 0
    for root in roots:
        for dirpath, _dirs, files in os.walk(root, onerror=_walk_error):
            for name in files:
                path = os.path.join(dirpath, name)
                if os.path.isfile(path) and not os.path.islink(path):
                    scanned += 1
                    if needle in Path(path).read_bytes():
                        hits.append(path)
    assert scanned >= min_files, f"only {scanned} files scanned under {roots}: the search covered less than expected"
    return hits


#: a key-shaped string that is not the fake form ``sk-ant-FAKE-...``: no file of this repo, tracked or not, ignored or not, may hold one
REAL_SHAPED_KEY = r"sk-ant-(?!FAKE)[A-Za-z0-9_-]{8}"


def repo_scan(repo: Path, *needles: str) -> subprocess.CompletedProcess:
    """One ``git grep`` over the working tree: tracked, untracked AND gitignored files (``cpg/.audit``, ``.ccg-work``, ``.cpg-artifacts``), binary files skipped."""
    args = [x for n in needles for x in ("-e", n)]
    return subprocess.run(["git", "-C", str(repo), "grep", "-I", "-P", "--untracked", "--no-exclude-standard", "-n", *args],
                          capture_output=True, text=True, env={"PATH": os.environ["PATH"], "HOME": str(repo)})


def proc_text(pid: int) -> bytes:
    return b"\0".join(Path(f"/proc/{pid}/{n}").read_bytes() for n in ("cmdline", "environ"))


# ---------------------------------------------------------------- the three real processes


class Procs:
    def __init__(self, tmp: Path, cert, monkeypatch):
        self.holder = self.service = self.broker = self.svc = self.local = self.standin = None   # a failed construction stops whatever was started (`_abort`)
        try:
            self._build(tmp, cert, monkeypatch)
        except BaseException:
            self._abort()
            raise

    def _build(self, tmp: Path, cert, monkeypatch):
        monkeypatch.setattr(holder_harness, "LAUNCHER", HOLDER_LAUNCHER)             # the provider's name resolves to loopback in the holder only
        self.tmp = tmp
        self.standin = StandIn(*cert)
        self.env = Env(tmp / "root", self.standin, cert[0])
        self.endpoint = f"https://{HOST}:{self.standin.port}"
        self.local = service_harness.LocalStandIn()
        self.svc = service_harness.Stack(self.env, self.local)
        self.env.write_config(providers={"anth": {**self.env.provider(base_url=self.endpoint), "model": MODEL},
                                         "lm": {"kind": "lmstudio", "base_url": self.local.url, "model": "m1"}},
                              deployment={"holder_socket": self.env.socket_path, "holder_uid": UID, "local_endpoints": [self.local.url]})
        with open(self.env.config_path, "a") as fh:
            fh.write(service_harness.SITES)
        self.env.add_caller("service", CALLER_SECRET)
        self.holder = HolderProc(self.env)
        self.service = self.svc.start_service()
        cred = tmp / "broker.cred"
        cred.write_text(SECRET_HEX + "\n")
        cred.chmod(0o600)
        self.cred = cred
        bdir = tmp / "b"
        bdir.mkdir(mode=0o700)
        self.manifest = write_manifest(bdir, name="installed.yaml", repos=(("docs", "hosted"),),
                                       eg={**hosted_egress(self.endpoint, port=self.local.server.server_address[1], paths=["/v1/messages"])})
        self.errfile = tmp / "broker.stderr"
        self.sock = bdir / "broker.sock"
        self.audit = bdir / "audit"
        spec = {"argv": ["--system", str(self.manifest), "--require-owner-protected", "--key-holder-socket", self.env.socket_path,
                         "--holder-uid", str(UID), "--holder-cred", str(self.cred), "--socket", str(self.sock)], "trusted": [0, UID], "fake_uid": True}
        self.broker = subprocess.Popen([sys.executable, "-I", str(BROKER_LAUNCHER), json.dumps(spec)], cwd=str(bdir),
                                       env={"PATH": os.environ["PATH"], "CCG_AUDIT_DIR": str(self.audit)}, stdout=subprocess.DEVNULL,
                                       stderr=self.errfile.open("wb"))
        deadline = time.monotonic() + 20
        while not self.sock.exists():
            assert self.broker.poll() is None and time.monotonic() < deadline, self.errfile.read_text()
            time.sleep(0.05)
        time.sleep(0.2)
        self.client = BrokerClient(str(self.sock), timeout=30)
        self.grant = self.client.open_run("answer", "shop", "*")
        root = tmp / "gw"
        (root / "etc" / "llmgateway" / "ccg").mkdir(parents=True)
        for p in (root, root / "etc", root / "etc" / "llmgateway", root / "etc" / "llmgateway" / "ccg"):
            p.chmod(0o755)
        installed = write_manifest(root / "etc" / "llmgateway" / "ccg", repos=(("docs", "hosted"),))
        installed.chmod(0o644)
        cfg = write_config(root, gateway_toml(self.local.url, self.endpoint, model=MODEL))
        self.records = RecordStore(tmp / "gwstate")
        self.gateway = Gateway(cfg, BrokerTransport(self.client, lambda: self.grant.token), self.records,
                               marker_source=ManifestMarkers(installed, {UID}, anchor=root))

    def via_broker(self, run_id="eval-1", site="hosted"):
        return self.gateway.call(Request(site, H.MSGS, scopes=("ccg:repo:docs",), run_id=run_id))

    def via_service(self, run_id="eval-1", site="hosted"):
        return self.svc.client().call(site, service_harness.MSGS, run_id=run_id)

    def _abort(self) -> None:
        """Stop what a failed construction had started: each process is stopped if it exists, one failing stop does not hide the next."""
        for stop in (self._stop_broker, lambda: self.svc.stop_service() if self.svc else None, lambda: self.holder.stop() if self.holder else None,
                     lambda: self.local.close() if self.local else None, lambda: self.standin.close() if self.standin else None):
            try:
                stop()
            except Exception:
                pass

    def _stop_broker(self) -> None:
        if self.broker is not None and self.broker.poll() is None:
            self.broker.send_signal(signal.SIGTERM)
            try:
                self.broker.wait(10)
            except subprocess.TimeoutExpired:
                self.broker.kill()
                self.broker.wait()

    def stop(self) -> dict[str, str]:
        """Stop all three; the stdio each wrote."""
        self._stop_broker()
        sout, serr = self.svc.stop_service()
        hout, herr = self.holder.stop()
        self.local.close()
        self.standin.close()
        return {"service": sout + serr, "holder": hout + herr, "broker": self.errfile.read_text()}


@pytest.fixture
def procs(home_tmp, named_cert, monkeypatch):
    made = []

    def build():
        p = Procs(home_tmp, named_cert, monkeypatch)
        made.append(p)
        return p

    yield build
    for p in made:
        if p.broker.poll() is None or p.svc.service_proc is not None:
            p.stop()


def test_the_tree_search_cannot_skip_what_it_cannot_read_or_pass_on_an_empty_root(tmp_path):
    (tmp_path / "ok").mkdir()
    (tmp_path / "ok" / "a.txt").write_text("needle")
    assert tree_search([str(tmp_path)], b"needle") == [str(tmp_path / "ok" / "a.txt")]
    with pytest.raises(AssertionError, match="scanned"):
        tree_search([str(tmp_path)], b"needle", min_files=2)
    with pytest.raises(FileNotFoundError):
        tree_search([str(tmp_path / "no-such-dir")], b"needle")
    (tmp_path / "empty").mkdir()
    with pytest.raises(AssertionError, match="scanned"):
        tree_search([str(tmp_path / "empty")], b"needle")
    if os.geteuid() != 0:
        (tmp_path / "closed").mkdir()
        (tmp_path / "closed" / "b.txt").write_text("needle")
        (tmp_path / "closed").chmod(0)
        try:
            with pytest.raises(PermissionError):
                tree_search([str(tmp_path)], b"needle")
        finally:
            (tmp_path / "closed").chmod(0o700)


def pids_naming(path: Path) -> list[int]:
    """Live processes whose command line names `path` (the holder, service and broker each carry their directory in their launch spec)."""
    found = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit() and int(d.name) != os.getpid():
            try:
                if str(path).encode() in (d / "cmdline").read_bytes():
                    found.append(int(d.name))
            except OSError:
                pass
    return found


def test_a_construction_that_fails_after_the_holder_and_service_started_leaves_no_process_behind(home_tmp, named_cert, monkeypatch):
    """Security Pass 15 m4: ``Procs.__init__`` failed (here: the broker client cannot connect) and left the holder and the service running."""
    def refuse(*_a, **_k):
        raise RuntimeError("injected: the broker client could not be built")
    monkeypatch.setattr(sys.modules[__name__], "BrokerClient", refuse)
    with pytest.raises(RuntimeError, match="injected"):
        Procs(home_tmp, named_cert, monkeypatch)
    left = pids_naming(home_tmp)
    for pid in left:
        os.kill(pid, signal.SIGKILL)                       # clean up a failing run's own leftovers, by pid
    assert left == []


# ---------------------------------------------------------------- (1)-(3) the key is nowhere


def test_item1_the_key_is_in_no_tree_repo_record_log_stdio_traceback_or_process_text_after_hosted_calls_through_both_callers(procs, home_tmp):
    p = procs()
    marker = p.env.marker.encode()
    control = subprocess.Popen(["sleep", "30"], env={"PATH": os.environ["PATH"], "PLANTED": p.env.marker})
    scratch = home_tmp / "scratch-repo"
    scratch.mkdir()
    git(scratch, "init", "-q")
    (scratch / "a.txt").write_text("tracked\n")
    git(scratch, "add", "a.txt")
    git(scratch, "commit", "-qm", "init")
    try:
        assert p.via_broker().message["content"] == "hi" and p.via_service().message["content"] == "hi"      # successes through both
        p.standin.responder = lambda s: (401, {"Content-Type": "application/json"},
                                         json.dumps({"type": "error", "error": {"message": "invalid x-api-key " + s.headers["x-api-key"]}}).encode())
        for caller in (p.via_broker, p.via_service):                                                         # item 2 and 3: a failing call
            with pytest.raises(Exception) as e:
                caller(run_id="eval-2")
            assert p.env.marker not in str(e.value) and "sk-ant-FAKE" not in str(e.value)
        os.rename(p.env.key_path, str(p.env.key_path) + ".gone")                                              # a missing key fails closed
        for caller in (p.via_broker, p.via_service):
            with pytest.raises(Exception) as e:
                caller(run_id="eval-3")
            assert "key_missing" in str(e.value)
        os.rename(str(p.env.key_path) + ".gone", p.env.key_path)
        pids = {"holder": p.holder.proc.pid, "service": p.service.pid, "broker": p.broker.pid}
        for who, pid in pids.items():
            for needle in (marker, SECRET_HEX.encode(), CALLER_SECRET):
                assert needle not in proc_text(pid), (who, needle[:4])
        assert marker in Path(f"/proc/{control.pid}/environ").read_bytes()                                    # positive control: the scan reads environ
        assert p.env.marker not in git(scratch, "log", "-p", "--all")
        stdio = p.stop()
        for who, text in stdio.items():
            for needle in (p.env.marker, SECRET_HEX):
                assert needle not in text, (who, needle[:6])
    finally:
        control.kill()
    hits = tree_search([str(home_tmp)], marker, min_files=10)
    assert hits == [str(p.env.key_path)]                  # the key file alone: no state, ledger, calls.log, records, audit file, socket dir, stderr file
    repo = Path(__file__).resolve().parents[2]
    found = repo_scan(repo, p.env.marker, REAL_SHAPED_KEY)
    assert found.returncode == 1 and found.stdout == ""   # the working tree (untracked and ignored files included): neither this run's key nor any real-shaped one
    history = subprocess.run(["git", "-C", str(repo), "log", "--all", "-p", "-G", "sk-ant-", "--format=%H"], capture_output=True, text=True, check=True).stdout
    assert p.env.marker not in history and re.findall(REAL_SHAPED_KEY, history) == []
    (scratch / "leak.txt").write_text(p.env.marker)                                                           # positive controls
    assert tree_search([str(scratch)], marker, min_files=2) == [str(scratch / "leak.txt")]
    (scratch / ".gitignore").write_text("ignored.txt\n")
    (scratch / "ignored.txt").write_text(p.env.marker + " sk-ant-" + "PLANTED-control-0001")                       # a gitignored copy, and a real-shaped (not fake) string
    found = repo_scan(scratch, p.env.marker, REAL_SHAPED_KEY)
    assert sorted({line.split(":")[0] for line in found.stdout.splitlines()}) == ["ignored.txt", "leak.txt"]
    git(scratch, "add", "-f", "leak.txt", "ignored.txt")                                                      # ... and one committed, then removed: only the history holds it
    git(scratch, "commit", "-qm", "plant")
    git(scratch, "rm", "-q", "leak.txt", "ignored.txt")
    git(scratch, "commit", "-qm", "remove")
    planted = git(scratch, "log", "-p", "--all")
    assert p.env.marker in planted and re.findall(REAL_SHAPED_KEY, planted)                                   # the history search can fail


def test_item2_a_key_echoed_by_a_401_reaches_the_caller_redacted_and_the_stand_in_really_received_it(procs):
    from broker_helpers import hosted_call
    p = procs()
    p.standin.responder = lambda s: (401, {"Content-Type": "application/json"},
                                     json.dumps({"type": "error", "error": {"message": "invalid x-api-key " + s.headers["x-api-key"]}}).encode())
    req = hosted_call(endpoint=p.endpoint, codebases=["docs"], target={"method": "POST", "path": "/v1/messages"}, gatewayRunId="eval-1")
    dec, resp = p.client.request(p.grant.token, req, json.loads(holder_harness.body_for()))
    assert dec.allowed and resp.status == 401
    assert p.standin.seen[-1].headers["x-api-key"] == p.env.marker                      # the provider was sent the key (the holder's job) ...
    assert p.env.marker.encode() not in resp.body and b"[redacted]" in resp.body        # ... and what came back to the caller carries none
    with pytest.raises(Exception) as e:
        p.via_service(run_id="eval-2")
    assert p.env.marker not in repr(e.value) + str(e.value)
    p.stop()


def test_item1_the_credential_leaves_no_trace_in_the_broker_audit_the_records_or_the_service_state(procs, home_tmp):
    p = procs()
    p.via_broker()
    p.via_service()
    p.stop()
    secret = SECRET_HEX.encode()
    legit = {str(p.cred), str(p.env.root / "state" / "registry" / "broker.secret"), str(p.env.root / "state" / "registry" / "service.secret"),
             str(p.svc.cred)}
    assert set(tree_search([str(home_tmp)], secret, min_files=10)) == legit
    assert tree_search([str(p.audit), str(p.svc.state_dir), str(home_tmp / "gwstate")], secret, min_files=3) == []


# ---------------------------------------------------------------- (4) rotation and restarts


def test_item4_the_key_rotates_without_a_restart_and_a_rotated_credential_is_bad_credential_to_the_old_broker(tmp_path, cert):
    s = HolderStack(tmp_path, cert, with_service=False)
    try:
        assert s.outcome_via_broker("eval-1") == "ok"
        s.env.key_path.write_text("sk-ant-FAKE-rotated-9999\n")                                              # no tracked-file edit, no restart
        assert s.outcome_via_broker("eval-1") == "ok"
        assert s.standin.seen[-1].headers["x-api-key"] == "sk-ant-FAKE-rotated-9999"
        s.env.add_caller("broker", OTHER_SECRET)                                                              # credential rotation: the old one is refused
        assert s.outcome_via_broker("eval-1") == "bad_credential"
        s.ccg.hh.broker.hosted_exchanger = HolderClient(s.env.socket_path, UID, OTHER_SECRET, timeout=30, now=s.clock)
        assert s.outcome_via_broker("eval-1") == "ok"
        s.restart_holder()
        assert s.outcome_via_broker("eval-1") == "ok"                                                         # a holder restart keeps authentication
    finally:
        s.close()


# ---------------------------------------------------------------- (6) the refusal table through the real broker


CASES = [   # code -> (the class the gateway reports, how to provoke it)
    ("bad_credential", F.CONFIG), ("unknown_caller", F.CONFIG), ("stale_timestamp", F.CONFIG), ("replayed_nonce", F.CONFIG),
    ("endpoint_unknown", F.POLICY_REFUSED), ("path_not_allowed", F.POLICY_REFUSED), ("address_forbidden", F.POLICY_REFUSED),
    ("model_not_pinned", F.REJECTED), ("limit_over_ceiling", F.REJECTED),
    ("run_id_missing", F.RUN_BOUND), ("run_unmatched", F.RUN_BOUND), ("run_bound_reached", F.RUN_BOUND),
    ("window_ceiling_reached", F.RUN_BOUND), ("release_cap_reached", F.RUN_BOUND), ("key_missing", F.CONFIG),
]


def provoke(s: HolderStack, code: str, monkeypatch) -> dict:
    """Arrange the world so one hosted call draws `code` from the real holder; returns the `refuse` kwargs."""
    env = s.env
    if code == "bad_credential":
        s.ccg.hh.broker.hosted_exchanger = HolderClient(env.socket_path, UID, OTHER_SECRET, timeout=30, now=s.clock)
    elif code == "unknown_caller":
        (env.root / "state" / "registry" / "broker.secret").unlink()
    elif code == "stale_timestamp":
        s.ccg.hh.broker.hosted_exchanger = HolderClient(env.socket_path, UID, CALLER_SECRET, timeout=30, now=lambda: time.time() - 10_000)
    elif code == "replayed_nonce":
        assert s.outcome_via_broker("eval-1") == "ok"                       # a first, fresh exchange is accepted ...
        monkeypatch.setattr("ccg.broker.holderclient.secrets.token_hex", lambda n: "ab" * n)
        assert s.outcome_via_broker("eval-1") == "ok"                       # (the first use of the pinned nonce) ... and its replay is refused
    elif code == "endpoint_unknown":
        s.configure(provider={"base_url": "https://127.0.0.1:9"})
    elif code == "path_not_allowed":
        s.configure(provider={"kind": "openai_compat"})
    elif code == "address_forbidden":
        s.configure(provider={"allow_private": False})
    elif code == "model_not_pinned":
        s.configure(provider={"pinned_models": ["claude-other-1"]})
    elif code == "limit_over_ceiling":
        s.configure(provider={"max_tokens_ceiling": 32})
    elif code == "run_id_missing":
        return {"run_id": None}
    elif code == "run_unmatched":
        return {"run_id": "adhoc-1"}
    elif code == "run_bound_reached":
        s.configure(run_bounds=[{"match": "eval-*", "max_tokens": 10}])
    elif code == "window_ceiling_reached":
        s.configure(holder={"window_max_tokens": 10})
    elif code == "release_cap_reached":
        s.configure(holder={"window_max_released": 1})
        s.standin.responder = lambda seen: (429, {"Content-Type": "application/json"}, b'{"type":"error","error":{"type":"rate_limit_error","message":"slow"}}')
        with pytest.raises(AttemptsFailed):
            s.ccg.call("hosted", "docs", run_id="eval-1")                   # the one release the cap allows
    elif code == "key_missing":
        env.key_path.rename(str(env.key_path) + ".gone")
    return {}


@pytest.mark.parametrize("code,cls", CASES, ids=[c for c, _ in CASES])
def test_item6_every_reachable_holder_refusal_fails_with_its_class_after_one_attempt_with_no_retry_or_fallback(tmp_path, cert, monkeypatch, code, cls):
    s = HolderStack(tmp_path, cert, with_service=False)
    try:
        kw = provoke(s, code, monkeypatch)
        before_attempts = len(s.ccg.attempts())
        sent_before, local_before = s.sent, s.ccg.sent_local
        with pytest.raises(AttemptsFailed) as e:
            s.ccg.call("hosted_then_local", "docs", **({"run_id": "eval-1"} if "run_id" not in kw else ({} if kw["run_id"] is None else kw)))
        assert (e.value.code, e.value.classes) == (code, (cls,)), (e.value.code, e.value.classes)             # one attempt, this class
        assert len(s.ccg.attempts()) - before_attempts == 1                                                   # one attempt record
        assert s.sent == sent_before and s.ccg.sent_local == local_before == 0                                # the provider saw nothing new, no fallback
        close = s.ccg.hh.records("close")[-1]
        assert (close["httpStatus"], close["closeReason"]) == (499, "completed")
    finally:
        s.close()


def test_item6_a_stopped_holder_yields_connection_and_nothing_else_does(tmp_path, cert):
    s = HolderStack(tmp_path, cert, with_service=False)
    try:
        assert s.outcome_via_broker("eval-1") == "ok"
        s.holder.stop()
        s.holder.close()                                                                                     # the socket is gone, not merely idle
        with pytest.raises(AttemptsFailed) as e:
            s.ccg.call("hosted", "docs", run_id="eval-1")
        assert e.value.classes == (F.CONNECTION, F.CONNECTION) and e.value.code is None                      # retried once, then gives up
        assert [c["closeReason"] for c in s.ccg.hh.records("close")][-2:] == ["upstream-error", "upstream-error"]
    finally:
        s.ccg.close()
        s.svc.close()


# ---------------------------------------------------------------- (8) a fake holder in an agent-writable directory


@pytest.mark.parametrize("how", ["group and other writable directory", "directory of another uid"])
def test_item8_a_fake_holder_socket_in_an_agent_writable_directory_is_refused_by_the_broker_and_never_connected_to(tmp_path, how):
    s = H.CcgStack(tmp_path)
    try:
        fake = s.holder                                   # a stand-in that would answer with a validly signed reply, were it ever reached
        if how == "group and other writable directory":
            os.chmod(Path(fake.path).parent, 0o777)
            s.hh.broker.hosted_exchanger = HolderClient(fake.path, UID, s.secret, timeout=5)
        else:
            s.hh.broker.hosted_exchanger = HolderClient(fake.path, UID + 1, s.secret, timeout=5)
        with pytest.raises(AttemptsFailed) as e:
            s.call("hosted", "docs", run_id="eval-1")
        assert e.value.classes == (F.CONNECTION, F.CONNECTION)
        assert fake.connections == 0 and s.sent_local == 0
    finally:
        s.close()
