"""Default-tier tests never reach a real model server (LM Studio, 127.0.0.1:1234): the in-process socket guard
(`conftest.py`, autouse) and the real-process port choice (`no_real_model.py`)."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import no_real_model as nrm
from broker_helpers import Upstream, egress, http_reply, write_manifest


def _unused_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def stand_in_port(monkeypatch):
    """The guard's port re-pointed at a port nothing listens on, so a test that proves the guard fires can never reach the real model server even if the guard were broken."""
    port = _unused_port()
    monkeypatch.setattr(nrm, "MODEL_PORT", port)
    yield port
    nrm.take_hits()


def test_a_connect_to_the_model_server_port_fails_before_it_reaches_the_network(stand_in_port):
    s = socket.socket()
    with pytest.raises(nrm.RealModelServerTouched):
        s.connect(("127.0.0.1", stand_in_port))
    with pytest.raises(nrm.RealModelServerTouched):
        s.connect_ex(("localhost", stand_in_port))
    s.close()
    assert len(nrm.HITS) == 2


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "localhost.", "::1", "0:0:0:0:0:0:0:1", "0.0.0.0", "127.0.0.2", "127.1", "::ffff:127.0.0.1",
                                  "172.24.80.1", "192.168.1.5", "lmstudio.example.com"])
def test_the_predicate_names_the_model_server_port_on_any_host(host):
    assert nrm._is_model_server((host, 1234))
    assert nrm._is_model_server((host, 1234, 0, 0))
    assert not nrm._is_model_server((host, 1235))
    assert not nrm._is_model_server((host, 0))


@pytest.mark.parametrize("address", ["/tmp/some.sock", b"\0abstract", None, (), ("127.0.0.1",), ("127.0.0.1", None), ("127.0.0.1", "http")])
def test_the_predicate_ignores_what_is_not_a_host_and_port(address):
    assert not nrm._is_model_server(address)


def test_a_guard_raise_the_code_under_test_swallows_is_still_recorded_and_fails_the_test_at_teardown(tmp_path, stand_in_port):
    """Positive control: the real fixture, run in a child pytest, turns a swallowed hit into a teardown error (and a claimed hit into a pass)."""
    (tmp_path / "conftest.py").write_text(
        "import importlib.util, sys\n"
        f"sys.path[:0] = [{str(Path(__file__).parent)!r}, {str(Path(__file__).resolve().parent.parent)!r}]\n"
        f"spec = importlib.util.spec_from_file_location('real_conftest', {str(Path(__file__).with_name('conftest.py'))!r})\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "_no_real_model_server = mod._no_real_model_server\n", encoding="utf-8")
    (tmp_path / "test_child.py").write_text(
        "import socket, sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import no_real_model\n"
        f"no_real_model.MODEL_PORT = {stand_in_port}\n"
        "def _swallowed():\n"
        "    try:\n"
        f"        socket.socket().connect(('127.0.0.1', {stand_in_port}))\n"
        "    except Exception:\n"
        "        pass\n"
        "def test_swallowed():\n"
        "    _swallowed()\n"
        "def test_claimed():\n"
        "    _swallowed()\n"
        "    assert len(no_real_model.take_hits()) == 1\n"
        "def test_undo_cannot_remove_it(monkeypatch):\n"
        "    monkeypatch.undo()\n"
        "    _swallowed()\n"
        "    assert len(no_real_model.take_hits()) == 1\n", encoding="utf-8")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path), str(tmp_path / "test_child.py")],
                         cwd=tmp_path, capture_output=True, text=True, timeout=120, env={"PATH": os.environ["PATH"]})
    assert "3 passed, 1 error" in out.stdout, out.stdout + out.stderr
    assert "ERROR test_child.py::test_swallowed" in out.stdout and "ERROR test_child.py::test_claimed" not in out.stdout


def test_a_connect_to_a_stand_in_on_another_port_is_untouched():
    up = Upstream(http_reply())
    try:
        with socket.create_connection(("127.0.0.1", up.port), timeout=5) as c:
            c.sendall(b"GET / HTTP/1.1\r\n\r\n")
            assert c.recv(64).startswith(b"HTTP/1.1 200")
    finally:
        up.close()


def test_a_manifest_naming_the_model_server_port_may_not_start_a_real_process(tmp_path):
    with pytest.raises(nrm.RealModelServerTouched):
        nrm.assert_manifest_off_model_port(write_manifest(tmp_path, eg=egress(port=1234)))
    nrm.assert_manifest_off_model_port(write_manifest(tmp_path, eg=egress(port=45678), name="other.yaml"))


@pytest.mark.parametrize("section", ["local", "hosted", "outbound"])
def test_any_egress_section_naming_the_model_server_port_is_refused(tmp_path, section):
    eg = egress(port=45678)
    eg[section][0] = {**eg[section][0], "endpoint": "http://172.24.80.1:1234" if section == "local" else "https://x.example.com:1234"}
    with pytest.raises(nrm.RealModelServerTouched):
        nrm.assert_manifest_off_model_port(write_manifest(tmp_path, eg=eg))


@pytest.mark.parametrize("spelling", ["split", "equals"])
def test_the_argv_check_reads_both_spellings_of_the_system_option(tmp_path, spelling):
    bad = write_manifest(tmp_path, eg=egress(port=1234))
    argv = ["--system", str(bad)] if spelling == "split" else [f"--system={bad}"]
    with pytest.raises(nrm.RealModelServerTouched):
        nrm.assert_argv_off_model_port(["--x", *argv, "--socket", "s"])
    nrm.assert_argv_off_model_port(["--system", str(write_manifest(tmp_path, eg=egress(port=45678), name="ok.yaml"))])


def test_both_real_broker_spawners_refuse_a_manifest_on_the_model_server_port_before_starting_anything(tmp_path):
    from test_broker_server import start
    from test_broker_startup_process import spawn
    bad = write_manifest(tmp_path, eg=egress(port=1234))
    with pytest.raises(nrm.RealModelServerTouched):
        start(tmp_path, manifest=bad)
    with pytest.raises(nrm.RealModelServerTouched):
        spawn(tmp_path, ["--system", str(bad)])
    with pytest.raises(nrm.RealModelServerTouched):
        start(tmp_path, args=[f"--system={bad}"])
