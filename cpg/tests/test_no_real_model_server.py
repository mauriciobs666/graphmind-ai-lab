"""Default-tier tests never reach a real model server (LM Studio, 127.0.0.1:1234): the in-process socket guard
(`conftest.py`, autouse) and the real-process port choice (`no_real_model.py`)."""
from __future__ import annotations

import socket

import pytest

import no_real_model as nrm
from broker_helpers import Upstream, egress, http_reply, write_manifest


def test_a_connect_to_the_model_server_port_fails_before_it_reaches_the_network():
    s = socket.socket()
    with pytest.raises(nrm.RealModelServerTouched):
        s.connect(("127.0.0.1", 1234))
    with pytest.raises(nrm.RealModelServerTouched):
        s.connect_ex(("localhost", 1234))
    s.close()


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
        nrm.assert_manifest_off_model_port(write_manifest(tmp_path))
    nrm.assert_manifest_off_model_port(write_manifest(tmp_path, eg=egress(port=45678), name="other.yaml"))
