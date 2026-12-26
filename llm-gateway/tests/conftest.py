"""Suite-wide: a test that opens the account's real private folder fails. An open outside a test
function, at import or in the setup or teardown of a wider fixture, fails the next test, or the
whole run when no test follows. And no test in this process reaches the `cpg/` beside this
component, whose `infra/ccg-broker.sh` restarts the account's real broker."""

import os

import private_dir_block
import pytest

from llmgateway import simplekey_cli

private_dir_block.install_in_tests()


def _seen() -> list[str]:
    found = list(private_dir_block.violations)
    private_dir_block.violations.clear()
    return found


@pytest.fixture(autouse=True)
def _real_private_folder_untouched():
    yield
    found = _seen()
    assert not found, found


@pytest.fixture(autouse=True)
def _folders_closed_to_others():
    """The commands refuse a folder that the group may change, and shells often have umask 002."""
    before = os.umask(0o022)
    yield
    os.umask(before)


@pytest.fixture(autouse=True)
def _real_broker_untouched(monkeypatch, tmp_path_factory):
    nowhere = tmp_path_factory.getbasetemp() / "no-cpg-here"
    monkeypatch.setattr(simplekey_cli, "_CPG", nowhere)


def pytest_sessionfinish(session):
    if found := _seen():
        print(f"\nopened outside a test: {found}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
