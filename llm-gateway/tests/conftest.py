"""Suite-wide: a test that opens the account's real private folder fails. An open outside a test
function, at import or in the setup or teardown of a wider fixture, fails the next test, or the
whole run when no test follows."""

import private_dir_block
import pytest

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


def pytest_sessionfinish(session):
    if found := _seen():
        print(f"\nopened outside a test: {found}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
