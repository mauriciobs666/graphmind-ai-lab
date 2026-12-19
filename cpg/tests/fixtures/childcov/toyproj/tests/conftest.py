import pytest

from toylib import clsfix, funcfix, modfix, procfix, sessfix
from tests.helpers import run_child


@pytest.fixture(scope="session")
def shared_session():
    sessfix.work()


@pytest.fixture(scope="module")
def shared_module():
    modfix.work()


@pytest.fixture(scope="class")
def shared_class():
    clsfix.work()


@pytest.fixture
def own_func():
    funcfix.work()


@pytest.fixture(scope="module")
def shared_proc():
    run_child("oneshot.py", "toylib.procfix")
