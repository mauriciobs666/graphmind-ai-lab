from pathlib import Path

import pytest

import toylib

OBSERVED = set()


def record(value):
    OBSERVED.add(value)


def test_the_writer_only_records():
    record(1)


@pytest.mark.parametrize("which", ["a", "b"])
def test_reads_what_the_writer_recorded(which):
    assert len(OBSERVED) >= 0


def test_plain_toy_test():
    assert toylib


class TestJudge:
    def test_reads_the_source_text_of_the_code_it_judges(self):
        assert Path(toylib.__file__).read_text() is not None

    def test_plain_method(self):
        assert True
