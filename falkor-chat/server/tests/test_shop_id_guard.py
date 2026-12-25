"""Ids that would stop the database are refused before anything is sent.

A value with whitespace at either end, or over 4,096 bytes, written to a property with a
unique constraint kills the whole FalkorDB process (`claude/graph-dba/falkordb-quirks.md`).
So no test here has a real connection: a guard that is missing fails the test, not the
database. Keep it that way, for planted faults too.
"""

from __future__ import annotations

import pytest

from falkorchat.repository import Repository


class NoDatabase:
    """Stands for the connection and fails on any use of it."""

    def __getattr__(self, name):
        raise AssertionError(f"the database was reached: {name}")


@pytest.fixture
def repo():
    return Repository(NoDatabase())


ANSWER = {
    "thread_id": "t1", "msg_id": "m1", "author_id": "a1", "text": "x", "role": "assistant",
    "created_at": 1, "shop_facts": "f", "agent_text": "x",
}
ORDER = {
    "customer_id": "ada", "order_id": "o1", "now": 1, "lines": [], "shipping": 15.0,
    "shown": None,
}
CLICK = {
    "participant_id": "ada", "thread_id": "t1", "op_id": "o1", "product_id": "p1",
    "op": "add", "quantity": 1, "now": 1,
}
LINE = {"customer_id": "ada", "product_id": "p1", "qty": 1, "now": 1}
LANGUAGE = {
    "participant_id": "ada", "thread_id": "t1", "language": "en", "opener_text": None,
    "shop_facts": None, "agent_text": None, "summary": None, "now": 1,
}
PROFILE = {"customer_id": "ada", "name": "Ada", "delivery_address": None, "now": 1}

#: Every value that this unit's writes put into a unique property, and the language.
GUARDED = [
    ("click_cart", CLICK, "participant_id"),
    ("click_cart", CLICK, "product_id"),
    ("add_to_cart", LINE, "customer_id"),
    ("add_to_cart", LINE, "product_id"),
    ("ensure_customer", {"customer_id": "ada", "now": 1}, "customer_id"),
    ("ensure_cart", {"customer_id": "ada", "now": 1}, "customer_id"),
    ("upsert_profile", PROFILE, "customer_id"),
    ("place_order", ORDER, "customer_id"),
    ("place_order", ORDER, "order_id"),
    ("post_agent_answer", ANSWER, "msg_id"),
    ("post_agent_answer_first", ANSWER, "msg_id"),
    ("set_language", LANGUAGE, "language"),
]


@pytest.mark.parametrize("value", [
    pytest.param(value, id=name) for name, value in {
        "nothing": None, "a number": 7, "bytes": b"p1", "empty": "", "a blank": " ",
        "blank before": " p1", "blank after": "p1 ", "newline after": "p1\n",
        "non-breaking space after": "p1\u00a0", "NUL inside": "p\x001", "tab inside": "p\t1",
        "escape inside": "p\x1b1", "delete inside": "p\x7f1", "C1 control inside": "p\x851",
        "4,097 bytes": "x" * 4097, "2,049 characters of two bytes": "\u00e9" * 2049,
        "half an emoji": "p\ud83d",
    }.items()
])
@pytest.mark.parametrize(
    ("method", "good", "name"), GUARDED, ids=[f"{m}-{n}" for m, _good, n in GUARDED])
def test_a_dangerous_id_is_refused_before_the_database(repo, method, good, name, value):
    with pytest.raises(ValueError, match=f"^{name} "):
        getattr(repo, method)("test", **{**good, name: value})


@pytest.mark.parametrize("value", ["p1", "a b", "x" * 4096, "\u00e9" * 2048, "S\u00e3o-1"])
@pytest.mark.parametrize(
    ("method", "good", "name"), GUARDED, ids=[f"{m}-{n}" for m, _good, n in GUARDED])
def test_a_usable_id_gets_through(repo, method, good, name, value):
    with pytest.raises(AssertionError, match="the database was reached"):
        getattr(repo, method)("test", **{**good, name: value})
