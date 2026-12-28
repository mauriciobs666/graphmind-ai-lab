"""`scripts/test_queries.sh` runs hand copies of the storefront's queries: each must be the
text the repository method sends, or that script proves something about another query.

The copy is read as bash evaluates it, from its one definition; the sent text is captured at
the graph call. Only whitespace, comments and the kind of quote may differ.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from falkorchat.repository import Repository

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "test_queries.sh"

ANSWER = {"ws": "test", "thread_id": "t", "msg_id": "m", "author_id": "a", "text": "",
          "role": "assistant", "created_at": 1}

METHODS = {
    "FILTER": lambda repo: repo.filter_products(category=None, min_price=None, max_price=None),
    "CATALOG": lambda repo: repo.read_catalog(language="en"),
    "PRODUCT_DETAILS": lambda repo: repo.read_product_details(
        name_normalized="x", language="en"),
    "CLICK_CART": lambda repo: repo.click_cart(
        "test", participant_id="v", thread_id="t", op_id="o", product_id="p", op="add",
        quantity=1, now=1),
    "REMOVE_CART_LINE": lambda repo: repo.remove_cart_line(
        "test", customer_id="v", product_id="p", now=1),
    "PLACE_ORDER": lambda repo: repo.place_order(
        "test", customer_id="v", order_id="o", now=1, lines=[], shipping=0, shown=None),
    "GET_ORDER": lambda repo: repo.get_order("test", order_id="o"),
    "CURRENT_ORDER": lambda repo: repo.get_customer_current_order("test", customer_id="v"),
    "ADVANCE_ORDER": lambda repo: repo.advance_current_order(
        "test", customer_id="v", order_id="o", expected="placed", status="cancelled", now=1),
    "SAVE_SHOWN": lambda repo: repo.save_shown_summary("test", customer_id="v", summary=None),
    "READ_SHOWN": lambda repo: repo.read_shown_summary("test", customer_id="v"),
    "LANGUAGE_STATE": lambda repo: repo.read_language_state(
        "test", participant_id="v", thread_id="t"),
    "SET_LANGUAGE": lambda repo: repo.set_language(
        "test", participant_id="v", thread_id="t", language="en", opener_text=None,
        shop_facts=None, agent_text=None, summary=None, now=1),
    "REWRITE_OPENER": lambda repo: repo.rewrite_opener(
        "test", participant_id="v", thread_id="t", text="", shop_facts="", agent_text="",
        summary=None, now=1),
    "AGENT_ANSWER": lambda repo: repo.post_agent_answer(**ANSWER),
    "AGENT_ANSWER_FIRST": lambda repo: repo.post_agent_answer_first(**ANSWER),
    "READ_THREAD": lambda repo: repo.read_thread("test", thread_id="t"),
}


class _Capture:
    """Stands for connection and graph: keeps the text, answers `rows`."""

    def __init__(self, rows: list) -> None:
        self.sent: list[str] = []
        self.rows = rows

    def select_graph(self, _name):
        return self

    def query(self, cypher, params=None):
        self.sent.append(cypher)
        return type("Result", (), {"result_set": self.rows})()

    ro_query = query


def _normal(cypher: str) -> str:
    cypher = re.sub(r"(?m)^\s*//.*$", "", cypher).replace('"', "'")
    return re.sub(r"\s*([^\w\s$'.])\s*", r"\1", re.sub(r"\s+", " ", cypher)).strip()


@pytest.mark.parametrize("name", METHODS)
def test_the_script_runs_the_query_the_repository_sends(name):
    definitions = [line for line in SCRIPT.read_text(encoding="utf-8").splitlines()
                   if re.match(rf"\s*{name}\+?=", line)]
    assert len(definitions) == 1, definitions
    copy = subprocess.run(
        ["bash", "-c", f'{definitions[0]}\nprintf %s "${name}"'],
        check=True, capture_output=True, text=True,
    ).stdout
    # only the order query always answers a row
    capture = _Capture([["placed"]] if name == "PLACE_ORDER" else [])
    METHODS[name](Repository(capture))

    [sent] = capture.sent
    assert _normal(copy) == _normal(sent)
