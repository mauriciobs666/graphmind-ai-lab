"""``eval/tools/isolation_preflight.py``: finding the query text behind a call-site line, offline. Synthetic sources only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import isolation_preflight as P  # noqa: E402

PY = '''
_Q = "MATCH (a:A) CREATE (:B)"


class Repo:
    _CONST = "MATCH (u:U) " "OPTIONAL MATCH (u)-[:X]->(a:A) " "WITH u, collect(a) AS xs CREATE (:B)"

    def one(self):
        return self._g().query(
            "MATCH (a:A) RETURN a",
            {"k": 1},
        )

    def two(self):
        res = self._g().query(
            self._CONST,
            {"k": 1},
        )

    def three(self, n):
        return run(_Q, f"MATCH (x:{n}) RETURN x")
'''

SH = r'''
CREATE='MATCH (a:A) CREATE (:B {k: '"'"'x'"'"'})'
Q2="MATCH (u:U) CREATE (:B)"
out=$(gq "$WS" "CYPHER id=\"1\" n=2 $Q2")
out=$(gq "$WS" 'CYPHER id=1 '"$CREATE")
x=$(gq "$WS" "echo hello")
'''


def test_a_python_site_finds_the_literal_argument_of_the_call_that_spans_the_line():
    assert P.python_texts(PY, 9) == ["MATCH (a:A) RETURN a"]


def test_a_python_site_resolves_a_class_constant():
    assert P.python_texts(PY, 16) == ["MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, collect(a) AS xs CREATE (:B)"]


def test_a_python_site_resolves_a_module_constant_and_marks_an_fstring_hole():
    found = P.python_texts(PY, PY.splitlines().index('        return run(_Q, f"MATCH (x:{n}) RETURN x")') + 1)
    assert "MATCH (a:A) CREATE (:B)" in found
    assert any(t.startswith("MATCH (x:") and t.endswith(") RETURN x") for t in found)


def test_a_shell_site_expands_a_variable_inside_double_quotes_and_unescapes_quotes():
    assert P.shell_texts(SH, 4) == ['CYPHER id="1" n=2 MATCH (u:U) CREATE (:B)']


def test_a_shell_variable_assigned_with_the_single_quote_idiom_keeps_its_quotes():
    assigned = P._shell_assignments(SH)  # noqa: SLF001
    assert assigned["CREATE"] == "MATCH (a:A) CREATE (:B {k: 'x'})"


def test_a_shell_line_with_no_cypher_gives_nothing():
    assert P.shell_texts(SH, 6) == []


def test_parameters_before_the_first_clause_are_stripped():
    assert P.strip_parameters('CYPHER id="1" n=[{a:1}] MATCH (a:A) RETURN a') == "MATCH (a:A) RETURN a"
    assert P.strip_parameters("MATCH (a:A) RETURN a") == "MATCH (a:A) RETURN a"


def test_scan_reports_a_read_text_its_pairs_and_the_reason_a_pair_is_linked():
    v = P.scan("MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, collect(a) AS xs CREATE (:B {k: u.k})")
    assert v["status"] == "read" and ["label:A", "label:B"] in [list(p) for p in v["pairs"]]
    assert any(why.startswith("mandatory read") for (a, b), why in v["reasons"].items() if a == "label:U")


def test_scan_reports_why_a_text_is_not_read():
    v = P.scan("MATCH (a:A) CALL { CREATE (:B) } RETURN 1")
    assert v["status"] == "none" and v["pairs"] == [] and v["why"]
