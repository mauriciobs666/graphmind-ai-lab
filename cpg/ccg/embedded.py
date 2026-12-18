"""The data entities a Cypher or SQL query text reads, writes or defines (C-1001 P3 step A2).

Spec: ``docs/plans/connected-code-graph-p3.md`` §3.1. A tokenizer over clauses, not a grammar.

:func:`parse` returns a sorted tuple of ``(kind, key, access)`` triples: ``kind`` is ``data_entity``; ``key`` is
``label:<Name>``, ``rel:<TYPE>``, ``table:<name>`` (unquoted SQL names lower-cased) or :data:`UNRESOLVED_KEY`; ``access``
is ``reads``, ``writes`` or ``defines``. Readable names are kept beside an :data:`UNRESOLVED_KEY` triple, which stands
for a name or a fragment that cannot be read, under the verb where it is known (``reads`` and ``writes`` where not; an
unreadable ``defines`` is a ``writes``). It returns :data:`UNPARSED` when the text as a whole cannot be read, so not
even the verb is known, and ``()`` for a literal that holds no query clause.

An unreadable piece is either a runtime marker (:mod:`ccg.packrt.httpkey`) or a placeholder left in the text
(``{name}``, ``{}``, ``%s``, ``$name``, ``${NAME}``, ``$(cmd)``). In a value position it is ignored. A Cypher ``$param``
is such a placeholder too: harmless as a value, and unreadable anywhere else.

A Cypher ``SET``, ``REMOVE`` or ``DELETE`` writes every label and type bound to the variables it names, and a pattern
clause that names no entity at all (``MATCH (n)``) is on :data:`UNRESOLVED_KEY`.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from typing import NamedTuple

from ccg.packrt.httpkey import UNKNOWN, UNKNOWN_VALUE

KIND = "data_entity"
UNRESOLVED_KEY = "data:unresolved"
READS, WRITES, DEFINES = "reads", "writes", "defines"


class _Unparsed:
    def __repr__(self) -> str:
        return "UNPARSED"


UNPARSED = _Unparsed()


class _Tok(NamedTuple):
    kind: str  # word, name (quoted identifier), str, mark (unreadable), punct, open (unterminated quote)
    text: str
    start: int
    end: int

    @property
    def upper(self) -> str:
        return self.text.upper() if self.kind == "word" else ""


_NONE = _Tok("none", "", -1, -1)

_MARK = (rf"[{UNKNOWN}{UNKNOWN_VALUE}]|%(?:\([A-Za-z_]\w*\))?[sdr]|\$\{{[^{{}}]*\}}|\$\([^()]*\)|\$[\w@*#?]+"
         r"|\{(?:[A-Za-z_]\w*(?:\.\w+|\[\w+\])*|\d*)(?:![rsa])?\}")
_REST = r"(?P<word>\w+)|(?P<punct><>|<=|>=|=~|\+=|!=|\|\||\.\.|\S)"
_TOKENS = {
    "cypher": re.compile(
        rf"(?P<skip>\s+|//[^\n]*|/\*(?s:.*?)(?:\*/|\Z))|(?P<mark>{_MARK})"
        r"|(?P<str>'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")|(?P<name>`[^`]*`)|(?P<open>['\"`](?s:.*))|" + _REST),
    "sql": re.compile(
        rf"(?P<skip>\s+|--[^\n]*|/\*(?s:.*?)(?:\*/|\Z))|(?P<mark>{_MARK})"
        r"|(?P<str>'(?:''|[^'])*')|(?P<name>`[^`]*`|\"[^\"]*\")|(?P<open>['\"`](?s:.*))|" + _REST),
}


def _tokenize(text: str, language: str) -> list[_Tok]:
    return [_Tok(m.lastgroup, m.group(), m.start(), m.end())
            for m in _TOKENS[language].finditer(text) if m.lastgroup != "skip"]


def _at(toks: list[_Tok], i: int) -> _Tok:
    return toks[i] if 0 <= i < len(toks) else _NONE


def _glued(toks: list[_Tok], i: int) -> bool:
    """Whether an unreadable piece touches token ``i``, so that the token is only part of a name."""
    t, before, after = toks[i], _at(toks, i - 1), _at(toks, i + 1)
    return (before.kind == "mark" and before.end == t.start) or (after.kind == "mark" and after.start == t.end)


def _statements(toks: list[_Tok]):
    start = 0
    for i, t in enumerate(toks):
        if t.text == ";":
            yield toks[start:i]
            start = i + 1
    yield toks[start:]


# ---------------------------------------------------------------------------------------------
# Cypher.
# ---------------------------------------------------------------------------------------------

_PATTERN = frozenset({"MATCH", "MERGE", "CREATE"})
_ITEMS = frozenset({"SET", "REMOVE", "DELETE"})
_CLAUSES = _PATTERN | _ITEMS | {"WHERE", "RETURN", "WITH", "UNWIND", "CALL", "ORDER", "SKIP", "LIMIT", "UNION",
                                "FOREACH", "DROP"}
_SCHEMA_OBJECTS = frozenset({"INDEX", "CONSTRAINT", "VECTOR", "FULLTEXT", "RANGE"})
_CYPHER_VALUE_WORDS = frozenset({"WHERE", "AND", "OR", "XOR", "NOT", "IN", "LIMIT", "SKIP", "RETURN", "WITH", "BY",
                                 "DISTINCT", "CONTAINS", "THEN", "ELSE", "WHEN", "CASE", "UNWIND", "IS", "AS"})
_VALUE_PUNCT = frozenset({"=", "<", ">", "<>", "<=", ">=", "=~", "+=", "!=", "||", "..", ".", "+", "-", "*", "/", "%",
                          "^", "(", "[", "{", ",", ":"})
_PROCEDURES = {  # db.idx.<...>.<method>: the entity is the first argument
    "querynodes": ("label", READS), "queryrelationships": ("rel", READS),
    "createnodeindex": ("label", DEFINES), "drop": ("label", WRITES),
}


def _is_query_cypher(toks: list[_Tok]) -> bool:
    """Whether the text opens like a Cypher query."""
    i = 0
    while _at(toks, i).upper in ("EXPLAIN", "PROFILE"):
        i += 1
    if _at(toks, i).upper == "CYPHER":
        i += 1
        while _at(toks, i + 1).text == "=":
            i += 3
    first, then = _at(toks, i).upper, _at(toks, i + 1)
    if first in _PATTERN:
        return (then.text == "(" or then.kind == "mark" or _at(toks, i + 2).text == "="
                or (first == "CREATE" and then.upper in _SCHEMA_OBJECTS))
    if first == "OPTIONAL":
        return then.upper == "MATCH"
    if first == "DROP":
        return then.upper in _SCHEMA_OBJECTS
    if first == "FOREACH":
        return then.text == "("
    return first in ("UNWIND", "WITH", "RETURN", "CALL")


class _Pattern:
    """One ``MATCH``/``MERGE``/``CREATE`` clause: the variables it uses and the keys it names."""

    def __init__(self, access: str):
        self.access = access
        self.names: set[str] = set()
        self.variables: set[str] = set()
        self.path: str | None = None


class _Cypher:
    """One statement. Variable bindings are collected first and applied at the end."""

    def __init__(self, toks: list[_Tok], out: set):
        self.toks = toks
        self.out = out
        self.clause = ""
        self.stack: list[dict] = []
        self.bound: dict[str, set[str]] = {}
        self.aliases: list[tuple[str, str]] = []
        self.targets: list[str] = []
        self.patterns: list[_Pattern] = []
        self.item_start = False

    def emit(self, key: str, access: str) -> None:
        if key == UNRESOLVED_KEY and access == DEFINES:
            access = WRITES
        self.out.add((KIND, key, access))

    def unresolved(self, *accesses: str) -> None:
        for access in accesses:
            self.emit(UNRESOLVED_KEY, access)

    def verb(self) -> str:
        if self.clause in ("CREATE", "MERGE", "DROP") or self.clause in _ITEMS:
            return WRITES
        return DEFINES if self.clause == "DEFINE" else READS

    def at_clause_level(self) -> bool:
        return all(frame["kind"] in ("block", "foreach") for frame in self.stack)

    def run(self) -> None:
        i = 0
        while i < len(self.toks):
            i = self.step(i)
        self.finish()

    def step(self, i: int) -> int:
        t, before = self.toks[i], _at(self.toks, i - 1)
        item_start, self.item_start = self.item_start, False
        if t.kind == "word":
            keyword = self.keyword(i)
            if keyword:
                return keyword
            if item_start:
                self.targets.append(t.text)
            elif before.upper == "AS" and _at(self.toks, i - 2).kind == "word":
                self.aliases.append((_at(self.toks, i - 2).text, t.text))
            elif self.clause in _PATTERN and _at(self.toks, i + 1).text == "=" and self.at_clause_level():
                self.patterns[-1].path = t.text
        elif t.kind == "mark":
            self.mark(i, item_start)
        elif t.kind == "open":
            self.unresolved(READS, WRITES)
        elif t.text in ("(", "[", "{"):
            self.open_bracket(i)
            self.item_start = item_start and t.text == "("
        elif t.text in (")", "]", "}"):
            self.close_bracket()
        elif t.text == ",":
            self.item_start = self.clause in _ITEMS and self.at_clause_level()
        elif t.text == "|" and self.stack and self.stack[-1]["kind"] == "foreach":
            self.clause = ""
        elif t.text == ":" and not (self.stack and self.stack[-1]["kind"] == "map"):
            return self.colon(i)
        return i + 1

    def keyword(self, i: int) -> int | None:
        """Enter a clause; the index to resume at, or ``None`` when the word is not a clause keyword here."""
        word, before, then = self.toks[i].upper, _at(self.toks, i - 1), _at(self.toks, i + 1)
        if before.text in (".", ":") or before.upper == "AS" or then.text == ":" or not self.at_clause_level():
            return None
        if self.clause in ("DEFINE", "DROP") and word not in _CLAUSES - {"ON"}:
            return None
        if word == "ON" and then.upper in ("CREATE", "MATCH"):
            return i + 2
        if word not in _CLAUSES or (word == "WITH" and before.upper in ("STARTS", "ENDS")):
            return None
        if word == "CREATE" and then.upper in _SCHEMA_OBJECTS:
            self.clause = "DEFINE"
            return i + 2
        self.clause = word
        if word in _PATTERN:
            self.patterns.append(_Pattern(READS if word == "MATCH" else WRITES))
        elif word in _ITEMS:
            self.item_start = True
        elif word == "CALL":
            self.procedure(i + 1)
        return i + 1

    def procedure(self, i: int) -> None:
        parts = []
        while _at(self.toks, i).kind == "word":
            parts.append(self.toks[i].text.lower())
            if _at(self.toks, i + 1).text != ".":
                break
            i += 2
        if parts[:2] != ["db", "idx"] or parts[-1] not in _PROCEDURES or _at(self.toks, i + 1).text != "(":
            return
        prefix, access = _PROCEDURES[parts[-1]]
        arg = i + 2
        if _at(self.toks, arg).text == "{":
            while _at(self.toks, arg).text not in ("}", "") and self.toks[arg].text != "label":
                arg += 1
            arg += 2
        value = _at(self.toks, arg)
        name = value.text[1:-1] if value.kind == "str" else ""
        readable = name and UNKNOWN not in name and UNKNOWN_VALUE not in name
        self.emit(f"{prefix}:{name}" if readable else UNRESOLVED_KEY, access)

    def mark(self, i: int, item_start: bool) -> None:
        """An unreadable piece that is not a name after ``:``."""
        before = _at(self.toks, i - 1)
        if item_start:
            self.unresolved(WRITES)
            return
        if self.stack and not self.at_clause_level():
            frame = self.stack[-1]
            if frame["kind"] in ("node", "rel") and before.text not in ("*", "..", "."):
                frame["marked"] = True
            return
        if before.kind == "mark":
            return
        if before.upper in _PATTERN:
            self.unresolved(self.verb())
        elif self.clause in _PATTERN:
            if before.text in (",", "-", ">", "<", "="):
                self.unresolved(self.verb())
            else:
                self.unresolved(READS, WRITES)
        elif not (before.text in _VALUE_PUNCT or before.upper in _CYPHER_VALUE_WORDS):
            self.unresolved(READS, WRITES)

    def open_bracket(self, i: int) -> None:
        t, before, then = self.toks[i], _at(self.toks, i - 1), _at(self.toks, i + 1)
        if t.text == "{":
            is_block = then.text == "(" or (then.upper in _CLAUSES | {"OPTIONAL"} and _at(self.toks, i + 2).text != ":")
            kind = "block" if is_block else "map"
        elif t.text == "[":
            kind = "rel" if before.text == "-" else "list"
        elif before.upper == "FOREACH":
            kind = "foreach"
        elif self.clause in _PATTERN and (before.kind != "word" or before.upper in _PATTERN | {"SHORTESTPATH"}):
            kind = "node"
        else:
            kind = "paren"
        variable = None
        if kind in ("node", "rel") and then.kind == "word":
            after = _at(self.toks, i + 2)
            if after.text in (":", ")", "]", "{", "*") or after.kind == "mark":
                variable = then.text
                if self.clause in _PATTERN:
                    self.patterns[-1].variables.add(variable)
        self.stack.append({"kind": kind, "variable": variable, "marked": False, "typed": False})

    def close_bracket(self) -> None:
        if not self.stack:
            return
        frame = self.stack.pop()
        if frame["marked"] and not frame["typed"] and self.clause in _PATTERN:
            self.name(UNRESOLVED_KEY, self.verb(), frame["variable"])

    def name(self, key: str, access: str, variable: str | None) -> None:
        self.emit(key, access)
        if variable:
            self.bound.setdefault(variable, set()).add(key)
        if self.clause in _PATTERN:
            self.patterns[-1].names.add(key)

    def colon(self, i: int) -> int:
        """The label or type names after the ``:`` at ``i``; the index to resume at."""
        before = _at(self.toks, i - 1)
        variable = before.text if before.kind == "word" else None
        frame = self.stack[-1] if self.stack else None
        if frame:
            frame["typed"] = True
        prefix = "rel" if frame and frame["kind"] == "rel" else "label"
        access = self.verb()
        if self.clause in _ITEMS and not (variable and variable in self.targets and self.at_clause_level()):
            access = READS
        in_pattern = frame and frame["kind"] in ("node", "rel", "paren")
        j = i + 1
        while True:
            t = _at(self.toks, j)
            if t.kind == "none":
                return j
            if t.kind in ("word", "name") and not _glued(self.toks, j):
                text = t.text[1:-1] if t.kind == "name" else t.text
                readable = UNKNOWN not in text and UNKNOWN_VALUE not in text
                self.name(f"{prefix}:{text}" if readable else UNRESOLVED_KEY, access, variable)
            else:
                self.name(UNRESOLVED_KEY, access, variable)
                if t.kind not in ("word", "mark", "str", "name"):
                    return j
                while _at(self.toks, j + 1).kind in ("word", "mark") and _at(self.toks, j + 1).start == t.end:
                    j += 1
                    t = self.toks[j]
            j += 1
            sep = _at(self.toks, j).text
            if not (sep == ":" or (sep == "|" and in_pattern)):
                return j
            j += 2 if sep == "|" and _at(self.toks, j + 1).text == ":" else 1

    def finish(self) -> None:
        for source, alias in self.aliases:
            if source in self.bound:
                self.bound.setdefault(alias, set()).update(self.bound[source])
        for pattern in self.patterns:
            keys = set(pattern.names)
            for variable in pattern.variables:
                keys |= self.bound.get(variable, set())
            if not keys:
                self.emit(UNRESOLVED_KEY, pattern.access)
            if pattern.path:
                self.bound.setdefault(pattern.path, set()).update(keys)
        for variable in set(self.targets):
            for key in self.bound.get(variable) or {UNRESOLVED_KEY}:
                self.emit(key, WRITES)


# ---------------------------------------------------------------------------------------------
# SQL.
# ---------------------------------------------------------------------------------------------

_SQL_VALUE_WORDS = frozenset({"SELECT", "WHERE", "AND", "OR", "NOT", "IN", "LIKE", "ILIKE", "BETWEEN", "HAVING",
                              "VALUES", "LIMIT", "OFFSET", "BY", "ON", "SET", "RETURNING", "CASE", "WHEN", "THEN",
                              "ELSE", "IS", "AS", "DISTINCT", "ALL"})
_SQL_RESERVED = _SQL_VALUE_WORDS | {"FROM", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "OUTER", "NATURAL",
                                    "GROUP", "ORDER", "UNION", "EXCEPT", "INTERSECT", "FOR", "USING", "WINDOW",
                                    "INSERT", "UPDATE", "DELETE", "INTO", "WITH"}
_CREATE_MODIFIERS = frozenset({"OR", "REPLACE", "TEMP", "TEMPORARY", "UNLOGGED", "VIRTUAL", "UNIQUE", "MATERIALIZED",
                               "GLOBAL", "LOCAL"})
_FROM_FUNCTIONS = frozenset({"EXTRACT", "TRIM", "SUBSTRING", "OVERLAY"})  # ``FROM`` inside them names no table


def _is_query_sql(toks: list[_Tok]) -> bool:
    """Whether the text opens like an SQL statement."""
    i = 0
    while _at(toks, i).upper in ("EXPLAIN", "ANALYZE", "QUERY", "PLAN") or _at(toks, i).text == "(":
        i += 1
    first, then = _at(toks, i).upper, _at(toks, i + 1)
    if then.kind == "mark" and first in ("INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "ALTER", "DROP",
                                         "TRUNCATE", "MERGE", "WITH"):
        return True
    if first in ("SELECT", "TRUNCATE", "WITH"):
        return True
    if first in ("INSERT", "REPLACE", "MERGE"):
        return then.upper in ("INTO", "OR", "IGNORE")
    if first == "UPDATE":
        return any(t.upper == "SET" or t.kind == "mark" for t in toks[i:])
    if first == "DELETE":
        return then.upper == "FROM"
    if first == "CREATE":
        return then.upper in _CREATE_MODIFIERS | {"TABLE", "VIEW", "INDEX", "TRIGGER"}
    return first in ("ALTER", "DROP") and then.upper in ("TABLE", "VIEW", "INDEX", "MATERIALIZED")


class _Sql:
    """One statement."""

    def __init__(self, toks: list[_Tok], out: set):
        self.toks = toks
        self.out = out
        self.used: set[int] = set()  # unreadable pieces already accounted for as table names
        self.ctes: set[str] = set()
        self.op: str | None = None  # set while the names of a schema statement are read
        self.objects: list[tuple[str | None, str, int]] = []  # (key or None when unreadable, op, offset)
        self.closing: dict[int, int] = {}
        opened = []
        for i, t in enumerate(toks):
            if t.text == "(":
                opened.append(i)
            elif t.text == ")" and opened:
                self.closing[opened.pop()] = i

    def word(self, i: int) -> str:
        return _at(self.toks, i).upper

    def skip(self, i: int, *words: str) -> int:
        while self.word(i) in words:
            i += 1
        return i

    def table(self, i: int, access: str) -> int:
        """Emit the table named at ``i``, if one is; the index after it (``i`` when there is none)."""
        t = _at(self.toks, i)
        unreadable = t.kind == "mark"
        if not unreadable and (t.kind not in ("word", "name") or t.upper in _SQL_RESERVED):
            return i
        start = i
        unreadable = unreadable or _glued(self.toks, i)
        while True:  # take the last part of ``schema.table``, or everything glued to an unreadable piece
            here, after = self.toks[i], _at(self.toks, i + 1)
            if after.text == "." and _at(self.toks, i + 2).kind in ("word", "name", "mark"):
                i += 2
            elif after.kind in ("word", "mark") and after.start == here.end and "mark" in (here.kind, after.kind):
                i += 1
            else:
                break
            unreadable = unreadable or self.toks[i].kind == "mark" or _glued(self.toks, i)
        self.used.update(range(start, i + 1))
        t = self.toks[i]
        if t.kind == "name":
            name = t.text[1:-1]
            unreadable = unreadable or UNKNOWN in name or UNKNOWN_VALUE in name
        else:
            name = t.text.lower()
        if self.op:
            self.objects.append((None if unreadable else f"table:{name}", self.op, t.start))
        if unreadable:
            self.out.add((KIND, UNRESOLVED_KEY, WRITES if access == DEFINES else access))
        elif not (access == READS and (name in self.ctes or _at(self.toks, i + 1).text == "(")):
            self.out.add((KIND, f"table:{name}", access))
        return i + 1

    def tables(self, i: int, access: str) -> None:
        """A comma-separated list of table references, each with an optional alias."""
        while True:
            i = self.skip(i, "ONLY")
            if _at(self.toks, i).text == "(":
                end = self.closing.get(i)
                if end is None:
                    return
                i = end + 1
            else:
                end = self.table(i, access)
                if end == i:
                    return
                i = end
            i = self.skip(i, "AS")
            alias = _at(self.toks, i)
            if alias.kind in ("word", "name") and alias.upper not in _SQL_RESERVED:
                i += 1
            if _at(self.toks, i).text != ",":
                return
            i += 1

    def find_ctes(self) -> None:
        if self.word(0) != "WITH":
            return
        for i, t in enumerate(self.toks):
            if t.kind != "word":
                continue
            j = i + 1
            if _at(self.toks, j).text == "(":
                j = self.closing.get(j, j) + 1
            if self.word(j) == "AS" and _at(self.toks, j + 1).text == "(":
                self.ctes.add(t.text.lower())

    def run(self) -> None:
        self.find_ctes()
        functions: list[str] = []
        for i, t in enumerate(self.toks):
            word, before = t.upper, _at(self.toks, i - 1)
            if t.text == "(":
                functions.append(before.upper)
            elif t.text == ")" and functions:
                functions.pop()
            elif t.kind == "open":
                self.unknown_fragment()
            elif t.kind == "mark":
                if i not in self.used and not functions and not (
                        before.kind == "mark" or before.text in _VALUE_PUNCT or before.upper in _SQL_VALUE_WORDS):
                    self.unknown_fragment()
            elif word == "FROM":
                if before.upper == "DISTINCT" or (functions and functions[-1] in _FROM_FUNCTIONS):
                    continue
                self.tables(i + 1, WRITES if before.upper == "DELETE" else READS)
            elif word in ("JOIN", "USING"):
                if _at(self.toks, i + 1).text != "(":
                    self.tables(i + 1, READS)
            elif word == "INTO":
                self.table(i + 1, WRITES)
            elif word == "UPDATE" and before.upper not in ("FOR", "ON", "DO", "KEY", "BEFORE", "AFTER", "OF", "OR"):
                j = i + 1
                if self.word(j) == "OR":
                    j += 2
                self.table(self.skip(j, "ONLY"), WRITES)
            elif word == "CREATE":
                self.op = "create"
                self.create(i + 1)
                self.op = None
            elif word in ("ALTER", "DROP") and self.word(self.skip(i + 1, "MATERIALIZED")) in ("TABLE", "VIEW"):
                j = self.skip(i + 1, "MATERIALIZED") + 1
                self.op = word.lower()
                if word == "ALTER" and any(self.word(k) == "RENAME" and self.word(k + 1) == "TO" for k in range(j, len(self.toks))):
                    self.op = "rename"
                self.tables(self.skip(j, "IF", "EXISTS"), WRITES)
                if self.op == "rename":
                    for k in range(j, len(self.toks)):
                        if self.word(k) == "RENAME" and self.word(k + 1) == "TO":
                            self.table(k + 2, WRITES)
                self.op = None
            elif word == "TRUNCATE":
                self.tables(self.skip(i + 1, "TABLE"), WRITES)

    def create(self, i: int) -> None:
        while self.word(i) in _CREATE_MODIFIERS:
            i += 1
        if self.word(i) in ("TABLE", "VIEW"):
            self.table(self.skip(i + 1, "IF", "NOT", "EXISTS"), DEFINES)
        elif self.word(i) == "INDEX":
            while i < len(self.toks) and self.word(i) != "ON":
                i += 1
            self.table(self.skip(i + 1, "ONLY"), DEFINES)

    def unknown_fragment(self) -> None:
        self.out.update({(KIND, UNRESOLVED_KEY, READS), (KIND, UNRESOLVED_KEY, WRITES)})


# ---------------------------------------------------------------------------------------------

_LANGUAGES = {  # language: (opens like a query, clause words that make a text with an unknown opening one, reader)
    "cypher": (_is_query_cypher, _PATTERN | _ITEMS | {"RETURN", "UNWIND", "CALL", "DROP"}, _Cypher),
    "sql": (_is_query_sql, frozenset({"SELECT", "INSERT", "UPDATE", "DELETE", "FROM", "JOIN"}), _Sql),
}


def schema_objects(text: str) -> list[tuple[str | None, str, int]]:
    """``(key, op, line)`` for every table, view or indexed table an SQL script creates, alters, drops or renames, in order.

    ``op`` is ``create``, ``alter``, ``drop`` or ``rename``; ``key`` is ``table:<name>``, or ``None`` when the name (or, after an
    unterminated quote, the rest of the script) cannot be read."""
    toks = _tokenize(text, "sql")
    newlines = [m.start() for m in re.finditer("\n", text)]
    found: list[tuple[str | None, str, int]] = []
    for statement in _statements(toks):
        reader = _Sql(statement, set())
        reader.run()
        found += reader.objects
    found += [(None, "create", t.start) for t in toks if t.kind == "open"]
    return [(key, op, bisect_right(newlines, at) + 1) for key, op, at in sorted(found, key=lambda o: o[2])]


def parse(text: str, language: str):
    """The ``(kind, key, access)`` triples of one query text, or :data:`UNPARSED` (see the module docstring)."""
    if language not in _LANGUAGES:
        raise ValueError(f"language must be one of {sorted(_LANGUAGES)}, got {language!r}")
    is_query, clause_words, reader = _LANGUAGES[language]
    toks = _tokenize(text, language)
    out: set[tuple[str, str, str]] = set()
    if not is_query(toks):
        if not any(t.kind == "mark" or (t.kind in ("str", "name") and re.fullmatch(_MARK, t.text[1:-1])) for t in toks):
            return ()
        if not any(t.upper in clause_words for t in toks):
            return UNPARSED
        out.update({(KIND, UNRESOLVED_KEY, READS), (KIND, UNRESOLVED_KEY, WRITES)})
    for statement in _statements(toks):
        reader(statement, out).run()
    return tuple(sorted(out))
