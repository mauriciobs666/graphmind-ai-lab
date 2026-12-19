"""UNWIRED spike: isolation of a read from a write inside one Cypher text (``docs/plans/connected-code-graph-p3-a8-join.md`` §3.1).

Moved verbatim out of ``ccg/embedded.py`` so the assembly code (and its snapshotId) stays unchanged. Not imported by anything under
``ccg/``, ``clients/``, ``eval/`` or ``extractors/``. See ``README.md``.
"""
from __future__ import annotations

import re
import sys
from bisect import bisect_right
from typing import NamedTuple

from ccg.embedded import (DEFINES, KIND, READS, UNPARSED, UNRESOLVED_KEY, WRITES, _CLAUSES, _NONE, _SCHEMA_OBJECTS, _Cypher, _Tok, _at,
                          _glued, _is_query_cypher, _statements, _tokenize, parse)



# ---------------------------------------------------------------------------------------------
# Isolation of a read from a write inside one Cypher text (``docs/plans/connected-code-graph-p3-a8-join.md`` §3.1).
# ---------------------------------------------------------------------------------------------
#
# A pure function over text, nothing here is wired into the walk, the bundle or the graph. ``isolations`` consumes a fixed clause
# grammar and says ``None`` (no claim: every pair stays linked) for anything left over; it never says "isolated by default".

_ISO_HEADS = frozenset({"MATCH", "MERGE", "CREATE", "SET", "REMOVE", "DELETE", "WITH", "UNWIND", "FOREACH", "RETURN", "UNION"})
_ISO_FOREIGN = frozenset({"CALL", "LOAD", "USING", "YIELD"})            # a clause the grammar does not place
_ISO_UPDATES = frozenset({"CREATE", "MERGE", "SET", "REMOVE", "DELETE", "FOREACH"})
_ISO_WRITES = frozenset({"CREATE", "MERGE", "SET", "REMOVE", "DELETE"})
_ISO_KEYWORDS = frozenset({"AS", "AND", "OR", "XOR", "NOT", "IN", "IS", "CASE", "WHEN", "THEN", "ELSE", "DISTINCT", "STARTS",
                           "ENDS", "WITH", "CONTAINS", "WHERE", "BY", "ASC", "ASCENDING", "DESC", "DESCENDING"})
_ISO_CONSTANTS = frozenset({"TRUE", "FALSE", "NULL", "END"})            # operands that are not variables
_ISO_AGGREGATES = frozenset({"count", "collect", "sum", "avg", "min", "max", "stdev", "stdevp", "percentilecont",
                             "percentiledisc"})
_ISO_PUNCT = frozenset({"+", "-", "*", "/", "%", "^", "=", "<>", "<", ">", "<=", ">=", "=~", ".", "..", ",", ":", "|",
                        "(", ")", "[", "]", "{", "}"})
_ISO_OPEN, _ISO_CLOSE = {"(": ")", "[": "]", "{": "}"}, {")": "(", "]": "[", "}": "{"}
_ISO_PARAMETER = re.compile(r"\$(?:[A-Za-z_]\w*|\d+)")


class _Unread(Exception):
    """The text holds something the grammar does not place: no claim. The message names the check (function and line)."""


def _unread(condition: bool = True) -> None:
    if condition:
        frame = sys._getframe(1)
        raise _Unread(f"{frame.f_code.co_name}:{frame.f_lineno}")


def _is_op(t: _Tok, text: str) -> bool:
    return t.kind == "punct" and t.text == text


def _iso_name(t: _Tok) -> str:
    return t.text[1:-1] if t.kind == "name" else t.text


def _iso_matching(toks: list[_Tok], i: int, hi: int) -> int:
    """The index of the bracket closing the one at ``i`` (``_Unread`` when unbalanced or crossed)."""
    stack = []
    for j in range(i, hi):
        t = toks[j]
        if t.kind != "punct":
            continue
        if t.text in _ISO_OPEN:
            stack.append(t.text)
        elif t.text in _ISO_CLOSE:
            _unread(not stack or stack.pop() != _ISO_CLOSE[t.text])
            if not stack:
                return j
    raise _Unread


class _Rec:
    """One clause: its keyword at ``start``, its body ``[lo, hi)``, the ``UNION`` branch it is in and the ``FOREACH`` headers around it."""

    def __init__(self, kind: str, start: int, lo: int, hi: int, unit: int, foreach: tuple):
        self.kind, self.start, self.lo, self.hi, self.unit, self.foreach = kind, start, lo, hi, unit, foreach
        self.uses: set[str] = set()         # identifiers the clause consumes (pattern, properties, expressions, guards)
        self.binds: set[str] = set()        # variables it binds that were not in scope before
        self.scope_in: frozenset = frozenset()
        self.items: list = []               # WITH/RETURN: (uses, alias, aggregate?, plain identifier)
        self.star = self.distinct = False
        self.select_uses: set[str] = set()  # WHERE, ORDER BY, SKIP, LIMIT
        self.var: str | None = None         # FOREACH / UNWIND variable
        self.optional = False               # an OPTIONAL MATCH


def _iso_head(toks: list[_Tok], i: int):
    """``(kind, tokens)`` when the word at ``i`` opens a clause, ``('MOD', 1)`` for a sub-clause, else ``None``."""
    t, before, then = toks[i], _at(toks, i - 1), _at(toks, i + 1)
    word = t.upper
    if t.kind != "word" or before.text in (".", ":") or before.upper == "AS" or then.text == ":":
        return None
    on_merge = before.upper == "ON" or (before.upper in ("CREATE", "MATCH") and _at(toks, i - 2).upper == "ON")
    if word == "OPTIONAL":
        return ("OPTIONAL", 2) if then.upper == "MATCH" else None
    if word == "DETACH":
        return ("DELETE", 2) if then.upper == "DELETE" else None
    if word == "ORDER":
        return ("MOD", 2) if then.upper == "BY" else None
    if word in ("SKIP", "LIMIT", "WHERE"):
        return ("MOD", 1)
    if word == "ON":
        return ("ON", 1) if then.upper in ("CREATE", "MATCH") else None
    if word in _ISO_FOREIGN:
        _unread()
    if word not in _ISO_HEADS or (word == "WITH" and before.upper in ("STARTS", "ENDS")):
        return None
    if on_merge and word in ("CREATE", "MATCH", "SET"):
        return None
    if word == "CREATE" and then.upper in _SCHEMA_OBJECTS:
        _unread()
    return (word, 1)


def _iso_records(toks: list[_Tok], lo: int, hi: int, unit: int = 0, foreach: tuple = (), nested: bool = False) -> list[_Rec]:
    """The clauses of ``toks[lo:hi]`` in source order, ``FOREACH`` bodies flattened after their header."""
    heads, depth, i = [], 0, lo
    while i < hi:
        t = toks[i]
        if t.kind == "punct" and t.text in _ISO_OPEN:
            depth += 1
        elif t.kind == "punct" and t.text in _ISO_CLOSE:
            depth -= 1
            _unread(depth < 0)
        elif depth == 0:
            head = _iso_head(toks, i)
            if head:
                heads.append((i, head[0], head[1]))
                i += head[1]
                continue
        i += 1
    _unread(depth != 0 or not heads or heads[0][0] != lo or heads[0][1] in ("MOD", "ON"))
    recs: list[_Rec] = []
    clause_heads = [h for h in heads if h[1] not in ("MOD", "ON")]
    for n, (at, kind, size) in enumerate(clause_heads):
        end = clause_heads[n + 1][0] if n + 1 < len(clause_heads) else hi
        if kind == "UNION":
            _unread(nested or n + 1 == len(clause_heads) or end - at - 1 not in (0, 1) or (end - at == 2 and _at(toks, at + 1).upper != "ALL"))
            unit += 1
            continue
        if kind == "FOREACH":
            recs += _iso_foreach(toks, at, end, unit, foreach)
            continue
        _unread(nested and kind not in _ISO_UPDATES)
        recs.append(_Rec("MATCH" if kind == "OPTIONAL" else kind, at, at + size, end, unit, foreach))
        recs[-1].optional = kind == "OPTIONAL"
    return recs


def _iso_foreach(toks: list[_Tok], at: int, end: int, unit: int, foreach: tuple) -> list[_Rec]:
    _unread(not _is_op(_at(toks, at + 1), "("))
    close = _iso_matching(toks, at + 1, end)
    _unread(close != end - 1)
    var, kw = _at(toks, at + 2), _at(toks, at + 3)
    _unread(var.kind not in ("word", "name") or kw.upper != "IN")
    depth, bar = 0, None
    for j in range(at + 4, close):
        t = toks[j]
        if t.kind == "punct" and t.text in _ISO_OPEN:
            depth += 1
        elif t.kind == "punct" and t.text in _ISO_CLOSE:
            depth -= 1
        elif depth == 0 and _is_op(t, "|"):
            bar = j
            break
    _unread(bar is None or bar == at + 4 or bar + 1 >= close)
    head = _Rec("FOREACH", at, at + 4, bar, unit, foreach)
    head.var = _iso_name(var)
    return [head] + _iso_records(toks, bar + 1, close, unit, foreach + (head,), nested=True)


# -- expressions ------------------------------------------------------------------------------

def _iso_expr(toks: list[_Tok], lo: int, hi: int) -> set[str]:
    """The variables an expression uses; validates the tokens (a word, a literal, a parameter or an allowed operator, brackets
    balanced, no two operands side by side, no block)."""
    uses: set[str] = set()
    frames: list[str] = []
    scopes: list[tuple[set, set, bool, int]] = []                 # per frame: its comprehension variable, the uses inside, may it bind one, where it opens
    end_operand = False                                           # the previous token ends an operand

    def use(name: str) -> None:
        (scopes[-1][1] if scopes else uses).add(name)

    for i in range(lo, hi):
        t, before, after = toks[i], _at(toks, i - 1) if i > lo else _NONE, _at(toks, i + 1) if i + 1 < hi else _NONE
        word = t.upper
        if t.kind == "mark":
            _unread(not _ISO_PARAMETER.fullmatch(t.text) or end_operand)
            end_operand = True
        elif t.kind == "str":
            _unread(end_operand)
            end_operand = True
        elif t.kind == "name":
            _unread(end_operand and not _is_op(before, ":"))
            if not (_is_op(before, ":") and frames[-1:] != ["map"]) and not _is_op(before, "."):
                use(_iso_name(t))
            end_operand = True
        elif t.kind == "word":
            keyword = word in _ISO_KEYWORDS
            label = _is_op(before, ":") and frames[-1:] != ["map"]
            type_after_bar = _is_op(before, "|") and frames[-1:] == ["rel"]
            _unread(end_operand and not keyword and word != "END" and not _is_op(before, ".") and not label)
            if keyword:
                end_operand = False
                continue
            if t.text[0].isdigit() or word in _ISO_CONSTANTS or _is_op(before, ".") or label or type_after_bar:
                pass
            elif frames[-1:] == ["map"] and _is_op(after, ":") and before.text in ("{", ","):
                pass                                              # a map key
            elif _is_op(after, "("):
                pass                                              # a function name
            elif scopes and scopes[-1][2] and after.upper == "IN" and i - 1 == scopes[-1][3]:
                scopes[-1][0].add(t.text)                         # the variable of a comprehension or quantifier
            else:
                use(t.text)
            end_operand = True
        elif t.kind == "punct":
            text = t.text
            _unread(text not in _ISO_PUNCT)
            if text in _ISO_OPEN:
                if text == "{":
                    block = _is_op(after, "(") or (after.upper in _CLAUSES | {"OPTIONAL"} and _at(toks, i + 2).text != ":")
                    _unread(block)
                    frames.append("map")
                elif text == "[":
                    frames.append("rel" if _is_op(before, "-") or _is_op(before, "<") else "list")
                else:
                    _unread(end_operand and before.kind != "word")
                    frames.append("paren")
                binds = frames[-1] == "list" or (frames[-1] == "paren" and before.upper in ("ANY", "ALL", "NONE", "SINGLE"))
                scopes.append((set(), set(), binds, i))
                end_operand = False
            elif text in _ISO_CLOSE:
                _unread(not frames)
                frames.pop()
                local, inner, _, _ = scopes.pop()
                (scopes[-1][1] if scopes else uses).update(inner - local)
                end_operand = True
            elif text == ":":
                in_map = frames[-1:] == ["map"]
                _unread(in_map and not end_operand)                # a map key stands before it
                _unread(not in_map and (i + 1 >= hi or toks[i + 1].kind not in ("word", "name")))   # a label stands after it
                end_operand = False
            else:
                end_operand = False
        else:
            raise _Unread
    _unread(frames)
    return uses


def _iso_split(toks: list[_Tok], lo: int, hi: int, sep: str = ",") -> list[tuple[int, int]]:
    """The ranges between top-level ``sep`` tokens."""
    out, depth, start = [], 0, lo
    for i in range(lo, hi):
        t = toks[i]
        if t.kind == "punct" and t.text in _ISO_OPEN:
            depth += 1
        elif t.kind == "punct" and t.text in _ISO_CLOSE:
            depth -= 1
        elif depth == 0 and _is_op(t, sep):
            out.append((start, i))
            start = i + 1
    out.append((start, hi))
    _unread(any(a >= b for a, b in out))
    return out


# -- patterns ---------------------------------------------------------------------------------

def _iso_labels(toks: list[_Tok], i: int, hi: int) -> int:
    """``toks[i]`` is the ``:`` that opens a label or type list: the index after the names (``:A:B``, ``:A|B``, ``:A|:B``)."""
    while True:
        j = i + 1
        _unread(j >= hi or toks[j].kind not in ("word", "name") or _glued(toks, j))
        j += 1
        if j < hi and _is_op(toks[j], ":"):
            i = j
        elif j < hi and _is_op(toks[j], "|"):
            i = j + 1 if _is_op(_at(toks, j + 1), ":") else j
        else:
            return j


def _iso_pattern(toks: list[_Tok], lo: int, hi: int, scope: set[str], uses: set[str], binds: set[str]) -> None:
    """A comma-separated pattern list (``MATCH``, ``MERGE``, ``CREATE``): the variables it uses and binds."""
    def variable(name: str) -> None:
        (uses if name in scope or name in binds else binds).add(name)

    def node(i: int) -> int:
        _unread(not _is_op(_at(toks, i), "("))
        close = _iso_matching(toks, i, hi)
        j = i + 1
        if toks[j].kind in ("word", "name") and j < close:
            variable(_iso_name(toks[j]))
            j += 1
        if j < close and _is_op(toks[j], ":"):
            j = _iso_labels(toks, j, close)
        if j < close and _is_op(toks[j], "{"):
            end = _iso_matching(toks, j, close)
            uses.update(_iso_expr(toks, j, end + 1))
            j = end + 1
        _unread(j != close)
        return close + 1

    def relation(i: int) -> int:
        if _is_op(_at(toks, i), "<"):
            i += 1
        _unread(not _is_op(_at(toks, i), "-"))
        i += 1
        if _is_op(_at(toks, i), "["):
            close = _iso_matching(toks, i, hi)
            j = i + 1
            if toks[j].kind in ("word", "name") and j < close:
                variable(_iso_name(toks[j]))
                j += 1
            if j < close and _is_op(toks[j], ":"):
                j = _iso_labels(toks, j, close)
            if j < close and _is_op(toks[j], "*"):
                j += 1
                while j < close and (toks[j].kind == "word" and toks[j].text[0].isdigit() or _is_op(toks[j], "..")
                                     or toks[j].kind == "mark"):
                    _iso_expr(toks, j, j + 1)             # a parameter bound is validated, a number is nothing
                    j += 1
            if j < close and _is_op(toks[j], "{"):
                end = _iso_matching(toks, j, close)
                uses.update(_iso_expr(toks, j, end + 1))
                j = end + 1
            _unread(j != close)
            i = close + 1
        _unread(not _is_op(_at(toks, i), "-"))
        i += 1
        if _is_op(_at(toks, i), ">"):
            i += 1
        return i

    def element(i: int, end: int) -> int:
        if toks[i].kind == "word" and _is_op(_at(toks, i + 1), "="):
            variable(toks[i].text)
            i += 2
        if toks[i].upper in ("SHORTESTPATH", "ALLSHORTESTPATHS") and _is_op(_at(toks, i + 1), "("):
            close = _iso_matching(toks, i + 1, end)
            inner = element_chain(i + 2, close)
            _unread(inner != close)
            return close + 1
        return element_chain(i, end)

    def element_chain(i: int, end: int) -> int:
        i = node(i)
        while i < end and (_is_op(toks[i], "-") or _is_op(toks[i], "<")):
            i = node(relation(i))
        return i

    for a, b in _iso_split(toks, lo, hi):
        _unread(element(a, b) != b)


# -- records ----------------------------------------------------------------------------------

def _iso_has_aggregate(toks: list[_Tok], lo: int, hi: int) -> bool:
    return any(toks[i].kind == "word" and toks[i].text.lower() in _ISO_AGGREGATES and _is_op(_at(toks, i + 1), "(")
               for i in range(lo, hi))


def _iso_modifiers(toks: list[_Tok], lo: int, hi: int):
    """Split a ``WITH``/``RETURN``/``MATCH`` body at its top-level ``ORDER BY``, ``SKIP``, ``LIMIT`` and ``WHERE``."""
    cuts, depth, i = [], 0, lo
    while i < hi:
        t = toks[i]
        if t.kind == "punct" and t.text in _ISO_OPEN:
            depth += 1
        elif t.kind == "punct" and t.text in _ISO_CLOSE:
            depth -= 1
        elif depth == 0 and (head := _iso_head(toks, i)) and head[0] == "MOD":
            cuts.append((i, toks[i].upper, head[1]))
            i += head[1]
            continue
        i += 1
    names = [c[1] for c in cuts]
    _unread(len(set(names)) != len(names))
    order = ["ORDER", "SKIP", "LIMIT", "WHERE"]
    _unread([order.index(n) for n in names] != sorted(order.index(n) for n in names))
    body_hi = cuts[0][0] if cuts else hi
    parts = {}
    for n, (at, name, size) in enumerate(cuts):
        end = cuts[n + 1][0] if n + 1 < len(cuts) else hi
        parts[name] = (at + size, end)
    return body_hi, parts


def _iso_analyse(toks: list[_Tok], rec: _Rec, scope: set[str]) -> None:
    """Fill ``rec.uses`` / ``binds`` / ``items`` and extend ``scope`` the way the clause does."""
    rec.scope_in = frozenset(scope)
    kind, lo, hi = rec.kind, rec.lo, rec.hi
    if kind in ("MATCH", "MERGE", "CREATE"):
        body_hi, parts = _iso_modifiers(toks, lo, hi) if kind == "MATCH" else (hi, {})
        _unread(set(parts) - {"WHERE"})
        if kind == "MERGE":
            cut = next((i for i in range(lo, hi) if toks[i].upper == "ON" and _iso_head(toks, i)), hi)
            body_hi = cut
            for a, b in _iso_on_parts(toks, cut, hi):
                _iso_set_items(toks, a, b, rec.uses)
            _unread(len(_iso_split(toks, lo, body_hi)) != 1)
        _unread(body_hi <= lo)
        _iso_pattern(toks, lo, body_hi, scope, rec.uses, rec.binds)
        if "WHERE" in parts:
            a, b = parts["WHERE"]
            _unread(a >= b)
            rec.uses |= _iso_expr(toks, a, b)
        scope |= rec.binds
    elif kind == "SET":
        _iso_set_items(toks, lo, hi, rec.uses)
    elif kind == "REMOVE":
        for a, b in _iso_split(toks, lo, hi):
            _unread(toks[a].kind not in ("word", "name") or _at(toks, a + 1).text not in (".", ":"))
            rec.uses |= _iso_expr(toks, a, b)
    elif kind == "DELETE":
        for a, b in _iso_split(toks, lo, hi):
            rec.uses |= _iso_expr(toks, a, b)
    elif kind == "UNWIND":
        as_at = next((i for i in range(hi - 1, lo - 1, -1) if toks[i].upper == "AS" and toks[i].kind == "word"), None)
        _unread(as_at is None or as_at == lo or as_at + 2 != hi or toks[as_at + 1].kind not in ("word", "name"))
        rec.uses |= _iso_expr(toks, lo, as_at)
        rec.var = _iso_name(toks[as_at + 1])
        rec.binds = {rec.var}
        scope |= rec.binds
    elif kind == "FOREACH":
        rec.uses |= _iso_expr(toks, lo, hi)
        scope.add(rec.var)
    elif kind in ("WITH", "RETURN"):
        _iso_projection(toks, rec, scope)
    else:
        raise _Unread


def _iso_on_parts(toks: list[_Tok], cut: int, hi: int):
    """``ON CREATE SET ...`` / ``ON MATCH SET ...`` after a ``MERGE`` pattern: the item ranges."""
    marks = [i for i in range(cut, hi) if toks[i].kind == "word" and toks[i].upper == "ON" and _iso_head(toks, i)]
    for n, at in enumerate(marks):
        end = marks[n + 1] if n + 1 < len(marks) else hi
        _unread(_at(toks, at + 2).upper != "SET" or at + 3 >= end)
        yield at + 3, end


def _iso_set_items(toks: list[_Tok], lo: int, hi: int, uses: set[str]) -> None:
    """``SET`` items: ``n.p = e``, ``n = {..}``, ``n += {..}``, ``n:Label``."""
    for a, b in _iso_split(toks, lo, hi):
        _unread(toks[a].kind not in ("word", "name") or _at(toks, a + 1).text not in (".", "=", "+=", ":"))
        if toks[a + 1].text == ":":
            uses |= _iso_expr(toks, a, b)
            continue
        eq = next((i for i in range(a, b) if toks[i].kind == "punct" and toks[i].text in ("=", "+=")), None)
        _unread(eq is None or eq + 1 >= b)
        uses |= _iso_expr(toks, a, eq)
        uses |= _iso_expr(toks, eq + 1, b)


def _iso_projection(toks: list[_Tok], rec: _Rec, scope: set[str]) -> None:
    body_hi, parts = _iso_modifiers(toks, rec.lo, rec.hi)
    lo = rec.lo
    if _at(toks, lo).upper == "DISTINCT" and toks[lo].kind == "word":
        rec.distinct = True
        lo += 1
    _unread(set(parts) - {"ORDER", "SKIP", "LIMIT"} - ({"WHERE"} if rec.kind == "WITH" else set()))
    aliases: list[str] = []
    for a, b in _iso_split(toks, lo, body_hi):
        if b == a + 1 and _is_op(toks[a], "*"):
            rec.star = True
            continue
        as_at = b - 2 if b - a >= 3 and toks[b - 2].upper == "AS" and toks[b - 2].kind == "word" else None
        end = as_at if as_at is not None else b
        uses = _iso_expr(toks, a, end)
        plain = _iso_name(toks[a]) if end == a + 1 and toks[a].kind in ("word", "name") and toks[a].upper not in _ISO_CONSTANTS else None
        alias = _iso_name(toks[b - 1]) if as_at is not None else plain
        _unread(as_at is not None and toks[b - 1].kind not in ("word", "name"))
        _unread(alias is None and rec.kind == "WITH")
        rec.items.append((uses, alias, _iso_has_aggregate(toks, a, end), plain))
        if alias:
            aliases.append(alias)
    for name, (a, b) in parts.items():
        _unread(a >= b)
        if name == "ORDER":
            for x, y in _iso_split(toks, a, b):
                if toks[y - 1].upper in ("ASC", "ASCENDING", "DESC", "DESCENDING") and toks[y - 1].kind == "word":
                    y -= 1
                    _unread(x >= y)
                rec.select_uses |= _iso_expr(toks, x, y)
        else:
            rec.select_uses |= _iso_expr(toks, a, b)
    if rec.kind == "WITH":
        rec.binds = set(aliases)
        scope_after = set(aliases) | (set(scope) if rec.star else set())
        scope.clear()
        scope |= scope_after
    for uses, *_ in rec.items:
        rec.uses |= uses


# -- the sweep --------------------------------------------------------------------------------

def _iso_sweep(recs: list[_Rec], i: int) -> dict[int, str]:
    """For a read at the ``OPTIONAL MATCH`` ``recs[i]``: for each later write of the unit, ``""`` if it does not depend on the read,
    else why it may (``selection``, ``multiplicity``, ``value``, ``foreach``)."""
    start = recs[i]
    taint: set[str] = set(start.binds)
    grain: dict[str, frozenset] = {}
    defs: dict[str, frozenset] = {}           # a derived column: the names it is a function of
    for rec in recs[:i]:
        if rec.unit == start.unit and rec.kind == "WITH":
            defs = _iso_derive(rec, defs, [False] * len(rec.items))
    many = True                               # the row count still depends on the read
    broken = False                            # a tainted selection: nothing after is independent
    headers: set[int] = set()
    out: dict[int, str] = {}
    for j in range(i + 1, len(recs)):
        rec = recs[j]
        if rec.unit != start.unit:
            break
        used = bool(rec.uses & taint)
        kind = rec.kind
        if kind == "MATCH":
            if used and not rec.optional:
                broken = True
            elif used:
                many = True
            if used:
                taint |= rec.binds
        elif kind == "UNWIND":
            broken = broken or used
            if used:
                taint |= rec.binds
        elif kind == "FOREACH":
            if used:
                headers.add(id(rec))
                taint.add(rec.var)
        elif kind in _ISO_WRITES:
            out[j] = ("selection" if broken else "multiplicity" if many else "value" if used
                      else "foreach" if any(id(h) in headers for h in rec.foreach) else "")
            if used:
                taint |= rec.binds
        elif kind == "WITH":
            many, broken, taint, grain, defs = _iso_with(rec, taint, grain, defs, many, broken)
    return out


def _iso_with(rec: _Rec, taint: set[str], grain: dict, defs: dict, many: bool, broken: bool):
    """One ``WITH``: the state after it (multiplicity, selection, tainted names, their grain, derived columns)."""
    if rec.star and rec.scope_in & taint:
        return many, True, set(), {}, {}
    tainted = [bool(uses & taint) for uses, *_ in rec.items]
    collapsing = rec.distinct or any(agg for _, _, agg, _ in rec.items)
    keys = [(n, item) for n, item in enumerate(rec.items) if not item[2]]
    after_taint: set[str] = set()
    after_grain: dict[str, frozenset] = {}
    if collapsing and (keys or rec.star):
        plain = {item[3] for n, item in keys if not tainted[n] and item[3] is not None and item[3] == item[1]} | set(rec.scope_in if rec.star else ())
        # what a tainted output of this WITH is a function of: the untainted keys carried by name, and any other untainted key,
        # leaving out the ones that are a function of the rest
        determinants = frozenset({name for name in plain if not (name in defs and defs[name] <= plain)}
                                 | {item[1] for n, item in keys
                                    if not tainted[n] and item[1] and item[1] not in plain and not item[0] <= plain})
        for n, item in keys:
            if not tainted[n]:
                continue
            for name in item[0] & taint:
                if name not in grain or not grain[name] <= plain:
                    broken = True
        for n, (uses, alias, agg, _) in enumerate(rec.items):
            if agg:
                if tainted[n] or many:
                    after_taint.add(alias)
                    after_grain[alias] = determinants
            elif tainted[n]:
                after_taint.add(alias)
                after_grain[alias] = frozenset().union(*(grain.get(name, frozenset()) for name in uses & taint))
        many = False
    else:
        for n, (uses, alias, agg, _) in enumerate(rec.items):
            if tainted[n] or (agg and many):
                after_taint.add(alias)
                if tainted[n] and all(name in grain for name in uses & taint):
                    after_grain[alias] = frozenset().union(*(grain[name] for name in uses & taint))
    reach = taint | after_taint
    if rec.select_uses & reach:
        broken = True
    return many, broken, after_taint, after_grain, _iso_derive(rec, defs, tainted)


def _iso_derive(rec: _Rec, defs: dict, tainted: list[bool]) -> dict[str, frozenset]:
    """After a ``WITH``: the untainted plain-expression columns, each with the names it is a function of (a carried column keeps its own)."""
    out = {name: defs[name] for name in rec.scope_in if rec.star and name in defs}
    for n, (uses, alias, agg, plain_name) in enumerate(rec.items):
        if tainted[n] or agg or not alias:
            continue
        if plain_name == alias:
            if alias in defs:
                out[alias] = defs[alias]
        else:
            out[alias] = frozenset(uses)
    return out


def _iso_statement(toks: list[_Tok]):
    """``(reads, writes, linked)`` of one ``;`` statement: key sets and the ``(read, write)`` pairs that stay linked."""
    i = 0
    while _at(toks, i).upper in ("EXPLAIN", "PROFILE"):
        i += 1
    if _at(toks, i).upper == "CYPHER" and _at(toks, i).kind == "word":
        i += 1
        while _is_op(_at(toks, i + 1), "="):
            _unread(_at(toks, i).kind != "word" or _at(toks, i + 2).kind not in ("str", "word", "mark"))
            i += 3
    recs = _iso_records(toks, i, len(toks))
    scope: set[str] = set()
    unit_of = 0
    for rec in recs:
        if rec.unit != unit_of:
            scope.clear()
            unit_of = rec.unit
        _iso_analyse(toks, rec, scope)
    located = _Located(toks)
    located.run()
    starts = [rec.start for rec in recs]
    reads: dict[int, set[str]] = {}
    writes: dict[int, set[str]] = {}
    for at, key, access in located.events:
        n = bisect_right(starts, at) - 1
        _unread(n < 0)
        if key != UNRESOLVED_KEY:
            (reads if access == READS else writes).setdefault(n, set()).add(key)
    linked: dict[tuple[str, str], str] = {}
    for n, read_keys in reads.items():
        rec = recs[n]
        controlled = not rec.optional                      # a mandatory read (or one inside an expression) controls every later write
        verdict = {} if controlled else _iso_sweep(recs, n)
        for k, write_keys in writes.items():
            other = recs[k]
            if other.unit != rec.unit or k < n:
                continue
            why = "mandatory read" if controlled else verdict.get(k, "unplaced write")
            if why:
                for pair in ((a, b) for a in read_keys for b in write_keys):
                    linked.setdefault(pair, f"{why} (read clause {rec.kind} at token {rec.start}, write clause {other.kind})")
    return located.triples, {key for keys in reads.values() for key in keys}, {key for keys in writes.values() for key in keys}, linked


class _Located(_Cypher):
    """:class:`_Cypher` that remembers the token index each triple came from (same triples, same rules)."""

    def __init__(self, toks: list[_Tok]):
        super().__init__(toks, set())
        self.events: list[tuple[int, str, str]] = []
        self.at = 0
        self.pattern_at: list[int] = []
        self.target_at: list[int] = []

    @property
    def triples(self) -> set[tuple[str, str, str]]:
        return {(KIND, key, access) for _, key, access in self.events}

    def emit(self, key: str, access: str) -> None:
        super().emit(key, access)
        if key == UNRESOLVED_KEY and access == DEFINES:
            access = WRITES
        self.events.append((self.at, key, access))

    def step(self, i: int) -> int:
        self.at = i
        patterns, targets = len(self.patterns), len(self.targets)
        resume = super().step(i)
        self.pattern_at += [i] * (len(self.patterns) - patterns)
        self.target_at += [i] * (len(self.targets) - targets)
        return resume

    def finish(self) -> None:
        for source, alias in self.aliases:
            if source in self.bound:
                self.bound.setdefault(alias, set()).update(self.bound[source])
        for pattern, at in zip(self.patterns, self.pattern_at):
            self.at = at
            keys = set(pattern.names)
            for variable in pattern.variables:
                keys |= self.bound.get(variable, set())
            if not keys:
                self.emit(UNRESOLVED_KEY, pattern.access)
            if pattern.path:
                self.bound.setdefault(pattern.path, set()).update(keys)
        for variable, at in zip(self.targets, self.target_at):
            self.at = at
            for key in self.bound.get(variable) or {UNRESOLVED_KEY}:
                self.emit(key, WRITES)


def isolations(text: str, language: str = "cypher"):
    """The ``(read key, write key)`` pairs of a Cypher text that the query's own semantics prove independent, or ``None``.

    A pair is isolated when every occurrence of the read is either after the write or an ``OPTIONAL MATCH`` whose outcome the write
    cannot see: nothing the write consumes depends on it, and between the two an aggregation (or ``DISTINCT``) keyed on untainted
    values has removed its multiplicity. ``;`` statements and ``UNION`` branches are independent. ``None`` means no claim (every
    pair stays linked): anything the clause grammar does not consume, ``CALL``, a runtime marker, SQL, any error. A pair
    that names :data:`UNRESOLVED_KEY` is never isolated."""
    try:
        return _isolations(text, language)
    except Exception:  # noqa: BLE001 - the guarantee is "no claim", whatever went wrong
        return None


def _isolations(text: str, language: str, reasons: dict | None = None):
    """:func:`isolations` without the catch; ``reasons``, if given, receives each linked pair's first reason."""
    if language != "cypher":
        return None
    toks = _tokenize(text, "cypher")
    if any(t.kind == "open" for t in toks) or not _is_query_cypher(toks):
        return None
    expected = parse(text, "cypher")
    if expected is UNPARSED or not expected:
        return None
    seen: set[tuple[str, str, str]] = set()
    reads: set[str] = set()
    writes: set[str] = set()
    linked: dict[tuple[str, str], str] = {}
    statements = [s for s in _statements(toks) if s]
    _unread(not statements)
    for statement in statements:
        triples, r, w, l = _iso_statement(statement)
        seen |= triples
        reads |= r
        writes |= w
        for pair, why in l.items():
            linked.setdefault(pair, why)
    _unread(seen != set(expected))
    if reasons is not None:
        reasons.update(linked)
    return frozenset((a, b) for a in reads for b in writes) - frozenset(linked)


def isolations_across(texts, language: str = "cypher") -> frozenset:
    """The pairs isolated across the alternative texts of one site: some alternative holds both names, every alternative that holds
    both isolates them, and none holds one without the other. An alternative that holds a clause and makes no claim, or cannot be
    read at all (``UNPARSED``), isolates nothing."""
    held: list[tuple[set, set, object]] = []
    for text in texts:
        facts = parse(text, language)
        if facts is UNPARSED:
            return frozenset()
        if not facts:
            continue                                           # a literal that holds no query clause
        found = isolations(text, language)
        if found is None:
            return frozenset()
        held.append(({k for _, k, a in facts if a == READS}, {k for _, k, a in facts if a == WRITES}, found))
    out = set()
    for a, b in {pair for _, _, found in held for pair in found}:
        both = [(a in r, b in w, found) for r, w, found in held]
        if all(has_a == has_b for has_a, has_b, _ in both) and all((a, b) in found for has_a, _, found in both if has_a):
            out.add((a, b))
    return frozenset(out)
