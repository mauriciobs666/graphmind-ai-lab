"""Language-neutral normalizer core: staged-source access, the scope tree, ids' inputs, name and path rules, value sets.

Ported from ``cpg/spikes/vertical-slice/normalize.py`` (equivalence before improvement: `docs/plans/connected-code-graph-p1.md` §8 and D7): the bodies are the
slice's, the argparse namespace the slice's ``Builder`` took is replaced by explicit arguments.
Rules: ``docs/plans/connected-code-graph-bundle-spec3.md`` §4-§5 read with ``-spec4.md`` and ``-spec2.md`` §1.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import string
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from ccg import ids
from extractors.common.errors import SourceRefused  # noqa: F401  (re-exported: the one class, identity not a copy)
from extractors.common.writer_rules import encodable

IDENT = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*\Z")
FIELD_CAP = 3


class RuntimeRefused(RuntimeError):
    """The normalizer runs only under CPython 3.12 (spec4 §3, host-Python note)."""


def require_runtime(version_info=None, implementation: str | None = None) -> None:
    """Raise ``RuntimeRefused`` unless the interpreter is CPython 3.12 (arguments default to the running one)."""
    vi = tuple(sys.version_info[:2]) if version_info is None else tuple(version_info[:2])
    impl = sys.implementation.name if implementation is None else implementation
    if impl != "cpython" or vi != (3, 12):
        raise RuntimeRefused(f"the normalizer needs CPython 3.12, found {impl} {vi[0]}.{vi[1]}")


# -- small helpers ---------------------------------------------------------------------------
def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def collapse(s: str, limit: int = 200) -> str:
    return re.sub(r"\s+", " ", s).strip()[:limit].rstrip()


def name_norm(name: str) -> str:
    """-spec2 §1.2: NFC(casefold(NFC(name))).strip()."""
    n = unicodedata.normalize("NFC", name)
    return unicodedata.normalize("NFC", n.casefold()).strip()


def quote_field(key: str) -> str:
    """-spec2 §1.1: an ASCII IDENT is written ``.key``; every other key is ``["..."]``."""
    if IDENT.match(key):
        return "." + key
    return "[" + json.dumps(key, ensure_ascii=False) + "]"


def path_from(head: str, fields: list[str]) -> tuple[str, bool]:
    """Head + fields -> (path string, truncated).  Depth cap counts fields after the head
    (-spec2 §1.1); a ``kw.<name>`` head's own field is not counted."""
    fields = list(fields)
    trunc = len(fields) > FIELD_CAP
    if trunc:
        fields = fields[:FIELD_CAP]
    return head + "".join(quote_field(f) for f in fields), trunc


def kw_head(name: str) -> str:
    return "kw" + quote_field(name)


class Source:
    """The staged unit's files: bytes, text, lines (split on \\n only). A file name comes from the sandboxed Joern run's
    facts, so every access first confines it to the stage."""

    def __init__(self, stage: Path):
        self.stage = Path(stage)
        self._root = self.stage.resolve()
        self._b: dict[str, bytes] = {}
        self._t: dict[str, str] = {}

    def _path(self, rel: str) -> Path:
        try:
            p = (self.stage / rel).resolve()
        except (OSError, ValueError) as e:
            raise SourceRefused(f"file name {rel!r} cannot be resolved: {e}") from e
        if not p.is_relative_to(self._root):
            raise SourceRefused(f"file name {rel!r} resolves outside the stage {self._root}")
        return p

    def raw(self, rel: str) -> bytes:
        if rel not in self._b:
            try:
                self._b[rel] = self._path(rel).read_bytes()
            except OSError as e:
                raise SourceRefused(f"{rel!r} cannot be read ({type(e).__name__})") from None
        return self._b[rel]

    def text(self, rel: str) -> str:
        if rel not in self._t:
            try:
                self._t[rel] = self.raw(rel).decode("utf-8")
            except UnicodeDecodeError as e:
                raise SourceRefused(f"{rel!r} is not UTF-8 ({e.reason} at byte {e.start}); the unit cannot be normalized") from None
        return self._t[rel]

    def lines(self, rel: str) -> list[str]:
        return self.text(rel).split("\n")

    def exists(self, rel: str) -> bool:
        return self._path(rel).is_file()


# -- scope tree ------------------------------------------------------------------------------
class Scope:
    __slots__ = ("key", "kind", "name", "line", "col", "lineEnd", "parent", "file", "cpg_ids",
                 "base", "dup", "qname", "sid", "accessor", "jname", "is_type", "decos",
                 "synthetic_alias", "node", "owned")

    def __init__(self, **kw):
        self.accessor = None
        self.dup = 1
        self.decos = []
        self.cpg_ids = []   # CPG METHOD ids whose own code belongs to this symbol
        self.owned = []     # ownedRegions (spec3 §5.3): extra (first, last) line pairs that belong to the symbol; none in P1's frontends
        self.qname = None
        self.sid = None
        self.is_type = False
        for k, v in kw.items():
            setattr(self, k, v)


def seg(scope: Scope) -> str:
    """One qname segment (spec §4.1): base [. accessor] [#N]; an <anon> always carries its #N."""
    base = scope.base + (("." + scope.accessor) if scope.accessor else "")
    if scope.base == "<anon>":
        return f"<anon>#{scope.dup}"
    return base + (f"#{scope.dup}" if scope.dup > 1 else "")


def repo_relative(root: str, rel: str) -> str:
    """A parse-root-relative path as a repo-relative POSIX path: ``rel`` for the root unit ``.``, else ``root/rel``."""
    return rel if root == "." else f"{root}/{rel}"


class Builder:
    """Per-unit state: the raw facts by kind, the staged source, the unit's identity."""

    def __init__(self, lang: str, unit_root: str, repo_id: str, facts, src: Source):
        require_runtime()    # for every language, deliberately: fail-closed, and the project pins its interpreter
        self.facts = facts
        self.src = src
        self.lang = lang
        self.root = unit_root
        self.repo = repo_id
        self.unit_id = ids.unit_id(repo_id, unit_root, lang)
        self.col_base = 1 if lang == "python" else 0
        self.records: list[dict] = []
        self.report: dict = {"notes": []}
        self.span_cache: dict[str, dict] = {}

    def P(self, rel: str) -> str:
        """Joern parse-root-relative -> repo-relative POSIX path (spec §8.2)."""
        return repo_relative(self.root, rel)


# -- reading facts ---------------------------------------------------------------------------
def load_facts(path: Path):
    by = defaultdict(list)
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            by[o["k"]].append(o)
    return by


def lang_files(facts, lang):
    exts = (".py",) if lang == "python" else (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")
    return sorted({f["name"] for f in facts["f"] if f["name"].endswith(exts)})


def number_and_qualify(B: Builder, scopes: dict) -> None:
    """Duplicate numbering (same parent chain, base and accessor: by position, then CPG id) and qnames, in place.

    The ``sort`` is what makes the numbering independent of the order Joern emitted the facts in."""
    groups = defaultdict(list)
    for s in scopes.values():
        if s.kind == "module":
            continue
        groups[(id(s.parent), s.base, s.accessor)].append(s)
    for (_, base, acc), grp in groups.items():
        grp.sort(key=lambda x: (x.line, x.col, x.node["id"] if "id" in x.node else ""))
        for i, s in enumerate(grp, start=1):
            s.dup = i

    def chain(s: Scope) -> str:
        parts = []
        seen = set()
        cur = s
        while cur is not None and cur.kind != "module":
            if id(cur) in seen:
                raise ValueError(f"parent chain of {s.base!r} in {s.file} cycles back to {cur.base!r}")
            seen.add(id(cur))
            parts.append(seg(cur))
            cur = cur.parent
        return ".".join(reversed(parts))

    for s in scopes.values():
        p = B.P(s.file)
        s.qname = f"{p}::{s.base}" if s.kind == "module" else f"{p}::{chain(s)}"


def sym_name(s: Scope) -> str:
    """Spec §4.1 rule 10: the last segment's base, without #N or an accessor suffix; for ``<init>`` the
    type's name."""
    if s.base == "<init>" and s.parent is not None:
        return s.parent.base
    return s.base


def span_start(B: Builder, s: Scope) -> int:
    start = s.line
    for _, d in s.decos:
        start = min(start, d["l"])
    return start


def owned_regions(s: Scope) -> list[tuple[int, int]]:
    """``ownedRegions`` of a symbol (spec3 §5.3): its ``(first, last)`` line pairs, sorted and de-duplicated."""
    return sorted({(int(a), int(b)) for a, b in s.owned})


def fingerprint(B: Builder, s: Scope) -> str:
    """sha256 of the symbol's non-blank lines, stripped, joined by \\n: the span (decorator-inclusive) plus every line of its
    ``ownedRegions``, as the sorted de-duplicated union of line numbers (spec3 §5.3)."""
    ls = span_start(B, s)
    le = max(s.lineEnd, ls)
    lines = B.src.lines(s.file)
    wanted = set(range(ls, le + 1))
    for a, b in owned_regions(s):
        wanted.update(range(max(a, 1), min(b, len(lines)) + 1))      # bounded by the file, whatever a frontend hands in
    text = "\n".join(x for x in (lines[n - 1].strip() for n in sorted(wanted) if n <= len(lines)) if x)
    return sha256(text.encode("utf-8"))


def import_symbol_id(B: Builder, scopes: dict, file: str, line: int):
    """The ``symbolId`` of an import record: the symbol of ``file`` (never a module or a type) whose span holds ``line``;
    among several, the slice's rule, the widest span (``span_start - lineEnd`` ascending). ``None`` when there is none."""
    inner = [s for s in scopes.values() if s.file == file and s.kind not in ("module", "type")
             and span_start(B, s) <= line <= s.lineEnd]
    if not inner:
        return None
    inner.sort(key=lambda s: (span_start(B, s) - s.lineEnd))
    return inner[0].sid


# -- value sets ------------------------------------------------------------------------------
class Resolver:
    """Imports and constants -> {ref}/{importRef}; element trees -> bundle elements."""

    def __init__(self, B: Builder, imports_by_file: dict[str, list[dict]], constants: dict[str, set[str]]):
        self.B = B
        self.imports = imports_by_file
        self.constants = constants   # path -> {qname}
        self.alias: dict[str, dict[str, tuple]] = defaultdict(dict)  # file -> name -> (module, name, resolved)
        self.texts: dict[str, dict] = {}      # constant qname -> element: what `.format` on a constant reads its template from
        self.class_constants: set[str] = set()     # the qnames `self.X`, `Class.X` and a class body's names may resolve to
        self._self_set: dict[str, set[str]] = {}
        self.scope: Scope | None = None     # the symbol the expression being read is written in: `self.X`, a class body's own names
        for f, recs in imports_by_file.items():
            for r in recs:
                for n in r["names"]:
                    if n["name"] == "*":
                        continue
                    local = n.get("alias", n["name"])
                    self.alias[f][local] = (r["module"], n["name"], r.get("_sub"), r.get("resolvedPath"))

    def lit(self, code: str):
        try:
            v = ast.literal_eval(code)
        except Exception:
            m = re.fullmatch(r"`([^`$\\]*)`", code)
            if m:
                return {"const": m.group(1)}
            return None
        if isinstance(v, bool):
            return {"const": v}
        if isinstance(v, int):
            return {"const": v}
        if encodable(v):                    # a lone surrogate has no UTF-8 bytes, so no record can hold it
            return {"const": unicodedata.normalize("NFC", v)}
        return None

    def assigned_on_self(self, file: str) -> set[str]:
        """The attribute names an instance of a class of ``file`` can hold its own value under, so that ``self.x`` is not the class
        constant: assigned as ``self.x`` / ``cls.x``, or an annotated field of a class that is decorated or has a base (a
        dataclass or model field)."""
        if file not in self._self_set:
            names = set()
            for n in ast.walk(ast.parse(self.B.src.text(file))):
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name):
                    if n.value.id in ("self", "cls"):
                        names.add(n.attr)
                elif isinstance(n, ast.ClassDef) and (n.bases or n.decorator_list):
                    names |= {a.target.id for a in n.body if isinstance(a, ast.AnnAssign) and isinstance(a.target, ast.Name)}
            self._self_set[file] = names
        return self._self_set[file]

    def _constant(self, qname: str, file: str) -> dict | None:
        """``{ref}`` when ``qname`` is a class-body constant of ``file``, else ``None``."""
        return {"ref": qname} if qname.startswith(self.B.P(file) + "::") and qname in self.class_constants else None

    def _class_attr(self, base: str, attr: str, file: str) -> dict | None:
        """``self.X`` / ``cls.X`` (the enclosing class's own constant) and ``LocalClass.X``, python only; a constant of a base
        class is not looked up, and an override in a subclass is not seen."""
        if self.B.lang != "python":
            return None
        if base not in ("self", "cls"):
            return self._constant(f"{self.B.P(file)}::{base}.{attr}", file)
        scope = self.scope
        while scope is not None and not scope.is_type:
            scope = scope.parent
        hit = self._constant(f"{scope.qname}.{attr}", file) if scope is not None else None
        return hit if hit and attr not in self.assigned_on_self(file) else None

    def _text(self, el: dict, seen: frozenset = frozenset()) -> str | None:
        """The whole constant text of an element, or ``None``."""
        if isinstance(el.get("const"), str):
            return el["const"]
        if "concat" in el:
            parts = [self._text(p, seen) for p in el["concat"]]
            return None if None in parts else "".join(parts)
        qn = el.get("ref")
        if qn in self.texts and qn not in seen:
            return self._text(self.texts[qn], seen | {qn})
        return None

    def _format(self, e: dict, file: str, depth: int):
        """``<text>.format(..)`` as a template: the text's replacement fields are holes, the arguments are not substituted."""
        text = self._text(self.element(e["b"], file, depth + 1))
        try:
            parsed = None if text is None else list(string.Formatter().parse(text))
        except ValueError:
            parsed = None
        if parsed is None:
            return {"unknown": "point-derived" if e["via"] == "call" else "runtime-built"}
        parts = []
        for literal, field, _, _ in parsed:
            if literal:
                parts.append({"const": literal})
            if field is not None:
                parts.append({"unknown": "runtime-built"})
        if all("const" in p for p in parts):
            return {"const": "".join(p["const"] for p in parts)}
        return {"template": parts}

    def element(self, e: dict, file: str, depth: int = 1, fmt_piece: bool = False):
        """``fmt_piece``: ``e`` is a direct child of a ``fmt``. In a Python file its text is the raw source text of the f-string's
        constant part (Joern never quotes it), so it is a constant as written and is not parsed as a literal."""
        o = e["o"]
        if depth > 4:
            return {"unknown": "value-set-cap"}
        if o == "lit":
            if fmt_piece and self.B.lang == "python":
                return {"const": e["c"]}
            r = self.lit(e["c"])
            return r if r is not None else {"unknown": "runtime-built"}
        if o == "name":
            n = e["n"]
            al = self.alias.get(file, {}).get(n)    # an imported name first: Joern lists it among this file's own constants too
            if al:
                module, orig, sub, resolved = al
                if sub:   # `from pkg import submodule` -> the module file; a bare name is the module
                    return {"importRef": {"module": module, "name": orig}}
                if resolved:
                    return {"ref": f"{resolved}::{orig}"}
                return {"importRef": {"module": module, "name": orig}}
            path = self.B.P(file)
            scope = self.scope
            if scope is not None and scope.is_type and self._constant(f"{scope.qname}.{n}", file):
                return {"ref": f"{scope.qname}.{n}"}                  # a class body sees its own names before the module's
            if f"{path}::{n}" in self.constants.get(path, set()):
                return {"ref": f"{path}::{n}"}
            if n in ("undefined", "None", "null", "NaN"):
                return {"unknown": "runtime-built"}
            return {"unknown": "point-derived"}
        if o == "attr":
            b = e["b"]
            if b["o"] == "name":
                al = self.alias.get(file, {}).get(b["n"])
                if al:
                    module, orig, sub, resolved = al
                    if sub:
                        return {"ref": f"{sub}::{e['f']}"}
                    if resolved and not sub:
                        return {"ref": f"{resolved}::{orig}.{e['f']}"}
                    return {"importRef": {"module": module, "name": f"{orig}.{e['f']}"}}
                hit = self._class_attr(b["n"], e["f"], file)
                if hit:
                    return hit
            elif b["o"] == "attr" and b["b"]["o"] == "name":        # `module.Class.X`
                al = self.alias.get(file, {}).get(b["b"]["n"])
                if al and al[2] and f"{al[2]}::{b['f']}.{e['f']}" in self.class_constants:
                    return {"ref": f"{al[2]}::{b['f']}.{e['f']}"}
            return {"unknown": "point-derived"}
        if o == "format":
            return self._format(e, file, depth)
        if o in ("fmt", "add", "cat"):
            pieces = []
            for p in e["p"]:                                        # implicit concatenation inside `+`: one flat list
                pieces += p["p"] if o != "fmt" and p["o"] == "cat" else [p]
            parts = [self.element(p, file, depth + 1, fmt_piece=o == "fmt") for p in pieces]
            parts = [p for p in parts if p != {"const": ""}]
            if not parts:
                return {"const": ""}
            if depth >= 3 and any("template" in p or "concat" in p for p in parts):
                return {"unknown": "value-set-cap"}
            return {"template" if o == "fmt" else "concat": parts}
        if o == "call":
            return {"unknown": "point-derived"}
        return {"unknown": "runtime-built"}

    def values(self, e: dict, file: str):
        return [self.element(e, file)]


def only_unknown(el) -> bool:
    return "unknown" in el
