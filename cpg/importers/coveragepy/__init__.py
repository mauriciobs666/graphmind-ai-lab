"""The coverage.py importer (C-1001 P3 C3): a JSON report written with ``show_contexts`` plus a sidecar, read into a :class:`Run`.

``docs/plans/connected-code-graph-p3.md`` §3.3. Pure: opens two files, runs nothing, touches no store. The report is produced with
``coverage run --context=...`` / ``pytest --cov-context=test`` then ``coverage json --show-contexts``; the sidecar is one JSON object
``{repoId, commit, collectedAt, tool, measuredRoots}`` written next to it by whoever ran the tests, plus the optional run counts ``processes`` (``testsLaunching``, ``testsUnmeasured``, ``unattributedChildren``) and ``fixtures`` (``unattributedTests``) and ``stateCoupled`` (``tests``); absent means unknown (``Run.processes``/``Run.fixtures``/``Run.state_coupled`` ``None``), never zero. Paths in the report are repository-relative.

What it reads of the report: ``meta.show_contexts`` (must be true) and, per file, ``contexts`` (line -> context names). A pytest context
is a node id, optionally with a ``|setup``/``|run``/``|teardown`` phase suffix and a ``[parameters]`` suffix; it becomes the key
``(path, classes, name)`` (:func:`parse_context`). The empty context (a line run outside any test) is not a test and is not counted. Any other
context that is not a node id is counted in :attr:`Run.unparsed`, never dropped silently. Mapping the keys to ``Test`` symbols and the lines to
symbols is the assembler's (``ccg.assemble.rows``), which also decides ``stale``.

Another format (lcov, Cobertura) is refused with ``coverage-format-unsupported``. Errors carry a code and a value-free message.
"""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMAT = "coveragepy-json"
#: the file suffixes a coverage run measures: a path with another suffix is never measured by a root (read by ``ccg.answer``, V21's root rule, and the assembler)
MEASURED_SUFFIXES = (".py",)
_COMMIT = re.compile(r"[0-9a-f]{40}")
_RFC3339_Z = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_SIDECAR_KEYS = frozenset({"repoId", "commit", "collectedAt", "tool", "measuredRoots"})
#: optional keys: the run counts of ``docs/plans/connected-code-graph-p3-tests-recall.md`` 2.3 (a sidecar written before them lacks both: unknown, not zero)
_OPTIONAL_KEYS = frozenset({"processes", "fixtures", "stateCoupled"})
_STRING_KEYS = _SIDECAR_KEYS - {"measuredRoots"}
_PROCESSES_REQUIRED = frozenset({"testsLaunching", "testsUnmeasured"})
_PROCESSES_KEYS = _PROCESSES_REQUIRED | {"unattributedChildren"}
_PHASE = re.compile(r"\|(?:setup|run|teardown)\Z")
_PARAMS = re.compile(r"\[.*\]\Z", re.DOTALL)
MAX_BYTES = 256 * 1024 * 1024

#: ``(file path, enclosing class names outer to inner, test name)``
TestKey = tuple[str, tuple[str, ...], str]


class CoverageError(ValueError):
    """A coverage input is refused. ``code`` is one of ``coverage-format-unsupported``, ``coverage-report-unreadable``, ``coverage-report-invalid``,
    ``coverage-no-contexts``, ``coverage-sidecar-invalid``, ``coverage-sidecar-unreadable``; the message holds the code and a field name, never a value."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


@dataclass(frozen=True)
class Run:
    repo_id: str
    commit: str
    collected_at: str
    tool: str
    report_hash: str
    #: path -> line -> the test keys whose contexts executed it
    files: dict[str, dict[int, frozenset[TestKey]]] = field(default_factory=dict)
    #: distinct contexts that are not a pytest node id (and not the empty context)
    unparsed: int = 0
    #: the sorted, normalised repository-relative directories the run measured (the sidecar's ``measuredRoots``)
    measured_roots: tuple[str, ...] = ()
    #: the sidecar's ``processes`` (``testsLaunching``, ``testsUnmeasured``, optionally ``unattributedChildren``), or ``None``: a run recorded before it (unknown, not zero)
    processes: dict[str, int] | None = None
    #: the sidecar's ``fixtures`` (``unattributedTests``), or ``None`` as above
    fixtures: dict[str, int] | None = None
    #: the sidecar's ``stateCoupled`` (``tests``), or ``None`` as above
    state_coupled: dict[str, int] | None = None


def parse_context(name: str) -> TestKey | None:
    """The test key of a pytest context name, or ``None`` when it is not a node id (the empty context included)."""
    parts = _PARAMS.sub("", _PHASE.sub("", name)).split("::")      # parameters may contain "::": cut them before splitting
    if len(parts) < 2 or not parts[0] or not parts[-1] or any(not p for p in parts[1:]):
        return None
    return parts[0], tuple(parts[1:-1]), parts[-1]


def _read_json(path: Path, code: str, unreadable: str) -> Any:
    """``(parsed, raw bytes)`` of ``path``; ``unreadable`` is the code of a file that cannot be read, ``code`` of one that is not JSON or too large."""
    try:
        if path.stat().st_size > MAX_BYTES:
            raise CoverageError(code, "file too large")
        raw = path.read_bytes()
    except OSError:
        raise CoverageError(unreadable, "cannot read the file") from None
    try:
        return json.loads(raw), raw
    except (ValueError, RecursionError):
        raise CoverageError(code, "not JSON") from None


def _check_roots(roots: Any) -> None:
    """``measuredRoots`` is a non-empty list of distinct normalised relative directories (the manifest's rule for repository paths: no ``.``, no ``..``
    segment, no leading or trailing ``/``, no ``//``)."""
    if not isinstance(roots, list) or not roots or not all(isinstance(r, str) for r in roots):
        raise CoverageError("coverage-sidecar-invalid", "measuredRoots is not a non-empty list of strings")
    for r in roots:
        if not r or r == "." or r.startswith("/") or ".." in r.split("/") or posixpath.normpath(r) != r:
            raise CoverageError("coverage-sidecar-invalid", "a measuredRoots entry is not a normalised repository-relative directory")
    if len(set(roots)) != len(roots):
        raise CoverageError("coverage-sidecar-invalid", "measuredRoots has a duplicate")


def _count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _check_counts(doc: dict) -> None:
    """The optional ``processes``, ``fixtures`` and ``stateCoupled`` objects: exactly the known inner keys, each a non-negative integer, never more unmeasured tests than launching ones."""
    if "processes" in doc:
        p = doc["processes"]
        if not isinstance(p, dict) or not _PROCESSES_REQUIRED <= set(p) <= _PROCESSES_KEYS:
            raise CoverageError("coverage-sidecar-invalid", "processes is not an object with testsLaunching, testsUnmeasured and at most unattributedChildren")
        if not all(_count(v) for v in p.values()):
            raise CoverageError("coverage-sidecar-invalid", "a processes count is not a non-negative integer")
        if p["testsUnmeasured"] > p["testsLaunching"]:
            raise CoverageError("coverage-sidecar-invalid", "processes.testsUnmeasured exceeds testsLaunching")
    if "fixtures" in doc:
        f = doc["fixtures"]
        if not isinstance(f, dict) or set(f) != {"unattributedTests"}:
            raise CoverageError("coverage-sidecar-invalid", "fixtures is not an object with exactly unattributedTests")
        if not _count(f["unattributedTests"]):
            raise CoverageError("coverage-sidecar-invalid", "fixtures.unattributedTests is not a non-negative integer")
    if "stateCoupled" in doc:
        c = doc["stateCoupled"]
        if not isinstance(c, dict) or set(c) != {"tests"}:
            raise CoverageError("coverage-sidecar-invalid", "stateCoupled is not an object with exactly tests")
        if not _count(c["tests"]):
            raise CoverageError("coverage-sidecar-invalid", "stateCoupled.tests is not a non-negative integer")


def _sidecar(path: Path, repo_id: str) -> dict:
    doc, _ = _read_json(path, "coverage-sidecar-invalid", "coverage-sidecar-unreadable")
    if not isinstance(doc, dict) or not _SIDECAR_KEYS <= set(doc) <= _SIDECAR_KEYS | _OPTIONAL_KEYS:
        raise CoverageError("coverage-sidecar-invalid", "keys are not repoId, commit, collectedAt, tool, measuredRoots and at most processes, fixtures, stateCoupled")
    if not all(isinstance(doc[k], str) for k in _STRING_KEYS):
        raise CoverageError("coverage-sidecar-invalid", "a field is not a string")
    if doc["repoId"] != repo_id:
        raise CoverageError("coverage-sidecar-invalid", "repoId is not the manifest repository's")
    if not _COMMIT.fullmatch(doc["commit"]):
        raise CoverageError("coverage-sidecar-invalid", "commit is not 40 lowercase hex")
    if not _RFC3339_Z.fullmatch(doc["collectedAt"]):
        raise CoverageError("coverage-sidecar-invalid", "collectedAt is not an RFC 3339 UTC timestamp ending Z")
    _check_roots(doc["measuredRoots"])
    _check_counts(doc)
    tool = doc["tool"]
    if not tool or len(tool) > 200 or any(ord(c) < 0x20 or ord(c) == 0x7F for c in tool):
        raise CoverageError("coverage-sidecar-invalid", "tool is empty, long, or has a control character")
    return doc


def read_run(report: Path, sidecar: Path, *, repo_id: str, fmt: str = FORMAT) -> Run:
    """Read ``report`` and ``sidecar`` of repository ``repo_id`` into a :class:`Run`; raise :class:`CoverageError`."""
    if fmt != FORMAT:
        raise CoverageError("coverage-format-unsupported", "only coveragepy-json is read")
    side = _sidecar(Path(sidecar), repo_id)
    doc, raw = _read_json(Path(report), "coverage-report-invalid", "coverage-report-unreadable")
    meta, files = (doc.get("meta"), doc.get("files")) if isinstance(doc, dict) else (None, None)
    if not isinstance(meta, dict) or not isinstance(files, dict):
        raise CoverageError("coverage-report-invalid", "meta or files is missing")
    if meta.get("show_contexts") is not True:
        raise CoverageError("coverage-no-contexts", "the report was written without show_contexts")
    out: dict[str, dict[int, frozenset[TestKey]]] = {}
    unparsed: set[str] = set()
    for path, entry in files.items():
        contexts = entry.get("contexts") if isinstance(entry, dict) else None
        if not isinstance(contexts, dict):
            raise CoverageError("coverage-report-invalid", "a file entry has no contexts mapping")
        lines: dict[int, frozenset[TestKey]] = {}
        for line, names in contexts.items():
            if not (isinstance(line, str) and line.isdigit() and isinstance(names, list) and all(isinstance(n, str) for n in names)):
                raise CoverageError("coverage-report-invalid", "a contexts entry is not line -> list of names")
            keys = set()
            for name in names:
                if name == "":
                    continue
                key = parse_context(name)
                if key is None:
                    unparsed.add(name)
                else:
                    keys.add(key)
            if keys:
                lines[int(line)] = frozenset(keys)
        out[path] = lines
    for root in side["measuredRoots"]:
        if not any(path.startswith(root + "/") for path in out):
            raise CoverageError("coverage-sidecar-invalid", "a measuredRoots entry has no report file under it")
    return Run(side["repoId"], side["commit"], side["collectedAt"], side["tool"], hashlib.sha256(raw).hexdigest(), out, len(unparsed),
               tuple(sorted(side["measuredRoots"])), side.get("processes"), side.get("fixtures"), side.get("stateCoupled"))
