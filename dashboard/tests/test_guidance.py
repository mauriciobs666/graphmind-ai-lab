"""Problem guidance (FR-15, AC-13; plan `docs/plans/dashboard3.md` G2).

  * static: the table's keys against the derived enumeration, the AST ratchet (a producible
    reason without an entry fails the build) with a planted mutant per call shape, repo paths
    named by the table text, content pins that do not read the page's own table,
  * browser (headless Chromium, the harness of `test_web_page.py`): derived coverage of every
    (source, reason) pair, fallbacks, the shell round trip of every command, no controls, no
    extra request, contrast, the banner reading once.

The page's own mutants run against a scratch copy of `web/` (never the real tree).
"""

# ruff: noqa: E501, F811  (long JS expressions are clearer unsplit; imported fixtures are redefined as arguments)

from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest
from test_web_page import (  # noqa: F401  (fixtures are used by name)
    CONTRAST_JS,
    FIX,
    GUARDS,
    MIN_NON_TEXT,
    MIN_TEXT,
    ROOT,
    WEB,
    _area,
    _contrast,
    _count,
    _expect_contrast,
    _load,
    _open,
    _reload_data,
    _shared,
    _snap,
    _texts,
    needs_chrome,
    rig,
    violations,
)

from dashboard import compose
from dashboard.config import load
from dashboard.model import FINDING_KINDS, REASON_CLASSES
from dashboard.registry import SEAMS_SOURCE, build_checks

REPO = ROOT.parent
SRC = ROOT / "dashboard"
FALLBACK = "No specific guidance for this kind of problem yet. See dashboard/README.md."
LABELS = ["What it means", "How to fix it", "Why it matters"]
SYNC = "coordination-graph/coordgraph.sh sync --confirm coordination "
JS = WEB / "guidance.js"

# ---------------------------------------------------------------------------- the table's keys

KEY_RX = re.compile(r"^\s*\['((?:finding|notice|banner):[^']+)',\s*\{", re.M)


def _keys(text: str) -> list[str]:
    return KEY_RX.findall(text)


def _enumeration():
    """(health sources, all sources) from the real registry plus the seams source."""
    checks = build_checks(load({}))
    health = [c.source for c in checks if "health" in c.areas] + [SEAMS_SOURCE]
    return health, [c.source for c in checks] + [SEAMS_SOURCE]


def test_every_table_key_belongs_to_the_enumeration():
    keys = _keys(JS.read_text())
    assert len(keys) >= 30 and len(keys) == len(set(keys)), "a duplicate key would silently win"
    health, everything = _enumeration()
    kinds = FINDING_KINDS - {"service-unhealthy"}
    bad = []
    for key in keys:
        area, rest = key.split(":", 1)
        if area == "banner":
            ok = rest in ("stale", "fetch-failed")
        else:
            source, _, last = rest.partition("|")
            if area == "notice":
                ok = last in REASON_CLASSES and (
                    source == "*" or source in everything or source in PAGE2_ONLY_SOURCES
                )
            elif last in REASON_CLASSES:  # a service-unhealthy reason: a health source, or wildcard
                ok = source == "*" or source in health
            else:
                ok = last in kinds and source in everything
        if not ok:
            bad.append(key)
    assert bad == []


@needs_chrome
def test_the_key_regex_sees_every_key_the_page_holds(rig):
    _, b = _open(rig, "clear")
    assert sorted(b.js("Guidance.keys()")) == sorted(_keys(JS.read_text()))


def test_guidance_js_is_checked_by_the_static_guards_and_has_no_url():
    text = JS.read_text()
    assert violations(text) == []
    assert "external url" in {label for label, _ in GUARDS}
    assert not re.search(r"https?://", text)


# ---------------------------------------------------------------------------- the ratchet

# A static module-to-source table, itself checked against the registry (below).
MODULE_SOURCES = {
    "checks/probe_resp.py": {"falkordb-dev", "ccg-falkordb"},
    "checks/probe_http.py": {"falkor-chat"},
    "checks/probe_mcp.py": {"cypher-mcp"},
    "checks/coordination.py": {"coordination"},
    "checks/blocked.py": {"coordination"},
    "checks/drift.py": {"coordination"},
    "checks/initiatives.py": {"initiatives"},
    "checks/shop_spend.py": {"shop-spend"},
}
HEALTH_MODULES = {"checks/probe_resp.py", "checks/probe_http.py", "checks/probe_mcp.py"}
SCHEDULER_REASONS = {"timeout", "unexpected"}  # scheduler.py stores them for every source
PRODUCING_CALLS = {"_fail", "unhealthy_result", "ProbeFailure", "SourceUnreadable", "_Failure"}
CLASSIFIERS = {"classify_reply", "reason_for", "classify_stderr", "classify_tool_error"}


def _module_constants(tree: ast.AST) -> dict[str, str]:
    """Module-level `NAME = "<reason class>"` assignments (the one name-passing shape derived)."""
    return {
        t.id: node.value.value
        for node in getattr(tree, "body", [])
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value in REASON_CLASSES
        for t in node.targets
        if isinstance(t, ast.Name)
    }


def produced_reasons(tree: ast.AST) -> set[str]:
    """Reason classes a module can report, by call shape.

    Scanned: a ReasonClass constant (also inside a conditional expression) passed to `_fail`,
    `unhealthy_result`, `ProbeFailure` or `SourceUnreadable`; assigned to
    `CheckResult(..., unreadable=...)`; returned by `classify_reply`, `reason_for`,
    `classify_stderr` or `classify_tool_error`; a module-level string constant passed by name counts.
    Known bound, not scanned: `scheduler.py`
    stores its reasons through `self._store(source, "timeout")` and `self.outcome =
    "unexpected"`, so those two are listed by hand (SCHEDULER_REASONS); and a producer written in
    any other shape is invisible here (the planted mutants below pin the shapes that are scanned).
    """

    named = _module_constants(tree)

    def consts(node: ast.AST) -> set[str]:
        out = {
            n.value
            for n in ast.walk(node)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in REASON_CLASSES
        }
        # a module-level `NAME = "reason"` passed by name
        return out | {named[n.id] for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in named}

    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name in PRODUCING_CALLS:
                for arg in [*node.args, *(k.value for k in node.keywords)]:
                    found |= consts(arg)
            if name == "CheckResult":
                for k in node.keywords:
                    if k.arg == "unreadable":
                        found |= consts(k.value)
        elif isinstance(node, ast.FunctionDef) and node.name in CLASSIFIERS:
            for ret in (n for n in ast.walk(node) if isinstance(n, ast.Return) and n.value):
                found |= consts(ret.value)
    return found


def _scan(src: Path) -> dict[str, set[str]]:
    return {m: produced_reasons(ast.parse((src / m).read_text())) for m in MODULE_SOURCES}


def missing_entries(reasons: dict[str, set[str]], keys: set[str], sources: set[str]) -> list[str]:
    """Keys a producible (source, reason) pair would need and does not have (exact or wildcard)."""
    out = []
    for module, found in reasons.items():
        for source in sorted(MODULE_SOURCES[module]):
            for reason in sorted(found):
                kind = "finding" if module in HEALTH_MODULES else "notice"
                if not ({f"{kind}:{source}|{reason}", f"{kind}:*|{reason}"} & keys):
                    out.append(f"{kind}:{source}|{reason}")
    for source in sorted(sources):
        for reason in sorted(SCHEDULER_REASONS):
            if not ({f"notice:{source}|{reason}", f"notice:*|{reason}"} & keys):
                out.append(f"notice:{source}|{reason}")
    return out


def test_the_module_to_source_table_matches_the_registry():
    checks = {c.source: c for c in build_checks(load({}))}
    for source, check in checks.items():
        module = type(check).__module__.removeprefix("dashboard.").replace(".", "/") + ".py"
        assert source in MODULE_SOURCES.get(module, ()), (source, module)
    assert set().union(*MODULE_SOURCES.values()) == set(checks)
    for module in MODULE_SOURCES:
        assert (SRC / module).is_file()


def test_the_scanner_finds_the_known_producers():
    reasons = _scan(SRC)
    assert {"timeout", "refused", "bad-reply", "unexpected", "loading"} <= reasons["checks/probe_resp.py"]
    assert {"http-5xx", "invalid-config", "refused"} <= reasons["checks/probe_http.py"]
    assert {"command-changed", "docker-unreachable", "image-not-built"} <= reasons["checks/probe_mcp.py"]
    assert "graph-unreadable" in reasons["checks/coordination.py"] | reasons["checks/drift.py"]
    assert "registry-unreadable" in reasons["checks/blocked.py"]
    assert reasons["checks/shop_spend.py"] == {"record-unreadable"}


def test_no_producible_reason_lacks_an_entry():
    keys = set(_keys(JS.read_text()))
    _, everything = _enumeration()
    assert missing_entries(_scan(SRC), keys, set(everything)) == []


def test_every_finding_kind_the_real_checks_produce_has_its_own_entry():
    """From the fixtures the real checks generate; a health row's entry is keyed by its reason."""
    areas = [a for name in ("kinds", "drift") for a in _load(name)["areas"]]
    found = {(f["source"], f["kind"]) for a in areas for f in a["findings"]}
    assert {("shop-spend", "spend-warning"), ("shop-spend", "spend-unknown")} <= found
    wanted = {f"finding:{s}|{k}" for s, k in found if k != "service-unhealthy"}
    assert sorted(wanted - set(_keys(JS.read_text()))) == []


# Notices page 2 can show: `initiatives` (the check's own failure, whose reasons come from the
# modules it runs through `coordination.reason_for`) and `git` (a degraded read; its source is not
# a registry check). Derived from the code by the same scanner, crossed with their source.
# Modules under `checks/` that are not on the `initiatives` import path, each with its reason; a
# `checks/` module that is neither imported by it nor listed here fails `unaccounted_modules`.
EXCLUDED_CHECKS = {
    "checks/__init__.py": "package marker",
    "checks/probe_http.py": "health probe (page 1, its own sources)",
    "checks/probe_mcp.py": "health probe (page 1, its own sources)",
    "checks/probe_resp.py": "health probe (page 1, its own sources)",
    "checks/shop_spend.py": "spending warnings (page 1, its own source)",
}
GIT_MODULE = "checks/gitdates.py"  # the `git` notice source: its own module, scanned on its own


def _imports(src: Path, module: str) -> set[str]:
    """`dashboard.*` modules (as `x.py` / `checks/y.py`) a module imports, by its AST."""
    found: set[str] = set()
    for node in ast.walk(ast.parse((src / module).read_text())):
        names = []
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("dashboard"):
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names if a.name.startswith("dashboard")]
        for name in names:
            rel = name.removeprefix("dashboard.").replace(".", "/") + ".py" if name != "dashboard" else ""
            if rel and (src / rel).is_file():
                found.add(rel)
    return found


def _closure(src: Path, root: str, stop: set[str] = frozenset()) -> list[str]:
    seen, todo = {root}, [root]
    while todo:
        for m in _imports(src, todo.pop()) - seen - stop:
            seen.add(m)
            todo.append(m)
    return sorted(seen)


def _page2_modules(src: Path = SRC) -> dict[str, tuple[str, ...]]:
    """The modules `initiatives.py` imports, transitively (so `readonly.py`, `identity_ro.py`,
    `model.py` and every `checks/` helper it reaches), minus the `git` module, which is the
    `git` source on its own; the same walk from `gitdates.py` for `git`."""
    return {
        "initiatives": tuple(_closure(src, "checks/initiatives.py", {GIT_MODULE})),
        "git": tuple(_closure(src, GIT_MODULE)),
    }


def unaccounted_modules(src: Path = SRC) -> list[str]:
    """`checks/` modules on no page-2 path and not in `EXCLUDED_CHECKS`: nobody decided about them."""
    on_path = {m for mods in _page2_modules(src).values() for m in mods}
    return sorted(
        f"checks/{p.name}"
        for p in (src / "checks").glob("*.py")
        if f"checks/{p.name}" not in on_path and f"checks/{p.name}" not in EXCLUDED_CHECKS
    )


def unresolved_producers(src: Path = SRC) -> list[str]:
    """Producer calls on a page-2 path whose reason argument is not a literal, a constant or a
    conditional of them (e.g. a parameter): their reasons cannot be derived, so they fail here."""
    bad = []
    for module in sorted({m for mods in _page2_modules(src).values() for m in mods}):
        tree = ast.parse((src / module).read_text())
        named = _module_constants(tree)

        def derivable(e: ast.expr) -> bool:
            if isinstance(e, ast.Constant):
                return isinstance(e.value, str)
            if isinstance(e, ast.Name):
                return e.id in named
            return isinstance(e, ast.IfExp) and derivable(e.body) and derivable(e.orelse)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (getattr(node.func, "id", None) or getattr(node.func, "attr", None)) in PRODUCING_CALLS - {"_fail", "unhealthy_result", "ProbeFailure"}:
                if node.args and not derivable(node.args[0]):
                    bad.append(f"{module}:{getattr(node.func, 'id', None) or node.func.attr}")
    return sorted(set(bad))


PAGE2_ONLY_SOURCES = ["git"]  # notice sources that are not a registered check


def page2_notice_pairs(src: Path = SRC) -> set[tuple[str, str]]:
    pairs = set()
    for source, modules in _page2_modules(src).items():
        reasons = set(SCHEDULER_REASONS) | {"no-fresh-result"}
        for module in modules:
            reasons |= produced_reasons(ast.parse((src / module).read_text()))
        pairs |= {(source, r) for r in reasons}
    return pairs


def page2_missing(pairs, keys) -> list[str]:
    return sorted(
        f"notice:{s}|{r}" for s, r in pairs if not ({f"notice:{s}|{r}", f"notice:*|{r}"} & keys)
    )


INCOMPLETE_RX = re.compile(r"^(\w+) incomplete: ([\w-]+)$")


def page2_incomplete_pairs(src: Path = SRC) -> set[tuple[str, str]]:
    """`<source> incomplete: <reason>` literals on a page-2 path: the shape `noticeReason` parses
    besides `unreadable`. Rows exist in that case, so only an exact entry may answer it."""
    pairs = set()
    for modules in _page2_modules(src).values():
        for module in modules:
            for node in ast.walk(ast.parse((src / module).read_text())):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if m := INCOMPLETE_RX.match(node.value):
                        pairs.add((m.group(1), m.group(2)))
    return pairs


def page2_incomplete_missing(pairs, keys) -> list[str]:
    return sorted(f"notice:{s}|{r}" for s, r in pairs if f"notice:{s}|{r}" not in keys)  # no wildcard


def test_the_incomplete_literal_is_derived_and_needs_its_own_exact_entry(tmp_path):
    keys = set(_keys(JS.read_text()))
    assert page2_incomplete_pairs() == {("initiatives", "timeout")}
    assert ("initiatives", "timeout") in page2_notice_pairs()
    assert page2_incomplete_missing(page2_incomplete_pairs(), keys) == []
    assert "notice:*|timeout" in keys  # present, and does not count
    assert page2_incomplete_missing(page2_incomplete_pairs(), keys - {"notice:initiatives|timeout"}) == [
        "notice:initiatives|timeout"
    ]
    src = _planted_pkg(
        tmp_path, "checks/initiatives.py", lambda t: t.replace("initiatives incomplete: timeout", "initiatives incomplete: partial")
    )
    assert page2_incomplete_missing(page2_incomplete_pairs(src), keys) == ["notice:initiatives|partial"]


def test_the_page2_scanner_finds_the_known_notice_reasons():
    pairs = page2_notice_pairs()
    assert {("initiatives", "graph-unreadable"), ("initiatives", "registry-unreadable"),
            ("initiatives", "timeout"), ("initiatives", "unexpected"),
            ("git", "invalid-config"), ("git", "timeout"), ("git", "unexpected")} <= pairs


def test_every_notice_reason_page_2_can_produce_has_an_exact_or_wildcard_entry():
    assert page2_missing(page2_notice_pairs(), set(_keys(JS.read_text()))) == []


def test_a_reason_planted_in_a_module_the_old_hand_list_missed_turns_the_check_red(tmp_path):
    keys = set(_keys(JS.read_text()))
    src = tmp_path / "src"
    shutil.copytree(SRC / "checks", src / "checks", ignore=shutil.ignore_patterns("__pycache__"))
    path = src / "checks" / "waiting.py"
    path.write_text(path.read_text() + '\n\ndef _planted():\n    raise SourceUnreadable("loading")\n')
    assert page2_missing(page2_notice_pairs(src), keys) == ["notice:initiatives|loading"]


def _entry(key: str) -> tuple[str, str, str]:
    block = re.search(r"\['" + re.escape(key) + r"', \{(.*?)\n    \}\],", JS.read_text(), re.S)
    assert block, key
    means = re.search(r'means: "(.*?)",\n', block.group(1)).group(1)
    fix = re.search(r'fix: \[w\("(.*?)"\)\],', block.group(1)).group(1)
    why = re.search(r'why: "(.*?)",', block.group(1)).group(1)
    return means, fix, why


PAGE2_WORDING = {
    "notice:initiatives|graph-unreadable": (
        "The database copy of the coordination files cannot be read, so the efforts list is incomplete.",
        "Check that falkordb-dev is running (see Health).",
        "Efforts and their status cannot be shown.",
    ),
    "notice:initiatives|registry-unreadable": (
        "The work-item registry (.work-items/registry.jsonl) cannot be read.",
        "Check the file exists in the repo and is readable.",
        "The list of efforts cannot be built.",
    ),
    "notice:initiatives|timeout": (
        "The efforts list was cut short because reading the files took too long, so some efforts show less than they should.",
        "Wait for the next refresh. If it keeps happening, check how busy this computer is.",
        "Stages and dates of some efforts may be missing for now.",
    ),
    "notice:git|invalid-config": (
        "The dashboard's git setting is not valid, so last-changed dates cannot be read.",
        "Correct the git setting described in dashboard/README.md.",
        "Every effort's last-changed date reads not recorded.",
    ),
}


@pytest.mark.parametrize("key", PAGE2_WORDING)
def test_the_three_page_2_entries_carry_the_product_owners_wording(key):
    assert _entry(key) == PAGE2_WORDING[key]


def _planted_pkg(tmp_path, module, edit, *, new=False):
    """A scratch copy of the whole package (not `web/`), one module edited or created."""
    src = tmp_path / "pkg"
    shutil.copytree(SRC, src, ignore=shutil.ignore_patterns("__pycache__", "web"))
    path = src / module
    path.write_text(edit("" if new else path.read_text()))
    return src


PLANT_LOADING = lambda t: t + '\n\ndef _planted():\n    raise SourceUnreadable("loading")\n'  # noqa: E731


@pytest.mark.parametrize(
    ("module", "sources"),
    [
        ("readonly.py", ["initiatives"]),
        ("identity_ro.py", ["initiatives"]),
        ("model.py", ["git", "initiatives"]),  # `gitdates.py` imports it too
        ("config.py", ["git", "initiatives"]),
    ],
)
def test_a_reason_planted_outside_checks_on_a_page_2_import_path_turns_the_check_red(tmp_path, module, sources):
    src = _planted_pkg(tmp_path, module, PLANT_LOADING)
    got = page2_missing(page2_notice_pairs(src), set(_keys(JS.read_text())))
    assert got == [f"notice:{s}|loading" for s in sources]


def test_a_reason_passed_through_a_module_constant_turns_the_check_red(tmp_path):
    src = _planted_pkg(
        tmp_path, "checks/blocked.py", lambda t: t + '\n\nR = "loading"\n\n\ndef _planted():\n    raise SourceUnreadable(R)\n'
    )
    assert page2_missing(page2_notice_pairs(src), set(_keys(JS.read_text()))) == ["notice:initiatives|loading"]


def test_every_checks_module_is_on_a_page_2_path_or_named_as_excluded_with_its_reason(tmp_path):
    assert unaccounted_modules(SRC) == []
    for new in ("checks/probe_helper.py", "checks/gitdates_extra.py", "checks/newmod.py"):
        src = _planted_pkg(tmp_path / Path(new).stem, new, PLANT_LOADING, new=True)
        assert unaccounted_modules(src) == [new]


def test_a_producer_whose_reason_cannot_be_derived_fails_instead_of_passing_silently(tmp_path):
    assert unresolved_producers(SRC) == []
    src = _planted_pkg(
        tmp_path, "checks/blocked.py", lambda t: t + "\n\ndef _planted(r):\n    raise SourceUnreadable(r)\n"
    )
    assert unresolved_producers(src) == ["checks/blocked.py:SourceUnreadable"]


def test_the_page2_check_turns_red_for_a_missing_exact_entry_and_for_a_planted_reason(tmp_path):
    keys = set(_keys(JS.read_text()))
    assert page2_missing(page2_notice_pairs(), keys - {"notice:git|invalid-config"}) == ["notice:git|invalid-config"]
    assert page2_missing(page2_notice_pairs(), keys - {"notice:initiatives|graph-unreadable"}) == [
        "notice:initiatives|graph-unreadable"
    ]
    src = tmp_path / "src"
    shutil.copytree(SRC / "checks", src / "checks", ignore=shutil.ignore_patterns("__pycache__"))
    path = src / "checks" / "gitdates.py"
    path.write_text(path.read_text() + '\n\ndef _planted():\n    raise _Failure("loading", "x")\n')
    assert page2_missing(page2_notice_pairs(src), keys) == ["notice:git|loading"]


def _planted(tmp_path, module, edit):
    src = tmp_path / "src"
    shutil.copytree(SRC / "checks", src / "checks", ignore=shutil.ignore_patterns("__pycache__"))
    path = src / module
    path.write_text(edit(path.read_text()))
    return src


# one planted reason per scanned call shape; none of them is satisfied by a wildcard
PLANTED = {
    "_fail": ("checks/probe_http.py", lambda t: t + '\n\ndef _planted(p):\n    return p._fail("loading", "x")\n'),
    "unhealthy_result": ("checks/probe_mcp.py", lambda t: t + '\n\ndef _planted():\n    return unhealthy_result(SOURCE, "loading")\n'),
    "ProbeFailure": ("checks/probe_mcp.py", lambda t: t + '\n\ndef _planted():\n    raise ProbeFailure("loading", "x")\n'),
    "SourceUnreadable": ("checks/blocked.py", lambda t: t + '\n\ndef _planted():\n    raise SourceUnreadable("loading")\n'),
    "unreadable=": ("checks/coordination.py", lambda t: t + '\n\ndef _planted(now):\n    return CheckResult(SOURCE, now, (), unreadable="loading")\n'),
    "classifier return": ("checks/probe_resp.py", lambda t: t.replace('    return "bad-reply"\n', '    return "parse-error"\n', 1)),
}


@pytest.mark.parametrize("shape", PLANTED)
def test_the_ratchet_turns_red_for_a_reason_planted_in_each_call_shape(tmp_path, shape):
    module, edit = PLANTED[shape]
    src = _planted(tmp_path, module, edit)
    assert src.joinpath(module).read_text() != (SRC / module).read_text()
    keys = set(_keys(JS.read_text()))
    _, everything = _enumeration()
    missing = missing_entries(_scan(src), keys, set(everything))
    assert missing, f"the ratchet did not see a reason planted through {shape}"
    assert all(m.split("|")[1] in ("loading", "parse-error") for m in missing), missing


def test_a_wildcard_satisfies_a_reason_it_covers_but_a_planted_loading_does_not(tmp_path):
    # `unexpected` is covered by `finding:*|unexpected`: the same plant is green; `loading` is not
    module, _ = PLANTED["_fail"]
    src = _planted(tmp_path, module, lambda t: t + '\n\ndef _p(p):\n    return p._fail("unexpected", "x")\n')
    keys = set(_keys(JS.read_text()))
    _, everything = _enumeration()
    assert missing_entries(_scan(src), keys, set(everything)) == []


# ---------------------------------------------------------------------------- repo paths in text

SCRIPT_RX = re.compile(r"(?:\$CLAUDE_PROJECT_DIR/)?(?:[A-Za-z0-9_][A-Za-z0-9_./-]*\.sh|dev-env/[a-z-]+)\b")


def _table(b) -> dict:
    return dict(b.js("Guidance.keys().map(k => [k, Guidance.lookup(k)])"))


def _texts_of(entry: dict) -> list[str]:
    out = [entry["means"], entry["why"]]
    for item in entry["fix"]:
        out += [v for k, v in item.items() if isinstance(v, str)]
    return out


def missing_scripts(table: dict, root: Path) -> list[str]:
    seen = set()
    for entry in table.values():
        for text in _texts_of(entry):
            seen |= {t.removeprefix("$CLAUDE_PROJECT_DIR/") for t in SCRIPT_RX.findall(text)}
    return sorted(s for s in seen if not ((root / s).is_file() and os.access(root / s, os.X_OK)))


def test_every_script_in_the_source_exists_and_is_executable_without_a_browser():
    source = {"file": {"means": JS.read_text(), "why": "", "fix": []}}
    assert missing_scripts(source, REPO) == []
    assert "dev-env/dev-env" in SCRIPT_RX.findall(source["file"]["means"])
    source["file"]["why"] = "run dev-env/dev-envs start or falkor-chat/scripts/none.sh"
    assert missing_scripts(source, REPO) == ["dev-env/dev-envs", "falkor-chat/scripts/none.sh"]


@needs_chrome
def test_every_script_the_table_names_exists_and_is_executable(rig, tmp_path):
    _, b = _open(rig, "clear")
    table = _table(b)
    assert missing_scripts(table, REPO) == []
    named = set()
    for entry in table.values():
        for text in _texts_of(entry):
            named |= {t.removeprefix("$CLAUDE_PROJECT_DIR/") for t in SCRIPT_RX.findall(text)}
    assert {"cpg/infra/ccg-falkordb.sh", "cypher-mcp/docker-run.sh", "cypher-mcp/build.sh", "dev-env/dev-env"} <= named
    # planted: a renamed script is reported (every other one present in a scratch root)
    for s in named:
        p = tmp_path / s
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\n")
        p.chmod(0o755)
    assert missing_scripts(table, tmp_path) == []
    (tmp_path / "cpg/infra/ccg-falkordb.sh").rename(tmp_path / "cpg/infra/ccg-falkordb-renamed.sh")
    assert missing_scripts(table, tmp_path) == ["cpg/infra/ccg-falkordb.sh"]
    (tmp_path / "cypher-mcp/docker-run.sh").chmod(0o644)
    assert "cypher-mcp/docker-run.sh" in missing_scripts(table, tmp_path)


WIPE_RX = re.compile(r"\b(rebuild|down|reset(?:-p0)?)\b[^.;]*--(confirm|force|yes)\b")


def table_text_problems(table: dict) -> list[str]:
    """Every string of every entry (means, why, words, lead, else, cmd): no markdown backtick
    (the page prints it literally, and a pasted backtick pair is a shell command substitution)
    and no wipe/rebuild verb next to a confirming flag (that stays out of the page's text)."""
    bad = []
    for key, entry in table.items():
        for text in _texts_of(entry):
            if "`" in text:
                bad.append(f"{key}: backtick in {text[:40]!r}")
            if WIPE_RX.search(text):
                bad.append(f"{key}: wipe/rebuild with a confirming flag in {text[:40]!r}")
            if AGENT_RX.search(text):  # the whole table, rendered by a fixture or not
                bad.append(f"{key}: agent name in {text[:40]!r}")
    return bad


@pytest.mark.parametrize("key", ["notice:initiatives|registry-unreadable", "notice:git|invalid-config"])
@pytest.mark.parametrize("name", ["teco", "cobb", "Frontend-Engineer"])
def test_the_text_checker_catches_an_agent_name_in_an_entry_no_fixture_renders(key, name):
    entry = {"means": f"Ask {name} about it.", "why": "w", "fix": [{"words": "x"}]}
    assert table_text_problems({key: entry}) == [f"{key}: agent name in {entry['means'][:40]!r}"]
    assert table_text_problems({key: {"means": "m", "why": "w", "fix": [{"words": "x"}]}}) == []


def test_the_text_checker_catches_a_backtick_and_a_confirmed_rebuild():
    plant = {"k": {"means": "a `b`", "why": "w", "fix": [{"words": "run coordgraph.sh rebuild --confirm x"}, {"words": "down --force"}, {"words": "a reset-p0 then --yes"}]}}
    assert len(table_text_problems(plant)) == 4
    assert table_text_problems({"k": {"means": "m", "why": "w", "fix": [{"words": "sync --changed --confirm coordination"}]}}) == []


@needs_chrome
def test_no_table_text_holds_a_backtick_or_a_confirmed_wipe_or_rebuild(rig):
    _, b = _open(rig, "clear")
    table = _table(b)
    assert len(table) >= 30
    assert table_text_problems(table) == []


# ---------------------------------------------------------------------------- snapshot builders


def _finding(i, source, kind, detail=None, *, area="health", paths=None, title=None):
    f = {
        "area": area, "cause": None, "detail": detail or {}, "id": f"{i:012x}", "kind": kind,
        "source": source, "title": title or f"{source} {kind}",
    }  # fmt: skip
    if paths is not None:
        f["paths"] = paths
    return f


def _snapshot(findings=(), notices=(), area="health"):
    snap = _snap("clear")
    a = _area(snap, area)
    a["findings"], a["notices"] = list(findings), list(notices)
    a["count"] = len(findings) + len(notices)
    a["state"] = "unreadable" if notices else "problems" if findings else "clear"
    return snap


def _notice_text(source, reason):
    """The producer's own wording (labels included), so a changed label turns the pair test red."""
    return compose._notice(source, None if reason == "no-fresh-result" else reason)["text"]


def _pairs():
    health, everything = _enumeration()
    pairs = []
    for s in health:
        pairs += [("service", s, r, [f"finding:{s}|{r}", f"finding:*|{r}"]) for r in sorted(REASON_CLASSES)]
    for s in everything:
        pairs += [("kind", s, k, [f"finding:{s}|{k}"]) for k in sorted(FINDING_KINDS - {"service-unhealthy"})]
        pairs += [("notice", s, r, [f"notice:{s}|{r}", f"notice:*|{r}"]) for r in sorted(REASON_CLASSES)]
    for s in PAGE2_ONLY_SOURCES:
        pairs += [("notice", s, r, [f"notice:{s}|{r}", f"notice:*|{r}"]) for r in sorted(REASON_CLASSES)]
    return pairs


def _pair_snapshot(pairs):
    findings, notices = [], []
    for i, (kind, source, last, _) in enumerate(pairs):
        if kind == "service":
            findings.append(_finding(i, source, "service-unhealthy", {"reason": last, "hint": "h"}, title=f"{source} is unhealthy: {last}"))
        elif kind == "kind":
            findings.append(_finding(i, source, last))
        else:
            notices.append({"source": source, "text": _notice_text(source, last)})
    return _snapshot(findings, notices)


READ_BLOCKS = """(() => { const read = (g) => g.tagName === 'DL'
    ? {dts: [...g.children].filter(e => e.tagName === 'DT').map(e => e.textContent),
       dds: [...g.children].filter(e => e.tagName === 'DD').map(e => e.textContent),
       cmds: [...g.querySelectorAll('.cmd')].map(e => e.textContent)}
    : {fallback: g.textContent};
  const rows = (sel) => [...document.querySelectorAll(sel)].map(li => ({id: li.dataset.id || null,
    blocks: [...li.querySelectorAll('.guidance')].map(read), nDetails: li.querySelectorAll('details').length}));
  return {findings: rows('li.finding'), notices: rows('li.notice')}; })()"""


def _fix_text(entry):
    return "".join(i["else"] if i.get("syncPaths") else i.get("words") or i["cmd"] for i in entry["fix"])


def _expect_block(block, entry, label):
    if entry is None:
        assert block == {"fallback": FALLBACK}, (label, block)
        return
    assert block["dts"] == LABELS, (label, block)
    assert block["dds"][0] == entry["means"] and block["dds"][2] == entry["why"], (label, block)
    assert block["dds"][1].strip() != "" and block["dds"][1] == _fix_text(entry), (label, block)


def _render_pairs(rig):
    """{pair index or 'n<i>': block} for every pair, rendered by the page, plus console problems."""
    server, b = rig
    pairs = _pairs()
    _open(rig, _pair_snapshot(pairs))
    got = b.js(READ_BLOCKS)
    out = {}
    ni = 0
    for i, (kind, *_rest) in enumerate(pairs):
        rows = got["notices"] if kind == "notice" else got["findings"]
        if kind == "notice":
            row = rows[ni]
            ni += 1
        else:
            row = next(r for r in rows if r["id"] == f"{i:012x}")
        out[i] = row
    return pairs, out, got, b.console_problems()


@needs_chrome
def test_every_pair_shows_its_entry_or_the_fallback_never_empty_never_another(rig):
    _, b = rig
    _open(rig, "clear")
    table = _table(b)
    pairs, rows, got, problems = _render_pairs(rig)
    assert len(pairs) > 150 and len(got["findings"]) + len(got["notices"]) == len(pairs)
    hits = 0
    for i, (kind, source, last, keys) in enumerate(pairs):
        row = rows[i]
        assert len(row["blocks"]) == 1 and row["nDetails"] == 1, (pairs[i], row)
        key = next((k for k in keys if k in table), None)
        if kind == "notice" and (source, last) in page2_notice_pairs():
            assert key is not None, ("page 2 shows the fallback for", source, last)
        hits += key is not None
        _expect_block(row["blocks"][0], table.get(key), pairs[i])
    assert 0 < hits < len(pairs)  # both outcomes occur
    assert problems == []


@needs_chrome
@pytest.mark.parametrize("state,key", [("stale", "banner:stale"), ("503", "banner:fetch-failed")])
def test_each_banner_expands_to_one_block(rig, state, key):
    server, b = rig
    _, bb = _open(rig, "clear")
    table = _table(bb)
    server.mode = state
    b.goto("/")
    assert b.wait("!document.getElementById('banner').hidden")
    b.js("document.querySelector('#banner details').open = true")
    got = b.js("[...document.querySelectorAll('#banner .guidance')].map(g => ({dts: [...g.children].filter(e => e.tagName === 'DT').map(e => e.textContent), dds: [...g.children].filter(e => e.tagName === 'DD').map(e => e.textContent)}))")
    assert len(got) == 1
    _expect_block(dict(got[0], cmds=[]), table[key], key)
    assert [p for p in b.console_problems() if "503" not in p] == []  # the 503 is the fetch failing, on purpose


# ---------------------------------------------------------------------------- content pins


@needs_chrome
def test_the_named_entries_say_what_ac13_names(rig):
    server, b = rig
    _, b = _open(rig, "clear")
    table = _table(b)
    ccg = table["finding:ccg-falkordb|refused"]
    cmds = [i["cmd"] for i in ccg["fix"] if "cmd" in i]
    assert cmds == ["cpg/infra/ccg-falkordb.sh up"]
    prose = " ".join(i["words"] for i in ccg["fix"] if "words" in i)
    assert "rebuilt" in prose and "refresh" in prose and "empty" in prose
    # the graph-drift entry: one command per file, whatever its state
    states = ("changed", "unsynced", "gone", "stale-parser")
    paths = [f"docs/reviews/{s}.md" for s in states]
    files = "; ".join(f"{p} ({s})" for p, s in zip(paths, states))
    drift = _finding(1, "coordination", "graph-drift", {"count": "4", "files": files}, area="execution", paths=paths)
    _open(rig, _snapshot([drift], area="execution"))
    b.js("document.querySelector('.finding details').open = true")
    got = b.js(READ_BLOCKS)["findings"][0]["blocks"][0]["cmds"]
    assert got == [f"{SYNC}'{p}'" for p in paths]


@needs_chrome
def test_fixed_commands_never_wipe_or_rebuild_and_name_real_files(rig):
    _, b = rig
    _open(rig, "clear")
    table = _table(b)
    fixed = [i["cmd"] for e in table.values() for i in e["fix"] if "cmd" in i]
    assert fixed and not [c for c in fixed if re.search(r"--force|reset-p0|rebuild|\bdown\b", c)]
    pairs, rows, _, _ = _render_pairs(rig)
    shown = {c for r in rows.values() for blk in r["blocks"] for c in blk.get("cmds", [])}
    assert shown and shown <= set(fixed)


def _forbidden_in_rendered(rig):
    _, rows, _, _ = _render_pairs(rig)
    shown = {c for r in rows.values() for blk in r["blocks"] for c in blk.get("cmds", [])}
    return [c for c in shown if re.search(r"--force|reset-p0|rebuild|\bdown\b", c)]


@needs_chrome
def test_a_planted_wipe_command_in_an_entry_is_caught(rig):
    server, _ = rig
    with _scratch_web(server, {"guidance.js": [("c('cpg/infra/ccg-falkordb.sh status'),\n        w(\"Do not restart", "c('cpg/infra/ccg-falkordb.sh down --force'),\n        w(\"Do not restart")]}):
        assert _forbidden_in_rendered(rig) == ["cpg/infra/ccg-falkordb.sh down --force"]


@contextlib.contextmanager
def _scratch_web(server, edits=None, remove=()):
    tmp = Path(tempfile.mkdtemp(prefix="dash-web-"))
    web = tmp / "web"
    shutil.copytree(WEB, web)
    for name, pairs in (edits or {}).items():
        text = (web / name).read_text()
        for old, new in pairs:
            assert old in text, f"mutation target missing: {old!r}"
            text = text.replace(old, new, 1)
        (web / name).write_text(text)
    for name in remove:
        (web / name).unlink()
    server.web = web
    try:
        yield web
    finally:
        server.web = WEB
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------- fallbacks


def _only_fallbacks(got):
    rows = got["findings"] + got["notices"]
    assert rows
    for r in rows:
        assert [blk == {"fallback": FALLBACK} for blk in r["blocks"]] == [True], r


@needs_chrome
def test_a_deleted_entry_changes_exactly_its_own_pair(rig):
    server, b = rig
    pairs, base, _, _ = _render_pairs(rig)
    victim = "finding:cypher-mcp|image-not-built"
    text = JS.read_text()
    start = text.index(f"    ['{victim}'")
    end = text.index("    }],\n", start) + len("    }],\n")
    with _scratch_web(server, {"guidance.js": [(text[start:end], "")]}):
        _, mutated, _, problems = _render_pairs(rig)
    changed = [pairs[i] for i in base if base[i] != mutated[i]]
    assert [(p[1], p[2]) for p in changed] == [("cypher-mcp", "image-not-built")]
    assert mutated[pairs.index(changed[0])]["blocks"] == [{"fallback": FALLBACK}]
    assert problems == []


@needs_chrome
def test_a_malformed_entry_renders_the_fallback_not_an_empty_block(rig):
    server, b = rig
    pairs, base, _, _ = _render_pairs(rig)
    why = '      why: "The graph-query tool cannot be tested, and may not work.",'
    for old, new, victim in (
        (why, '      why: "",', ("cypher-mcp", "invalid-config")),
        ('      fix: [w("Correct the host or port in that entry.")],', "      fix: [],", ("cypher-mcp", "invalid-config")),
        ('      fix: [w("Correct the host or port in that entry.")],', '      fix: [{ words: "" }],', ("cypher-mcp", "invalid-config")),
    ):
        with _scratch_web(server, {"guidance.js": [(old, new)]}):
            _, mutated, _, problems = _render_pairs(rig)
        changed = [pairs[i][1:3] for i in base if base[i] != mutated[i]]
        assert changed == [victim], (new, changed)
        broken = next(i for i in base if pairs[i][1:3] == victim)
        assert mutated[broken]["blocks"] == [{"fallback": FALLBACK}], (new, mutated[broken])
        assert problems == []


@needs_chrome
def test_a_new_reason_an_unknown_pair_and_odd_inputs_show_the_fallback(rig):
    server, b = rig
    findings = [
        _finding(1, "falkordb-dev", "service-unhealthy", {"reason": "brand-new", "hint": ""}, title="falkordb-dev is unhealthy: brand-new"),
        _finding(2, "nowhere", "service-unhealthy", {"reason": "refused", "hint": ""}, title="nowhere is unhealthy: refused"),
        _finding(3, "falkordb-dev", "service-unhealthy", {"hint": "no reason key"}, title="falkordb-dev is unhealthy"),
        _finding(4, "coordination", "brand-new-kind", {}),
        _finding(5, "__proto__", "service-unhealthy", {"reason": "constructor"}),
    ]
    notices = [
        {"source": "falkordb-dev", "text": "falkordb-dev unreadable: brand-new"},
        {"source": "falkordb-dev", "text": "something the producer never says"},
        {"source": "coordination", "text": "coordination unreadable: graph-unreadable"},  # label is not the producer's
        {"source": "x", "text": "x unreadable: "},
    ]
    _open(rig, _snapshot(findings, notices))
    _only_fallbacks(b.js(READ_BLOCKS))
    assert b.console_problems() == []


@needs_chrome
def test_a_missing_guidance_script_costs_the_guidance_never_the_rows(rig):
    server, b = rig
    with _scratch_web(server, remove=("guidance.js",)):
        _open(rig, "kinds")
        got = b.js(READ_BLOCKS)
        _only_fallbacks(got)
        snap = _load("kinds")
        assert len(got["findings"]) == sum(len(a["findings"]) for a in snap["areas"])
        assert b.js("typeof Guidance") == "undefined"
        # the browser's own report of the missing script (404, then a refused MIME type) is all there is
        assert [p for p in b.console_problems() if "404" not in p and "guidance.js" not in p] == []
        assert _count(b, "[id=banner]") == 1 and b.js("document.getElementById('banner').hidden")


@needs_chrome
def test_a_throwing_guidance_costs_the_guidance_never_the_rows(rig):
    server, b = rig
    boom = "const Guidance = { forFinding() { throw new Error('boom'); }, forNotice() { throw new Error('boom'); }, forBanner() { throw new Error('boom'); } };\n"
    text = JS.read_text()
    with _scratch_web(server, {"guidance.js": [(text, boom)]}):
        _open(rig, "kinds_unreadable")
        got = b.js(READ_BLOCKS)
        _only_fallbacks(got)
        assert _count(b, "li.notice") >= 1
        assert b.console_problems() == []
        server.mode = "stale"
        b.goto("/")
        assert b.wait("!document.getElementById('banner').hidden")
        b.js("document.querySelector('#banner details').open = true")
        assert b.js("document.querySelector('#banner .guidance').textContent") == FALLBACK
        assert "out of date" in b.js("document.querySelector('#banner summary').textContent")
    with _scratch_web(server, {"guidance.js": [(text, "const Guidance = { forFinding() { return 'not a node'; }, forNotice() { return null; }, forBanner() { return {}; } };\n")]}):
        _open(rig, "kinds")
        _only_fallbacks(b.js(READ_BLOCKS))


# ---------------------------------------------------------------------------- commands: round trip

ACCEPT = [
    "docs/a;b.md", "it's.md", "a'b'c", "''", "'", "$(touch PWNED).md", "`touch PWNED`.md", "$HOME.md",
    "*", "?*[a]", "~", "a=b", "a b", 'say "hi".md', "!x", "{a,b}.md", "#c", "a/b c/d.md",
    "x (y).md", "a&b|c<d>e.md", "x" * 200, "a%s%n.md", ".hidden", "a/.hidden/..b", "a..b/c.d",
]  # fmt: skip
REJECT = [
    "", "-x.md", "--confirm", "/etc/passwd", "a\\b.md", "a\\'b", "a\nb.md", "a\tb.md", "a\x1b[201~b",
    "a\x7fb", "a\x85b", "a\u00adb.md", "a\ue000b.md", "a\u2028b.md", "a\u2029b.md", "a\u202eb.md",
    "a\u00a0b.md", "a\u3000b.md", "a\ud800b.md", "x" * 201, "\U0001f600" * 201,
    "r\u00e9sum\u00e9 \u00fc.md", "\U0001f600" * 200, "a\u3164b", "a\u115fb", "a\u2800b", "a\u034fb", "a\ufe0fb",
    "\u0301a", "\u0430.md", "a//b", "a/../b", "./a", "a/", " a", "a ", "trailing space ", "a/./b", "..", ".", "a/..",
]  # fmt: skip


def _drift_snapshot(names):
    chunks = [names[i : i + 20] for i in range(0, len(names), 20)]
    findings = [
        _finding(i, "coordination", "graph-drift", {"count": str(len(c)), "files": "; ".join(f"{n} (changed)" for n in c)}, area="execution", paths=c)
        for i, c in enumerate(chunks, 1)
    ]
    return _snapshot(findings, area="execution"), chunks


def _shell_args(shell: str, command: str) -> list[str]:
    assert command.startswith(SYNC.split(" ", 1)[0] + " ")
    script = "prog() { for a in \"$@\"; do printf '%s\\0' \"$a\"; done; }\nprog " + command.split(" ", 1)[1]
    with tempfile.TemporaryDirectory() as d:
        res = subprocess.run([shell, "-c", script], cwd=d, capture_output=True, check=True)
        assert os.listdir(d) == [], f"{shell} created {os.listdir(d)} for {command!r}"
    return res.stdout.decode().split("\0")[:-1]


def _roundtrip_failures(rig, accept=ACCEPT, reject=REJECT):
    from coordgraph.cli import build_parser

    server, b = rig
    names = accept + reject
    snap, chunks = _drift_snapshot(names)
    _open(rig, snap)
    cmds = b.js("[...document.querySelectorAll('li.finding')].sort((a, b) => a.dataset.id.localeCompare(b.dataset.id)).map(li => [...li.querySelectorAll('.cmd')].map(e => e.textContent))")
    failures = []
    for chunk, shown in zip(chunks, cmds):
        want = [n for n in chunk if n in accept]
        if len(shown) != len(want):
            failures.append(f"{len(shown)} commands for {len(want)} whole names in {chunk!r}")
            continue
        for name, cmd in zip(want, shown):
            args = ["coordination-graph/coordgraph.sh", "sync", "--confirm", "coordination", name]
            try:
                if shlex.split(cmd) != args:
                    failures.append(f"shlex {cmd!r}")
                for shell in ("bash", "dash"):
                    if _shell_args(shell, cmd) != args[1:]:
                        failures.append(f"{shell} {cmd!r}")
                ns = build_parser().parse_args(shlex.split(cmd)[1:])
                if ns.paths != [name] or ns.confirm != "coordination":
                    failures.append(f"argparse {cmd!r}")
            except (ValueError, SystemExit, subprocess.CalledProcessError, AssertionError) as exc:
                failures.append(f"{type(exc).__name__} {cmd!r}")
    return failures


@needs_chrome
def test_every_hostile_name_round_trips_through_real_shells_and_the_real_parser(rig):
    assert _roundtrip_failures(rig) == []


@needs_chrome
def test_rejected_names_show_words_only(rig):
    server, b = rig
    snap, _ = _drift_snapshot(REJECT[:20])
    _open(rig, snap)
    assert _count(b, ".cmd") == 0
    texts = b.js("[...document.querySelectorAll('.guidance dd')].map(e => e.textContent)")
    assert any("sync --changed --confirm coordination" in t for t in texts)  # the words say what to do


def _replace_once(old, new):
    return {"guidance.js": [(old, new)]}


QUOTE_LINE = "const quoted = \"'\" + path.replace(/'/g, () => \"'\\\\''\") + \"'\";"
MUTANTS = {
    "unquoted builder": _replace_once(QUOTE_LINE, "const quoted = path;"),
    "first quote only": _replace_once("path.replace(/'/g, () => \"'\\\\''\")", "path.replace(\"'\", () => \"'\\\\''\")"),
    "a different replacement": _replace_once("() => \"'\\\\''\"", "() => \"'\\\\\\\\''\""),
    "no leading dash rule": _replace_once("if (path[0] === '-') return null;", ""),
    "no backslash rule": _replace_once("if (path.includes('\\\\')) return null;", ""),
    "no printable-ascii rule": _replace_once("if (!PRINTABLE_ASCII.test(path)) return null;", ""),
    "no length rule": _replace_once("if (path.length > PATH_MAX) return null;", ""),
    "no leading-space rule": _replace_once("path[0] === ' ' || ", ""),
    "no trailing-space rule": _replace_once(" || path[path.length - 1] === ' '", ""),
    "no empty-segment rule": _replace_once("seg === '' || ", ""),
    "no dot-segment rule": _replace_once(" || seg === '.' ||", " ||"),
    "no dotdot-segment rule": _replace_once(" || seg === '..'", ""),
}


@needs_chrome
@pytest.mark.parametrize("name", MUTANTS)
def test_the_round_trip_turns_red_for_each_planted_builder(rig, name):
    server, _ = rig
    with _scratch_web(server, MUTANTS[name]):
        assert _roundtrip_failures(rig), f"mutant {name!r} survived"


# ---------------------------------------------------------------------------- one command per file


@needs_chrome
def test_one_command_per_whole_file_none_for_the_rest_and_words_without_paths(rig):
    server, b = rig
    paths = [f"docs/reviews/f{i}.md" for i in range(20)]
    files25 = "; ".join(f"{p} (unsynced)" for p in paths) + "; +5 more"
    big = _finding(1, "coordination", "graph-drift", {"count": "25", "files": files25}, area="execution", paths=paths)
    forged = _finding(6, "coordination", "graph-drift", {"count": "30", "files": "x"}, area="execution", paths=[f"d/g{i}.md" for i in range(30)])
    paren = _finding(2, "coordination", "graph-drift", {"count": "1", "files": "docs/x (y).md (changed)"}, area="execution", paths=["docs/x (y).md"])
    none = _finding(3, "coordination", "graph-drift", {"count": "2", "files": "a.md (changed); b.md (changed)"}, area="execution")
    unsafe = _finding(4, "coordination", "graph-drift", {"count": "2", "files": "-x.md (changed); ok.md (changed)"}, area="execution", paths=["-x.md", "ok.md"])
    exact = _finding(5, "coordination", "graph-drift", {"count": "1", "files": "ok.md (changed)"}, area="execution", paths=["ok.md"])
    _open(rig, _snapshot([big, paren, none, unsafe, exact, forged], area="execution"))
    rows = {r["id"]: r for r in b.js(READ_BLOCKS)["findings"]}
    ids = [f"{i:012x}" for i in range(1, 6)]
    cmds = [rows[i]["blocks"][0]["cmds"] for i in ids]
    fix = [rows[i]["blocks"][0]["dds"][1] for i in ids]
    assert cmds[0] == [f"{SYNC}'{p}'" for p in paths] and len(cmds[0]) == 20
    assert "sync --changed --confirm coordination" in fix[0]  # 5 files without a command
    assert cmds[1] == [f"{SYNC}'docs/x (y).md'"]
    assert cmds[2] == [] and "sync --changed --confirm coordination" in fix[2]
    assert cmds[3] == [f"{SYNC}'ok.md'"] and "sync --changed" in fix[3]
    assert cmds[4] == [f"{SYNC}'ok.md'"] and "sync --changed" not in fix[4]  # nothing left over
    assert len(rows[f"{6:012x}"]["blocks"][0]["cmds"]) == 20  # a forged longer list is cut to the contract's 20
    assert b.console_problems() == []


MASKED = "docs/[redacted].md"
HIDDEN_NAME_WORDS = "is hidden by the dashboard"  # the sentence the owner reads in place of a command


def _masked_finding(i=1, paths=(MASKED,), count="1"):
    return _finding(i, "coordination", "graph-drift", {"count": count, "files": "x (changed)"}, area="execution", paths=list(paths))


def _masked_blocks(b):
    return b.js(READ_BLOCKS)["findings"]


@needs_chrome
def test_a_masked_drift_name_gets_no_command_and_the_owner_is_told_the_name_is_hidden(rig):
    server, b = rig
    ok = "docs/ok.md"
    only = _masked_finding(1)
    mixed = _masked_finding(2, paths=[MASKED, ok], count="2")
    bracket = _finding(3, "coordination", "graph-drift", {"count": "1", "files": "x (changed)"}, area="execution", paths=["docs/[a].md"])
    _open(rig, _snapshot([only, mixed, bracket], area="execution"))
    rows = {r["id"]: r["blocks"][0] for r in _masked_blocks(b)}
    assert rows[f"{1:012x}"]["cmds"] == [] and HIDDEN_NAME_WORDS in rows[f"{1:012x}"]["dds"][1]
    assert rows[f"{2:012x}"]["cmds"] == [f"{SYNC}'{ok}'"] and HIDDEN_NAME_WORDS in rows[f"{2:012x}"]["dds"][1]
    assert rows[f"{3:012x}"]["cmds"] == [f"{SYNC}'docs/[a].md'"]  # brackets alone are a real name
    assert b.console_problems() == []


@needs_chrome
def test_a_masked_drift_name_copied_onto_page_2_gets_no_command_either(rig):
    b = _open_view(rig, _page2_snapshot(extra_findings=[_masked_finding(7)]), "#initiatives")
    _expand_everything(b)
    row = next(r for r in _masked_blocks(b) if r["id"] == f"{7:012x}")["blocks"][0]
    assert row["cmds"] == [] and HIDDEN_NAME_WORDS in row["dds"][1]


@needs_chrome
def test_dropping_the_masked_name_refusal_turns_the_masked_name_tests_red(rig):
    server, b = rig
    with _scratch_web(server, {"guidance.js": [("    if (path.includes('[redacted]')) return null; // the server's mask token: not a real file name\n", "")]}):
        _open(rig, _snapshot([_masked_finding(1)], area="execution"))
        assert _masked_blocks(b)[0]["blocks"][0]["cmds"] != []  # the mutant offers the command: the plant is live


@needs_chrome
@pytest.mark.parametrize("bad", [None, "docs/a.md", {"0": "a"}, [1], ["a", None]])
def test_a_paths_field_of_the_wrong_type_is_an_unexpected_reply(rig, bad):
    server, b = rig
    f = _finding(1, "coordination", "graph-drift", {"count": "1", "files": "a.md (changed)"}, area="execution")
    f["paths"] = bad
    server.mode = _snapshot([f], area="execution")
    b.goto("/")
    assert b.wait("!document.getElementById('banner').hidden")
    assert "unexpected reply" in b.js("document.querySelector('#banner summary').textContent")


@needs_chrome
def test_the_generated_drift_fixture_shows_commands_for_whole_files_only(rig):
    server, b = _open(rig, "drift")
    snap = _load("drift")
    for area_id in ("waiting", "execution"):
        f = _area(snap, area_id)["findings"][0]
        sel = f"li.finding[data-id=\"{f['id']}\"]"
        b.js(f"document.querySelector('{sel} details').open = true")
        shown = b.js(f"[...document.querySelectorAll('{sel} .cmd')].map(e => e.textContent)")
        whole = [p for p in f["paths"] if not p.startswith(("-", "/"))]  # the page refuses these two
        assert len(shown) == len(whole) and shown, area_id
        order = b.js(f"[...document.querySelector('{sel} details').children].map(e => e.tagName + (e.classList.contains('guidance') ? '.guidance' : ''))")
        assert order == ["SUMMARY", "DL", "DL.guidance"], order  # the row's own detail stays above its guidance
        assert len(f["paths"]) < int(f["detail"]["count"])  # the rest are described in words
        assert "sync --changed" in b.js(f"document.querySelector('{sel} .guidance dd:nth-of-type(2)').textContent")
    assert b.console_problems() == []


# ---------------------------------------------------------------------------- no controls, no request

CONTROLS = "button, form, [onclick], [role=button], a[href], input, select, textarea"
# The menu and page 2's sort/filter controls are allowed (dashboard-initiatives FR-8); everywhere
# else the whole document is scanned (rows, notices, the banner outside its <details>, empty-state lines).
STRAY = (
    f"[...document.querySelectorAll({json.dumps(CONTROLS)})]"
    ".filter(e => !e.closest('header nav') && !e.closest('#initiatives-view .controls')).map(e => e.outerHTML)"
)


def _expand_everything(b):
    b.js("document.querySelectorAll('details').forEach(d => { d.open = true })")
    time.sleep(0.2)


@needs_chrome
@pytest.mark.parametrize("mode", ["kinds", "kinds_unreadable", "drift", "stale", "503"])
def test_no_expanded_row_notice_or_banner_has_a_control(rig, mode):
    server, b = _open(rig, "clear") if mode == "503" else _open(rig, mode)
    if mode == "503":
        server.mode = mode
        b.goto("/")
        assert b.wait("!document.getElementById('banner').hidden")
    _expand_everything(b)
    assert _count(b, ".guidance") >= 1
    assert b.js(STRAY) == []
    assert b.js("[...document.querySelectorAll('summary')].every(s => s.matches('summary') && !s.matches('" + CONTROLS + "'))")


@needs_chrome
def test_a_planted_button_in_a_guidance_block_turns_the_check_red(rig):
    server, b = rig
    edit = _replace_once("const dl = element('dl', 'guidance');", "const dl = element('dl', 'guidance'); dl.appendChild(document.createElement('button'));")
    with _scratch_web(server, edit):
        _open(rig, "kinds")
        _expand_everything(b)
        assert b.js(STRAY) != []


@needs_chrome
@pytest.mark.parametrize("mode", ["stale", "503"])
def test_a_planted_button_in_the_banner_outside_its_details_turns_the_check_red(rig, mode):
    server, b = rig
    edit = {"app.js": [("banner.replaceChildren(d);", "banner.replaceChildren(d, el('button', null, 'go'));")]}
    with _scratch_web(server, edit):
        server.mode = "clear" if mode == "503" else mode
        b.goto("/")
        assert b.wait("document.querySelectorAll('.area').length === 3")
        if mode == "503":
            server.mode = "503"
            _reload_data(b)
        assert b.wait("!document.getElementById('banner').hidden")
        assert b.js("document.querySelectorAll('#banner details').length") == 1
        assert b.js(STRAY) != []


# ---- AC-13 over both views (every expandable row of page 2 through ctx.findingItem / ctx.noticeItem)

AGENT_RX = re.compile(
    r"\b(" + "|".join(sorted(p.name for p in (REPO / "claude").iterdir() if (p / f"{p.name}.md").is_file())) + r")\b", re.I
)
UNKNOWN_NOTICE = {"source": "initiatives", "text": "initiatives unreadable: a-reason-nobody-wrote-yet"}
BLOCKS = "[...document.querySelectorAll('.guidance')].map(g => ({text: g.textContent, fallback: g.classList.contains('fallback'), controls: g.querySelectorAll(%s).length, inInit: !!g.closest('#initiatives-view')}))" % json.dumps(CONTROLS)


def _page2_snapshot(extra_notices=(), extra_findings=()):
    snap = _load("initiatives")
    snap["initiatives"]["notices"] = list(snap["initiatives"]["notices"]) + list(extra_notices)
    snap["initiatives"]["findings"] = list(snap["initiatives"]["findings"]) + list(extra_findings)
    return snap


def _open_view(rig, mode, hash_):
    server, b = rig
    server.mode = mode
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank'")
    b.goto("/" + hash_)
    assert b.wait("document.querySelectorAll('.area').length === 3 && document.getElementById('updated').textContent !== 'never'")
    if hash_:
        assert b.wait("document.querySelectorAll('#init-body li').length > 0")
    return b


def _check_blocks(b, *, page2):
    _expand_everything(b)
    assert b.js(STRAY) == []  # nothing but the menu and the controls, in rows, notices and efforts alike
    blocks = b.js(BLOCKS)
    assert blocks and any(x["inInit"] == page2 for x in blocks)
    for x in blocks:
        assert x["controls"] == 0 and "`" not in x["text"] and not AGENT_RX.search(x["text"]), x
    return [x for x in blocks if x["inInit"] == page2]


@needs_chrome
@pytest.mark.parametrize("mode", ["kinds", "kinds_unreadable", "drift"])
def test_page_1_guidance_blocks_have_no_control_backtick_or_agent_name(rig, mode):
    b = _open_view(rig, mode, "")
    assert _check_blocks(b, page2=False)


@needs_chrome
@pytest.mark.parametrize("mode", ["initiatives", "initiatives_unreadable"])
def test_page_2_rows_notices_and_efforts_have_no_control_backtick_or_agent_name(rig, mode):
    b = _open_view(rig, mode, "#initiatives")
    mine = _check_blocks(b, page2=True)
    assert mine and not any(x["fallback"] for x in mine)  # every pair page 2 shows today has an entry
    if mode == "initiatives":
        assert b.js("document.querySelectorAll('#init-body li.effort details dl').length") >= 5
        assert b.js("document.querySelectorAll('#init-body li.finding, #init-body li.notice').length") >= 3


INCOMPLETE_NOTICE = {"source": "initiatives", "text": "initiatives incomplete: timeout"}


@needs_chrome
def test_page_2_shows_the_incomplete_timeout_entry_not_the_fallback_nor_the_wildcard(rig):
    b = _open_view(rig, _page2_snapshot([INCOMPLETE_NOTICE]), "#initiatives")
    means, fix, why = PAGE2_WORDING["notice:initiatives|timeout"]
    mine = _check_blocks(b, page2=True)
    hits = [x for x in mine if means in x["text"]]
    assert len(hits) == 1 and fix in hits[0]["text"] and why in hits[0]["text"] and not hits[0]["fallback"]
    assert not any(x["fallback"] for x in mine)


@needs_chrome
def test_an_incomplete_notice_of_another_source_gets_no_wildcard_entry(rig):
    b = _open_view(rig, _page2_snapshot([{"source": "git", "text": "git incomplete: timeout"}]), "#initiatives")
    mine = _check_blocks(b, page2=True)
    assert [x["text"] for x in mine if x["fallback"]] == [FALLBACK]


@needs_chrome
def test_an_unknown_key_on_page_2_shows_the_exact_fallback_line(rig):
    snap = _page2_snapshot([UNKNOWN_NOTICE])
    b = _open_view(rig, snap, "#initiatives")
    mine = _check_blocks(b, page2=True)
    fallbacks = [x for x in mine if x["fallback"]]
    assert [x["text"] for x in fallbacks] == [FALLBACK]
    assert b.console_problems() == []


@needs_chrome
def test_a_planted_button_in_an_effort_row_turns_the_page_2_check_red(rig):
    server, b = rig
    edit = {"initiatives.js": [("dl.appendChild(ctx.el('dt', null, name));", "dl.appendChild(document.createElement('button')); dl.appendChild(ctx.el('dt', null, name));")]}
    with _scratch_web(server, edit):
        b = _open_view(rig, "initiatives", "#initiatives")
        _expand_everything(b)
        assert b.js(STRAY) != []


@needs_chrome
def test_expanding_and_collapsing_everything_makes_no_request(rig):
    server, b = _open(rig, "kinds")
    time.sleep(0.5)
    mark = len(server.requests)
    for _ in range(3):
        _expand_everything(b)
        b.js("document.querySelectorAll('details').forEach(d => { d.open = false })")
        time.sleep(0.2)
    b.js("document.querySelectorAll('.finding summary, .notice summary').forEach(s => s.click())")
    time.sleep(0.5)
    assert server.requests[mark:] == []  # not even the regular poll fell inside this window


# ---------------------------------------------------------------------------- contrast and glyphs


def _pseudo_ratios(b, tag):
    return [t["ratio"] for t in _contrast(b)["text"] if t["tag"].startswith(tag) and "::" in t["tag"]]


@needs_chrome
@pytest.mark.parametrize("mode", ["kinds_unreadable", "drift", "stale", "503"])
def test_every_guidance_element_and_glyph_meets_the_bound(rig, mode):
    server, b = _open(rig, "clear")
    server.mode = mode
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank'")
    b.goto("/")
    assert b.wait("document.querySelectorAll('.area').length === 3 && document.getElementById('updated').textContent !== 'never' || !document.getElementById('banner').hidden")
    _expand_everything(b)
    out = _expect_contrast(b, mode)
    texts = [t["text"] for t in out["text"]]
    assert any(t.startswith("What it means") for t in texts)
    if mode == "kinds_unreadable":
        assert _pseudo_ratios(b, "SUMMARY") and _count(b, ".notice details[open] > summary") >= 1
        assert b.js("getComputedStyle(document.querySelector('.notice summary'), '::before').content") == '"\u25be"'
    if mode in ("stale", "503"):
        assert any("::before" in t["tag"] and t["tag"].startswith("SUMMARY") for t in out["text"])
        assert b.js("getComputedStyle(document.querySelector('#banner summary'), '::before').content") == '"\u25be"'
    if mode == "drift":
        assert _count(b, ".cmd") >= 5


CLOSED = '"\u25b8"'
PSEUDO = "getComputedStyle(document.querySelector('%s'), '::before').content"


@needs_chrome
@pytest.mark.parametrize("mode,sel", [("kinds_unreadable", ".notice summary"), ("stale", "#banner summary"), ("503", "#banner summary")])
def test_a_closed_notice_and_banner_show_the_closed_disclosure_glyph(rig, mode, sel):
    server, b = _open(rig, "clear")
    server.mode = mode
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank'")
    b.goto("/")
    assert b.wait("document.querySelectorAll('.area').length === 3 && document.getElementById('updated').textContent !== 'never' || !document.getElementById('banner').hidden")
    assert b.js(f"!document.querySelector('{sel}').parentElement.open")
    assert b.js(PSEUDO % sel) == CLOSED


@needs_chrome
@pytest.mark.parametrize("rule", [
    ".notice summary::before { color: #3a4049 !important }",
    ".banner summary::before { color: #3a4049 !important }",
    ".cmd::before { content: '$'; color: #3a4049 !important }",
])
def test_a_planted_low_contrast_glyph_is_caught(rig, rule):
    server, b = _open(rig, "clear")
    mode = "kinds_unreadable" if rule.startswith(".notice") else "drift" if rule.startswith(".cmd") else "stale"
    server.mode = mode
    b.goto("/blank")
    assert b.wait("location.pathname === '/blank'")
    b.goto("/")
    assert b.wait("document.getElementById('updated').textContent !== 'never'")
    _expand_everything(b)
    _expect_contrast(b, "before the plant")
    b.js(f"document.styleSheets[0].insertRule({json.dumps(rule)}, 0)")
    worst = min(_contrast(b)["text"], key=lambda t: t["ratio"])
    assert worst["ratio"] < MIN_TEXT and "::before" in worst["tag"], worst


@needs_chrome
def test_a_command_copies_as_its_text_with_spaces_and_no_trailing_newline(rig):
    server, b = rig
    f = _finding(1, "coordination", "graph-drift", {"count": "1", "files": "docs/a b.md (changed)"}, area="execution", paths=["docs/a b.md"])
    _open(rig, _snapshot([f], area="execution"))
    b.js("document.querySelector('.finding details').open = true")
    assert b.js("getComputedStyle(document.querySelector('.cmd')).whiteSpace") == "pre-wrap"
    assert b.js("getComputedStyle(document.querySelector('.cmd')).display") == "block"
    assert b.js("getComputedStyle(document.querySelector('.cmd')).userSelect") == "all"
    b.js("document.querySelector('.cmd').scrollIntoView()")
    x, y = b.js("(() => { const r = document.querySelector('.cmd').getBoundingClientRect(); return [r.left + 10, r.top + r.height / 2]; })()")
    for typ in ("mousePressed", "mouseReleased"):
        b.call("Input.dispatchMouseEvent", {"type": typ, "x": x, "y": y, "button": "left", "clickCount": 1}, sess=True)
    selected = b.js("getSelection().toString()")
    want = f"{SYNC}'docs/a b.md'"
    assert b.js("document.querySelector('.cmd').textContent") == want
    assert selected == want, repr(selected)  # whole command, spaces kept, nothing to execute after it


# ---------------------------------------------------------------------------- state survives a re-render


@needs_chrome
def test_an_open_notice_and_its_focus_survive_a_rerender(rig):
    server, b = _open(rig, "kinds_unreadable")
    key = b.js("document.querySelector('.notice details').dataset.key")
    assert re.fullmatch(r"\w+:notice:[\w-]+", key)
    b.js("document.querySelector('.notice details > summary').click()")
    assert b.wait("document.querySelector('.notice details').open")
    b.js("document.querySelector('.notice details > summary').focus()")
    time.sleep(0.3)
    snap = _load("kinds_unreadable")
    snap["areas"][2]["findings"][0]["title"] = "A changed title"  # a different area changes
    server.mode = snap
    _reload_data(b)
    assert b.wait("[...document.querySelectorAll('.lead')].some(e => e.textContent === 'A changed title')")
    assert b.js("document.querySelector('.notice details').dataset.key") == key
    assert b.js("document.querySelector('.notice details').open") is True
    assert b.js("document.activeElement.parentElement.dataset.key") == key
    assert b.js("document.activeElement.tagName") == "SUMMARY"


@needs_chrome
def test_the_banner_stays_open_and_focused_while_it_is_rebuilt_every_poll(rig):
    server, b = rig
    snap = _load("stale")
    server.mode = snap
    b.goto("/")
    assert b.wait("!document.getElementById('banner').hidden")
    b.js("document.querySelector('#banner summary').click()")
    assert b.wait("document.querySelector('#banner details').open")
    b.js("document.querySelector('#banner summary').focus()")
    time.sleep(0.3)
    old_age = round(snap["ageS"])
    older = dict(snap, ageS=snap["ageS"] + 10)
    server.mode = older
    b.js("window.__before = document.querySelector('#banner details')")
    _reload_data(b)
    assert b.wait(f"document.querySelector('#banner summary').textContent.includes('{old_age + 10} s old')")
    assert b.js("window.__before !== document.querySelector('#banner details')")  # really rebuilt
    assert b.js("document.querySelector('#banner details').open") is True
    assert b.js("document.activeElement === document.querySelector('#banner summary')") is True


@needs_chrome
def test_the_banner_reads_once_closed_guidance_is_not_announced_and_opening_adds_no_text(rig):
    server, b = _open(rig, "clear")
    server.mode = "stale"
    b.js("window.__muts = []; new MutationObserver(m => { for (const r of m) window.__muts.push(r.type); }).observe(document.getElementById('banner'), {childList: true, characterData: true, subtree: true});")
    _reload_data(b)
    assert b.wait("!document.getElementById('banner').hidden")
    assert _count(b, "[role=alert]") == 1 and b.js("document.getElementById('banner').getAttribute('role')") == "alert"
    # closed: the guidance has no box, so it is not in the accessibility tree
    assert b.js("document.querySelector('#banner .guidance').checkVisibility()") is False
    b.js("window.__muts = []")
    b.js("document.querySelector('#banner summary').click()")
    assert b.wait("document.querySelector('#banner details').open")
    time.sleep(0.3)
    assert b.js("document.querySelector('#banner .guidance').checkVisibility()") is True
    assert b.js("window.__muts") == []  # opening changed no node text: nothing new for a live region to read
