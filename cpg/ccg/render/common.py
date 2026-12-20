"""What the two renderers share: the fenced/masked data helpers, the grouping, and every sentence a fact becomes.

Spec: ``docs/plans/connected-code-graph-answer-spec.md`` §7.1-§7.3 (G-1, F-3, F-4) and ``-answer-spec2.md`` §3.2-§3.5, §4.2;
plan ``docs/plans/connected-code-graph-p1-answers.md`` P1-24. Deterministic templates only: every sentence is a fixed
template filled from the document, and no fact is model-written.

Two rules hold for every string this module emits:

* a **data field** (``answer.DATA_FIELDS``: anything an attacker can write into source) enters the text only through
  :func:`data`, which is ``answer.fence_data`` (F-3), after ``answer.mask_identifier`` for the F-4 field kinds;
* a value the engine mints (an id, enum, registry code, integer, timestamp) is printed as it is.

The renderers fence every ``DATA_FIELDS`` value and mask the F-4 field kinds, for whatever document they are given.
Fields the engine mints (reason codes, ``endpoint``, ``lang``, ``repoId``, ports, enums) are printed as they are, so
they rely on a document that has passed ``answer.validate``: **callers must run ``validate`` first** (P1-25, P1-26).
The one exception is ``ccg.render.summary_input``, the model-bound output, which validates its own input.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterator

from ccg import answer
from ccg.answer import fence_data, mask_identifier
from ccg.engine import config

#: ``ContractPoint.contractKind`` values whose ``keyNorm`` is an F-4 field, and the ``field_kind`` they use (§7.3).
_CONTRACT_F4 = frozenset({"config_key", "env_var", "http"})
_STATUS_RANK = {"confirmed": 0, "possible": 1}

#: Plain-language gloss of the reason codes whose meaning is unambiguous; the code itself is always printed too.
REASON_GLOSS = {
    "name-match": "matched by name only, the callee is not resolved",
    "resolution-unverified": "another possible callee of a call that already resolves",
    "runtime-built": "the key is built at run time",
    "flow-dependent": "one call reads this name and writes another, and no flow shows the one reaches the other",
    "target-not-mapped": "the target is in a unit that was never built",
    "example-config": "taken from an example configuration",
    "prompt-mention": "a mention in a prompt",
    "dynamic-import": "a dynamic import",
    "partial-key": "only part of the key matches",
    "unknown-key": "the key is not known",
    "field-truncated": "the field path was truncated",
}
GROUP_TITLE = {
    "other-possible-callees": "Other possible callees of one resolved call site",
    "runtime-built-access": "Runtime-built accesses",
}
PORT_ORIGIN = {"explicit": "stated explicitly", "env-default": "from an environment default", "compose": "from Compose"}
LAUNCH_ORDER = ("argv0", "service", "protocol", "port", "envVar", "mountPath")
#: The flow notice (answer spec2 §5.1): one fixed template for both columns, ``{langs}`` the notice's languages. It says
#: the list may be partial (never that nothing was listed) and what the walk followed; it carries no figure and no digit.
FLOW_NOTICE_TEXT = (
    "Flow-dependent effects in {langs} may be missing from this list. "
    "In {langs} the walk did not follow data, return-value, argument or control-flow edges; "
    "it followed call, link and wiring edges. "
    "An item's absence here is not evidence that no such effect exists."
)
#: The unreadable-query notice (P3 A5, ``-p3.md`` §3.1): an answer that lists a ``runtime-built-access`` group says what its members are and that the walk stops at a second unreadable query.
UNREADABLE_NOTICE_TEXT = (
    "Some queries could not be read, so which data they touch is not known; they are listed as possible. "
    "A chain that passes through two unreadable queries is not followed."
)
#: The unmeasured-tests notice (D-9 U3): the numbers are in the "Runtime data" lines of each merged run, not here.
UNMEASURED_NOTICE_TEXT = (
    "Some tests run code that coverage cannot measure, so a function shown as untested may be exercised there; "
    "the runtime data section may say how many tests are affected."
)
#: the same notice when some merged run counts state-coupled tests (D-9 Q-D): one union sentence, never both
UNMEASURED_STATE_NOTICE_TEXT = (
    "Some tests run code that coverage cannot measure, or judge code without running it (they read what other tests recorded, or the source text), "
    "so a function shown as untested may be exercised or judged there; the runtime data section may say how many tests are affected."
)
STATE_TEXT = ("{k} tests judge code by reading what other tests recorded or the source text, rather than by running it: "
              "a function only they judge shows as untested for them.")
PROCESS_TEXT = ("{n} of {m} tests that started a process started one coverage could not measure (a shell script, another interpreter, a killed process): "
                "a function they exercise only there shows as untested.")
PROCESS_UNKNOWN_TEXT = "Whether tests start processes is unknown for this run (it predates the record): an untested function may be exercised out of process."
FIXTURE_TEXT = ("{k} tests use a package- or session-scoped fixture whose setup coverage cannot attribute to them: "
                "a function only that setup runs shows as untested for them.")
#: Words the notice never uses (spec2 §5.1), matched case-insensitively as whole words; ``incomplete`` and ``unsafe`` pass.
FLOW_NOTICE_BANNED = re.compile(
    r"\b(?:safe|complete|exhaustive|full|guarantee|guaranteed|no impact|all impacts|none|nothing)\b", re.IGNORECASE)
DIRECTION_TITLE = {"impact": "What is affected by", "depends-on": "What depends on the answer to"}
#: the opening sentence of a test use case's answer (P3 C5b), in place of the direction's
USE_CASE_TITLE = {"tests-for-change": "Tests that exercise", "test-map": "Test map of the code impacted by", "review": "Review of the change touching"}
EVIDENCE_TEXT = {"static": "reached statically", "runtime": "ran in a coverage run", "both": "reached statically and ran in a coverage run"}
DISAGREEMENT_TEXT = {"static-only": "reached statically, never executed by any test in the coverage run", "runtime-only": "executed by a test, not reached statically"}


def data(text: str, field_kind: str | None = None) -> str:
    """A data field's value as LLM-safe text: masked when it is an F-4 field (``field_kind``), then fenced (F-3)."""
    return fence_data(mask_identifier(field_kind, text) if field_kind else text)


def contract_kind(kind: str) -> str | None:
    return kind if kind in _CONTRACT_F4 else None


def reason_text(code: str) -> str:
    """``code`` with its gloss when it has one (``flow-unavailable:<lang>`` is glossed by its language)."""
    gloss = REASON_GLOSS.get(code)
    if gloss is None and code.startswith("flow-unavailable:"):
        gloss = f"no data-flow facts for {code.partition(':')[2]} in this unit, so the reach is by call only"
    return f"{code} ({gloss})" if gloss else code


def units_of(doc: dict) -> dict[str, dict]:
    return {u["unitId"]: u for u in doc["staleness"]["units"]}


def unit_label(units: dict[str, dict], unit_id: str) -> str:
    """The component label of a unit: its ``rootPath``, fenced."""
    unit = units.get(unit_id)
    return data(unit["rootPath"]) if unit else f"unit {unit_id}"


def all_items(doc: dict) -> Iterator[dict]:
    yield from doc["items"]
    for group in doc["groups"]:
        yield from group["members"]


def has_data_hop(item: dict) -> bool:
    """FR-10/§5.1: read off the chain, never off the stored ``viaData`` flag."""
    return any(h.get("edgeType") == "DATA" for h in item["chain"])


def component_groups(doc: dict, items: list[dict]) -> list[tuple[str, list[tuple[str, list[tuple[int, list[tuple[str, list[dict]]]]]]]]]:
    """``items`` grouped repository, component (unit), distance, then ``confirmed`` before ``possible`` (§6's ``items`` rule).

    Returns ``[(repoId, [(unitId, [(distance, [(status, [item, ...]), ...]), ...]), ...]), ...]``; ties keep document order.
    """
    units = units_of(doc)

    def key(pair):
        ix, it = pair
        return (it["repoId"], units.get(it["unitId"], {}).get("rootPath", ""), it["unitId"], it["distance"],
                _STATUS_RANK[it["status"]], ix)

    out: list = []
    for _, it in sorted(enumerate(items), key=key):
        repo, unit, dist, status = it["repoId"], it["unitId"], it["distance"], it["status"]
        if not out or out[-1][0] != repo:
            out.append((repo, []))
        comps = out[-1][1]
        if not comps or comps[-1][0] != unit:
            comps.append((unit, []))
        dists = comps[-1][1]
        if not dists or dists[-1][0] != dist:
            dists.append((dist, []))
        stats = dists[-1][1]
        if not stats or stats[-1][0] != status:
            stats.append((status, []))
        stats[-1][1].append(it)
    return out


# --- sentences ----------------------------------------------------------------------------------

def anchor_text(a: dict) -> str:
    if a["type"] == "symbol":
        text = f"{data(a['qname'])} in {data(a['path'])}"
        return text + (f", signature {data(a['signature'])}" if "signature" in a else "")
    if a["type"] == "contract":
        return f"{a['kind']} contract {data(a['keyNorm'], contract_kind(a['kind']))}"
    return f"configuration key {data(a['keyPath'], 'keyPath')} in {data(a['path'])}"


def request_text(req: dict) -> str:
    anchors = "; ".join(anchor_text(a) for a in req["anchors"])
    scope = req.get("scope")
    where = ""
    if scope and "repoIds" in scope:
        where = " Scope: repositories " + ", ".join(scope["repoIds"]) + "."
    elif scope:
        where = " Scope: paths " + ", ".join(data(p) for p in scope["paths"]) + "."
    return f"{USE_CASE_TITLE.get(req['useCase']) or DIRECTION_TITLE[req['direction']]}: {anchors}.{where}"


def interpretation_lines(doc: dict) -> list[str]:
    """The question as the engine understood it (FR-19), one line per fact."""
    interp = doc["interpretation"]
    lines: list[str] = []
    if interp["status"] == "resolved":
        lines.append(request_text(interp["request"]))
    elif interp["status"] == "ambiguous":
        lines.append(f"The question has several readings ({interp['ambiguityKind']}); none was chosen, so nothing was analysed.")
        for i, opt in enumerate(interp["options"]):
            rank = f" (rank {opt['rank']})" if "rank" in opt else ""
            lines.append(f"Reading {i + 1}{rank}: {request_text(opt)}")
    else:
        lines.append("The question named files that could not be used, so nothing was analysed.")
    for lk in interp.get("lookups", []):
        if lk["state"] == "skipped-file":
            lines.append(f"Not mapped: {data(lk['path'])} in repository {lk['repoId']} ({lk['reason']}).")
        else:
            lines.append(f"Not found: {data(lk['path'])} in repository {lk['repoId']}.")
    prov = interp.get("provenance")
    if prov:
        quant = f", quantization {data(prov['quantization'])}" if "quantization" in prov else ""
        cache = "interpretation cache bypassed" if prov.get("cacheBypass") else (
            "interpretation from the cache" if prov["cacheHit"] else "interpretation not cached")
        lines.append(f"Interpreted by model {data(prov['modelFingerprint'])} ({prov['endpoint']}{quant}); {cache}.")
    return lines


def staleness_lines(doc: dict) -> list[str]:
    lines = []
    for u in doc["staleness"]["units"]:
        head = f"{data(u['rootPath'])} ({u['lang']}, repository {u['repoId']})"
        if u["buildStatus"] == "fresh":
            lines.append(f"{head}: fresh, built {u['builtAt']} from commit {u['builtCommit'][:12]}.")
        elif u["buildStatus"] == "stale-kept":
            lines.append(f"{head}: stale, the build failed at {u['failedAt']} ({data(u['reason'])}); "
                         f"the view kept is from {u['builtAt']}, commit {u['builtCommit'][:12]}.")
        else:
            lines.append(f"{head}: not mapped, never built ({data(u['reason'])}).")
    return lines


def reach_note(doc: dict) -> str | None:
    """``depthBound.unexplored > 0``, read from the two fields (spec2 §4.2)."""
    db = doc["depthBound"]
    if db["unexplored"] > 0:
        return f"Reach stopped at distance {db['bound']} with {db['unexplored']} unexplored edges."
    return None


def flow_notice_lines(doc: dict) -> list[str]:
    """The flow notice as plain lines, one per ``notices`` entry, or ``[]`` for a document without ``notices`` (§5.1).

    Deterministic text filled only with the minted ``langs``; the renderers place it directly after ``counts_line`` and
    the plain-language summary (P1-26) is followed by exactly these lines, never by a model's restatement.
    """
    return [_notice_line(n, doc) for n in doc.get("notices", [])]


def _notice_line(n: dict, doc: dict) -> str:
    """The line of one notice; the unmeasured-tests notice reads ``doc`` for the union sentence (a notice carries no data of its own)."""
    if n["code"] == answer.UNMEASURED_TESTS_NOTICE and any(answer.run_states_state_coupled(r) for r in answer.test_runs(doc)):
        return UNMEASURED_STATE_NOTICE_TEXT
    try:
        return NOTICE_LINES[n["code"]](n)
    except KeyError:
        raise ValueError(f"no rendering for the notice code {n['code']!r}") from None


#: one line per ``Notice.code`` (the schema's enum, ``answer``'s constants and these keys are one set); a code with no entry raises, it never falls through to another code's text.
#: ``replace``, not ``format``: a name is substituted as plain text and never read as a format field.
NOTICE_LINES: dict[str, Callable[[dict], str]] = {
    answer.FLOW_NOTICE: lambda n: FLOW_NOTICE_TEXT.replace("{langs}", _lang_list(n["langs"])),
    answer.UNREADABLE_NOTICE: lambda n: UNREADABLE_NOTICE_TEXT,
    answer.UNMEASURED_TESTS_NOTICE: lambda n: UNMEASURED_NOTICE_TEXT,
}


def _lang_list(langs: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``: the notice's languages as a readable list."""
    return langs[0] if len(langs) == 1 else f"{', '.join(langs[:-1])} and {langs[-1]}"


def counts_line(items: list[dict], groups: list[dict]) -> str:
    conf = sum(1 for i in items if i["status"] == "confirmed")
    line = f"{len(items)} items listed ({conf} confirmed, {len(items) - conf} possible)"
    if groups:
        line += f"; {len(groups)} folded groups with {sum(len(g['members']) for g in groups)} members, all listed below"
    return line + "."


def subject_text(item: dict, units: dict[str, dict]) -> str:
    s = item["subject"]
    if s["type"] == "symbol":
        lines = f"line {s['lineStart']}" if s["lineStart"] == s["lineEnd"] else f"lines {s['lineStart']}-{s['lineEnd']}"
        sig = f", signature {data(s['signature'])}" if "signature" in s else ""
        return f"{data(s['qname'])} in {data(s['path'])} {lines}{sig}"
    if s["type"] == "config":
        return f"configuration key {data(s['keyPath'], 'keyPath')} in {data(s['path'])} line {s['line']}"
    return f"never-built unit {unit_label(units, s['unitId'])}"


def status_text(item: dict) -> str:
    if item["status"] == "possible":
        return f"possible, {reason_text(item['reason'])}"
    return "confirmed"


def distance_text(item: dict) -> str:
    return f"distance {item['distance']} ({item['directness']})"


def launch_text(launch: dict) -> str:
    """Every field the launch fact carries, in a fixed order; an absent field says nothing (§7.1)."""
    parts = []
    for f in LAUNCH_ORDER:
        if f not in launch:
            continue
        v = launch[f]
        kind = f if f in ("mountPath", "service", "envVar") else None
        parts.append(f"{f} {v}" if f == "port" else f"{f} {data(v, kind)}")
    return f"launch {launch['launchKind']}" + (": " + ", ".join(parts) if parts else "")


def _where(h: dict) -> str:
    return f" in {data(h['path'])} line {h['line']}" if "path" in h else ""


def hop_text(h: dict, units: dict[str, dict]) -> str:
    """One hop on one line: what it is, where (file and line), how the walk arrived, and any caveat."""
    k = h["kind"]
    if k == "Symbol":
        what = f"function {data(h['qname'])}"
    elif k == "CallSite":
        what = f"call to {data(h['calleeName'])}"
    elif k == "ContractPoint":
        what = f"{h['contractKind']} contract {data(h['keyNorm'], contract_kind(h['contractKind']))}"
    elif k == "Cond":
        what = "condition" + (f" {data(h['code'])}" if "code" in h else "")
    elif k == "ConfigEntry":
        what = f"configuration key {data(h['keyPath'], 'keyPath')}"
    elif k == "Unit":
        what = f"never-built unit {unit_label(units, h['id'])}"
    elif k == "Link":
        what = "link"
    else:
        what = "parameter" if k == "Param" else "return value"
    if "accessPath" in h and k in ("Param", "Ret", "CallSite"):
        what += f", path {data(h['accessPath'])}"
    out = what + _where(h)
    if "edgeType" in h:
        out += f"; reached by {h['edgeType']} {h['dir']}"
        if h["edgeType"] == "DATA":
            out += " (path-matched data flow)" if h["state"] == "path" else " (data flow)"
        if h.get("candidateCount", 0) >= 2:
            out += f", may call any of {h['candidateCount']}"
        if h.get("status") == "possible":
            out += f"; possible, {reason_text(h['reason'])}"
    return out


def lifted_text(e: dict) -> str:
    extra = []
    if "urlPath" in e:
        extra.append(f"url {data(e['urlPath'])}")
    if "verbPath" in e:
        extra.append(f"verb {data(e['verbPath'])}")
    tail = f" ({', '.join(extra)})" if extra else ""
    return f"LIFTED_VIA {e['ord']}: {e['kind']} {data(e['name'])}{_where(e)}{tail}"


def port_text(b: dict) -> str:
    if "port" not in b:
        return ""
    origin = b["portOrigin"]
    why = f"from the `{b['packId']}` pack's default" if origin == "pack-default" else PORT_ORIGIN[origin]
    return f"; matched port {b['port']}, {why}"


def bound_text(b: dict) -> str:
    """A ``BOUND_BY`` entry; the matched port is the edge's own evidence, never derived from ``launch``."""
    what = f"configuration key {data(b['keyPath'], 'keyPath')}" if "keyPath" in b else launch_text(b["launch"])
    return f"BOUND_BY {b['ord']}: {what}{_where(b)}{port_text(b)}"


def link_detail_lines(h: dict) -> list[str]:
    """A ``Link`` hop expands to its ``LIFTED_VIA`` then ``BOUND_BY`` entries (sorted here: ``(siteId, ord)`` and ``ord``, spec2 §3.2)."""
    lifted = sorted(h.get("lifted", []), key=lambda e: (e["siteId"], e["ord"]))
    bound = sorted(h.get("bound", []), key=lambda b: b["ord"])
    return [lifted_text(e) for e in lifted] + [bound_text(b) for b in bound]


def launch_lines(h: dict) -> list[str]:
    return [launch_text(h["launch"])] if h["kind"] == "ConfigEntry" and "launch" in h else []


def hop_lines(h: dict, units: dict[str, dict]) -> tuple[str, list[str]]:
    """``(the hop's line, its detail lines)``."""
    return hop_text(h, units), link_detail_lines(h) if h["kind"] == "Link" else launch_lines(h)


# --- the test map (P3 C5b): the sections of a ``tests-for-change`` or ``test-map`` answer, shared by both renderers ----------------------------

def _where_symbol(e: dict) -> str:
    return f"{data(e['qname'])} in {data(e['path'])} line {e['lineStart']}"


def _test_line(t: dict) -> str:
    bits = [t["testKind"], EVIDENCE_TEXT[t["evidence"]], t["status"]] + ([f"distance {t['distance']}"] if "distance" in t else [])
    return f"{_where_symbol(t)} [{'; '.join(bits)}]"


def _score_text(sc: dict) -> str:
    return (f"score {sc['total']}: reach {sc['reach']}, security {sc['security']} (not analysed), recent change {sc['recentChange']}, complexity {sc['complexity']}")


def _untested_line(e: dict, caveat: str | None = None) -> str:
    reach = f"{e['reachEntryPoints']} entry points reach it" + (", one in another repository" if e["crossComponent"] else "")
    out = f"{_where_symbol(e)} [{_score_text(e['score'])}; {reach}"
    if e["tier"] == "reachability-uncertain":
        out += f"; reached only through possible links from {e['reachPossibleEntryPoints']} entry points, not scored"
    return out + (f"; {caveat}" if caveat else "") + "]"


def _tested_line(e: dict) -> str:
    bits = [e["coverageState"] + (f" ({e['staticStatus']})" if "staticStatus" in e else "")] + ([DISAGREEMENT_TEXT[e["disagreement"]]] if "disagreement" in e else [])
    return f"{_where_symbol(e)} [{'; '.join(bits)}]"


def _run_line(r: dict) -> str:
    where = f"repository {r['repoId']}, commit {r['commit'][:12]}, {data(r['tool'])}, collected {r['collectedAt']}"
    if r["status"] == "merged":
        return f"merged: {where}"
    return f"stale, listed and not merged: {where}; the build is at {r['builtCommit'][:12]}" if "builtCommit" in r else f"stale, listed and not merged: {where}"


def _unmeasured_tests_lines(r: dict) -> list[str]:
    """D-9 U3 (plan 2.4), the lines of one merged run: the process line says "N of M" above 0, "unknown" when a process count is absent and nothing at 0; the fixture line prints above 0 only."""
    lines = []
    unmeasured = answer.process_unmeasured(r)
    if unmeasured is None:
        lines.append(PROCESS_UNKNOWN_TEXT)
    elif unmeasured > 0:
        lines.append(PROCESS_TEXT.replace("{n}", str(unmeasured)).replace("{m}", str(r["processTests"])))
    if r.get("unattributedFixtureTests", 0) > 0:
        lines.append(FIXTURE_TEXT.replace("{k}", str(r["unattributedFixtureTests"])))
    if r.get("stateCoupledTests", 0) > 0:
        lines.append(STATE_TEXT.replace("{k}", str(r["stateCoupledTests"])))
    return lines


def _runtime_lines(doc: dict, tm: dict) -> list[str]:
    """What the merged runs measured, and how many listed functions lie outside it: a test-map's listed code, or a tests-for-change's anchors."""
    lines = []
    for r in sorted((r for r in tm["runs"] if r["status"] == "merged"), key=lambda r: (r["repoId"], r["runId"])):
        if "measuredRoots" in r:
            lines.append(f"Runtime data measured under {', '.join(data(x) for x in r['measuredRoots'])} in repository {r['repoId']}.")
        else:
            lines.append(f"The measured roots of repository {r['repoId']} are unknown (the run predates them): only a function a test ran has runtime data.")
        lines += _unmeasured_tests_lines(r)
    if tm["code"]:
        outside, total = sum(1 for e in tm["code"] if not e["runtimeData"]), len(tm["code"])
    else:
        outside, total = len(tm.get("unmeasuredAnchors", ())), len(doc["interpretation"]["request"]["anchors"])
    if outside:
        lines.append(f"{outside} of {total} listed functions lie outside what was measured and no test ran them: static reach only.")
    return lines


def test_map_counts_line(doc: dict) -> str:
    return _tm_counts_line(doc["testMap"], doc["interpretation"]["request"]["useCase"] == "test-map")


def _tm_counts_line(tm: dict, classified: bool) -> str:
    conf = sum(1 for t in tm["tests"] if t["status"] == "confirmed")
    line = f"{len(tm['tests'])} tests listed ({conf} confirmed, {len(tm['tests']) - conf} possible)"
    if classified:
        untested = sum(1 for e in tm["code"] if e["coverageState"] == "neither")
        line += f"; {len(tm['code'])} functions classified, {untested} untested"
        if "codeNotClassified" in tm:
            line += f", {tm['codeNotClassified']} more impacted functions not classified (the limit is {config.TEST_MAP_CODE_MAX})"
    return line + "."


def test_map_sections(doc: dict) -> list[tuple[str, list[str]]]:
    """``[(title, lines)]`` of a test answer, in a fixed order: tests, untested code (scored, then the uncertain tier), code a test reaches, coverage runs, runtime data."""
    return _tm_sections(doc, doc["testMap"], doc["interpretation"]["request"]["useCase"] == "test-map")


def _tm_sections(doc: dict, tm: dict, classified: bool, prefix: str = "", caveat: Callable[[dict], str | None] | None = None) -> list[tuple[str, list[str]]]:
    """The sections of a test map object (a test answer's ``testMap``, a review's ``testImpact``); ``classified`` adds the code sections, ``caveat`` is a line's ``; <note>`` for an untested entry."""
    note = caveat or (lambda e: None)
    test_lines = [_test_line(t) for t in tm["tests"]] or ["No test reaches the anchors."]
    if "possibleTestsNotListed" in tm:
        line = f"{tm['possibleTestsNotListed']} further possible tests not listed (nearest at distance {tm['nearestUnlistedDistance']})"
        if "possibleTestsTotal" in tm:                                    # a window request only: the default bytes carry no hint
            asked = doc["interpretation"]["request"]["possibleTestsWindow"]
            line += f"; ask with possibleTestsWindow {{offset: {asked['offset'] + asked['limit']}, limit: n}} to list them"
        test_lines.append(line + ".")
    out: list[tuple[str, list[str]]] = [(f"{prefix}Tests ({len(tm['tests'])})", test_lines)]
    if classified:
        neither = [e for e in tm["code"] if e["coverageState"] == "neither"]
        scored = [e for e in neither if e["tier"] == "scored"]
        uncertain = [e for e in neither if e["tier"] != "scored"]
        out.append((f"{prefix}Untested code, riskiest first ({len(scored)})", [f"{i}. {_untested_line(e, note(e))}" for i, e in enumerate(scored, 1)] or ["None."]))
        if uncertain:
            out.append((f"{prefix}Untested code, reachability uncertain ({len(uncertain)})", [_untested_line(e, note(e)) for e in uncertain]))
        tested = [e for e in tm["code"] if e["coverageState"] != "neither"]
        out.append((f"{prefix}Code a test reaches ({len(tested)})", [_tested_line(e) for e in tested] or ["None."]))
    out.append((f"{prefix}Coverage runs ({len(tm['runs'])})", [_run_line(r) for r in tm["runs"]] or ["None listed."]))
    if not any(r["status"] == "merged" for r in tm["runs"]):
        out.append((f"{prefix}Runtime data", ["Runtime data unavailable (needs per-test coverage): static reach only."]))
    else:
        out.append((f"{prefix}Runtime data", _runtime_lines(doc, tm)))
    return out


# --- the review (P3 D3b): the sections of a ``review`` answer's ``review`` object, shared by both renderers ----------------------------------------

#: what an untested entry says when no coverage run measured it, or the run of its repository is stale and was not merged: "untested" there is "not measured" (D-9, ``docs/test-reports/connected-code-graph-p3-c2-report.md``)
NOT_MEASURED_TEXT = "not measured: no merged coverage run measured it"
STALE_RUN_TEXT = "not measured: the coverage run of its repository is stale and was not merged"
DYNAMIC_ONLY_TEXT = "Only readers that build the key at run time are known, so these are possible, not confirmed."
SECURITY_NOT_ANALYSED_TEXT = "Security not analysed: a review does not look for security flaws."
STILL_WIRED_TEXT = {True: "entry still present in the head", False: "entry no longer in the head"}


def _consumer_line(c: dict) -> str:
    why = f", {reason_text(c['reason'])}" if "reason" in c else ""
    return f"{data(c['path'])} line {c['line']}, call to {data(c['calleeName'])} ({c['access']}; {c['status']}{why})"


def _broken_lines(b: dict) -> list[str]:
    """One line per consumer of the removed point."""
    return [f"{b['kind']} contract {data(b['key'], contract_kind(b['kind']))} removed, still used by {_consumer_line(c)}" for c in b["consumers"]]


def _wiring_line(r: dict) -> str:
    e = r["entry"]
    return (f"{r['kind']} contract {data(r['key'], contract_kind(r['kind']))} <- configuration key {data(e['keyPath'], 'keyPath')} in {data(e['path'])} line {e['line']}; "
            f"via {r['via']}; {STILL_WIRED_TEXT[r['stillWired']]}; {r['status']}, {reason_text(r['reason'])}" + ("; dynamic access only" if r["dynamicOnly"] else ""))


def review_counts_line(doc: dict) -> str:
    rv = doc["review"]
    direct = sum(1 for b in rv["brokenContracts"] if not b["dynamicOnly"])
    return (f"{direct} broken contract{"" if direct == 1 else "s"} and {len(rv['brokenContracts']) - direct} reached only by dynamic access; {len(rv['configWiring'])} wiring rows; "
            f"{_tm_counts_line(rv['testImpact'], True)[:-1]}; {rv['existingCount']} existing untested functions.")


def review_sections(doc: dict) -> list[tuple[str, list[str]]]:
    """``[(title, lines)]`` of a review's section: the broken contracts (direct, then the ``dynamicOnly`` group apart), the test impact (the test map's sections, each untested entry that no merged run measured
    carrying the not-measured note), the configuration wiring, the existing untested code (listed only when asked; its count always), and the security line."""
    rv = doc["review"]
    brokens = rv["brokenContracts"]
    direct, dynamic = [b for b in brokens if not b["dynamicOnly"]], [b for b in brokens if b["dynamicOnly"]]
    out: list[tuple[str, list[str]]] = [(f"Broken contracts ({len(direct)})", [x for b in direct for x in _broken_lines(b)] or ["None."])]
    if dynamic:
        out.append((f"Broken contracts reached only by dynamic access ({len(dynamic)})", [DYNAMIC_ONLY_TEXT] + [x for b in dynamic for x in _broken_lines(b)]))
    tm = rv["testImpact"]
    stale = {r["repoId"] for r in tm["runs"] if r["status"] == "stale"}

    def caveat(e: dict) -> str | None:
        if e["runtimeData"]:
            return None                                                     # a merged run measured it: untested is the finding, whatever else its repository lists
        return STALE_RUN_TEXT if e["repoId"] in stale else NOT_MEASURED_TEXT

    out += _tm_sections(doc, tm, True, "Test impact: ", caveat)
    out.append((f"Configuration wiring ({len(rv['configWiring'])})", [_wiring_line(r) for r in rv["configWiring"]] or ["None."]))
    if "existing" in rv:
        code = rv["existing"]["code"]
        out.append((f"Existing untested code ({rv['existingCount']})", [_untested_line(e, caveat(e)) for e in code] or ["None."]))
    else:
        out.append(("Existing untested code", [f"{rv['existingCount']} existing untested functions not shown (ask with showExisting to list them)."]))
    out.append(("Security", [SECURITY_NOT_ANALYSED_TEXT]))                      # the schema holds ``securityNotAnalysed`` true: security is out of P3
    return out
