"""``run_packs``: evaluate declarative rule packs over unit bundles (plan P1-16; rule-pack spec §1).

No pack-specific Python lives here: every behaviour is read from ``cpg/packs/<name>/pack.yaml`` (loaded by
:func:`ccg.rulepack.load_pack`); a branch on a pack's id or framework is a defect. The runtime's output is a pure function of
the bundles and the packs (spec §1.8): iteration is in record-id order, duplicates collapse on
``(edge, anchor, kind, key, site)`` with a ``confirmed`` copy winning, and every item is sorted by its identifying fields.
"""
from __future__ import annotations

import itertools
import json
import re
from typing import NamedTuple

from ccg import embedded
from ccg.packrt.extract import Corpus, Ctx, arg_paths, eval_expr, slot_mode
from ccg.packrt.httpkey import UNKNOWN, has_unresolved, is_wholly_unresolved, names_no_literal_segment, normalize_key_parts
from ccg.packrt.launch import launch_facts
from ccg.packrt.lift import NAME_MATCH, lift_text, run_lifting
from ccg.packrt.match import Hit, UnsupportedSubject, clause_hit, scope_ok, text_hit
from ccg.packrt.mount import MountIndex

_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_EDGES = {"provides": "PROVIDES", "consumes": "CONSUMES", "reads": "READS", "writes": "WRITES"}
_ACCESS = ("READS", "WRITES", "DEFINES")       # the data edges: an unreadable argument of one is a keyless fact, never a drop
_ENV = "env-name"                              # the `embedded` language whose text is an environment variable's name, not a query
_ENV_KIND, _ENV_UNRESOLVED = "env_var", "env:unresolved"
_UNREAD_PATH = "unread"                       # an argument path with no value record: the text is unreadable (`unreadable` in `argAfter`)
ENV_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
_STRENGTH = {"confirmed": 0, "possible": 1}
_TEST_RANK = {"unit": 0, "integration": 1, "e2e": 2}     # a symbol several rules call a test is the strongest of their kinds (e2e over integration over unit)


class PackFacts(NamedTuple):
    """Everything the packs say about the bundles. ``diagnostics`` lists what a rule dropped (spec §1.4: a diagnostic is not a
    registry code and reaches no graph element). ``accesses`` are the data facts (``READS``/``WRITES``/``DEFINES``); a ``None`` key
    is one whose name cannot be read. ``tests`` are the symbols a ``test`` emission names, one per symbol, each with its ``kind``."""
    providers: list[dict]
    consumers: list[dict]
    mounts: list[dict]
    lifted: list[dict]
    launch_facts: list[dict]
    marks: list[dict]
    diagnostics: list[dict]
    accesses: list[dict] = ()
    tests: list[dict] = ()


def _parse_env_name(text: str):
    """What an argument's text names when it is an environment variable's name; unreadable when it is not one whole name."""
    return ((_ENV_KIND, f"env:{text}", embedded.READS),) if ENV_NAME.fullmatch(text) else embedded.UNPARSED


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True)


class _Run:
    def __init__(self, bundles: list[list[dict]], packs: list[dict]):
        self.corpus = Corpus(bundles)
        self.packs = sorted(packs, key=lambda p: p["id"])
        self.edges: dict[tuple, dict] = {}
        self.mounts: list[dict] = []
        self.lifted: list[dict] = []
        self.launch: list[dict] = []
        self.marks: list[dict] = []
        self.diagnostics: list[dict] = []
        self.tests: dict[str, dict] = {}

    # -- candidates ----------------------------------------------------------------------------
    def _candidates(self, rule: dict, liftings: dict[str, list[dict]]):
        """``(record, hit, lifted item)`` for each clause of the rule's ``match``, in record-id order."""
        c = self.corpus
        match = rule["match"]
        for clause in match["anyOf"] if "anyOf" in match else [match]:
            ((subject, body),) = clause.items()
            if subject == "decorator":
                for d in sorted(c.decorators, key=lambda d: d["id"]):
                    if hit := clause_hit("decorator", body, d, c):
                        yield d, hit, None
            elif subject == "callsite":
                for cid in sorted(c.callsites):
                    if hit := clause_hit("callsite", body, c.callsites[cid], c):
                        yield c.callsites[cid], hit, None
            elif subject == "symbol":
                for sid in sorted(c.symbols):
                    if hit := clause_hit("symbol", body, c.symbols[sid], c):
                        yield c.symbols[sid], hit, None
            elif subject == "lifted":
                for item in liftings[body["lifting"]]:
                    if item["resolved"] and item["leaf"]:
                        site = c.callsites[item["siteId"]]
                        yield site, Hit(site["calleeName"]), item
            else:
                raise UnsupportedSubject(f"match subject {subject!r} is not evaluated by the P1-16 runtime")

    # -- one pack ------------------------------------------------------------------------------
    def run_pack(self, pack: dict) -> None:
        c = self.corpus
        self._refuse_what_is_not_evaluated(pack)
        indexes = [MountIndex(c, pack["id"], d) for d in pack.get("mounts", ())]
        for ix in indexes:
            self.mounts += ix.facts()
        liftings = {}
        for lf in pack.get("liftings", ()):
            liftings[lf["id"]] = run_lifting(c, pack["id"], lf)
            self.lifted += liftings[lf["id"]]
        for rule in pack.get("rules", ()):
            for rec, hit, item in self._candidates(rule, liftings):
                if scope_ok(rule.get("scope"), c.file_id_of(rec), c):
                    self._apply(pack, rule, rec, hit, item, indexes[0] if indexes else None)
        self._embedded(pack)
        if "launch" in pack:
            self.launch += launch_facts(c, pack)

    @staticmethod
    def _refuse_what_is_not_evaluated(pack: dict) -> None:
        """Refuse, never read as empty or as the first of several: no shipped pack needs these (spec §1.6 ``mounts``)."""
        mounts = pack.get("mounts", ())
        if len(mounts) > 1:
            raise UnsupportedSubject(f"pack {pack['id']!r} declares {len(mounts)} mounts; the P1-16 runtime composes one")
        for d in mounts:
            if d.get("kind", "call") != "call":
                raise UnsupportedSubject(f"mounts kind {d['kind']!r} is not evaluated by the P1-16 runtime")

    # -- embedded query text -------------------------------------------------------------------
    def _embedded(self, pack: dict) -> None:
        """Every site of the pack's ``embedded`` declarations. Declarations of one language and verb class are alternatives for where
        one site's text is: the arguments the site passes are read, and a site that passes none of them is read at the first."""
        c = self.corpus
        groups: dict[tuple, dict[str, list[str]]] = {}
        for decl in pack.get("embedded", ()):
            for cid in sorted(c.callsites):
                site = c.callsites[cid]
                if clause_hit("callsite", decl["call"], site, c) and scope_ok(decl.get("scope"), c.file_id_of(site), c):
                    for path, read_only in self._text_args(decl, cid):
                        groups.setdefault((decl["language"], read_only), {}).setdefault(cid, []).append(path)
        self._embedded_sites = frozenset(cid for sites in groups.values() for cid in sites)
        for (language, read_only), sites in groups.items():
            for cid, paths in sites.items():
                passed = [p for p in paths if (cid, p) in c.value_sets or any(True for _ in c.flows_into(cid, p))]
                for path in passed or paths[:1]:
                    self._query_site(pack, language, read_only, cid, path)

    def _text_args(self, decl: dict, cid: str):
        """``(argument path, is it read-only)`` for each place ``decl`` says the query text of call ``cid`` is."""
        after = decl.get("argAfter")
        if after is None:
            yield decl["arg"], bool(decl.get("readOnly"))
            return
        i, hit, first = 0, False, None
        while (values := self.corpus.value_sets.get((cid, f"a{i}"))) is not None:
            first = values if i == 0 else first
            if any("const" in v and text_hit(after["value"], str(v["const"])) for v in values):
                read_only = "readOnly" in after and all(
                    "const" in v and text_hit(after["readOnly"], str(v["const"])) for v in values)
                yield f"a{i + after['offset']}", read_only
                hit = True
            i += 1
        # the command word (the first argument) is no constant: absent (a starred call) or a name with no readable value
        if not hit and after.get("unreadable") and (first is None or any("const" not in v for v in first)):
            yield _UNREAD_PATH, False

    def _query_site(self, pack: dict, language: str, read_only: bool, cid: str, path: str) -> None:
        if language == _ENV:
            unresolved, parse = {(_ENV_KIND, _ENV_UNRESOLVED, embedded.READS)}, _parse_env_name
        else:
            unresolved = {(embedded.KIND, embedded.UNRESOLVED_KEY, a) for a in (embedded.READS, embedded.WRITES)}
            parse = lambda text: embedded.parse(text, language)

        def names(alternatives: list[str]) -> set[tuple]:
            out: set[tuple] = set()
            for text in alternatives:
                parsed = parse(text)
                out |= unresolved if parsed is embedded.UNPARSED else set(parsed)
            return out

        for leaf, found, lifted, weak in lift_text(self.corpus, cid, path, names, unresolved, self._embedded_sites):
            site = self.corpus.callsites[leaf]
            anchor = self.corpus.symbols[site["symbolId"]]
            base = self._item(pack, {"id": f"embedded-{language}"}, site, anchor)
            for kind, key, access in found:
                if key in (embedded.UNRESOLVED_KEY, _ENV_UNRESOLVED):        # read at run time: `ccg.embedded` imports this package
                    if read_only and access == embedded.WRITES:
                        continue
                    key, status, reason = None, "possible", "runtime-built"
                elif weak:
                    status, reason = "possible", "name-match" if weak == NAME_MATCH else "runtime-built"
                else:
                    status, reason = "confirmed", "lifted-role" if lifted else "key-match"
                self._collapse(base | {"edge": access.upper(), "kind": kind, "key": key, "status": status, "reason": reason,
                                       "evidence": {}})

    def _apply(self, pack, rule, rec, hit, item, mounts: MountIndex | None) -> None:
        c = self.corpus
        anchor = c.symbols[rec.get("targetId") or rec.get("symbolId") or rec["id"]]
        ctx = Ctx(c, rec, hit, anchor, None if item is None else {
            "url": [a for a in item["alternatives"] if not is_wholly_unresolved(a)], "verb": item["verbs"] or []})
        for emit in rule["emit"]:
            ((name, body),) = emit.items()
            if name == "mark":
                self.marks.append(self._item(pack, rule, rec, anchor) | {
                    "as": body["as"], "class": body["class"], "status": "confirmed", "reason": None})
            elif name == "test":
                self._test(self._item(pack, rule, rec, anchor), body["kind"])
            elif name in _EDGES:
                self._emit_edge(pack, rule, rec, anchor, ctx, item, mounts, _EDGES[name], body)
            else:
                raise UnsupportedSubject(f"emission {name!r} is not produced by the P1-16 runtime")

    def _test(self, item: dict, kind: str) -> None:
        old = self.tests.get(item["anchorId"])
        if old is None or _TEST_RANK[kind] > _TEST_RANK[old["kind"]]:
            self.tests[item["anchorId"]] = item | {"kind": kind}

    def _item(self, pack, rule, rec, anchor) -> dict:
        return {"packId": pack["id"], "ruleId": rule["id"], "anchorId": anchor["id"], "qname": anchor["qname"],
                "path": anchor["path"], "siteId": rec["id"], "line": rec.get("line", rec.get("lineStart"))}

    # -- one emission --------------------------------------------------------------------------
    def _emit_edge(self, pack, rule, rec, anchor, ctx, item, mounts, edge, body) -> None:
        kind, template = body["kind"], body["key"]
        names = _PLACEHOLDER.findall(template)
        slots = {n: eval_expr(rule["extract"][n], ctx) for n in names if n != "mount"}
        modes = {n: slot_mode(rule["extract"][n], self._default_mode(edge, kind)) for n in slots}
        if edge in _ACCESS:
            slots = {n: alts or [UNKNOWN] for n, alts in slots.items()}
        variants = mounts.variants(anchor) if "mount" in names and mounts else [None]   # an empty slot gives an empty product: no fact
        for variant in variants:
            mount_alts = mounts.mount_alternatives(variant) if variant else [""]
            for combo in itertools.product(mount_alts, *slots.values()):
                self._one(pack, rule, rec, anchor, item, mounts, edge, body, names, modes, variant, combo, slots)

    @staticmethod
    def _default_mode(edge: str, kind: str) -> str:
        if edge == "CONSUMES":
            return "partial"
        if edge in _ACCESS:
            return "runtime-built"
        return "config-derived" if kind == "topic" else "drop"

    def _one(self, pack, rule, rec, anchor, item, mounts, edge, body, names, modes, variant, combo, slots) -> None:
        kind = body["kind"]
        values = {"mount": combo[0], **dict(zip(slots, combo[1:]))}
        unresolved = [n for n in names if has_unresolved(values[n])]
        used_modes = {"drop" if n == "mount" else modes[n] for n in unresolved}
        base = self._item(pack, rule, rec, anchor)
        if "drop" in used_modes:
            self.diagnostics.append({k: base[k] for k in ("packId", "ruleId", "anchorId", "siteId", "line")}
                                    | {"reason": "unresolved-part"})
            return
        raw = _PLACEHOLDER.sub(lambda m: values[m.group(1)], body["key"])
        status, reason = "confirmed", ("lifted-role" if item else "key-match")
        key = raw
        if unresolved and (kind != "http" or "runtime-built" in used_modes):
            key, status, reason = None, "possible", self._keyless_reason(rule, rec, unresolved, modes)
        elif kind == "http":
            parts = normalize_key_parts(raw, "provider" if edge == "PROVIDES" else "consumer")
            key = parts.key
            if unresolved and (parts.unresolved_in_path or parts.origin_dropped):
                status, reason = "possible", "partial-key"
            # the CONSUMES guard is intent for a future partial provider slot; unreachable today (a provider with an unresolved piece is dropped above)
            if edge == "CONSUMES" and names_no_literal_segment(key):     # P1-55: no literal segment names nothing: unknown as a whole
                key, status, reason = None, "possible", "runtime-built"
        if item and item["status"] != "confirmed" and status == "confirmed":
            status, reason = item["status"], item["reason"]
        evidence: dict = {}
        if variant is not None:
            if mounts is not None:
                status, reason = self._weaker((status, reason), mounts.status(variant))
            evidence["mounts"] = [mounts.evidence(variant)]
        if item:
            evidence["hops"] = item["hops"]
            if item["weakenedBy"]:
                evidence["weakenedBy"] = item["weakenedBy"]
            if item.get("opaqueSlot"):
                evidence["opaqueSlot"] = item["opaqueSlot"]
        if "status" in body or "reason" in body:
            status, reason = body.get("status", status), body.get("reason", reason)
        fact = base | {"edge": edge, "kind": kind, "key": key, "keyForm": body.get("keyForm", "literal"),
                       "status": status, "reason": reason, "evidence": evidence}
        if edge == "PROVIDES" and rec["type"] == "decorator":
            fact["decorator"] = rec["name"]
        self._collapse(fact)

    def _keyless_reason(self, rule, rec, unresolved, modes) -> str:
        """``config-derived`` when a ``config-derived`` slot's unresolved argument has a ``fieldAccess`` read on this site
        (spec §1.4), else ``runtime-built``."""
        for n in unresolved:
            if modes[n] == "config-derived" and any((rec["id"], p) in self.corpus.field_reads
                                                    for p in arg_paths(rule["extract"][n])):
                return "config-derived"
        return "runtime-built"

    @staticmethod
    def _weaker(a: tuple[str, str], b: tuple[str, str]) -> tuple[str, str]:
        return b if _STRENGTH[b[0]] > _STRENGTH[a[0]] else a

    def _collapse(self, fact: dict) -> None:
        """Duplicates collapse on ``(edge, anchor, kind, key, site)``; a ``confirmed`` copy wins; mount variants merge."""
        k = (fact["edge"], fact["anchorId"], fact["kind"], fact["key"], fact["siteId"])
        old = self.edges.get(k)
        if old is None:
            self.edges[k] = fact
            return
        merged = old if _STRENGTH[old["status"]] <= _STRENGTH[fact["status"]] else fact
        other = fact if merged is old else old
        mounts = merged["evidence"].get("mounts", []) + [m for m in other["evidence"].get("mounts", []) if m not in merged["evidence"].get("mounts", [])]
        merged["evidence"] = merged["evidence"] | ({"mounts": mounts} if mounts else {})
        self.edges[k] = merged

    # -- result --------------------------------------------------------------------------------
    def result(self) -> PackFacts:
        for f in self.edges.values():
            if "mounts" in f["evidence"]:
                f["evidence"]["mounts"].sort(key=_canon)
        order = lambda f: (f["kind"], f["key"] or "", f["anchorId"], f["siteId"])
        edges = sorted(self.edges.values(), key=order)
        return PackFacts(
            providers=[f for f in edges if f["edge"] == "PROVIDES"],
            consumers=[f for f in edges if f["edge"] == "CONSUMES"],
            mounts=sorted(self.mounts, key=lambda m: (m["packId"], m["siteId"])),
            lifted=sorted(self.lifted, key=lambda l: (l["packId"], l["lifting"], l["siteId"], l["urlPath"])),
            launch_facts=sorted(self.launch, key=_canon),
            marks=sorted(self.marks, key=_canon),
            diagnostics=sorted(self.diagnostics, key=_canon),
            tests=sorted(self.tests.values(), key=lambda t: (t["anchorId"], t["packId"], t["ruleId"])),
            accesses=sorted((f for f in edges if f["edge"] in _ACCESS), key=lambda f: (order(f), f["edge"])),
        )


def run_packs(bundles: list[list[dict]], packs: list[dict]) -> PackFacts:
    """Run ``packs`` (each as loaded by :func:`ccg.rulepack.load_pack`) over the unit ``bundles`` (lists of records)."""
    run = _Run(bundles, packs)
    for pack in run.packs:
        run.run_pack(pack)
    return run.result()
