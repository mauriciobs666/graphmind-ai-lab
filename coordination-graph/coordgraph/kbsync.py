"""KB mirror freshness: the REST writes, the read-only observation, the per-section engine (plan 3.5).

A KB file is mirrored into `ws:agent-team` one document per `##` heading (mode `whole`) or per top-level
bullet (`<!-- kb-split: bullets -->`). The mapping (`:KbFile`/`:KbSection`, graph note 2.4) lives in the
mirror graph; documents live in falkor-chat. **Writes** go through falkor-chat's REST (`KbHttp`, stdlib
`urllib`, producer `kb-mirror`); **observation** (embed landed, current version, normalised hash) is a
read-only graph read of `$COORDGRAPH_KB_GRAPH` (`Observer`, note 6.4, coupling R10, pinned by the live
contract test). This module never imports `wilib` or `identity`.

Concurrency unit = the section. Every mapping change runs between a lease acquire and a release (a
compare-and-set in the mirror graph); every mapping write is fenced on the holder's token, and rules L1-L3
(note 6.4) protect falkor-chat's side effects: renew before every call, delete your own unrecorded POST,
delete old ids only under a freshly renewed lease. A lost lease means: stop, make no further falkor-chat
call for that section, report it *pending*.

Append before delete: a changed section POSTs its new documents, records them as `pending*`, waits (bounded
by the budget) for every new chunk to carry an embedding, then deletes the old ids and swaps. Over budget the
section stays `pending` (old claim still served and flagged by `kb-status`) and `finish` completes it.
Unchanged claims (same normalised text) are kept, not re-posted.

A searchable document is never posted over (the POST would retire it before the new copy embeds): a claim that
another section's mapping holds (renamed heading, moved claim) has its document *moved* to the new section, and a
pending submission's searchable documents are *held* (mapped) instead of cancelled. A section keeps a document
whose claim now belongs to another one until that one has taken it over: it is *waiting*.

Bounded retries: `retrySectionHash`/`retryMode` name the text last submitted without success, `retryCount` its
re-submissions. The next submission of that text is a retry (limit, backoff, per-run cap); any other text, or a
success, starts over.

Additions to note 2.4 (reported to its owner): `mode`, `needsResplit` on a section; `pendingClaimTitles`,
`pendingKeepHashes`, `pendingMode` while pending (the swap keeps unchanged old claims, so the pending set
is the *new* documents only).
"""
from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .config import LEASE_TTL_S
from .keys import KeyHygieneError, safe_key
from .parse.kb import _BULLET, Claim, KbDoc, Section, claim_hash, duplicate_claims
from .store import StoreError

PRODUCER = "kb-mirror"
_RETRY_FIELDS = ("retryCount", "lastRetryAt", "retrySectionHash", "retryMode")
TTL_MS = LEASE_TTL_S * 1000
FINISH_CAP_MS = 15 * 60 * 1000  # plan 3.5: per-section cap of the detached `kb-finish`
RETRY_MAX = 3  # re-submissions of one failed section text until an edit (or a success) resets the count
RETRY_BACKOFF_MS = 30 * 60 * 1000  # doubles per attempt (30 min, 60 min): longer than the 15 min `kb-finish` cap
RETRY_RUN_CAP = 4  # sections one run may re-submit: a saturated embedder is what failed them
RETRY_LIMIT = "retry limit reached"  # opens the hold reason of a text that is no longer retried
WAITS = "waits for "  # opens the detail of an outcome that another section has to unblock
POLL_S = 0.5
TITLE_LIMIT = 200  # falkor-chat's `ingest_document` title bound

# --- the mirror graph's statements (graph note 6.4, verbatim except the marked additions) -------------

ACQUIRE = """MERGE (ks:KbSection {key: $key})
ON CREATE SET ks.path = $path, ks.heading = $heading, ks.state = 'pending',
              ks.pendingSince = timestamp()
WITH ks
WHERE ks.leaseUntil IS NULL OR ks.leaseUntil < timestamp()
SET ks.leaseToken = $token, ks.leaseUntil = timestamp() + $ttlMs
RETURN ks.leaseToken AS token, ks.leaseUntil AS leaseUntil"""

RELEASE = """MATCH (ks:KbSection {key: $key})
WHERE ks.leaseToken = $token
SET ks.leaseToken = null, ks.leaseUntil = null
RETURN count(ks) AS released"""

RENEW = """MATCH (ks:KbSection {key: $key})
WHERE ks.leaseToken = $token
SET ks.leaseUntil = timestamp() + $ttlMs
RETURN count(ks) AS renewed"""

_FENCE = "MATCH (ks:KbSection {key: $key})\nWHERE ks.leaseToken = $token\n"
_CLEAR_PENDING = ("ks.pendingDocumentIds = null, ks.pendingClaimHashes = null, ks.pendingClaimTitles = null, "
                  "ks.pendingKeepHashes = null, ks.pendingMode = null, ks.pendingSectionHash = null")

# the pending marker, written before any POST; carries the renew (note 6.4 L1)
MARK = (_FENCE + "SET ks.state = 'pending', ks.pendingSince = timestamp(), ks.pendingSectionHash = $sectionHash, "
        "ks.pendingKeepHashes = $keep, ks.pendingMode = $mode, ks.leaseUntil = timestamp() + $ttlMs\n"
        "RETURN count(ks) AS n")
RECORD = (_FENCE + "SET ks.pendingDocumentIds = $ids, ks.pendingClaimHashes = $hashes, "
          "ks.pendingClaimTitles = $titles\nRETURN count(ks) AS n")
CANCEL = _FENCE + f"SET {_CLEAR_PENDING}\nRETURN count(ks) AS n"
# give up: the old ids stay mapped and served; the old `sectionHash` is kept, so `kb-status` flags it stale
GIVE_UP = (_FENCE + f"SET {_CLEAR_PENDING}, ks.state = 'synced', ks.pendingSince = null, "
           "ks.leaseToken = null, ks.leaseUntil = null\nRETURN count(ks) AS n")
SWAP = (_FENCE + "SET ks.documentIds = $ids, ks.claimHashes = $hashes, ks.claimTitles = $titles, "
        "ks.sectionHash = $sectionHash, ks.mode = $mode, ks.needsResplit = $needsResplit, ks.heading = $heading, "
        "ks.ord = $ord, ks.state = 'synced', ks.syncedAt = timestamp(), "
        f"{_CLEAR_PENDING}, ks.pendingSince = null, ks.leaseToken = null, ks.leaseUntil = null, "
        "ks.retryCount = null, ks.lastRetryAt = null, ks.retrySectionHash = null, ks.retryMode = null\n"
        "RETURN count(ks) AS n")
# the bound on retries: the text (hash and mode) being submitted and how many re-submissions it has had. Written
# before the first POST, so a crash, a lost lease and a `kb-finish` give-up are all counted; kept by GIVE_UP,
# cleared by SWAP, and all null to forget it
RETRY = (_FENCE + "SET ks.retryCount = $count, ks.lastRetryAt = $last, ks.retrySectionHash = $sectionHash, "
         "ks.retryMode = $mode\nRETURN count(ks) AS n")
# both clear `sectionHash`: the mapping is of no text until the next swap. HOLD keeps a cancelled submission's
# searchable documents; MOVE hands documents from one leased section to another, in one statement
_MAPPING = ("ks.documentIds = $ids, ks.claimHashes = $hashes, ks.claimTitles = $titles, ks.sectionHash = null, "
            "ks.state = 'synced', ks.pendingSince = null")
HOLD = _FENCE + f"SET {_MAPPING}, {_CLEAR_PENDING}\nRETURN count(ks) AS n"
MOVE = ("MATCH (ks:KbSection {key: $key}), (src:KbSection {key: $source})\n"
        "WHERE ks.leaseToken = $token AND src.leaseToken = $sourceToken\n"
        f"SET {_MAPPING}, src.documentIds = $srcIds, src.claimHashes = $srcHashes, src.claimTitles = $srcTitles, "
        "src.sectionHash = null, src.pendingDocumentIds = $srcPendingIds, src.pendingClaimHashes = "
        "$srcPendingHashes, src.pendingClaimTitles = $srcPendingTitles, src.pendingSectionHash = null, "
        "src.state = CASE WHEN $srcPendingIds IS NULL THEN 'synced' ELSE src.state END\n"
        "RETURN count(ks) AS n")
REMOVE = _FENCE + "DETACH DELETE ks\nRETURN count(ks) AS n"
READ_ONE = "MATCH (ks:KbSection {key: $key}) RETURN properties(ks) AS p, timestamp() AS now"
READ_ALL = "MATCH (ks:KbSection) RETURN properties(ks) AS p, timestamp() AS now"
READ_FILES = "MATCH (f:KbFile) RETURN f.path AS path, f.sha256 AS sha256, f.syncedAt AS syncedAt"
UPSERT_FILE = ("MERGE (f:KbFile {path: $path}) SET f.sha256 = $sha256, f.syncedAt = timestamp() "
               "WITH f MATCH (ks:KbSection {path: $path}) MERGE (f)-[:HAS_SECTION]->(ks) RETURN count(ks) AS n")

# --- the observation reads of falkor-chat's graph (note 6.4; the schema coupling of R10) ----------------

OBSERVE = """UNWIND $ids AS id
OPTIONAL MATCH (d:Document {documentId: id})
OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
RETURN id, d.textNormalizedHash AS hash, d.status AS status, d.currentVersion AS current,
       count(c) AS chunks, count(c.embedding) AS embedded"""
DESCRIBE = ("OPTIONAL MATCH (d:Document {documentId: $id}) OPTIONAL MATCH (d)-[:INGESTED_BY]->(a) "
            "RETURN d.textNormalizedHash AS hash, a.agentId AS producer")
BY_HASH = ("UNWIND $hashes AS h MATCH (d:Document {textNormalizedHash: h, currentVersion: true}) "
           "RETURN h AS hash, d.documentId AS id")
PRODUCED = ("MATCH (d:Document)-[:INGESTED_BY]->(a:Agent {agentId: $agent}) "
            "RETURN d.documentId AS id, d.textNormalizedHash AS hash, d.currentVersion AS current, d.title AS title")


class KbHttpError(RuntimeError):
    """A falkor-chat REST call that did not return a usable answer. `timed_out` means the client gave up
    while the server may still have committed (review P4-m1). `not_accepted` is set only when the server cannot
    have stored anything: it refused the connection, or answered 4xx (falkor-chat rejects before it writes). Every
    other error leaves the outcome unknown: falkor-chat commits a document before it answers."""

    def __init__(self, message: str, *, status: int | None = None, timed_out: bool = False,
                 not_accepted: bool = False):
        super().__init__(message)
        self.not_accepted = not_accepted
        self.status = status
        self.timed_out = timed_out


class LeaseLost(Exception):
    """A fenced write or renew matched no row: another actor holds the section now."""


class KbHttp:
    """falkor-chat's REST surface for the KB mirror: `POST /documents`, `DELETE /documents/{id}`, `GET /health`."""

    def __init__(self, base_url: str, timeout_s: float, producer: str = PRODUCER):
        self.base = base_url.rstrip("/")
        self.timeout = timeout_s
        self.producer = producer

    def _call(self, method: str, path: str, body: dict | None = None, ok404: bool = False) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and ok404:
                return {}
            try:
                detail = exc.read()[:200].decode("utf-8", "replace")
            except (OSError, http.client.HTTPException):  # the connection went away inside the error body
                detail = "(error body unreadable)"
            raise KbHttpError(f"{method} {path}: HTTP {exc.code} {detail}", status=exc.code,
                              not_accepted=400 <= exc.code < 500) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise KbHttpError(f"{method} {path}: client timeout after {self.timeout:g}s", timed_out=True) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise KbHttpError(f"{method} {path}: client timeout after {self.timeout:g}s", timed_out=True) from exc
            raise KbHttpError(f"{method} {path}: {exc.reason}",
                              not_accepted=isinstance(exc.reason, ConnectionRefusedError)) from exc
        except (OSError, http.client.HTTPException) as exc:  # dropped, or not an HTTP answer
            raise KbHttpError(f"{method} {path}: {type(exc).__name__}: {exc}") from exc
        try:
            return json.loads(raw or b"{}")
        except ValueError as exc:
            raise KbHttpError(f"{method} {path}: response is not JSON") from exc

    def health(self) -> None:
        self._call("GET", "/health")

    def post_document(self, title: str, text: str) -> dict:
        receipt = self._call("POST", "/documents", {"text": text, "title": title, "sourceFormat": "markdown",
                                                    "producedBy": self.producer})
        if not isinstance(receipt, dict) or not receipt.get("documentId"):
            raise KbHttpError(f"POST /documents: receipt without documentId: {receipt!r}")
        return receipt

    def delete_document(self, document_id: str) -> None:
        """Delete by id; a 404 counts as done (note 6.4)."""
        self._call("DELETE", f"/documents/{document_id}", ok404=True)


@dataclass(frozen=True)
class Obs:
    """What the observation read says about one document id."""

    id: str
    hash: str | None
    status: str | None
    current: bool | None
    chunks: int
    embedded: int

    @property
    def exists(self) -> bool:
        return self.status is not None

    @property
    def ready(self) -> bool:
        return self.exists and self.chunks > 0 and self.embedded == self.chunks

    @property
    def failed(self) -> bool:
        return self.status == "failed"


def submission_state(seen: list[Obs | None]) -> str:
    """Where the documents one submission posted stand: `failed`, `embedding`, `degraded` or `ready`.

    A fully embedded document is searchable whatever its `status` (extraction is enrichment), so `ready` is
    tested before `failed`: with every document embedded, a `failed` one only makes the submission `degraded`.
    A document that is `failed` and not fully embedded never gets there: falkor-chat's `POST /documents` runs a
    document's jobs one after the other, all embeds first, and a job reports its failure only after its own
    retries, so the missing embedding is a final failure and not one still on its way."""
    if any(o is None or not o.exists or (o.failed and not o.ready) for o in seen):
        return "failed"
    if not all(o.ready for o in seen):
        return "embedding"
    return "degraded" if any(o.failed for o in seen) else "ready"


def _degraded_note(ids: Iterable[str]) -> str:
    return f"extraction failed, still searchable: {', '.join(sorted(ids))}"


class Observer:
    """Read-only reads of falkor-chat's workspace graph (`graph` is a falkordb graph, used via `ro_query`)."""

    def __init__(self, graph):
        self.graph = graph

    def _rows(self, statement: str, params: dict) -> list:
        try:
            return self.graph.ro_query(statement, params).result_set
        except Exception as exc:  # noqa: BLE001 - an absent key, a schema change, a lost connection
            raise StoreError(f"KB graph read failed: {exc}") from exc

    def observe(self, ids: list[str]) -> dict[str, Obs]:
        if not ids:
            return {}
        return {r[0]: Obs(r[0], r[1], r[2], r[3], int(r[4] or 0), int(r[5] or 0))
                for r in self._rows(OBSERVE, {"ids": list(ids)})}

    def describe(self, document_id: str) -> tuple[str | None, str | None]:
        """`(textNormalizedHash, producing agent id)` of one document; `(None, None)` when it does not exist."""
        rows = self._rows(DESCRIBE, {"id": document_id})
        return (rows[0][0], rows[0][1]) if rows else (None, None)

    def current_by_hash(self, hashes: list[str]) -> dict[str, str]:
        """`{hash: documentId}` of current documents carrying one of `hashes`."""
        if not hashes:
            return {}
        return {r[0]: r[1] for r in self._rows(BY_HASH, {"hashes": list(hashes)})}

    def produced_by(self, agent: str) -> list[tuple[str, str | None, bool | None, str | None]]:
        return [tuple(r) for r in self._rows(PRODUCED, {"agent": agent})]


_MAPPED = ("documentIds", "claimHashes", "claimTitles")
_PENDING = ("pendingDocumentIds", "pendingClaimHashes", "pendingClaimTitles")


def _triples(row: dict, fields: tuple[str, str, str]) -> list[tuple[str, str, str]]:
    """`(id, claim hash, title)` of a row's mapped or pending documents."""
    ids, hashes, titles = (list(row.get(f) or []) for f in fields)
    return list(zip(ids, hashes, titles + [""] * (len(ids) - len(titles)), strict=False))


def _columns(triples: list[tuple[str, str, str]]) -> tuple[list[str], list[str], list[str]]:
    return [t[0] for t in triples], [t[1] for t in triples], [t[2] for t in triples]


# --- model --------------------------------------------------------------------------------------------

def claim_title(path: str, section: Section, claim: Claim) -> str:
    """Recorded title (agent-maintenance 5 step 5): the heading for a whole claim, `<family> - <lead>` for a
    split sibling; shortened to falkor-chat's bound by cutting the claim title, never the family slug."""
    if section.mode == "whole":
        return section.heading[:TITLE_LIMIT]
    family = path.rsplit("/", 1)[-1].removesuffix(".md")
    prefix = f"{family} — "
    return prefix + claim.title[: max(0, TITLE_LIMIT - len(prefix))]


def section_key(path: str, section: Section) -> str:
    return safe_key(path, section.heading_key)


def _live_keys(docs: Iterable[KbDoc]) -> set[str]:
    """Keys of every section that has one. A heading whose key is unsafe has none (its own sync fails, per
    section, `sync_section`); it must never abort the run that is only collecting facts."""
    keys: set[str] = set()
    for d in docs:
        for s in d.sections:
            try:
                keys.add(section_key(d.path, s))
            except KeyHygieneError:
                continue
    return keys


def _stripped_hash(claim: Claim) -> str | None:
    """The hash of a bullets claim without its list marker: how the claims stored before the marker
    became part of the text (the 17 of `falkordb-reference.md`) are hashed."""
    stripped = _BULLET.sub("", claim.text, count=1)
    return claim_hash(stripped) if stripped != claim.text else None


@dataclass(frozen=True)
class KbOutcome:
    path: str
    heading: str
    status: str  # synced | unchanged | degraded | pending | refused | failed | removed
    detail: str = ""

    @property
    def incomplete(self) -> bool:
        return self.status in ("pending", "refused", "failed")

    @property
    def remedy(self) -> str:
        """What an incomplete outcome needs: its status, or `held` for a failure that is no longer retried."""
        if self.detail.startswith(WAITS):
            return "waits"
        return "held" if self.status == "failed" and RETRY_LIMIT in self.detail else self.status

    def render(self) -> str:
        return f"{self.status}\t{self.path} § {self.heading}" + (f"\t{self.detail}" if self.detail else "")


@dataclass
class Context:
    """Run-level facts every section decision needs: who owns each claim hash, which sections vanished."""

    live_keys: set[str]
    owners: dict[str, tuple[str, str, str]]  # claim hash -> (key, path, heading)
    vanished_ids: set[str]  # document ids of sections no longer in any registered file
    mapped_ids: set[str]  # every id some section maps (documentIds + pendingDocumentIds)
    released_ids: set[str] = field(default_factory=set)  # ids a live section maps whose claim its file text dropped
    sections: dict[str, tuple[str, Section]] = field(default_factory=dict)  # key -> (path, section with claims)

    @classmethod
    def build(cls, docs: Iterable[KbDoc], rows: list[dict]) -> Context:
        docs = list(docs)
        live = _live_keys(docs)
        wanted: dict[str, set[str]] = {}  # live key -> claim hashes its file text carries now
        for d in docs:
            for s in d.sections:
                try:
                    wanted.setdefault(section_key(d.path, s), set()).update(c.claim_hash for c in s.claims)
                except KeyHygieneError:
                    continue
        sections: dict[str, tuple[str, Section]] = {}
        owners: dict[str, tuple[str, str, str]] = {}
        vanished: set[str] = set()
        mapped: set[str] = set()
        released: set[str] = set()
        for row in rows:
            ids = [*(row.get("documentIds") or []), *(row.get("pendingDocumentIds") or [])]
            mapped.update(ids)
            if row["key"] in live:
                # the file wins over the old mapping: a claim the section's text no longer carries is not owned
                # by it, so headings exchanging claims in one edit do not each block the other
                for i, h in zip(row.get("documentIds") or [], row.get("claimHashes") or [], strict=False):
                    if h in wanted[row["key"]]:
                        owners.setdefault(h, (row["key"], row.get("path", ""), row.get("heading", "")))
                    else:
                        released.add(i)
            else:
                vanished.update(row.get("documentIds") or [])
                vanished.update(row.get("pendingDocumentIds") or [])
        for d in docs:
            for s in d.sections:
                try:
                    key = section_key(d.path, s)
                except KeyHygieneError:
                    continue
                if s.claims:
                    sections[key] = (d.path, s)
                for c in s.claims:
                    owners.setdefault(c.claim_hash, (key, d.path, s.heading))
        return cls(live, owners, vanished, mapped, released, sections)

    def update(self, key: str, path: str, heading: str, hashes: list[str]) -> None:
        """After a swap: the section owns exactly `hashes` now."""
        for h in [h for h, (k, _, _) in self.owners.items() if k == key]:
            del self.owners[h]
        for h in hashes:
            self.owners.setdefault(h, (key, path, heading))

    def refusal(self, key: str, section: Section) -> str | None:
        hashes = [c.claim_hash for c in section.claims]
        if len(set(hashes)) != len(hashes):
            return f"two claims of '{section.heading}' have the same text"
        for h in hashes:
            owner = self.owners.get(h)
            if owner and owner[0] != key:
                return (f"claim text duplicates '{owner[2]}' ({owner[1]}); falkor-chat would supersede one with "
                        "the other: dedupe in the file")
        return None


@dataclass
class Plan:
    keep: list[tuple[str, str, str]]  # (id, hash, title) of old claims whose text is unchanged
    new: list[Claim]
    remove: list[str]  # old ids no longer wanted (or untrustworthy)
    resplit: bool


def make_plan(section: Section, row: dict, bad_ids: frozenset[str] = frozenset()) -> Plan:
    ids = row.get("documentIds") or []
    hashes = row.get("claimHashes") or []
    titles = list(row.get("claimTitles") or [])
    titles += [""] * (len(ids) - len(titles))
    want = {c.claim_hash for c in section.claims}
    keep: list[tuple[str, str, str]] = []
    remove: list[str] = []
    kept: set[str] = set()
    for i, h, t in zip(ids, hashes, titles, strict=False):
        if h in want and h not in kept and i not in bad_ids:
            keep.append((i, h, t))
            kept.add(h)
        else:
            remove.append(i)
    new = [c for c in section.claims if c.claim_hash not in kept]
    return Plan(keep, new, remove, resplit=section.mode == "whole" and row.get("mode") == "bullets" and len(ids) > 1)


def _way_out(count: int) -> str:
    """What releases a text held after `count` re-submissions; the settings allow exactly one more attempt."""
    return ("edit the section to start over, or, once embeds work again, rerun with "
            f"COORDGRAPH_KB_RETRY_MAX={count + 1} COORDGRAPH_KB_RETRY_BACKOFF_S=0")


def _limit_note(count: int) -> str:
    return f"{RETRY_LIMIT} ({count}); {_way_out(count)}"


def retry_budget(row: dict, section: Section) -> dict | None:
    """The retry fields of `row` when they are about this very text, else None: a counter never speaks for
    another text. A row written before the text was recorded counts re-submissions of its mapped text."""
    if row.get("retrySectionHash") is None and row.get("retryCount") is None:
        return None
    text = ((row["retrySectionHash"], row.get("retryMode")) if row.get("retrySectionHash") is not None
            else (row.get("sectionHash"), row.get("mode")))
    return {k: row.get(k) for k in _RETRY_FIELDS} if text == (section.section_hash, section.mode) else None


# --- the engine ---------------------------------------------------------------------------------------

class KbSync:
    """Per-section sync, finish and reconcile over a mirror `graph`, a `KbHttp` and an `Observer`.

    `sleep`/`monotonic` are injectable so a test never waits; `ttl_ms` and `cap_ms` likewise.
    """

    def __init__(self, graph, http, observer, *, budget_s: float = 10.0, poll_s: float = POLL_S,
                 ttl_ms: int = TTL_MS, cap_ms: int = FINISH_CAP_MS, retry_max: int = RETRY_MAX,
                 retry_backoff_ms: int = RETRY_BACKOFF_MS, retry_run_cap: int = RETRY_RUN_CAP,
                 sleep: Callable[[float], None] = time.sleep,
                 monotonic: Callable[[], float] = time.monotonic, token: Callable[[], str] | None = None):
        self.graph, self.http, self.observer = graph, http, observer
        self.budget_s, self.poll_s, self.ttl_ms, self.cap_ms = budget_s, poll_s, ttl_ms, cap_ms
        self.retry_max, self.retry_backoff_ms, self.retry_run_cap = retry_max, retry_backoff_ms, retry_run_cap
        self._run_retries = 0
        self.sleep, self.monotonic = sleep, monotonic
        self.new_token = token or (lambda: uuid.uuid4().hex)

    # -- mirror graph ----------------------------------------------------------------------------
    def _q(self, statement: str, **params) -> list:
        try:
            return self.graph.query(statement, params).result_set
        except Exception as exc:  # noqa: BLE001 - falkordb ResponseError and friends
            raise StoreError(f"mirror graph: {exc}") from exc

    def _fenced(self, statement: str, key: str, token: str, **params) -> bool:
        rows = self._q(statement, key=key, token=token, **params)
        return bool(rows) and bool(rows[0][0])

    def _acquire(self, key: str, path: str, heading: str) -> str | None:
        token = self.new_token()
        return token if self._q(ACQUIRE, key=key, path=path, heading=heading, token=token, ttlMs=self.ttl_ms) else None

    def _renew(self, key: str, token: str) -> None:
        """L1: before every falkor-chat call. 0 rows: stop before calling."""
        if not self._fenced(RENEW, key, token, ttlMs=self.ttl_ms):
            raise LeaseLost("lease expired or taken over before a falkor-chat call")

    def _delete(self, key: str, token: str, document_id: str) -> None:
        """One falkor-chat DELETE, each under its own renew (L1): N deletes may outlast the lease's TTL."""
        self._renew(key, token)
        self.http.delete_document(document_id)

    def _release(self, key: str, token: str) -> None:
        try:
            self._fenced(RELEASE, key, token)
        except StoreError:
            pass  # the lease expires by itself

    def _read(self, key: str) -> tuple[dict, int]:
        rows = self._q(READ_ONE, key=key)
        return (dict(rows[0][0]), int(rows[0][1])) if rows else ({}, 0)

    def read_all(self) -> tuple[list[dict], int]:
        rows = self._q(READ_ALL)
        return [dict(r[0]) for r in rows], (int(rows[0][1]) if rows else 0)

    # -- one section -----------------------------------------------------------------------------
    def sync_section(self, path: str, section: Section, ctx: Context, *, force: bool = False,
                     bad_ids: frozenset[str] = frozenset()) -> KbOutcome:
        def out(status: str, detail: str = "") -> KbOutcome:
            return KbOutcome(path, section.heading, status, detail)

        try:
            key = section_key(path, section)
            token = self._acquire(key, path, section.heading)
        except (KeyHygieneError, StoreError) as exc:
            return out("failed", str(exc))
        if token is None:
            return out("pending", "section lease is held by another actor; retry in 30 s")
        try:
            return self._sync_locked(key, token, path, section, ctx, force, bad_ids, out)
        except LeaseLost as exc:
            return out("pending", f"{exc}; no further falkor-chat call made for this section")
        except (StoreError, KbHttpError) as exc:
            return out("failed", str(exc))
        finally:
            self._release(key, token)

    def _sync_locked(self, key, token, path, section, ctx, force, bad_ids, out) -> KbOutcome:
        row, now = self._read(key)
        if row.get("pendingDocumentIds") and row.get("pendingSectionHash") == section.section_hash \
                and row.get("pendingMode") == section.mode:  # the same edit, still in flight: `finish` owns it
            return out("pending", "this exact text is already submitted and embedding; left to `kb-finish`")
        if row.get("pendingDocumentIds"):
            self._cancel(key, token, row, ctx)
            row, now = self._read(key)
        budget = retry_budget(row, section)
        if budget is None and any(row.get(k) is not None for k in _RETRY_FIELDS):  # another text: start over
            self._set_retry(key, token, {})
        retry: frozenset[str] = frozenset()
        if row.get("state") == "synced" and row.get("sectionHash") == section.section_hash \
                and row.get("mode") == section.mode:
            retry, degraded, intact = self._mapped_state(row)  # one read under the lease; `failed` is terminal
            if not retry and not force:
                if budget is not None and intact:  # embedded since, outside the engine: nothing is left to re-submit
                    self._set_retry(key, token, {})
                return out("degraded", _degraded_note(degraded)) if degraded else out("unchanged")
            bad_ids = bad_ids | retry
        reason = ctx.refusal(key, section)
        if reason:
            return out("refused", reason)
        row, blocked = self._take_over(key, token, section, row)
        if blocked:
            return out("pending", blocked)
        owed, waits = self._owed(key, row, ctx)  # kept beside this text's claims; the others are still mirrored
        plan = make_plan(section, row, bad_ids)
        plan.remove = [i for i in plan.remove if i not in {t[0] for t in owed}]
        count = None
        counted = bool(retry) or budget is not None  # this very text was submitted before, without success
        if plan.new:
            hold = self._retry_hold(budget or {}, now) if counted else None
            if hold:
                why = (f"{len(retry)} document(s) failed and are not searchable" if retry
                       else "the last submission of this text failed")
                return out("failed", f"{why}; {hold}")
            count = int((budget or {}).get("retryCount") or 0) + 1 if counted else None
            self._set_retry(key, token, {"retryCount": count, "lastRetryAt": now if counted else None,
                                         "retrySectionHash": section.section_hash, "retryMode": section.mode})
            self._run_retries += counted
        if not self._fenced(MARK, key, token, sectionHash=section.section_hash, mode=section.mode,
                            keep=[h for _, h, _ in plan.keep], ttlMs=self.ttl_ms):
            raise LeaseLost("lease lost writing the pending marker")
        posted: list[tuple[str, str, str]] = []
        for claim in plan.new:
            self._renew(key, token)
            try:
                receipt = self.http.post_document(claim_title(path, section, claim), claim.text)
            except KbHttpError as exc:
                note = ("; the server may still have committed it (outcome unknown): a retry supersedes it"
                        if not exc.not_accepted else "")
                if not posted and exc.not_accepted:  # nothing can have been stored: not a failure of the text
                    self._set_retry(key, token, budget or {})
                    self._run_retries -= counted
                    return self._abort(key, token, posted, out, str(exc))
                return self._abort(key, token, posted, out, f"{exc}{note}{self._spent(count)}")
            new_id = receipt["documentId"]
            posted.append((new_id, claim.claim_hash, claim_title(path, section, claim)))
            problem = self._check_receipt(key, token, receipt, claim, row, ctx)
            if problem:
                return self._abort(key, token, posted, out, problem + self._spent(count))
            if not self._fenced(RECORD, key, token, ids=[p[0] for p in posted], hashes=[p[1] for p in posted],
                                titles=[p[2] for p in posted]):
                self.http.delete_document(new_id)  # L2: clean up your own POST
                raise LeaseLost("lease lost recording a submission (its document was deleted)")
        degraded: list[str] = []
        if posted:
            wait, degraded = self._wait_embedded(key, token, [p[0] for p in posted])
            if wait == "failed":
                return self._abort(key, token, posted, out, "a submitted document failed or vanished before embedding"
                                   + self._spent(count))
            if wait == "embedding":
                return out("pending", "submitted, not yet searchable; old version served and flagged")
        self._swap(key, token, path, section, plan, posted, row, owed)
        ctx.update(key, path, section.heading, [c.claim_hash for c in section.claims])
        counts = f"{len(posted)} new, {len(plan.keep)} kept, {len(plan.remove)} removed"
        counts += f"; {_degraded_note(degraded)}" if degraded else ""
        if waits:
            return out("pending", f"{waits}; {counts}")
        return out("degraded" if degraded else "synced", counts)

    # -- documents that must outlive the change (GAL-F0078) ----------------------------------------
    def _searchable(self, triples: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
        """Those of `triples` whose document search returns now and carries the claim."""
        if not triples:
            return []
        obs = self.observer.observe([t[0] for t in triples])
        return [t for t in triples
                if (o := obs.get(t[0])) is not None and o.ready and o.current is not False and o.hash == t[1]]

    def _cancel(self, key: str, token: str, row: dict, ctx: Context) -> None:
        """Cancel-on-re-edit: delete before clearing (note 6.4). A searchable document stays, mapped, when the
        section has no other or its claim is still in a file."""
        mapped = _triples(row, _MAPPED)
        ids = {t[0] for t in mapped}
        hold = [t for t in self._searchable(_triples(row, _PENDING))
                if t[0] not in ids and (not mapped or t[1] in ctx.owners)]
        held = {t[0] for t in hold}
        superseded = [t for t in mapped if t[1] in {h for _, h, _ in hold}]  # a held one is the current copy
        mapped = [t for t in mapped if t not in superseded]
        for document_id in [*(i for i in row["pendingDocumentIds"] if i not in ids | held),
                            *(t[0] for t in superseded)]:
            self._delete(key, token, document_id)
        documents, hashes, titles = _columns(mapped + hold)
        done = (self._fenced(HOLD, key, token, ids=documents, hashes=hashes, titles=titles) if hold
                else self._fenced(CANCEL, key, token))
        if not done:
            raise LeaseLost("lease lost clearing a cancelled submission")

    def _take_over(self, key: str, token: str, section: Section, row: dict) -> tuple[dict, str | None]:
        """Move to this section, never re-post, the searchable documents other sections map for claims it does
        not map yet. Returns the row afterwards, and why it must wait when a holder is leased elsewhere."""
        missing = {c.claim_hash for c in section.claims} - set(row.get("claimHashes") or [])
        if not missing or row.get("pendingDocumentIds"):  # its own submission first: `finish` would drop a moved one
            return row, None
        for other in self.read_all()[0]:
            offered = [t for t in _triples(other, _MAPPED) + _triples(other, _PENDING) if t[1] in missing]
            if other["key"] == key or not offered:
                continue
            source = other["key"]
            source_token = self._acquire(source, other.get("path", ""), other.get("heading", ""))
            if source_token is None:
                if not self._searchable(offered):
                    continue
                return row, (f"{WAITS}§ {other.get('heading')}, which holds the document of a claim of this "
                             "section and is held by another actor: run `coordgraph kb-sync` again in a minute")
            try:
                donor, _ = self._read(source)
                mapped, pending = _triples(donor, _MAPPED), _triples(donor, _PENDING)
                found = {t[1]: t for t in self._searchable([t for t in mapped + pending if t[1] in missing])}
                if not found:
                    continue
                moved = {t[0] for t in found.values()}
                ids, hashes, titles = _columns(_triples(row, _MAPPED) + list(found.values()))
                src_ids, src_hashes, src_titles = _columns([t for t in mapped if t[0] not in moved])
                left_ids, left_hashes, left_titles = _columns([t for t in pending if t[0] not in moved])
                if not self._fenced(MOVE, key, token, ids=ids, hashes=hashes, titles=titles, source=source,
                                    sourceToken=source_token, srcIds=src_ids, srcHashes=src_hashes,
                                    srcTitles=src_titles, srcPendingIds=left_ids or None,
                                    srcPendingHashes=left_hashes or None, srcPendingTitles=left_titles or None):
                    raise LeaseLost("lease lost moving a claim's document")
                missing -= set(found)
                row, _ = self._read(key)
            finally:
                self._release(source, source_token)
        return row, None

    def _owed(self, key: str, row: dict, ctx: Context) -> tuple[list[tuple[str, str, str]], str]:
        """This section's searchable documents of claims that are now another section's, which has none yet: they
        must not be deleted. With them, what that section is waited on for and what ends the wait."""
        elsewhere = [t for t in _triples(row, _MAPPED) + _triples(row, _PENDING)
                     if t[1] in ctx.owners and ctx.owners[t[1]][0] != key]
        owed, waits = [], ""
        for t in self._searchable(elsewhere):
            owner_key, path, heading = ctx.owners[t[1]]
            owner, now = self._read(owner_key)
            if t[1] in (owner.get("claimHashes") or []):
                continue
            owed.append(t)
            refused = ctx.refusal(owner_key, ctx.sections[owner_key][1])
            if refused:
                way = f"§ {heading} is refused ({refused}): fix that, then run `coordgraph kb-sync`"
            elif (owner.get("leaseUntil") or 0) > now:
                way = f"another actor holds § {heading}: run `coordgraph kb-sync` again in a minute"
            else:
                way = "run `coordgraph kb-sync`, a second time if it still waits"
            waits = (f"{WAITS}§ {heading} ({path}) to take over a claim now under it, the old document is kept "
                     f"until then: {way}")
        return owed, waits

    def _rehome(self, ctx: Context) -> None:
        """Before any section deletes: every section of the registry takes over its claims' documents, whatever
        order the files are synced in. What cannot be taken now is left to `_awaited` and the section's sync."""
        rows = self.read_all()[0]
        mapped = {r["key"]: set(r.get("claimHashes") or []) for r in rows}
        documents = [t for r in rows for t in _triples(r, _MAPPED) + _triples(r, _PENDING)]
        for key, (path, section) in ctx.sections.items():
            try:
                lacking = {c.claim_hash for c in section.claims} - mapped.get(key, set())
                if ctx.refusal(key, section) or not self._searchable([t for t in documents if t[1] in lacking]):
                    continue  # nothing to move: no lease, so no record for a section that has none
                token = self._acquire(key, path, section.heading)
                if token is None:
                    continue
                try:
                    self._take_over(key, token, section, self._read(key)[0])
                finally:
                    self._release(key, token)
            except (LeaseLost, StoreError):
                continue  # the section's own sync, or the donor's, reports it

    def _mapped_state(self, row: dict) -> tuple[frozenset[str], frozenset[str], bool]:
        """`(retry, degraded, intact)` of the section's mapped documents, one batched read.

        `retry` and `degraded` are the ones falkor-chat marked `failed` (terminal). A failed document whose chunks
        are all embedded is still searchable (extraction is enrichment) and re-posting it would retire it at once
        (auto-supersede flips `documentCurrent`): it is `degraded`, never retried; only an unsearchable one is.
        `intact`: every document is embedded and carries its claim, so `kb-reconcile` has nothing to re-ingest
        either. A missing or mismatched one needs no retry here, but the same count bounds its re-ingest."""
        ids = row.get("documentIds") or []
        obs = self.observer.observe(ids)
        failed = [obs[i] for i in ids if obs.get(i) is not None and obs[i].failed]
        intact = all((o := obs.get(i)) is not None and o.ready and o.hash == h
                     for i, h in zip(ids, row.get("claimHashes") or [], strict=False))
        return (frozenset(o.id for o in failed if not o.ready), frozenset(o.id for o in failed if o.ready),
                intact)

    def _set_retry(self, key: str, token: str, fields: dict) -> None:
        if not self._fenced(RETRY, key, token, count=fields.get("retryCount"), last=fields.get("lastRetryAt"),
                            sectionHash=fields.get("retrySectionHash"), mode=fields.get("retryMode")):
            raise LeaseLost("lease lost recording the retry count")

    def _spent(self, count: int | None) -> str:
        """The tail of a failed attempt that used up the budget (else empty): the next run would only hold it."""
        return f"; {_limit_note(count or 0)}" if (count or 0) >= self.retry_max else ""

    def _retry_hold(self, budget: dict, now: int) -> str | None:
        """Why a re-submission of a failed text must wait or stop (None: go): the attempt limit, the doubling
        backoff, then the per-run cap (graph note 2.4: `retryCount`, `lastRetryAt`)."""
        count = int(budget.get("retryCount") or 0)
        if count >= self.retry_max:
            return _limit_note(count)
        wait = self.retry_backoff_ms * 2 ** (count - 1) if count else 0
        left = int(budget.get("lastRetryAt") or 0) + wait - now
        if count and left > 0:
            return f"retry backoff: next attempt in {left // 1000} s"
        if self._run_retries >= self.retry_run_cap:
            return "per-run retry cap reached; the next run retries"
        return None

    def _check_receipt(self, key, token, receipt, claim, row, ctx) -> str | None:
        """The receipt backstop (m8, P4-m1): falkor-chat auto-supersedes a current document with the same
        normalised text. Acceptable victims: this section's own old documents, a vanished section's, one whose
        section's file text no longer carries that claim (headings exchanging claims), or an
        unmapped `kb-mirror` document of this very text (our own POST whose answer we never saw)."""
        if not receipt.get("autoSuperseded"):
            return None
        victim = receipt.get("supersededDocumentId")
        if victim in (row.get("documentIds") or []) or victim in ctx.vanished_ids or victim in ctx.released_ids:
            return None
        digest, producer = self.observer.describe(victim) if victim else (None, None)
        _, mapped = self._mapped_ids()
        if producer == PRODUCER and digest == claim.claim_hash and victim not in mapped:
            self._renew(key, token)
            self.http.delete_document(victim)  # the superseded twin of our own timed-out POST
            return None
        return f"POST superseded document {victim}, which this section does not own: report, never guess"

    def _mapped_ids(self) -> tuple[list[dict], set[str]]:
        rows, _ = self.read_all()
        return rows, {i for r in rows for i in [*(r.get("documentIds") or []), *(r.get("pendingDocumentIds") or [])]}

    def _abort(self, key, token, posted, out, reason) -> KbOutcome:
        """Delete every document this run submitted, clear the pending fields; old claim stays served."""
        for document_id, _, _ in posted:
            self._delete(key, token, document_id)
        if not self._fenced(GIVE_UP, key, token):
            raise LeaseLost("lease lost giving up")
        return out("failed", reason)

    def _wait_embedded(self, key, token, ids: list[str]) -> tuple[str, list[str]]:
        """`(submission_state, ids whose extraction failed)` once settled, or when the budget runs out."""
        deadline = self.monotonic() + self.budget_s
        while True:
            obs = self.observer.observe(ids)
            seen = [obs.get(i) for i in ids]
            state = submission_state(seen)
            if state != "embedding" or self.monotonic() >= deadline:
                return state, [o.id for o in seen if o is not None and o.failed]
            self._renew(key, token)
            self.sleep(self.poll_s)

    def _swap(self, key, token, path, section, plan: Plan, posted, row, owed) -> None:
        """L3: renew, delete the old ids, then the fenced swap with the release folded in."""
        for document_id in plan.remove:
            self._delete(key, token, document_id)
        by_hash = {h: (i, t) for i, h, t in plan.keep}
        by_hash.update({h: (i, t) for i, h, t in posted})
        wanted = [c.claim_hash for c in section.claims]
        ids, hashes, titles = _columns([(by_hash[h][0], h, by_hash[h][1]) for h in wanted] + owed)
        ok = self._fenced(SWAP, key, token, ids=ids, hashes=hashes, titles=titles,
                          sectionHash=None if owed else section.section_hash,  # not yet the mapping of the text
                          mode=section.mode, needsResplit=True if plan.resplit else None, heading=section.heading,
                          ord=section.ord)
        if not ok:
            raise LeaseLost("lease lost during the swap")

    # -- one file --------------------------------------------------------------------------------
    def sync_file(self, doc: KbDoc, ctx: Context, rows: list[dict]) -> list[KbOutcome]:
        """Every section of `doc`, then the sections that vanished from it. One section's failure never stops
        the others; `:KbFile` is stamped only when nothing is pending, refused or failed."""
        try:
            self._rehome(ctx)
        except StoreError:
            pass  # each section reports its own failure
        outcomes = [self.sync_section(doc.path, s, ctx) for s in doc.sections if s.claims]
        live = _live_keys([doc])
        for row in rows:
            if row.get("path") == doc.path and row["key"] not in live:
                outcomes.append(self.remove_section(row, ctx))
        if not any(o.incomplete for o in outcomes):
            try:
                self._q(UPSERT_FILE, path=doc.path, sha256=doc.sha256)
            except StoreError as exc:
                outcomes.append(KbOutcome(doc.path, "(file record)", "failed", str(exc)))
        return outcomes

    def remove_section(self, row: dict, ctx: Context) -> KbOutcome:
        """A heading that left the file: delete its documents, drop the record (note: removed section)."""
        key, path, heading = row["key"], row.get("path", ""), row.get("heading", row["key"])
        try:
            token = self._acquire(key, path, heading)
        except StoreError as exc:
            return KbOutcome(path, heading, "failed", str(exc))
        if token is None:
            return KbOutcome(path, heading, "pending", "section lease is held by another actor; retry in 30 s")
        try:
            current, _ = self._read(key)
            owed, waits = self._owed(key, current, ctx)
            if owed:
                self._release(key, token)
                return KbOutcome(path, heading, "pending", waits)
            ids = [*(current.get("documentIds") or []), *(current.get("pendingDocumentIds") or [])]
            for document_id in ids:
                self._delete(key, token, document_id)
            if not self._fenced(REMOVE, key, token):
                raise LeaseLost("lease lost dropping the record")
            return KbOutcome(path, heading, "removed", f"{len(ids)} document(s) deleted")
        except LeaseLost as exc:
            return KbOutcome(path, heading, "pending", str(exc))
        except (StoreError, KbHttpError) as exc:
            self._release(key, token)
            return KbOutcome(path, heading, "failed", str(exc))

    # -- finish: complete or give up the pending sections ---------------------------------------
    def finish(self, *, once: bool = False, docs: Callable[[], list[KbDoc]] | None = None) -> list[KbOutcome]:
        """Loop over `pending` sections, one poll-and-swap step each under that section's lease only. `docs`
        reads the registry as it is now, so that a claim that has since left for another section is not deleted."""
        results: dict[str, KbOutcome] = {}
        while True:
            rows, _ = self.read_all()
            ctx = None
            if docs and any(r.get("state") == "pending" for r in rows):
                ctx = Context.build(docs(), rows)
                self._rehome(ctx)
            waiting = 0
            for row in rows:
                if row.get("state") != "pending":
                    continue
                result = self._finish_one(row, ctx)
                results[row["key"]] = result
                waiting += result.status == "pending"
            if once or not waiting:
                return list(results.values())
            self.sleep(self.poll_s * 10)

    def _finish_one(self, row: dict, ctx: Context | None = None) -> KbOutcome:
        key, path, heading = row["key"], row.get("path", ""), row.get("heading", row["key"])

        def out(status: str, detail: str = "") -> KbOutcome:
            return KbOutcome(path, heading, status, detail)

        try:
            token = self._acquire(key, path, heading)
        except StoreError as exc:
            return out("failed", str(exc))
        if token is None:
            return out("pending", "section lease is held by another actor")
        try:
            row, now = self._read(key)
            if row.get("state") != "pending":
                return out("unchanged")
            ids = row.get("pendingDocumentIds") or []
            capped = now - int(row.get("pendingSince") or now) > self.cap_ms
            obs = self.observer.observe(ids)
            seen = [obs.get(i) for i in ids]
            state = submission_state(seen) if ids else "embedding"  # nothing recorded: only the cap ends it
            owed, waits = self._owed(key, row, ctx) if ctx else ([], "")
            owed_ids = {t[0] for t in owed}
            if state in ("ready", "degraded"):
                for document_id in [i for i in self._stale_ids(row) if i not in owed_ids]:
                    self._delete(key, token, document_id)
                wanted_keep = set(row.get("pendingKeepHashes") or [])
                titles_old = list(row.get("claimTitles") or [])
                titles_old += [""] * (len(row.get("documentIds") or []) - len(titles_old))
                kept = [(i, h, t) for i, h, t in zip(row.get("documentIds") or [], row.get("claimHashes") or [],
                                                      titles_old, strict=False) if h in wanted_keep or i in owed_ids]
                final_ids = [i for i, _, _ in kept] + ids
                hashes = [h for _, h, _ in kept] + list(row.get("pendingClaimHashes") or [])
                titles = [t for _, _, t in kept] + list(row.get("pendingClaimTitles") or [])
                mode = row.get("pendingMode") or row.get("mode") or "whole"
                resplit = mode == "whole" and row.get("mode") == "bullets" and len(row.get("documentIds") or []) > 1
                if not self._fenced(SWAP, key, token, ids=final_ids, hashes=hashes, titles=titles,
                                    sectionHash=None if owed else row.get("pendingSectionHash"), mode=mode,
                                    needsResplit=True if resplit else None, heading=heading, ord=row.get("ord")):
                    raise LeaseLost("lease lost during the swap")
                done = f"{len(ids)} submitted document(s) now searchable"
                if waits:
                    return out("pending", f"{waits}; {done}")
                if state == "degraded":
                    return out("degraded", f"{done}; {_degraded_note(o.id for o in seen if o.failed)}")
                return out("synced", done)
            if state == "failed" or capped:
                if owed_ids & set(ids):
                    self._cancel(key, token, row, ctx)  # gives up too, keeping the searchable ones
                else:
                    for document_id in ids:
                        self._delete(key, token, document_id)
                    if not self._fenced(GIVE_UP, key, token):
                        raise LeaseLost("lease lost giving up")
                counted = (row.get("retrySectionHash"), row.get("retryMode")) == \
                    (row.get("pendingSectionHash"), row.get("pendingMode"))  # else the count is about another text
                spent = self._spent(row.get("retryCount")) if counted else ""
                command = "`kb-reconcile`, not `kb-sync`," if self._was_reingest(row) else "`kb-sync`"
                return out("failed", "a submitted document failed or the cap passed; the old claim stays mapped and "
                           f"flagged stale{spent}; {command} submits it again" + ("" if spent else
                                                                                 " within its retry limit"))
            return out("pending", "embeds not landed yet")
        except LeaseLost as exc:
            return out("pending", str(exc))
        except (StoreError, KbHttpError) as exc:
            return out("failed", str(exc))
        finally:
            self._release(key, token)

    def _was_reingest(self, row: dict) -> bool:
        """The submission was of the mapped text and a mapped document is missing or mismatched: `kb-sync` does not
        see that, even when it retries a `failed` sibling, while `kb-reconcile` repairs both. The split mode is not
        compared: a claim that is the same in both modes keeps its missing document under `kb-sync`."""
        if row.get("sectionHash") != row.get("pendingSectionHash"):
            return False
        return bool(self._to_reingest(row, self.observer.observe(row.get("documentIds") or [])))

    @staticmethod
    def _to_reingest(row: dict, obs: dict[str, Obs]) -> frozenset[str]:
        """The mapped documents `kb-reconcile` re-ingests: gone, or not carrying their claim's hash."""
        return frozenset(i for i, h in zip(row.get("documentIds") or [], row.get("claimHashes") or [], strict=False)
                         if obs.get(i) is None or not obs[i].exists or obs[i].hash != h)

    @staticmethod
    def _stale_ids(row: dict) -> list[str]:
        keep = set(row.get("pendingKeepHashes") or [])
        return [i for i, h in zip(row.get("documentIds") or [], row.get("claimHashes") or [], strict=False)
                if h not in keep]

    # -- reconcile (FR-3 for the KB) -------------------------------------------------------------
    def reconcile(self, docs: list[KbDoc]) -> list[KbOutcome]:
        """Check every mapped id against falkor-chat: missing or hash-mismatched -> re-ingest (under the normal
        flow); `currentVersion = false` -> reported, never re-ingested; unmapped documents whose hash equals a
        claim's -> adopted without re-embedding; `kb-mirror` documents no section maps -> reported as orphans."""
        results: list[KbOutcome] = list(self.finish(once=True, docs=lambda: docs))
        self._rehome(Context.build(docs, self.read_all()[0]))
        rows, _ = self.read_all()
        ctx = Context.build(docs, rows)
        by_key = {r["key"]: r for r in rows}
        for doc in docs:
            for section in doc.sections:
                if not section.claims:
                    continue
                row = by_key.get(section_key(doc.path, section))
                if not row or not row.get("documentIds"):
                    results.append(self._adopt(doc.path, section, ctx))
                elif row.get("state") == "synced" and row.get("sectionHash") == section.section_hash:
                    results.extend(self._verify(doc.path, section, row, ctx))
        rows, _ = self.read_all()
        mapped = {i for r in rows for i in [*(r.get("documentIds") or []), *(r.get("pendingDocumentIds") or [])]}
        for document_id, _hash, _current, title in self.observer.produced_by(PRODUCER):
            if document_id not in mapped:
                results.append(KbOutcome("", title or document_id, "orphan", f"kb-mirror document {document_id} "
                                         "is mapped by no section"))
        return results

    def _adopt(self, path: str, section: Section, ctx: Context) -> KbOutcome:
        out = lambda status, detail="": KbOutcome(path, section.heading, status, detail)  # noqa: E731
        claims = section.claims
        found = self.observer.current_by_hash(
            [h for c in claims for h in (c.claim_hash, _stripped_hash(c)) if h])
        picked: list[tuple[str, str, str]] = []  # (id, stored hash, title)
        exact = True
        for c in claims:
            h = c.claim_hash
            if h not in found:
                h = _stripped_hash(c) or ""
                exact = False
            if h not in found or found[h] in ctx.mapped_ids:
                return out("unadopted", f"{len(picked)} of {len(claims)} claims have a stored document")
            picked.append((found[h], h, claim_title(path, section, c)))
        key = section_key(path, section)
        token = self._acquire(key, path, section.heading)
        if token is None:
            return out("pending", "section lease is held by another actor; retry in 30 s")
        try:
            ok = self._fenced(SWAP, key, token, ids=[p[0] for p in picked], hashes=[p[1] for p in picked],
                              titles=[p[2] for p in picked], sectionHash=section.section_hash if exact else None,
                              mode=section.mode, needsResplit=None, heading=section.heading, ord=section.ord)
        except StoreError as exc:
            return out("failed", str(exc))
        finally:
            self._release(key, token)
        if not ok:
            return out("pending", "lease lost adopting")
        ctx.mapped_ids.update(p[0] for p in picked)
        return out("adopted", f"{len(picked)} document(s) mapped without re-embedding"
                   + ("" if exact else "; marker-stripped text: the next kb-sync re-ingests it"))

    def _verify(self, path: str, section: Section, row: dict, ctx: Context) -> list[KbOutcome]:
        ids = row.get("documentIds") or []
        obs = self.observer.observe(ids)
        bad = self._to_reingest(row, obs)
        results = [KbOutcome(path, section.heading, "non-current", f"{i} is superseded (currentVersion = false): "
                             "two headings hold one claim; reported, not re-ingested")
                   for i in ids if i not in bad and obs[i].current is False]
        if bad:
            outcome = self.sync_section(path, section, ctx, force=True, bad_ids=bad)
            results.append(KbOutcome(path, section.heading, "re-ingested" if outcome.status == "synced"
                                     else outcome.status, f"{len(bad)} missing or mismatched id(s): {outcome.detail}"))
        elif any(obs[i].failed for i in ids if obs.get(i) is not None):  # `kb-sync`'s rule: retry or `degraded`
            outcome = self.sync_section(path, section, ctx)
            if outcome.status != "unchanged":
                results.append(KbOutcome(path, section.heading, "re-ingested" if outcome.status == "synced"
                                         else outcome.status, outcome.detail))
        return results


# --- status (FR-5 for the KB) ---------------------------------------------------------------------

@dataclass(frozen=True)
class StatusLine:
    kind: str  # stale | pending | unmirrored | coarse | degraded | failed-doc | unmapped-id | duplicate | unregistered
    path: str
    heading: str
    detail: str

    def render(self) -> str:
        where = f"{self.path} § {self.heading}" if self.heading else self.path
        return f"{self.kind}\t{where}\t{self.detail}"


@dataclass
class StatusReport:
    last_sync_ms: int | None
    lines: list[StatusLine] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return all(line.kind in ("coarse", "degraded") for line in self.lines)  # informational: nothing to fix

    def header(self) -> str:
        when = "never" if self.last_sync_ms is None else \
            datetime.fromtimestamp(self.last_sync_ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return f"KB mirror: last sync {when}"


def _retry_note(budget: dict | None, retry_max: int) -> str:
    """What `kb-sync` does next with a failed text and its retry budget (attempts used of the maximum, when the
    last was, UTC). At the limit `kb-sync` stops, and the note names the way out."""
    head = "`kb-sync` "
    budget = budget or {}
    try:
        count = int(budget.get("retryCount") or 0)
        last = budget.get("lastRetryAt")
        when = ""
        if last:
            when = f", last {datetime.fromtimestamp(int(last) / 1000, UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
    except (ValueError, TypeError, OSError, OverflowError):  # a hand-edited counter must not hide the other lines
        return head + "retries it (retry count unreadable)"
    if count >= retry_max:
        return head + f"no longer retries it (retry {count} of {retry_max}{when}); {_way_out(count)}"
    if not count:
        return head + f"retries it (no retry yet; limit {retry_max})"
    return head + f"retries it (retry {count} of {retry_max}{when})"


def status(docs: list[KbDoc], rows: list[dict], last_sync_ms: int | None,
           ids: Iterable[str] | None = None, obs: dict[str, Obs] | None = None,
           retry_max: int = RETRY_MAX) -> StatusReport:
    """Flags (a) a returned id whose section's file text no longer matches its synced hash, or is pending;
    (b) any unmirrored section; (c) duplicate claims (plan 3.5). With `ids`, (a) and the coarse note cover only
    the sections holding one of them; (b), (c) and an id mapped by no section are always listed. With `obs` (one
    `Observer.observe` over every mapped id) a synced section's `failed` document is listed: `degraded` when
    still searchable (extraction failed; never retried), `failed-doc` when not (`kb-sync` retries it; the line
    ends with the section's retry budget against `retry_max`), and so does the line of a `stale` or `unmirrored`
    section whose current text was submitted without success."""
    report = StatusReport(last_sync_ms)
    wanted = None if ids is None else set(ids)
    by_key = {r["key"]: r for r in rows}
    mapped_to: dict[str, str] = {}
    for r in rows:
        for i in [*(r.get("documentIds") or []), *(r.get("pendingDocumentIds") or [])]:
            mapped_to[i] = r["key"]
    live: set[str] = set()
    for doc in docs:
        for s in doc.sections:
            key = section_key(doc.path, s)
            live.add(key)
            if not s.claims:
                continue
            row = by_key.get(key)
            held = {*(row.get("documentIds") or []), *(row.get("pendingDocumentIds") or [])} if row else set()
            relevant = wanted is None or bool(held & wanted)
            read = f"read `{doc.path}` § `{s.heading}`"
            budget = retry_budget(row, s) if row else None
            tried = ("; its last submission failed; " + _retry_note(budget, retry_max)
                     if budget and row.get("state") != "pending" else "")  # pending: still in flight, not failed
            if not row or not row.get("documentIds"):
                report.lines.append(StatusLine("unmirrored", doc.path, s.heading,
                                               "no document yet: " + read + tried))
            elif row.get("state") == "pending" or row.get("pendingDocumentIds"):
                if relevant:
                    report.lines.append(StatusLine("pending", doc.path, s.heading,
                                                   "stale — " + read + " (new version submitted, not yet searchable)"))
            elif row.get("sectionHash") != s.section_hash:
                if relevant:
                    report.lines.append(StatusLine("stale", doc.path, s.heading, "stale — " + read + tried))
            elif obs and relevant and (bad := [obs[i] for i in row["documentIds"] if i in obs and obs[i].failed]):
                for o in bad:
                    kind = "degraded" if o.ready else "failed-doc"
                    note = ("extraction failed, still searchable" if o.ready
                            else "document failed and is not searchable; " + _retry_note(budget, retry_max))
                    report.lines.append(StatusLine(kind, doc.path, s.heading, f"{o.id}: {note}"))
            elif row.get("needsResplit") and relevant:
                report.lines.append(StatusLine("coarse", doc.path, s.heading,
                                               "coarse: one document for a judgment split; resplit at the next pass"))
    for where in duplicate_claims(docs).values():
        report.lines.append(StatusLine("duplicate", where[0][0], where[0][1],
                                       "same claim text under " + ", ".join(f"'{hd}' ({p})" for p, hd in where)))
    for i in sorted(wanted or ()):
        if i not in mapped_to:
            report.lines.append(StatusLine("unmapped-id", "", "", f"{i} is mapped by no section"))
    for r in rows:
        if r["key"] not in live:
            report.lines.append(StatusLine("unregistered", r.get("path", ""), r.get("heading", ""),
                                           "mapped section whose heading or file is not in the registry"))
    return report

