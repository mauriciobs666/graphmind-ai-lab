#!/usr/bin/env bash
# seed_catalog.sh — write the product catalog, scripts/data/catalog.json, into the
# GLOBAL reference graph: one `Product` per product, one `ProductText` per product and
# language. The storefront's pages and the `salesperson` agent both read it from there.
#
# Usage:
#   ./scripts/seed_catalog.sh [<wsId>]
#
# The `<wsId>` argument is accepted ONLY for CLI convention parity with
# `seed_demo.sh`/`seed_workflows.sh` and is otherwise unused: the catalog is
# workspace-INDEPENDENT and never written into `ws:<id>` (docs/DESIGN.md §3/§4).
#
# WHY a Python one-shot: the write is one `UNWIND $rows` over a list of maps, which is
# awkward in a `CYPHER key=value` redis-cli preamble and trivial through
# `db.reference_graph(db.connect())`. No `services.*` method writes a `Product`.
#
# IDEMPOTENT, AND IT UPDATES: every property is SET on every run, so an edit to the file
# reaches a graph that was seeded before, and a badge taken out of the file leaves the
# graph. Ids are the file's own, so re-seeding a wiped graph rebuilds the same data. It
# never deletes: a product or language taken out of the file stays in the graph until
# someone removes it, and verify_catalog.sh reports it.
#
# ORDERING — run this AFTER ./scripts/bootstrap_schema.sh <wsId> (or
# `create_workspace.sh`): the MERGEs rely on the `Product` and `ProductText` unique
# constraints. A graph bootstrapped before `ProductText` existed needs it again. This
# script waits up to 10 seconds for both, and writes nothing without them.
#
# Env vars (all optional):
#   FALKORDB_HOST              (default: 127.0.0.1)
#   FALKORDB_PORT              (default: 6379)
#   FALKORCHAT_REFERENCE_GRAPH (default: reference)

set -euo pipefail

HOST="${FALKORDB_HOST:-127.0.0.1}"
PORT="${FALKORDB_PORT:-6379}"

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_DIR="$REPO_DIR/server"
VENV_PY="$SERVER_DIR/.venv/bin/python"
CATALOG_FILE="$REPO_DIR/scripts/data/catalog.json"

if [ ! -x "$VENV_PY" ]; then
  echo "ERROR: server venv not found at $VENV_PY" >&2
  echo "       Create it first:  cd server && python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'" >&2
  exit 1
fi

echo "Checking FalkorDB at ${HOST}:${PORT}..."
redis-cli -h "$HOST" -p "$PORT" PING | grep -q PONG || {
  echo "ERROR: cannot reach FalkorDB at ${HOST}:${PORT}" >&2
  exit 1
}

echo "── seeding product catalog into ${FALKORCHAT_REFERENCE_GRAPH:-reference} ──"

FALKORDB_HOST="$HOST" FALKORDB_PORT="$PORT" \
"$VENV_PY" - "$CATALOG_FILE" <<'PY'
import json
import sys
import time
from pathlib import Path

from redis.exceptions import ResponseError

from falkorchat import config, db
from falkorchat.extraction import normalize_name

# What the shop sells (cyber-storefront FR-2), checked against the file before the write,
# so an accidental edit to a name, category or price stops here. To change one on purpose,
# change it here and in the file. `model-bench/scripts/refresh_golden.py` reads this list
# out of this script's text, so it must stay a plain literal called CATALOG.
CATALOG = [
    ("Wireless Mouse Pro", "Peripherals", 29.99),
    ("Mechanical Keyboard K200", "Peripherals", 89.99),
    ("Gaming Mouse Pad XL", "Peripherals", 19.99),
    ("Webcam HD 1080p", "Peripherals", 59.99),
    ("27-inch 4K Monitor", "Displays", 349.99),
    ("USB-C Hub 7-in-1", "Accessories", 39.99),
    ("Laptop Stand Aluminum", "Accessories", 34.99),
    ("Wireless Charging Pad", "Accessories", 24.99),
    ("Noise Cancelling Headphones X3", "Audio", 199.99),
    ("Bluetooth Speaker Mini", "Audio", 49.99),
    ("Portable SSD 1TB", "Storage", 109.99),
    ("Smartwatch Series 5", "Wearables", 249.99),
    ("Fitness Tracker Band", "Wearables", 79.99),
    ("Action Camera 4K", "Cameras", 179.99),
    ("Smart Home Hub", "Smart Home", 89.99),
]

_CONSTRAINT_WAIT_S = 10
_MAX_ID_BYTES = 4096


def _stop(message: str) -> None:
    sys.exit(f"ERROR: {message}\n       Nothing was written.")


def _check_id(value: str) -> str:
    """An empty, padded or oversized value on a unique property can crash the server
    (`claude/graph-dba/falkordb-quirks.md`)."""
    if not value or value != value.strip() or len(value.encode()) > _MAX_ID_BYTES:
        _stop(f"unusable id {value[:80]!r} in the catalog file")
    return value


def _wait_for_constraints(graph) -> None:
    """Both MERGEs need their unique constraint, which is built in the background."""
    deadline = time.monotonic() + _CONSTRAINT_WAIT_S
    while True:
        try:
            result = graph.ro_query(
                "CALL db.constraints() YIELD label, status RETURN label, status"
            )
            status = {label: state for label, state in result.result_set}
        except ResponseError as exc:
            if "empty key" not in str(exc):
                raise
            status = {}  # the graph does not exist yet
        found = {label: status.get(label, "missing") for label in ("Product", "ProductText")}
        not_ready = {label: state for label, state in found.items() if state != "OPERATIONAL"}
        if not not_ready:
            return
        for label, state in not_ready.items():
            if state == "FAILED":
                _stop(
                    f"unique constraint on {label} FAILED in {config.REFERENCE_GRAPH}: two "
                    f"{label} nodes share an id — remove one of them, then run "
                    "bootstrap_schema.sh again"
                )
        pending = "missing" not in not_ready.values()
        if not pending or time.monotonic() >= deadline:
            states = ", ".join(f"{label}: {state}" for label, state in not_ready.items())
            _stop(
                f"unique constraint not ready in {config.REFERENCE_GRAPH} ({states}) — "
                "run bootstrap_schema.sh first"
            )
        time.sleep(0.1)


catalog = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
locales, products = catalog["locales"], catalog["products"]

sold = [(p["name"], p["category"], p["price"]) for p in products]
if sold != CATALOG:
    differing = [row for row in sold if row not in CATALOG] + [
        row for row in CATALOG if row not in sold
    ]
    _stop(
        "names, categories or prices in the catalog file differ from this script's CATALOG: "
        f"{differing or 'same products, other order'}"
    )

rows = []
for product in products:
    product_id = _check_id(product["productId"])
    if sorted(product["text"]) != sorted(locales):
        _stop(f"{product_id} has texts in {sorted(product['text'])}, expected {sorted(locales)}")
    rows.append(
        {
            "productId": product_id,
            "name": product["name"],
            "nameNormalized": normalize_name(product["name"]),
            "category": product["category"],
            "categoryNormalized": normalize_name(product["category"]),
            "price": product["price"],
            # Always present, null where a product has none: SET to null removes it.
            "badge": product.get("badge"),
            "featuredRank": product.get("featuredRank"),
            "relatedIds": product["relatedIds"],
            "texts": [
                {
                    "productTextId": _check_id(f"{product_id}:{locale}"),
                    "locale": locale,
                    "categoryLabel": text["categoryLabel"],
                    "tagline": text["tagline"],
                    "description": text["description"],
                    "specs": json.dumps(text["specs"], ensure_ascii=False),
                    "imageAlt": text["imageAlt"],
                }
                for locale, text in product["text"].items()
            ],
        }
    )

# The MERGE would write one product over the other.
ids = [row["productId"] for row in rows]
repeated = sorted({product_id for product_id in ids if ids.count(product_id) > 1})
if repeated:
    _stop(f"the catalog file has more than one product with the id {', '.join(repeated)}")

graph = db.reference_graph(db.connect())
_wait_for_constraints(graph)

result = graph.query(
    """
    UNWIND $rows AS row
    MERGE (p:Product {productId: row.productId})
    SET p.name = row.name, p.nameNormalized = row.nameNormalized,
        p.category = row.category, p.categoryNormalized = row.categoryNormalized,
        p.price = row.price, p.badge = row.badge,
        p.featuredRank = row.featuredRank, p.relatedIds = row.relatedIds
    WITH p, row
    UNWIND row.texts AS tx
    MERGE (t:ProductText {productTextId: tx.productTextId})
    SET t.productId = row.productId, t.locale = tx.locale,
        t.categoryLabel = tx.categoryLabel, t.tagline = tx.tagline,
        t.description = tx.description, t.specs = tx.specs, t.imageAlt = tx.imageAlt
    MERGE (p)-[:HAS_TEXT]->(t)
    RETURN count(DISTINCT p) AS products, count(DISTINCT t) AS texts
    """,
    {"rows": rows},
)
written = tuple(result.result_set[0])
expected = (len(rows), len(rows) * len(locales))
print(f"  {written[0]} products and {written[1]} texts written")
if written != expected:
    sys.exit(
        f"ERROR: expected {expected[0]} products and {expected[1]} texts — "
        "a product in the catalog file has no texts, or two texts share an id"
    )
PY

echo ""
echo "Catalog seeded. Verify with:"
echo "  ./scripts/verify_catalog.sh"
