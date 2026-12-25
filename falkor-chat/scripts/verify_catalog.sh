#!/usr/bin/env bash
# verify_catalog.sh — check that the reference graph holds exactly the product catalog
# of scripts/data/catalog.json, as scripts/seed_catalog.sh writes it.
#
# Usage:
#   ./scripts/verify_catalog.sh
#
# ⚠️ STRICTLY READ-ONLY (mirrors verify_workflows.sh's posture) — GRAPH.RO_QUERY
# only, never GRAPH.QUERY. When something differs it says what, and exits non-zero;
# repairing it is the operator's decision, not this script's.
#
# Checks: every product and every text of the file is there with exactly the file's
# values and no other property, each text hangs from its own product only, and there is
# no `Product` or `ProductText` the file does not have.
#
# Exit 0 = all green. Exit 1 = any difference.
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

echo "── verifying product catalog in ${FALKORCHAT_REFERENCE_GRAPH:-reference} ──"

FALKORDB_HOST="$HOST" FALKORDB_PORT="$PORT" \
"$VENV_PY" - "$CATALOG_FILE" <<'PY'
import json
import sys
from pathlib import Path

from redis.exceptions import ResponseError

from falkorchat import db
from falkorchat.extraction import normalize_name

catalog = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

# The expected nodes are derived here from the file, not shared with seed_catalog.sh, so
# a fault in how the seed builds its rows shows up as a difference.
expected_products, expected_texts = {}, {}
for product in catalog["products"]:
    product_id = product["productId"]
    expected_products[product_id] = {
        "productId": product_id,
        "name": product["name"],
        "nameNormalized": normalize_name(product["name"]),
        "category": product["category"],
        "categoryNormalized": normalize_name(product["category"]),
        "price": product["price"],
        "relatedIds": product["relatedIds"],
        **{key: product[key] for key in ("badge", "featuredRank") if key in product},
    }
    for locale in catalog["locales"]:
        text = product["text"][locale]
        expected_texts[f"{product_id}:{locale}"] = {
            "productTextId": f"{product_id}:{locale}",
            "productId": product_id,
            "locale": locale,
            **text,
        }

graph = db.reference_graph(db.connect())
try:
    product_nodes = [row[0].properties for row in graph.ro_query("MATCH (p:Product) RETURN p").result_set]
    text_rows = graph.ro_query(
        "MATCH (t:ProductText) OPTIONAL MATCH (p)-[:HAS_TEXT]->(t) "
        "RETURN t, collect(p.productId)"
    ).result_set
except ResponseError as exc:
    print(f"  cannot read the graph: {exc}")
    print("\nRESULT: FAIL\n\nCreate and seed it:")
    print("  ./scripts/bootstrap_schema.sh && ./scripts/seed_catalog.sh")
    sys.exit(1)

differences = []


def compare(kind, expected, actual):
    """`expected` and `actual` map an id to a node's properties."""
    for node_id in expected.keys() - actual.keys():
        differences.append(f"{kind} {node_id}: missing from the graph")
    for node_id in actual.keys() - expected.keys():
        differences.append(f"{kind} {node_id}: in the graph but not in the catalog file")
    for node_id in expected.keys() & actual.keys():
        want, have = expected[node_id], actual[node_id]
        for key in sorted(want.keys() | have.keys()):
            if want.get(key) != have.get(key):
                differences.append(
                    f"{kind} {node_id}: {key} is {have.get(key)!r}, expected {want.get(key)!r}"
                )


def parsed_specs(properties):
    """The graph stores `specs` as a JSON string; an unreadable one stays as it is."""
    try:
        return {**properties, "specs": json.loads(properties["specs"])}
    except (KeyError, TypeError, ValueError):
        return properties


for kind, count, expected in (
    ("Product", len(product_nodes), len(expected_products)),
    ("ProductText", len(text_rows), len(expected_texts)),
):
    print(f"  {kind} count : {count} (expected {expected})")
    if count != expected:
        differences.append(f"{kind} count is {count}, expected {expected}")

compare("Product", expected_products, {p.get("productId"): p for p in product_nodes})
compare(
    "ProductText",
    expected_texts,
    {t.properties.get("productTextId"): parsed_specs(t.properties) for t, _ in text_rows},
)
for text, owners in text_rows:
    product_id = text.properties.get("productId")
    if owners != [product_id]:
        text_id = text.properties.get("productTextId")
        differences.append(
            f"ProductText {text_id}: HAS_TEXT comes from {owners}, expected [{product_id!r}]"
        )

if differences:
    print(f"\n  {len(differences)} difference(s):")
    for difference in sorted(differences):
        print(f"    - {difference}")
    print("\nRESULT: FAIL\n")
    print("Re-seed it with ./scripts/seed_catalog.sh. If a difference remains after that, remove")
    print("it by hand: the seed never deletes content that is not in the file.")
    sys.exit(1)

print(f"\nRESULT: OK — {len(product_nodes)} products and {len(text_rows)} texts match the file")
PY
