"""C-1001 P3 A4b: ``DEFINED_BY`` schema facts (``.sql`` files and index / ``CREATE TABLE`` query sites) and env ``WRITES`` from config files,
over the real shell and config extractors, the graph-clients-shell pack and the row builder. Names are invented."""
from __future__ import annotations

from pathlib import Path

import pytest

import test_build_dispatch as BD
from ccg import atrest, build, bundle, embedded, ids, rulepack, units
from ccg.assemble import rows as R
from ccg.linker import Links
from ccg.packrt import run_packs

CPG = Path(__file__).resolve().parent.parent
PACK_DIR = CPG / "packs" / "graph-clients-shell"
SECRET = "hunter2-value"

FILES = {
    "db/schema.sql": "-- seed\nCREATE TABLE widgets (\n    id INTEGER PRIMARY KEY\n);\n\nCREATE INDEX ix ON widgets (id);\n"
                     "ALTER TABLE gadgets ADD COLUMN n INT;\n",
    "scripts/index.sh": '#!/bin/sh\nredis-cli GRAPH.QUERY g "CREATE INDEX FOR (n:Anvil) ON (n.id)"\n',
    "compose.yaml": f"services:\n  api:\n    environment:\n      WIDGET_URL: http://api:8000\n      WIDGET_MODE: {SECRET}\n"
                    f"  job:\n    environment:\n      - JOB_DEPTH={SECRET}\n      - JOB_PASSTHROUGH\n",
    "Dockerfile": f"FROM scratch\nENV IMAGE_FLAG={SECRET}\nARG BUILD_ONLY=1\n",
    ".env": f"export LOCAL_TOKEN={SECRET}\n",
    "tools.env": "TOOL_ROOT=/srv\n",
    ".env.example": "SAMPLE_PORT=1\n",
    ".mcp.json": '{"mcpServers": {"w": {"command": "run", "env": {"MCP_WIDGET": "' + SECRET + '"}}}}\n',
    "settings.yaml": "environment:\n  NOT_A_WRITER: 1\n",
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("a4b")
    repo, sha = BD.make_repo(tmp / "repo", FILES)
    (tmp / "work").mkdir(mode=0o700)
    found = [units.Unit(ids.unit_id("r", p, lang), "r", p, lang)
             for p in FILES if (lang := units.classify_file(p, lambda: b"")) is not None]
    ctx = build.BuildContext(root=tmp / "work", keys_root=tmp / "keys", built_at="2026-01-01T00:00:00Z", units=tuple(found))
    bundles = []
    for u in found:
        r = build.build_unit(u, repo, sha, "sys1", ctx)
        assert r.ok, (u.rootPath, r.fail_reason)
        bundles.append(bundle.loads(atrest.read_bundle("sys1", u.unitId, sha, ctx.root)))
    pack = rulepack.load_pack(PACK_DIR / "pack.yaml")
    rows = R.build_rows(bundles, Links([], [], {}), run_packs(bundles, [pack]), system="sys1", packs=[pack],
                        audit_dir=tmp / "audit", pack_dirs={pack["id"]: PACK_DIR})
    return bundles, rows


def records(bundles, kind):
    return [r for b in bundles for r in b if r["type"] == kind]


def definitions(rows):
    """``{key: [(path, line, ord, status, reason)]}`` of the ``DEFINED_BY`` edges."""
    points = {n["cpId"]: n["keyNorm"] for n in rows.nodes["ContractPoint"]}
    entries = {n["entryId"]: n for n in rows.nodes["SchemaEntry"]}
    out: dict = {}
    for e in rows.edges[("ContractPoint", "DEFINED_BY", "SchemaEntry")]:
        n, p = entries[e["t"]], e["p"]
        out.setdefault(points[e["s"]], []).append((n["path"], n["line"], p["ord"], p["status"], p["reason"]))
    return out


def writers(rows):
    """``{env key: {(path, status)}}`` of the config ``WRITES`` edges."""
    points = {n["cpId"]: n for n in rows.nodes["ContractPoint"]}
    entries = {n["entryId"]: n for n in rows.nodes["ConfigEntry"]}
    out: dict = {}
    for e in rows.edges[("ConfigEntry", "WRITES", "ContractPoint")]:
        assert points[e["t"]]["kind"] == "env_var"
        out.setdefault(points[e["t"]]["keyNorm"], set()).add((entries[e["s"]]["path"], e["p"]["status"]))
    return out


def test_a_sql_file_and_an_index_statement_give_their_defined_by_edges(built):
    assert definitions(built[1]) == {
        "table:widgets": [("db/schema.sql", 2, 0, "confirmed", "key-match")],       # the index on it is the same file and object
        "table:gadgets": [("db/schema.sql", 7, 0, "confirmed", "key-match")],
        "label:Anvil": [("scripts/index.sh", 2, 0, "confirmed", "key-match")],
    }


def test_the_sql_file_is_a_schema_file_with_one_record_per_object(built):
    assert {(r["objectKey"], r["op"], r["line"]) for r in records(built[0], "schemaEntry")} == {
        ("table:widgets", "create", 2), ("table:gadgets", "alter", 7)}
    assert [r["kind"] for r in records(built[0], "file") if r["path"] == "db/schema.sql"] == ["schema"]


def test_config_entries_write_the_environment_names_they_set(built):
    assert writers(built[1]) == {
        "env:WIDGET_URL": {("compose.yaml", "confirmed")}, "env:WIDGET_MODE": {("compose.yaml", "confirmed")},
        "env:JOB_DEPTH": {("compose.yaml", "confirmed")}, "env:JOB_PASSTHROUGH": {("compose.yaml", "confirmed")},
        "env:IMAGE_FLAG": {("Dockerfile", "confirmed")}, "env:LOCAL_TOKEN": {(".env", "confirmed")},
        "env:TOOL_ROOT": {("tools.env", "confirmed")}, "env:SAMPLE_PORT": {(".env.example", "possible")},
        "env:MCP_WIDGET": {(".mcp.json", "confirmed")},
    }


def test_no_value_reaches_the_rows(built):
    assert SECRET.encode() not in R.canonical_rows(built[1])


# -- names that are not names ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt, key_path, reason", [
    ("compose", "services.api.environment[0]", "env-name-unreadable"),
    ("env", '["a.b"]', "env-name-unreadable"),
    ("env", "MIIEvQIBADANBgkqhkiG9w0BAQEF", "env-name-screened"),
    ("env", "N" + "_N" * 2100, "cp-unindexable"),
], ids=["unkeyed-list", "dotted", "token-shaped", "over-long"])
def test_an_odd_name_is_counted_and_never_stored(fmt, key_path, reason):
    b = R._Builder()
    R._env_write(b, {"id": "e" * 32, "format": fmt, "keyPath": key_path, "example": False})
    assert b.rows.dropped == {reason: 1} and not b.rows.edges and not b.rows.nodes


# -- the SQL reader -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, want", [
    ("CREATE TABLE IF NOT EXISTS app.Widgets (id INT)", [("table:widgets", "create", 1)]),
    ("CREATE OR REPLACE VIEW v AS SELECT * FROM widgets", [("table:v", "create", 1)]),
    ("CREATE UNIQUE INDEX i\n  ON widgets (id);", [("table:widgets", "create", 2)]),
    ("ALTER TABLE a RENAME TO b;", [("table:a", "rename", 1), ("table:b", "rename", 1)]),
    ("ALTER TABLE a RENAME COLUMN x TO y;", [("table:a", "alter", 1)]),
    ("DROP TABLE IF EXISTS a, b;", [("table:a", "drop", 1), ("table:b", "drop", 1)]),
    ("INSERT INTO a VALUES (1); SELECT * FROM b; -- CREATE TABLE c (x)", []),
    ("CREATE TABLE {name} (id INT);", [(None, "create", 1)]),
    ("CREATE TABLE a (x INT);\n'open\nCREATE TABLE b (x INT);", [("table:a", "create", 1), (None, "create", 2)]),
])
def test_schema_objects(text, want):
    assert embedded.schema_objects(text) == want


def test_the_fixture_schema_file_and_compose_file_are_extracted():
    from extractors.config.extract import extract_config

    fx = CPG / "fixtures" / "system1" / "fx-svc"
    result = extract_config("fx-svc", {p: (fx / p).read_bytes() for p in ("db/schema.sql", "deploy/compose.yaml")}, key=bytes(32))
    assert [(r["objectKey"], r["line"]) for r in result.records if r["type"] == "schemaEntry"] == [("table:orders", 1)]
    b = R._Builder()
    for r in result.records:
        if r["type"] == "configEntry":
            R._env_write(b, r)
    assert {n["keyNorm"] for n in b.rows.nodes["ContractPoint"]} == {"env:VITE_API_BASE", "env:VITE_JOB_BASE", "env:FX_SVC_URL"}
