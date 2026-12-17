"""``ccg.embedded.parse`` (P3 plan §3.1, step A2). Every query text here is synthetic."""
import pytest

from ccg.embedded import UNPARSED, parse

U = "\x00"  # ccg.packrt.httpkey.UNKNOWN
V = "\x01"  # ccg.packrt.httpkey.UNKNOWN_VALUE


def facts(text, language="cypher"):
    """The result as a set of ``"<access> <key>"`` strings."""
    result = parse(text, language)
    assert result is not UNPARSED, text
    assert all(kind == "data_entity" for kind, _, _ in result)
    return {f"{access} {key}" for _, key, access in result}


def expect(*items):
    """``"r label:A"``, ``"w rel:B"``, ``"d table:c"``; ``?`` is ``data:unresolved``."""
    verbs = {"r": "reads", "w": "writes", "d": "defines"}
    return {f"{verbs[v]} {'data:unresolved' if k == '?' else k}" for v, k in (i.split(" ", 1) for i in items)}


CYPHER = [
    # reads
    ("MATCH (n:Widget) RETURN n", ["r label:Widget"]),
    ("match (n:Widget) return n", ["r label:Widget"]),
    ("MATCH (a:Widget)-[r:OWNS]->(b:Gadget) RETURN r", ["r label:Widget", "r rel:OWNS", "r label:Gadget"]),
    ("MATCH (a:Widget)<-[:OWNS|:HOLDS*1..3]-(b) RETURN b", ["r label:Widget", "r rel:OWNS", "r rel:HOLDS"]),
    ("MATCH (a:Widget:Gadget) RETURN a", ["r label:Widget", "r label:Gadget"]),
    ("MATCH (a:Widget|Gadget) RETURN a", ["r label:Widget", "r label:Gadget"]),
    ("OPTIONAL MATCH (a:`Odd Name`) RETURN a", ["r label:Odd Name"]),
    ("MATCH (n) WHERE n:Widget RETURN n", ["r label:Widget"]),
    ("MATCH (n:Widget) WHERE (n)-[:OWNS]->() RETURN [x IN n.l WHERE x:Gadget | x.name]",
     ["r label:Widget", "r rel:OWNS", "r label:Gadget"]),
    ("MATCH (n:Widget {name: 'a:Fake', k: $k}) RETURN {total: count(n)}, n.l[0..2]", ["r label:Widget"]),
    ("MATCH (n:Widget) // (x:Fake)\n /* (y:Fake) */ RETURN n", ["r label:Widget"]),
    ("MATCH (n:Widget) WHERE n.name STARTS WITH 'a' RETURN n.set, n.delete AS create", ["r label:Widget"]),
    ("CALL { MATCH (n:Widget) RETURN n } RETURN n", ["r label:Widget"]),
    ("CYPHER id=1 MATCH (n:Widget) RETURN n", ["r label:Widget"]),
    # writes
    ("CREATE (n:Widget {id: $id})", ["w label:Widget"]),
    ("MERGE (n:Widget {id: 1}) ON CREATE SET n.a = 1 ON MATCH SET n.b = 2", ["w label:Widget"]),
    ("MATCH (a:Widget), (b:Gadget) CREATE (a)-[:OWNS]->(b)", ["r label:Widget", "r label:Gadget", "w rel:OWNS"]),
    ("MATCH (n:Widget) SET n.name = 'x' RETURN n", ["r label:Widget", "w label:Widget"]),
    ("MATCH (n:Widget) SET n += $props", ["r label:Widget", "w label:Widget"]),
    ("MATCH (n:Widget) SET n:Hidden", ["r label:Widget", "w label:Widget", "w label:Hidden"]),
    ("MATCH (n:Widget) REMOVE n:Hidden", ["r label:Widget", "w label:Widget", "w label:Hidden"]),
    ("MATCH (n:Widget) REMOVE n.name", ["r label:Widget", "w label:Widget"]),
    ("MATCH (a:Widget)-[r:OWNS]->(b:Gadget) DELETE r",
     ["r label:Widget", "r rel:OWNS", "r label:Gadget", "w rel:OWNS"]),
    ("MATCH (n:Widget) DETACH DELETE n", ["r label:Widget", "w label:Widget"]),
    ("MATCH (n:Widget) WITH n AS m SET m.a = 1", ["r label:Widget", "w label:Widget"]),
    ("MATCH p = (a:Widget)-[:OWNS]->() DELETE p",
     ["r label:Widget", "r rel:OWNS", "w label:Widget", "w rel:OWNS"]),
    ("MATCH (n:Widget) FOREACH (x IN [1] | SET n.a = x)", ["r label:Widget", "w label:Widget"]),
    ("MATCH (n:Widget) SET n.c = size([(n)-[:OWNS]->(m:Gadget) | m])",
     ["r label:Widget", "w label:Widget", "r rel:OWNS", "r label:Gadget"]),
    # define
    ("CREATE INDEX FOR (n:Widget) ON (n.name)", ["d label:Widget"]),
    ("CREATE INDEX ON :Widget(name)", ["d label:Widget"]),
    ("CREATE VECTOR INDEX FOR (n:Widget) ON (n.e) OPTIONS {dimension: 4}", ["d label:Widget"]),
    ("CREATE FULLTEXT INDEX FOR ()-[r:OWNS]-() ON (r.note)", ["d rel:OWNS"]),
    ("DROP INDEX ON :Widget(name)", ["w label:Widget"]),
    # procedures that name their entity in a string
    ("CALL db.idx.fulltext.queryNodes('Widget', $q) YIELD node RETURN node", ["r label:Widget"]),
    ("CALL db.idx.vector.queryRelationships('OWNS', 'e', 3, vecf32($v)) YIELD relationship RETURN 1", ["r rel:OWNS"]),
    ("CALL db.idx.fulltext.createNodeIndex({label: 'Widget'}, 'name')", ["d label:Widget"]),
    ("CALL db.idx.fulltext.drop('Widget')", ["w label:Widget"]),
    ("CALL db.idx.fulltext.queryNodes($label, $q) YIELD node RETURN node", ["r ?"]),
    # nothing to name
    ("RETURN 1", []),
    ("CALL db.labels()", []),
]


@pytest.mark.parametrize("text,expected", CYPHER, ids=[t for t, _ in CYPHER])
def test_cypher(text, expected):
    assert facts(text) == expect(*expected)


INTERPOLATED = [
    # a value position leaves the site readable
    (f"MATCH (n:Widget {{id: '{V}'}}) RETURN n", ["r label:Widget"]),
    (f"MATCH (n:Widget {{id: {V}}}) WHERE n.a = {V} AND {V} RETURN {V} LIMIT {V}", ["r label:Widget"]),
    (f"MATCH (n:Widget) WHERE n.id IN [{V}, {U}] RETURN n SKIP {U}", ["r label:Widget"]),
    (f"MATCH ({V}:Widget)-[:OWNS*1..{V}]->() RETURN 1", ["r label:Widget", "r rel:OWNS"]),
    ("MATCH (n:Widget) RETURN n LIMIT {limit}", ["r label:Widget"]),
    ("MATCH (n:Widget) RETURN n LIMIT %s", ["r label:Widget"]),
    # an unreadable name: the site is on data:unresolved, by its verb
    (f"MATCH (n:{V}) RETURN n", ["r ?"]),
    ("MATCH (n:{label}) RETURN n", ["r ?"]),
    ("MATCH (n:{}) RETURN n", ["r ?"]),
    ("MATCH (n:%s) RETURN n", ["r ?"]),
    ('MATCH (n:"${LABEL}") RETURN n', ["r ?"]),
    ("MATCH (n:$LABEL) RETURN n", ["r ?"]),
    (f"MATCH (n:Widget_{V}) RETURN n", ["r ?"]),
    (f"MATCH (n:{V}_v2) RETURN n", ["r ?"]),
    (f"MATCH (n:`Widget {V}`) RETURN n", ["r ?"]),
    (f"MATCH ()-[r:{V}]->() RETURN r", ["r ?"]),
    (f"MATCH ()-[r{V}]->() RETURN r", ["r ?"]),
    (f"MATCH (n{V}) RETURN n", ["r ?"]),
    (f"CREATE (n:{V})", ["w ?"]),
    (f"MERGE (n:{V} {{id: 1}})", ["w ?"]),
    (f"CREATE INDEX FOR (n:{V}) ON (n.a)", ["w ?"]),
    (f"MATCH (n:{V}) DETACH DELETE n", ["r ?", "w ?"]),
    # the readable names of a partly readable query are kept
    (f"MATCH (a:{V})-[:OWNS]->(b:Gadget) RETURN b", ["r ?", "r rel:OWNS", "r label:Gadget"]),
    # an unknown fragment: the verb is known only next to its clause keyword
    (f"MATCH {V} RETURN 1", ["r ?"]),
    (f"CREATE {V}", ["w ?"]),
    (f"MATCH (a:Widget)-[:OWNS]->{V} RETURN a", ["r label:Widget", "r rel:OWNS", "r ?"]),
    (f"MATCH (a:Widget), {V} RETURN a", ["r label:Widget", "r ?"]),
    (f"CREATE (:Widget) {V}", ["w label:Widget", "r ?", "w ?"]),
    (f"MATCH (n:Widget) WHERE n.a = 1 {V} RETURN n", ["r label:Widget", "r ?", "w ?"]),
    ("MATCH (n:Widget) {extra} RETURN n", ["r label:Widget", "r ?", "w ?"]),
    (f"{V} MATCH (n:Widget) RETURN n", ["r label:Widget", "r ?", "w ?"]),
    (f"MATCH (n:Widget) SET {V}", ["r label:Widget", "w ?"]),
    (f"MATCH (n:Widget) SET n.a = 1, {V} = 2", ["r label:Widget", "w label:Widget", "w ?"]),
    ("MATCH (n:Widget) WHERE n.a = 'open RETURN n", ["r label:Widget", "r ?", "w ?"]),
]


@pytest.mark.parametrize("text,expected", INTERPOLATED, ids=[repr(t) for t, _ in INTERPOLATED])
def test_cypher_interpolated(text, expected):
    assert facts(text) == expect(*expected)


UNLABELLED = [
    ("MATCH (n) RETURN n", ["r ?"]),
    ("MATCH (n) DETACH DELETE n", ["r ?", "w ?"]),
    ("MERGE (n {id: 1})", ["w ?"]),
    ("MATCH (a:Widget)-[r]->(b) DELETE r", ["r label:Widget", "w ?"]),
    ("MATCH (a:Widget)-->(b) SET b.seen = true", ["r label:Widget", "w ?"]),
    # a later clause that only reuses a labelled variable names nothing new and is not in doubt
    ("MATCH (a:Widget) MATCH (a)-->(b) RETURN b", ["r label:Widget"]),
]


@pytest.mark.parametrize("text,expected", UNLABELLED, ids=[t for t, _ in UNLABELLED])
def test_cypher_entity_not_written_in_the_text(text, expected):
    assert facts(text) == expect(*expected)


SQL = [
    ("SELECT * FROM widgets", ["r table:widgets"]),
    ("select w.a from Public.Widgets w join gadgets AS g on g.id = w.id", ["r table:widgets", "r table:gadgets"]),
    ('SELECT 1 FROM widgets w, "Gadgets" g WHERE w.id = g.id', ["r table:widgets", "r table:Gadgets"]),
    ("SELECT * FROM (SELECT a FROM widgets) t WHERE a IN (SELECT a FROM gadgets)",
     ["r table:widgets", "r table:gadgets"]),
    ("WITH recent AS (SELECT * FROM widgets) SELECT * FROM recent", ["r table:widgets"]),
    ("SELECT extract(year FROM made_at), trim(both ' ' FROM name) FROM widgets", ["r table:widgets"]),
    ("SELECT * FROM generate_series(1, 3)", []),
    ("SELECT * FROM widgets WHERE a IS DISTINCT FROM b FOR UPDATE", ["r table:widgets"]),
    ("SELECT 1 -- from fake\n /* join fake */ FROM widgets WHERE a = 'from fake'", ["r table:widgets"]),
    ("INSERT INTO widgets (a) VALUES (1)", ["w table:widgets"]),
    ("INSERT OR REPLACE INTO widgets SELECT * FROM gadgets", ["w table:widgets", "r table:gadgets"]),
    ("INSERT INTO widgets (a) VALUES (1) ON CONFLICT (a) DO UPDATE SET a = 2", ["w table:widgets"]),
    ("UPDATE widgets SET a = 1 WHERE b = 2", ["w table:widgets"]),
    ("DELETE FROM widgets WHERE a = 1", ["w table:widgets"]),
    ("SELECT a FROM widgets; UPDATE widgets SET a = 1", ["r table:widgets", "w table:widgets"]),
    ("TRUNCATE TABLE widgets", ["w table:widgets"]),
    ("ALTER TABLE widgets ADD COLUMN b int", ["w table:widgets"]),
    ("DROP TABLE IF EXISTS widgets, gadgets", ["w table:widgets", "w table:gadgets"]),
    ("CREATE TABLE IF NOT EXISTS widgets (id int REFERENCES g(id) ON DELETE SET NULL ON UPDATE CASCADE)",
     ["d table:widgets"]),
    ("CREATE UNIQUE INDEX IF NOT EXISTS ix_a ON widgets (a)", ["d table:widgets"]),
    ("SELECT 1", []),
    ("BEGIN", []),
    # interpolated
    (f"SELECT {V} FROM widgets WHERE a = '{V}' LIMIT {V}", ["r table:widgets"]),
    (f"UPDATE widgets SET {V} WHERE id = {V}", ["w table:widgets"]),
    (f"INSERT INTO widgets ({V}) VALUES ({V}, {V})", ["w table:widgets"]),
    (f"SELECT * FROM {V}", ["r ?"]),
    ("SELECT * FROM {table}", ["r ?"]),
    (f"SELECT * FROM widgets_{V}", ["r ?"]),
    (f"SELECT * FROM widgets, {V}", ["r table:widgets", "r ?"]),
    (f"DELETE FROM {V}", ["w ?"]),
    (f"INSERT INTO {V} VALUES (1)", ["w ?"]),
    (f"CREATE TABLE {V} (a int)", ["w ?"]),
    (f"SELECT * FROM widgets {V}", ["r table:widgets", "r ?", "w ?"]),
    (f"{V} SELECT * FROM widgets", ["r table:widgets", "r ?", "w ?"]),
]


@pytest.mark.parametrize("text,expected", SQL, ids=[repr(t) for t, _ in SQL])
def test_sql(text, expected):
    assert facts(text, "sql") == expect(*expected)


@pytest.mark.parametrize("language", ["cypher", "sql"])
@pytest.mark.parametrize("text", [
    "", "hello world", "Widget", "create account", "Please match the values", "select-none",
    "match found: (n:Widget)", "MATCHES", "https://example.invalid/from/here",
])
def test_a_literal_holding_no_query_clause_is_ignored(text, language):
    assert parse(text, language) == ()


@pytest.mark.parametrize("language", ["cypher", "sql"])
@pytest.mark.parametrize("text", [V, U, f"{V}{V}", f" {V} LIMIT 1", "{query}", "%s", '"$Q"', f"prefix {V}"])
def test_an_unknown_text_is_unparsed(text, language):
    assert parse(text, language) is UNPARSED


def test_the_result_is_sorted_and_has_no_duplicates():
    result = parse("MATCH (b:Zed) MATCH (a:Ant) MATCH (c:Zed) RETURN a", "cypher")
    assert result == (("data_entity", "label:Ant", "reads"), ("data_entity", "label:Zed", "reads"))


def test_an_unsupported_language_is_refused():
    with pytest.raises(ValueError):
        parse("MATCH (n:Widget) RETURN n", "gremlin")


@pytest.mark.parametrize("language", ["cypher", "sql"])
def test_a_large_hostile_text_terminates(language):
    for piece in ("(", "[", "{", "'", "/*", "${", "%(", "MATCH (", "FROM a, "):
        parse("MATCH (n) " + piece * 20000, language)
        parse("SELECT " + piece * 20000, language)
