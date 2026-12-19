"""``ccg.embedded.isolations`` (docs/plans/connected-code-graph-p3-a8-join.md §3.1, §5 fixtures). Every name here is synthetic.

``isolations(text, "cypher")`` returns the set of ``(read key, write key)`` pairs that the Cypher semantics prove independent,
or ``None`` for "no claim" (everything linked). A missing pair means linked.
"""
import pytest

import isolation as embedded  # the spike module stands where ``ccg.embedded`` did
from ccg.embedded import UNRESOLVED_KEY, parse
from isolation import isolations, isolations_across
from ccg.packrt.httpkey import UNKNOWN, UNKNOWN_VALUE

A, B, M, U, X = "label:A", "label:B", "label:M", "label:U", "rel:X"

# one anchor u, an optional read of A hanging off it, collapsed by u: the shape the rule exists for
BASE = "MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) "
COLLAPSED = BASE + "WITH u, collect(a) AS xs "


def pairs(text, language="cypher"):
    return isolations(text, language)


def isolated(text, read, write):
    found = pairs(text)
    assert found is not None, text
    return (read, write) in found


def linked(text, read, write):
    return not isolated(text, read, write)


# ---- 1. the plain linked shapes ---------------------------------------------------------------------------------------------

def test_a_mandatory_read_before_a_write_is_linked():
    assert pairs("MATCH (a:A) CREATE (:B)") == frozenset()


def test_the_same_pattern_read_and_written_is_linked():
    assert linked("MATCH (a:A) SET a.k = 1", A, A)


def test_a_keyless_aggregation_is_linked():
    assert linked("OPTIONAL MATCH (a:A) WITH collect(a) AS xs CREATE (:B)", A, B)


def test_an_optional_read_with_no_collapse_is_linked():
    assert linked(BASE + "CREATE (:B)", A, B)


def test_a_write_using_a_newly_bound_variable_is_linked():
    assert linked(BASE + "CREATE (:B {k: a.k})", A, B)


# ---- 2. unlinked and collapsed -----------------------------------------------------------------------------------------------

def test_an_optional_read_collapsed_by_an_untainted_key_is_isolated_from_a_write_on_the_key():
    assert pairs(COLLAPSED + "CREATE (:B {k: u.k})") == frozenset({(A, B), (X, B)})


def test_the_mandatory_anchor_stays_linked_in_the_same_statement():
    assert linked(COLLAPSED + "CREATE (:B {k: u.k})", U, B)


def test_a_write_using_the_collected_list_is_linked():
    assert linked(COLLAPSED + "CREATE (:B {k: size(xs)})", A, B)


def test_a_write_using_the_aggregated_row_count_is_linked():
    assert linked(BASE + "WITH u, count(*) AS n CREATE (:B {k: n})", A, B)


def test_with_distinct_over_untainted_columns_collapses():
    assert isolated(BASE + "WITH DISTINCT u CREATE (:B {k: u.k})", A, B)


def test_with_distinct_over_a_tainted_column_is_linked():
    assert linked(BASE + "WITH DISTINCT a, u CREATE (:B {k: u.k})", A, B)


def test_a_collapse_keyed_on_a_tainted_variable_is_linked():
    assert linked(BASE + "WITH u, a, count(*) AS n CREATE (:B {k: u.k})", A, B)


def test_an_aggregate_over_untainted_data_after_the_collapse_stays_untainted():
    assert isolated(COLLAPSED + "WITH u, count(*) AS n CREATE (:B {k: n})", A, B)


# ---- 3. grain ---------------------------------------------------------------------------------------------------------------

def test_a_later_aggregation_keyed_on_a_tainted_output_and_its_determinant_is_isolated():
    assert isolated(COLLAPSED + "WITH u, xs, count(*) AS n CREATE (:B {k: u.k})", A, B)


def test_a_later_aggregation_keyed_on_a_tainted_output_without_its_determinant_is_linked():
    assert linked(COLLAPSED + "WITH xs, count(*) AS n CREATE (:B)", A, B)


def test_a_key_set_that_does_not_determine_the_tainted_key_is_linked():
    text = ("MATCH (u:U) MATCH (w:W) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, w, collect(a) AS xs "
            "WITH w, xs, count(*) AS n CREATE (:B {k: w.k})")
    assert linked(text, A, B)


def test_a_key_set_that_does_determine_it_with_two_keys_is_isolated():
    text = ("MATCH (u:U) MATCH (w:W) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, w, collect(a) AS xs "
            "WITH u, w, xs, count(*) AS n CREATE (:B {k: w.k})")
    assert isolated(text, A, B)


def test_a_tainted_key_expression_over_a_determined_output_is_isolated():
    assert isolated(COLLAPSED + "WITH u, size(xs) AS c, count(*) AS n CREATE (:B {k: u.k})", A, B)


def test_a_dropped_key_that_is_a_function_of_a_kept_key_does_not_matter():
    base = "MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, u.k AS kk, collect(a) AS xs "
    assert isolated(base + "WITH u, xs, count(*) AS n CREATE (:B {k: u.k})", A, B)
    assert linked(base.replace("u, u.k AS kk", "u.k AS kk") + "WITH xs, count(*) AS n CREATE (:B)", A, B)


def test_a_renamed_determinant_is_linked():
    assert linked(COLLAPSED + "WITH u AS v, xs, count(*) AS n CREATE (:B)", A, B)


# ---- 4. downstream row selection and multiplicity ---------------------------------------------------------------------------

def test_unwinding_the_collected_list_before_a_write_is_linked():
    assert linked(COLLAPSED + "UNWIND xs AS x CREATE (:B)", A, B)


def test_unwinding_an_untainted_list_is_isolated():
    assert isolated(COLLAPSED + "UNWIND [1, 2] AS x CREATE (:B {k: x})", A, B)


def test_order_by_a_tainted_expression_with_limit_is_linked():
    assert linked(COLLAPSED + "ORDER BY size(xs) LIMIT 1 CREATE (:B)", A, B)


def test_order_by_an_untainted_expression_with_limit_is_isolated():
    assert isolated(COLLAPSED + "ORDER BY u.k LIMIT 1 CREATE (:B)", A, B)


def test_a_tainted_limit_expression_is_linked():
    assert linked(COLLAPSED + "LIMIT size(xs) CREATE (:B)", A, B)


def test_a_mandatory_match_using_a_tainted_variable_is_linked():
    assert linked(COLLAPSED + "MATCH (z:M) WHERE size(xs) > 0 CREATE (:B)", A, B)


def test_a_mandatory_match_on_untainted_variables_is_isolated():
    assert isolated(COLLAPSED + "MATCH (z:M {id: u.id}) CREATE (:B)", A, B)


def test_a_with_where_using_a_tainted_variable_is_linked():
    assert linked(COLLAPSED + "WHERE size(xs) > 0 CREATE (:B)", A, B)


def test_a_later_optional_match_using_a_tainted_variable_is_linked():
    assert linked(COLLAPSED + "OPTIONAL MATCH (u)-[:X]->(c:M) WHERE size(xs) > 1 CREATE (:B)", A, B)


def test_a_later_optional_match_on_untainted_variables_is_isolated():
    assert isolated(COLLAPSED + "OPTIONAL MATCH (u)-[:X]->(c:M) WITH u, collect(c) AS cs CREATE (:B)", A, B)


def test_with_star_after_the_collapse_is_linked():
    assert linked(COLLAPSED + "WITH * CREATE (:B)", A, B)


def test_with_star_with_nothing_tainted_in_scope_is_not_a_taint_source():
    assert isolated(COLLAPSED + "WITH u WITH * CREATE (:B {k: u.k})", A, B)


def test_a_return_star_after_the_write_does_not_matter():
    assert isolated(COLLAPSED + "CREATE (:B {k: u.k}) RETURN *", A, B)


def test_a_read_whose_rows_were_filtered_by_a_tainted_where_before_the_collapse_is_linked():
    assert linked(BASE + "WITH u, a WHERE a.k = 1 WITH u, collect(a) AS xs CREATE (:B)", A, B)


# ---- 5. order, and the other write verbs ------------------------------------------------------------------------------------

def test_a_write_before_the_read_is_isolated_and_after_it_linked():
    before = "CREATE (:B) WITH 1 AS one MATCH (a:A) RETURN a"
    after = "MATCH (a:A) WITH a CREATE (:B)"
    assert isolated(before, A, B)
    assert linked(after, A, B)


def test_a_read_and_a_write_in_the_same_clause_are_linked():
    assert linked("MATCH (m:M) SET m.k = size([(m)-->(:A) | 1])", A, M)


def test_merge_after_the_collapse_is_isolated_and_a_tainted_merge_is_linked():
    assert isolated(COLLAPSED + "MERGE (:B {k: u.k})", A, B)
    assert linked(COLLAPSED + "MERGE (:B {k: size(xs)})", A, B)


def test_merge_on_create_set_is_one_clause():
    assert isolated(COLLAPSED + "MERGE (b:B {k: u.k}) ON CREATE SET b.n = 1 ON MATCH SET b.n = 2", A, B)
    assert linked(COLLAPSED + "MERGE (b:B {k: u.k}) ON CREATE SET b.n = size(xs)", A, B)


def test_set_after_the_collapse():
    assert isolated(COLLAPSED + "MATCH (m:M {id: u.id}) SET m.k = 1", A, M)
    assert linked(COLLAPSED + "MATCH (m:M {id: u.id}) SET m.k = size(xs)", A, M)


def test_set_label_and_map_forms():
    assert isolated(COLLAPSED + "MATCH (m:M {id: u.id}) SET m += {k: 1}, m:Tag", A, M)
    assert linked(COLLAPSED + "MATCH (m:M {id: u.id}) SET m = {k: size(xs)}", A, M)


def test_remove_after_the_collapse():
    assert isolated(COLLAPSED + "MATCH (m:M {id: u.id}) REMOVE m.k", A, M)
    assert linked(COLLAPSED + "MATCH (m:M {id: u.id}) REMOVE m.k WITH m, xs MATCH (n:M) WHERE n.id = size(xs) REMOVE n.k", A, M)


def test_delete_after_the_collapse():
    assert isolated(COLLAPSED + "MATCH (m:M {id: u.id}) DELETE m", A, M)
    assert isolated(COLLAPSED + "MATCH (m:M {id: u.id}) DETACH DELETE m", A, M)
    assert linked(COLLAPSED + "MATCH (m:M) WHERE m.id IN xs DETACH DELETE m", A, M)


def test_foreach_with_an_untainted_header_is_isolated():
    assert isolated(COLLAPSED + "FOREACH (i IN u.items | CREATE (:B {k: i}))", A, B)


def test_foreach_with_a_tainted_header_is_linked_even_if_the_body_uses_nothing_tainted():
    assert linked(COLLAPSED + "FOREACH (i IN xs | CREATE (:B))", A, B)


def test_foreach_with_a_tainted_guard_is_linked():
    assert linked(COLLAPSED + "FOREACH (_ IN CASE WHEN size(xs) > 0 THEN [1] ELSE [] END | CREATE (:B))", A, B)


def test_nested_foreach_scopes_the_tainted_header_to_its_own_body():
    text = (COLLAPSED + "FOREACH (_ IN CASE WHEN u.ok THEN [1] ELSE [] END | "
            "CREATE (:B {k: u.k}) FOREACH (x IN xs | CREATE (:M)))")
    assert isolated(text, A, B)
    assert linked(text, A, M)


def test_a_write_before_the_read_inside_one_foreach_body_is_isolated_one_way_only():
    text = "MATCH (u:U) FOREACH (i IN u.items | CREATE (:B) MERGE (m:M {id: i}) SET m.k = size([(m)-->(:A) | 1]))"
    assert isolated(text, A, B)
    assert linked(text, A, M)


# ---- 6. units, and what is never read -----------------------------------------------------------------------------------------

def test_union_branches_are_independent_units():
    text = "MATCH (a:A) RETURN a.k AS k UNION MATCH (u:U) CREATE (:B) RETURN 1 AS k"
    assert isolated(text, A, B)
    assert linked(text, U, B)


def test_union_all_is_the_same():
    assert isolated("MATCH (a:A) RETURN 1 AS k UNION ALL MATCH (u:U) CREATE (:B) RETURN 1 AS k", A, B)


def test_semicolon_statements_are_independent_units():
    text = "MATCH (a:A) RETURN a; MATCH (u:U) CREATE (:B)"
    assert isolated(text, A, B)
    assert linked(text, U, B)


def test_a_trailing_semicolon_is_nothing():
    assert isolated("CREATE (:B) WITH 1 AS one MATCH (a:A) RETURN a;", A, B)


def test_the_same_pair_read_and_written_in_two_statements_is_linked_if_either_links_it():
    assert linked("MATCH (a:A) CREATE (:B); MATCH (u:U) RETURN u", A, B)


CLAIMLESS = [
    "MATCH (a:A) CALL { CREATE (:B) } RETURN 1",
    "MATCH (a:A) CALL db.labels() YIELD label CREATE (:B)",
    "LOAD CSV FROM 'x' AS row CREATE (:B)",
    "MATCH (a:A) FOO CREATE (:B)",
    "MATCH (a:A) CREATE (:B) RETURN 'unterminated",
    "MATCH (a:A) " + UNKNOWN + " CREATE (:B)",
    "MATCH (a:A) %s CREATE (:B)",
    "MATCH (a:A) ${FRAG} CREATE (:B)",
    "MATCH (a:A) CREATE (:B) $frag",
    "MATCH (a:A) WHERE EXISTS { (a)-->(:M) } CREATE (:B)",
    "MATCH ((a:A)-->(:M)){1,3} CREATE (:B)",
    "MATCH (a:A) USING INDEX a:A(id) CREATE (:B)",
    "CREATE INDEX FOR (n:A) ON (n.k)",
    "MATCH (a:A) CREATE (:B) @@",
    "MATCH (a:A) CREATE (:B {k: 1 2})",
    "MATCH (a:A) WITH a ORDER BY a.k SKIP 1 LIMIT 1 LIMIT 2 CREATE (:B)",
    "MATCH (a:A) CREATE (:B) UNION",
    "MATCH (a:A) WITH a LIMIT 1 ORDER BY a.k CREATE (:B)",
    "MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, collect(a) AS xs CREATE (:B {k: %s})",
    "MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, collect(a) AS xs CREATE (:B {k: " + UNKNOWN_VALUE + "})",
    "MATCH (a:A CREATE (:B)",
    "MATCH a:A CREATE (:B)",
    "SELECT a FROM t",
    "",
    "MATCH (a:A) CREATE (:B) )",
]


@pytest.mark.parametrize("text", CLAIMLESS)
def test_what_the_grammar_does_not_consume_makes_no_claim(text):
    assert pairs(text) is None


def test_a_runtime_built_fragment_between_clauses_makes_no_claim_even_when_the_rest_is_isolated():
    # the collapsed-and-isolated text of the base case, with one unreadable piece between two clauses
    assert pairs(COLLAPSED + UNKNOWN + " CREATE (:B {k: u.k})") is None
    assert isolated(COLLAPSED + "CREATE (:B {k: u.k})", A, B)


def test_a_parameter_in_a_value_position_is_not_a_variable():
    assert isolated(COLLAPSED + "CREATE (:B {k: $k, j: $j + u.k})", A, B)


def test_a_string_concatenation_in_a_value_position_that_uses_a_tainted_variable_is_linked():
    assert linked(COLLAPSED + "CREATE (:B {k: 'p' + toString(size(xs)) + 's'})", A, B)


def test_a_string_literal_that_looks_like_a_variable_is_not_a_use():
    assert isolated(COLLAPSED + "CREATE (:B {k: 'xs a'})", A, B)


def test_a_map_key_and_a_property_name_that_spell_a_tainted_variable_are_not_uses():
    assert isolated(COLLAPSED + "CREATE (:B {xs: u.xs, a: 1})", A, B)


def test_a_label_that_spells_a_tainted_variable_is_not_a_use():
    assert isolated(COLLAPSED + "CREATE (:xs)", A, "label:xs")


def test_a_query_with_a_cypher_prefix_is_read():
    assert isolated("CYPHER k=1 " + COLLAPSED + "CREATE (:B)", A, B)
    assert isolated("PROFILE " + COLLAPSED + "CREATE (:B)", A, B)


def test_sql_makes_no_claim():
    assert isolations("SELECT a FROM t", "sql") is None


def test_an_exception_inside_the_scanner_makes_no_claim(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("planted")
    monkeypatch.setattr(embedded, "_iso_records", boom)
    assert pairs(COLLAPSED + "CREATE (:B {k: u.k})") is None


def test_a_text_whose_events_the_parser_and_scanner_disagree_on_makes_no_claim(monkeypatch):
    real = embedded.parse
    monkeypatch.setattr(embedded, "parse", lambda text, language: real(text, language) + (("data_entity", "label:Ghost", "writes"),))
    assert pairs(COLLAPSED + "CREATE (:B {k: u.k})") is None


# ---- 7. data:unresolved is never isolated -------------------------------------------------------------------------------------

def test_unresolved_never_appears_in_a_pair_and_does_not_stop_the_named_ones():
    text = COLLAPSED.replace("collect(a) AS xs", "collect(a) AS victims") + "FOREACH (v IN victims | DETACH DELETE v) CREATE (:B {k: u.k})"
    found = pairs(text)
    assert found is not None
    assert all(UNRESOLVED_KEY not in pair for pair in found)
    assert (A, B) in found
    assert ("data_entity", UNRESOLVED_KEY, "writes") in parse(text, "cypher")


def test_an_unresolved_read_is_not_a_pair_member():
    found = pairs("MATCH (n) CREATE (:B)")
    assert found == frozenset()


def test_a_marker_in_a_label_position_makes_no_claim():
    assert pairs(COLLAPSED + "CREATE (:" + UNKNOWN + " {k: u.k}) CREATE (:B {k: u.k})") is None


def test_the_delete_over_a_tainted_list_stays_linked_to_every_named_write_it_feeds():
    text = COLLAPSED.replace("collect(a) AS xs", "collect(a) AS victims") + "FOREACH (v IN victims | DETACH DELETE v) MERGE (t:B {k: size(victims)})"
    assert linked(text, A, B)


# ---- 8. alternatives -------------------------------------------------------------------------------------------------------

ISO = COLLAPSED + "CREATE (:B {k: u.k})"
LINK = "MATCH (a:A) CREATE (:B)"


def test_alternatives_that_all_isolate_the_pair_isolate_it():
    assert (A, B) in isolations_across([ISO, ISO + " RETURN 1"], "cypher")


def test_one_alternative_linking_the_pair_links_it():
    assert (A, B) not in isolations_across([ISO, LINK], "cypher")


def test_a_pair_split_across_alternatives_stays_linked():
    assert (A, B) not in isolations_across(["MATCH (a:A) RETURN a", "CREATE (:B)"], "cypher")


def test_an_alternative_holding_one_name_only_links_the_pair():
    assert (A, B) not in isolations_across([ISO, "MATCH (a:A) RETURN a"], "cypher")
    assert (A, B) not in isolations_across([ISO, "CREATE (:B)"], "cypher")


def test_an_alternative_that_makes_no_claim_but_holds_the_names_links_the_pair():
    assert (A, B) not in isolations_across([ISO, "MATCH (a:A) CALL { CREATE (:B) } RETURN 1"], "cypher")


def test_an_alternative_that_holds_neither_name_does_not_matter():
    assert (A, B) in isolations_across([ISO, "MATCH (z:Z) RETURN z"], "cypher")


def test_an_unreadable_alternative_links_everything():
    assert isolations_across([ISO, "MATCH (a:A) " + UNKNOWN], "cypher") == frozenset()


def test_a_name_written_in_two_clauses_one_of_them_linked_is_linked():
    text = COLLAPSED + "CREATE (:B {k: u.k}) CREATE (:B {k: size(xs)})"
    assert linked(text, A, B)


def test_a_name_read_in_two_clauses_one_of_them_mandatory_is_linked():
    text = "MATCH (a:A) WITH a LIMIT 1 " + COLLAPSED.replace("MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A)",
                                                              "MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a2:A)") + "CREATE (:B {k: u.k})"
    assert linked(text, A, B)


def test_isolations_never_changes_what_parse_returns():
    text = COLLAPSED + "CREATE (:B {k: u.k})"
    before = parse(text, "cypher")
    isolations(text, "cypher")
    assert parse(text, "cypher") == before


# ---- 9. further shapes -----------------------------------------------------------------------------------------------------

def test_a_function_name_that_spells_a_tainted_variable_is_not_a_use():
    assert isolated(COLLAPSED.replace("AS xs", "AS size") + "CREATE (:B {k: size(u.items)})", A, B)


def test_a_variable_bound_by_a_write_that_consumed_a_tainted_value_stays_tainted():
    assert linked(COLLAPSED + "MERGE (b:M {k: size(xs)}) CREATE (:B {k: b.k})", A, B)
    assert isolated(COLLAPSED + "MERGE (b:M {k: u.k}) CREATE (:B {k: b.k})", A, B)


def test_an_optional_read_alone_collapsed_by_a_constant_key_is_isolated():
    assert isolated("OPTIONAL MATCH (a:A) WITH DISTINCT 1 AS one CREATE (:B {k: one})", A, B)
    assert linked("OPTIONAL MATCH (a:A) WITH 1 AS one, count(a) AS n CREATE (:B {k: n})", A, B)


def test_a_write_after_an_optional_read_that_is_aggregated_keylessly_and_filtered_stays_linked():
    assert linked("OPTIONAL MATCH (a:A) WITH collect(a) AS xs WHERE size(xs) > 0 CREATE (:B)", A, B)


def test_the_relation_type_and_the_node_label_of_the_optional_pattern_are_both_isolated():
    found = pairs(COLLAPSED + "CREATE (:B {k: u.k})-[:R]->(:M)")
    assert {(A, B), (A, M), (X, B), (X, M), (A, "rel:R"), (X, "rel:R")} <= found
    assert (U, B) not in found


def test_a_var_length_relationship_and_a_path_variable_in_the_optional_pattern():
    text = "MATCH (u:U) OPTIONAL MATCH p = (u)-[:X*1..3]->(a:A) WITH u, collect(p) AS ps CREATE (:B {k: u.k})"
    assert isolated(text, A, B)
    assert linked(text.replace("u.k", "size(ps)"), A, B)


def test_a_pattern_predicate_read_in_a_with_where_links_every_later_write():
    assert linked("MATCH (u:U) WITH u WHERE (u)-[:X]->(:A) CREATE (:B)", A, B)


def test_an_inner_foreach_inside_a_tainted_outer_header_is_linked_even_with_an_untainted_inner_header():
    assert linked(COLLAPSED + "FOREACH (i IN xs | FOREACH (j IN u.items | CREATE (:B)))", A, B)
    assert isolated(COLLAPSED + "FOREACH (i IN u.items | FOREACH (j IN u.more | CREATE (:B)))", A, B)


def test_an_unparsable_alternative_isolates_nothing():
    assert isolations_across([ISO, UNKNOWN], "cypher") == frozenset()


def test_unresolved_is_in_no_pair_even_when_its_write_or_read_would_be_isolated_by_the_rules():
    written = pairs(COLLAPSED + "FOREACH (v IN u.items | DETACH DELETE v) CREATE (:B {k: u.k})")
    assert written is not None and (A, B) in written and all(UNRESOLVED_KEY not in p for p in written)
    read = pairs("CREATE (:B) WITH 1 AS one MATCH (n) RETURN n")
    assert read is not None and all(UNRESOLVED_KEY not in p for p in read)


def test_a_label_predicate_that_spells_a_tainted_variable_is_not_a_use():
    assert isolated(COLLAPSED + "MATCH (m:M {id: u.id}) WHERE m:xs SET m.k = 1", A, M)


def test_the_key_alias_of_a_tainted_key_stays_tainted():
    assert linked(COLLAPSED + "WITH u, xs, count(*) AS n CREATE (:B {k: size(xs)})", A, B)


def test_another_language_makes_no_claim_even_for_text_that_reads_as_cypher():
    assert isolations(COLLAPSED + "CREATE (:B {k: u.k})", "sql") is None


def test_a_comprehension_variable_is_not_a_use_but_the_list_it_ranges_over_is():
    assert isolated(COLLAPSED + "CREATE (:B {k: [x IN u.items | x.id]})", A, B)
    assert isolated(COLLAPSED.replace("AS xs", "AS x") + "CREATE (:B {k: [x IN u.items | x.id]})", A, B)
    assert linked(COLLAPSED + "CREATE (:B {k: [x IN xs | x.id]})", A, B)
    assert linked(COLLAPSED + "CREATE (:B {k: any(x IN xs WHERE x.id > 1)})", A, B)
    assert isolated(COLLAPSED + "CREATE (:B {k: any(x IN u.items WHERE x.id > 1)})", A, B)


def test_a_parenthesised_in_test_does_not_bind_its_left_operand():
    assert linked(COLLAPSED + "CREATE (:B {k: (xs IN u.items)})", A, B)


def test_a_derived_key_carried_through_one_with_and_dropped_at_the_next_does_not_matter():
    text = ("MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, u.k AS kk, collect(a) AS xs "
            "WITH u, kk, xs, count(*) AS n WITH u, xs, count(*) AS m CREATE (:B {k: u.k})")
    assert isolated(text, A, B)
    assert linked(text.replace("WITH u, kk, xs, count(*) AS n WITH u, xs", "WITH u, kk, xs, count(*) AS n WITH kk, xs"), A, B)


def test_a_derived_key_stays_a_function_of_its_source_through_collapsing_and_plain_withs():
    head = "MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, u.k AS kk, collect(a) AS xs "
    assert isolated(head + "WITH u, kk, xs, count(*) AS n WITH u, kk, collect(xs) AS xss WITH u, xss, count(*) AS m CREATE (:B {k: u.k})", A, B)
    assert isolated(head + "WITH u, kk, xs WITH u, kk, collect(xs) AS xss WITH u, xss, count(*) AS m CREATE (:B {k: u.k})", A, B)
    assert linked(head.replace("u, u.k AS kk", "u.k AS kk") + "WITH kk, xs WITH kk, collect(xs) AS xss WITH xss, count(*) AS m CREATE (:B)", A, B)


def test_a_key_derived_before_the_optional_read_is_a_function_of_its_source_too():
    text = ("MATCH (u:U) WITH u, u.k AS kk OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, kk, collect(a) AS xs "
            "WITH u, xs, count(*) AS n CREATE (:B {k: u.k})")
    assert isolated(text, A, B)


# ---- open analyst finding F8 (docs/reviews/connected-code-graph-p3-a8-join.md) --------------------------------------------------

@pytest.mark.xfail(strict=True, reason="F8: a literal LIMIT on rows still multiplied by an optional read is reported isolated; it is not")
def test_f8_a_literal_limit_before_the_collapse_is_not_an_isolation():
    text = "MATCH (u:U) OPTIONAL MATCH (u)-[:X]->(a:A) WITH u, a LIMIT 5 WITH u, collect(a) AS xs CREATE (:B {k:u.k})"
    assert not isolated(text, A, B)
