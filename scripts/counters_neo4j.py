#!/usr/bin/env python3
"""Write statements on HydraDB and Neo4j, the summary counters compared statement by statement.

usage: counters_neo4j.py <hydra bolt uri> <token> <neo4j bolt uri> <neo4j password>

Both start empty and run the same statements in order, so each statement meets
the same graph. A statement's counters (`summary.counters`, from Bolt's
`stats`) must match, properties set to the value they had included (both count
assignments, not changes). The graphs are compared at the end.
"""
import base64
import sys
import time

from neo4j import GraphDatabase

HYDRA_URI, TOKEN, NEO_URI, NEO_PASSWORD = sys.argv[1:5]
FIELDS = ["nodes_created", "nodes_deleted", "relationships_created", "relationships_deleted",
          "properties_set", "labels_added", "labels_removed", "contains_updates"]

ROWS = {"rows": [{"a": 1, "b": 2, "r": 7, "k": 1}, {"a": 2, "b": 3, "r": 8, "k": 2}]}
STATEMENTS = [
    ("CREATE (:P {id: 1, name: 'a'}), (:P {id: 2}), (:P:Q {id: 3, x: 1, y: null})", {}),
    ("CREATE (n)", {}),
    ("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:R {w: 1, v: 2}]->(b)", {}),
    ("MATCH (a:P {id: 2}), (b:P {id: 3}) CREATE (a)-[:R]->(b), (b)-[:S]->(a)", {}),
    ("MERGE (n:P {id: 1})", {}),
    ("MERGE (n:P {id: 9}) ON CREATE SET n.created = true ON MATCH SET n.matched = true", {}),
    ("MERGE (n:P {id: 9}) ON CREATE SET n.created = true ON MATCH SET n.matched = true", {}),
    ("MATCH (n:P {id: 1}) SET n.name = 'b'", {}),
    ("MATCH (n:P {id: 1}) SET n.extra = 5, n.more = 'x'", {}),
    ("MATCH (n:P {id: 3}) SET n.x = null", {}),
    ("MATCH (n:P {id: 3}) SET n.absent = null", {}),
    ("MATCH (n:P {id: 1}) SET n:Q:T", {}),
    ("MATCH (n:P {id: 1}) SET n:Q", {}),
    ("MATCH (n:P {id: 1}) REMOVE n:T", {}),
    ("MATCH (n:P {id: 1}) REMOVE n.more", {}),
    ("MATCH (n:P {id: 2}) SET n += {a: 1, b: 2}", {}),
    ("MATCH (n:P {id: 2}) SET n.c = 3, n.a = null", {}),
    ("MATCH ()-[r:R {w: 1}]->() SET r.w = 4", {}),
    ("MATCH ()-[r:R {w: 4}]->() REMOVE r.v", {}),
    ("MATCH (a:P {id: 1}), (b:P {id: 9}) MERGE (a)-[m:M]->(b)", {}),
    ("MATCH (a:P {id: 1}), (b:P {id: 9}) MERGE (a)-[m:M]->(b)", {}),
    ("CREATE (:B {id: 1}), (:B {id: 2}), (:B {id: 3})", {}),
    ("UNWIND $rows AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) CREATE (s)-[:T]->(d)", ROWS),
    ("UNWIND $rows AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) "
     "CREATE (s)-[:U {id: row.r, k: row.k}]->(d)", ROWS),
    ("UNWIND $rows AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) "
     "MERGE (s)-[m:V {id: row.r}]->(d) SET m.k = row.k", ROWS),
    ("UNWIND $rows AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) "
     "MERGE (s)-[m:V {id: row.r}]->(d) SET m.k = row.k + 10", ROWS),
    ("UNWIND $rows AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) "
     "MERGE (s)-[m:W {id: row.r, k: row.k}]->(d)", ROWS),
    ("UNWIND $rows AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) "
     "MERGE (s)-[m:W {id: row.r, k: row.k}]->(d)", ROWS),
    ("UNWIND $rows AS row MERGE (n {id: row.a + 100}) SET n:C, n.k = row.k", ROWS),
    ("UNWIND $rows AS row MATCH (a {id: row.a})-[e:T]->(b {id: row.b}) DELETE e", ROWS),
    ("UNWIND $rows AS row MATCH ()-[r:U {k: row.k}]->() DELETE r", ROWS),
    ("MATCH ()-[r:S]->() DELETE r", {}),
    ("MATCH (n:P {id: 9}) DETACH DELETE n", {}),
    ("MATCH (n) WHERE n.id IS NULL DELETE n", {}),
    ("UNWIND $rows AS row MATCH (n {id: row.a + 100}) DETACH DELETE n", ROWS),
    ("MATCH (n:P {id: 2}) DETACH DELETE n", {}),
    ("CREATE (a:Z {id: 1})-[:L {p: 1}]->(b:Z {id: 2}) RETURN a.id, b.id", {}),
    ("MATCH (n:P {id: 1}) SET n.name = 'b'", {}),
    # Round 43: assignment counting (`SET p = {…}` counts each key and each
    # property it removes; a SET folded over a created property counts too).
    ("MATCH (n:P {id: 1}) SET n += {name: 'b', k: 1}", {}),
    ("CREATE (:R2 {name: 'x', k: 1, j: 2})", {}),
    ("MATCH (n:R2) SET n = {name: 'x', k: 3}", {}),
    ("MATCH (n:P {id: 1}) SET n.gone = null", {}),
    ("CREATE (n:Q {xs: [1]}) SET n.xs = [1], n.y = 2", {}),
    ("MATCH (a:Q) CREATE (a)-[r:QR {w: 1}]->(b:Q) SET r.w = 2, b.k = 1", {}),
]
# Once a documented gap (HydraDB counted changes, Neo4j assignments); both
# count assignments since round 43, so nothing may differ.
EXPECTED_ASSIGNMENT_GAP: set[str] = set()


def counters(session, query, params):
    summary = session.run(query, params).consume()
    c = summary.counters
    return {field: getattr(c, field) for field in FIELDS}


DUMP = [
    "MATCH (n) RETURN labels(n) AS l, properties(n) AS p",
    "MATCH (a)-[r]->(b) RETURN type(r), properties(a), properties(b), properties(r)",
]


def canon(v):
    if isinstance(v, dict):
        return tuple(sorted((k, canon(x)) for k, x in v.items()))
    if isinstance(v, list):
        return tuple(sorted(map(repr, map(canon, v))))
    return v


def dump(session):
    return [sorted(repr(tuple(canon(x) for x in r.values())) for r in session.run(q)) for q in DUMP]


def main():
    tenant = base64.urlsafe_b64encode(f"counters-{int(time.time())}".encode()).decode().rstrip("=")
    hydra = GraphDatabase.driver(HYDRA_URI, auth=("neo4j", TOKEN))
    neo = GraphDatabase.driver(NEO_URI, auth=("neo4j", NEO_PASSWORD))
    wrong = 0
    with hydra.session(database=f"default.scope1.{tenant}._") as h, neo.session(database="neo4j") as n:
        n.run("MATCH (x) DETACH DELETE x").consume()
        for query, params in STATEMENTS:
            got, want = counters(h, query, params), counters(n, query, params)
            diff = {f: (got[f], want[f]) for f in FIELDS if got[f] != want[f]}
            if query in EXPECTED_ASSIGNMENT_GAP and set(diff) <= {"properties_set", "contains_updates"}:
                print(f"same*    {query}  (assignment of an unchanged value: {diff})")
                continue
            if diff:
                wrong += 1
                print(f"DIFFERS  {query}\n         hydra/neo4j: {diff}")
            else:
                print(f"same     {query}")
        if dump(h) != dump(n):
            wrong += 1
            print("DIFFERS  final graph")
    print(f"RESULT: {len(STATEMENTS)} statements, {wrong} differ")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
