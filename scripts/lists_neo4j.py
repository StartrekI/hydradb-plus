#!/usr/bin/env python3
"""List-valued properties on HydraDB and Neo4j, statement by statement.

usage: lists_neo4j.py <hydra bolt uri> <token> <neo4j bolt uri> <neo4j password>

Both start empty and run the same statements in order. A statement must succeed on both
with the same rows, or fail on both (Neo4j refuses mixed, null-holding and nested lists as
properties). Exit status 0 when every statement agrees.
"""
import sys

from neo4j import GraphDatabase

HYDRA, TOKEN, NEO, PASSWORD = sys.argv[1:5]

STATEMENTS = [
    # Writes, through each write path.
    ("CREATE (:L {id: 1, xs: [1, 2, 3], ss: ['a', 'b'], fs: [1.5, 2.5], bs: [true, false]})", {}),
    ("CREATE (:L {id: 2, xs: []})", {}),
    ("UNWIND [3, 4] AS i CREATE (:L {id: i, xs: [i, i * 10]})", {}),
    ("MATCH (n:L {id: 1}) SET n.ys = [7, 8]", {}),
    ("MATCH (n:L {id: 1}) SET n.xs = n.xs + [4]", {}),
    ("MATCH (n:L {id: 2}) SET n.xs = n.xs + ['z']", {}),
    ("MERGE (n:L {id: 5}) ON CREATE SET n.tags = ['new'] ON MATCH SET n.tags = ['old']", {}),
    ("MERGE (n:L {id: 5}) ON CREATE SET n.tags = ['new'] ON MATCH SET n.tags = ['old']", {}),
    ("MATCH (a:L {id: 1}), (b:L {id: 3}) CREATE (a)-[:R {ws: [0.5, 1.5]}]->(b)", {}),
    ("UNWIND $rows AS row CREATE (:P {id: row.id, xs: row.xs})",
     {"rows": [{"id": 1, "xs": [1, 2]}, {"id": 2, "xs": ["p", "q"]}]}),
    ("CREATE (:Q {xs: $xs})", {"xs": [9, 8, 7]}),
    # Refused by Neo4j: mixed, null inside, nested.
    ("CREATE (:Bad {xs: [1, 'a']})", {}),
    ("CREATE (:Bad {xs: [1, null]})", {}),
    ("CREATE (:Bad {xs: [[1], [2]]})", {}),
    ("CREATE (:Bad {xs: $xs})", {"xs": [1, "a"]}),
    # Reads.
    ("MATCH (n:L) RETURN n.id, n.xs ORDER BY n.id", {}),
    ("MATCH (n:L {id: 1}) RETURN n.ss, n.fs, n.bs, n.ys", {}),
    ("MATCH (n:L) WHERE n.xs = [1, 2, 3, 4] RETURN n.id", {}),
    ("MATCH (n:L) WHERE 30 IN n.xs RETURN n.id", {}),
    ("MATCH (n:L) WHERE size(n.xs) > 1 RETURN n.id, size(n.xs) ORDER BY n.id", {}),
    ("MATCH (n:L {id: 1}) RETURN n.xs[0], n.xs[-1], n.xs[1..3]", {}),
    ("MATCH (n:L {id: 1}) UNWIND n.xs AS x RETURN x ORDER BY x", {}),
    ("MATCH ()-[r:R]->() RETURN r.ws", {}),
    ("MATCH (p:P) RETURN p.id, p.xs ORDER BY p.id", {}),
    ("MATCH (q:Q) RETURN q.xs", {}),
    ("MATCH (b:Bad) RETURN count(b)", {}),
    ("MATCH (n:L {id: 5}) RETURN n.tags", {}),
    ("MATCH (n:L) RETURN n.id ORDER BY n.xs, n.id", {}),
    ("MATCH (n:L {id: 1}) REMOVE n.ys RETURN n.ys", {}),
    # keys() has no defined order in Cypher: compared sorted.
    ("MATCH (n:L {id: 1}) UNWIND keys(n) AS k RETURN k ORDER BY k", {}),
]


def run(session, query, params):
    try:
        return ("ok", [list(record.values()) for record in session.run(query, params)])
    except Exception as error:  # noqa: BLE001 - refusal is a result to compare
        return ("refused", type(error).__name__)


def main():
    hydra = GraphDatabase.driver(HYDRA, auth=("neo4j", TOKEN))
    neo = GraphDatabase.driver(NEO, auth=("neo4j", PASSWORD))
    wrong = 0
    with hydra.session(database="default") as h, neo.session(database="neo4j") as n:
        n.run("MATCH (x) DETACH DELETE x").consume()
        for query, params in STATEMENTS:
            got, want = run(h, query, params), run(n, query, params)
            same = got[0] == want[0] and (got[0] == "refused" or got[1] == want[1])
            if not same:
                wrong += 1
                print(f"DIFFERS  {query}\n         hydra: {got}\n         neo4j: {want}")
            else:
                print(f"same     {query}")
    print(f"RESULT: {len(STATEMENTS)} statements, {wrong} differ")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
