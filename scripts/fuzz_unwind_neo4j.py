#!/usr/bin/env python3
"""Random `UNWIND $rows` statements against HydraDB and Neo4j, graph compared after each.

usage: fuzz_unwind_neo4j.py <hydra bolt uri> <token> <neo4j bolt uri> <neo4j password> [rounds] [seed]

HydraDB answers the shapes below as batches (`parse_opencypher_unwind_batch`)
unless the rows or the cell need the statement run as Cypher. Rows draw ids
from a small range so they repeat, and now and then an id from 2^62, a
negative one or none; half the rounds give two labels the same ids (the cell
is then marked `shared_integer_ids`). Each round runs in a fresh tenant scope.
A wrong answer (both ran, results or graphs differ, or HydraDB ran what Neo4j
refused) prints the statement, its rows and both graphs' differences and fails
the run; a statement HydraDB refuses and Neo4j runs is listed, not failed.
"""
import base64
import random
import sys

from neo4j import GraphDatabase

HYDRA_URI, TOKEN, NEO_URI, NEO_PASSWORD = sys.argv[1:5]
ROUNDS = int(sys.argv[5]) if len(sys.argv) > 5 else 200
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 1
N = 8

SHAPES = [
    ("MATCH (s:B {id: row.a}), (d:B {id: row.b}) CREATE (s)-[:T]->(d)", "ab"),
    ("MATCH (s:B {id: row.a}), (d:B {id: row.b}) CREATE (s)-[:R {id: row.r, k: row.k}]->(d)", "abrk"),
    ("MATCH (s:B {id: row.a}), (d:B {id: row.b}) MERGE (s)-[m:M {id: row.r}]->(d) SET m.k = row.k", "abrk"),
    ("MERGE (n {id: row.v}) SET n:C, n.p = row.p", "vp"),
    ("MATCH (a {id: row.a})-[e:T]->(b {id: row.b}) DELETE e", "ab"),
    ("MATCH ()-[r:R {k: row.k}]->() DELETE r", "k"),
    ("MATCH (n {id: row.v}) DETACH DELETE n", "v"),
    ("MATCH (a {id: row.a})-[:T]->(b) RETURN row.a AS a, b.id AS b", "a"),
    ("MATCH (a:B {id: row.a})-[:T]->(b) RETURN row.a AS a, b.id AS b", "a"),
    ("CREATE (a {id: row.a})-[:U]->(b {id: row.b})", "ab"),
    # MERGE by id in every form the template takes (and, in a shared cell,
    # re-runs on the general path when one id matches several nodes).
    ("MERGE (n {id: row.v}) ON CREATE SET n.c = row.p ON MATCH SET n.m = row.p", "vp"),
    ("MERGE (n {id: row.v}) SET n.p = row.p RETURN row.v AS v, n.p AS p", "vp"),
    ("MERGE (n:A {id: row.v}) SET n.q = row.p", "vp"),
    ("MERGE (n {id: row.v}) SET n.c = coalesce(n.c, 0) + 1", "v"),
    ("CREATE (n:W {id: row.v}) RETURN n.id AS id", "v"),
    # Relationship properties a row gives, one hop and variable length.
    ("MATCH (a)-[r:R {k: row.k}]->(b) RETURN row.k AS k, a.id AS a, b.id AS b", "k"),
    ("MATCH (a)-[r:R*1..2 {k: row.k}]->(b) RETURN row.k AS k, a.id AS a, b.id AS b", "k"),
    ("MATCH (a)-[r:R*0..1 {k: row.k}]->(b) RETURN row.k AS k, a.id AS a, b.id AS b", "k"),
]


def node_id(rng):
    roll = rng.random()
    if roll < 0.03:
        return (1 << 62) + rng.randrange(4)
    if roll < 0.05:
        return -rng.randrange(1, 3)
    return rng.randrange(1, N + 2)


def rows_for(fields, rng):
    rows = []
    for _ in range(rng.randrange(1, 6)):
        row = {}
        for field in fields:
            if field in "abv":
                if rng.random() < 0.02:
                    continue  # a missing field reads as null
                row[field] = node_id(rng)
            elif field == "k" and rng.random() < 0.05:
                continue  # null: matches nothing, or vacuously with zero hops
            elif field == "r":
                row[field] = 70 + rng.randrange(4)
            else:
                row[field] = rng.randrange(5)
        rows.append(row)
    return rows


def canon(value):
    if isinstance(value, dict):
        return tuple(sorted((k, canon(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(sorted(map(repr, map(canon, value))))
    return value


DUMP = [
    "MATCH (n) RETURN labels(n), properties(n)",
    "MATCH (a)-[r]->(b) RETURN type(r), labels(a), properties(a), labels(b), properties(b), properties(r)",
]


def records(session, query, **params):
    return sorted(repr(tuple(canon(v) for v in record.values())) for record in session.run(query, params))


def dump(session):
    return [records(session, query) for query in DUMP]


def attempt(session, query, **params):
    try:
        return records(session, query, **params), None
    except Exception as err:  # noqa: BLE001 - either side's refusal is compared
        return None, f"{type(err).__name__}: {getattr(err, 'message', err)}"


def main():
    rng = random.Random(SEED)
    hydra = GraphDatabase.driver(HYDRA_URI, auth=("neo4j", TOKEN))
    neo = GraphDatabase.driver(NEO_URI, auth=("neo4j", NEO_PASSWORD))
    divergences = statements = 0
    refused_alike = 0
    refusals = {}  # HydraDB refused what Neo4j ran: loud, listed, not a wrong answer
    for round_ in range(ROUNDS):
        tenant = base64.urlsafe_b64encode(f"fz{SEED}-{round_}".encode()).decode().rstrip("=")
        shared = rng.random() < 0.5
        setup = [
            ("UNWIND range($lo, $hi) AS i CREATE (:A {id: i})",
             {"lo": 1 if shared else 1001, "hi": N if shared else 1000 + N}),
            ("UNWIND range(1, $n) AS i CREATE (:B {id: i})", {"n": N}),
            ("MATCH (a:B {id: 1}) CREATE (a)-[:T]->(:B)-[:T]->(:B {name: 'x'})", {}),
            ("MATCH (a:B {id: 2}), (b:B {id: 3}) CREATE (a)-[:T]->(b)", {}),
        ]
        with hydra.session(database=f"default.scope1.{tenant}._") as h, neo.session(database="neo4j") as n:
            n.run("MATCH (x) DETACH DELETE x").consume()
            for query, params in setup:
                h.run(query, params).consume()
                n.run(query, params).consume()
            for _ in range(rng.randrange(3, 9)):
                template, fields = rng.choice(SHAPES)
                rows = rows_for(fields, rng)
                query = f"UNWIND $rows AS row {template}"
                statements += 1
                got, got_err = attempt(h, query, rows=rows)
                want, want_err = attempt(n, query, rows=rows)
                if got_err and want_err:
                    refused_alike += 1
                    continue
                if got_err:
                    key = (template, got_err.split(":")[-1].strip())
                    refusals[key] = refusals.get(key, 0) + 1
                    break  # the graphs differ from here on
                left, right = dump(h), dump(n)
                if want_err or got != want or left != right:
                    divergences += 1
                    print(f"WRONG round {round_} shared={shared}: {query}\n  rows={rows}")
                    print(f"  hydra: {got}\n  neo4j: {want_err or want}")
                    for name, a, b in zip(("nodes", "relationships"), left, right):
                        only_h = [x for x in a if x not in b]
                        only_n = [x for x in b if x not in a]
                        if only_h or only_n:
                            print(f"  {name} only hydra: {only_h}\n  {name} only neo4j: {only_n}")
                    break
    for (template, message), count in sorted(refusals.items()):
        print(f"REFUSED x{count}: {template}\n  {message}")
    print(f"RESULT: {ROUNDS} rounds, {statements} statements, {refused_alike} refused by both, "
          f"{sum(refusals.values())} refused by HydraDB only, {divergences} wrong")
    sys.exit(1 if divergences else 0)


if __name__ == "__main__":
    main()
