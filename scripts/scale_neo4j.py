"""Scale correctness: one random graph loaded into HydraDB and Neo4j, then the same exact queries on both.

usage: scale_neo4j.py load P D | scale_neo4j.py check LABEL P

P people, D `KNOWS` relationships each (300000 10: 3M relationships, the scale
run of 2026-10-25 and 2026-11-04). Compares every answer of 116 queries (whole
graph aggregates, degree histograms, bounded traversals from 20 seeds, shortest
paths), prints DIFF lines and a RESULT line. Load expects fresh stores.

Environment: HYDRA_URI, HYDRA_TOKEN, NEO_URI, NEO_PASSWORD (defaults: a local
node on 17887 and Neo4j on 27787). Raise the node's GRAPH_MAX_QUERY_SCAN_EDGES
and GRAPH_MAX_QUERY_INTERMEDIATE_ROWS for the whole-graph queries.
"""
import json, os, random, statistics, sys, time
from neo4j import GraphDatabase

H = GraphDatabase.driver(os.environ.get("HYDRA_URI", "bolt://127.0.0.1:17887"),
                         auth=("neo4j", os.environ.get("HYDRA_TOKEN", "perf-harness-auth-token-32-characters-x")))
N = GraphDatabase.driver(os.environ.get("NEO_URI", "bolt://127.0.0.1:27787"),
                         auth=("neo4j", os.environ.get("NEO_PASSWORD", "gap-check-password")))
CITIES = [f"c{i}" for i in range(40)]


def run(d, db, q, **p):
    with d.session(database=db) as s:
        return [r.values() for r in s.run(q, p)]


def load(P, D):
    rng = random.Random(11)
    for d, db in ((N, "neo4j"), (H, "default")):
        t = time.time()
        if db == "neo4j":
            run(d, db, "CREATE INDEX person_id IF NOT EXISTS FOR (p:Person) ON (p.id)")
            run(d, db, "CALL db.awaitIndexes()")
        for st in range(0, P, 5000):
            rows = [{"id": i, "age": (i * 7) % 90, "city": CITIES[i % 40]} for i in range(st, min(P, st + 5000))]
            run(d, db, "UNWIND $rows AS row CREATE (n:Person {id: row.id, age: row.age, city: row.city})", rows=rows)
        rng = random.Random(11)
        batch = []
        for i in range(P):
            for _ in range(D):
                batch.append({"a": i, "b": rng.randrange(P), "w": rng.randrange(100)})
                if len(batch) == 10000:
                    run(d, db, "UNWIND $rows AS row MATCH (a:Person {id: row.a}), (b:Person {id: row.b}) "
                               "CREATE (a)-[:KNOWS {w: row.w}]->(b)", rows=batch)
                    batch = []
        if batch:
            run(d, db, "UNWIND $rows AS row MATCH (a:Person {id: row.a}), (b:Person {id: row.b}) "
                       "CREATE (a)-[:KNOWS {w: row.w}]->(b)", rows=batch)
        print(f"loaded {db}: {P} people, {P * D} relationships in {time.time() - t:.0f}s", flush=True)


def queries(P):
    srcs = list(range(0, P, P // 20))
    qs = [("node count", "MATCH (n:Person) RETURN count(n)", {}),
          ("rel count", "MATCH ()-[r:KNOWS]->() RETURN count(r)", {}),
          ("weight sum", "MATCH ()-[r:KNOWS]->() RETURN sum(r.w)", {}),
          ("by city", "MATCH (n:Person) RETURN n.city AS c, count(*) AS k ORDER BY c", {}),
          ("age filter", "MATCH (n:Person) WHERE n.age >= 30 AND n.age < 40 RETURN count(n)", {}),
          ("top degree", "MATCH (n:Person)-[:KNOWS]->() WITH n, count(*) AS d RETURN n.id, d ORDER BY d DESC, n.id LIMIT 10", {}),
          ("in-degree hist", "MATCH (n:Person) WITH n, COUNT { (n)<-[:KNOWS]-() } AS d RETURN d, count(*) ORDER BY d", {}),
          ("heavy edges by city", "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.w > 95 RETURN a.city, count(*) AS k ORDER BY a.city", {})]
    for k in srcs:
        for h in (1, 2, 3):
            qs.append((f"exact {h} hop from {k}", f"MATCH (a:Person {{id: $k}})-[:KNOWS*{h}..{h}]->(c) RETURN count(c)", {"k": k}))
        qs.append((f"distinct 1..3 from {k}", "MATCH (a:Person {id: $k})-[:KNOWS*1..3]->(c) RETURN count(DISTINCT c)", {"k": k}))
        qs.append((f"2-hop by city from {k}", "MATCH (a:Person {id: $k})-[:KNOWS]->()-[:KNOWS]->(c) RETURN c.city, count(*) ORDER BY c.city", {"k": k}))
    for k in srcs[:8]:
        j = (k * 7919 + 13) % P
        qs.append((f"shortest {k}->{j}", "MATCH (a:Person {id: $a}), (b:Person {id: $b}) "
                   "MATCH p = shortestPath((a)-[:KNOWS*..8]->(b)) RETURN length(p)", {"a": k, "b": j}))
    return qs


def check(label, P):
    same = diff = 0
    lat = []
    for name, q, p in queries(P):
        t = time.perf_counter()
        hv = run(H, "default", q, **p)
        lat.append((time.perf_counter() - t) * 1000)
        nv = run(N, "neo4j", q, **p)
        if hv == nv:
            same += 1
        else:
            diff += 1
            print(f"DIFF [{label}] {name}: hydra={str(hv)[:200]} neo4j={str(nv)[:200]}", flush=True)
    res = {"label": label, "same": same, "diff": diff, "hydra_p50_ms": round(statistics.median(lat), 1),
           "hydra_max_ms": round(max(lat), 1)}
    print("RESULT " + json.dumps(res), flush=True)


if sys.argv[1] == "load":
    load(int(sys.argv[2]), int(sys.argv[3]))
else:
    check(sys.argv[2], int(sys.argv[3]))
