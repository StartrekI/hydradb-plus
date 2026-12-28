"""Row-engine performance: the same graph and queries against two graph-node builds.

usage: bench.py <bolt uri> <token> <label> <out.json> [load-only]
With "load-only", loads the graph (20k :Person, 160k edges of 3 types) and
stops; otherwise runs every workload: 2 warm-ups, then ITER timed runs over
fixed parameters, reporting p50/p95/max ms and rows. compare.sh drives it.
"""
import json
import random
import statistics
import sys
import time

from neo4j import GraphDatabase, Query

URI, TOKEN, LABEL, OUT = sys.argv[1:5]
LOAD = len(sys.argv) > 5 and sys.argv[5] == "load-only"
N = 20_000
ITER = 15
driver = GraphDatabase.driver(URI, auth=("neo4j", TOKEN))


def session():
    return driver.session(database="default")


def load():
    rng = random.Random(42)
    started = time.monotonic()
    with session() as s:
        for start in range(0, N, 1000):
            rows = [{"vertex": i, "name": f"p{i}", "age": i % 80, "city": f"c{i % 50}"}
                    for i in range(start, min(N, start + 1000))]
            s.run("UNWIND $rows AS row MERGE (n {id: row.vertex}) "
                  "SET n:Person, n.name = row.name, n.age = row.age, n.city = row.city",
                  rows=rows).consume()
        for edge_type, per in (("KNOWS", 5), ("LIKES", 2), ("WORKS_WITH", 1)):
            edges = [{"src": i, "dst": rng.randrange(N)} for i in range(N) for _ in range(per)]
            for start in range(0, len(edges), 1000):
                s.run("UNWIND $rows AS row MATCH (s:Person {id: row.src}), (d:Person {id: row.dst}) "
                      f"CREATE (s)-[:{edge_type}]->(d)", rows=edges[start:start + 1000]).consume()
        # A type stored as relationship records (it has a property), unlike
        # the structural edges above: the other relationship read path.
        rated = [{"src": i, "dst": rng.randrange(N), "score": rng.randrange(5), "rid": 1_000_000 + 3 * i + k}
                 for i in range(N) for k in range(3)]
        for start in range(0, len(rated), 1000):
            s.run("UNWIND $rows AS row MATCH (s:Person {id: row.src}), (d:Person {id: row.dst}) "
                  "CREATE (s)-[:RATED {id: row.rid, score: row.score}]->(d)",
                  rows=rated[start:start + 1000]).consume()
    return time.monotonic() - started


rng = random.Random(7)
IDS = [rng.randrange(N) for _ in range(ITER)]
CITIES = [f"c{rng.randrange(50)}" for _ in range(ITER)]

COMMON = [
    ("c01 1-hop ids", "MATCH (a {id: $id})-[:KNOWS]->(b) RETURN b.id AS id", "id"),
    ("c02 1-hop props", "MATCH (a {id: $id})-[:KNOWS]->(b) RETURN b.name AS n, b.age AS age", "id"),
    ("c03 2-hop props", "MATCH (a {id: $id})-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN c.name AS n", "id"),
    ("c04 3-hop count", "MATCH (a {id: $id})-[:KNOWS]->(b)-[:KNOWS]->(c)-[:KNOWS]->(d) RETURN count(*) AS n", "id"),
    ("c05 3-hop DISTINCT", "MATCH (a {id: $id})-[:KNOWS]->(b)-[:KNOWS]->(c)-[:KNOWS]->(d) RETURN DISTINCT d.city AS c", "id"),
    ("c06 label+prop", "MATCH (p:Person {city: $city}) RETURN p.id AS id", "city"),
    ("c07 group+order", "MATCH (p:Person {city: $city})-[:KNOWS]->(f) RETURN f.city AS c, count(*) AS n ORDER BY n DESC LIMIT 5", "city"),
    ("c08 varlen *1..3", "MATCH (a {id: $id})-[:KNOWS*1..3]->(b) RETURN count(*) AS n", "id"),
    ("c09 OPTIONAL", "MATCH (p:Person {city: $city}) OPTIONAL MATCH (p)-[:WORKS_WITH]->(w) RETURN p.id AS p, w.id AS w", "city"),
    ("c10 two MATCH", "MATCH (a {id: $id})-[:KNOWS]->(b) MATCH (b)-[:LIKES]->(c) RETURN count(*) AS n", "id"),
    ("c11 ORDER LIMIT", "MATCH (p:Person {city: $city}) RETURN p.id AS id ORDER BY p.age DESC, id LIMIT 10", "city"),
    ("c12 records 1-hop", "MATCH (a {id: $id})-[r:RATED]->(b) RETURN b.id AS b, r.score AS s", "id"),
    ("c13 records 2-hop count", "MATCH (a {id: $id})-[:RATED]->(b)-[:RATED]->(c) RETURN count(*) AS n", "id"),
]
NEW = [
    ("n01 untyped 1-hop", "MATCH (a {id: $id})-[r]->(b) RETURN b.id AS id", "id"),
    ("n02 untyped 2-hop", "MATCH (a {id: $id})-[r1]->(b)-[r2]->(c) RETURN count(*) AS n", "id"),
    ("n03 undirected 1-hop", "MATCH (a {id: $id})-[:KNOWS]-(b) RETURN b.id AS id", "id"),
    ("n04 RETURN whole node", "MATCH (a {id: $id})-[:KNOWS]->(b) RETURN b", "id"),
    ("n05 WITH group+order", "MATCH (p:Person {city: $city})-[:KNOWS]->(f) WITH f.city AS c, count(*) AS n ORDER BY n DESC LIMIT 5 RETURN c, n", "city"),
    ("n06 function WHERE", "MATCH (p:Person {city: $city}) WHERE toUpper(p.name) STARTS WITH 'P1' RETURN p.id AS id", "city"),
    ("n07 unbounded KNOWS*", "MATCH (a {id: $id})-[:KNOWS*]->(b) RETURN count(*) AS n", "id"),
    ("n08 unbounded undirected *", "MATCH (a {id: $id})-[:WORKS_WITH*]-(b) RETURN count(*) AS n", "id"),
    ("n09 label-source *1..2", "MATCH (a:Person {city: $city})-[:KNOWS*1..2]->(b) RETURN count(*) AS n", "city"),
    ("n10 RETURN properties()", "MATCH (a {id: $id})-[:KNOWS]->(b) RETURN properties(b) AS p", "id"),
]
# 100k intermediate rows each: few iterations, they measure memory as much as time.
HEAVY = [
    ("h01 100k rows count(prop)", "MATCH (p:Person)-[:KNOWS]->(f) RETURN count(f.name) AS n", "city"),
    ("h02 100k rows ORDER LIMIT", "MATCH (p:Person)-[:KNOWS]->(f) RETURN f.id AS id ORDER BY f.age, id LIMIT 1", "city"),
]


def run(name, query, kind, iterations=ITER):
    times, rows, error = [], None, None
    params = [{"id": i} for i in IDS] if kind == "id" else [{"city": c} for c in CITIES]
    params = params[:max(iterations, 2)]
    with session() as s:
        for p in params[:2]:
            try:
                s.run(Query(query, timeout=30), **p).consume()
            except Exception as err:  # noqa: BLE001
                return {"name": name, "error": str(err).splitlines()[0][:160]}
        for p in params:
            started = time.perf_counter()
            result = list(s.run(Query(query, timeout=30), **p))
            times.append((time.perf_counter() - started) * 1000)
            rows = (rows or 0) + len(result)
    times.sort()
    return {"name": name, "p50": statistics.median(times), "p95": times[max(int(len(times) * 0.95) - 1, 0)],
            "max": times[-1], "rows": rows, "error": error}


result = {"label": LABEL}
if LOAD:
    result["load_s"] = load()
    json.dump(result, open(OUT, "w"))
    print(f"load {result['load_s']:.1f}s")
    driver.close()
    sys.exit(0)
import os

LIGHT = os.environ.get("BENCH_LIGHT") == "1"  # no 100k-row or write workloads
result["workloads"] = [run(*w) for w in COMMON + NEW] + (
    [] if LIGHT else [run(*w, iterations=3) for w in HEAVY])


def write_workload():
    """Last, because it changes the graph: 400 relationships from one MATCH."""
    with session() as s:
        started = time.perf_counter()
        s.run(Query("MATCH (a:Person {city: 'c3'}), (b:Person {id: 1}) "
                    "CREATE (a)-[:TAGGED]->(b)", timeout=30)).consume()
        elapsed = (time.perf_counter() - started) * 1000
        rows = s.run("MATCH (a:Person)-[:TAGGED]->(b {id: 1}) RETURN count(*) AS n").single()[0]
    return {"name": "w01 MATCH CREATE 400 rels", "p50": elapsed, "p95": elapsed, "max": elapsed,
            "rows": rows, "error": None}


try:
    if not LIGHT:
        result["workloads"].append(write_workload())
except Exception as err:  # noqa: BLE001
    result["workloads"].append({"name": "w01 MATCH CREATE 400 rels", "error": str(err).splitlines()[0][:160]})
json.dump(result, open(OUT, "w"), indent=1)
for w in result["workloads"]:
    if w.get("error"):
        print(f"{w['name']:28s} ERROR {w['error']}")
    else:
        print(f"{w['name']:28s} p50 {w['p50']:9.2f}  p95 {w['p95']:9.2f}  rows {w['rows']}")
driver.close()
