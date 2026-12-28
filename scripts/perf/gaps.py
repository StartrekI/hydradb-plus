"""Cost of the new features against their nearest equivalent, on the loaded graph.
usage: gaps.py <bolt uri> <token>"""
import statistics
import sys
import time

from neo4j import GraphDatabase, Query

URI, TOKEN = sys.argv[1:3]
driver = GraphDatabase.driver(URI, auth=("neo4j", TOKEN))
IDS = [11, 4242, 777, 15000, 9001]
CITY = "c7"  # 400 people


def timed(query, params, n=5):
    times, rows, err = [], 0, None
    with driver.session(database="default") as s:
        for i in range(n):
            p = params(i)
            t = time.perf_counter()
            try:
                rows = len(list(s.run(Query(query, timeout=30), **p)))
            except Exception as e:  # noqa: BLE001
                return None, str(e).splitlines()[0][:150]
            times.append((time.perf_counter() - t) * 1000)
    return (statistics.median(times), rows), None


def show(label, query, params=lambda i: {"id": IDS[i % len(IDS)]}, n=5):
    r, err = timed(query, params, n)
    print(f"  {label:44s} " + (f"ERROR {err}" if err else f"{r[0]:9.2f} ms  rows {r[1]}"))
    return r


city = lambda i: {"city": CITY}
print("G1 relationship types and direction")
show("typed  -[:KNOWS]->        1-hop", "MATCH (a {id: $id})-[:KNOWS]->(b) RETURN b.id AS id")
show("untyped -[r]->  (3 types) 1-hop", "MATCH (a {id: $id})-[r]->(b) RETURN b.id AS id")
show("3 typed queries, run back to back (sum)", "MATCH (a {id: $id})-[:KNOWS]->(b) RETURN b.id AS id")
show("  ... LIKES", "MATCH (a {id: $id})-[:LIKES]->(b) RETURN b.id AS id")
show("  ... WORKS_WITH", "MATCH (a {id: $id})-[:WORKS_WITH]->(b) RETURN b.id AS id")
show("directed -[:KNOWS]->", "MATCH (a {id: $id})-[:KNOWS]->(b) RETURN count(*) AS n")
show("undirected -[:KNOWS]-", "MATCH (a {id: $id})-[:KNOWS]-(b) RETURN count(*) AS n")
show("untyped 2-hop", "MATCH (a {id: $id})-[r1]->(b)-[r2]->(c) RETURN count(*) AS n")

print("G2 variable-length")
show("*1..3 fixed source", "MATCH (a {id: $id})-[:KNOWS*1..3]->(b) RETURN count(*) AS n")
show("*1..6 fixed source", "MATCH (a {id: $id})-[:KNOWS*1..6]->(b) RETURN count(*) AS n")
show("* unbounded fixed source (whole graph)", "MATCH (a {id: $id})-[:KNOWS*]->(b) RETURN count(*) AS n", n=3)
show("* unbounded undirected KNOWS", "MATCH (a {id: $id})-[:KNOWS*]-(b) RETURN count(*) AS n", n=3)
show("* unbounded WORKS_WITH (long chains)", "MATCH (a {id: $id})-[:WORKS_WITH*]->(b) RETURN count(*) AS n", n=3)
show("*1..2 from 1 source", "MATCH (a {id: $id})-[:KNOWS*1..2]->(b) RETURN count(*) AS n")
show("*1..2 from 400 label-matched sources", "MATCH (a:Person {city: $city})-[:KNOWS*1..2]->(b) RETURN count(*) AS n", city, n=3)

print("G3 WITH stages")
show("RETURN count(*) over 20k people", "MATCH (p:Person) RETURN count(*) AS n", city, n=3)
show("WITH p (whole nodes) RETURN count(*)", "MATCH (p:Person) WITH p RETURN count(*) AS n", city, n=3)
show("WITH p.age AS a RETURN count(*)", "MATCH (p:Person) WITH p.age AS a RETURN count(*) AS n", city, n=3)
show("ORDER BY LIMIT 1 in RETURN (100k rows)", "MATCH (p:Person)-[:KNOWS]->(f) RETURN f.id AS id ORDER BY f.age, id LIMIT 1", city, n=3)
show("ORDER BY LIMIT 1 in WITH (100k rows)", "MATCH (p:Person)-[:KNOWS]->(f) WITH f ORDER BY f.age, f.id LIMIT 1 RETURN f.id AS id", city, n=3)
show("one MATCH, 400 sources", "MATCH (p:Person {city: $city})-[:KNOWS]->(f) RETURN count(*) AS n", city)
show("MATCH, WITH p, MATCH (same answer)", "MATCH (p:Person {city: $city}) WITH p MATCH (p)-[:KNOWS]->(f) RETURN count(*) AS n", city)
show("two MATCH clauses (same answer)", "MATCH (p:Person {city: $city}) MATCH (p)-[:KNOWS]->(f) RETURN count(*) AS n", city)

print("G4 entity values and functions")
show("RETURN f.name over 400x5 rows", "MATCH (p:Person {city: $city})-[:KNOWS]->(f) RETURN f.name AS n", city)
show("RETURN f (whole node)", "MATCH (p:Person {city: $city})-[:KNOWS]->(f) RETURN f", city)
show("RETURN properties(f)", "MATCH (p:Person {city: $city})-[:KNOWS]->(f) RETURN properties(f) AS f", city)
show("WHERE f.age > 40", "MATCH (p:Person {city: $city})-[:KNOWS]->(f) WHERE f.age > 40 RETURN count(*) AS n", city)
show("WHERE f.age * 2 > 80 (arithmetic)", "MATCH (p:Person {city: $city})-[:KNOWS]->(f) WHERE f.age * 2 > 80 RETURN count(*) AS n", city)
show("WHERE toUpper(f.name) STARTS WITH 'P1'", "MATCH (p:Person {city: $city})-[:KNOWS]->(f) WHERE toUpper(f.name) STARTS WITH 'P1' RETURN count(*) AS n", city)

print("G5 writes")
with driver.session(database="default") as s:
    t = time.perf_counter()
    s.run("MATCH (a:Person {city: 'c3'}), (b:Person {id: 1}) CREATE (a)-[:TAGGED]->(b)").consume()
    one = (time.perf_counter() - t) * 1000
    rows = [{"src": i, "dst": 2} for i in range(4, 20000, 50)]
    t = time.perf_counter()
    s.run("UNWIND $rows AS row MATCH (s:Person {id: row.src}), (d:Person {id: row.dst}) CREATE (s)-[:TAGGED2]->(d)", rows=rows).consume()
    batch = (time.perf_counter() - t) * 1000
print(f"  {'MATCH ... CREATE, 400 relationships':44s} {one:9.2f} ms")
print(f"  {'UNWIND batch CREATE, 400 relationships':44s} {batch:9.2f} ms")
driver.close()
