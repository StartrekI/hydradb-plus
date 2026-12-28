"""Large end-to-end run against a HydraDB node in Docker, with Neo4j as the oracle.

usage: scenarios.py <hydra bolt> <hydra http> <hydra admin> <token>
                    <neo4j bolt> <neo4j password> <toxiproxy api> <container> <report dir>

Environment: E2E_N (people, default 50000), E2E_PHASE_SECONDS (default 20).

Phases, each with wall time, container CPU/memory samples, and a diff of the
node's own /metrics (queries, failures by class, rows, cache hits/misses/
evictions, write commits/retries, backpressure):

  P1  load                 vertices, structural edges and relationship records
                           into both databases; batch latency and rows/s
  P2  differential         a battery compared with Neo4j row for row, with both
                           databases' latency per query
  P3  unbounded            `*` reachability against a BFS of the generated edges
  P4  latency profile      each representative query 30x: p50/p95/p99/max
  P5  concurrency sweep    mixed reads at 1, 4, 8, 16, 32 clients: qps, latency
  P6  mixed read/write     readers during writes: monotonic counts, exact totals,
                           read and write qps and latency
  P7  storage latency      the profile again at 0, 10 and 50 ms added per S3 request
  P8  limits and errors    refusals are fast, classified, and leave the node healthy
  P9  bulk create          one MATCH ... CREATE over every person: time, atomicity
  P10 http                 HTTP vs Bolt values, HTTP latency, paging a large result
  P11 restart              time to ready, cold first queries, graph fingerprint

Writes results.json and report.md (with a Gaps section) into the report dir.
"""
import collections
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from neo4j import GraphDatabase, Query

HYDRA, HTTP, ADMIN, TOKEN, NEO, NEO_PASSWORD, TOXI, CONTAINER, OUT = sys.argv[1:10]
N = int(os.environ.get("E2E_N", "50000"))
PHASE_SECONDS = float(os.environ.get("E2E_PHASE_SECONDS", "20"))
os.makedirs(OUT, exist_ok=True)

hydra = GraphDatabase.driver(HYDRA, auth=("neo4j", TOKEN), max_connection_pool_size=64)
neo = GraphDatabase.driver(NEO, auth=("neo4j", NEO_PASSWORD), max_connection_pool_size=16)
REPORT = {"config": {"people": N, "phase_seconds": PHASE_SECONDS}, "phases": [], "checks": [], "gaps": []}


# ---------------------------------------------------------------- helpers

def run(driver, database, query, timeout=300, **params):
    with driver.session(database=database) as session:
        return [tuple(r.values()) for r in session.run(Query(query, timeout=timeout), **params)]


# HydraDB refuses a client transaction timeout above its 30 s runtime limit
# (recorded as a gap below), so its queries ask for exactly the limit.
HYDRA_TIMEOUT = 30


def h(query, **params):
    return run(hydra, "default", query, timeout=HYDRA_TIMEOUT, **params)


def n(query, **params):
    return run(neo, "neo4j", query, **params)


def timed(fn, *args, **kwargs):
    started = time.perf_counter()
    value = fn(*args, **kwargs)
    return value, (time.perf_counter() - started) * 1000


def pct(values, p):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(p / 100 * (len(ordered) - 1))))]


def summary(values):
    return {"n": len(values), "p50": pct(values, 50), "p95": pct(values, 95), "p99": pct(values, 99),
            "max": max(values) if values else None, "mean": statistics.mean(values) if values else None}


def check(name, ok, detail=""):
    REPORT["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"\n      {detail[:600]}" if detail and not ok else ""), flush=True)


def gap(area, finding):
    REPORT["gaps"].append({"area": area, "finding": finding})
    print(f"GAP   [{area}] {finding}", flush=True)


def norm(value):
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", float(f"{float(value):.10g}"))
    if isinstance(value, list):
        return ("list", tuple(sorted(map(repr, map(norm, value)))))
    if isinstance(value, dict):
        return ("map", tuple(sorted((k, norm(v)) for k, v in value.items())))
    if hasattr(value, "labels") and hasattr(value, "items"):
        return ("node", tuple(sorted(value.labels)), tuple(sorted((k, norm(v)) for k, v in value.items())))
    if hasattr(value, "type") and hasattr(value, "items"):
        return ("rel", value.type, tuple(sorted((k, norm(v)) for k, v in value.items())))
    return (type(value).__name__, value)


def metrics():
    """The node's counters and gauges, label sets included, histograms as sum/count."""
    values = {}
    try:
        with urllib.request.urlopen(f"{ADMIN}/metrics", timeout=10) as response:
            text = response.read().decode()
    except Exception:  # noqa: BLE001 - a missing scrape is reported as empty
        return values
    for line in text.splitlines():
        if not line or line.startswith("#") or "_bucket{" in line:
            continue
        name, _, value = line.rpartition(" ")
        try:
            values[name] = float(value)
        except ValueError:
            pass
    return values


def metrics_diff(before, after):
    diff = {}
    for key, value in after.items():
        delta = value - before.get(key, 0.0)
        if delta > 0 and not key.startswith(("graph_cache_entries", "graph_cache_resident_bytes", "graph_runtime_ready")):
            diff[key] = delta
    for key in after:
        if key.startswith(("graph_cache_entries", "graph_cache_resident_bytes")):
            diff[key + " (gauge)"] = after[key]
    return diff


class Sampler:
    """Container CPU% and memory, sampled every second by `docker stats`."""

    def __init__(self):
        self.samples, self._stop = [], threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}", CONTAINER],
                                     capture_output=True, text=True, timeout=15).stdout.strip()
                stats = json.loads(out)
                cpu = float(stats["CPUPerc"].rstrip("%"))
                used = stats["MemUsage"].split("/")[0].strip()
                scale = {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "B": 1 / 1048576}
                unit = next(u for u in ("GiB", "MiB", "KiB", "B") if used.endswith(u))
                self.samples.append((cpu, float(used[: -len(unit)]) * scale[unit]))
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(1.0)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def node_memory():
    """graph-node's own resident and peak memory (it is PID 1 in the container), MiB."""
    out = subprocess.run(["docker", "exec", CONTAINER, "grep", "-E", "VmRSS|VmHWM", "/proc/1/status"],
                         capture_output=True, text=True).stdout
    return {line.split(":")[0]: round(int(line.split()[1]) / 1024) for line in out.splitlines()}


class Phase:
    def __init__(self, name):
        self.name, self.data = name, {}

    def __enter__(self):
        print(f"\n=== {self.name}", flush=True)
        self.before, self.started = metrics(), time.time()
        self.sampler = Sampler().__enter__()
        return self

    def __exit__(self, *exc):
        self.sampler.__exit__()
        cpu = [c for c, _ in self.sampler.samples]
        mem = [m for _, m in self.sampler.samples]
        REPORT["phases"].append({
            "name": self.name, "seconds": round(time.time() - self.started, 2), "data": self.data,
            "cpu_percent": {"mean": statistics.mean(cpu) if cpu else None, "max": max(cpu) if cpu else None},
            "memory_mib": {"start": mem[0] if mem else None, "max": max(mem) if mem else None,
                           "end": mem[-1] if mem else None},
            "node_metrics": metrics_diff(self.before, metrics()),
            "node_process_mib": node_memory(),
        })
        json.dump(REPORT, open(f"{OUT}/results.json", "w"), indent=1, default=str)


def toxic(latency_ms):
    request = urllib.request.Request(f"{TOXI}/proxies/s3/toxics/latency", method="DELETE")
    try:
        urllib.request.urlopen(request, timeout=10)
    except Exception:  # noqa: BLE001
        pass
    if latency_ms:
        body = json.dumps({"name": "latency", "type": "latency", "stream": "downstream",
                           "attributes": {"latency": latency_ms, "jitter": max(1, latency_ms // 10)}}).encode()
        urllib.request.urlopen(urllib.request.Request(f"{TOXI}/proxies/s3/toxics", data=body, method="POST"),
                               timeout=10)


def ready(timeout_s=600):
    started = time.time()
    while time.time() - started < timeout_s:
        try:
            with urllib.request.urlopen(f"{ADMIN}/readyz", timeout=5):
                return time.time() - started
        except Exception:  # noqa: BLE001
            time.sleep(0.25)
    return None


# ---------------------------------------------------------------- the graph

rng = random.Random(2026)
CITIES = [f"c{i}" for i in range(50)]
PEOPLE = [{"id": i, "name": f"p{i}", "age": i % 90, "city": CITIES[i % 50]} for i in range(N)]
KNOWS = sorted({(i, rng.randrange(N)) for i in range(N) for _ in range(5)})
LIKES = sorted({(i, rng.randrange(N)) for i in range(N) for _ in range(2)})
WORKS = sorted({(i, rng.randrange(N)) for i in range(N)})
RATED = [(i, rng.randrange(N), rng.randrange(5), 50_000_000 + 2 * i + k) for i in range(N) for k in range(2)]
TOTAL_RELS = len(KNOWS) + len(LIKES) + len(WORKS) + len(RATED)


SAMPLE = random.Random(5).sample(range(N), 200)


def sampled_degrees():
    """Outgoing relationships per type for 200 fixed people: an exact check that
    does not need a whole-graph aggregate (those exceed the 30 s limit here)."""
    out = {}
    for i in SAMPLE:
        for t, c in h("MATCH (a:Person {id: $id})-[r]->(b) RETURN type(r) AS t, count(*) AS c ORDER BY t", id=i):
            out[(i, t)] = c
    return out


def generated_degrees():
    out = collections.Counter()
    sample = set(SAMPLE)
    for t, edges in (("KNOWS", KNOWS), ("LIKES", LIKES), ("WORKS_WITH", WORKS)):
        for a, _ in edges:
            if a in sample:
                out[(a, t)] += 1
    for a, *_ in RATED:
        if a in sample:
            out[(a, "RATED")] += 1
    return dict(out)


def p1_load():
    with Phase("P1 load") as phase:
        batches = collections.defaultdict(list)
        with hydra.session(database="default") as s:
            steps = phase.data.setdefault("node RSS MiB after each step", {})

            def batch(kind, query, rows):
                for start in range(0, len(rows), 1000):
                    chunk = rows[start:start + 1000]
                    try:
                        _, ms = timed(lambda: s.run(Query(query, timeout=HYDRA_TIMEOUT), rows=chunk).consume())
                    except Exception as err:  # noqa: BLE001 - a timed-out batch is a finding; finish the load
                        gap("load", f"{kind} batch {start // 1000} ({len(chunk)} rows) failed: {str(err).splitlines()[0][:160]}; "
                            f"retried as 100-row batches")
                        ms = 0.0
                        for piece in range(0, len(chunk), 100):
                            ms += timed(lambda: s.run(Query(query, timeout=HYDRA_TIMEOUT),
                                                      rows=chunk[piece:piece + 100]).consume())[1]
                    batches[kind].append(ms)
                    if ms > 2000:
                        waits = sum(v for k, v in metrics().items() if k.startswith("graph_backpressure_waits"))
                        mem = phase.sampler.samples[-1][1] if phase.sampler.samples else 0
                        print(f"  slow batch: {kind} #{start // 1000} {ms:.0f} ms, backpressure waits {waits:.0f}, "
                              f"container {mem:.0f} MiB", flush=True)
                steps[kind] = node_memory().get("VmRSS")
            batch("vertices", "UNWIND $rows AS row MERGE (n {id: row.id}) "
                  "SET n:Person, n.name = row.name, n.age = row.age, n.city = row.city", PEOPLE)
            for edge_type, edges in (("KNOWS", KNOWS), ("LIKES", LIKES), ("WORKS_WITH", WORKS)):
                batch(f"structural {edge_type}",
                      f"UNWIND $rows AS row MATCH (a:Person {{id: row.s}}), (b:Person {{id: row.d}}) CREATE (a)-[:{edge_type}]->(b)",
                      [{"s": a, "d": b} for a, b in edges])
            batch("records RATED", "UNWIND $rows AS row MATCH (a:Person {id: row.s}), (b:Person {id: row.d}) "
                  "CREATE (a)-[:RATED {id: row.rid, score: row.score}]->(b)",
                  [{"s": a, "d": b, "score": sc, "rid": rid} for a, b, sc, rid in RATED])
        sizes = {"vertices": len(PEOPLE), "structural KNOWS": len(KNOWS), "structural LIKES": len(LIKES),
                 "structural WORKS_WITH": len(WORKS), "records RATED": len(RATED)}
        for kind, values in batches.items():
            phase.data[f"hydradb {kind} (1000-row batches, ms)"] = {
                **summary(values), "rows_per_s": round(sizes[kind] / (sum(values) / 1000), 1)}
        started = time.time()
        with neo.session(database="neo4j") as s:
            s.run("MATCH (x) CALL (x) { DETACH DELETE x } IN TRANSACTIONS OF 10000 ROWS").consume()
            s.run("CREATE INDEX person_id IF NOT EXISTS FOR (p:Person) ON (p.id)").consume()
            s.run("CALL db.awaitIndexes()").consume()
            for start in range(0, N, 5000):
                s.run("UNWIND $rows AS row CREATE (p:Person) SET p = row", rows=PEOPLE[start:start + 5000]).consume()
            for edge_type, edges in (("KNOWS", KNOWS), ("LIKES", LIKES), ("WORKS_WITH", WORKS)):
                rows = [{"s": a, "d": b} for a, b in edges]
                for start in range(0, len(rows), 5000):
                    s.run(f"UNWIND $rows AS row MATCH (a:Person {{id: row.s}}), (b:Person {{id: row.d}}) "
                          f"CREATE (a)-[:{edge_type}]->(b)", rows=rows[start:start + 5000]).consume()
            rows = [{"s": a, "d": b, "score": sc, "rid": rid} for a, b, sc, rid in RATED]
            for start in range(0, len(rows), 5000):
                s.run("UNWIND $rows AS row MATCH (a:Person {id: row.s}), (b:Person {id: row.d}) "
                      "CREATE (a)-[:RATED {id: row.rid, score: row.score}]->(b)", rows=rows[start:start + 5000]).consume()
        phase.data["neo4j load seconds"] = round(time.time() - started, 1)
        phase.data["graph"] = {"people": N, "relationships": TOTAL_RELS}
        steps["after neo4j load (node idle)"] = node_memory().get("VmRSS")
        got, expected = sampled_degrees(), generated_degrees()
        steps["after 200 sampled 1-hop queries"] = node_memory().get("VmRSS")
        grown = (steps["after 200 sampled 1-hop queries"] or 0) - (steps["after neo4j load (node idle)"] or 0)
        if grown > 512:
            gap("memory", f"200 small 1-hop queries grew the node by {grown} MiB: something retains read buffers")
        h("MATCH (p:Person) RETURN count(*) AS c, sum(p.age) AS s")
        steps["after one 50k-node scan"] = node_memory().get("VmRSS")
        check("P1 every loaded relationship is readable (per-type degrees of 200 sampled people)",
              got == expected, f"{len(set(got.items()) ^ set(expected.items()))} differing (person, type) counts")
        query = "MATCH (:Person)-[r]->(:Person) RETURN type(r) AS t, count(*) AS c ORDER BY t"
        try:
            _, ms = timed(h, query)
            phase.data["whole-graph count by type ms"] = round(ms)
            steps["after the whole-graph count"] = node_memory().get("VmRSS")
        except Exception as err:  # noqa: BLE001
            phase.data["whole-graph count by type ms"] = f"over {HYDRA_TIMEOUT} s"
            steps["after the timed-out whole-graph count"] = node_memory().get("VmRSS")
            gap("whole-graph aggregation", f"counting {TOTAL_RELS:,} relationships by type exceeds the {HYDRA_TIMEOUT} s "
                f"limit ({str(err).splitlines()[0][-90:]}); Neo4j answers from its count store")


BATTERY = [
    "MATCH (p:Person) RETURN count(*) AS c",
    "MATCH (:Person)-[:KNOWS]->(:Person) RETURN count(*) AS c",
    "MATCH (:Person)-[:RATED]->(:Person) RETURN count(*) AS c",
    "MATCH (p:Person) RETURN p.city AS city, count(*) AS n, avg(p.age) AS a ORDER BY city",
    "MATCH (a:Person)-[:KNOWS]->(b) RETURN b.city AS city, count(*) AS n, sum(b.age) AS s, min(b.age) AS lo, max(b.age) AS hi ORDER BY city",
    "MATCH (a:Person)-[r:RATED]->(b) RETURN r.score AS score, count(*) AS n ORDER BY score",
    "MATCH (a:Person)-[r:RATED]->(b) WHERE a.age < 20 RETURN a.city AS city, avg(r.score) AS avg, count(DISTINCT b) AS bs ORDER BY city",
    "MATCH (a:Person {city: 'c3'})-[:KNOWS]->(b)-[:RATED]->(c) RETURN count(*) AS c",
    "MATCH (a:Person {city: 'c3'})-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN count(*) AS c, count(DISTINCT c) AS d",
    "MATCH (a:Person {city: 'c5'})-[:KNOWS]->(b)-[:KNOWS]->(c)-[:KNOWS]->(d) RETURN count(*) AS c",
    "MATCH (a:Person {city: 'c7'})-[:KNOWS*1..2]->(b) RETURN count(DISTINCT b) AS c",
    "MATCH (a:Person {city: 'c8'})-[:KNOWS*1..2]->(b) RETURN a.id AS a, count(DISTINCT b) AS c ORDER BY a LIMIT 50",
    "MATCH (a:Person {city: 'c9'})-[:KNOWS|LIKES]->(b) RETURN count(*) AS c",
    "MATCH (a:Person {city: 'c10'})-[r]->(b) RETURN type(r) AS t, count(*) AS c ORDER BY t",
    "MATCH (a:Person {city: 'c11'})-[:KNOWS]-(b) RETURN count(*) AS c",
    "MATCH (a:Person {city: 'c12'})-[:WORKS_WITH|RATED]-(b) RETURN count(*) AS c",
    "MATCH (p:Person) RETURN p.id AS id ORDER BY p.age DESC, id LIMIT 7",
    "MATCH (p:Person)-[:KNOWS]->(f) RETURN f.id AS id ORDER BY f.age, id SKIP 3 LIMIT 5",
    "MATCH (p:Person)-[:KNOWS]->(f) WITH f, count(p) AS fans ORDER BY fans DESC, f.id LIMIT 5 RETURN f.id AS id, fans",
    "MATCH (p:Person) WHERE p.age > 88 OPTIONAL MATCH (p)-[:LIKES]->(q) RETURN p.id AS p, count(q) AS c ORDER BY p LIMIT 40",
    "MATCH (p:Person {id: 42}) RETURN p, properties(p) AS props",
    "MATCH (a:Person {id: 42})-[r:RATED]->(b) RETURN r, b.id AS b ORDER BY b",
    "MATCH (p:Person) WHERE toUpper(p.name) STARTS WITH 'P12' AND p.age % 2 = 0 RETURN count(*) AS c",
    "MATCH (p:Person) WITH p.city AS city, avg(p.age) AS a WHERE a > 44.4 RETURN city ORDER BY city",
    "MATCH (a:Person)-[:KNOWS]->(b) WHERE a.city = b.city RETURN count(*) AS c",
    "MATCH (a:Person {id: 7})-[:KNOWS]->(b)-[:KNOWS]->(c) WHERE c.id <> a.id RETURN DISTINCT c.id AS id ORDER BY id",
    "MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(a) RETURN count(*) AS c",
    "MATCH (a:Person {city: 'c12'}), (b:Person {city: 'c12'}) WHERE a.id < b.id AND a.age = b.age RETURN count(*) AS c",
    "MATCH (a:Person {city: 'c13'}) WITH a ORDER BY a.age DESC, a.id LIMIT 20 MATCH (a)-[:KNOWS]->(b) RETURN count(*) AS c",
    "MATCH (a:Person {city: 'c14'})-[:RATED]->(b) RETURN b.city AS city, collect(DISTINCT a.id)[0] IS NOT NULL AS any ORDER BY city LIMIT 5",
    "MATCH (a:Person {city: 'c15'}) RETURN a.age % 10 AS bucket, count(*) AS n, toString(min(a.id)) AS first ORDER BY bucket",
    "MATCH (a:Person)-[:WORKS_WITH]->(b)-[:WORKS_WITH]->(c) WHERE a.city = 'c16' RETURN count(*) AS c",
    "MATCH (a:Person {city: 'c17'})-[:KNOWS]->(b) RETURN DISTINCT b.city AS city ORDER BY city",
    "MATCH (a:Person)-[:LIKES]->(b) WHERE a.city IN ['c18', 'c19'] AND b.age >= 45 RETURN count(*) AS c",
    "MATCH (a:Person {city: 'c20'})-[r:RATED]->(b) WHERE r.score >= 3 RETURN count(*) AS c, sum(r.score) AS s",
]


def p2_differential():
    with Phase("P2 differential vs Neo4j") as phase:
        disagreements, hydra_ms, neo_ms, slower, per_query = [], [], [], [], []
        for query in BATTERY:
            record = {"query": query}
            per_query.append(record)
            try:
                got, first = timed(h, query)
            except Exception as err:  # noqa: BLE001
                disagreements.append(f"{query}\n        hydradb error: {str(err).splitlines()[0][:160]}")
                record["hydradb error"] = str(err).splitlines()[0][:300]
                continue
            # First run, then the median of three: cold and warm cost both.
            hms = statistics.median([first] + [timed(h, query)[1] for _ in range(2)])
            expected, nfirst = timed(n, query)
            nms = statistics.median([nfirst] + [timed(n, query)[1] for _ in range(2)])
            record.update({"hydradb first ms": round(first, 1), "hydradb ms": round(hms, 1),
                           "neo4j first ms": round(nfirst, 1), "neo4j ms": round(nms, 1),
                           "ratio": round(hms / max(nms, 1), 1), "rows": len(got)})
            hydra_ms.append(hms)
            neo_ms.append(nms)
            if hms > 10 * max(nms, 5):
                slower.append((round(hms / max(nms, 1), 1), query, round(hms), round(nms)))
            left = [tuple(map(norm, r)) for r in expected]
            right = [tuple(map(norm, r)) for r in got]
            if "ORDER BY" not in query:
                left, right = sorted(left, key=repr), sorted(right, key=repr)
            record["agrees"] = left == right
            if left != right:
                disagreements.append(f"{query}\n        neo4j:   {str(expected)[:200]}\n        hydradb: {str(got)[:200]}")
        phase.data["queries"] = len(BATTERY)
        phase.data["per query"] = per_query
        phase.data["hydradb ms"] = summary(hydra_ms)
        phase.data["neo4j ms"] = summary(neo_ms)
        phase.data["hydradb >10x slower than neo4j"] = sorted(slower, reverse=True)
        check(f"P2 {len(BATTERY) - len(disagreements)}/{len(BATTERY)} battery queries agree with Neo4j",
              not disagreements, "\n      ".join(disagreements))
        for ratio, query, hms, nms in sorted(slower, reverse=True)[:5]:
            gap("performance vs Neo4j", f"{ratio}x slower ({hms} ms vs {nms} ms): {query}")


def reach(start, edges):
    adj = collections.defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
    seen, frontier = set(), [start]
    while frontier:
        nxt = []
        for v in frontier:
            for w in adj.get(v, ()):
                if w not in seen:
                    seen.add(w)
                    nxt.append(w)
        frontier = nxt
    return seen


def p3_unbounded():
    with Phase("P3 unbounded traversal") as phase:
        bad, times = [], []
        for start in (7, 1234, N - 1):
            expected = reach(start, WORKS)
            got, ms = timed(h, "MATCH (a {id: $id})-[:WORKS_WITH*]->(b) RETURN DISTINCT b.id AS id", id=start)
            times.append(ms)
            if {r[0] for r in got} != expected:
                bad.append(f"WORKS_WITH* from {start}: expected {len(expected)}, got {len(got)}")
        # Reachable vertices are `count(DISTINCT b)`: `count(*)` over `*` counts
        # relationship-unique paths, as in Neo4j, which a BFS does not.
        many, ms = timed(h, "MATCH (a:Person {city: 'c21'})-[:WORKS_WITH*]->(b) RETURN a.id AS a, count(DISTINCT b) AS c ORDER BY a")
        phase.data["multi-source (1000 sources) ms"] = round(ms)
        for a, count in many[:40]:
            if count != len(reach(a, WORKS)):
                bad.append(f"multi-source WORKS_WITH* from {a}: expected {len(reach(a, WORKS))}, got {count}")
        big, ms = timed(h, "MATCH (a {id: 3})-[:KNOWS*]->(b) RETURN count(DISTINCT b) AS c")
        phase.data["whole-graph KNOWS* reach ms"] = round(ms)
        if big[0][0] != len(reach(3, KNOWS)):
            bad.append(f"KNOWS* from 3: expected {len(reach(3, KNOWS))}, got {big[0][0]}")
        phase.data["single-source ms"] = summary(times)
        check("P3 unbounded * equals a BFS of the generated edges (single and multi-source)", not bad, "; ".join(bad))


PROFILE = {
    "1-hop ids": ("MATCH (a {id: $id})-[:KNOWS]->(b) RETURN b.id AS id", "id"),
    "1-hop props": ("MATCH (a {id: $id})-[:KNOWS]->(b) RETURN b.name AS n, b.age AS a", "id"),
    "1-hop records": ("MATCH (a {id: $id})-[r:RATED]->(b) RETURN b.id AS b, r.score AS s", "id"),
    "2-hop": ("MATCH (a {id: $id})-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN c.name AS n", "id"),
    "3-hop count": ("MATCH (a {id: $id})-[:KNOWS]->(b)-[:KNOWS]->(c)-[:KNOWS]->(d) RETURN count(*) AS c", "id"),
    "untyped 1-hop": ("MATCH (a {id: $id})-[r]->(b) RETURN b.id AS id", "id"),
    "undirected 1-hop": ("MATCH (a {id: $id})-[:KNOWS]-(b) RETURN b.id AS id", "id"),
    "*1..3 count": ("MATCH (a {id: $id})-[:KNOWS*1..3]->(b) RETURN count(*) AS c", "id"),
    "whole node": ("MATCH (a {id: $id})-[:KNOWS]->(b) RETURN b", "id"),
    "label+prop scan": ("MATCH (p:Person {city: $city}) RETURN p.id AS id", "city"),
    "group+order": ("MATCH (p:Person {city: $city})-[:KNOWS]->(f) RETURN f.city AS c, count(*) AS n ORDER BY n DESC LIMIT 5", "city"),
    "WITH aggregate": ("MATCH (p:Person {city: $city})-[:RATED]->(f) WITH f.city AS c, avg(f.age) AS a ORDER BY a DESC LIMIT 3 RETURN c, a", "city"),
    "OPTIONAL": ("MATCH (p:Person {city: $city}) OPTIONAL MATCH (p)-[:WORKS_WITH]->(w) RETURN count(w) AS c", "city"),
    "functions": ("MATCH (p:Person {city: $city}) WHERE toLower(p.name) ENDS WITH '7' RETURN count(*) AS c", "city"),
    "two MATCH": ("MATCH (a {id: $id})-[:KNOWS]->(b) MATCH (b)-[:LIKES]->(c) RETURN count(*) AS c", "id"),
}


def profile(repeats=30):
    out = {}
    prng = random.Random(9)
    for name, (query, kind) in PROFILE.items():
        params = [{"id": prng.randrange(N)} if kind == "id" else {"city": prng.choice(CITIES)} for _ in range(repeats)]
        h(query, **params[0])
        times = [timed(h, query, **p)[1] for p in params]
        out[name] = summary(times)
    return out


def p4_profile():
    with Phase("P4 latency profile (30 runs each)") as phase:
        phase.data["queries"] = profile()
        q = phase.data["queries"]
        if q["*1..3 count"]["p50"] > 5 * q["3-hop count"]["p50"]:
            gap("variable-length paths", f"*1..3 count p50 {q['*1..3 count']['p50']:.1f} ms vs fixed 3-hop count "
                f"{q['3-hop count']['p50']:.1f} ms: the variable-length path does not use the row-match fast path")
        for name, stats in phase.data["queries"].items():
            if stats["p50"] and stats["p99"] / max(stats["p50"], 0.1) > 10 and stats["p99"] > 50:
                gap("tail latency", f"{name}: p99 {stats['p99']:.1f} ms is {stats['p99'] / stats['p50']:.0f}x p50 {stats['p50']:.1f} ms")


MIX = [q for q, _ in PROFILE.values()]
MIX_KIND = [k for _, k in PROFILE.values()]


def load_loop(seconds, stop_at, latencies, errors, seed):
    prng = random.Random(seed)
    with hydra.session(database="default") as s:
        while time.time() < stop_at:
            i = prng.randrange(len(MIX))
            params = {"id": prng.randrange(N)} if MIX_KIND[i] == "id" else {"city": prng.choice(CITIES)}
            started = time.perf_counter()
            try:
                s.run(Query(MIX[i], timeout=HYDRA_TIMEOUT), **params).consume()
                latencies.append((time.perf_counter() - started) * 1000)
            except Exception as err:  # noqa: BLE001
                errors.append(str(err).splitlines()[0][:120])


def p5_concurrency():
    with Phase("P5 concurrency sweep (mixed reads)") as phase:
        rows = []
        for clients in (1, 4, 8, 16, 32):
            latencies, errors = [], []
            stop_at = time.time() + PHASE_SECONDS
            threads = [threading.Thread(target=load_loop, args=(PHASE_SECONDS, stop_at, latencies, errors, c))
                       for c in range(clients)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            qps = len(latencies) / PHASE_SECONDS
            rows.append({"clients": clients, "qps": round(qps, 1), **summary(latencies), "errors": len(errors),
                         "error_samples": list(collections.Counter(errors).most_common(3))})
            print(f"  {clients:2d} clients: {qps:7.1f} qps  p50 {pct(latencies, 50):.1f}  p99 {pct(latencies, 99):.1f} ms  errors {len(errors)}", flush=True)
        phase.data["sweep"] = rows
        check("P5 no errors under concurrent reads", all(r["errors"] == 0 for r in rows),
              json.dumps([r for r in rows if r["errors"]])[:500])
        if rows[2]["qps"] < 1.5 * rows[0]["qps"]:
            gap("scalability", f"8 clients give {rows[2]['qps']} qps vs {rows[0]['qps']} with 1: under 1.5x")
        best = max(rows, key=lambda r: r["qps"])
        if best["clients"] < 32 and rows[-1]["qps"] < best["qps"] * 0.9:
            gap("scalability", f"throughput peaks at {best['qps']} qps with {best['clients']} clients and falls to "
                f"{rows[-1]['qps']} at 32 (p99 {rows[-1]['p99']:.0f} ms): contention past {best['clients']} clients")


def p6_mixed():
    with Phase("P6 mixed read/write") as phase:
        stop = threading.Event()
        problems, read_lat, write_lat = [], [], []

        def reader(query, index):
            last = -1
            with hydra.session(database="default") as s:
                while not stop.is_set():
                    started = time.perf_counter()
                    try:
                        value = s.run(Query(query, timeout=HYDRA_TIMEOUT)).single()[0]
                    except Exception as err:  # noqa: BLE001
                        problems.append(f"reader {index}: {str(err).splitlines()[0][:120]}")
                        return
                    read_lat.append((time.perf_counter() - started) * 1000)
                    if value < last:
                        problems.append(f"reader {index}: count went back {last} -> {value}")
                        return
                    last = value

        readers = [
            threading.Thread(target=reader, args=("MATCH (a:Person {city: 'c1'})-[r]->(b) RETURN count(*) AS c", 0)),
            threading.Thread(target=reader, args=("MATCH (a:Person {city: 'c1'})-[:NEWTYPE]->(b) RETURN count(*) AS c", 1)),
            threading.Thread(target=reader, args=("MATCH (a:Person {city: 'c2'})-[:LIKES]->(b) RETURN count(*) AS c", 2)),
            threading.Thread(target=reader, args=("MATCH (:Person)-[:RATED]->(:Person) RETURN count(*) AS c", 3)),
            threading.Thread(target=reader, args=("MATCH (a:Person {city: 'c1'})-[:NEWTYPE*]->(b) RETURN count(*) AS c", 4)),
        ]
        for t in readers:
            t.start()
        c1 = [p["id"] for p in PEOPLE if p["city"] == "c1"]
        c2 = [p["id"] for p in PEOPLE if p["city"] == "c2"]
        added_new, added_likes = 0, 0
        stop_at = time.time() + PHASE_SECONDS
        batch = 0
        while time.time() < stop_at and (batch + 1) * 25 <= len(c1):
            ids = c1[batch * 25:(batch + 1) * 25]
            _, ms = timed(h, "UNWIND $rows AS row MATCH (a:Person {id: row.s}), (b:Person {id: row.d}) CREATE (a)-[:NEWTYPE]->(b)",
                          rows=[{"s": i, "d": (i + 1) % N} for i in ids])
            write_lat.append(ms)
            added_new += len(ids)
            # A structural-only type gains relationship records mid-run.
            _, ms = timed(h, "MATCH (a:Person {id: $s}), (b:Person {id: $d}) CREATE (a)-[:LIKES {w: 1}]->(b)",
                          s=c2[batch % len(c2)], d=batch)
            write_lat.append(ms)
            added_likes += 1
            batch += 1
        stop.set()
        for t in readers:
            t.join()
        final = h("MATCH (a:Person {city: 'c1'})-[:NEWTYPE]->(b) RETURN count(*) AS c")[0][0]
        likes = h("MATCH (:Person)-[r:LIKES]->(:Person) RETURN count(*) AS c")[0][0]
        if final != added_new:
            problems.append(f"NEWTYPE count {final}, expected {added_new}")
        if likes != len(LIKES) + added_likes:
            problems.append(f"LIKES count {likes}, expected {len(LIKES) + added_likes}")
        phase.data.update({"reads": summary(read_lat), "read_qps": round(len(read_lat) / PHASE_SECONDS, 1),
                           "writes": summary(write_lat), "write_qps": round(len(write_lat) / PHASE_SECONDS, 1),
                           "relationships written": added_new + added_likes})
        check("P6 reads during writes: never go backwards, final counts exact", not problems, "; ".join(problems))


def p7_storage_latency():
    with Phase("P7 storage latency sensitivity") as phase:
        rows = {}
        for latency in (0, 10, 50):
            toxic(latency)
            subset = {k: PROFILE[k] for k in ("1-hop props", "1-hop records", "2-hop", "3-hop count", "group+order", "*1..3 count")}
            prng = random.Random(latency)
            out = {}
            for name, (query, kind) in subset.items():
                params = [{"id": prng.randrange(N)} if kind == "id" else {"city": prng.choice(CITIES)} for _ in range(15)]
                out[name] = summary([timed(h, query, **p)[1] for p in params])
            rows[f"{latency} ms"] = out
            print(f"  S3 +{latency} ms: " + ", ".join(f"{k} p50 {v['p50']:.1f}" for k, v in out.items()), flush=True)
        toxic(5)
        phase.data["profile by added S3 latency"] = rows
        for name in rows["0 ms"]:
            slope = (rows["50 ms"][name]["p50"] - rows["0 ms"][name]["p50"]) / 50
            if slope > 0.5:
                gap("object-storage latency", f"{name}: +{slope:.1f} ms per ms of S3 latency on a warm cache "
                    f"(p50 {rows['0 ms'][name]['p50']:.1f} -> {rows['50 ms'][name]['p50']:.1f} ms): it reads storage every run")


def p8_limits():
    with Phase("P8 limits and errors") as phase:
        cases = {
            "explicit range over the hop limit": "MATCH (a {id: 1})-[:KNOWS*1..40]->(b) RETURN count(*) AS c",
            "cartesian product over the row limits": "MATCH (a:Person), (b:Person) RETURN count(*) AS c",
            "unsupported syntax": "MATCH (a:Person {id: 1}) RETURN a.name =~ '(?=p).*'",
            "parse error": "MATCH (a RETURN a",
            "unknown function": "MATCH (a {id: 1}) RETURN nosuch(a.id) AS x",
            "division by zero": "MATCH (a {id: 1}) RETURN a.age / 0 AS x",
        }
        # `=~` and path variables are supported now (P2 and the TCK check
        # their answers); lookaround in a regex is still refused. The operand is
        # a stored string: `null =~ p` is null without compiling `p`.
        # Counting with multiplicities answers the cartesian count exactly
        # (|Person|², no pairs enumerated): an exact answer passes as well as a
        # refusal; any other number fails.
        exact = {"cartesian product over the row limits": N * N}
        out = {}
        for name, query in cases.items():
            started = time.perf_counter()
            try:
                rows = h(query)
                answer = rows[0][0] if rows else None
                out[name] = {"refused": False, "ms": round((time.perf_counter() - started) * 1000, 1),
                             "answer": answer if isinstance(answer, (int, float, str, bool, type(None))) else repr(answer)}
            except Exception as err:  # noqa: BLE001
                out[name] = {"refused": True, "ms": round((time.perf_counter() - started) * 1000, 1),
                             "code": getattr(err, "code", type(err).__name__), "message": str(err).splitlines()[0][:140]}
        try:
            with hydra.session(database="default") as session:
                session.run(Query("RETURN 1 AS x", timeout=120)).consume()
            out["client timeout 120 s (Neo4j caps it at the server limit)"] = {"refused": False}
        except Exception as err:  # noqa: BLE001
            out["client timeout 120 s (Neo4j caps it at the server limit)"] = {
                "refused": True, "ms": 0, "code": getattr(err, "code", ""), "message": str(err).splitlines()[0][:140]}
            gap("driver compatibility", f"a client transaction timeout above the 30 s limit is refused, not capped, "
                f"and classified {getattr(err, 'code', '?')}: drivers that set long timeouts fail every query")
        healthy = ready(30) is not None and h("MATCH (p:Person {id: 1}) RETURN p.id")[0][0] == 1
        phase.data["cases"] = out
        answered = lambda k, v: v["refused"] or (k in exact and v.get("answer") == exact[k])
        check("P8 every bad or oversized query is refused (or answered exactly)",
              all(answered(k, v) for k, v in out.items() if k in cases),
              json.dumps({k: v for k, v in out.items() if k in cases and not answered(k, v)}))
        check("P8 the node is healthy after the refusals", healthy)
        for name, v in out.items():
            if name not in cases:
                continue
            if v.get("refused") and v["ms"] > 5000:
                gap("admission", f"'{name}' took {v['ms']:.0f} ms to be refused")
            if v.get("refused") and "internal" in v["message"].lower():
                gap("error reporting", f"'{name}' surfaced as an internal error: {v['message']}")


def p9_bulk():
    with Phase("P9 bulk MATCH ... CREATE") as phase:
        _, ms = timed(h, "MATCH (a:Person), (b:Person {id: 0}) CREATE (a)-[:BULK]->(b)")
        count = h("MATCH (:Person)-[:BULK]->(b {id: 0}) RETURN count(*) AS c")[0][0]
        phase.data.update({"relationships": N, "ms": round(ms), "rows_per_s": round(N / (ms / 1000), 1)})
        check(f"P9 one MATCH ... CREATE wrote {N} relationships atomically", count == N, f"count {count}")


def http(query, params=None, page_size=None, cursor=None, query_id=None):
    body = {"cell_id": "cell-0", "query": query, "parameters": params or {}}
    if query_id:  # a cursor belongs to the query_id that opened it
        body["query_id"] = query_id
    if page_size:
        body["page_size"] = page_size
    if cursor is not None:
        body["cursor"] = cursor
    request = urllib.request.Request(f"{HTTP}/v1/graphs/default/query", data=json.dumps(body).encode(), method="POST",
                                     headers={"authorization": f"Bearer {TOKEN}", "x-graph-namespace": "smoke",
                                              "content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"HTTP {err.code} for {query[:80]!r}: {err.read().decode()[:300]}") from None


def p10_http():
    with Phase("P10 HTTP") as phase:
        bad, times = [], []
        for query in [
            "MATCH (p:Person {city: 'c6'}) RETURN p.id AS id, p.age AS age ORDER BY id LIMIT 50",
            "MATCH (a:Person)-[r:RATED]->(b) WHERE a.id < 100 RETURN a.id AS a, b.id AS b, r.score AS s ORDER BY a, b, s",
            "MATCH (a:Person {city: 'c6'})-[:KNOWS]->(b) RETURN b.city AS c, count(*) AS n ORDER BY c",
        ]:
            payload, ms = timed(http, query)
            times.append(ms)
            via_http = [tuple(norm(cell.get("value")) for cell in row) for row in payload["rows"]]
            via_bolt = [tuple(map(norm, r)) for r in h(query)]
            if via_http != via_bolt:
                bad.append(f"{query}: bolt {via_bolt[:2]} http {via_http[:2]}")
        ids, pages, cursor, query_id, started = set(), 0, None, None, time.perf_counter()
        while True:
            payload = http("MATCH (p:Person) RETURN p.id AS id ORDER BY id", None, 4096, cursor, query_id)
            query_id = payload["query_id"]
            pages += 1
            ids.update(row[0]["value"] for row in payload["rows"])
            cursor = payload.get("next_cursor")
            if cursor is None or pages > N:
                break
        ms = (time.perf_counter() - started) * 1000
        phase.data.update({"http ms": summary(times), "paged rows": len(ids), "pages of 4096": pages,
                           "paging total ms": round(ms), "ms per page": round(ms / pages, 1)})
        check("P10 HTTP and Bolt return the same values", not bad, "; ".join(bad))
        check(f"P10 cursor paging returns all {N} rows exactly once", len(ids) == N, f"{len(ids)} distinct over {pages} pages")
        first = timed(http, "MATCH (p:Person) RETURN p.id AS id ORDER BY id", None, 4096)[1]
        phase.data["first page ms"] = round(first)
        if pages > 2 and ms / pages > 4 * first:
            gap("http paging", f"average page {ms / pages:.0f} ms vs first page {first:.0f} ms: each page re-runs the query")


FINGERPRINT = [
    "MATCH (p:Person) RETURN count(*) AS c",
    "MATCH (p:Person) RETURN sum(p.age) AS s",
    "MATCH (a:Person {city: 'c40'})-[r:RATED]->(b) RETURN count(*) AS c, sum(r.score) AS s",
]


def p11_restart():
    before = {q: h(q) for q in FINGERPRINT}
    before["sampled degrees"] = sampled_degrees()
    with Phase("P11 restart") as phase:
        started = time.time()
        global hydra
        subprocess.run(["docker", "restart", CONTAINER], check=True, capture_output=True)
        to_ready = ready()
        hydra.close()  # its pooled connections died with the old process
        hydra = GraphDatabase.driver(HYDRA, auth=("neo4j", TOKEN), max_connection_pool_size=64)
        phase.data["restart to ready s"] = round(time.time() - started, 1) if to_ready is not None else None
        cold = {}
        for name in ("1-hop props", "2-hop", "group+order"):
            query, kind = PROFILE[name]
            params = {"id": 4242} if kind == "id" else {"city": "c33"}
            cold[name] = {"first ms": round(timed(h, query, **params)[1], 1),
                          "second ms": round(timed(h, query, **params)[1], 1)}
        phase.data["cold queries after restart"] = cold
        after = {q: h(q) for q in FINGERPRINT}
        after["sampled degrees"] = sampled_degrees()
        check("P11 graph fingerprint identical after a restart", before == after,
              str({k: (before[k], after.get(k)) for k in before if before[k] != after.get(k)})[:600])
        for name, v in cold.items():
            if v["first ms"] > 20 * max(v["second ms"], 1) and v["first ms"] > 500:
                gap("cold start", f"{name}: first query after restart {v['first ms']:.0f} ms vs {v['second ms']:.0f} ms warm")


def write_report():
    lines = ["# HydraDB end-to-end report", "",
             f"Graph: {N:,} people, {TOTAL_RELS:,} relationships (KNOWS, LIKES, WORKS_WITH structural; RATED records). "
             f"Storage: S3-compatible (RustFS) behind toxiproxy. Reference: Neo4j 5.26.", "",
             "## Checks", "", "| result | check |", "|---|---|"]
    lines += [f"| {'PASS' if c['ok'] else '**FAIL**'} | {c['name']} |" for c in REPORT["checks"]]
    lines += ["", "## Gaps", ""]
    lines += [f"- **{g['area']}**: {g['finding']}" for g in REPORT["gaps"]] or ["- none flagged"]
    lines += ["", "## Phases", "", "| phase | seconds | CPU mean / max % | container memory start / max / end MiB | node RSS / peak MiB |", "|---|---|---|---|---|"]
    for p in REPORT["phases"]:
        cpu, mem = p["cpu_percent"], p["memory_mib"]
        fmt = lambda v: "-" if v is None else f"{v:.0f}"
        lines.append(f"| {p['name']} | {p['seconds']} | {fmt(cpu['mean'])} / {fmt(cpu['max'])} | "
                     f"{fmt(mem['start'])} / {fmt(mem['max'])} / {fmt(mem['end'])} | "
                     f"{p['node_process_mib'].get('VmRSS', '-')} / {p['node_process_mib'].get('VmHWM', '-')} |")
    for p in REPORT["phases"]:
        lines += ["", f"### {p['name']}", "", "```json", json.dumps(p["data"], indent=1, default=str)[:6000], "```"]
        interesting = {k: v for k, v in p["node_metrics"].items()
                       if any(s in k for s in ("query_rows_completed", "query_rows_failed", "rows_returned",
                                               "_hits", "_misses", "evictions", "write_commits", "write_retries",
                                               "backpressure", "failed_by_class", "query_rows_duration_microseconds_sum",
                                               "query_rows_duration_microseconds_count", "resident_bytes", "cache_entries"))}
        lines += ["", "Node metrics (change during the phase):", "", "```", *[f"{k} {v:g}" for k, v in sorted(interesting.items())], "```"]
    open(f"{OUT}/report.md", "w").write("\n".join(lines) + "\n")
    json.dump(REPORT, open(f"{OUT}/results.json", "w"), indent=1, default=str)


def cache_gaps():
    for p in REPORT["phases"]:
        m = p["node_metrics"]
        if not p["name"].startswith(("P4", "P5", "P7")):  # read-only phases; writes and loads miss by design
            m = {k: v for k, v in m.items() if not k.startswith("graph_cache_")}
        for cache in ("relationship_rows", "parsed_row_query"):
            hits = sum(v for k, v in m.items() if k.startswith(f"graph_cache_{cache}_hits"))
            misses = sum(v for k, v in m.items() if k.startswith(f"graph_cache_{cache}_misses"))
            if hits + misses > 1000 and hits / (hits + misses) < 0.2:
                gap("cache", f"{p['name']}: {cache} cache hit ratio {hits / (hits + misses):.0%} over {hits + misses:.0f} lookups")
        retries = sum(v for k, v in m.items() if k.startswith("graph_write_retries"))
        if retries:
            gap("writes", f"{p['name']}: {retries:.0f} write retries (conflicts)")
        failed = {k: v for k, v in m.items() if k.startswith("graph_query_rows_failed_by_class")}
        if failed and not p["name"].startswith("P8"):
            gap("errors", f"{p['name']}: failed queries by class {failed}")


toxic(5)
ONLY = [x for x in os.environ.get("E2E_PHASES", "").split(",") if x]
for step in (p1_load, p2_differential, p3_unbounded, p4_profile, p5_concurrency, p6_mixed,
             p7_storage_latency, p8_limits, p9_bulk, p10_http, p11_restart):
    if ONLY and step.__name__.split("_")[0] not in ONLY:
        continue
    try:
        step()
    except Exception as err:  # noqa: BLE001 - a crashed phase is a finding, not the end
        check(f"{step.__name__} ran to completion", False, f"{type(err).__name__}: {err}")
cache_gaps()
write_report()
hydra.close()
neo.close()
failed = [c for c in REPORT["checks"] if not c["ok"]]
print(f"\n{len(REPORT['checks']) - len(failed)}/{len(REPORT['checks'])} checks passed, {len(REPORT['gaps'])} gaps flagged")
print(f"report: {OUT}/report.md")
sys.exit(1 if failed else 0)
