#!/usr/bin/env python3
"""List-append isolation check over Bolt: a workload of explicit transactions, then an
Adya dependency-graph checker in the manner of Elle (Kingsbury & Alvaro, "Elle: Inferring
Isolation Anomalies from Experimental Observations", arXiv:2003.10554).

usage: list_append_check.py <bolt uri> <token> [seconds=20] [clients=8] [keys=6] [seed=1]

Each key is a node holding a list; a transaction is 1-4 micro-operations, each an append
of a value unique in the whole run or a read of a whole list, run as one explicit
transaction (`execute_write`'s BEGIN … COMMIT, without the driver's retry, so every
outcome is recorded as it happened). Then:

- version order: each key's longest read; every other read must be a prefix of it
  (else `incompatible-order`);
- G1a (a read saw an aborted append), G1b (a read saw a transaction's non-final append to
  a key), internal (a transaction's read missed its own earlier append);
- the dependency graph over committed transactions: ww (consecutive versions), wr (the
  writer of a read's last element), rw (a read to the writer of the next version), plus
  real-time edges (T1 completed before T2 began) for strict serializability; any cycle
  is reported and classified (G0: ww only; G1c: ww/wr; G-single: one rw; G2: more).

Exit status 0 when the history is strict-serializable.
"""
import random
import sys
import threading
import time
from collections import defaultdict

from neo4j import GraphDatabase

URI, TOKEN = (sys.argv + ["", ""])[1:3]
SECONDS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
CLIENTS = int(sys.argv[4]) if len(sys.argv) > 4 else 8
KEYS = int(sys.argv[5]) if len(sys.argv) > 5 else 6
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 1

# Lists are stored as comma-separated strings (HydraDB stores no list properties).
APPEND = "MATCH (n:LA {k: $k}) SET n.v = n.v + ',' + toString($x)"
READ = "MATCH (n:LA {k: $k}) RETURN n.v AS v"


def decode(v):
    return [int(x) for x in v.split(",") if x]


def workload():
    driver = GraphDatabase.driver(URI, auth=("neo4j", TOKEN))
    with driver.session(database="default") as s:
        s.run("MATCH (n:LA) DETACH DELETE n").consume()
        s.run("UNWIND range(0, $n - 1) AS k CREATE (:LA {k: k, v: ''})", n=KEYS).consume()
    history, lock, counter = [], threading.Lock(), [0]
    stop = time.monotonic() + SECONDS

    def client(cid):
        rng = random.Random(SEED * 1000 + cid)
        with driver.session(database="default") as session:
            while time.monotonic() < stop:
                ops = []
                for _ in range(rng.randint(1, 4)):
                    k = rng.randrange(KEYS)
                    if rng.random() < 0.5:
                        with lock:
                            counter[0] += 1
                            ops.append(["append", k, counter[0]])
                    else:
                        ops.append(["r", k, None])
                start = time.monotonic()
                done, status = [], "ok"
                tx = None
                try:
                    tx = session.begin_transaction()
                    for op, k, x in ops:
                        if op == "append":
                            tx.run(APPEND, k=k, x=x).consume()
                            done.append([op, k, x])
                        else:
                            done.append([op, k, decode(tx.run(READ, k=k).single()["v"])])
                    tx.commit()
                except Exception as error:  # noqa: BLE001 - every outcome is recorded
                    # A failure before COMMIT aborts (nothing written); one during COMMIT
                    # is indeterminate ("info"), as in Jepsen.
                    status = "info" if len(done) == len(ops) else "fail"
                    try:
                        if tx is not None and not tx.closed():
                            tx.rollback()
                    except Exception:  # noqa: BLE001
                        pass
                with lock:
                    history.append({"client": cid, "start": start, "end": time.monotonic(),
                                    "status": status, "planned": ops, "ops": done})

    threads = [threading.Thread(target=client, args=(c,)) for c in range(CLIENTS)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    driver.close()
    return history


def check(history):
    anomalies = defaultdict(list)
    txns = list(enumerate(history))
    committed = {i for i, t in txns if t["status"] == "ok"}
    maybe = {i for i, t in txns if t["status"] == "info"}
    writer = {}  # (k, x) -> txn index, for every attempted append
    final_append = {}  # (txn, k) -> its last appended value to k
    for i, t in txns:
        for op, k, x in t["planned"]:
            if op == "append":
                writer[(k, x)] = i
                final_append[(i, k)] = x
    # Version order per key: the longest read; every read must be its prefix.
    longest = defaultdict(list)
    for i, t in txns:
        if i not in committed:
            continue
        for op, k, v in t["ops"]:
            if op == "r" and len(v) > len(longest[k]):
                longest[k] = v
    for i, t in txns:
        if i not in committed:
            continue
        own = defaultdict(list)
        for op, k, v in t["ops"]:
            if op == "append":
                own[k].append(v)
                continue
            if v != longest[k][: len(v)]:
                anomalies["incompatible-order"].append((i, k, v, longest[k]))
            for x in v:
                w = writer.get((k, x))
                if w is None:
                    anomalies["garbage-read"].append((i, k, x))
                elif w not in committed and w not in maybe and w != i:
                    anomalies["G1a"].append((i, k, x, w))
            if v:
                w = writer.get((k, v[-1]))
                if w is not None and w != i and final_append.get((w, k)) != v[-1]:
                    anomalies["G1b"].append((i, k, v[-1], w))
            if own[k] and v[-len(own[k]):] != own[k]:
                anomalies["internal"].append((i, k, own[k], v))
    # Dependency graph over committed transactions (info ones whose appends were read
    # count as committed).
    seen_values = {(k, x) for k, xs in longest.items() for x in xs}
    nodes = committed | {i for i in maybe if any((k, x) in seen_values
                                                  for op, k, x in history[i]["planned"] if op == "append")}
    edges = defaultdict(set)  # a -> {(b, kind)}
    for k, order in longest.items():
        for a, b in zip(order, order[1:]):
            wa, wb = writer.get((k, a)), writer.get((k, b))
            if wa in nodes and wb in nodes and wa != wb:
                edges[wa].add((wb, "ww"))
    for i in nodes:
        for op, k, v in history[i]["ops"]:
            if op != "r":
                continue
            if v:
                w = writer.get((k, v[-1]))
                if w in nodes and w != i:
                    edges[w].add((i, "wr"))
            order = longest[k]
            if len(v) < len(order):
                w = writer.get((k, order[len(v)]))
                if w in nodes and w != i:
                    edges[i].add((w, "rw"))
    # Real time: an edge to each transaction from the one that completed last before
    # it began. ponytail: sparse (not Elle's full transitive reduction), so it finds
    # most real-time violations, not all; the serializability cycles are exact.
    import bisect
    by_end = sorted(nodes, key=lambda i: history[i]["end"])
    ends = [history[i]["end"] for i in by_end]
    for j in nodes:
        before = bisect.bisect_left(ends, history[j]["start"])
        if before:
            edges[by_end[before - 1]].add((j, "rt"))
    for cycle in find_cycles(nodes, edges):
        kinds = [kind for _, _, kind in cycle]
        rw = kinds.count("rw")
        name = ("G0" if set(kinds) <= {"ww"} else "G1c" if rw == 0 and "rt" not in kinds
                else "G-single" if rw == 1 and "rt" not in kinds else
                "G2" if "rt" not in kinds else "realtime")
        anomalies[name].append(cycle)
    return anomalies, len(committed), len(maybe), len(history)


def find_cycles(nodes, edges, limit=20):
    """One cycle per strongly connected component (Tarjan), as Elle reports them."""
    index, low, stack, on, comps, counter = {}, {}, [], set(), [], [0]

    def strong(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for w, _ in edges.get(v, ()):
            if w not in index:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = set()
            while True:
                w = stack.pop()
                on.discard(w)
                comp.add(w)
                if w == v:
                    break
            if len(comp) > 1:
                comps.append(comp)

    sys.setrecursionlimit(100000)
    for v in sorted(nodes):
        if v not in index:
            strong(v)
    cycles = []
    for comp in comps[:limit]:
        start = min(comp)
        # BFS back to start inside the component.
        parent, frontier, found = {start: None}, [start], None
        while frontier and found is None:
            nxt = []
            for v in frontier:
                for w, kind in sorted(edges.get(v, ())):
                    if w not in comp:
                        continue
                    if w == start:
                        found = (v, kind)
                        break
                    if w not in parent:
                        parent[w] = (v, kind)
                        nxt.append(w)
                if found:
                    break
            frontier = nxt
        if found:
            path, (v, kind) = [], found
            path.append((v, start, kind))
            while parent[v] is not None:
                u, k = parent[v]
                path.append((u, v, k))
                v = u
            cycles.append(list(reversed(path)))
    return cycles


def self_test():
    def t(start, end, status, ops):
        planned = [[op, k, x if op == "append" else None] for op, k, x in ops]
        return {"client": 0, "start": start, "end": end, "status": status, "planned": planned,
                "ops": [list(o) for o in ops]}
    serial = [t(0, 1, "ok", [("append", 0, 1)]), t(2, 3, "ok", [("r", 0, [1]), ("append", 1, 2)]),
              t(4, 5, "ok", [("r", 0, [1]), ("r", 1, [2])])]
    assert not check(serial)[0], check(serial)[0]
    # Write skew: each reads the key the other appends to, both see it empty.
    skew = [t(0, 3, "ok", [("r", 0, []), ("append", 1, 1)]),
            t(1, 4, "ok", [("r", 1, []), ("append", 0, 2)]),
            t(5, 6, "ok", [("r", 0, [2]), ("r", 1, [1])])]
    assert "G2" in check(skew)[0], check(skew)[0]
    aborted = [t(0, 1, "fail", [("append", 0, 1)]), t(2, 3, "ok", [("r", 0, [1])])]
    assert "G1a" in check(aborted)[0], check(aborted)[0]
    diverged = [t(0, 1, "ok", [("append", 0, 1)]), t(0, 1, "ok", [("append", 0, 2)]),
                t(2, 3, "ok", [("r", 0, [1, 2])]), t(2, 3, "ok", [("r", 0, [2, 1])])]
    assert "incompatible-order" in check(diverged)[0], check(diverged)[0]
    print("self-test: ok")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--self-test"]:
        self_test()
        sys.exit(0)
    history = workload()
    anomalies, ok, info, total = check(history)
    for name, cases in sorted(anomalies.items()):
        print(f"ANOMALY {name}: {len(cases)}; first: {cases[0]}")
    print(f"RESULT: {total} transactions, {ok} committed, {info} indeterminate, "
          f"{sum(len(c) for c in anomalies.values())} anomalies")
    sys.exit(1 if anomalies else 0)
