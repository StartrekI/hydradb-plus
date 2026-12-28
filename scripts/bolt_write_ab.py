#!/usr/bin/env python3
"""Bolt write throughput: auto-commit `session.run` vs managed `execute_write` (BEGIN … COMMIT),
at 1, 8 and 32 clients, each for SECONDS. usage: bolt_write_ab.py <bolt uri> <token> [seconds=8]

Prints one line per (mode, clients): ops/s, p50 and p99 latency, and errors. Run against two
node builds to see what explicit transactions (their store lock and deferred commit) cost.
"""
import statistics
import sys
import threading
import time

from neo4j import GraphDatabase

URI, TOKEN = sys.argv[1], sys.argv[2]
SECONDS = float(sys.argv[3]) if len(sys.argv) > 3 else 8
STATEMENT = "CREATE (:W {c: $c, i: $i})"


def run(mode, clients):
    driver = GraphDatabase.driver(URI, auth=("neo4j", TOKEN))
    lat, errors, lock = [], [0], threading.Lock()
    stop = time.monotonic() + SECONDS

    def client(c):
        i = 0
        with driver.session(database="default") as s:
            while time.monotonic() < stop:
                t = time.perf_counter()
                try:
                    if mode == "auto":
                        s.run(STATEMENT, c=c, i=i).consume()
                    else:
                        s.execute_write(lambda tx: tx.run(STATEMENT, c=c, i=i).consume())
                    with lock:
                        lat.append((time.perf_counter() - t) * 1000)
                except Exception:  # noqa: BLE001 - counted, the run goes on
                    with lock:
                        errors[0] += 1
                i += 1

    threads = [threading.Thread(target=client, args=(c,)) for c in range(clients)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    driver.close()
    lat.sort()
    p = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else float("nan")
    print(f"{mode:7s} clients={clients:2d} ops/s={len(lat) / SECONDS:8.0f} "
          f"p50={p(.5):6.2f}ms p99={p(.99):7.2f}ms errors={errors[0]}", flush=True)


if __name__ == "__main__":
    for mode in ("auto", "managed"):
        for clients in (1, 8, 32):
            run(mode, clients)
