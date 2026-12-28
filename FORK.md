# hydradb-plus

A fork of [hydra-db/hydradb](https://github.com/hydra-db/hydradb), maintained by
Sachin Gautam ([@StartrekI](https://github.com/StartrekI)). It is distributed under the
same license as upstream, the GNU Affero General Public License v3 (`LICENSE`).

## What this fork changes

Based on upstream commit `6a2fbb1`. Files under `src/`, `crates/`, `scripts/`,
`examples/`, `charts/`, the `justfile`, `Cargo.toml`, `Cargo.lock` and
`.github/workflows/ci.yml` were modified in 2026 by Sachin Gautam. The work
centres on correctness against Neo4j semantics, robustness of the write path,
and query speed:

- **openCypher conformance.** Broader Cypher support checked against the
  openCypher TCK (3,840 scenarios pass) and a statement-by-statement
  differential against Neo4j 5.26.
- **Query speed.** Kernel answers for variable-length patterns with a proof
  that they equal the path semantics, page and count fast paths, compiled
  topology served from memory, and bounded per-sequence memos.
- **Write path.** Early lock release with acknowledgement only after
  durability (each commit awaited on the writer that made it), uniqueness
  constraints and indexes, explicit transactions, and crash recovery
  verified with kill -9 runs.
- **Storage format.** Feature levels (1–3) that only rise at an operator's
  request, so a rollback never silently misreads a newer store; stores
  written by upstream v0.6.0+ (merged counters) are read as upstream folds
  them.

Each fast path falls back to the general path when it cannot prove its
answer, and `GRAPH_GENERAL_PATH_ONLY=1` turns them all off for comparison.

## How it compares with upstream HydraDB

Measured with upstream's own benchmark ([hydra-db/benchmark](https://github.com/hydra-db/benchmark)),
both engines on the same 10-core laptop, runs alternating, every answer's row count identical.
"Upstream" is `main` a6b227a (in-process) or the official v0.6.0 image (over Bolt).

| What | hydradb-plus vs upstream | Why |
|---|---|---|
| Multi-hop `count(*)` | **15× faster** (1 worker), 13.5× (32) | The GraphBLAS kernel answers `*1..h` directly once it proves each endpoint has exactly one path, instead of enumerating paths |
| Multi-hop rows | **5.4× faster** (1 worker), 4.3× (32) | Same kernel; reachable sets cached per snapshot |
| Paged results (`ORDER BY … LIMIT`) | equal at 1 worker, **2.5× faster** at 32 | Per-query checks of an absent key skipped while storage has not moved |
| Writes (CREATE / MERGE / DELETE) | **3.2× more writes/s**, p99 2.5× lower | Early lock release: the next write starts while the previous one flushes; acknowledged only once durable |
| Deep traversal over Bolt (fanout 1,000 × 10 hops) | **~3,800× faster** than v0.6.0 (1.2 ms vs 4.5 s at 16 clients) | Topology compiled in memory from storage, and the path proof above for graphs built with Cypher |
| Repo's perf workloads (`scripts/perf`) | 3-hop count 71% faster, OPTIONAL MATCH 88%, ORDER BY LIMIT 88%, 100k-row scans 94–96% | Row pipeline: batched expansions, top-k ordering, label and property seeks |
| Queries upstream refuses | answered (untyped relationships, whole nodes, `WITH` grouping, functions in `WHERE`, unbounded `*` within the memory budget, `properties()`) | General row pipeline and wider openCypher support (TCK 3,840 scenarios pass) |
| Peak read memory | 367 MiB vs 395 MiB | Memos bounded by bytes, not only entries |

**Where it is not better yet.** The first query after a cache wipe is ~0.6× upstream's speed
(the pinned SlateDB writes each disk-cache part with an fsync; the fix is a patch for the
SlateDB fork). The smallest one-hop query costs ~0.08 ms more. Very small queries stop
scaling past ~4 workers (still ~6× upstream's throughput there); work on this is in progress.

## Verification

`just ci` runs the library and integration tests. The scripts under `scripts/`
compare answers with Neo4j (`differential_neo4j.sh`, `fuzz_unwind_neo4j.py`,
`scale_neo4j.py`, `counters_neo4j.py`, `lists_neo4j.py`), run the openCypher
TCK (`opencypher_tck.py`) and check transaction isolation
(`list_append_check.py`).
