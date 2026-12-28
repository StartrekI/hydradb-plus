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

## Verification

`just ci` runs the library and integration tests. The scripts under `scripts/`
compare answers with Neo4j (`differential_neo4j.sh`, `fuzz_unwind_neo4j.py`,
`scale_neo4j.py`, `counters_neo4j.py`, `lists_neo4j.py`), run the openCypher
TCK (`opencypher_tck.py`) and check transaction isolation
(`list_append_check.py`).
