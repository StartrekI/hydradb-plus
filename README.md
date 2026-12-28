# hydradb-plus (a HydraDB fork)

[![Container image](https://github.com/hydra-db/hydradb/actions/workflows/container.yml/badge.svg)](https://github.com/hydra-db/hydradb/actions/workflows/container.yml)
[![OpenCypher TCK](https://github.com/hydra-db/hydradb/actions/workflows/opencypher-tck.yml/badge.svg)](https://github.com/hydra-db/hydradb/actions/workflows/opencypher-tck.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Rust 1.91+](https://img.shields.io/badge/rust-1.91%2B-orange.svg)](rust-toolchain.toml)
[![Benchmarks](https://img.shields.io/badge/benchmarks-live-brightgreen.svg)](https://hydra-db.github.io/benchmark/)

> **This is hydradb-plus**, a fork of [hydra-db/hydradb](https://github.com/hydra-db/hydradb)
> maintained by Sachin Gautam ([@StartrekI](https://github.com/StartrekI)), based on upstream
> `6a2fbb1` and distributed under the same AGPL-3.0 license. Files under `src/`, `crates/`,
> `scripts/`, `examples/`, `charts/`, the `justfile`, `Cargo.toml`, `Cargo.lock` and
> `.github/workflows/ci.yml` were modified in 2026. What changed, and why it is faster and
> more correct, is below; the upstream documentation follows it unchanged.

## hydradb-plus compared with upstream HydraDB

Measured with upstream's own benchmark ([hydra-db/benchmark](https://github.com/hydra-db/benchmark)),
both engines on the same 10-core laptop, runs alternating, every answer's row count identical.
"Upstream" is `main` a6b227a (in-process) or the official v0.6.0 image (over Bolt).

| What | hydradb-plus vs upstream |
|---|---|
| Multi-hop `count(*)` | **15× faster** (1 worker), 13.5× (32 workers) |
| Multi-hop rows | **5.4× faster** (1 worker), 4.3× (32 workers) |
| Paged results (`ORDER BY … LIMIT`) | equal at 1 worker, **2.5× faster** at 32 |
| Writes (CREATE / MERGE / DELETE) | **3.2× more writes/s**, p99 latency 2.5× lower |
| Deep traversal over Bolt (fanout 1,000 × 10 hops) | **~3,800× faster** than v0.6.0 (1.2 ms vs 4.5 s at 16 clients) |
| Repo's perf workloads (`scripts/perf`) | 3-hop count 71% faster, OPTIONAL MATCH 88%, ORDER BY LIMIT 88%, 100k-row scans 94–96% |
| Peak read memory | 367 MiB vs 395 MiB |
| Queries upstream refuses | answered: untyped relationships, whole nodes, `WITH` grouping, functions in `WHERE`, unbounded `*` within the memory budget, `properties()` |
| openCypher TCK | 3,840 scenarios pass, on the fast paths and with them all off |

Against the published [graph-benchmark.hydradb.com](https://graph-benchmark.hydradb.com/) numbers
(the same `bench/` harness and MinIO setup, 4 runs, median; the published run used a
15-core machine, so "upstream" is upstream re-run on this machine):

| Card | Published | Upstream (same machine) | hydradb-plus |
|---|---|---|---|
| Fastest 1-hop, rows (hot) | 408 µs | 504 µs | **64 µs** |
| 20 hops, rows, fanout 10,000 (hot) | 11.1 ms | 18.5 ms | **5.7 ms** |
| Peak throughput (32 workers, 1 hop) | 16,805 q/s | 16,929 q/s | **91,217 q/s** |
| Scaling at 20 hops, fanout 10,000 (32 vs 1 worker) | 2.0× | 2.3× | **3.6×** |
| 20 hops, fanout 10,000, 32 workers (p50) | 199.6 ms | 322.7 ms | **55.1 ms** |
| CREATE, 1 → 32 writers (writes/s) | 194 → 229 | 88 → 1,399 | **336 → 4,664** (p50 2.2 → 6.0 ms) |
| Hot cells (50, rows and counts) vs upstream | — | 1× | **3–19× faster** |
| First query after a cache wipe, fanout 50–1,000 | 11–19 ms | 4–11 ms | 12–15 ms (slower than upstream, see below) |

On a 3M-relationship graph (`scripts/scale_neo4j.py`, 116 queries, every answer equal to
Neo4j 5.26) the whole query set runs ~8% faster than before the last round of changes,
with a whole-graph `WHERE` filter 7.3× faster and a group-by 1.5× faster.

### Speed changes, and why each helps

Every fast path below falls back to the general path when it cannot prove its answer;
`GRAPH_GENERAL_PATH_ONLY=1` turns them all off to compare.

| Change | Why it is faster |
|---|---|
| Kernel answers `*1..h` with a path proof | Cypher returns one row per path; the GraphBLAS kernel computes reachable nodes. When the out-degrees it visits sum to the nodes it reaches, every endpoint has exactly one path, so the kernel's answer is the path answer without enumerating paths (counts 15×, rows 5×). |
| Parallel relationships checked per walk | A few duplicate edges in a type no longer send every count to the path enumerator (2.9 → 0.3 ms). |
| Topology compiled on read | Graphs written through Cypher get an in-memory compiled adjacency, built in the background and kept until the next write to the type (Bolt fanout 1,000 × 10 hops: 63 → 0.9 ms). |
| Reachable sets cached per snapshot | The pages of one query slice one cached sorted set instead of recomputing it. |
| Absent-key checks skipped while storage is unchanged | Each query read a usually-missing "shared ids" key twice, which asks every L0 file; skipped while the durable sequence has not moved (paged query 18–38 → 8 µs). |
| Missing graph index remembered | Every traversal paid a 404 request for an index that did not exist (13% of a hot count). |
| One coarse deadline clock | A timer task per query was replaced by one shared clock (hot queries 1.18×). |
| Yield before inline kernel work | Queries woken onto one worker's LIFO slot ran serially; yielding lets idle workers take them (8 workers: 4,785 → 17,477 q/s). |
| Smaller async futures | Large futures were copied at every wrapper; boxing at the right place removed the copies (cached page 12.2 → 7 µs). |
| Memos per storage sequence | Label scans, degree scans, edge-index scans and property seeks repeated within a sequence are read once (a 50k-node label scan cost ~40 ms each time). |
| Vertex records memo sized in bytes | Decoded vertex records shared by the queries of one storage sequence were capped at 131,072 entries, which held under half of a 300k-vertex graph; capped at 128 MiB instead, it holds all of it (112 MB): a whole-graph `WHERE` filter 454 → 62 ms, a group-by 849 → 594 ms. |
| Selectivity-based seek planning | An `IN` list anchors before an open range, so `e.id IN $ids AND c.t <= $t` stops scanning every chunk (607 → 4.4 ms on a FinanceBench query). |
| One-row UNWIND batches seek by value | A batch of one row scanned the whole label (511–870 → 2 ms). |
| Metadata cache shards sized for large filters | Filters of large SSTs did not fit a core-sized shard and were reloaded on every lookup (62.7 → 0.55 ms per hop at 1.15M entities). |
| One shared block and metadata cache | Caches were per graph and too small; loading EnterpriseRAG went from 10,313 to 1,599 s. |
| Disk cache not split across scopes | Each scope got 1/32 of the disk cache and evicted what it had just fetched (cold query 93.8 → 3.0 ms). |
| Top-k ordering and pair prefetch | `ORDER BY … LIMIT` keeps only the best k rows; `(a)-->(b)` pairs are read together. |
| Batched topology marks on import | Bulk import checked each edge's endpoints separately (87 → 31 s for 100k Pokec edges). |
| Faster artifact checksums | xxh3 instead of FNV for compiled matrices (4.9 → 0.37 ms per 200k-edge matrix). |
| Empty segment scans skipped | Graphs without segment adjacency no longer open segment and tombstone cursors (23 → 16.7 ms). |
| Early lock release for writes | The next write starts while the previous one's WAL flush runs, and each write is acknowledged only once durable (writes 3.2×). |
| Lock-free early-release check | Every read checked a lock-guarded list while writes were in flight (~2,100 → 2 ns). |
| Byte-bounded memos | Memos held whole labels without a byte limit (peak read RSS 716 → 367 MiB); every memo of the process now shares one 640 MiB budget (`graph_query_memo_bytes`), however many graphs are open. |
| Lock-free per-query id check | A cache every query read and rewrote under one mutex serialised small queries across cores; now read without a lock and written only when it changes (`RETURN 1` at 32 tasks +23%, one-hop at 4 tasks +42%). |
| Storage status read without copying | Each query copied SlateDB's whole status, manifest included, under a lock, several times, to read one number. |
| Path proof skipped where it keeps failing | On a relationship type with cycles the kernel ran and then failed its path proof on every query. After 8 failures in a row for a type and hop range, those queries go straight to the path enumerator, 1 in 16 still tries the kernel, and one success resumes it (3-hop count on a cyclic graph 0.73 → 0.50 ms; `graph_query_kernel_trail_skips`). Kept per hop range, so failing 3-hop queries never send 2-hop ones away from the kernel. |
| Topology rebuilds back off when writes outpace them | A type written once per read was recompiled back to back (7 builds of ~200 ms in 1.6 s, each stale before it landed). A build that lands stale doubles the wait before the next, up to 64 s; a generation no write has moved for max(1 s, 2× the last build) is built at once, so reads after a write burst get their topology back within ~1 s (CPU of a write-per-read loop 2.9 → 1.4 s; `graph_topology_builds`, `graph_topology_builds_stale`). |
| Shared-id mark removed when the last shared id goes | Two nodes with the same integer `id` switch a graph to general-path id lookups. Before, that lasted forever; now deleting the last such node lets a background check put the graph back on the fast paths (one-hop 0.67 → 0.42 ms, 3-hop ids 0.59 → 0.26 ms; `graph_shared_id_unmarks`). |

### Correctness and robustness changes, and why

| Change | Why |
|---|---|
| Neo4j semantics, checked statement by statement | Differential tests against Neo4j 5.26, a fuzzer and the openCypher TCK found wrong answers and refusals, each fixed and kept as a test. |
| `id` is an ordinary property | Upstream treated `{id: N}` as node identity; two nodes may share an id or have none, as in Neo4j. |
| Variable-length patterns return one row per path | Upstream returned distinct nodes for `*1..h`. |
| Uniqueness constraints and indexes | `CREATE CONSTRAINT … IS UNIQUE` is enforced inside the write's serializable transaction, so concurrent duplicates conflict. |
| Explicit transactions | `BEGIN` … `COMMIT` with reads of the transaction's own writes and a write budget. |
| Any label or property name | Names outside `[A-Za-z0-9_.-]` (spaces, Unicode) are escaped in keys. |
| Storage feature levels | A format change only takes effect when the operator raises the level, and an older binary refuses a newer store, so a rollback never misreads data. |
| Durable acknowledgements | A write is acknowledged only after its WAL is durable, awaited on the writer that made the commit, so a writer takeover cannot acknowledge a lost write; checked with kill -9 runs. |
| Compaction counts in-flight writes | Segment compaction flushes first, so the degree it writes back includes writes committed under early lock release. |
| Caches keyed by durable sequences only | A sequence a failed writer lost may be reused for other data, so no cache entry is kept under one. |
| Fast paths prove their inputs | Kernel, page and top-k pair walks hand nodes without an integer `id` (strings, nulls) to the general path, which orders and shows them as Neo4j does. Checked by a randomized differential against Neo4j (19,640 checks, fast paths on and off, 0 differences). |
| Real conflicts only are retried | Permanent storage errors were retried and reported as deadlocks, which drivers retry forever. |
| Stores written by upstream v0.6.0+ | Counters upstream stores as merge operands are read as upstream folds them. |
| Explicit transactions never commit on a lost write | A statement inside `BEGIN … COMMIT` can see another write that is committed but not yet durable (early lock release). Its `COMMIT` waits for its own commit, which comes after that write, so if the write is lost the `COMMIT` fails and nothing the transaction wrote remains. Rows returned before `COMMIT` belong to an uncommitted transaction, as in any database. |
| Kernel id answers need a proof value | Fast paths that return vertex numbers as `id` values only accept a list already checked to hold no automatic-range vertex, so a new fast path cannot skip the check. |
| Every edge write moves the topology generation | A test runs each edge-writing API and Cypher form and checks that whenever stored adjacency changes, the generation the compiled topologies are keyed by changes too. |
| Shared-id mark removed only when verified | The mark is not reference-counted (one missed decrement would drop it under a remaining shared id). A node's `id` never changes, so shared ids only go by deletion; one transaction checks the `id` index for any left and deletes the mark at `snapshot + 1`, so a write landing in between fails the delete and the mark stays. |
| Memory of query memos bounded | Each graph's memos were bounded on their own (32 open graphs could hold 32 × 640 MiB), and point reads went past the vertex memo's entry cap. All memos now draw on one 640 MiB process budget with exact accounting; a memo that cannot reserve room reads storage, with the same answer. |
| Adaptive fast-path state cannot grow without bound | Path-proof feedback is recorded only when the kernel ran and failed, i.e. per real relationship type with cycles and hop range, never per type name a query spells. |
| Ignored cache sizes are reported | The process shares one block and metadata cache sized by the first graph opened; a later graph asking for other sizes now logs a warning instead of being silently ignored. |

### Storage feature levels

A store records the storage format it is written in under `_hydradb/feature_level`
(the same idea as MongoDB's `featureCompatibilityVersion`):

| Level | Writes | Readable by |
|---|---|---|
| 1 | Uncompressed SSTs, whole-key filters, v1 (FNV) matrix artifacts | upstream HydraDB and hydradb-plus |
| 2 | zstd SSTs with a prefix filter, v2 (xxh3) matrix artifacts | hydradb-plus only |
| 3 | Level 2, plus escaped label/type/property names and schema rules (indexes, uniqueness constraints) | hydradb-plus only |

A new graph starts at level 3. A store written before levels existed is read as level 2
if its manifest names a zstd SST, otherwise level 1, and keeps that level until
`GRAPH_FEATURE_LEVEL` raises it. A level only rises; there is no downgrade. Stay on
level 1 while a rollback to upstream must remain possible. A binary refuses to open a
store recorded at a level it does not know.

### Where it is not better yet

- The first query after a cache wipe runs at 0.3–0.8× upstream's speed on small graphs
  (fanout 50–1,000; 12–15 ms against 4–11 ms): the pinned SlateDB fsyncs each disk-cache
  part (a fix exists as a patch for the SlateDB fork).
- For about a second after a write burst stops, traversals of the written type read
  storage until its topology is rebuilt (1.4 ms against 0.6 ms in that second); the price
  of not rebuilding it on every write.
- The vertex records memo may use up to 128 MiB per graph (112 MB on a 300k-vertex graph),
  within the 640 MiB process budget, which graphs share first come, first served.
- The smallest one-hop query costs ~0.08 ms more.
- Very small traversal queries stop scaling past ~4 workers (~110–140k q/s, still ~6×
  upstream there). The test machine has 4 performance cores; the rest is per-query work on
  shared reference counts.
- After 8 path-proof failures in a row for a type and hop range, a query of that type and
  range the kernel could have proved takes the path enumerator (same answer, slower)
  until one of the 1-in-16 probes succeeds.
- A graph process that read the shared-id mark keeps treating that graph as shared until
  it restarts. The writer that removes the mark stops at once, and the answers are the
  same either way.

### Verification

Latest full run: `just ci` 3,763 passed, 0 failed; openCypher TCK 3,840 pass with fast
paths on and off, identical scenario by scenario; Neo4j differentials, fuzzer (~13,200
statements) and a randomized differential (19,640 checks) with 0 differences; ACID and
list-append isolation checks with 0 anomalies; kill -9 crash cycles with 0 lost writes.

`just ci` runs the library and integration tests. The scripts under `scripts/` compare
answers with Neo4j (`differential_neo4j.sh`, `fuzz_unwind_neo4j.py`, `scale_neo4j.py`,
`counters_neo4j.py`, `lists_neo4j.py`), run the openCypher TCK (`opencypher_tck.py`) and
check transaction isolation (`list_append_check.py`).

---

HydraDB is an object-store-native distributed graph database written in Rust.
It combines durable graph storage on SlateDB with snapshot-consistent
OpenCypher queries, GraphBLAS traversal, Neo4j-compatible Bolt connectivity,
and an HTTPS query API.

Storage and compute are fully disaggregated. S3-compatible object storage is the
durable source of truth, and compute runs as two independent roles: **data
nodes** (`graph-node`) serve queries and canonical mutations, while **indexers**
(`graph-indexer`) build immutable traversal indexes in the background. Both keep
only disposable state in memory and on local SSD or NVMe, so they can be replaced
or scaled without moving the graph itself.

## Why HydraDB

- **Object-store durability.** Graph records, WALs, manifests, and immutable
  traversal indexes live in S3-compatible storage.
- **Independent compute.** Data nodes and indexers scale separately and can
  rebuild their local caches from durable state.
- **Safe writer handoff.** Object-store CAS leases select the active writer for
  each cell, while SlateDB writer epochs fence stale writers.
- **Consistent reads.** Every query runs against one pinned SlateDB snapshot.
  Indexed traversal combines a compiled CSC generation with its visible WAL
  overlay.
- **Graph-native execution.** The planner uses property indexes, reverse
  adjacency, sparse traversal, and SuiteSparse GraphBLAS where appropriate.
- **Familiar clients.** Applications can use Neo4j drivers over Bolt 5.x or the
  typed JSON and streaming NDJSON HTTP API.
- **Bounded operation.** Authentication, authorization, deadlines, result
  limits, backpressure, cancellation, cache budgets, metrics, and traces are
  part of the server runtime.

## Architecture

```mermaid
flowchart TB
    C["Applications<br/>Neo4j drivers or HTTPS"]
    SVC["Service or load balancer"]

    subgraph Q["Data tier — graph-node"]
        direction LR
        subgraph N1["graph-node"]
            Q1["query + mutation engine"]
            S1["local SSD / NVMe cache"]
            Q1 <--> S1
        end
        subgraph N2["graph-node"]
            Q2["query + mutation engine"]
            S2["local SSD / NVMe cache"]
            Q2 <--> S2
        end
    end

    subgraph I["Indexing tier — graph-indexer"]
        IX1["graph-indexer"]
        IXN["graph-indexer"]
    end

    STORE["S3-compatible object storage<br/>WAL, SSTs, leases, CSC generations"]

    C --> SVC
    SVC --> N1
    SVC --> N2
    N1 <--> STORE
    N2 <--> STORE
    IX1 <--> STORE
    IXN <--> STORE
```

Each data node owns a private local SSD/NVMe cache; the object store is the shared
layer beneath the whole tier and the only durable copy of the graph.

Data nodes serve reads and canonical graph mutations. Indexer workers build
immutable CSC generations asynchronously and publish them through atomic
object-store pointers. Readers remain correct when an index is absent or behind
because the visible WAL tail is applied to the indexed base.

See [architecture.md](architecture.md) for the storage model, query pipeline,
writer coordination, index lifecycle, and failure semantics.

## Getting Started

There are two ways to bring up a single development node: the published **Docker
image**, or a **build from source**. Either way, once the node is listening, use
[Verify a running node](#verify-a-running-node) to confirm it works — a listening
port is not proof; a round-tripped write is. TLS is required by default in
deployed environments, so the local flows below enable plaintext explicitly.

<details>
<summary><strong>Run with Docker</strong> — fastest, no local toolchain</summary>

Release images are published to
[`ghcr.io/hydra-db/hydradb`](https://github.com/hydra-db/hydradb/pkgs/container/hydradb).
Each `v*` release is tagged with its full version, compatible minor and major
versions, the commit SHA, and `latest` (for example `0.1.0`, `0.1`, `0`,
`latest`, `sha-7bf77ac`):

```bash
docker pull ghcr.io/hydra-db/hydradb:latest
```

Images are published for `linux/amd64` and `linux/arm64`, so Docker selects the
right one for the host and Apple Silicon needs no extra flags. Releases up to
and including `0.1.0` were `linux/amd64` only, and pulling one of those on an
ARM host fails with:

```
no matching manifest for linux/arm64/v8 in the manifest list entries
```

That message means the tag predates multi-architecture publishing, not that the
pull is misconfigured. Move to a release after `0.1.0`, or run the older tag
under emulation with `--platform linux/amd64` — correct but slower, and it
requires Rosetta on Apple Silicon. To see which architectures a tag actually
carries before pulling it:

```bash
docker buildx imagetools inspect ghcr.io/hydra-db/hydradb:latest
```

This starts one plaintext node backed by a host directory mounted into the
container:

```bash
mkdir -p hydradb-data/store hydradb-data/cache
printf '%s\n' 'local-development-token-32-bytes' > hydradb-data/auth-token

docker run --rm \
  --user "$(id -u):$(id -g)" \
  -p 7687:7687 -p 8443:8443 -p 9090:9090 \
  -v "$PWD/hydradb-data:/data" \
  -e CLOUD_PROVIDER=local \
  -e LOCAL_PATH=/data/store \
  -e GRAPH_NAMESPACE=default \
  -e GRAPH_ID=default \
  -e GRAPH_CELL_ID=cell-0 \
  -e GRAPH_CELLS=cell-0 \
  -e GRAPH_NODE_ID=node-0 \
  -e GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:7687 \
  -e GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:7687 \
  -e GRAPH_DATA_CACHE_DIR=/data/cache \
  -e GRAPH_AUTH_TOKEN_FILE=/data/auth-token \
  -e GRAPH_ALLOW_PLAINTEXT=true \
  -e RUST_MIN_STACK=33554432 \
  ghcr.io/hydra-db/hydradb:latest
```

The node runs in the foreground. `LOCAL_PATH` must point at a directory that
already exists, which is why `hydradb-data/store` is created before the mount.
`--user "$(id -u):$(id -g)"` is required: the image runs as UID/GID `10001`,
but the bind-mounted `hydradb-data` is owned by the host user, so without it the
container cannot write its store or cache and fails on the first storage
operation. Running as the host user makes the mounted directories writable and
keeps the created files host-owned. The image entrypoint is `graph-node`; it
also ships `graph-indexer`. For production, pin an image digest rather than
`latest` — see the [Helm chart guide](charts/hydradb/README.md).

</details>

<details>
<summary><strong>Build from source</strong> — for development and the full recipe surface</summary>

#### Prerequisites

HydraDB requires Rust 1.91 or newer, a C/C++ toolchain,
`libcypher-parser`, and SuiteSparse GraphBLAS.

Ubuntu or WSL:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential clang libclang-dev cmake pkg-config \
  libcypher-parser-dev libgraphblas-dev \
  curl git python3 python3-venv
```

The last line is not needed to build, but the steps below use it: `curl` for
the Rust installer and the readiness checks, `git` to clone, and `python3-venv`
for the Neo4j driver used by `scripts/runtime_smoke.sh`.

macOS with Homebrew:

```bash
xcode-select --install
brew install just cmake pkg-config llvm suite-sparse
brew install cleishm/neo4j/libcypher-parser

# Rust, only if `rustup toolchain list` does not already show a stable toolchain:
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

`libcypher-parser` is not in homebrew-core; the fully-qualified
`cleishm/neo4j/...` name adds the tap automatically. A plain
`brew install libcypher-parser` fails with `No available formula`.

Rust comes from the official installer rather than Homebrew because the
`rustup` formula is keg-only and no longer ships a `rustup-init` binary, so
`brew install rustup` leaves nothing named `rustup` on `PATH`.
`rust-toolchain.toml` pins `channel = "stable"`, so any rustup-managed stable
toolchain works.

No `PKG_CONFIG_PATH` export is needed: `libcypher-parser` is not keg-only, so
Homebrew links `cypher-parser.pc` into the default `pkg-config` search path.

[`just`](https://github.com/casey/just) is the supported command runner for the
repository. Install it with `cargo install just --locked` when your package
manager does not provide it. Docker is optional and is used only by MinIO,
Neo4j comparison, image-build, and Kubernetes harnesses.

#### Clone and verify

```bash
git clone https://github.com/hydra-db/hydradb.git
cd hydradb

just native-check
just smoke
```

The smoke example creates a local graph, writes and deletes edges, runs a sparse
traversal, closes the database, reopens it, and verifies the durable result.
The recipe creates and removes an isolated local object-store directory. Use
`just smoke-graphblas` to pin the traversal kernel to SuiteSparse GraphBLAS.

To exercise the same flow against an ephemeral MinIO instance:

```bash
just minio-smoke
```

#### Run a local server

The following starts a single plaintext development node backed by a local
directory.

```bash
mkdir -p .hydradb/store .hydradb/cache
printf '%s\n' 'local-development-token-32-bytes' > .hydradb/auth-token

export CLOUD_PROVIDER=local
export LOCAL_PATH="$PWD/.hydradb/store"
export GRAPH_NAMESPACE=default
export GRAPH_ID=default
export GRAPH_CELL_ID=cell-0
export GRAPH_CELLS=cell-0
export GRAPH_NODE_ID=node-0
export GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:7687
export GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:7687
export GRAPH_DATA_CACHE_DIR="$PWD/.hydradb/cache"
export GRAPH_AUTH_TOKEN_FILE="$PWD/.hydradb/auth-token"
export GRAPH_ALLOW_PLAINTEXT=true

# graph-node's async query futures exceed the default thread stack. Without
# this the node builds, serves /readyz, and then aborts on the first query.
export RUST_MIN_STACK=33554432

# macOS: cargo is invoked directly here, so it does not inherit what the
# justfile exports. Linux installs these on default search paths already.
if command -v brew >/dev/null; then
  export BINDGEN_EXTRA_CLANG_ARGS="-I$(brew --prefix)/include"
  export LIBRARY_PATH="$(brew --prefix)/lib"
fi

cargo run --locked --features server-runtime --bin graph-node
```

The node runs in the foreground and does not return; that is it working, not
hanging. Confirm it from a second shell with
[Verify a running node](#verify-a-running-node).

For a fully scripted Bolt and HTTP round trip against a source build, install the
Python Neo4j driver and run. Homebrew's and Debian's Python both refuse a bare
`pip install` under PEP 668, so use a virtualenv (`apt-get install -y
python3-venv` on Debian/Ubuntu):

```bash
python3 -m venv /tmp/hydradb-venv && /tmp/hydradb-venv/bin/pip install neo4j

# macOS: this script calls cargo directly, so it does not inherit what the
# justfile exports. Without this it fails at bindgen with
# `'cypher-parser.h' file not found`. Linux needs neither.
if command -v brew >/dev/null; then
  export BINDGEN_EXTRA_CLANG_ARGS="-I$(brew --prefix)/include"
  export LIBRARY_PATH="$(brew --prefix)/lib"
fi

PYTHON=/tmp/hydradb-venv/bin/python bash scripts/runtime_smoke.sh
```

Prints `runtime-smoke-ok`. The node's log is at
`/tmp/sgk-runtime-smoke/node.log`; read it first if the script fails.

</details>

### Verify a running node

However you started it, the node listens on:

| Endpoint | Address | Purpose |
|---|---|---|
| Bolt | `127.0.0.1:7687` | Neo4j-driver-compatible queries |
| HTTP | `127.0.0.1:8443` | JSON and NDJSON query API |
| Admin | `127.0.0.1:9090` | readiness and Prometheus metrics |

In another terminal, write and read a small graph through HTTP:

```bash
TOKEN='local-development-token-32-bytes'

curl -sS http://127.0.0.1:8443/v1/graphs/default/query \
  -H "Authorization: Bearer $TOKEN" \
  -H 'X-Graph-Namespace: default' \
  -H 'Content-Type: application/json' \
  --data '{"cell_id":"cell-0","query":"CREATE (a {id: 1})-[:FOLLOWS]->(b {id: 2})"}'

curl -sS http://127.0.0.1:8443/v1/graphs/default/query \
  -H "Authorization: Bearer $TOKEN" \
  -H 'X-Graph-Namespace: default' \
  -H 'Content-Type: application/json' \
  --data '{"cell_id":"cell-0","query":"MATCH (a {id: 1})-[:FOLLOWS]->(b) RETURN b.id AS id"}'
```

The second call returns one row containing
`{"type":"vertex_id","value":2}`. A listening port is not proof the node works;
a round-tripped write is.

<details>
<summary><strong>Troubleshooting local runs</strong></summary>

| Symptom | Cause and fix |
|---|---|
| `No available formula with the name "libcypher-parser"` | Use the tap: `brew install cleishm/neo4j/libcypher-parser` |
| `command not found: rustup-init` | Homebrew's `rustup` is keg-only and no longer ships it; use the official installer above |
| `invalid environment variable CLOUD_PROVIDER value \`null\`` | `CLOUD_PROVIDER` is unset — `null` means absent, not the string. `local` also needs `LOCAL_PATH`, pointing at a directory that already exists |
| `wrapper.h:4:10: fatal error: 'cypher-parser.h' file not found` | `BINDGEN_EXTRA_CLANG_ARGS` unset while invoking `cargo` directly on macOS. Prefer `just`, which exports it |
| Node answers `/readyz`, then aborts with `has overflowed its stack` on the first query | `RUST_MIN_STACK` unset; export `33554432` |
| `curl: (7) Failed to connect ... port 9090` | The node is not running. `graph-node` holds the foreground, so start it in its own shell |

</details>

Agents working in this repository should read [AGENTS.md](AGENTS.md), which
carries the same sequence plus repository conventions and failure modes.
Contributors building HydraDB should also read [DEVELOPMENT.md](DEVELOPMENT.md)
for the full recipe, harness, and script surface.

## Querying

HydraDB supports a practical OpenCypher subset for graph reads and mutations,
including typed relationships, bounded variable-length paths, property and
label predicates, ordering, pagination, aggregation, `OPTIONAL MATCH`, `UNION`,
and batched `UNWIND` writes.

Applications can connect with a Neo4j driver using a routed URI:

```text
neo4j://127.0.0.1:7687
```

Use `neo4j+s://` with a publicly trusted certificate or `neo4j+ssc://` for a
self-signed development certificate. Direct `bolt://` node addresses are for
diagnostics and targeted failure tests; write-capable clustered clients should
use routing.

### Native path procedures

HydraDB includes native snapshot-scoped path procedures:

- `algo.SPpaths` finds bounded paths between one source and one target.
- `algo.SSpaths` finds bounded paths from one source.
- `algo.MSpaths` resolves many indexed source and target values and evaluates
  them together, avoiding client-side query fan-out.

```cypher
CALL algo.MSpaths({
  sourceLabel: 'Entity',
  sourceProperty: 'name',
  sourceValues: ['alpha', 'beta', 'gamma'],
  targetValues: ['alpha', 'beta', 'gamma'],
  pairwise: true,
  relTypes: ['RELATES'],
  relDirection: 'both',
  maxLen: 3,
  pathCount: 5,
  fairRelationshipVariants: true,
  resultLimit: 100
})
YIELD path
RETURN path
```

The procedures use one pinned storage snapshot, compiled GraphBLAS topology
when available, the visible WAL overlay, and bounded metadata hydration.

## Read Consistency

HydraDB exposes two read modes:

| Mode | Behavior |
|---|---|
| `causal` | Uses the node's current durable reader view and refreshes when a supplied bookmark requires a newer sequence. This is the default hot path. |
| `strong` | Refreshes the SlateDB reader from object storage before pinning the query snapshot. This pays the object-store freshness cost. |

HTTPS requests set `"consistency": "causal"` or `"strong"` in the request
body. Bolt clients set `consistency` in `RUN` metadata or
`hydradb.consistency` in transaction metadata.

## Kubernetes

The Helm chart deploys query nodes, indexer workers, services, cache volumes,
network policies, disruption budgets, TLS resources, authentication, and
optional Prometheus integration.

```bash
helm upgrade --install hydradb charts/hydradb \
  --namespace hydradb \
  --create-namespace \
  --values charts/hydradb/examples/values-eks.yaml \
  --atomic \
  --timeout 15m
```

Copy and edit the example values before deploying. Object-store credentials,
bucket names, image references, TLS, advertised Bolt addresses, and workload
identity are environment-specific. See the [Helm chart guide](charts/hydradb/README.md)
for configuration and rollout details.

## Observability

The public HTTP server exposes `GET /healthz`. The graph-node and indexer admin
servers expose:

```text
GET /readyz
GET /metrics
```

The runtime emits structured tracing fields for query fingerprints, access
paths, cache outcomes, consistency mode, scope, cell, storage sequence, and
planner decisions. Build with `--features server-runtime,otlp` or
`--features indexer-runtime,otlp` to export OpenTelemetry data.

Prometheus duration histograms have deliberately different units. Read
[docs/runbooks/duration-histograms.md](docs/runbooks/duration-histograms.md)
before building latency dashboards or alerts.

## Development

Run `just` or `just help` to list the command surface. Recipes use Bash and run
from the repository root; the full native suite requires `libcypher-parser` and
SuiteSparse GraphBLAS. [DEVELOPMENT.md](DEVELOPMENT.md) documents the complete
surface — verification recipes, local and MinIO harnesses, and the standalone
scripts. Run `just ci` before opening a pull request.

### Repository layout

```text
src/core/           configuration, graph model, cache policy, errors
src/shard/          storage lifecycle, reads, writes, queries, path procedures
src/engine/         routing, placement, immutable indexes, index GC
src/query/          OpenCypher parsing, algebra, planning, transport types
src/client/         Bolt, HTTP, authentication, quotas, cursors
src/sparse_kernel/  Rust sparse and SuiteSparse GraphBLAS execution
crates/             placement and telemetry workspace crates
charts/hydradb/    Kubernetes Helm chart
examples/           smoke, import, benchmark, and correctness programs
scripts/            local, MinIO, stress, fencing, and deployment harnesses
docs/               architecture notes, runbooks, benchmarks, and verification
```

## Benchmarks

Published latency and throughput results are available on the
[HydraDB benchmark site](https://hydra-db.github.io/benchmark/). To reproduce
measurements locally or against S3, use the benchmark commands and scripts
documented above.


## Documentation

| Document | Contents |
|---|---|
| [Architecture](architecture.md) | End-to-end design, snapshots, writer ownership, query execution, and indexing |
| [Helm chart guide](charts/hydradb/README.md) | Kubernetes configuration, TLS, authentication, upgrades, and verification |
| [Duration histograms](docs/runbooks/duration-histograms.md) | Correct latency units, PromQL, aggregation, and alerting |
| [Correctness casebook](docs/bugs-found-fixed/README.md) | Reproduced storage and query invariants with regression evidence |
| [Formal verification](docs/formal-methods/0003-hydradb-quint-verification-evidence.md) | Quint and model-based testing evidence |
| [Jepsen report](docs/jepsen/jepsen-consistency-report.md) | Distributed consistency test results |

## Contributing

Issues and pull requests are welcome. Keep changes focused, add regression
coverage for behavioral changes, and run `just ci` before opening a pull
request. Changes to storage, fencing, snapshots, routing, or index publication
should state the invariant they preserve and include a failure-oriented test.

## License

HydraDB is licensed under the [GNU Affero General Public License v3.0](LICENSE).
