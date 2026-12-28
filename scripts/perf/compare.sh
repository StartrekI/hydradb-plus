#!/usr/bin/env bash
# Compare two graph-node builds on the same data, fairly.
#
# usage: compare.sh <base graph-node> <new graph-node> [rounds]
#
# The graph is loaded once (by the base build) and snapshotted; every run then
# starts from a fresh copy of that snapshot with a cold cache, alternating the
# builds. Comparing builds that each loaded their own store measures their SST
# layouts, not their code: in one such run that alone showed +30% and 2x memory.
# Needs a Python with the `neo4j` package (PYTHON, default python3).
set -euo pipefail

BASE=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
NEW=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
ROUNDS=${3:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
# .noindex keeps Spotlight from indexing every store copy, which skews timings.
WORK=${PERF_WORK:-/tmp/hydradb-perf.noindex}
PYTHON=${PYTHON:-python3}
TOKEN=perf-harness-auth-token-32-characters-x
mkdir -p "$WORK"

start_node() { # binary root
  mkdir -p "$2/store" "$2/cache"
  printf '%s\n' "$TOKEN" >"$2/token"
  CLOUD_PROVIDER=local LOCAL_PATH="$2/store" GRAPH_NAMESPACE=smoke GRAPH_ID=default \
    GRAPH_CELL_ID=cell-0 GRAPH_CELLS=cell-0 GRAPH_DATA_PATH=data GRAPH_ALLOW_PLAINTEXT=true \
    GRAPH_AUTH_TOKEN_FILE="$2/token" GRAPH_DATA_CACHE_BYTES=268435456 GRAPH_DATA_CACHE_DIR="$2/cache" \
    GRAPH_NODE_ID=node-0 GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:17787 \
    GRAPH_BOLT_ADDR=127.0.0.1:17787 GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:17787 \
    GRAPH_HTTP_ADDR=127.0.0.1:18543 GRAPH_ADMIN_ADDR=127.0.0.1:19191 RUST_LOG=warn \
    "$1" >"$2/node.log" 2>&1 &
  NODE_PID=$!
  for _ in $(seq 1 240); do
    curl -fsS http://127.0.0.1:19191/readyz >/dev/null 2>&1 && return 0
    kill -0 "$NODE_PID" 2>/dev/null || { cat "$2/node.log" >&2; exit 1; }
    sleep 0.25
  done
  echo "node did not become ready" >&2; exit 1
}
stop_node() { kill -TERM "$NODE_PID" 2>/dev/null || true; wait "$NODE_PID" 2>/dev/null || true; }
trap stop_node EXIT

if lsof -nP -iTCP:17787 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "port 17787 is in use; stop the other node first" >&2; exit 1
fi

if [[ ! -d "$WORK/snapshot" ]]; then
  rm -rf "$WORK/load"
  start_node "$BASE" "$WORK/load"
  "$PYTHON" "$HERE/bench.py" bolt://127.0.0.1:17787 "$TOKEN" load "$WORK/load.json" load-only
  stop_node
  rm -rf "$WORK/load/cache" && mv "$WORK/load" "$WORK/snapshot"
fi

for round in $(seq 1 "$ROUNDS"); do
  for side in base new; do
    binary=$BASE; [[ $side == new ]] && binary=$NEW
    run="$WORK/run-$side"
    rm -rf "$run" && cp -R "$WORK/snapshot" "$run"
    start_node "$binary" "$run"
    # Peak resident memory, sampled while the workloads run.
    ( peak=0; while kill -0 "$NODE_PID" 2>/dev/null; do
        r=$(ps -o rss= -p "$NODE_PID" 2>/dev/null | tr -d ' '); [[ -n $r && $r -gt $peak ]] && peak=$r
        echo "$peak" >"$WORK/peak"; sleep 0.2; done ) &
    poller=$!
    "$PYTHON" "$HERE/bench.py" bolt://127.0.0.1:17787 "$TOKEN" "$side" "$WORK/$side-$round.json" >/dev/null
    kill "$poller" 2>/dev/null || true; wait "$poller" 2>/dev/null || true
    rss=$(cat "$WORK/peak")
    "$PYTHON" -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); d['rss_mb']=int(sys.argv[2])//1024; json.dump(d,open(p,'w'))" "$WORK/$side-$round.json" "$rss"
    stop_node
    rm -rf "$run"
  done
done
"$PYTHON" "$HERE/compare.py" "$WORK" "$ROUNDS"
