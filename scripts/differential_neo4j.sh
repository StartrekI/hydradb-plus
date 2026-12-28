#!/usr/bin/env bash
# Differential test against Neo4j: one graph, the same queries, the same
# driver. Needs Docker, and a Python with the `neo4j` package (as
# runtime_smoke.sh does). GRAPH_NODE_BIN runs a prebuilt graph-node instead of
# building one, which is how an older binary is checked for comparison.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
NEO4J_IMAGE="${NEO4J_IMAGE:-neo4j:5.26-community}"
NEO4J_PASSWORD="differential-test-password"
NEO4J_CONTAINER="hydradb-differential-neo4j"
ROOT=/tmp/sgk-differential
TOKEN="differential-test-auth-token-32-characters"

# This script calls cargo directly, so it never inherits the justfile's exports.
export RUST_MIN_STACK="${RUST_MIN_STACK:-33554432}"

if ! "$PYTHON" -c 'import neo4j' >/dev/null 2>&1; then
  echo "python neo4j package is required for the differential test" >&2
  exit 2
fi
BIN="${GRAPH_NODE_BIN:-}"
if [[ -z "$BIN" ]]; then
  cargo build --locked --features server-runtime --bin graph-node
  BIN=target/debug/graph-node
fi

rm -rf -- "$ROOT"
mkdir -p "$ROOT/store" "$ROOT/cache"
printf '%s\n' "$TOKEN" >"$ROOT/auth-token"

node_pid=""
cleanup() {
  if [[ -n "${node_pid:-}" ]]; then
    kill -TERM "$node_pid" 2>/dev/null || true
    wait "$node_pid" 2>/dev/null || true
  fi
  docker rm -fv "$NEO4J_CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker rm -fv "$NEO4J_CONTAINER" >/dev/null 2>&1 || true
docker run -d --name "$NEO4J_CONTAINER" -p 127.0.0.1:27787:7687 \
  -e NEO4J_AUTH="neo4j/$NEO4J_PASSWORD" "$NEO4J_IMAGE" >/dev/null

CLOUD_PROVIDER=local LOCAL_PATH="$ROOT/store" \
  GRAPH_NAMESPACE=smoke GRAPH_ID=default GRAPH_CELL_ID=cell-0 GRAPH_CELLS=cell-0 \
  GRAPH_DATA_PATH=data GRAPH_ALLOW_PLAINTEXT=true GRAPH_AUTH_TOKEN_FILE="$ROOT/auth-token" \
  GRAPH_DATA_CACHE_BYTES=67108864 GRAPH_DATA_CACHE_DIR="$ROOT/cache" \
  GRAPH_NODE_ID=node-0 GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:27687 \
  GRAPH_BOLT_ADDR=127.0.0.1:27687 GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:27687 \
  GRAPH_HTTP_ADDR=127.0.0.1:28443 GRAPH_ADMIN_ADDR=127.0.0.1:29091 RUST_LOG=warn \
  "$BIN" >"$ROOT/node.log" 2>&1 &
node_pid=$!

for _ in $(seq 1 240); do
  curl -fsS http://127.0.0.1:29091/readyz >/dev/null 2>&1 && break
  if ! kill -0 "$node_pid" 2>/dev/null; then
    cat "$ROOT/node.log" >&2
    exit 1
  fi
  sleep 0.25
done
curl -fsS http://127.0.0.1:29091/readyz >/dev/null

for _ in $(seq 1 240); do
  NEO4J_PASSWORD="$NEO4J_PASSWORD" "$PYTHON" -c '
import os
from neo4j import GraphDatabase
with GraphDatabase.driver("bolt://127.0.0.1:27787", auth=("neo4j", os.environ["NEO4J_PASSWORD"])) as driver:
    driver.verify_connectivity()' >/dev/null 2>&1 && break
  sleep 0.5
done

"$PYTHON" scripts/differential_neo4j.py \
  bolt://127.0.0.1:27687 "$TOKEN" bolt://127.0.0.1:27787 "$NEO4J_PASSWORD"
