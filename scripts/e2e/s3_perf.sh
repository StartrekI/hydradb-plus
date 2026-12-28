#!/usr/bin/env bash
# Two graph-node builds on S3-compatible storage behind injected latency: the
# setting a local-disk comparison cannot show, where every cache miss is a
# network round trip.
#
# usage: s3_perf.sh <base graph-node> <new graph-node> [rounds, default 2] [latency ms, default 10]
#
# The base build loads the graph once into one bucket; then the builds take
# turns serving it, each with a fresh (cold) local cache. Only read workloads
# run (BENCH_LIGHT), so the bucket is the same for every turn.
set -euo pipefail
cd "$(dirname "$0")/../.."

BASE=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
NEW=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
ROUNDS=${3:-2}
LATENCY_MS=${4:-10}
PYTHON=${PYTHON:-python3}
WORK=/tmp/hydradb-s3perf.noindex
NET=hydradb-s3perf
TOKEN=perf-harness-auth-token-32-characters-x
S3_KEY=perf-access-key
S3_SECRET=perf-secret-key-long-enough

cleanup() {
  [[ -n "${NODE_PID:-}" ]] && { kill -TERM "$NODE_PID" 2>/dev/null || true; wait "$NODE_PID" 2>/dev/null || true; }
  docker rm -f perf-proxy perf-s3 >/dev/null 2>&1 || true
  docker network rm "$NET" >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup
rm -rf "$WORK" && mkdir -p "$WORK"

docker network create "$NET" >/dev/null
docker run -d --name perf-s3 --network "$NET" \
  -e RUSTFS_ACCESS_KEY="$S3_KEY" -e RUSTFS_SECRET_KEY="$S3_SECRET" rustfs/rustfs:latest >/dev/null
docker run -d --name perf-proxy --network "$NET" -p 127.0.0.1:38474:8474 -p 127.0.0.1:38666:8666 \
  ghcr.io/shopify/toxiproxy:2.12.0 >/dev/null
for _ in $(seq 1 120); do curl -fsS http://127.0.0.1:38474/version >/dev/null 2>&1 && break; sleep 0.5; done
curl -fsS -X POST http://127.0.0.1:38474/proxies -d \
  '{"name":"s3","listen":"0.0.0.0:8666","upstream":"perf-s3:9000","enabled":true}' >/dev/null
for _ in $(seq 1 60); do
  docker run --rm --network "$NET" -e AWS_ACCESS_KEY_ID="$S3_KEY" -e AWS_SECRET_ACCESS_KEY="$S3_SECRET" \
    -e AWS_DEFAULT_REGION=us-east-1 amazon/aws-cli --endpoint-url http://perf-s3:9000 s3 mb s3://perf \
    >/dev/null 2>&1 && break
  sleep 1
done
set_latency() {
  curl -fsS -X DELETE http://127.0.0.1:38474/proxies/s3/toxics/latency >/dev/null 2>&1 || true
  [[ "$1" == 0 ]] && return 0
  curl -fsS -X POST http://127.0.0.1:38474/proxies/s3/toxics -d \
    "{\"name\":\"latency\",\"type\":\"latency\",\"stream\":\"downstream\",\"attributes\":{\"latency\":$1,\"jitter\":1}}" >/dev/null
}

start_node() { # binary cache-dir
  mkdir -p "$2"
  printf '%s\n' "$TOKEN" >"$WORK/token"
  CLOUD_PROVIDER=aws AWS_ACCESS_KEY_ID="$S3_KEY" AWS_SECRET_ACCESS_KEY="$S3_SECRET" \
    AWS_ENDPOINT=http://127.0.0.1:38666 AWS_BUCKET=perf AWS_REGION=us-east-1 AWS_ALLOW_HTTP=true \
    GRAPH_NAMESPACE=smoke GRAPH_ID=default GRAPH_CELL_ID=cell-0 GRAPH_CELLS=cell-0 \
    GRAPH_DATA_PATH=data GRAPH_ALLOW_PLAINTEXT=true GRAPH_AUTH_TOKEN_FILE="$WORK/token" \
    GRAPH_DATA_CACHE_BYTES=268435456 GRAPH_DATA_CACHE_DIR="$2" \
    GRAPH_NODE_ID=node-0 GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:17787 \
    GRAPH_BOLT_ADDR=127.0.0.1:17787 GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:17787 \
    GRAPH_HTTP_ADDR=127.0.0.1:18543 GRAPH_ADMIN_ADDR=127.0.0.1:19191 RUST_LOG=warn \
    "$1" >"$2/node.log" 2>&1 &
  NODE_PID=$!
  for _ in $(seq 1 480); do
    curl -fsS http://127.0.0.1:19191/readyz >/dev/null 2>&1 && return 0
    kill -0 "$NODE_PID" 2>/dev/null || { tail -20 "$2/node.log" >&2; exit 1; }
    sleep 0.25
  done
  echo "node did not become ready" >&2; exit 1
}
stop_node() { kill -TERM "$NODE_PID" 2>/dev/null || true; wait "$NODE_PID" 2>/dev/null || true; NODE_PID=; }

set_latency 0
start_node "$BASE" "$WORK/load-cache"
"$PYTHON" scripts/perf/bench.py bolt://127.0.0.1:17787 "$TOKEN" load "$WORK/load.json" load-only
stop_node

set_latency "$LATENCY_MS"
for round in $(seq 1 "$ROUNDS"); do
  for side in base new; do
    binary=$BASE; [[ $side == new ]] && binary=$NEW
    rm -rf "$WORK/cache-$side"
    start_node "$binary" "$WORK/cache-$side"
    BENCH_LIGHT=1 "$PYTHON" scripts/perf/bench.py bolt://127.0.0.1:17787 "$TOKEN" "$side" "$WORK/$side-$round.json" >/dev/null
    rss=$(ps -o rss= -p "$NODE_PID" | tr -d ' ')
    "$PYTHON" -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); d['rss_mb']=int(sys.argv[2])//1024; json.dump(d,open(p,'w'))" "$WORK/$side-$round.json" "$rss"
    stop_node
  done
done
echo "S3 latency ${LATENCY_MS} ms per request, cold local cache per run"
"$PYTHON" scripts/perf/compare.py "$WORK" "$ROUNDS"
