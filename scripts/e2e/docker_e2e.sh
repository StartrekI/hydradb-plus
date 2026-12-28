#!/usr/bin/env bash
# End-to-end in Docker: the production image of this tree, on S3-compatible
# storage behind an injected-latency proxy, checked against Neo4j.
#
# usage: docker_e2e.sh [report dir, default /tmp/hydradb-e2e/report]
#
# HYDRADB_E2E_DOCKER_ARGS adds `docker run` arguments to the node (e.g. "-e MALLOC_ARENA_MAX=2").
# E2E_PHASES runs a subset (e.g. "p1,p10"); E2E_N sets the graph size (default 50000 people, ~11 relationships each).
#
#   e2e-s3      RustFS, the S3-compatible object store HydraDB writes to
#   e2e-proxy   toxiproxy in front of it, adding latency to every request
#   e2e-neo4j   the reference database for scenarios.py
#   e2e-hydradb the runtime image built from this tree
#
# Runs scripts/e2e/scenarios.py, which sets the proxy latency per phase,
# restarts e2e-hydradb itself, and writes report.md and results.json.
# Needs Docker and PYTHON with the `neo4j` package.
set -euo pipefail
cd "$(dirname "$0")/../.."

REPORT=${1:-/tmp/hydradb-e2e/report}
PYTHON=${PYTHON:-python3}
NET=hydradb-e2e
TOKEN=e2e-harness-auth-token-32-characters-xx
NEO_PASSWORD=e2e-neo4j-password
S3_KEY=e2e-access-key
S3_SECRET=e2e-secret-key-long-enough
IMAGE=${HYDRADB_E2E_IMAGE:-hydradb:e2e}

cleanup() {
  docker rm -f e2e-hydradb e2e-neo4j e2e-proxy e2e-s3 >/dev/null 2>&1 || true
  docker network rm "$NET" >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup

if [[ -z "${HYDRADB_E2E_IMAGE:-}" ]]; then
  docker buildx build --file Dockerfile --target runtime --load -t "$IMAGE" . >/tmp/hydradb-e2e-build.log 2>&1 \
    || { tail -30 /tmp/hydradb-e2e-build.log; exit 1; }
fi

docker network create "$NET" >/dev/null
docker run -d --name e2e-s3 --network "$NET" \
  -e RUSTFS_ACCESS_KEY="$S3_KEY" -e RUSTFS_SECRET_KEY="$S3_SECRET" \
  rustfs/rustfs:latest >/dev/null
docker run -d --name e2e-proxy --network "$NET" -p 127.0.0.1:28474:8474 -p 127.0.0.1:28666:8666 \
  ghcr.io/shopify/toxiproxy:2.12.0 >/dev/null
docker run -d --name e2e-neo4j --network "$NET" -p 127.0.0.1:27787:7687 \
  -e NEO4J_AUTH="neo4j/$NEO_PASSWORD" -e NEO4J_server_memory_heap_max__size=2G \
  -e NEO4J_server_memory_pagecache_size=1G neo4j:5.26-community >/dev/null

for _ in $(seq 1 120); do curl -fsS http://127.0.0.1:28474/version >/dev/null 2>&1 && break; sleep 0.5; done
curl -fsS -X POST http://127.0.0.1:28474/proxies -d \
  '{"name":"s3","listen":"0.0.0.0:8666","upstream":"e2e-s3:9000","enabled":true}' >/dev/null

for _ in $(seq 1 60); do
  docker run --rm --network "$NET" -e AWS_ACCESS_KEY_ID="$S3_KEY" -e AWS_SECRET_ACCESS_KEY="$S3_SECRET" \
    -e AWS_DEFAULT_REGION=us-east-1 amazon/aws-cli --endpoint-url http://e2e-s3:9000 s3 mb s3://hydradb \
    >/dev/null 2>&1 && break
  sleep 1
done

mkdir -p /tmp/hydradb-e2e && printf '%s\n' "$TOKEN" >/tmp/hydradb-e2e/token && chmod 644 /tmp/hydradb-e2e/token
start_hydradb() {
  docker run -d --name e2e-hydradb --network "$NET" \
    -p 127.0.0.1:27687:7687 -p 127.0.0.1:28443:8443 -p 127.0.0.1:29090:9090 \
    -v /tmp/hydradb-e2e/token:/run/token:ro \
    -e CLOUD_PROVIDER=aws -e AWS_ACCESS_KEY_ID="$S3_KEY" -e AWS_SECRET_ACCESS_KEY="$S3_SECRET" \
    -e AWS_ENDPOINT=http://e2e-proxy:8666 -e AWS_BUCKET=hydradb -e AWS_REGION=us-east-1 -e AWS_ALLOW_HTTP=true \
    -e GRAPH_NAMESPACE=smoke -e GRAPH_ID=default -e GRAPH_CELL_ID=cell-0 -e GRAPH_CELLS=cell-0 \
    -e GRAPH_DATA_PATH=data -e GRAPH_ALLOW_PLAINTEXT=true -e GRAPH_AUTH_TOKEN_FILE=/run/token \
    -e GRAPH_DATA_CACHE_BYTES=268435456 -e GRAPH_DATA_CACHE_DIR=/var/cache/slatedb \
    -e GRAPH_NODE_ID=node-0 -e GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:27687 \
    -e GRAPH_BOLT_ADDR=0.0.0.0:7687 -e GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:27687 \
    -e GRAPH_HTTP_ADDR=0.0.0.0:8443 -e GRAPH_ADMIN_ADDR=0.0.0.0:9090 -e RUST_LOG=warn \
    ${HYDRADB_E2E_DOCKER_ARGS:-} "$IMAGE" >/dev/null
}
wait_ready() {
  for _ in $(seq 1 240); do
    curl -fsS http://127.0.0.1:29090/readyz >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  docker logs --tail 40 e2e-hydradb >&2
  exit 1
}
start_hydradb
wait_ready
for _ in $(seq 1 120); do
  "$PYTHON" -c "from neo4j import GraphDatabase
with GraphDatabase.driver('bolt://127.0.0.1:27787', auth=('neo4j', '$NEO_PASSWORD')) as d: d.verify_connectivity()" \
    >/dev/null 2>&1 && break
  sleep 1
done

status=0
"$PYTHON" scripts/e2e/scenarios.py bolt://127.0.0.1:27687 http://127.0.0.1:28443 http://127.0.0.1:29090 "$TOKEN" \
  bolt://127.0.0.1:27787 "$NEO_PASSWORD" http://127.0.0.1:28474 e2e-hydradb "$REPORT" || status=1
docker logs e2e-hydradb >"$REPORT/node.log" 2>&1 || true
grep -E '"level":"(ERROR|WARN)"' "$REPORT/node.log" >"$REPORT/node-warnings.log" || true
echo "node warnings/errors logged: $(wc -l <"$REPORT/node-warnings.log")"
exit $status
