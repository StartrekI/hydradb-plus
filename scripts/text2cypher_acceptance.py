"""How much of the public Text2Cypher corpus HydraDB accepts.

Runs every query against an empty graph over Bolt: parse and lowering
rejections happen before data is touched, so acceptance measures the Cypher
subset, not the answers. Prints the acceptance rate and the commonest first
rejection reasons; writes one JSON line per query.

The corpus is the `cypher` column of neo4j/text2cypher-2024v1 (train + test),
stripped and deduplicated: 41,635 queries, as a JSON list of strings.

usage: text2cypher_acceptance.py <bolt uri> <token> <queries.json> <results.jsonl>
"""
import collections
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from neo4j import GraphDatabase, Query
from neo4j.exceptions import Neo4jError

URI, TOKEN, QUERIES, OUT = sys.argv[1:5]
queries = json.load(open(QUERIES))
driver = GraphDatabase.driver(URI, auth=("neo4j", TOKEN), max_connection_pool_size=16)


def one(query):
    try:
        with driver.session(database="default") as session:
            session.run(Query(query, timeout=10.0)).consume()
        return {"query": query, "status": "accepted", "message": ""}
    except Neo4jError as err:
        return {"query": query, "status": "rejected", "message": (err.message or "")[:400]}
    except Exception as err:  # noqa: BLE001 - every failure mode is a result
        return {"query": query, "status": "error", "message": f"{type(err).__name__}: {err}"[:400]}


reasons = collections.Counter()
accepted = 0
with open(OUT, "w") as out, ThreadPoolExecutor(8) as pool:
    for result in pool.map(one, queries):
        out.write(json.dumps(result) + "\n")
        if result["status"] == "accepted":
            accepted += 1
            continue
        reason = re.sub(r"\d+", "N", result["message"])
        reason = re.sub(r"'[^']*'|`[^`]*`", "'S'", reason)
        reasons[reason[:150]] += 1
driver.close()

for reason, count in reasons.most_common(15):
    print(f"{count:6d} {100 * count / len(queries):5.1f}%  {reason}")
print(f"summary: {accepted}/{len(queries)} text2cypher queries accepted "
      f"({100 * accepted / len(queries):.1f}%)")
