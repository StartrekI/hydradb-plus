"""Differential test: HydraDB against Neo4j, same driver, same graph.

Every query is inside the subset cypher-compat.md documents, so a different
answer is a semantic divergence, not a missing feature. The only accepted
divergences are the documented ones in ACCEPTED; anything else fails.

usage: differential_neo4j.py <hydradb bolt uri> <hydradb token> <neo4j bolt uri> <neo4j password>
"""
import datetime as dt
import json
import re
import sys

from neo4j import GraphDatabase
from neo4j.graph import Node, Relationship

HYDRA_URI, HYDRA_TOKEN, NEO_URI, NEO_PASSWORD = sys.argv[1:5]
HYDRA = (HYDRA_URI, ("neo4j", HYDRA_TOKEN), "default")
NEO = (NEO_URI, ("neo4j", NEO_PASSWORD), "neo4j")

NODES = {  # id -> (label, properties)
    1: ("L", {"name": "a", "x": 1}),
    2: ("L", {"name": "b", "x": 2.5}),
    3: ("L", {"name": "c"}),
    4: ("L", {"name": "d", "x": -3}),
    5: ("L", {"name": "e", "x": "str"}),
    6: ("L", {"name": "f", "x": 1.0}),
    20: ("M", {}), 21: ("M", {}),
    30: ("S", {}),
    10: ("P", {}), 11: ("P", {}),
}
EDGES = [  # (src, type, dst); the :P relationship twice on purpose
    (1, "T", 2), (1, "T", 3), (2, "T", 4), (3, "T", 4), (4, "T", 5),
    (6, "U", 5),
    (20, "C", 21), (21, "C", 20),
    (30, "S", 30),
    (10, "P", 11), (10, "P", 11),
]

QUERIES = [
    ("varlen diamond rows", "MATCH (a {id: 1})-[:T*1..2]->(b) RETURN b.id AS id"),
    ("varlen diamond count(*)", "MATCH (a {id: 1})-[:T*1..2]->(b) RETURN count(*) AS c"),
    ("varlen 1..3 rows", "MATCH (a {id: 1})-[:T*1..3]->(b) RETURN b.id AS id"),
    ("varlen exact 2..2", "MATCH (a {id: 1})-[:T*2..2]->(b) RETURN b.id AS id"),
    ("varlen DISTINCT", "MATCH (a {id: 1})-[:T*1..2]->(b) RETURN DISTINCT b.id AS id"),
    ("varlen cycle 1..3", "MATCH (a {id: 20})-[:C*1..3]->(b) RETURN b.id AS id"),
    ("varlen self-loop 1..3", "MATCH (a {id: 30})-[:S*1..3]->(b) RETURN b.id AS id"),
    ("2-hop over one self-loop", "MATCH (a {id: 30})-[:S]->(b)-[:S]->(c) RETURN c.id AS id"),
    ("2-hop around 2-cycle", "MATCH (a {id: 20})-[:C]->(b)-[:C]->(c) RETURN c.id AS id"),
    ("parallel rels rows", "MATCH (a {id: 10})-[:P]->(b) RETURN b.id AS id"),
    ("parallel rels count", "MATCH (a {id: 10})-[:P]->(b) RETURN count(*) AS c"),
    ("x > 1 (mixed types)", "MATCH (n:L) WHERE n.x > 1 RETURN n.id AS id"),
    ("NOT x = 1 (null/missing)", "MATCH (n:L) WHERE NOT n.x = 1 RETURN n.id AS id"),
    ("x = 1 OR name = 'c'", "MATCH (n:L) WHERE n.x = 1 OR n.name = 'c' RETURN n.id AS id"),
    ("x = 1 (int vs 1.0)", "MATCH (n:L) WHERE n.x = 1 RETURN n.id AS id"),
    ("x = 2.5", "MATCH (n:L) WHERE n.x = 2.5 RETURN n.id AS id"),
    ("range -3 <= x < 3", "MATCH (n:L) WHERE n.x >= -3 AND n.x < 3 RETURN n.id AS id"),
    ("inline {x: 1}", "MATCH (n:L {x: 1}) RETURN n.id AS id"),
    ("STARTS WITH", "MATCH (n:L) WHERE n.name STARTS WITH 'a' RETURN n.id AS id"),
    ("count(n.x) skips nulls", "MATCH (n:L) RETURN count(n.x) AS c"),
    ("count(*) all L", "MATCH (n:L) RETURN count(*) AS c"),
    ("DISTINCT 1 vs 1.0", "MATCH (n:L) WHERE n.x = 1 RETURN DISTINCT n.x AS x"),
    ("group count by src", "MATCH (a:L)-[:T]->(b) RETURN a.id AS a, count(*) AS c ORDER BY a"),
    ("collect ids", "MATCH (n:L) RETURN collect(n.id) AS ids"),
    ("ORDER BY mixed-type x", "MATCH (n:L) RETURN n.id AS id, n.x AS x ORDER BY x, id"),
    ("ORDER BY id DESC SKIP LIMIT", "MATCH (n:L) RETURN n.id AS id ORDER BY id DESC SKIP 1 LIMIT 2"),
    ("OPTIONAL MATCH nulls", "MATCH (a:L) OPTIONAL MATCH (a)-[:T]->(b) RETURN a.id AS a, b.id AS b"),
    ("edge list", "MATCH (a:L)-[:T]->(b:L) RETURN a.id AS a, b.id AS b ORDER BY a, b"),
    ("count on empty match", "MATCH (a {id: 999})-[:T]->(b) RETURN count(*) AS c"),
    ("co-neighbours of 2", "MATCH (a {id: 2})<-[:T]-(b)-[:T]->(c) RETURN c.id AS id"),
    ("co-parents of 4", "MATCH (a {id: 4})<-[:T]-(b)<-[:T]-(c) RETURN c.id AS id"),
    ("NOT (x <> 1)", "MATCH (n:L) WHERE NOT (n.x <> 1) RETURN n.id AS id"),
    ("x <> 1", "MATCH (n:L) WHERE n.x <> 1 RETURN n.id AS id"),
    ("NOT STARTS WITH on missing", "MATCH (n:L) WHERE NOT n.x STARTS WITH 's' RETURN n.id AS id"),
    ("IS NULL", "MATCH (n:L) WHERE n.x IS NULL RETURN n.id AS id"),
    ("IN list", "MATCH (n:L) WHERE n.x IN [1, 'str'] RETURN n.id AS id"),
    ("ENDS WITH / CONTAINS", "MATCH (n:L) WHERE n.name ENDS WITH 'e' OR n.name CONTAINS 'c' RETURN n.id AS id"),
    ("min / max across types", "MATCH (n:L) RETURN min(n.x) AS lo, max(n.x) AS hi"),
    ("sum / avg of numbers", "MATCH (n:L) WHERE n.id <> 5 RETURN sum(n.x) AS s, avg(n.x) AS a"),
    ("count(DISTINCT) of values", "MATCH (n:L) RETURN count(DISTINCT n.x) AS c"),
    ("count of a variable", "MATCH (a:L) OPTIONAL MATCH (a)-[:T]->(b) RETURN a.id AS a, count(b) AS c ORDER BY a"),
    ("RETURN a node", "MATCH (n:L {id: 3}) RETURN n"),
    ("RETURN a relationship", "MATCH (a {id: 1})-[r:T]->(b {id: 2}) RETURN r"),
    ("collect nodes", "MATCH (a {id: 1})-[:T]->(b) RETURN collect(b) AS bs"),
    ("DISTINCT nodes", "MATCH (a:L)-[:T]->(b) RETURN DISTINCT b"),
    ("WITH aggregate then WHERE", "MATCH (a:L)-[:T]->(b) WITH a, count(b) AS c WHERE c > 1 RETURN a.id AS a, c"),
    ("WITH top-k by alias", "MATCH (a:L)-[:T]->(b) WITH b, count(a) AS fans ORDER BY fans DESC, b.id LIMIT 2 RETURN b.id AS b, fans"),
    ("WITH DISTINCT 2-hop", "MATCH (a:L)-[:T]->(b)-[:T]->(c) WITH DISTINCT c RETURN c.id AS id"),
    ("WITH ORDER LIMIT then WHERE", "MATCH (n:L) WITH n ORDER BY n.id DESC LIMIT 4 WHERE n.x IS NOT NULL RETURN n.id AS id"),
    ("WITH renames", "MATCH (a:L)-[:T]->(b) WITH a AS src, b.name AS dst RETURN src.name AS s, dst"),
    ("WITH groups 1 and 1.0", "MATCH (n:L) WITH n.x AS x, count(*) AS c RETURN x, c"),
    ("untyped outgoing", "MATCH (a {id: 1})-[r]->(b) RETURN b.id AS id"),
    ("two types", "MATCH (a)-[:T|U]->(b {id: 5}) RETURN a.id AS id"),
    ("undirected", "MATCH (a {id: 4})-[:T]-(b) RETURN b.id AS id"),
    ("undirected self-loop once", "MATCH (a {id: 30})-[:S]-(b) RETURN count(*) AS c"),
    ("undirected 2-cycle", "MATCH (a {id: 20})-[:C]-(b) RETURN b.id AS id"),
    ("undirected untyped", "MATCH (a {id: 5})--(b) RETURN b.id AS id"),
    ("uniqueness over parallel rels", "MATCH (a {id: 10})-[r1]-(b)-[r2]-(c) RETURN c.id AS id"),
    ("MATCH after WITH", "MATCH (a:L)-[:T]->(b) WITH b, count(a) AS fans WHERE fans > 1 MATCH (b)-[:T]->(c) RETURN b.id AS b, c.id AS c"),
    ("WITH value in later WHERE", "MATCH (n {id: 2}) WITH n.x AS lim MATCH (m:L) WHERE m.x < lim RETURN m.id AS id"),
    ("function in WHERE", "MATCH (n:L) WHERE toUpper(n.name) = 'B' RETURN n.id AS id"),
    ("type of untyped", "MATCH (a {id: 1})-[r]->(b) RETURN type(r) AS t, b.id AS b"),
    ("arithmetic", "MATCH (n:L) WHERE n.x IS NOT NULL AND n.id <> 5 RETURN n.id AS id, n.x * 2 AS dbl, n.id + 0.5 AS h"),
    ("string concatenation", "MATCH (n:L) RETURN n.name + '-' + toString(n.id) AS tag"),
    ("ORDER BY a function", "MATCH (n:L) RETURN n.id AS id ORDER BY size(n.name) DESC, id"),
    ("aggregate of a function", "MATCH (n:L) WHERE n.id <> 5 RETURN sum(toFloat(n.x)) AS s"),
    ("unbounded *", "MATCH (a {id: 1})-[:T*]->(b) RETURN DISTINCT b.id AS id"),
    ("unbounded untyped from a label", "MATCH (a:M)-[*]->(b) RETURN DISTINCT b.id AS id"),
    ("unbounded undirected", "MATCH (a {id: 5})-[*]-(b) RETURN DISTINCT b.id AS id"),
    ("undirected cycle keeps the source", "MATCH (a {id: 20})-[*]-(b) RETURN DISTINCT b.id AS id"),
    ("two types, 2 or more hops", "MATCH (a {id: 1})-[:T|U*2..]->(b) RETURN DISTINCT b.id AS id"),
    ("properties of a node", "MATCH (n:L {id: 1}) RETURN properties(n) AS p"),
    ("DISTINCT properties", "MATCH (a:L)-[:T]->(b) RETURN DISTINCT properties(b) AS p"),
    ("WITH chained aggregates", "MATCH (a:L)-[:T]->(b) WITH a, count(b) AS out WITH max(out) AS top, min(out) AS low RETURN top, low"),
    ("pattern predicate NOT", "MATCH (a:L)-[:T]->(b) WHERE NOT (b)-[:T]->() RETURN a.id AS a, b.id AS b"),
    ("pattern predicate, both ends bound", "MATCH (a:L), (b:L) WHERE (a)-[:T]->(b) RETURN a.id AS a, b.id AS b"),
    ("exists() pattern", "MATCH (a:L) WHERE exists((a)-[:U]->()) RETURN a.id AS id"),
    ("pattern OR property", "MATCH (n:L) WHERE n.x = 1 OR (n)<-[:T]-() RETURN n.id AS id"),
    ("pattern with a labelled anonymous node", "MATCH (a:L) WHERE (a)-[:T]->(:L {name: 'd'}) RETURN a.id AS id"),
    ("undirected pattern predicate", "MATCH (m:M) WHERE (m)-[:C]-(:M) RETURN m.id AS id"),
    ("WITH WHERE pattern", "MATCH (a:L) WITH a WHERE (a)-[:T]->() RETURN a.id AS id"),
    ("pattern over a null binding", "MATCH (a:L) OPTIONAL MATCH (a)-[:U]->(b) WITH a, b WHERE NOT (b)<-[:T]-() RETURN a.id AS a"),
    ("anti-join, LSQB q8 shape", "MATCH (a:L)-[:T]->(b)-[:T]->(c) WHERE NOT (a)-[:T]->(c) RETURN a.id AS a, c.id AS c"),
    ("generic CASE", "MATCH (n:L) RETURN n.id AS id, CASE WHEN n.x > 1 THEN 'big' WHEN n.x IS NULL THEN 'none' ELSE 'small' END AS size"),
    ("simple CASE without ELSE", "MATCH (n:L) RETURN n.id AS id, CASE n.name WHEN 'a' THEN 1 WHEN 'b' THEN 2 END AS v"),
    ("CASE in WHERE", "MATCH (n:L) WHERE (CASE WHEN n.x >= 1 THEN 1 ELSE 0 END) = 1 RETURN n.id AS id"),
    ("sum of CASE", "MATCH (n:L) RETURN sum(CASE WHEN n.x > 0 THEN 1 ELSE 0 END) AS positives"),
    ("ORDER BY CASE", "MATCH (n:L) RETURN n.id AS id ORDER BY CASE WHEN n.x IS NULL THEN 0 ELSE 1 END, id"),
    ("predicate as a value", "MATCH (n:L) RETURN n.id AS id, n.x > 1 AS big, n.x IS NULL AS missing"),
    ("shortestPath length", "MATCH p = shortestPath((a:L {id: 1})-[:T*]->(b:L {id: 5})) RETURN length(p) AS len"),
    ("shortestPath nodes, unique path", "MATCH p = shortestPath((a:L {id: 4})-[:T*]->(b:L {id: 5})) RETURN nodes(p) AS ns, size(relationships(p)) AS r"),
    ("shortestPath over two types, undirected", "MATCH (a:L {id: 1}), (b:L {id: 6}) MATCH p = shortestPath((a)-[:T|U*]-(b)) RETURN length(p) AS len"),
    ("shortestPath written right to left", "MATCH p = shortestPath((b:L {id: 5})<-[:T*]-(a:L {id: 1})) RETURN length(p) AS len, size(nodes(p)) AS n"),
    ("no shortestPath, OPTIONAL", "MATCH (a:L {id: 5}), (b:L {id: 1}) OPTIONAL MATCH p = shortestPath((a)-[:T*]->(b)) RETURN a.id AS a, p IS NULL AS missing"),
    ("allShortestPaths count", "MATCH p = allShortestPaths((a:L {id: 1})-[:T*]->(b:L {id: 5})) RETURN length(p) AS len, count(*) AS c"),
    ("allShortestPaths nodes", "MATCH p = allShortestPaths((a:L {id: 1})-[:T|U*]-(b:L {id: 6})) RETURN [n IN nodes(p) | n.id] AS ns ORDER BY ns"),
    ("allShortestPaths none, OPTIONAL", "MATCH (a:L {id: 5}), (b:L {id: 1}) OPTIONAL MATCH p = allShortestPaths((a)-[:T*]->(b)) RETURN count(p) AS c"),
    ("SKIP and LIMIT expressions", "MATCH (n:L) RETURN n.id AS id ORDER BY id SKIP size([1, 2]) LIMIT toInteger(ceil(1.5))"),
    ("SNB IC13 shape", "MATCH (a:L {id: 1}), (b:L {id: 5}), p = shortestPath((a)-[:T*]-(b)) RETURN CASE p IS NULL WHEN true THEN -1 ELSE length(p) END AS len"),
    # FOREACH as the last clause (written as UNWIND); last so its writes,
    # under their own labels, reach no case above. Each write is read back.
    ("FOREACH CREATE", "FOREACH (x IN [1, 2, 3] | CREATE (:FeC {v: x}))"),
    ("FOREACH CREATE read", "MATCH (f:FeC) RETURN f.v AS v ORDER BY v"),
    ("FOREACH over a scalar, then null", "FOREACH (x IN 5 | CREATE (:FeS {v: x}))"),
    ("FOREACH over null", "FOREACH (x IN null | CREATE (:FeS {v: -1}))"),
    ("FOREACH scalar read", "MATCH (f:FeS) RETURN f.v AS v"),
    ("FOREACH MERGE with ON MATCH", "FOREACH (x IN [1, 1, 2] | MERGE (m:FeM {v: x}) ON MATCH SET m.seen = true)"),
    ("FOREACH MERGE read", "MATCH (m:FeM) RETURN m.v AS v, m.seen AS seen ORDER BY v"),
    ("FOREACH per matched row", "MATCH (n:L) WHERE n.id IN [1, 2] FOREACH (k IN [n.id, n.id * 10] | CREATE (:FeR {k: k}))"),
    ("FOREACH per row read", "MATCH (r:FeR) RETURN r.k AS k ORDER BY k"),
    ("nested FOREACH", "FOREACH (x IN [1, 2] | FOREACH (y IN ['a', 'b'] | CREATE (:FeN {k: toString(x) + y})))"),
    ("nested FOREACH read", "MATCH (f:FeN) RETURN f.k AS k ORDER BY k"),
    ("FOREACH DETACH DELETE", "MATCH (f:FeN) WITH collect(f) AS fs FOREACH (f IN fs | DETACH DELETE f)"),
    ("FOREACH DELETE read", "MATCH (f:FeN) RETURN count(f) AS c"),
    ("FOREACH with MATCH inside (both reject)", "FOREACH (x IN [1] | MATCH (n) SET n.v = x)"),
    # Conversions as Neo4j runs them on Java, and the percentiles.
    ("float text, Java format", "RETURN toString(1e20) AS a, toString(1e7) AS b, toString(0.0001) AS c, toString(123456.789) AS d, 'x' + 5e-324 AS e"),
    ("float text, specials", "RETURN toString(1.0/0.0) AS a, toString(-1.0/0.0) AS b, toString(-0.0) AS c"),
    ("toInteger of text", "RETURN toInteger('12.7') AS a, toInteger('0.99999999999999999999') AS b, toInteger(' 12 ') AS c, toInteger('1e3') AS d"),
    ("toInteger too large (both reject)", "RETURN toInteger('9223372036854775808') AS a"),
    ("toFloat of text", "RETURN toFloat('1e400') AS a, toFloat(' 2.5 ') AS b, toFloat('0x1p3') AS c, toFloat('1.5f') AS d, toFloat('inf') AS e"),
    ("conversion OrNull and lists", "RETURN toIntegerOrNull('x') AS a, toBooleanOrNull('TRUE') AS b, toIntegerList(['1', 'x', 2.5]) AS c, toStringList([1, 2.5]) AS d"),
    ("percentiles", "UNWIND [1, 2, 3, 4, 4] AS x RETURN percentileDisc(x, 0.5) AS d, percentileCont(x, 0.3) AS c, percentileDisc(DISTINCT x, 0.75) AS dd"),
    ("percentiles grouped", "MATCH (n:L) RETURN n.id % 2 AS g, percentileCont(n.id, 0.5) AS c ORDER BY g"),
    ("percentile out of range (both reject)", "UNWIND [1] AS x RETURN percentileDisc(x, 1.5) AS d"),
    # Scalar functions as Neo4j answers them (StrictMath where ARM Neo4j uses it).
    ("round, Java rules", "RETURN round(0.49999999999999994) AS a, round(-2.5) AS b, round(1e300) AS c, round(1.005, 2) AS d, round(-2.5, 0, 'HALF_UP') AS e, round(2.5, 0, 'HALF_EVEN') AS f"),
    ("math, StrictMath", "RETURN tan(1) AS a, asin(0.5) AS b, atan2(1, 2) AS c, log(10) AS d, log10(1000) AS e, exp(1) AS f, degrees(pi()) AS g, isNaN(1) AS h"),
    ("trim, Java whitespace", "RETURN trim('\\u00a0x\\u00a0') AS a, trim('\\u2003x\\u2003') AS b, btrim('yxaxy', 'xy') AS c, ltrim('yxaxy', 'xy') AS d, size('\\u00e9') AS e"),
    ("split, Neo4j rules", "RETURN split('abc', '') AS a, split('', ',') AS b, split(',', ',') AS c, split('abc', ['', 'b']) AS d, split('ab', ['a', 'ab']) AS e, split('aXbXc', ['X', 'b']) AS f"),
    ("normalize", "RETURN normalize('e\\u0301') = '\\u00e9' AS a, normalize('\\ufb01', NFKC) AS b"),
    ("integer division wraps", "RETURN -9223372036854775808 / -1 AS a, -9223372036854775808 % -1 AS b"),
    ("equal numbers sort", "UNWIND [0, 0.0, -0.0] AS x RETURN x ORDER BY x"),
    ("rounding mode error (both reject)", "RETURN round(2.5, 0, 'half_even') AS a"),
    # Map projections, and ORDER BY a property of a RETURN or WITH alias.
    ("map projection", "MATCH (n:L) WHERE n.id IN [1, 2] RETURN n {.id, .name, tag: 'x'} AS m ORDER BY m.id"),
    ("map projection all and override", "MATCH (n:L {id: 1}) RETURN n {name: 'z', .*}.name AS a, n {.*, name: 'z'}.name AS b"),
    ("map projection nested in collect", "MATCH (n:L) WHERE n.id IN [1, 2] WITH n ORDER BY n.id RETURN collect(n {.id}) AS ms"),
    ("map projection of null", "OPTIONAL MATCH (x:Nope) RETURN x {.a} AS m"),
    ("ORDER BY alias property", "MATCH (n:L) RETURN {id: n.id} AS m ORDER BY m.id DESC LIMIT 3"),
    ("ORDER BY renamed variable", "MATCH (n:L) RETURN n.id AS id ORDER BY id DESC LIMIT 2"),
    ("map projection of expression (both reject)", "WITH {a: {b: 1}} AS m RETURN m.a {.b} AS p"),
    # NaN equals nothing, so each is its own DISTINCT value and group; sum and
    # avg take durations; every numeric aggregate takes DISTINCT.
    ("NaN is distinct", "UNWIND [0.0/0.0, 0.0/0.0, 1] AS x RETURN count(DISTINCT x) AS c, size(collect(DISTINCT x)) AS s"),
    ("NaN groups", "UNWIND [0.0/0.0, 0.0/0.0, 1] AS x WITH x, count(*) AS n RETURN count(*) AS groups, sum(n) AS rows"),
    ("NaN in lists and maps is distinct", "UNWIND [[0.0/0.0], [0.0/0.0]] AS l WITH collect(DISTINCT l) AS ls RETURN size(ls) AS c"),
    ("UNION keeps both NaNs", "RETURN 0.0/0.0 AS x UNION RETURN 0.0/0.0 AS x"),
    ("DISTINCT numeric aggregates", "UNWIND [1, 1.0, 2, null] AS x RETURN sum(DISTINCT x) AS s, avg(DISTINCT x) AS a, stDev(DISTINCT x) AS sd, stDevP(DISTINCT x) AS sp, min(DISTINCT x) AS mn"),
    ("DISTINCT sum per group", "UNWIND [1, 2, 2, 3] AS x RETURN x % 2 AS k, sum(DISTINCT x) AS s ORDER BY k"),
    ("sum and avg of durations", "UNWIND [duration('P1M'), duration('P2M'), duration('P1D')] AS d RETURN sum(d) AS s, avg(d) AS a"),
    ("avg of durations spills months into days", "UNWIND [duration('P1M'), duration('P0D'), duration('P0D')] AS d RETURN avg(d) AS a"),
    ("sum of numbers and durations (both reject)", "UNWIND [duration('P1D'), 1] AS d RETURN sum(d) AS s"),
    # SET: a run of `x.p = …` items on one variable, and each `+=` / `=` map,
    # evaluates every value before applying any. Last, under their own label.
    ("SET setup", "CREATE (:SR {id: 900, a: 1, b: 2})-[:SRR {w: 0}]->(:SR {id: 901, a: 10})"),
    ("CREATE with constant operators", "CREATE (:SRC {x: 1 + 1, y: 2.0 * 3, z: 'a' + 'b'})"),
    ("CREATE with constant operators read", "MATCH (n:SRC {x: 1 + 1}) RETURN n.x AS x, n.y AS y, n.z AS z"),
    ("SET run swaps", "MATCH (n:SR {id: 900}) SET n.a = n.b, n.b = n.a"),
    ("SET run swaps read", "MATCH (n:SR {id: 900}) RETURN n.a AS a, n.b AS b"),
    ("SET += map reads before", "MATCH (n:SR {id: 900}) SET n += {a: n.b, b: n.a, c: n.a * 10}"),
    ("SET += map read", "MATCH (n:SR {id: 900}) RETURN n.a AS a, n.b AS b, n.c AS c"),
    ("SET runs per variable", "MATCH (n:SR {id: 900}), (m:SR {id: 901}) SET n.a = m.a, m.a = n.a, n.d = n.a"),
    ("SET runs per variable read", "MATCH (n:SR) RETURN n.id AS id, n.a AS a, n.d AS d ORDER BY id"),
    ("SET run on a relationship", "MATCH (:SR {id: 900})-[r:SRR]->(m) SET r.w = 5, r.u = r.w, m.z = r.w"),
    ("SET run on a relationship read", "MATCH (:SR {id: 900})-[r:SRR]->(m) RETURN r.w AS w, r.u AS u, m.z AS z"),
    ("SET = map keeping the id", "MATCH (n:SR {id: 900}) SET n = {id: 900, e: n.a, f: n.c}"),
    ("SET = map keeping the id read", "MATCH (n:SR {id: 900}) RETURN n.id AS id, n.a AS a, n.e AS e, n.f AS f"),
    ("SET clauses apply in turn", "MATCH (n:SR {id: 901}) SET n.g = 3 SET n.h = n.g"),
    ("SET clauses apply in turn read", "MATCH (n:SR {id: 901}) RETURN n.g AS g, n.h AS h"),
    ("SET += empty map", "MATCH (n:SR {id: 901}) SET n += {} RETURN n.g AS g"),
    ("SET copies a node's properties", "CREATE (:SRA {name: 'A', v: 1})-[:SRT {k: 1}]->(:SRB {name: 'B', w: 2})"),
    ("SET b = a", "MATCH (a:SRA), (b:SRB) SET b = a RETURN b.name AS n, b.v AS v, b.w AS w"),
    ("SET a += map variable", "WITH {x: 1, v: null} AS m MATCH (a:SRA) SET a += m RETURN a.name AS n, a.v AS v, a.x AS x"),
    ("SET r = node, node = r", "MATCH (a:SRA)-[r:SRT]->(b) SET r = b, a = r RETURN r.name AS rn, r.k AS rk, a.name AS an"),
    ("SET a = 1 (both reject)", "MATCH (a:SRA) SET a = 1"),
    # DELETE of a list element, map value or path; CREATE then SET reading it.
    ("DELETE setup", "CREATE (u:DU {k: 1})-[:DF {w: 1}]->(:DF2 {k: 10}), (u)-[:DF {w: 2}]->(:DF2 {k: 20})"),
    ("DETACH DELETE a list element", "MATCH (:DU)-[:DF]->(n) WITH n ORDER BY n.k WITH collect(n) AS fs DETACH DELETE fs[0]"),
    ("DETACH DELETE a list element read", "MATCH (n:DF2) RETURN n.k AS k"),
    ("DELETE a map value", "MATCH (:DU)-[r:DF]->() WITH {key: r} AS m DELETE m.key"),
    ("DELETE a map value read", "MATCH (:DU)-[r:DF]->() RETURN count(r) AS c"),
    ("DELETE a constant (both reject)", "MATCH (n:DU) DELETE 1 + 1"),
    ("CREATE then SET reading it", "CREATE (a:DC {xs: [1, 2]}) SET a.xs = a.xs + [3], a.n = size(a.xs) RETURN a.xs AS xs, a.n AS n"),
    # A DELETE clause checks remaining relationships after all its items; a
    # CREATE value reads a node of an earlier path.
    ("DELETE node before its relationship setup", "CREATE (:DO {k: 1})-[:DOR]->(:DO {k: 2})"),
    ("DELETE node before its relationship", "MATCH (n:DO {k: 1})-[r]-() DELETE n, r"),
    ("DELETE node before its relationship read", "MATCH (n:DO) RETURN n.k AS k"),
    ("CREATE reads an earlier path", "CREATE (a:CR {id: 0, num: 42}), (:CR {num: 3}), (:CR2 {num: a.id, n2: a.num + 1})"),
    ("CREATE reads an earlier path read", "MATCH (k:CR2) RETURN k.num AS num, k.n2 AS n2"),
    ("CREATE reads its own path (both reject)", "CREATE (a:CR3 {v: 5})-[:R]->(b:CR3 {w: a.v})"),
    # A refused DELETE writes nothing; a path variable can be deleted.
    ("refused DELETE setup", "CREATE (:AQ {k: 1}), (:AQ {k: 2}), (:AQ {k: 3})-[:AQR]->(:AQ {k: 4})"),
    ("refused DELETE (both reject)", "MATCH (n:AQ) WHERE n.k < 4 DELETE n"),
    ("refused DELETE wrote nothing", "MATCH (n:AQ) RETURN count(n) AS c"),
    ("DETACH DELETE a path variable", "MATCH p = (:AQ {k: 3})-->() DETACH DELETE p"),
    ("DETACH DELETE a path variable read", "MATCH (n:AQ) RETURN n.k AS k"),
    # An error in the RETURN after a DELETE writes nothing.
    ("DELETE then failing RETURN setup", "CREATE (:AT {k: 1})-[:ATR]->(:AT {k: 2})"),
    ("DELETE then failing RETURN (both reject)", "MATCH (n:AT) DETACH DELETE n WITH count(*) AS c RETURN 1 / (c - 2) AS z"),
    ("DELETE then failing RETURN wrote nothing", "MATCH (n:AT) RETURN count(n) AS c"),
    # Writes in several parts: WITH * with and without variables; CREATE … MERGE.
    ("WITH * with no variable", "CREATE (:WS) CREATE (:WS) WITH * MERGE (:WS)"),
    ("WITH * with no variable read", "MATCH (x:WS) RETURN count(x) AS c"),
    ("CREATE then MERGE reading it", "CREATE (a:WS2 {num: 1}) MERGE (b:WS2 {v: a.num}) RETURN b.v AS v"),
    ("WITH * carrying a variable", "CREATE (a:WS3 {num: 1}) WITH * MERGE (a)-[:WSR]->(b:WS3 {v: a.num}) RETURN b.v AS v"),
    # Round 33: a computed per-row key; a relationship filter with a bound end.
    ("computed per-row node key", "UNWIND [1, 2, 3] AS i MATCH (n:L {id: i + 1}) RETURN i, n.id AS id ORDER BY i"),
    ("computed key with another key", "UNWIND [1, 2] AS i MATCH (n:L) WHERE n.x = i % 2 AND n.id = i RETURN i, n.id AS id ORDER BY i"),
    ("relationship filter, labelled ends", "MATCH (a:L)-[r:T]->(b:L) WHERE r.w = 1 RETURN a.id AS a, b.id AS b ORDER BY a, b"),
    # Round 34: an anonymous relationship with a property map (it matched none).
    ("anonymous relationship map setup", "CREATE (:AR {k: 1})-[:ARR {w: 1}]->(:AR {k: 2}), (:AR {k: 3})-[:ARR {w: 2}]->(:AR {k: 4})"),
    ("anonymous relationship map", "MATCH (a:AR)-[:ARR {w: 1}]->(b) RETURN a.k AS a, b.k AS b"),
    ("anonymous relationship map, both directions", "MATCH (a:AR)-[:ARR {w: 2}]-(b) RETURN a.k AS a, b.k AS b ORDER BY a"),
    ("anonymous relationship map in a predicate", "MATCH (a:AR) WHERE (a)-[:ARR {w: 1}]->() RETURN a.k AS a"),
    ("anonymous relationship map, OPTIONAL", "MATCH (a:AR) OPTIONAL MATCH (a)-[:ARR {w: 2}]->(b) RETURN a.k AS a, b.k AS b ORDER BY a"),
    ("anonymous relationship map, float value", "MATCH (a:AR)-[:ARR {w: 1.0}]->(b) RETURN count(*) AS c"),
    # Round 35: relationship type expressions; a property map on a
    # variable-length pattern of several types, none, or undirected; such
    # patterns in EXISTS { } / COUNT { }.
    ("type expression setup", "CREATE (a:VN {k: 1}), (b:VN {k: 2}), (c:VN {k: 3}), (d:VN {k: 4}), (a)-[:VR {w: 1}]->(b), (a)-[:VR {w: 2}]->(b), (b)-[:VS {w: 1}]->(c), (c)-[:VR {w: 1}]->(a), (c)-[:VT {w: 1.0}]->(d), (d)-[:VS {w: 1}]->(d), (b)-[:VT {w: 2}]->(d)"),
    ("relationship type negation", "MATCH (x:VN)-[r:!VR]->(y) RETURN x.k AS x, type(r) AS t, y.k AS y"),
    ("relationship type conjunction of negations", "MATCH (x:VN)-[r:!VR&!VS]->(y) RETURN x.k AS x, y.k AS y"),
    ("relationship type, any", "MATCH (x:VN {k: 1})-[:%]->(y) RETURN y.k AS y, count(*) AS c ORDER BY y"),
    ("relationship type, grouped", "MATCH (x:VN)-[r:(VR|VS)&!VS]->(y) RETURN x.k AS x, y.k AS y"),
    ("multi-type varlen with a map", "MATCH (x:VN {k: 1})-[:VR|VS*1..3 {w: 1}]->(y) RETURN y.k AS y, count(*) AS c ORDER BY y"),
    ("untyped varlen with a map", "MATCH (x:VN {k: 1})-[*1..3 {w: 1}]->(y:VN) RETURN y.k AS y, count(*) AS c ORDER BY y"),
    ("undirected varlen with a map", "MATCH (x:VN {k: 4})-[:VS|VT*0..2 {w: 1}]-(y) RETURN y.k AS y, count(*) AS c ORDER BY y"),
    ("varlen with a map, relationship list", "MATCH (x:VN {k: 1})-[rs:VR|VS|VT*1..3 {w: 1}]->(y) RETURN [r IN rs | type(r)] AS t ORDER BY t"),
    ("EXISTS with a varlen map", "MATCH (x:VN) WHERE EXISTS { (x)-[:VR|VS*1..2 {w: 1}]->(:VN {k: 3}) } RETURN x.k AS k"),
    ("EXISTS with a single-type varlen", "MATCH (x:VN) WHERE EXISTS { (x)-[:VR*1..2]->(:VN {k: 2}) } RETURN x.k AS k"),
    ("COUNT with a varlen map", "MATCH (x:VN) RETURN x.k AS k, COUNT { (x)-[:VR|VS*1..2 {w: 1}]->() } AS c ORDER BY k"),
    # Round 36: variable-length pattern predicates walk trails as a MATCH
    # does; a relationship at most once in a predicate; zero hops reach a
    # node with no edge of the type; empty hop ranges; WITH DISTINCT … WHERE
    # reading a projected expression; CREATE then DELETE.
    ("predicate setup", "CREATE (a:ZQ {k: 1})-[:ZK]->(b:ZQ {k: 2}), (c:ZQ {k: 3})-[:ZK]->(d:ZQ {k: 4})-[:ZK]->(c), (e:ZQ {k: 5})"),
    ("varlen pattern predicate", "MATCH (x:ZQ) WHERE (x)-[:ZK*]->() RETURN x.k AS k"),
    ("varlen predicate, exact length past a walk", "MATCH (x:ZQ) WHERE (x)-[:ZK*3]-() RETURN x.k AS k"),
    ("varlen predicate, cycle back", "MATCH (x:ZQ) WHERE (x)-[:ZK*2]-(x) RETURN x.k AS k"),
    ("varlen predicate, several types", "MATCH (x:ZQ) WHERE (x)-[:ZK|ZJ*2..3]-() RETURN x.k AS k"),
    ("predicate reusing a relationship", "MATCH (x:ZQ) WHERE (x)-[:ZK]-()-[:ZK]-(x) RETURN x.k AS k"),
    ("predicate reusing one, varlen", "MATCH (x:ZQ) WHERE (x)-[:ZK]-()-[:ZK*1..2]-(x) RETURN x.k AS k"),
    ("zero hops with no edge of the type", "MATCH (x:ZQ) WHERE (x)-[:ZK*0..1]->(x) RETURN x.k AS k"),
    ("zero hops, MATCH DISTINCT", "MATCH (x:ZQ) MATCH (x)-[:ZK*0..1]->(y) RETURN DISTINCT x.k AS k"),
    ("zero hops, count DISTINCT", "MATCH (x:ZQ) MATCH (x)-[:ZK*0..2]->(y) RETURN x.k AS k, count(DISTINCT y) AS c ORDER BY k"),
    ("empty hop range", "MATCH (x:ZQ) MATCH (x)-[:ZK*2..1]->(y) RETURN y.k AS k"),
    ("empty hop range, OPTIONAL", "MATCH (x:ZQ {k: 1}) OPTIONAL MATCH (x)-[:ZK*..0]->(y) RETURN x.k AS k, y"),
    ("WITH DISTINCT WHERE a projected expression", "MATCH (x:ZQ) WITH DISTINCT x.k % 2 AS p WHERE x.k % 2 = 1 RETURN p"),
    ("WITH DISTINCT WHERE a projected property", "MATCH (x:ZQ) WITH DISTINCT x.k AS k WHERE x.k > 3 RETURN k"),
    ("aggregating WITH WHERE a grouping key", "MATCH (x:ZQ) WITH x.k AS k, count(*) AS c WHERE x.k < 3 RETURN k, c"),
    ("WITH DISTINCT WHERE a renamed node", "MATCH (x:ZQ) WITH DISTINCT x AS y WHERE x.k = 2 RETURN y.k AS k"),
    ("CREATE then DELETE", "MATCH (x:ZQ {k: 5}) CREATE (n:ZTmp) DELETE n RETURN count(*) AS c"),
    # Round 37: undirected MERGE, MERGE p = …, a relationship list as a
    # variable-length pattern, row values in predicate maps, patterns inside
    # a comprehension's value.
    ("undirected merge setup", "CREATE (a:ZM {id: 2}), (b:ZM {id: 1}), (c:ZM {id: 3}), (a)-[:ZKN {name: 'ab'}]->(b), (c)-[:ZKN {name: 'cb'}]->(b), (b)-[:ZKN {name: 'bc'}]->(c)"),
    ("undirected merge matches outgoing", "MATCH (a:ZM {id: 2}), (b:ZM {id: 1}) MERGE (a)-[r:ZKN]-(b) RETURN r.name AS n"),
    ("undirected merge matches incoming", "MATCH (a:ZM {id: 2}), (b:ZM {id: 1}) MERGE (b)-[r:ZKN]-(a) RETURN r.name AS n, startNode(r).id AS s"),
    ("undirected merge matches both ways", "MATCH (b:ZM {id: 1}), (c:ZM {id: 3}) MERGE (b)-[r:ZKN]-(c) RETURN r.name AS n ORDER BY n"),
    ("undirected merge with a map", "MATCH (b:ZM {id: 1}), (c:ZM {id: 3}) MERGE (c)-[r:ZKN {name: 'bc'}]-(b) RETURN startNode(r).id AS s"),
    ("undirected merge creates left to right", "MATCH (a:ZM {id: 2}), (c:ZM {id: 3}) MERGE (c)-[r:ZKX]-(a) ON CREATE SET r.made = true RETURN startNode(r).id AS s, endNode(r).id AS e, r.made AS m"),
    ("undirected merge then matches", "MATCH (a:ZM {id: 2}), (c:ZM {id: 3}) MERGE (a)-[r:ZKX]-(c) ON MATCH SET r.seen = true RETURN startNode(r).id AS s, r.seen AS seen"),
    ("undirected merge per row, once", "UNWIND [1, 2, 3] AS i MATCH (a:ZM {id: 2}), (b:ZM {id: 1}) MERGE (b)-[r:ZKY]-(a) RETURN count(r) AS c"),
    ("undirected merge made once", "MATCH ()-[r:ZKY]->() RETURN count(r) AS c, startNode(r).id AS s"),
    ("undirected merge self-loop", "MATCH (a:ZM {id: 2}) MERGE (a)-[r:ZKS]-(a) RETURN count(r) AS c"),
    ("undirected merge self-loop again", "MATCH (a:ZM {id: 2}) MERGE (a)-[r:ZKS]-(a) RETURN count(r) AS c"),
    ("merge binds a lone node path", "MERGE p = (x:ZM {id: 9}) RETURN length(p) AS l, [n IN nodes(p) | n.id] AS ns"),
    ("merge binds a path", "MATCH (a:ZM {id: 2}), (x:ZM {id: 9}) MERGE p = (a)-[:ZKP]->(x) RETURN length(p) AS l, [n IN nodes(p) | n.id] AS ns, [r IN relationships(p) | type(r)] AS ts"),
    ("merge binds an undirected path", "MATCH (a:ZM {id: 2}), (x:ZM {id: 9}) MERGE p = (x)-[:ZKP]-(a) RETURN [n IN nodes(p) | n.id] AS ns"),
    ("relationship list as a pattern", "MATCH (a:ZM {id: 2})-[r1:ZKN]->(b)<-[r2:ZKN]-(c:ZM {id: 3}) WITH [r1] AS rs, a AS first, b AS second MATCH (first)-[rs*]->(second) RETURN first.id AS f, second.id AS s"),
    ("relationship list, unbound ends", "MATCH (:ZM {id: 1})-[r1:ZKN]->(:ZM {id: 3})-[r2:ZKN]->(:ZM {id: 1}) WITH [r1, r2] AS rs MATCH (x)-[rs*]->(y) RETURN x.id AS x, y.id AS y"),
    ("relationship list, wrong direction", "MATCH (a:ZM {id: 2})-[r1:ZKN]->(b) WITH [r1] AS rs, a AS second, b AS first MATCH (first)-[rs*]->(second) RETURN count(*) AS c"),
    ("row value in a predicate map", "MATCH (x:ZM) WITH x, 'ab' AS v WHERE (x)-[:ZKN {name: v}]->() RETURN x.id AS id"),
    ("row value in a varlen predicate map", "MATCH (x:ZM) WITH x, 'bc' AS v WHERE (x)-[:ZKN*1..2 {name: v}]->() RETURN x.id AS id"),
    ("pattern in a comprehension value", "MATCH (x:ZM {id: 2}) RETURN [y IN [x] | size([(y)-->(z:ZM) | z.id])] AS l"),
    ("predicate in a comprehension value", "MATCH (x:ZM) RETURN x.id AS id, [y IN [x] | exists((y)-[:ZKN]->())] AS l ORDER BY id"),
    # Round 38: counts from degree counters, degree groups, id-ordered late
    # materialisation, the relationship index seed.
    ("count over a labelled source", "MATCH (u:ZM)-[:ZKN]->(v) RETURN count(*) AS c"),
    ("count over every source", "MATCH ()-[:ZKN]->() RETURN count(*) AS c"),
    ("degree groups", "MATCH (u:ZM)-[:ZKN]->() RETURN u.id AS id, count(*) AS d ORDER BY d DESC, id"),
    ("in-degree groups", "MATCH (u:ZM)<-[:ZKN]-() RETURN u.id AS id, count(*) AS d ORDER BY d DESC, id"),
    ("degree groups by a property", "MATCH (u:ZQ)-[:ZK]->() RETURN u.k % 2 AS p, count(*) AS d ORDER BY p"),
    ("id-ordered top", "MATCH (u:ZM) WITH u ORDER BY u.id LIMIT 2 RETURN collect(u.id) AS ids"),
    ("id-ordered top, descending, skip", "MATCH (u:ZM) WITH u ORDER BY u.id DESC SKIP 1 LIMIT 2 RETURN collect(u.id) AS ids"),
    ("relationship index seed", "MATCH (u:ZM)-[r:ZKN]->(v) WHERE r.name = 'bc' AND v.id > 2 RETURN u.id AS u, v.id AS v"),
    # Round 42: toUpper equality without strings made; a type error on the
    # side of AND / OR the other side already decides.
    ("toUpper equality setup", "CREATE (:ZW {s: 'straße', k: 1}), (:ZW {s: 'ﬁne', k: 2}), (:ZW {s: 42, k: 3}), (:ZW {k: 4}), (:ZW {s: 'Rome', k: 5})"),
    ("toUpper equality", "MATCH (w:ZW) WHERE toUpper(w.s) = 'STRASSE' OR toUpper(w.s) = 'FINE' RETURN w.k AS k"),
    ("toUpper equality, literal first", "MATCH (w:ZW) WHERE 'ROME' = toUpper(w.s) RETURN w.k AS k"),
    ("toUpper inequality", "MATCH (w:ZW) WHERE w.k <> 3 AND toUpper(w.s) <> 'ROME' RETURN w.k AS k"),
    ("type error a false conjunct decides", "MATCH (w:ZW) WHERE toUpper(w.s) <> 'ROME' AND w.k <> 3 RETURN w.k AS k"),
    ("type error a true disjunct decides", "MATCH (w:ZW) WHERE toUpper(w.s) = 'X' OR w.k = 3 RETURN w.k AS k"),
    # Literals and predicates the TCK checks.
    ("float with no digit before the point", "RETURN .1e-5 AS a, -.1E-5 AS b, [.1e-5] AS c"),
    ("IN with a list on the left", "RETURN [1] IN [1, 2] AS a, [] IN [1, []] AS b, [[]] IN [1, [[]]] AS c, [1] IN [null] AS d"),
    ("string predicates on non-strings", "WITH [1, 3.14, true, [], {}, null] AS ops UNWIND ops AS a UNWIND ops AS b WITH a STARTS WITH b AS v RETURN v, count(*) AS c"),
]

# Temporal values, written the same way on both after the graph is loaded:
# the same instant at three offsets (ids 1, 2, 4), and a column mixing dates
# with a datetime (id 3) for cross-type ordering.
TEMPORAL_SETUP = [
    "MATCH (n {id: 1}) SET n.d = date('1990-05-17'), n.t = datetime('2024-03-01T10:00:00+01:00')",
    "MATCH (n {id: 2}) SET n.d = date('2001-01-02'), n.t = datetime('2024-03-01T09:00:00Z')",
    "MATCH (n {id: 3}) SET n.d = datetime('2001-01-01T00:00:00Z')",
    "MATCH (n {id: 4}) SET n.t = datetime('2024-03-01T08:00:00-01:00')",
    "MATCH (n {id: 1}) SET n.flag = true",
    "MATCH (n {id: 2}) SET n.flag = false",
    "MATCH (n {id: 1}) SET n.tags = ['a', 'b'], n.nums = [3, 1, 2]",
    "MATCH (n {id: 2}) SET n.tags = ['c']",
]
QUERIES += [
    ("temporal ORDER BY datetime offsets", "MATCH (n:L) RETURN n.id AS id, n.t AS t ORDER BY n.t, n.id"),
    ("temporal ORDER BY date vs datetime", "MATCH (n:L) RETURN n.id AS id ORDER BY n.d, n.id"),
    ("temporal same instant not equal", "MATCH (a:L), (b:L) WHERE a.id < b.id AND a.t = b.t RETURN a.id AS a, b.id AS b"),
    ("temporal = datetime literal", "MATCH (n:L) WHERE n.t = datetime('2024-03-01T09:00Z') RETURN n.id AS id"),
    ("temporal > datetime literal", "MATCH (n:L) WHERE n.t > datetime('2024-03-01T07:30Z') RETURN n.id AS id"),
    ("temporal >= same instant other offsets", "MATCH (n:L) WHERE n.t >= datetime('2024-03-01T09:00Z') RETURN n.id AS id"),
    ("temporal < same instant other offsets", "MATCH (n:L) WHERE n.t < datetime('2024-03-01T09:00Z') RETURN n.id AS id"),
    ("temporal date range", "MATCH (n:L) WHERE n.d >= date('1990-05-17') AND n.d < date('2001-01-02') RETURN n.id AS id"),
    ("temporal date < date", "MATCH (n:L) WHERE n.d < date('2000-01-01') RETURN n.id AS id"),
    ("temporal date = datetime is false", "MATCH (n:L) WHERE n.d = datetime('2001-01-02T00:00Z') RETURN n.id AS id"),
    ("temporal inline date", "MATCH (n:L {d: date('2001-01-02')}) RETURN n.id AS id"),
    ("temporal fields", "MATCH (n:L {id: 1}) RETURN n.d.year AS y, n.d.month AS m, n.d.day AS d, n.d.dayOfWeek AS w, n.d.ordinalDay AS o, n.d.quarter AS q, n.t.hour AS h, n.t.minute AS mi, n.t.epochMillis AS ms, n.t.epochSeconds AS s, n.t.offset AS off, n.t.offsetSeconds AS offs"),
    ("temporal toString", "MATCH (n:L) WHERE n.t IS NOT NULL RETURN n.id AS id, toString(n.t) AS t, toString(n.d) AS d"),
    ("temporal date(datetime)", "MATCH (n:L {id: 1}) RETURN date(n.t) AS d"),
    ("temporal datetime(date)", "MATCH (n:L {id: 1}) RETURN datetime(n.d) AS t"),
    ("temporal epoch maps", "MATCH (n:L {id: 1}) RETURN datetime({epochMillis: 1709283600123}) AS e, datetime({epochSeconds: 0}) AS z"),
    ("temporal bad date", "MATCH (n:L {id: 1}) RETURN date('2001-02-30') AS d"),
    ("temporal date string forms", "MATCH (n:L {id: 1}) RETURN datetime('2015-07-21T21:40:32.142+0100') AS a, datetime('2015-07-21T21:40') AS b, datetime('2015-07-21') AS c"),
    ("temporal WITH field", "MATCH (n:L) WITH n.id AS id, n.t AS t WHERE t IS NOT NULL RETURN id, t.hour AS h ORDER BY id"),
    ("temporal min/max", "MATCH (n:L) WHERE n.t IS NOT NULL RETURN min(n.t) AS lo, max(n.t) AS hi"),
    ("temporal DISTINCT", "MATCH (n:L) RETURN DISTINCT n.t.epochMillis AS ms"),
]
QUERIES += [
    ("list property read", "MATCH (n:L) WHERE n.tags IS NOT NULL RETURN n.id AS id, n.tags AS t, size(n.tags) AS s ORDER BY id"),
    ("list property IN", "MATCH (n:L) WHERE 'b' IN n.tags RETURN n.id AS id"),
    ("list property index", "MATCH (n:L {id: 1}) RETURN n.tags[0] AS a, n.nums[-1] AS z"),
    ("list property equality", "MATCH (n:L) WHERE n.tags = ['c'] RETURN n.id AS id"),
    ("list property inequality", "MATCH (n:L) WHERE n.tags <> ['c'] RETURN n.id AS id"),
    ("list ordering", "MATCH (n:L {id: 1}) RETURN [1, 2] < [1, 3] AS a, [1, 2] < [1, 2, 0] AS b, [2] > [1, 9] AS c"),
    ("list equality with null", "MATCH (n:L {id: 1}) RETURN [1, null] = [1, 2] AS a, [1, null] = [2, 2] AS b, [1] = [1, 2] AS c"),
    ("ORDER BY list property", "MATCH (n:L) WHERE n.tags IS NOT NULL RETURN n.id AS id ORDER BY n.tags DESC"),
]
QUERIES += [
    ("EXISTS { pattern }", "MATCH (n:L) WHERE EXISTS { (n)-[:T]->() } RETURN n.id AS id"),
    ("EXISTS { MATCH … WHERE }", "MATCH (n:L) WHERE EXISTS { MATCH (n)-[:T]->(m) WHERE m.id > 3 } RETURN n.id AS id"),
    ("NOT EXISTS { }", "MATCH (n:L) WHERE NOT EXISTS { (n)-[:T]->() } RETURN n.id AS id"),
    ("EXISTS { } as a value", "MATCH (n:L) RETURN n.id AS id, EXISTS { (n)-[:T]->(:L {x: 1}) } AS e ORDER BY id"),
    ("label disjunction", "MATCH (n:M|S) RETURN n.id AS id"),
    ("label negation", "MATCH (n:!L) RETURN n.id AS id"),
    ("label expression, anonymous node", "MATCH (:L|P)-[:T|P]->(m) RETURN m.id AS id"),
    ("label expression with WHERE", "MATCH (n:L&!M) WHERE n.x IS NOT NULL RETURN n.id AS id"),
    ("CALL count per row", "MATCH (n:L) CALL (n) { MATCH (n)-[:T]->(m) RETURN count(m) AS c } RETURN n.id AS id, c"),
    ("CALL rows per row", "MATCH (n:L) CALL (n) { MATCH (n)-[:T]->(m) RETURN m } RETURN n.id AS id, m.id AS m"),
    ("OPTIONAL CALL", "MATCH (n:L) OPTIONAL CALL (n) { MATCH (n)-[:T]->(m) RETURN m.id AS m } RETURN n.id AS id, m"),
    ("CALL importing WITH, top 1", "MATCH (n:L) CALL { WITH n MATCH (n)-[:T]->(m) RETURN m.id AS m ORDER BY m DESC LIMIT 1 } RETURN n.id AS id, m"),
    ("CALL uncorrelated", "MATCH (n:M) CALL () { MATCH (x:L) RETURN count(x) AS k } RETURN n.id AS id, k"),
    ("CALL UNION", "MATCH (n {id: 1}) CALL (n) { MATCH (n)-[:T]->(m) RETURN m.id AS v UNION MATCH (n)-[:T]->()-[:T]->(m) RETURN m.id AS v } RETURN v"),
    ("CALL UNION ALL", "MATCH (n {id: 1}) CALL (n) { MATCH (n)-[:T]->(m) RETURN m.id AS v UNION ALL MATCH (n)-[:T]->()-[:T]->(m) RETURN m.id AS v } RETURN v"),
    ("CALL relationship out", "MATCH (n {id: 1}) CALL (n) { MATCH (n)-[r]->(m) RETURN r, m } RETURN type(r) AS t, m.id AS m"),
    ("CALL then MATCH", "MATCH (n {id: 1}) CALL (n) { MATCH (n)-[:T]->(m) RETURN m } MATCH (m)-[:T]->(k) RETURN m.id AS m, k.id AS k"),
    ("CALL then aggregate", "MATCH (n:L) CALL (n) { MATCH (n)-->(m) RETURN m } RETURN count(*) AS c"),
    ("CALL from UNWIND", "UNWIND [1, 2, 3] AS x CALL (x) { RETURN x * 10 AS y } RETURN x, y"),
    ("CALL collect", "MATCH (n:L) CALL (n) { MATCH (n)<-[:T]-(p) RETURN collect(p.id) AS ps } RETURN n.id AS id, ps"),
    ("nested CALL", "MATCH (n:S) CALL () { CALL () { MATCH (x:M) RETURN x } RETURN x.id AS b } RETURN b"),
    ("CALL (*)", "MATCH (n {id: 4}) WITH n, 2 AS k CALL (*) { MATCH (n)-[:T]->(m) RETURN m.id + k AS v } RETURN v"),
    ("CALL shadowing rejected", "MATCH (n:L) CALL (n) { RETURN 1 AS n } RETURN n"),
    ("EXISTS two patterns", "MATCH (n:L) WHERE EXISTS { (n)-[:T]->(m), (m)-[:T]->(k) } RETURN n.id AS id"),
    ("EXISTS with WITH/RETURN", "MATCH (n:L) WHERE EXISTS { MATCH (n)-[:T]->(m) WITH m WHERE m.id > 3 RETURN m } RETURN n.id AS id"),
    ("EXISTS UNION", "MATCH (n) WHERE EXISTS { MATCH (n)-[:C]->() RETURN 1 AS x UNION MATCH (n)-[:S]->() RETURN 1 AS x } RETURN n.id AS id"),
    ("EXISTS label expression", "MATCH (n) WHERE EXISTS { (n)-->(:M|S) } RETURN n.id AS id"),
    ("NOT EXISTS general", "MATCH (n:L) WHERE NOT EXISTS { MATCH (n)-[:T]->(m) WITH m RETURN m } RETURN n.id AS id"),
    ("EXISTS general as a value", "MATCH (n:L) RETURN n.id AS id, EXISTS { MATCH (n)-[:T]->(m) WITH m RETURN m.id AS v } AS e"),
    ("EXISTS imports a WITH value", "MATCH (n:L) WITH n, 3 AS floor WHERE EXISTS { MATCH (n)-[:T]->(m) WHERE m.id > floor RETURN m } RETURN n.id AS id"),
    ("WHERE label disjunction", "MATCH (n) WHERE n:M|S RETURN n.id AS id"),
    ("RETURN label expression", "MATCH (n) RETURN n.id AS id, n:L&!M AS l"),
    ("label expression in comprehension", "MATCH (n {id: 20}) RETURN [x IN [n] WHERE x:M|S | x.id] AS xs"),
    ("COUNT { } value", "MATCH (n:L) RETURN n.id AS id, COUNT { (n)-[:T]->() } AS c"),
    ("COUNT { } in WHERE", "MATCH (n:L) WHERE COUNT { (n)-[:T]->() } > 1 RETURN n.id AS id"),
    ("COUNT { } over UNION", "MATCH (n {id: 1}) RETURN COUNT { MATCH (n)-[:T]->(m) RETURN m UNION MATCH (n)-[:T]->()-[:T]->(m) RETURN m } AS c"),
    ("COLLECT { }", "MATCH (n:L) RETURN n.id AS id, COLLECT { MATCH (n)-[:T]->(m) RETURN m.id ORDER BY m.id } AS ms"),
    ("pattern comprehension", "MATCH (n:L) RETURN n.id AS id, [(n)-[:T]->(m) | m.id] AS ms"),
    ("pattern comprehension WHERE", "MATCH (n {id: 1}) RETURN [(n)-[:T]->(m) WHERE m.id > 2 | m.id] AS ms"),
    ("pattern comprehension size", "MATCH (n:L) RETURN n.id AS id, size([(n)-->() | 1]) AS deg"),
    ("pattern comprehension path", "MATCH (n {id: 1}) RETURN [p = (n)-[:T]->() | length(p)] AS ls"),
    ("pattern comprehension label expression", "MATCH (n:L) RETURN n.id AS id, [(n)-->(m:M|S) | m.id] AS ms"),
    ("pattern predicate label expression", "MATCH (n) WHERE (n)-->(:M|S) RETURN n.id AS id"),
    ("NOT pattern predicate label expression", "MATCH (n:L) WHERE NOT (n)-[:T]->(:L&!M) RETURN n.id AS id"),
]
QUERIES += [
    ("WHERE n:L", "MATCH (n) WHERE n:L RETURN n.id AS id"),
    ("WHERE n:M OR n:S", "MATCH (n) WHERE n:M OR n:S RETURN n.id AS id"),
    ("WHERE NOT n:L", "MATCH (n) WHERE NOT n:L RETURN n.id AS id"),
    ("RETURN n:L, n:M", "MATCH (n {id: 1}) RETURN n:L AS l, n:M AS m"),
    ("RETURN * ", "MATCH (a {id: 1})-[:T]->(b) RETURN * ORDER BY b.id"),
    ("WITH * then RETURN", "MATCH (a {id: 1})-[:T]->(b) WITH * RETURN a.id AS a, b.id AS b ORDER BY b"),
    ("varlen named path nodes", "MATCH p = (a {id: 1})-[:T*1..3]->(b) RETURN [n IN nodes(p) | n.id] AS ns ORDER BY ns"),
    ("varlen named path inbound", "MATCH p = (a {id: 5})<-[:T*2..2]-(b) RETURN [n IN nodes(p) | n.id] AS ns ORDER BY ns"),
    ("varlen named path undirected", "MATCH p = (a {id: 20})-[:C*2..2]-(b) RETURN [n IN nodes(p) | n.id] AS ns, length(p) AS l ORDER BY ns"),
    ("varlen named path mixed segments", "MATCH p = (a {id: 1})-[:T]->(m)-[:T*1..2]->(b) RETURN [n IN nodes(p) | n.id] AS ns, [r IN relationships(p) | type(r)] AS ts ORDER BY ns"),
]
QUERIES += [
    ("list of expressions", "MATCH (n:L) RETURN n.id AS id, [n.name, n.x] AS l ORDER BY id"),
    ("map of expressions", "MATCH (n:L) RETURN n.id AS id, {name: n.name, x: n.x} AS m ORDER BY id"),
    ("IN list of nodes", "MATCH (a {id: 1}), (b {id: 2}) MATCH (n:L) WHERE n IN [a, b] RETURN n.id AS id"),
    ("IN collected values", "MATCH (n:L) WHERE n.x > 0 WITH collect(n.x) AS xs MATCH (m:L) WHERE m.x IN xs RETURN m.id AS id"),
    ("IN list with null", "MATCH (n:L) WHERE n.x IN [1, null] RETURN n.id AS id"),
    ("NOT IN list with null", "MATCH (n:L) WHERE NOT n.x IN [1, null] RETURN n.id AS id"),
    ("NOT IN collected nodes", "MATCH (a {id: 1})-[:T]->(b) WITH collect(b) AS bs MATCH (n:L) WHERE NOT n IN bs RETURN n.id AS id"),
    ("UNWIND collected nodes then MATCH", "MATCH (a {id: 1})-[:T]->(b) WITH collect(b) AS bs UNWIND bs AS b2 MATCH (b2)-[:T]->(c) RETURN b2.id AS b, c.id AS c"),
    ("UNWIND after MATCH", "MATCH (n:L) WHERE n.x IS NOT NULL UNWIND [n.id, n.name] AS v RETURN v"),
    ("UNWIND empty and null", "MATCH (n {id: 1}) UNWIND [] AS v RETURN count(*) AS c"),
    ("head(collect(map)) in WITH", "MATCH (n:L) WITH n ORDER BY n.id WITH head(collect({id: n.id, name: n.name})) AS f RETURN f.name AS name, f.id AS id"),
    ("collect CASE with null", "MATCH (a:L) OPTIONAL MATCH (a)-[:T]->(b) WITH a, collect(CASE WHEN b IS NULL THEN null ELSE [b.id, b.name] END) AS l RETURN a.id AS id, size(l) AS s ORDER BY id"),
    ("pattern property from a variable", "MATCH (a {id: 1})-[:T]->(b) WITH b.id AS bid MATCH (n:L {id: bid}) RETURN n.name AS name"),
    ("OPTIONAL pattern property expression", "MATCH (a:L) WITH a, a.id + 1 AS next OPTIONAL MATCH (a)-[:T]->(b {id: next}) RETURN a.id AS a, b.id AS b ORDER BY a"),
    ("pattern as a value", "MATCH (a:L), (b:L) WHERE a.id < b.id RETURN a.id AS a, b.id AS b, (a)-[:T]->(b) AS linked"),
    ("NOT pattern as a value", "MATCH (a:L {id: 1}), (b:L) RETURN b.id AS b, NOT (a)-[:T]-(b) AS isNew"),
    ("exists(pattern) as a value", "MATCH (a:L) RETURN a.id AS a, exists((a)-[:T]->()) AS out"),
    ("pattern in CASE", "MATCH (a:L) RETURN a.id AS a, CASE WHEN (a)<-[:T]-() THEN 'target' ELSE 'not' END AS role"),
    ("count of pattern CASE", "MATCH (a:L), (b:L) RETURN count(CASE WHEN (a)-[:T]->(b) THEN 1 END) AS links"),
    ("list comprehension", "MATCH (n:L) WHERE n.x IS NOT NULL RETURN n.id AS id, [v IN [1, 2, 3] WHERE v > 1 | v * 10] AS l ORDER BY id"),
    ("comprehension with pattern", "MATCH (b:L) WITH collect(b) AS bs MATCH (a:L) RETURN a.id AS a, size([b IN bs WHERE (a)-[:T]->(b)]) AS out ORDER BY a"),
    ("comprehension pattern with map", "MATCH (b:L) WITH collect(b) AS bs MATCH (a:L {id: 1}) RETURN [b IN bs WHERE NOT (a)-[:T]->(b) | b.name] AS rest"),
    ("ORDER BY expression over alias", "MATCH (n:L) RETURN n.id AS i, n.name AS name ORDER BY toInteger(i) DESC"),
    ("aggregate ORDER BY expression over alias", "MATCH (a:L)-[:T]->(b) RETURN a.id AS i, count(b) AS n ORDER BY n DESC, toInteger(i) ASC"),
    ("boolean property as WHERE", "MATCH (n:L) WHERE n.flag RETURN n.id AS id"),
    ("NOT boolean property", "MATCH (n:L) WHERE NOT n.flag RETURN n.id AS id"),
    ("boolean property in CASE", "MATCH (n:L) RETURN n.id AS id, CASE WHEN n.flag THEN 'y' ELSE 'n' END AS f ORDER BY id"),
    ("boolean property AND comparison", "MATCH (n:L) WHERE n.flag AND n.x = 1 RETURN n.id AS id"),
    ("size of collected in WITH", "MATCH (a:L) OPTIONAL MATCH (a)-[:T]->(b) WITH a, size(collect(b)) AS n RETURN a.id AS id, n ORDER BY id"),
]
# Parameters travel as Bolt Date and DateTime structures.
PARAMETER_QUERIES = [
    ("temporal datetime parameter", "MATCH (n:L) WHERE n.t = $t RETURN n.id AS id",
     {"t": dt.datetime(2024, 3, 1, 10, tzinfo=dt.timezone(dt.timedelta(hours=1)))}),
    ("temporal date parameter", "MATCH (n:L) WHERE n.d = $d RETURN n.id AS id",
     {"d": dt.date(1990, 5, 17)}),
    ("temporal parameter round trip", "MATCH (n:L {id: 1}) RETURN $d AS d, $t AS t",
     {"d": dt.date(1969, 12, 31), "t": dt.datetime(1969, 12, 31, 23, 59, 59, 999000, tzinfo=dt.timezone(dt.timedelta(hours=-5)))}),
]

# Queries whose answers may differ from Neo4j's by design (none since
# variable-length patterns return one row per trail, as Neo4j does).
ACCEPTED: set[str] = set()


def norm(value):
    if isinstance(value, float) and value != value:  # NaN: compare as a value
        return ("num", "nan")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # 12 significant digits: Neo4j's running average and an exact
        # sum/count differ in the last bit, which is not a divergence.
        return ("num", float(f"{float(value):.12g}"))
    if isinstance(value, list):
        return ("list", tuple(sorted(map(repr, map(norm, value)))))
    if isinstance(value, dict):
        return ("map", tuple(sorted((k, norm(v)) for k, v in value.items())))
    if isinstance(value, Node):  # element ids differ by design; compare content
        return ("node", tuple(sorted(value.labels)), tuple(sorted((k, norm(v)) for k, v in value.items())))
    if isinstance(value, Relationship):
        return ("relationship", value.type, tuple(sorted((k, norm(v)) for k, v in value.items())))
    return (type(value).__name__, value)


def run(target, query, parameters=None):
    uri, auth, database = target
    with GraphDatabase.driver(uri, auth=auth) as driver, driver.session(database=database) as session:
        result = session.run(query, parameters or {})
        return [tuple(record.values()) for record in result]


def cypher_map(properties):
    return "{" + ", ".join(
        f"{key}: {repr(value) if isinstance(value, str) else json.dumps(value)}"
        for key, value in properties.items()
    ) + "}"


def load_graph():
    uri, auth, database = NEO
    with GraphDatabase.driver(uri, auth=auth) as driver, driver.session(database=database) as session:
        session.run("MATCH (n) DETACH DELETE n").consume()
        for vertex, (label, properties) in NODES.items():
            session.run(f"MERGE (n:{label} {{id: $id}}) SET n += $properties",
                        id=vertex, properties=properties).consume()
        for src, edge_type, dst in EDGES:
            session.run(f"MATCH (a {{id: $s}}), (b {{id: $d}}) CREATE (a)-[:{edge_type}]->(b)",
                        s=src, d=dst).consume()
    # The same statements on HydraDB: `id` is a property there as in Neo4j, so
    # `CREATE (a {id: 2})` makes a new node rather than naming node 2.
    uri, auth, database = HYDRA
    with GraphDatabase.driver(uri, auth=auth) as driver, driver.session(database=database) as session:
        for vertex, (label, properties) in NODES.items():
            session.run(f"MERGE (n:{label} {{id: $id}}) SET n += $properties",
                        id=vertex, properties=properties).consume()
        for src, edge_type, dst in EDGES:
            session.run(f"MATCH (a {{id: $s}}), (b {{id: $d}}) CREATE (a)-[:{edge_type}]->(b)",
                        s=src, d=dst).consume()
    for target in (NEO, HYDRA):
        for query in TEMPORAL_SETUP:
            run(target, query)


def main():
    load_graph()
    failures = 0
    cases = [(name, query, None) for name, query in QUERIES] + PARAMETER_QUERIES
    for name, query, parameters in cases:
        outer = query
        while re.search(r"\{[^{}]*\}", outer):  # not a subquery's own ORDER BY
            outer = re.sub(r"\{[^{}]*\}", "", outer)
        ordered = "ORDER BY" in outer
        try:
            expected = run(NEO, query, parameters)
        except Exception as err:  # noqa: BLE001 - Neo4j refusing is an answer too
            expected = err
        try:
            got = run(HYDRA, query, parameters)
        except Exception as err:  # noqa: BLE001 - every failure mode is a result
            if isinstance(expected, Exception):
                print(f"same      {name} (both reject)")
                continue
            failures += 1
            print(f"REJECTED  {name}\n    {query}\n    hydradb: {str(err).splitlines()[0][:200]}")
            continue
        if isinstance(expected, Exception):
            failures += 1
            print(f"DIFFERENT {name}\n    {query}\n    neo4j rejects: {str(expected).splitlines()[0][:200]}\n    hydradb: {got}")
            continue
        left = [tuple(map(norm, row)) for row in expected]
        right = [tuple(map(norm, row)) for row in got]
        if not ordered:
            left, right = sorted(left, key=repr), sorted(right, key=repr)
        if left == right:
            print(f"same      {name}")
        elif name in ACCEPTED:
            print(f"accepted  {name} (documented semantics)")
        else:
            failures += 1
            print(f"DIFFERENT {name}\n    {query}\n    neo4j:   {expected}\n    hydradb: {got}")

    # EXPLAIN promises no changes; it used to delete.
    count_p = "MATCH (a {id: 10})-[:P]->(b) RETURN count(*) AS c"
    before = run(HYDRA, count_p)
    try:
        run(HYDRA, "EXPLAIN MATCH (n {id: 11}) DETACH DELETE n")
    except Exception:  # noqa: BLE001 - refusing is fine; executing is not
        pass
    after = run(HYDRA, count_p)
    if after != before:
        failures += 1
        print(f"DIFFERENT EXPLAIN executed a write: :P relationships {before} -> {after}")
    else:
        print("same      EXPLAIN leaves data unchanged")

    print(f"\n{len(cases) + 1 - failures}/{len(cases) + 1} agree with Neo4j "
          f"({len(ACCEPTED)} documented divergences accepted)")
    sys.exit(1 if failures else 0)


main()
