#!/usr/bin/env python3
"""Run the openCypher TCK against a graph-node over Bolt and classify every scenario.

usage: opencypher_tck.py <bolt uri> <token> <openCypher/tck dir> [feature-path-filter]

Each scenario runs in its own empty tenant scope (Bolt database
``default.scope1.<base64 tck<N>>._``), so no fixture server is needed. Supported steps:
empty / any / named graphs, ``having executed`` setup, parameters, Scenario
Outline examples, result tables (any order or in order) and expected errors.
Side effects are checked against the summary counters of the query they follow.
The TCK counts graph differences, Neo4j's counters (which HydraDB reports)
operations, and they agree on nodes and relationships created and deleted, and
on properties when the table removes none (`+properties` against
`properties-set`; an overwrite is one property set but -1 and +1 in the graph). Labels are not compared: the TCK counts distinct label names
gained or lost by the graph, the counters labels set on nodes.

Outcomes:
  pass               result (or expected error) matches
  wrong              the query ran but returned a different result
  refused            HydraDB rejected a query the TCK expects to succeed
  setup_refused      a setup query was rejected, so the scenario could not run
  error_not_raised   the TCK expects an error and the query succeeded
  unsupported_step   a step this runner cannot express (procedures, ...)
"""
import base64
from datetime import timedelta
import collections
import json
import math
import pathlib
import re
import sys

from neo4j import GraphDatabase
from neo4j.graph import Node, Path, Relationship
from neo4j.time import Date, DateTime, Duration, Time


class ExactTime:
    """A zoned time with its offset to the second (see exact_time_zones)."""
    def __init__(self, local, offset):
        self.local, self.offset = local, offset


class ExactDateTime:
    """A zoned datetime: local wall time, offset to the second, zone name."""
    def __init__(self, local, offset, name):
        self.local, self.offset, self.name = local, offset, name


def exact_time_zones():
    """The Python driver's zoned Time and DateTime hold offsets to the minute
    (pytz, and its own types refuse anything finer): `+02:05:59` came back
    `+02:05`, a datetime's local time moved by the dropped seconds, and 1818
    Stockholm's `+00:53:28` was `+00:53`. Neo4j's answers lose them the same
    way, so the server is right and the TCK wants the exact ones (Temporal1
    [13], Temporal2 [6]). Zoned values hydrate to ExactTime/ExactDateTime
    instead, with zoneinfo for named zones; patched before any driver exists."""
    import datetime as dt
    import zoneinfo
    from neo4j._codec.hydration.v1 import temporal as v1
    from neo4j._codec.hydration.v2 import temporal as v2

    local_time, local_datetime_v2 = v1.hydrate_time, v2.hydrate_datetime

    def hydrate_time(nanoseconds, tz=None):
        return local_time(nanoseconds) if tz is None else ExactTime(local_time(nanoseconds), tz)

    def hydrate_datetime(seconds, nanoseconds, tz=None):
        if tz is None:
            return local_datetime_v2(seconds, nanoseconds)
        if isinstance(tz, int):
            offset, name = tz, None
        else:
            instant = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=seconds)
            offset = int(instant.astimezone(zoneinfo.ZoneInfo(tz)).utcoffset().total_seconds())
            name = tz
        return ExactDateTime(local_datetime_v2(seconds + offset, nanoseconds), offset, name)

    v1.hydrate_time = hydrate_time
    v2.hydrate_datetime = hydrate_datetime
    probe = hydrate_datetime(-4766812767, 0, "Europe/Stockholm")
    assert probe.offset == 3208, probe.offset


try:
    exact_time_zones()
except Exception as err:  # noqa: BLE001
    print(f"warning: driver time zones stay minute-precise: {err!r}", file=sys.stderr)

URI, TOKEN, ROOT = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
FILTER = sys.argv[4] if len(sys.argv) > 4 else ""
AUTH = ("neo4j", TOKEN)


# ---------------------------------------------------------------- feature parsing

def scenarios(path):
    """(name, background steps, steps, examples) for every scenario in a file."""
    lines = path.read_text().splitlines()
    i, background, out = 0, [], []

    def read_steps(i):
        steps = []
        while i < len(lines):
            line = lines[i].strip()
            if re.match(r"^(Scenario|Scenario Outline|Examples|Feature|Background)\b", line) or line.startswith("@"):
                break
            m = re.match(r"^(Given|And|When|Then|But)\s+(.*)$", line)
            if m:
                text, i = m.group(2), i + 1
                doc, table = None, None
                if i < len(lines) and lines[i].strip().startswith('"""'):
                    indent = len(lines[i]) - len(lines[i].lstrip())
                    i += 1
                    body = []
                    while not lines[i].strip().startswith('"""'):
                        body.append(lines[i][indent:] if len(lines[i]) >= indent else lines[i].strip())
                        i += 1
                    doc, i = "\n".join(body), i + 1
                elif i < len(lines) and lines[i].strip().startswith("|"):
                    table = []
                    while i < len(lines) and lines[i].strip().startswith("|"):
                        table.append(split_row(lines[i].strip()))
                        i += 1
                steps.append((text, doc, table))
                continue
            i += 1
        return steps, i

    name = None
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("Background:"):
            background, i = read_steps(i + 1)
            continue
        m = re.match(r"^(Scenario|Scenario Outline):\s*(.*)$", line)
        if m:
            name = m.group(2)
            steps, i = read_steps(i + 1)
            examples = []
            # A Gherkin comment (`#| = |`, Precedence1 [19]) is skipped, not
            # the end of the table.
            while i < len(lines) and (lines[i].strip().startswith(("Examples", "@", "#")) or not lines[i].strip()):
                if lines[i].strip().startswith("Examples"):
                    i += 1
                    rows = []
                    while i < len(lines) and (lines[i].strip().startswith(("|", "#")) or not lines[i].strip()):
                        if lines[i].strip().startswith("|"):
                            rows.append(split_row(lines[i].strip()))
                        i += 1
                    if rows:
                        examples.extend(dict(zip(rows[0], row)) for row in rows[1:])
                    continue
                i += 1
            for n, example in enumerate(examples or [None]):
                label = name if example is None else f"{name} [{n + 1}]"
                out.append((label, background, substitute(steps, example)))
            continue
        i += 1
    return out


def float_text(v):
    """A float as the TCK compares it: by value, so -0.0 is 0.0 (Literals5 [9])."""
    return repr(0.0 if v == 0 else v)


def split_row(line):
    r"""A table row's cells, with Gherkin's cell escapes undone: \| is | and
    \\ is \; any other backslash pair (\n, \') is kept for the value parser.
    Literals6 [5]: backslashes are escaped for the table, then for Cypher."""
    cells, cur, quote, escape = [], "", None, False
    for ch in line.strip()[1:-1] if line.strip().endswith("|") else line.strip()[1:]:
        if escape:
            cur += ch if ch in "|\\" else "\\" + ch; escape = False; continue
        if ch == "\\":
            escape = True; continue
        if quote:
            cur += ch
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch; cur += ch; continue
        if ch == "|":
            cells.append(cur.strip()); cur = ""; continue
        cur += ch
    cells.append(cur.strip())
    return cells


def substitute(steps, example):
    if not example:
        return steps
    def sub(text):
        if text is None:
            return None
        for key, value in example.items():
            text = text.replace(f"<{key}>", value)
        return text
    return [(sub(t), sub(d), [[sub(c) for c in row] for row in tb] if tb else None) for t, d, tb in steps]


# ---------------------------------------------------------------- TCK value syntax

class Parser:
    def __init__(self, text):
        self.s, self.i = text, 0

    def ws(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def peek(self, k=1):
        self.ws()
        return self.s[self.i:self.i + k]

    def eat(self, tok):
        self.ws()
        if not self.s.startswith(tok, self.i):
            raise ValueError(f"expected {tok!r} at {self.i} in {self.s!r}")
        self.i += len(tok)

    def value(self):
        c = self.peek()
        if c == "[":
            return self.list_or_rel()
        if c == "{":
            return ("map", self.map())
        if c == "(":
            return self.node()
        if c == "<":
            return self.path()
        if c in "'\"":
            return self.string()
        word = re.match(r"-?(?:\d+\.\d*(?:[eE][-+]?\d+)?|\d*\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|0x[0-9a-fA-F]+|0o[0-7]+|\d+|NaN|-?Inf(?:inity)?|null|true|false)", self.s[self.i:])
        if not word:
            raise ValueError(f"bad literal at {self.i} in {self.s!r}")
        self.i += len(word.group(0)); w = word.group(0)
        if w == "null":
            return None
        if w in ("true", "false"):
            return w == "true"
        if w == "NaN":
            return ("float", "nan")
        if "Inf" in w:
            return ("float", "-inf" if w.startswith("-") else "inf")
        if w.lower().startswith(("0x", "-0x")):
            return int(w, 16)
        if w.lower().startswith(("0o", "-0o")):
            return int(w.replace("0o", ""), 8)
        if re.search(r"[.eE]", w):
            return ("float", float_text(float(w)))
        return int(w)

    def string(self):
        q = self.s[self.i]; self.i += 1; out = ""
        while self.s[self.i] != q:
            if self.s[self.i] == "\\":
                self.i += 1
                out += {"n": "\n", "t": "\t", "\\": "\\", "'": "'", '"': '"'}.get(self.s[self.i], self.s[self.i])
            else:
                out += self.s[self.i]
            self.i += 1
        self.i += 1
        return out

    def map(self):
        self.eat("{"); out = {}
        while self.peek() != "}":
            key = re.match(r"\s*`?([A-Za-z_][A-Za-z0-9_]*)`?\s*:", self.s[self.i:])
            self.i += len(key.group(0))
            out[key.group(1)] = self.value()
            if self.peek() == ",":
                self.eat(",")
        self.eat("}")
        return tuple(sorted(out.items()))

    def labels(self):
        labels = []
        while self.peek() == ":":
            self.eat(":")
            m = re.match(r"\s*`?([A-Za-z_][A-Za-z0-9_]*)`?", self.s[self.i:]); self.i += len(m.group(0))
            labels.append(m.group(1))
        return labels

    def node(self):
        self.eat("("); labels = self.labels()
        props = self.map() if self.peek() == "{" else ()
        self.eat(")")
        return ("node", tuple(sorted(labels)), props)

    def list_or_rel(self):
        self.eat("[")
        if self.peek() == ":":
            rtype = self.labels()[0]
            props = self.map() if self.peek() == "{" else ()
            self.eat("]")
            return ("rel", rtype, props)
        items = []
        while self.peek() != "]":
            items.append(self.value())
            if self.peek() == ",":
                self.eat(",")
        self.eat("]")
        return ("list", tuple(items))

    def path(self):
        self.eat("<"); parts = [self.node()]
        while self.peek() != ">":
            left = self.peek() == "<"
            self.eat("<-" if left else "-")
            rel = self.list_or_rel()
            self.eat("-" if left else "->")
            parts.append(("dir", "in" if left else "out"))
            parts.append(rel)
            parts.append(self.node())
        self.eat(">")
        return ("path", tuple(parts))


def parse_value(text):
    p = Parser(text)
    v = p.value(); p.ws()
    if p.i != len(p.s):
        raise ValueError(f"trailing text in {text!r}")
    return v


def cypher_time(h, m, s, ns):
    """Java's LocalTime.toString: seconds and a 3/6/9-digit fraction only when nonzero."""
    out = f"{h:02}:{m:02}"
    if s or ns:
        out += f":{s:02}"
        if ns % 1_000_000 == 0 and ns:
            out += f".{ns // 1_000_000:03}"
        elif ns % 1_000 == 0 and ns:
            out += f".{ns // 1_000:06}"
        elif ns:
            out += f".{ns:09}"
    return out


def cypher_offset(delta):
    total = int(delta.total_seconds())
    if total == 0:
        return "Z"
    sign, total = ("-", -total) if total < 0 else ("+", total)
    out = f"{sign}{total // 3600:02}:{total % 3600 // 60:02}"
    return out + (f":{total % 60:02}" if total % 60 else "")


def cypher_date(y, m, d):
    year = f"+{y}" if y > 9999 else (f"-{-y:04}" if y < 0 else f"{y:04}")
    return f"{year}-{m:02}-{d:02}"


def cypher_duration(v):
    """Neo4j's DurationValue.prettyPrint."""
    months, days = v.months, v.days
    total = v.seconds * 1_000_000_000 + v.nanoseconds
    sec, ns = divmod(total, 1_000_000_000)
    out = "P"
    for value, unit in ((int(months / 12), "Y"), (months - int(months / 12) * 12, "M"), (days, "D")):
        if value:
            out += f"{value}{unit}"
    if sec or ns:
        negative = sec < 0
        if negative and ns:
            sec += 1
            ns -= 1_000_000_000
        out += "T"
        hours = int(sec / 3600)
        rest = sec - hours * 3600
        minutes = int(rest / 60)
        rest -= minutes * 60
        if hours:
            out += f"{hours}H"
        if minutes:
            out += f"{minutes}M"
        if rest or ns:
            if rest == 0 and negative:
                out += "-"
            out += str(rest)
            if ns:
                out += "." + f"{abs(ns):09}".rstrip("0")
            out += "S"
    return out if len(out) > 1 else "PT0S"


def temporal_string(v):
    """A driver temporal value as Neo4j prints it, the form the TCK expects."""
    if isinstance(v, ExactTime):
        t = v.local
        return cypher_time(t.hour, t.minute, t.second, t.nanosecond) + cypher_offset(timedelta(seconds=v.offset))
    if isinstance(v, ExactDateTime):
        t = v.local
        out = cypher_date(t.year, t.month, t.day) + "T" + cypher_time(t.hour, t.minute, t.second, t.nanosecond)
        out += cypher_offset(timedelta(seconds=v.offset))
        return out + (f"[{v.name}]" if v.name and v.name != "UTC" else "")
    if isinstance(v, Duration):
        return cypher_duration(v)
    if isinstance(v, DateTime):
        out = cypher_date(v.year, v.month, v.day) + "T" + cypher_time(v.hour, v.minute, v.second, v.nanosecond)
        if v.tzinfo is not None:
            out += cypher_offset(v.utcoffset())
            # The driver gives a zero offset pytz.utc, named "UTC": not a zone.
            name = getattr(v.tzinfo, "zone", None) or getattr(v.tzinfo, "key", None)
            if name and name != "UTC":
                out += f"[{name}]"
        return out
    if isinstance(v, Date):
        return cypher_date(v.year, v.month, v.day)
    if isinstance(v, Time):
        out = cypher_time(v.hour, v.minute, v.second, v.nanosecond)
        if v.tzinfo is not None:
            out += cypher_offset(v.utcoffset())
        return out
    return None


def norm(v):
    """A driver value in the parser's shape."""
    if isinstance(v, (Date, DateTime, Duration, Time, ExactTime, ExactDateTime)):
        return temporal_string(v)
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return ("float", "nan" if math.isnan(v) else float_text(v))
    if isinstance(v, str):
        return v
    if isinstance(v, Node):
        return ("node", tuple(sorted(v.labels)), tuple(sorted((k, norm(x)) for k, x in v.items())))
    if isinstance(v, Relationship):
        return ("rel", v.type, tuple(sorted((k, norm(x)) for k, x in v.items())))
    if isinstance(v, Path):
        parts = [norm(v.nodes[0])]
        for rel, nxt in zip(v.relationships, v.nodes[1:]):
            parts += [("dir", "out" if rel.start_node.element_id != nxt.element_id else "in"), norm(rel), norm(nxt)]
        return ("path", tuple(parts))
    if isinstance(v, (list, tuple)):
        return ("list", tuple(norm(x) for x in v))
    if isinstance(v, dict):
        return ("map", tuple(sorted((k, norm(x)) for k, x in v.items())))
    return ("other", str(v))


def unordered_lists(v):
    if isinstance(v, tuple) and v and v[0] == "list":
        return ("list", tuple(sorted((unordered_lists(x) for x in v[1]), key=repr)))
    if isinstance(v, tuple) and v and v[0] == "map":
        return ("map", tuple((k, unordered_lists(x)) for k, x in v[1]))
    return v


# ---------------------------------------------------------------- running

def named_graph(name):
    path = ROOT / "graphs" / name / f"{name}.cypher"
    return path.read_text() if path.exists() else None


def parameters(table):
    return {row[0]: plain(parse_value(row[1])) for row in table}


def plain(v):
    """A parsed literal as a driver parameter."""
    if isinstance(v, tuple):
        if v[0] == "float":
            return float(v[1])
        if v[0] == "list":
            return [plain(x) for x in v[1]]
        if v[0] == "map":
            return {k: plain(x) for k, x in v[1]}
    return v


def side_effects_differ(expected, counters):
    """How the counters differ from a side-effects table, on the fields where the
    TCK's graph differences and Neo4j's counters mean the same."""
    want = {
        "nodes_created": expected.get("+nodes", 0),
        "nodes_deleted": expected.get("-nodes", 0),
        "relationships_created": expected.get("+relationships", 0),
        "relationships_deleted": expected.get("-relationships", 0),
    }
    # An overwrite is one property set but a -1 and a +1 in the graph, and a
    # delete takes properties with it: only pure additions compare.
    if not any(expected.get(key) for key in ("-nodes", "-relationships", "-properties")):
        want["properties_set"] = expected.get("+properties", 0)
    got = {field: getattr(counters, field) for field in want}
    diff = {f: (got[f], want[f]) for f in want if got[f] != want[f]}
    return f"got/expected {diff}"[:300] if diff else ""


def graph_ids(session):
    """Node and relationship ids, and every (entity, key, value) property, for
    the TCK's side effects as graph differences (`StateCounters`); None if the
    graph cannot be read."""
    try:
        nodes, rels, props = set(), set(), set()
        for r in session.run("MATCH (n) RETURN id(n) AS i, properties(n) AS p"):
            nodes.add(r["i"])
            props.update(("n", r["i"], k, repr(v)) for k, v in r["p"].items())
        for r in session.run("MATCH ()-[x]->() RETURN id(x) AS i, properties(x) AS p"):
            rels.add(r["i"])
            props.update(("r", r["i"], k, repr(v)) for k, v in r["p"].items())
        return nodes, rels, props
    except Exception:  # noqa: BLE001
        return None


class StateCounters:
    """Counters taken from the graph's difference before and after the query,
    as the TCK defines side effects: a node created and deleted in the same
    query is none (Delete4 [3]); a property written twice is one
    (`+properties`: entries present after, not before; Set1 [6], Merge4 [2]).
    Neo4j's counters count writes; only used when the counters disagree."""

    def __init__(self, counters, before, after):
        self.nodes_created = len(after[0] - before[0])
        self.nodes_deleted = len(before[0] - after[0])
        self.relationships_created = len(after[1] - before[1])
        self.relationships_deleted = len(before[1] - after[1])
        self.properties_set = len(after[2] - before[2])


def run_scenario(driver, n, steps):
    # Tenant ids are URL-safe unpadded base64 in the database name.
    tenant = base64.urlsafe_b64encode(f"tck{n}".encode()).decode().rstrip("=")
    db = f"default.scope1.{tenant}._"
    params, result, error, ordered, ignore_list_order = {}, None, None, False, False
    expect_rows, expect_error, counters, side_effects_wrong = None, None, None, None
    before = after = None
    with driver.session(database=db) as session:
        for text, doc, table in steps:
            if text in ("an empty graph", "any graph"):
                continue
            m = re.match(r"the (\S+) graph", text)
            if m:
                script = named_graph(m.group(1))
                if script is None:
                    return "unsupported_step", f"named graph {m.group(1)}"
                try:
                    session.run(script).consume()
                except Exception as e:  # noqa: BLE001
                    return "setup_refused", f"graph {m.group(1)}: {str(e)[:160]}"
                continue
            if text.startswith("having executed"):
                try:
                    session.run(doc).consume()
                except Exception as e:  # noqa: BLE001
                    return "setup_refused", f"{doc.splitlines()[0][:80]}: {str(e)[:160]}"
                continue
            if text.startswith("parameters are"):
                params = parameters(table)
                continue
            if text.startswith("there exists a procedure"):
                return "unsupported_step", "procedure fixture"
            if text.startswith("executing query") or text.startswith("executing control query"):
                before = graph_ids(session)
                try:
                    res = session.run(doc, params)
                    keys = res.keys()
                    result = (keys, [list(r.values()) for r in res])
                    counters = res.consume().counters
                except Exception as e:  # noqa: BLE001
                    error = e
                after = graph_ids(session) if error is None else None
                continue
            if text.startswith("the result should be empty"):
                expect_rows = []
                continue
            if text.startswith("the result should be"):
                ordered = "in order" in text
                ignore_list_order = "ignoring element order for lists" in text
                expect_rows = table
                continue
            m = re.match(r"an? (\w+) should be raised", text)
            if m:
                expect_error = m.group(1)
                continue
            if text.startswith("no side effects") or text.startswith("the side effects should be"):
                expected = {row[0]: int(row[1]) for row in table} if table else {}
                if counters is not None and side_effects_wrong is None:
                    side_effects_wrong = side_effects_differ(expected, counters)
                    if side_effects_wrong and before is not None and after is not None:
                        side_effects_wrong = side_effects_differ(
                            expected, StateCounters(counters, before, after))
                continue
            return "unsupported_step", text[:80]
    if expect_error:
        return ("pass", f"raised ({expect_error} expected)") if error else ("error_not_raised", expect_error)
    if error is not None:
        code = getattr(error, "code", "") or type(error).__name__
        return "refused", f"{code}: {str(getattr(error, 'message', error))[:200]}"
    if expect_rows is None:
        return "unsupported_step", "no assertion"
    keys, rows = result
    if expect_rows:
        header, body = expect_rows[0], expect_rows[1:]
    else:
        header, body = list(keys), []
    try:
        expected = [tuple(parse_value(c) for c in row) for row in body]
    except Exception as e:  # noqa: BLE001
        return "unsupported_step", f"expected value: {e}"[:160]
    if body and list(keys) != header:
        return "wrong", f"columns {list(keys)} != {header}"
    actual = [tuple(norm(v) for v in row) for row in rows]
    if ignore_list_order:
        expected = [tuple(unordered_lists(v) for v in row) for row in expected]
        actual = [tuple(unordered_lists(v) for v in row) for row in actual]
    same = actual == expected if ordered else collections.Counter(map(repr, actual)) == collections.Counter(map(repr, expected))
    if not same:
        return "wrong", f"got {actual[:3]} expected {expected[:3]}"[:400]
    if side_effects_wrong:
        return "wrong_side_effects", side_effects_wrong
    return "pass", ""


def main():
    features = sorted((ROOT / "features").rglob("*.feature"))
    outcomes, by_area, details = collections.Counter(), collections.defaultdict(collections.Counter), []
    n = 0
    with GraphDatabase.driver(URI, auth=AUTH, max_connection_pool_size=4) as driver:
        for path in features:
            rel = str(path.relative_to(ROOT / "features"))
            if FILTER and FILTER not in rel:
                continue
            area = path.parent.name
            for name, background, steps in scenarios(path):
                n += 1
                try:
                    outcome, why = run_scenario(driver, n, background + steps)
                except Exception as e:  # noqa: BLE001
                    outcome, why = "runner_error", str(e)[:200]
                outcomes[outcome] += 1
                by_area[area][outcome] += 1
                details.append({"feature": rel, "scenario": name, "outcome": outcome, "why": why})
                if n % 100 == 0:
                    print(f"{n} scenarios: {dict(outcomes)}", file=sys.stderr, flush=True)
    print(json.dumps({"total": n, "outcomes": dict(outcomes),
                      "by_area": {a: dict(c) for a, c in sorted(by_area.items())},
                      "details": details}, indent=1))


if __name__ == "__main__":
    main()
