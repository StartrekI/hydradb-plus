"""Median-of-rounds comparison table for compare.sh. usage: compare.py <work dir> <rounds>"""
import json
import statistics
import sys

work, rounds = sys.argv[1], int(sys.argv[2])


def side(name):
    p50, rows, errors, rss = {}, {}, {}, []
    for r in range(1, rounds + 1):
        data = json.load(open(f"{work}/{name}-{r}.json"))
        rss.append(data.get("rss_mb", 0))
        for w in data["workloads"]:
            if w.get("error"):
                errors[w["name"]] = w["error"]
            else:
                p50.setdefault(w["name"], []).append(w["p50"])
                rows[w["name"]] = w["rows"]
    return p50, rows, errors, rss


base, new = side("base"), side("new")
print(f"{'workload':30s} {'base ms':>9s} {'new ms':>9s} {'change':>8s}  rows")
for name in list(base[0]) + [n for n in new[0] if n not in base[0]]:
    b = statistics.median(base[0][name]) if name in base[0] else None
    n = statistics.median(new[0][name]) if name in new[0] else None
    same = "" if base[1].get(name) == new[1].get(name) or b is None or n is None else "  ROWS DIFFER"
    change = f"{100 * (n - b) / b:+7.1f}%" if b and n else "      -"
    fmt = lambda v: f"{v:9.2f}" if v is not None else "     err"
    print(f"{name:30s} {fmt(b)} {fmt(n)} {change}  {new[1].get(name, base[1].get(name))}{same}")
for name, err in new[2].items():
    print(f"{name:30s} new build error: {err[:90]}")
print(f"\nnode peak RSS per round, MB: base {base[3]}  new {new[3]}")
