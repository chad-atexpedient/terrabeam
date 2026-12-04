#!/usr/bin/env python3
"""rescore.py RESULTS.jsonl DATA.jsonl > RESCORED.jsonl -- re-grade saved answers with the current scorer (staircase_client.py),
matching each result row to its task by (cid, task id). Prints a before/after count to stderr."""
import json, re, sys, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "staircase_client.py")).read()
ns = {"re": re}
exec(re.search(r"MONTHS = \[.*?\]", src, re.S).group(0), ns)
exec(src[src.index("def numbers("):src.index("# terrabeam's V1 layout")], ns)
tasks = {}
for l in open(sys.argv[2]):
    c = json.loads(l)
    for st in c["steps"]:
        for t in st["tasks"]:
            tasks[(c["cid"], t["id"])] = t
changed = n = 0
for l in open(sys.argv[1]):
    r = json.loads(l)
    t = tasks.get((r["cid"], r["task"]))
    if t is not None and r.get("text") is not None:
        ok, strict, st = ns["score_task"](r["text"], t)
        changed += (ok != r["correct"])
        r.update(correct=ok, strict=strict, stale_hit=st)
    n += 1
    print(json.dumps(r))
print(f"rescored {n} rows, {changed} changed", file=sys.stderr)
