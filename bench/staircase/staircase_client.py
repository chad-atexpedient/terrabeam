#!/usr/bin/env python3
"""staircase_client.py -- run the Staircase benchmark against an OpenAI-compatible server (terrabeam in front of llama.cpp).

Steps are run in order on one growing conversation; at each step every task is asked as a side question with the ledger off
and on (X-Ledger header), back to back, so both arms share the cached history. Scoring: correct = the latest value is in the
answer (numbers by value, dates in common formats, names by first + last name); strict = correct and no stale value.

  python3 staircase_client.py --server http://127.0.0.1:18700 --data staircase.jsonl --out out.jsonl --label mb2 --arms off,on
  python3 staircase_client.py --summarize out.jsonl [more.jsonl]
"""
import argparse, collections, datetime, json, os, re, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--server", default="http://127.0.0.1:18700")
ap.add_argument("--data")
ap.add_argument("--out")
ap.add_argument("--label", default="")
ap.add_argument("--arms", default="off,on", help="off (model alone), on (harness ledger), oracle (the gold evidence as excerpts, ledger off)")
ap.add_argument("--max-step", default="", help="stop after this step (e.g. 512k)")
ap.add_argument("--limit", type=int, default=0, help="conversations")
ap.add_argument("--timeout", type=int, default=86400)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--top-k", type=int, default=20)
ap.add_argument("--max-new", type=int, default=200)
ap.add_argument("--min-p", type=float, default=None)
ap.add_argument("--presence-penalty", type=float, default=None)
ap.add_argument("--thinking", action="store_true", help="enable_thinking (default off)")
ap.add_argument("--window", default="", help="terrabeam sliding window per request (X-Ledger-Window): tokens, e.g. 32K, or 0")
ap.add_argument("--summarize", nargs="*")
a = ap.parse_args()

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def numbers(text):
    out = set()
    for m in re.finditer(r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?", text):
        v = float(m.group(1).replace(",", "") + ("." + m.group(2) if m.group(2) else ""))
        out.add(v)
    return out


def dates(text):
    t = text.lower()
    out = set()
    for m in re.finditer(r"\b([a-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", t):
        mon = next((i for i, x in enumerate(MONTHS) if x.startswith(m.group(1)[:3])), None)
        if mon is not None:
            out.add((int(m.group(3)), mon + 1, int(m.group(2))))
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]{3,9})\.?,?\s+(\d{4})", t):
        mon = next((i for i, x in enumerate(MONTHS) if x.startswith(m.group(2)[:3])), None)
        if mon is not None:
            out.add((int(m.group(3)), mon + 1, int(m.group(1))))
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", t):
        out.add((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", t):
        out.add((int(m.group(3)), int(m.group(1)), int(m.group(2))))
    return out


def has(text, value):
    """value (a gold or stale string) appears in the answer"""
    v = value.strip()
    d = dates(v)
    if d:
        return bool(d & dates(text))
    if re.fullmatch(r"\$?[\d,]+(\.\d+)?%?", v):
        n = float(v.strip("$%").replace(",", ""))
        if v.endswith("%"):
            return re.search(r"(?<![\d.])" + re.escape(v[:-1]) + r"\s*(%|percent)", text) is not None
        return n in numbers(text)
    words = [w for w in re.split(r"\s+", v) if w]
    return all(re.search(r"(?<![\w-])" + re.escape(w) + r"(?![\w-])", text, re.I) for w in words)


def score(text, gold, stale):
    ok = any(has(text, g) for g in gold)
    st = [s for s in stale if has(text, s)]
    return ok, ok and not st, st


def mc_letter(text):
    """the chosen option: "B", "B)", "(B)", "Answer: B", "The answer is B" -- the first standalone A-D"""
    m = re.search(r"(?:answer(?: is)?\s*[:\-]?\s*|^|\s|\()([ABCD])(?:\)|\.|,|:|\s|$)", text.strip())
    return m.group(1) if m else None


def csv_rows(text):
    """rows of the first CSV block in the answer (code fences and surrounding prose tolerated)"""
    import csv as _csv
    body = re.sub(r"```[a-zA-Z]*", "", text)
    lines = [l for l in body.splitlines() if "," in l]
    return [[c.strip() for c in r] for r in _csv.reader(lines)]


def score_task(text, t):
    """(correct, strict, stale values that appear) for any task format"""
    form = t.get("format", "short")
    if form == "mc":
        got = mc_letter(text)
        ok = got == t["gold"][0]
        st = [got] if got and got in t.get("stale", []) else []
        return ok, ok, st
    if form == "deliverable":
        d = t["deliverable"]
        st = [s for s in t.get("stale", []) if has(text, s)]
        if d["kind"] == "required":
            ok = all(has(text, v) for v in d["required"])
            return ok, ok and not st, st
        # content, not CSV quoting: each expected record's line must hold every expected value (a date such as
        # "March 4, 2027" left unquoted splits a cell, which strict parsing would count as wrong)
        lines = text.splitlines()
        ok_lines = True
        for key, want in d["rows"].items():
            line = next((l for l in lines if re.search(r"(?<![\w-])" + re.escape(key) + r"(?![\w-])", l, re.I)), None)
            if line is None or not all(has(line, v) for v in want.values()):
                ok_lines = False
                break
        if ok_lines:
            return True, not st, st
        rows = csv_rows(text)
        if not rows:
            return False, False, st
        head = [h.lower() for h in rows[0]]
        cols = [c.lower() for c in d["columns"]]
        if not all(c in head for c in cols):
            return False, False, st
        ki = head.index(d["key"].lower())
        ok = True
        for key, want in d["rows"].items():
            row = next((r for r in rows[1:] if len(r) > ki and r[ki].strip().lower() == key.lower()), None)
            if row is None:
                ok = False
                break
            for col, val in want.items():
                ci = head.index(col.lower())
                if ci >= len(row) or not has(row[ci], val):
                    ok = False
        return ok, ok and not st, st
    return score(text, t["gold"], t.get("stale", []))


# terrabeam's V1 layout (inject.rs V1_HEAD / V1_TAIL): the oracle arm hands the model the gold evidence exactly as the ledger
# would hand it excerpts, so oracle - on = what retrieval loses and 100% - oracle = what the model does not use
V1_HEAD = "Reference passages (retrieved automatically; they may be incomplete or irrelevant):\n"
V1_TAIL = ("\n\nUse a passage only if it states the answer to this exact question. A passage about a related but different item, "
           "version, year, rule or case does not answer it: then rely on your own knowledge, or say you don't know.\n\nQuestion: ")


def oracle_turn(question, evidence):
    refs = "\n".join(f"[{i + 1}] From earlier in this conversation: {e}" for i, e in enumerate(evidence))
    return V1_HEAD + refs + V1_TAIL + question


def strip_think(t):
    return re.sub(r"(?s)<think>.*?</think>", "", t).strip()


def ask(msgs, cid, arm, max_new=None):
    body = {"model": "default", "messages": msgs, "max_tokens": max_new or a.max_new, "temperature": a.temperature, "top_p": a.top_p,
            "top_k": a.top_k, "chat_template_kwargs": {"enable_thinking": a.thinking}}
    if a.min_p is not None:
        body["min_p"] = a.min_p
    if a.presence_penalty is not None:
        body["presence_penalty"] = a.presence_penalty
    hdrs = {"Content-Type": "application/json", "x-user-id": f"{a.label}-{cid}", "x-session-id": cid}
    if a.window:
        hdrs["x-ledger-window"] = a.window
    if arm:
        hdrs["x-ledger"] = "off" if arm == "oracle" else arm
    req = urllib.request.Request(a.server + "/v1/chat/completions", data=json.dumps(body).encode(), headers=hdrs)
    for attempt in range(3):
        try:
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=a.timeout) as f:
                r = json.loads(f.read())
                led = f.headers.get("x-terrabeam-ledger")
                win = f.headers.get("x-terrabeam-window")
            m = r["choices"][0]["message"]
            u, tm = r.get("usage") or {}, r.get("timings") or {}
            return {"text": strip_think(m.get("content") or ""), "prompt_tokens": u.get("prompt_tokens"), "prompt_n": tm.get("prompt_n"),
                    "prompt_ms": tm.get("prompt_ms"), "finish": r["choices"][0].get("finish_reason"), "ledger": led,
                    "latency_s": round(time.time() - t0, 1), "window": win}
        except Exception as e:
            if attempt == 2:
                return {"text": "", "error": str(e)[:300], "latency_s": None}
            time.sleep(30)


def summarize(paths):
    rows = {}
    for p in paths:
        for l in open(p):
            r = json.loads(l)
            rows[(r["label"], r["cid"], r["task"], r["arm"])] = r
    by = collections.defaultdict(lambda: [0, 0, 0])
    types = collections.defaultdict(lambda: [0, 0])
    steps = []
    for r in rows.values():
        k = (r["label"], r["step"], r["arm"])
        if r["step"] not in steps:
            steps.append(r["step"])
        by[k][0] += 1; by[k][1] += r["correct"]; by[k][2] += r["strict"]
        types[(r["label"], r["type"], r["arm"])][0] += 1; types[(r["label"], r["type"], r["arm"])][1] += r["correct"]
        if r.get("format", "short") != "short":
            k = (r["label"], "fmt:" + r["format"], r["arm"])
            types[k][0] += 1; types[k][1] += r["correct"]
    labels = sorted({k[0] for k in by}); arms = sorted({k[2] for k in by})
    for lb in labels:
        print(f"== {lb}")
        print("step   " + "  ".join(f"{('ledger ' + arm):>18s}" for arm in arms) + "   (correct / strict, n)")
        for st in steps:
            cells = []
            for arm in arms:
                n, c, s = by.get((lb, st, arm), [0, 0, 0])
                cells.append(f"{(100 * c / n if n else 0):5.1f}% / {(100 * s / n if n else 0):5.1f}% n={n:<3d}" if n else " " * 18)
            print(f"{st:6s} " + "  ".join(cells))
        for (l2, ty, arm), (n, c) in sorted(types.items()):
            if l2 == lb:
                print(f"   type {ty:12s} ledger {arm:3s}: {100 * c / n:5.1f}% (n={n})")


if a.summarize is not None:
    summarize(a.summarize)
    sys.exit(0)

done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        r = json.loads(l)
        done.add((r["cid"], r["task"], r["arm"]))
arms = [x for x in a.arms.split(",") if x] or [""]
fo = open(a.out, "a")
convs = [json.loads(l) for l in open(a.data)]
if a.limit:
    convs = convs[: a.limit]
for c in convs:
    hist = [{"role": "system", "content": c["system"]}]
    for st in c["steps"]:
        hist.extend(st["turns"])
        for t in st["tasks"]:
            for arm in arms:
                if (c["cid"], t["id"], arm) in done:
                    continue
                form = t.get("format", "short")
                q = t["question"] + ("" if form in ("mc", "deliverable") else " Answer briefly.")
                if arm == "oracle":
                    if not t.get("evidence"):
                        continue
                    q = oracle_turn(q, t["evidence"])
                res = ask(hist + [{"role": "user", "content": q}], c["cid"], arm, max_new=max(a.max_new, 500) if form == "deliverable" else None)
                ok, strict, st_hit = score_task(res["text"], t)
                row = {"label": a.label, "cid": c["cid"], "step": st["step"], "target_tokens": st["target_tokens"], "task": t["id"],
                       "type": t["type"], "format": form, "depth": t["depth"], "arm": arm, "question": t["question"], "gold": t["gold"],
                       "stale": t["stale"], "correct": ok, "strict": strict, "stale_hit": st_hit, **res}
                fo.write(json.dumps(row) + "\n"); fo.flush()
                print(f"{c['cid']} {st['step']:5s} {t['type']:11s} {arm:3s} {'OK ' if ok else '-- '}{'S' if strict else ' '} "
                      f"prompt={res.get('prompt_tokens')} prompt_n={res.get('prompt_n')} lat={res.get('latency_s')}s "
                      f"| {res['text'][:70]!r} | gold {(t['gold'] or ['(deliverable)'])[0]} | ledger={(res.get('ledger') or '')[:60]}", flush=True)
        if a.max_step and st["step"].lower() == a.max_step.lower():
            break
print("STAIRCASE_DONE", flush=True)
