#!/usr/bin/env python3
"""workbench_gen.py -- Staircase for departmental verticals: one working conversation per vertical that grows to the
model's maximum context, with real office files (xlsx / docx / pptx), diagrams (Mermaid), revisions, and four task formats
at every step:

  short      a fact, a table cell, a value that changed, a decision, a calculation (scored like Staircase)
  mc         multiple choice, A-D; the distractors include the stale value and other records' values
  diagram    reading an org chart or a process flow given as Mermaid, after reorganisations and process changes
  deliverable  cowork-style edits: return updated rows as CSV, or slide bullets with the current figures; graded by
             checking every required cell holds the latest value and that no superseded value appears

Each uploaded file is written to --files-dir (so any harness can do its own extraction) and enters the conversation as the
text a harness would extract from it. Same output schema as staircase_gen.py plus task fields: "format", "options" (mc),
"deliverable" (csv rows / required values). Score with staircase_client.py.

  python3 workbench_gen.py --vertical sales --out sales.jsonl --files-dir files/ --tokenizer tokenizer.json --max 256k
"""
import argparse
import io
import json
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--vertical", required=True, help="sales, marketing (more to come), or all")
ap.add_argument("--out", required=True)
ap.add_argument("--files-dir", default="", help="write the uploaded office files here (one folder per conversation)")
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--first-seed", type=int, default=0)
ap.add_argument("--max", default="256k")
ap.add_argument("--tasks-per-step", type=int, default=12)
ap.add_argument("--company", default="Larkspur Systems", help="the (fictional) company the user works at")
ap.add_argument("--tokenizer")
ap.add_argument("--tokenize-url")
a = ap.parse_args()

if a.tokenizer:
    from tokenizers import Tokenizer
    TOK = Tokenizer.from_file(a.tokenizer)

    def ntok(text):
        return len(TOK.encode(text).ids) + 6
elif a.tokenize_url:
    import urllib.request

    def ntok(text):
        req = urllib.request.Request(a.tokenize_url.rstrip("/") + "/tokenize", data=json.dumps({"content": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        return len(json.loads(urllib.request.urlopen(req, timeout=600).read())["tokens"]) + 6
else:
    raise SystemExit("--tokenizer or --tokenize-url")

STEPS = [("8k", 8192), ("16k", 16384), ("32k", 32768), ("64k", 65536), ("128k", 131072), ("256k", 262144), ("512k", 524288),
         ("1M", 1048576)]
FIRST = ["Elif", "Tomasz", "Priya", "Mateo", "Saoirse", "Kwame", "Ingrid", "Rafael", "Yuki", "Amara", "Bastian", "Leila",
         "Nikolai", "Chioma", "Dmitri", "Marisol", "Henrik", "Aaliyah", "Corentin", "Wanjiru", "Olusegun", "Freya", "Tariq", "Linnea"]
LAST = ["Brennan", "Moreau", "Okafor", "Lindqvist", "Haddad", "Novak", "Castellanos", "Achterberg", "Mbeki", "Kowalczyk",
        "Fitzgerald", "Takahashi", "Valdivia", "Oyelaran", "Petrov", "Sandoval", "Ruiz", "Halloran", "Nakamura", "Ekström"]
_C1 = ["Hartwell", "Brightline", "Cobalt", "Meridian", "Northwind", "Quartz", "Ridgeway", "Solano", "Tidewater", "Vantage",
       "Alderbrook", "Kestrel", "Oakmont", "Pinecrest", "Sable", "Granite", "Harbor", "Juniper", "Lumen", "Marlow", "Orchard"]
_C2 = ["Health", "Logistics", "Credit Union", "Manufacturing", "Foods", "Insurance", "Retail", "Engineering", "Media", "Energy",
       "Biotech", "Hotels", "Transit", "Schools"]
ACCOUNTS = [f"{x} {y}" for x in _C1 for y in _C2]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]


def parse_len(s):
    s = s.strip().lower()
    return int(float(s[:-1]) * (1048576 if s.endswith("m") else 1024)) if s[-1] in "km" else int(s)


def money(x):
    return f"${x:,.0f}"


def date_str(rng, year=2027):
    return f"{rng.choice(MONTHS)} {rng.randint(1, 28)}, {year}"


def fmt(v):
    return f"{v:,}" if isinstance(v, int) else str(v)


# ---------------------------------------------------------------------------------------------- office files and their text
def md_row(r):
    return "| " + " | ".join(str(c) for c in r) + " |"


def md_table(header, rows):
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows)


class Files:
    """Builds the real files (when --files-dir is set) and the text a harness would extract from them."""

    def __init__(self, folder):
        self.folder = folder
        if folder:
            os.makedirs(folder, exist_ok=True)

    def xlsx(self, name, sheets):
        """sheets: {sheet: (header, rows)}"""
        if self.folder:
            import openpyxl
            wb = openpyxl.Workbook()
            wb.remove(wb.active)
            for sh, (header, rows) in sheets.items():
                ws = wb.create_sheet(sh)
                ws.append(header)
                for r in rows:
                    ws.append(list(r))
            wb.save(os.path.join(self.folder, name))
        return f"[Attached: {name}]\n" + "\n\n".join(f"Sheet \"{sh}\":\n" + md_table(h, rows) for sh, (h, rows) in sheets.items())

    def docx(self, name, title, blocks):
        """blocks: list of ("p", text) | ("h", text) | ("table", (header, rows))"""
        if self.folder:
            import docx
            d = docx.Document()
            d.add_heading(title, 0)
            for kind, x in blocks:
                if kind == "h":
                    d.add_heading(x, 1)
                elif kind == "p":
                    d.add_paragraph(x)
                else:
                    header, rows = x
                    t = d.add_table(rows=1, cols=len(header))
                    for i, hcell in enumerate(header):
                        t.rows[0].cells[i].text = str(hcell)
                    for r in rows:
                        cells = t.add_row().cells
                        for i, c in enumerate(r):
                            cells[i].text = str(c)
            d.save(os.path.join(self.folder, name))
        out = [f"[Attached: {name}]", f"# {title}"]
        for kind, x in blocks:
            out.append(f"## {x}" if kind == "h" else x if kind == "p" else md_table(*x))
        return "\n\n".join(out)

    def pptx(self, name, slides):
        """slides: list of (title, [bullets])"""
        if self.folder:
            from pptx import Presentation
            p = Presentation()
            for title, bullets in slides:
                s = p.slides.add_slide(p.slide_layouts[1])
                s.shapes.title.text = title
                body = s.placeholders[1].text_frame
                body.text = bullets[0] if bullets else ""
                for b in bullets[1:]:
                    body.add_paragraph().text = b
            p.save(os.path.join(self.folder, name))
        return f"[Attached: {name}]\n" + "\n\n".join(f"Slide {i}: {t}\n" + "\n".join(f"- {b}" for b in bs)
                                                    for i, (t, bs) in enumerate(slides, 1))

    def mermaid(self, name, body):
        if self.folder:
            open(os.path.join(self.folder, name), "w").write(body)
        return f"[Attached: {name}]\n```mermaid\n{body}\n```"


# ---------------------------------------------------------------------------------------------- the conversation engine
class Conv:
    def __init__(self, seed, files_dir):
        self.rng = random.Random(seed)
        self.turns, self.chars, self.target = [], 0, 0
        self.facts = {}           # key -> {"value", "stale", "pos", "q", "kind", "ev", "attr"}
        self.used = set()
        self.chat_i = 0
        self.files = Files(files_dir)
        self.nfile = 0
        self.people = {}          # name -> title
        self.reports = {}         # name -> manager
        self.flows = {}           # flow name -> [steps]
        self.deliverables = []    # builders: fn(step) -> task or None

    def say(self, user, assistant):
        for role, text in (("user", user), ("assistant", assistant)):
            self.turns.append({"role": role, "content": text})
            self.chars += ntok(text)

    def room(self):
        return max(0, self.target - self.chars)

    def person(self):
        return f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}"

    def fname(self, stem, ext):
        self.nfile += 1
        return f"{stem}_{self.nfile:03d}.{ext}"

    def fact(self, key, value, question, kind, ev):
        f = self.facts.get(key)
        if f:
            if str(f["value"]) != str(value):
                f["stale"].append(f["value"])
            f.update(value=value, ev=ev, updated_pos=self.chars)
        else:
            self.facts[key] = {"value": value, "stale": [], "pos": self.chars, "q": question, "kind": kind, "ev": ev}

    # -------------------------------------------------------------- shared: org chart and process flows as Mermaid
    def org_chart(self, dept, titles):
        r = self.rng
        head = self.person()
        self.people[head] = titles[0]
        members = []
        for t in titles[1:]:
            for _ in range(r.randint(1, 3)):
                n = self.person()
                if n in self.people:
                    continue
                self.people[n] = t
                members.append(n)
        level1 = members[: max(2, len(members) // 3)]
        for n in level1:
            self.reports[n] = head
        for n in members[len(level1):]:
            self.reports[n] = r.choice(level1)
        self.draw_org(dept, head)

    def draw_org(self, dept, head=None):
        ids = {n: f"P{i}" for i, n in enumerate(self.people)}
        lines = ["graph TD"] + [f'  {ids[n]}["{n} · {t}"]' for n, t in self.people.items()]
        lines += [f"  {ids[m]} --> {ids[n]}" for n, m in self.reports.items()]
        name = self.fname(f"{dept.lower().replace(' ', '_')}_org", "mmd")
        txt = self.files.mermaid(name, "\n".join(lines))
        self.say(f"Here's the current {dept} org chart:\n\n{txt}", f"Thanks, I have the {dept} org chart ({len(self.people)} people).")
        for n, m in self.reports.items():
            self.fact(("reports", n), m, f"According to the current org chart, who does {n} report to?", "diagram",
                      [f'{name}: {ids[m]}["{m} · {self.people[m]}"]', f'{name}: {ids[n]}["{n} · {self.people[n]}"]',
                       f"{name}: {ids[m]} --> {ids[n]}"])

    def reorg(self, dept):
        r = self.rng
        cands = list(self.reports)
        if len(cands) < 3:
            return self.chat()
        n = r.choice(cands)
        managers = [m for m in set(self.reports.values()) | {x for x in self.reports if x != n} if m != n and self.reports.get(m) != n]
        new = r.choice([m for m in managers if m != self.reports[n]] or managers)
        self.reports[n] = new
        if r.random() < 0.3:
            return self.draw_org(dept)
        msg = f"Org change effective Monday: {n} now reports to {new}."
        self.say(msg, f"Noted, {n} now reports to {new}.")
        self.fact(("reports", n), new, None, "updated", msg)

    def flow(self, name, steps):
        self.flows[name] = list(steps)
        self.draw_flow(name)

    def draw_flow(self, name):
        steps = self.flows[name]
        body = "flowchart LR\n" + "\n".join(f"  S{i}[\"{s}\"] --> S{i + 1}[\"{steps[i + 1]}\"]" for i, s in enumerate(steps[:-1]))
        fn = self.fname(name.lower().replace(" ", "_"), "mmd")
        txt = self.files.mermaid(fn, body)
        self.say(f"This is the current {name} process:\n\n{txt}", f"Got it: the {name} process has {len(steps)} steps.")
        for i, s in enumerate(steps[:-1]):
            self.fact(("next", name, s), steps[i + 1], f"In the current {name} process, which step comes right after \"{s}\"?",
                      "diagram", f"{fn}: S{i}[\"{s}\"] --> S{i + 1}[\"{steps[i + 1]}\"]")

    def change_flow(self, name, pool):
        r = self.rng
        steps = self.flows[name]
        new = r.choice([p for p in pool if p not in steps] or pool)
        at = r.randint(1, len(steps) - 1)
        prev = steps[at - 1]
        steps.insert(at, new)
        msg = f"Process change for {name}: we added \"{new}\" right after \"{prev}\"; everything else stays in the same order."
        self.say(msg, f"Updated: in {name}, \"{prev}\" is now followed by \"{new}\", then \"{steps[at + 1]}\".")
        self.fact(("next", name, prev), new, None, "updated", msg)
        self.fact(("next", name, new), steps[at + 1], f"In the current {name} process, which step comes right after \"{new}\"?",
                  "diagram", msg)

    def chat(self):
        u, t = self.CHAT[self.chat_i % len(self.CHAT)]
        self.chat_i += 1
        self.say(u, t)

    # -------------------------------------------------------------- tasks
    def mc_options(self, key, f):
        r = self.rng
        gold = fmt(f["value"])
        pool = [fmt(s) for s in f["stale"] if fmt(s) != gold]
        same = (lambda k: k[:2] == key[:2]) if len(key) == 3 else (lambda k: k[0] == key[0] and len(k) == len(key))
        same_attr = [fmt(g["value"]) for k, g in self.facts.items() if same(k) and k != key and fmt(g["value"]) != gold]
        r.shuffle(same_attr)
        pool += same_attr
        v = f["value"]
        if isinstance(v, int):
            pool += [fmt(int(v * m)) for m in (0.8, 0.9, 1.1, 1.25) if int(v * m) != v]
        opts = []
        for p in pool:
            if p not in opts and p != gold:
                opts.append(p)
            if len(opts) == 3:
                break
        if len(opts) < 3:
            return None
        opts.append(gold)
        r.shuffle(opts)
        return opts, "ABCD"[opts.index(gold)]

    def tasks(self, step, n):
        r = self.rng
        out = []
        pool = [(k, f) for k, f in self.facts.items() if f["q"] or f["stale"]]

        def add(k, f, form):
            q = f["q"] or self.question_for(k)
            if not q:
                return False
            stale = sorted({fmt(s) for s in f["stale"]} - {fmt(f["value"])})
            t = {"id": f"{step}-{len(out)}", "type": "updated" if stale else f["kind"], "format": form, "question": q,
                 "gold": [fmt(f["value"])], "stale": stale, "depth": round(f["pos"] / max(1, self.chars), 3), "evidence": f["ev"] if isinstance(f["ev"], list) else [f["ev"]]}
            if form == "mc":
                o = self.mc_options(k, f)
                if not o:
                    return False
                t["options"], letter = o
                t["question"] = q + "\n" + "\n".join(f"{c}) {x}" for c, x in zip("ABCD", t["options"])) + "\nAnswer with the letter."
                t["gold"], t["stale"] = [letter], ["ABCD"[t["options"].index(s)] for s in stale if s in t["options"]]
            out.append(t)
            self.used.add((step, k))
            return True

        def pick(cond, how_many, form="short"):
            cands = [(k, f) for k, f in pool if cond(k, f) and (step, k) not in self.used]
            r.shuffle(cands)
            got = 0
            for k, f in cands:
                if got >= how_many:
                    break
                got += add(k, f, form)
        third = self.chars / 3
        pick(lambda k, f: f["stale"], 2)
        pick(lambda k, f: not f["stale"] and f["kind"] not in ("diagram",) and f["pos"] < third, 1)
        pick(lambda k, f: not f["stale"] and f["kind"] not in ("diagram",) and f["pos"] >= third, 1)
        pick(lambda k, f: f["kind"] == "table_lookup", 1)
        pick(lambda k, f: f["kind"] == "diagram" or k[0] in ("reports", "next"), 2)
        pick(lambda k, f: k[0] not in ("reports", "next"), 2, "mc")
        for build in self.calc_builders():
            if len(out) >= n - 2:
                break
            t = build(step)
            if t:
                t["id"] = f"{step}-{len(out)}"
                out.append(t)
        for build in self.deliverable_builders():
            if len(out) >= n:
                break
            t = build(step)
            if t:
                t["id"] = f"{step}-{len(out)}"
                out.append(t)
        pick(lambda k, f: True, n - len(out))
        return out[:n]

    def question_for(self, k):
        return None


# ---------------------------------------------------------------------------------------------- Sales
class Sales(Conv):
    DEPT = "Sales"
    STAGES = ["Prospecting", "Discovery", "Proposal", "Negotiation", "Verbal commit"]
    PRODUCTS = ["Platform licence", "Analytics add-on", "Premium support", "Onboarding package", "Data connector pack", "SSO module"]
    TERMS = ["Net 30", "Net 45", "Net 60", "50% upfront, 50% on go-live", "Annual in advance", "Quarterly in advance"]
    COMPETITORS = ["Brightwave", "Corvane", "Datastitch", "Helixa", "Quillmark", "Tessaline"]
    DEALDESK = ["Rep drafts quote", "Sales manager review", "Deal desk pricing check", "Finance approval", "Legal review",
                "Customer signature"]
    DEALDESK_EXTRA = ["Security questionnaire", "Procurement portal upload", "Executive sponsor sign-off", "Revenue recognition check"]
    CHAT = [
        ("Draft a two-line follow-up email after a discovery call where the customer asked for references.",
         "Thanks again for the time today. As promised, I'll send two customer references in your industry by Thursday, and "
         "we can set up calls with them next week if that works for you."),
        ("Give me three questions to qualify budget without sounding pushy.",
         "1. How are projects like this usually funded on your side?\n2. Is there a budget cycle we should plan around?\n"
         "3. Who else would need to weigh in on the investment?"),
        ("Summarise MEDDICC in one sentence per letter.",
         "Metrics: the measurable outcome. Economic buyer: who controls the money. Decision criteria: how they will judge. "
         "Decision process: the steps to a yes. Identify pain: what hurts today. Champion: who sells for you inside. "
         "Competition: who else they are considering."),
        ("How should I handle a request for a 30% discount at quarter end?",
         "Trade, don't give: tie any discount to something of value (a longer term, a larger commitment, a case study, or "
         "signing this quarter), route it through deal desk early, and never discount before the customer has confirmed scope."),
        ("Rewrite this to sound more confident: 'I think maybe our tool could possibly help you'.",
         "\"Our platform is built for exactly this problem, and I'd like to show you how teams like yours use it.\""),
        ("Turn these notes into a crisp next-steps email: pricing next week, security review pending, pilot in March.",
         "Thanks for today. Next steps: we'll send updated pricing by next Friday; your security review is in progress on your "
         "side, and we'll answer any questions within a day; and we're planning the pilot to start in March."),
        ("What should I put in a mutual action plan?",
         "Every step from now to signature with a date and an owner on each side: technical validation, security review, "
         "commercial approval, legal, signature, kickoff. Share it and update it together."),
        ("How do I re-engage a champion who went quiet?",
         "Send something useful rather than a check-in: a short insight relevant to their goal, a customer story, or a concrete "
         "proposal for the next step, and ask one easy question."),
        ("What's a good agenda for a 30-minute QBR with an existing customer?",
         "1. Outcomes since the last review (5 min). 2. Usage and adoption (10 min). 3. Open issues and requests (5 min). "
         "4. Roadmap items that matter to them (5 min). 5. Next steps and owners (5 min)."),
    ]

    def __init__(self, seed, files_dir):
        super().__init__(seed, files_dir)
        self.opps = {}          # opp_id -> fields
        self.quotes = {}        # account -> fields
        self.quotas = {}        # rep -> quota
        self.calls = {}

    def start(self):
        self.org_chart("Sales", ["VP Sales", "Regional Director", "Account Executive", "Sales Engineer"])
        self.flow("deal desk", self.DEALDESK)

    def reps(self):
        return [n for n, t in self.people.items() if t in ("Account Executive", "Regional Director")] or list(self.people)

    def upload_pipeline(self):
        r = self.rng
        first = not self.opps
        if first or r.random() < 0.5:
            for _ in range(max(6, min(r.randint(12, 40), self.room() // 45 // 3))):
                oid = f"OPP-{r.randint(10000, 99999)}"
                self.opps[oid] = {"account": r.choice(ACCOUNTS), "stage": r.choice(self.STAGES),
                                  "amount": r.randrange(15000, 450000, 500), "close": date_str(r), "owner": r.choice(self.reps())}
        name = self.fname("pipeline_export", "xlsx")
        head = ["opp_id", "account", "stage", "amount", "close_date", "owner"]
        rows = [[o, v["account"], v["stage"], v["amount"], v["close"], v["owner"]] for o, v in sorted(self.opps.items())]
        txt = self.files.xlsx(name, {"Opportunities": (head, rows)})
        self.say(f"Latest CRM pipeline export{'' if first else ' (this replaces the previous export)'}:\n\n{txt}",
                 f"Loaded {name}: {len(rows)} open opportunities, {money(sum(v['amount'] for v in self.opps.values()))} total.")
        for o, v in self.opps.items():
            ev = f"{name}, sheet Opportunities ({' | '.join(head)}): " + md_row([o, v["account"], v["stage"], v["amount"], v["close"], v["owner"]])
            self.fact(("amount", o), v["amount"], f"What is the amount of opportunity {o} in the latest pipeline?", "table_lookup", ev)
            self.fact(("stage", o), v["stage"], f"What stage is opportunity {o} in now?", "table_lookup", ev)
            self.fact(("close", o), v["close"], f"What is the expected close date of {o}?", "table_lookup", ev)

    def upload_quote(self):
        r = self.rng
        acct = r.choice([v["account"] for v in self.opps.values()] or ACCOUNTS)
        lines, total = [], 0
        disc = r.choice([5, 8, 10, 12, 15, 18, 20])
        for p in r.sample(self.PRODUCTS, r.randint(2, 5)):
            qty, price = r.randint(1, 400), r.choice([45, 90, 120, 250, 900, 4500, 12000])
            net = round(qty * price * (100 - disc) / 100)
            total += net
            lines.append([p, qty, money(price), f"{disc}%", money(net)])
        g = {"disc": disc, "total": total, "terms": r.choice(self.TERMS), "valid": date_str(r)}
        self.quotes[acct] = g
        name = self.fname(f"proposal_{acct.split()[0].lower()}", "docx")
        blocks = [("p", f"Prepared for {acct} by {a.company}."), ("h", "Pricing"),
                  ("table", (["Item", "Qty", "List price", "Discount", "Net"], lines)),
                  ("p", f"Discount: {disc}% on every line. Total net investment: {money(total)}."), ("h", "Terms"),
                  ("p", f"Payment terms: {g['terms']}. This proposal is valid until {g['valid']}.")]
        blocks += [("p", r.choice(LEGALISH)) for _ in range(max(1, min(r.randint(3, 10), self.room() // 80)))]
        txt = self.files.docx(name, f"Proposal: {acct}", blocks)
        self.say(f"Here's the proposal we sent to {acct}:\n\n{txt}",
                 f"Filed the {acct} proposal: {money(total)} net at {disc}% discount, {g['terms']}, valid until {g['valid']}.")
        self.fact(("disc", acct), f"{disc}%", f"What discount does the {acct} proposal give?", "doc_fact",
                  f"{name}: Discount: {disc}% on every line. Total net investment: {money(total)}.")
        self.fact(("terms", acct), g["terms"], f"What payment terms are in the {acct} proposal?", "doc_fact",
                  f"{name}: Payment terms: {g['terms']}.")
        self.fact(("qtotal", acct), total, f"What is the total net investment in the {acct} proposal?", "doc_fact",
                  f"{name}: Discount: {disc}% on every line. Total net investment: {money(total)}.")

    def upload_call_notes(self):
        r = self.rng
        acct = r.choice([v["account"] for v in self.opps.values()] or ACCOUNTS)
        dm, comp, nxt = f"{self.person()}", r.choice(self.COMPETITORS), date_str(r)
        title = r.choice(["CFO", "VP Operations", "Head of IT", "COO", "Director of Finance"])
        filler = "\n".join("- " + r.choice(CALL_FILLER) for _ in range(max(3, min(r.randint(6, 18), self.room() // 30))))
        key = f"- Decision maker: {dm} ({title}). Main competitor in the deal: {comp}. Next meeting: {nxt}."
        lines = filler.split("\n")
        lines.insert(r.randint(0, len(lines)), key)
        self.say(f"Call notes, {acct}:\n" + "\n".join(lines), f"Saved. Decision maker at {acct} is {dm} ({title}); competing with {comp}.")
        self.fact(("dm", acct), dm, f"Who is the decision maker at {acct}?", "doc_fact", f"Call notes, {acct}: {key[2:]}")
        self.fact(("comp", acct), comp, f"Which competitor are we up against at {acct}?", "doc_fact", f"Call notes, {acct}: {key[2:]}")

    def upload_quota(self):
        r = self.rng
        q = f"Q{r.randint(1, 4)} {r.choice([2027, 2028])}"
        rows = []
        for rep in self.reps():
            amt = r.randrange(250000, 1500000, 5000)
            self.quotas[(rep, q)] = amt
            rows.append([rep, r.choice(["West", "Central", "East", "EMEA", "APAC"]), q, amt])
        name = self.fname("quota_plan", "xlsx")
        txt = self.files.xlsx(name, {"Quotas": (["rep", "territory", "quarter", "quota"], rows)})
        self.say(f"Quota plan for {q}:\n\n{txt}", f"Got the {q} quotas for {len(rows)} reps.")
        for rep, terr, qq, amt in rows:
            self.fact(("quota", rep, qq), amt, f"What is {rep}'s quota for {qq}?", "table_lookup",
                      f"{name}, sheet Quotas (rep | territory | quarter | quota): " + md_row([rep, terr, qq, amt]))

    def upload_deck(self):
        r = self.rng
        win = r.randint(18, 41)
        top = sorted(self.opps.items(), key=lambda kv: -kv[1]["amount"])[:3]
        slides = [("Quarterly business review", [f"{a.company} · {self.DEPT}", date_str(r, 2026)]),
                  ("Results", [f"Win rate: {win}%", f"Pipeline coverage: {r.randint(2, 5)}.{r.randint(0, 9)}x", "Average cycle: "
                               f"{r.randint(40, 120)} days"]),
                  ("Top deals", [f"{o}: {v['account']}, {money(v['amount'])}, {v['stage']}" for o, v in top] or ["(none yet)"]),
                  ("Risks", [r.choice(CALL_FILLER) for _ in range(3)])]
        name = self.fname("qbr_deck", "pptx")
        txt = self.files.pptx(name, slides)
        self.say(f"Draft QBR deck for the leadership review:\n\n{txt}", f"Reviewed {name}: win rate {win}%, {len(top)} top deals listed.")
        self.fact(("winrate", name), f"{win}%", f"What win rate is shown in the QBR deck {name}?", "doc_fact", f"{name}, slide 2: Win rate: {win}%")

    def adjust(self):
        r = self.rng
        opts = [("stage", 4), ("amount", 4), ("close", 3)] if self.opps else []
        opts += ([("disc", 2), ("terms", 1)] if self.quotes else []) + [("reorg", 2)] + ([("flow", 1)] if len(self.flows["deal desk"]) < 10 else [])
        k = r.choices([o for o, _ in opts], weights=[w for _, w in opts])[0]
        if k in ("stage", "amount", "close"):
            o = r.choice(list(self.opps))
            v = self.opps[o]
            if k == "stage":
                v["stage"] = r.choice([s for s in self.STAGES if s != v["stage"]])
                msg = f"Update: {o} ({v['account']}) moved to {v['stage']}."
            elif k == "amount":
                v["amount"] = max(5000, v["amount"] + r.choice([-1, 1]) * r.randrange(5000, 80000, 500))
                msg = f"Scope change on {o} ({v['account']}): the amount is now {money(v['amount'])}."
            else:
                v["close"] = date_str(r)
                msg = f"{o} ({v['account']}) slipped; the new expected close date is {v['close']}."
            self.say(msg, "Updated the pipeline accordingly.")
            self.fact((k, o), v[k if k != "close" else "close"], None, "updated", msg)
        elif k == "disc":
            acct = r.choice(list(self.quotes))
            g = self.quotes[acct]
            g["disc"] = r.choice([d for d in [5, 8, 10, 12, 15, 18, 20, 25] if d != g["disc"]])
            msg = f"Deal desk approved a revised discount of {g['disc']}% for {acct}; please use that from now on."
            self.say(msg, f"Noted: {acct} discount is now {g['disc']}%.")
            self.fact(("disc", acct), f"{g['disc']}%", None, "updated", msg)
        elif k == "terms":
            acct = r.choice(list(self.quotes))
            g = self.quotes[acct]
            g["terms"] = r.choice([t for t in self.TERMS if t != g["terms"]])
            msg = f"{acct} negotiated different payment terms: {g['terms']}."
            self.say(msg, f"Updated {acct}'s payment terms to {g['terms']}.")
            self.fact(("terms", acct), g["terms"], None, "updated", msg)
        elif k == "reorg":
            self.reorg("Sales")
        else:
            self.change_flow("deal desk", self.DEALDESK_EXTRA)

    def grow_to(self, tokens):
        r = self.rng
        self.target = tokens
        if not self.people:
            self.start()
        while self.chars < tokens:
            x = r.random()
            if self.room() < 500:
                self.chat()
            elif x < 0.16:
                self.upload_pipeline()
            elif x < 0.28:
                self.upload_quote()
            elif x < 0.40:
                self.upload_call_notes()
            elif x < 0.46:
                self.upload_quota()
            elif x < 0.52:
                self.upload_deck()
            elif x < 0.80 and self.chars > 3000:
                self.adjust()
            else:
                self.chat()

    def calc_builders(self):
        def pipeline_sum(step):
            if len(self.opps) < 2:
                return None
            o1, o2 = sorted(self.rng.sample(list(self.opps), 2))
            if ("sum", o1, o2) in self.used:
                return None
            self.used.add(("sum", o1, o2))
            v1, v2 = self.opps[o1]["amount"], self.opps[o2]["amount"]
            stale = sorted({fmt(s + (v2 if x == o1 else v1)) for x in (o1, o2) for s in self.facts[("amount", x)]["stale"]} - {fmt(v1 + v2)})
            return {"type": "calculation", "format": "short", "question": f"What is the combined amount of {o1} and {o2}, with any changes since?",
                    "gold": [fmt(v1 + v2)], "stale": stale, "depth": 0.0,
                    "evidence": [self.facts[("amount", o1)]["ev"], self.facts[("amount", o2)]["ev"]]}
        return [pipeline_sum]

    def deliverable_builders(self):
        def csv_rows(step):
            if len(self.opps) < 3:
                return None
            ids = sorted(self.rng.sample(list(self.opps), 3))
            cols = ["opp_id", "stage", "amount", "close_date"]
            rows = {o: {"stage": self.opps[o]["stage"], "amount": fmt(self.opps[o]["amount"]), "close_date": self.opps[o]["close"]} for o in ids}
            stale = sorted({fmt(s) for o in ids for f in ("stage", "amount", "close") for s in self.facts[(f, o)]["stale"]})
            ev = [self.facts[(f, o)]["ev"] for o in ids for f in ("stage", "amount", "close")]
            return {"type": "deliverable", "format": "deliverable",
                    "question": f"I'm updating the forecast spreadsheet. Give me the current rows for {', '.join(ids)} as CSV with the header "
                                f"{','.join(cols)} (amount as a plain number). Only the CSV.",
                    "gold": [], "stale": stale, "depth": 0.0, "evidence": list(dict.fromkeys(ev)),
                    "deliverable": {"kind": "csv", "key": "opp_id", "columns": cols, "rows": rows}}

        def slide(step):
            if len(self.opps) < 3:
                return None
            top = sorted(self.opps.items(), key=lambda kv: -kv[1]["amount"])[:3]
            req = [x for o, v in top for x in (o, fmt(v["amount"]), v["stage"])]
            stale = sorted({fmt(s) for o, _ in top for f in ("amount", "stage") for s in self.facts[(f, o)]["stale"]} - set(req))
            ev = [self.facts[(f, o)]["ev"] for o, _ in top for f in ("amount", "stage")]
            return {"type": "deliverable", "format": "deliverable",
                    "question": "Write the three bullets for the 'Top deals' slide: our three largest open opportunities by current "
                                "amount, one bullet each with the opportunity id, amount and stage.",
                    "gold": [], "stale": stale, "depth": 0.0, "evidence": list(dict.fromkeys(ev)),
                    "deliverable": {"kind": "required", "required": req}}
        return [csv_rows, slide]

    def question_for(self, k):
        return {"amount": f"What is the current amount of opportunity {k[1]}?", "stage": f"What stage is opportunity {k[1]} in now?",
                "close": f"What is the expected close date of {k[1]} now?", "disc": f"What discount applies to {k[1]} now?",
                "terms": f"What payment terms apply to {k[1]} now?", "reports": f"Who does {k[1]} report to now?",
                "next": f"In the current {k[1]} process, which step comes right after \"{k[2]}\"?"}.get(k[0])


# ---------------------------------------------------------------------------------------------- Marketing
class Marketing(Conv):
    DEPT = "Marketing"
    CHANNELS = ["Paid search", "Paid social", "Email", "Events", "Content syndication", "Webinars", "Partner co-marketing"]
    AUDIENCES = ["IT leaders at mid-size companies", "Finance teams in healthcare", "Operations managers in logistics",
                 "Small-business owners", "Enterprise security teams"]
    REVIEW = ["Draft", "Peer edit", "Brand review", "Legal review", "Stakeholder sign-off", "Publish"]
    REVIEW_EXTRA = ["Accessibility check", "Localization review", "SEO review", "Product marketing check"]
    FONTS = ["Inter", "Source Sans 3", "IBM Plex Sans", "Nunito Sans", "Work Sans"]
    CHAT = [
        ("Give me three subject lines for a webinar invite about cutting cloud costs.",
         "1. \"Your cloud bill, 30% lighter: live walkthrough\"\n2. \"Where cloud spend hides (and how to find it)\"\n"
         "3. \"Join us: practical cloud cost cuts in 45 minutes\""),
        ("What's the difference between MQL and SQL, briefly?",
         "A marketing-qualified lead fits the profile and showed interest (downloads, visits); a sales-qualified lead has been "
         "checked by sales and has a real need, budget and timeline worth a sales conversation."),
        ("Rewrite: 'our product is the best and fastest in the market'.",
         "\"Teams switch to us for speed: most are live in under two weeks.\" (Specific beats superlative.)"),
        ("Outline a one-page launch brief.",
         "Goal and KPI; audience; key message and proof points; channels and budget; timeline with owners; assets needed; risks."),
        ("How do I explain attribution to the CFO in two sentences?",
         "Attribution assigns credit for a deal to the marketing touches that led to it, so we can see which spend produces "
         "pipeline. No model is perfect, so we compare a few and look for consistent winners."),
        ("What makes a good landing page headline?",
         "Say the outcome the visitor wants in their words, keep it under ten words, and back it with one line of proof underneath."),
        ("Give me a quick checklist before a webinar goes live.",
         "Speakers briefed and rehearsed; slides final with alt text; registration page and reminders tested; recording on; "
         "Q&A moderator assigned; follow-up email and recording link prepared."),
        ("How should we name UTM campaigns?",
         "Use lowercase and hyphens, one convention for everyone: source, medium, campaign-name-yyyy-mm, and content for the "
         "asset variant. Keep a shared sheet of the values."),
        ("Suggest a cadence for a five-email nurture series.",
         "Day 0 welcome and value; day 3 customer story; day 7 how-to; day 12 comparison or ROI; day 18 offer to talk. Stop on reply."),
    ]

    def __init__(self, seed, files_dir):
        super().__init__(seed, files_dir)
        self.campaigns = {}     # name -> fields
        self.brand = {}

    def start(self):
        self.org_chart("Marketing", ["CMO", "Director of Demand Generation", "Campaign Manager", "Content Strategist"])
        self.flow("content review", self.REVIEW)

    def new_campaign_name(self):
        r = self.rng
        return f"{r.choice(['Spring', 'Summer', 'Autumn', 'Winter', 'Q1', 'Q2', 'Q3', 'Q4'])} {r.choice(['Launch', 'Pipeline Push', 'Renewal Drive', 'Brand Lift', 'Partner Blitz', 'Webinar Series', 'Field Tour'])} {r.randint(2027, 2028)}"

    def upload_brief(self):
        r = self.rng
        name_c = self.new_campaign_name()
        if name_c in self.campaigns:
            return self.chat()
        chans = r.sample(self.CHANNELS, 4)
        shares = sorted([r.randint(10, 40) for _ in range(3)])
        shares = [shares[0], shares[1], shares[2], 100 - sum(shares)] if 100 - sum(shares) > 5 else [25, 25, 25, 25]
        g = {"budget": r.randrange(40000, 900000, 1000), "launch": date_str(r), "owner": self.person(), "cpl": r.randint(45, 320),
             "split": dict(zip(chans, shares)), "audience": r.choice(self.AUDIENCES)}
        self.campaigns[name_c] = g
        fn = self.fname("campaign_brief", "docx")
        blocks = [("p", f"Campaign: {name_c}. Owner: {g['owner']}. Audience: {g['audience']}."), ("h", "Budget"),
                  ("p", f"Total budget: {money(g['budget'])}. Target cost per lead: {money(g['cpl'])}. Launch date: {g['launch']}."),
                  ("table", (["Channel", "Share of budget"], [[c, f"{s}%"] for c, s in g["split"].items()]))]
        blocks += [("p", " ".join(r.choice(BRIEF_FILLER) for _ in range(r.randint(2, 4)))) for _ in range(max(1, min(r.randint(6, 16), self.room() // 90)))]
        txt = self.files.docx(fn, f"Campaign brief: {name_c}", blocks)
        self.say(f"Brief for {name_c}:\n\n{txt}", f"Filed the {name_c} brief: {money(g['budget'])}, launching {g['launch']}, owner {g['owner']}.")
        ev = f"{fn}: Total budget: {money(g['budget'])}. Target cost per lead: {money(g['cpl'])}. Launch date: {g['launch']}."
        self.fact(("budget", name_c), g["budget"], f"What is the total budget of the {name_c} campaign?", "doc_fact", ev)
        self.fact(("launch", name_c), g["launch"], f"When does the {name_c} campaign launch?", "doc_fact", ev)
        self.fact(("cowner", name_c), g["owner"], f"Who owns the {name_c} campaign?", "doc_fact", f"{fn}: Campaign: {name_c}. Owner: {g['owner']}.")
        top = max(g["split"], key=g["split"].get)
        self.fact(("topch", name_c), top, f"Which channel gets the largest share of the {name_c} budget?", "doc_fact",
                  [f"{fn} (Channel | Share of budget): " + md_row([c, f"{s}%"]) for c, s in g["split"].items()])

    def upload_report(self):
        r = self.rng
        if not self.campaigns:
            return self.upload_brief()
        rows = []
        week = r.randint(1, 48)
        for c in r.sample(list(self.campaigns), min(len(self.campaigns), r.randint(4, 12))):
            for ch in self.campaigns[c]["split"]:
                spend = r.randrange(2000, 120000, 100)
                leads = r.randint(10, 1500)
                rows.append([c, ch, spend, r.randint(20000, 2000000), leads, round(spend / max(1, leads))])
        weekly = [[f"W{week + i}", c, ch, r.randrange(500, 30000, 50), r.randint(1, 400)]
                  for c, ch, *_ in rows for i in range(r.randint(2, 4))]
        fn = self.fname("performance_report", "xlsx")
        head = ["campaign", "channel", "spend", "impressions", "leads", "cost_per_lead"]
        txt = self.files.xlsx(fn, {"Performance": (head, rows), "Weekly": (["week", "campaign", "channel", "spend", "leads"], weekly)})
        self.say(f"Monthly performance export:\n\n{txt}", f"Loaded {fn}: {len(rows)} campaign-channel rows.")
        for c, ch, spend, imp, leads, cpl in rows:
            self.fact(("leads", c, ch), leads, f"How many leads did {ch} produce for {c}, according to the latest performance report?",
                      "table_lookup", f"{fn}, sheet Performance ({' | '.join(head)}): " + md_row([c, ch, spend, imp, leads, cpl]))

    def upload_brand(self):
        r = self.rng
        self.brand = {"primary": "#%06X" % r.randint(0, 0xFFFFFF), "accent": "#%06X" % r.randint(0, 0xFFFFFF), "font": r.choice(self.FONTS),
                      "clear": r.choice([8, 12, 16, 24])}
        fn = self.fname("brand_guidelines", "pptx")
        slides = [("Brand guidelines", [f"{a.company}", "Version " + str(r.randint(2, 6)) + ".0"]),
                  ("Colour", [f"Primary: {self.brand['primary']}", f"Accent: {self.brand['accent']}", "Neutrals: #191919, #F5F5F5"]),
                  ("Typography", [f"Typeface: {self.brand['font']}", "Headlines bold, body regular"]),
                  ("Logo", [f"Clear space: {self.brand['clear']} px on every side", "Never stretch or recolour the logo"])]
        txt = self.files.pptx(fn, slides)
        self.say(f"Updated brand guidelines deck:\n\n{txt}", f"Got it: primary {self.brand['primary']}, typeface {self.brand['font']}.")
        self.fact(("primary",), self.brand["primary"], "What is our primary brand colour (hex)?", "doc_fact", f"{fn}, slide 2: Primary: {self.brand['primary']}")
        self.fact(("font",), self.brand["font"], "Which typeface do the brand guidelines specify?", "doc_fact", f"{fn}, slide 3: Typeface: {self.brand['font']}")

    def upload_calendar(self):
        r = self.rng
        if not self.campaigns:
            return self.upload_brief()
        rows = []
        for _ in range(max(10, min(r.randint(20, 60), self.room() // 40 // 2))):
            c = r.choice(list(self.campaigns))
            asset = f"{r.choice(['Blog post', 'Case study', 'Webinar', 'Email', 'Landing page', 'Video', 'One-pager', 'Social carousel'])} #{r.randint(100, 999)}"
            rows.append([date_str(r), asset, c, r.choice(self.CHANNELS), self.person(), r.choice(["Planned", "In progress", "In review", "Scheduled"])])
        fn = self.fname("content_calendar", "xlsx")
        head = ["date", "asset", "campaign", "channel", "owner", "status"]
        txt = self.files.xlsx(fn, {"Calendar": (head, rows)})
        self.say(f"Content calendar for the next two months:\n\n{txt}", f"Got {fn}: {len(rows)} scheduled assets.")
        for d, asset, c, ch, own, stt in rows:
            self.fact(("asset_owner", asset), own, f"Who owns {asset} on the content calendar?", "table_lookup",
                      f"{fn}, sheet Calendar ({' | '.join(head)}): " + md_row([d, asset, c, ch, own, stt]))

    def adjust(self):
        r = self.rng
        opts = [("budget", 4), ("launch", 3), ("cowner", 2)] if self.campaigns else []
        opts += [("reorg", 2)] + ([("primary", 1)] if self.brand else []) + ([("flow", 1)] if len(self.flows["content review"]) < 10 else [])
        k = r.choices([o for o, _ in opts], weights=[w for _, w in opts])[0]
        if k in ("budget", "launch", "cowner"):
            c = r.choice(list(self.campaigns))
            g = self.campaigns[c]
            if k == "budget":
                g["budget"] = max(10000, g["budget"] + r.choice([-1, 1]) * r.randrange(5000, 150000, 1000))
                msg = f"Finance reallocated funds: the {c} budget is now {money(g['budget'])}."
            elif k == "launch":
                g["launch"] = date_str(r)
                msg = f"The {c} launch moves to {g['launch']}."
            else:
                g["owner"] = self.person()
                msg = f"{g['owner']} is taking over {c} as campaign owner."
            self.say(msg, "Updated.")
            self.fact((k, c), g["budget" if k == "budget" else "launch" if k == "launch" else "owner"], None, "updated", msg)
        elif k == "primary":
            old = self.brand["primary"]
            self.brand["primary"] = "#%06X" % r.randint(0, 0xFFFFFF)
            msg = f"Brand refresh: the primary colour changes from {old} to {self.brand['primary']}, effective immediately."
            self.say(msg, f"Noted, primary colour is now {self.brand['primary']}.")
            self.fact(("primary",), self.brand["primary"], None, "updated", msg)
        elif k == "reorg":
            self.reorg("Marketing")
        else:
            self.change_flow("content review", self.REVIEW_EXTRA)

    def grow_to(self, tokens):
        r = self.rng
        self.target = tokens
        if not self.people:
            self.start()
        while self.chars < tokens:
            x = r.random()
            if self.room() < 500:
                self.chat()
            elif x < 0.26:
                self.upload_brief()
            elif x < 0.34:
                self.upload_report()
            elif x < 0.42:
                self.upload_calendar()
            elif x < 0.47 and not self.brand:
                self.upload_brand()
            elif x < 0.72 and self.chars > 3000:
                self.adjust()
            else:
                self.chat()

    def calc_builders(self):
        def budget_sum(step):
            if len(self.campaigns) < 2:
                return None
            c1, c2 = sorted(self.rng.sample(list(self.campaigns), 2))
            if ("sum", c1, c2) in self.used:
                return None
            self.used.add(("sum", c1, c2))
            v1, v2 = self.campaigns[c1]["budget"], self.campaigns[c2]["budget"]
            stale = sorted({fmt(s + (v2 if x == c1 else v1)) for x in (c1, c2) for s in self.facts[("budget", x)]["stale"]} - {fmt(v1 + v2)})
            return {"type": "calculation", "format": "short", "question": f"What is the combined budget of {c1} and {c2}, with any changes since?",
                    "gold": [fmt(v1 + v2)], "stale": stale, "depth": 0.0,
                    "evidence": [self.facts[("budget", c1)]["ev"], self.facts[("budget", c2)]["ev"]]}
        return [budget_sum]

    def deliverable_builders(self):
        def csv_rows(step):
            if len(self.campaigns) < 2:
                return None
            cs = sorted(self.rng.sample(list(self.campaigns), min(3, len(self.campaigns))))
            cols = ["campaign", "budget", "launch_date", "owner"]
            rows = {c: {"budget": fmt(self.campaigns[c]["budget"]), "launch_date": self.campaigns[c]["launch"], "owner": self.campaigns[c]["owner"]} for c in cs}
            stale = sorted({fmt(s) for c in cs for f in ("budget", "launch", "cowner") for s in self.facts[(f, c)]["stale"]})
            ev = [self.facts[(f, c)]["ev"] for c in cs for f in ("budget", "launch", "cowner")]
            return {"type": "deliverable", "format": "deliverable",
                    "question": f"Give me the current planning rows for {'; '.join(cs)} as CSV with the header {','.join(cols)} "
                                "(budget as a plain number). Only the CSV.",
                    "gold": [], "stale": stale, "depth": 0.0, "evidence": list(dict.fromkeys(ev)),
                    "deliverable": {"kind": "csv", "key": "campaign", "columns": cols, "rows": rows}}

        def styled_slide(step):
            if not self.brand or not self.campaigns:
                return None
            c = self.rng.choice(list(self.campaigns))
            g = self.campaigns[c]
            req = [self.brand["primary"], self.brand["font"], fmt(g["budget"]), g["launch"]]
            stale = sorted({fmt(s) for k in (("primary",), ("budget", c), ("launch", c)) for s in self.facts[k]["stale"]} - set(req))
            ev = [self.facts[("primary",)]["ev"], self.facts[("font",)]["ev"], self.facts[("budget", c)]["ev"], self.facts[("launch", c)]["ev"]]
            return {"type": "deliverable", "format": "deliverable",
                    "question": f"Spec a title slide announcing {c}: give the background colour (our current primary brand colour, hex), "
                                "the typeface, and two bullets with the campaign's current budget and launch date.",
                    "gold": [], "stale": stale, "depth": 0.0, "evidence": ev,
                    "deliverable": {"kind": "required", "required": req}}
        return [csv_rows, styled_slide]

    def question_for(self, k):
        return {"budget": f"What is the current budget of {k[1]}?", "launch": f"When does {k[1]} launch now?",
                "cowner": f"Who owns {k[1]} now?", "primary": "What is our primary brand colour now (hex)?",
                "reports": f"Who does {k[1]} report to now?",
                "next": f"In the current {k[1]} process, which step comes right after \"{k[2]}\"?"}.get(k[0])



# ---------------------------------------------------------------------------------------------- spec-driven verticals
class Spec(Conv):
    """A vertical described as data: entity tables (xlsx), per-entity documents (docx), an org chart, a process flow, chat.
    Each field: (column, generator(rng, conv) -> value, kind, question template, update template or None)."""
    SPEC = {}

    def __init__(self, seed, files_dir):
        super().__init__(seed, files_dir)
        self.rows = {}          # table -> {id: {col: value}}
        self.CHAT = self.SPEC["chat"]

    def start(self):
        sp = self.SPEC
        self.org_chart(sp["dept"], sp["titles"])
        self.flow(sp["flow"][0], sp["flow"][1])

    def table_upload(self, t):
        r = self.rng
        tab = self.rows.setdefault(t["name"], {})
        first = not tab
        if first or r.random() < 0.5:
            for _ in range(max(5, min(r.randint(t["n"][0], t["n"][1]), self.room() // (12 * len(t["fields"])) // 3))):
                eid = t["id"](r)
                tab[eid] = {f[0]: f[1](r, self) for f in t["fields"]}
        fn = self.fname(t["file"], "xlsx")
        head = [t["idcol"]] + [f[0] for f in t["fields"]]
        rows = [[eid] + [fmt(v[f[0]]) if isinstance(v[f[0]], int) else v[f[0]] for f in t["fields"]] for eid, v in sorted(tab.items())]
        txt = self.files.xlsx(fn, {t["sheet"]: (head, rows)})
        self.say(f"{t['intro']}{'' if first else ' (this replaces the earlier export)'}:\n\n{txt}", f"Loaded {fn}: {len(rows)} rows.")
        for row in rows:
            eid = row[0]
            ev = f"{fn}, sheet {t['sheet']} ({' | '.join(head)}): " + md_row(row)
            for f in t["fields"]:
                if f[3]:
                    self.fact((t["name"], f[0], eid), tab[eid][f[0]], f[3].format(id=eid), "table_lookup", ev)

    def doc_upload(self, d):
        r = self.rng
        ent = d["entity"](r, self)
        vals = {f[0]: f[1](r, self) for f in d["fields"]}
        self.rows.setdefault(d["name"], {})[ent] = vals
        fn = self.fname(d["file"], "docx")
        key = d["key_sentence"].format(ent=ent, **{k: (money(v) if k in d.get("money", ()) else fmt(v)) for k, v in vals.items()})
        blocks = [("p", d["opening"].format(ent=ent, company=a.company)), ("h", d["section"]), ("p", key)]
        blocks += [("p", " ".join(r.choice(d["filler"]) for _ in range(r.randint(2, 4)))) for _ in range(max(1, min(r.randint(5, 14), self.room() // 90)))]
        txt = self.files.docx(fn, d["title"].format(ent=ent), blocks)
        self.say(f"{d['intro'].format(ent=ent)}\n\n{txt}", d["ack"].format(ent=ent))
        for f in d["fields"]:
            if f[3]:
                self.fact((d["name"], f[0], ent), vals[f[0]], f[3].format(id=ent), "doc_fact", f"{fn}: {key}")

    def adjust(self):
        r = self.rng
        sp = self.SPEC
        opts = []
        for t in sp["tables"]:
            if self.rows.get(t["name"]):
                opts += [(t, f) for f in t["fields"] if f[4]]
        for d in sp["docs"]:
            if self.rows.get(d["name"]):
                opts += [(d, f) for f in d["fields"] if f[4]]
        x = r.random()
        if not opts or x < 0.12:
            return self.reorg(sp["dept"])
        if x < 0.18 and len(self.flows[sp["flow"][0]]) < 11:
            return self.change_flow(sp["flow"][0], sp["flow"][2])
        src, f = r.choice(opts)
        eid = r.choice(list(self.rows[src["name"]]))
        old = self.rows[src["name"]][eid][f[0]]
        new = f[1](r, self)
        for _ in range(5):
            if new != old:
                break
            new = f[1](r, self)
        self.rows[src["name"]][eid][f[0]] = new
        show = money(new) if f[2] == "money" else fmt(new)
        msg = f[4].format(id=eid, new=show, old=money(old) if f[2] == "money" else fmt(old))
        self.say(msg, f"Updated: {eid} {f[0].replace('_', ' ')} is now {show}.")
        self.fact((src["name"], f[0], eid), new, None, "updated", msg)

    def grow_to(self, tokens):
        r = self.rng
        sp = self.SPEC
        self.target = tokens
        if not self.people:
            self.start()
        while self.chars < tokens:
            x = r.random()
            if self.room() < 500:
                self.chat()
            elif x < 0.30:
                self.table_upload(r.choice(sp["tables"]))
            elif x < 0.50:
                self.doc_upload(r.choice(sp["docs"]))
            elif x < 0.78 and self.chars > 3000:
                self.adjust()
            else:
                self.chat()

    def calc_builders(self):
        def sum2(step):
            cands = [(t, f) for t in self.SPEC["tables"] for f in t["fields"] if f[2] in ("money", "int") and len(self.rows.get(t["name"], {})) >= 2]
            if not cands:
                return None
            t, f = self.rng.choice(cands)
            e1, e2 = sorted(self.rng.sample(list(self.rows[t["name"]]), 2))
            if ("sum", t["name"], f[0], e1, e2) in self.used:
                return None
            self.used.add(("sum", t["name"], f[0], e1, e2))
            k1, k2 = (t["name"], f[0], e1), (t["name"], f[0], e2)
            v1, v2 = self.facts[k1]["value"], self.facts[k2]["value"]
            stale = sorted({fmt(s + (v2 if k == k1 else v1)) for k in (k1, k2) for s in self.facts[k]["stale"]} - {fmt(v1 + v2)})
            return {"type": "calculation", "format": "short", "question": t["sum_q"].format(col=f[0].replace("_", " "), a=e1, b=e2),
                    "gold": [fmt(v1 + v2)], "stale": stale, "depth": 0.0, "evidence": [self.facts[k1]["ev"], self.facts[k2]["ev"]]}
        return [sum2]

    def deliverable_builders(self):
        def csv_rows(step):
            t = self.rng.choice(self.SPEC["tables"])
            tab = self.rows.get(t["name"], {})
            if len(tab) < 3:
                return None
            ids = sorted(self.rng.sample(list(tab), 3))
            cols = [t["idcol"]] + t["deliver"]
            rows = {i: {c: fmt(tab[i][c]) for c in t["deliver"]} for i in ids}
            stale = sorted({fmt(s) for i in ids for c in t["deliver"] for s in self.facts.get((t["name"], c, i), {"stale": []})["stale"]})
            ev = [self.facts[(t["name"], c, i)]["ev"] for i in ids for c in t["deliver"] if (t["name"], c, i) in self.facts]
            return {"type": "deliverable", "format": "deliverable",
                    "question": f"{t['deliver_q']} Give me the current rows for {', '.join(ids)} as CSV with the header {','.join(cols)} "
                                "(numbers as plain numbers). Only the CSV.",
                    "gold": [], "stale": stale, "depth": 0.0, "evidence": list(dict.fromkeys(ev)),
                    "deliverable": {"kind": "csv", "key": t["idcol"], "columns": cols, "rows": rows}}

        def summary(step):
            d = self.rng.choice(self.SPEC["docs"])
            tab = self.rows.get(d["name"], {})
            if not tab:
                return None
            ent = self.rng.choice(list(tab))
            fs = [f for f in d["fields"] if f[3]]
            req = [fmt(tab[ent][f[0]]) for f in fs]
            stale = sorted({fmt(s) for f in fs for s in self.facts[(d["name"], f[0], ent)]["stale"]} - set(req))
            return {"type": "deliverable", "format": "deliverable", "question": d["summary_q"].format(ent=ent),
                    "gold": [], "stale": stale, "depth": 0.0,
                    "evidence": list(dict.fromkeys(self.facts[(d["name"], f[0], ent)]["ev"] for f in fs)),
                    "deliverable": {"kind": "required", "required": req}}
        return [csv_rows, summary]

    def question_for(self, k):
        if k[0] == "reports":
            return f"Who does {k[1]} report to now?"
        if k[0] == "next":
            return f"In the current {k[1]} process, which step comes right after \"{k[2]}\"?"
        for t in self.SPEC["tables"] + self.SPEC["docs"]:
            if k[0] == t["name"]:
                f = next((f for f in t["fields"] if f[0] == k[1]), None)
                if f and f[3]:
                    return f[3].format(id=k[2]).replace("according to the latest", "now, according to the latest")
        return None


def g_money(lo, hi, step=500):
    return lambda r, c: r.randrange(lo, hi, step)


def g_int(lo, hi):
    return lambda r, c: r.randint(lo, hi)


def g_pick(xs):
    return lambda r, c: r.choice(xs)


def g_date(year=2027):
    return lambda r, c: date_str(r, year)


def g_person(r, c):
    return c.person()


def g_pct(lo, hi):
    return lambda r, c: f"{r.randint(lo, hi)}%"


GENERIC_FILLER = ["This document supersedes earlier drafts.", "Questions go to the owner listed above.",
                  "Figures are rounded to the nearest dollar.", "The appendix lists the assumptions used.",
                  "Changes after approval follow the change process.", "Confidential: internal use only."]


LEGALISH = ["Prices exclude applicable taxes.", "Services are delivered under the master agreement in force between the parties.",
            "Licences are subscription-based and renew annually unless cancelled with 60 days' notice.",
            "Implementation services are billed on completion of each milestone.", "Support hours are 24x7 for priority 1 issues."]
CALL_FILLER = ["They are consolidating three tools into one this year.", "Security review takes about four weeks on their side.",
               "They liked the reporting demo more than the dashboard demo.", "Budget is approved but not yet allocated.",
               "Their current contract with the incumbent ends in the second quarter.", "IT wants SSO from day one.",
               "The pilot team is in the Denver office.", "They asked for a reference in their industry.",
               "Procurement will want three quotes.", "The champion is new in the role and wants a quick win."]
BRIEF_FILLER = ["Creative should lead with the customer outcome, not the feature list.", "All assets need alt text.",
                "Landing pages go live one week before launch for QA.", "Sales gets a talk track and FAQ two weeks before launch.",
                "Reporting is weekly in the marketing channel.", "UTM parameters follow the standard naming convention."]


COST_CENTERS = [f"CC-{n}" for n in range(1100, 1990, 37)]
VENDORS_F = ["Brightwave Print", "Corvane Cloud", "Datastitch Labs", "Helixa Staffing", "Quillmark Legal", "Tessaline Travel",
             "Oakmont Facilities", "Pinecrest Catering", "Granite Security", "Juniper Telecom"]


class Finance(Spec):
    DEPT = "Finance"
    SPEC = {
        "dept": "Finance", "titles": ["CFO", "Controller", "FP&A Manager", "Senior Accountant"],
        "flow": ("month-end close", ["Sub-ledger close", "Bank reconciliations", "Accruals booked", "Intercompany eliminations",
                                     "Management review", "Period locked"],
                 ["Fixed-asset roll-forward", "Revenue cut-off check", "Flux analysis", "Audit committee preview"]),
        "tables": [
            {"name": "bva", "file": "budget_vs_actual", "sheet": "BvA", "idcol": "cost_center", "n": (8, 30),
             "id": lambda r: r.choice(COST_CENTERS), "intro": "Budget vs. actual by cost center",
             "fields": [("owner", g_person, "name", "Who owns cost center {id}?", "{id} has a new owner: {new} (was {old})."),
                        ("budget", g_money(20000, 900000, 1000), "money", "What is the budget of cost center {id}, according to the latest report?",
                         "Reforecast: the budget for {id} is now {new} (was {old})."),
                        ("actual", g_money(10000, 950000, 100), "money", "What are the actuals for cost center {id}, according to the latest report?", None)],
             "deliver": ["budget", "actual"], "deliver_q": "I'm building the variance slide.",
             "sum_q": "What is the combined {col} of {a} and {b}, with any changes since?"},
            {"name": "ap", "file": "ap_aging", "sheet": "AP aging", "idcol": "invoice", "n": (10, 40),
             "id": lambda r: f"INV-{r.randint(100000, 999999)}", "intro": "Accounts payable aging",
             "fields": [("vendor", g_pick(VENDORS_F), "text", "Which vendor issued invoice {id}?", None),
                        ("amount", g_money(800, 250000, 50), "money", "What is the amount of invoice {id}?", "Correction: invoice {id} amount is {new}, not {old}."),
                        ("due", g_date(), "date", "When is invoice {id} due?", "{id}: the vendor agreed to move the due date to {new}."),
                        ("status", g_pick(["Open", "Approved", "Scheduled", "Disputed", "On hold"]), "text", "What is the status of invoice {id}?",
                         "Status update: invoice {id} is now {new}.")],
             "deliver": ["amount", "due", "status"], "deliver_q": "Treasury wants the payment run list.",
             "sum_q": "What is the combined {col} of invoices {a} and {b}, with any corrections since?"},
        ],
        "docs": [
            {"name": "policy", "file": "expense_policy", "title": "Travel and expense policy: {ent}", "section": "Limits",
             "entity": lambda r, c: r.choice(["North America", "EMEA", "APAC", "LATAM"]) + " region",
             "opening": "This policy applies to all employees of {company} travelling on business in the {ent}.",
             "intro": "Here's the current expense policy for the {ent}:", "ack": "Filed the {ent} expense policy.",
             "key_sentence": "Hotel cap: {hotel} per night. Daily meal allowance: {meals}. Expenses above {approval} need VP approval.",
             "money": ("hotel", "meals", "approval"),
             "fields": [("hotel", g_money(140, 420, 5), "money", "What is the hotel cap per night for the {id}?", "Policy change for the {id}: the hotel cap is now {new} per night (was {old})."),
                        ("meals", g_money(45, 120, 5), "money", "What is the daily meal allowance for the {id}?", "Policy change for the {id}: the daily meal allowance is now {new}."),
                        ("approval", g_money(1000, 10000, 500), "money", "Above what amount do expenses need VP approval in the {id}?", "Policy change for the {id}: VP approval is now needed above {new}.")],
             "filler": GENERIC_FILLER + ["Receipts are required for every item above $25.", "Economy class is the default for flights under six hours."],
             "summary_q": "Write the three-line summary of the {ent} expense limits for the travel portal: hotel cap, daily meals, and the VP approval threshold, with the current amounts."},
        ],
        "chat": [("Explain accrual vs cash accounting to a new manager in two sentences.",
                  "Accrual accounting records revenue and costs when they are earned or incurred; cash accounting records them when money moves. "
                  "We report on accruals so that each month shows what actually happened in it."),
                 ("What's a flux analysis?", "A comparison of each account between two periods, explaining the changes above a threshold, so reviewers can see what moved and why."),
                 ("Draft a reminder to budget owners to submit reforecasts by Friday.",
                  "Reminder: Q3 reforecasts are due Friday at 5 pm. Please update your cost centers in the planning sheet and note anything above 10% variance."),
                 ("How should we treat a prepaid annual software subscription?", "Book it as a prepaid asset and expense one twelfth each month over the service period."),
                 ("Give me a checklist for a clean audit request list.", "Owner per item, due date, file naming convention, one shared folder, and a status column you update daily."),
                 ("What does DSO measure?", "Days sales outstanding: how many days, on average, customers take to pay; receivables divided by revenue, times days in the period.")],
    }


class HR(Spec):
    DEPT = "HR"
    ROLES = ["Account Executive", "Data Engineer", "Product Designer", "Support Specialist", "Financial Analyst", "Recruiter",
             "Site Reliability Engineer", "Marketing Manager", "Legal Counsel", "Customer Success Manager"]
    SPEC = {
        "dept": "People", "titles": ["Chief People Officer", "HR Business Partner", "Recruiting Lead", "People Operations Specialist"],
        "flow": ("hiring", ["Requisition approved", "Sourcing", "Phone screen", "Panel interview", "Offer approval", "Offer extended",
                            "Background check"], ["Take-home exercise", "Reference checks", "Compensation committee review", "Hiring manager debrief"]),
        "tables": [
            {"name": "reqs", "file": "headcount_plan", "sheet": "Requisitions", "idcol": "req_id", "n": (8, 30),
             "id": lambda r: f"REQ-{r.randint(1000, 9999)}", "intro": "Headcount plan export",
             "fields": [("role", g_pick(ROLES), "text", "What role is requisition {id} for?", None),
                        ("hiring_manager", g_person, "name", "Who is the hiring manager for {id}?", "{id} has a new hiring manager: {new}."),
                        ("band_max", g_money(60000, 260000, 1000), "money", "What is the top of the salary band for {id}?",
                         "Comp review: the salary band maximum for {id} is now {new} (was {old})."),
                        ("status", g_pick(["Open", "Interviewing", "Offer out", "On hold", "Filled"]), "text", "What is the status of {id}?",
                         "{id} status changed to {new}.")],
             "deliver": ["hiring_manager", "band_max", "status"], "deliver_q": "I'm preparing the weekly hiring update.",
             "sum_q": "What is the combined {col} of {a} and {b}, with any changes since?"},
        ],
        "docs": [
            {"name": "offer", "file": "offer_letter", "title": "Offer letter: {ent}", "section": "Compensation",
             "entity": lambda r, c: c.person(), "opening": "{company} is pleased to offer {ent} employment on the terms below.",
             "intro": "Final offer letter for {ent}:", "ack": "Filed {ent}'s offer letter.",
             "key_sentence": "Title: {title}. Base salary: {base} per year. Start date: {start}.", "money": ("base",),
             "fields": [("title", g_pick(ROLES), "text", "What title is in {id}'s offer letter?", None),
                        ("base", g_money(55000, 240000, 500), "money", "What base salary is in {id}'s offer?", "Revised offer: {id}'s base salary is now {new} (was {old})."),
                        ("start", g_date(), "date", "When does {id} start?", "{id}'s start date moved to {new}.")],
             "filler": GENERIC_FILLER + ["This offer is contingent on a background check.", "Benefits begin on the first day of employment."],
             "summary_q": "Draft the onboarding announcement line for {ent}: title, start date and base salary for the HRIS entry, with the current values."},
            {"name": "pto", "file": "leave_policy", "title": "Leave policy: {ent}", "section": "Entitlements",
             "entity": lambda r, c: r.choice(["United States", "Canada", "United Kingdom", "Germany", "Singapore"]),
             "opening": "This policy covers employees of {company} based in {ent}.", "intro": "Current leave policy for {ent}:", "ack": "Filed the {ent} leave policy.",
             "key_sentence": "Annual paid time off: {pto} days. Parental leave: {parental} weeks fully paid.",
             "fields": [("pto", g_int(15, 30), "int", "How many days of annual PTO do employees in {id} get?", "Policy update for {id}: annual PTO is now {new} days (was {old})."),
                        ("parental", g_int(6, 26), "int", "How many weeks of paid parental leave are there in {id}?", "Policy update for {id}: paid parental leave is now {new} weeks.")],
             "filler": GENERIC_FILLER + ["Unused days carry over up to five days.", "Leave requests go through the HR portal."],
             "summary_q": "Write the two-line leave summary for {ent} for the employee handbook, with the current PTO days and parental leave weeks."},
        ],
        "chat": [("Draft a friendly reminder about open enrollment closing Friday.", "Reminder: benefits open enrollment closes this Friday at 5 pm. Review your choices in the portal; if you do nothing, last year's elections carry over."),
                 ("What makes a structured interview fair?", "Same questions for every candidate, a scoring rubric agreed in advance, independent scores before the debrief, and notes tied to evidence."),
                 ("How should a manager handle a first performance conversation?", "Be specific about the gap, give examples, agree on what good looks like and by when, and follow up in writing."),
                 ("Give me three questions for a stay interview.", "1. What keeps you here? 2. What would make you consider leaving? 3. What's one thing we could change that would make your work better?"),
                 ("Rewrite: 'you didn't get the job because you were bad at the interview'.", "\"We've decided to move forward with other candidates whose experience more closely matches the role. Thank you for your time.\""),
                 ("What belongs in a 30-60-90 day onboarding plan?", "First 30: learn people, product and tools. Next 30: own small pieces of work. Last 30: deliver a measurable goal agreed with the manager.")],
    }


class Legal(Spec):
    DEPT = "Legal"
    LAWS = ["Delaware", "New York", "California", "England and Wales", "Ontario", "the Netherlands"]
    SPEC = {
        "dept": "Legal", "titles": ["General Counsel", "Senior Counsel", "Contracts Manager", "Paralegal"],
        "flow": ("contract review", ["Intake", "Triage", "First-pass review", "Negotiation", "Business approval", "Signature", "Filing"],
                 ["Privacy review", "Security addendum", "Export-control check", "Insurance certificate check"]),
        "tables": [
            {"name": "nda", "file": "nda_tracker", "sheet": "NDAs", "idcol": "nda_id", "n": (10, 35),
             "id": lambda r: f"NDA-{r.randint(1000, 9999)}", "intro": "NDA tracker export",
             "fields": [("counterparty", g_pick(ACCOUNTS), "text", "Who is the counterparty on {id}?", None),
                        ("type", g_pick(["Mutual", "One-way (we disclose)", "One-way (they disclose)"]), "text", "Is {id} mutual or one-way?", None),
                        ("expiry", g_date(2028), "date", "When does {id} expire?", "{id} was extended; it now expires on {new}."),
                        ("owner", g_person, "name", "Who owns {id} on our side?", "{id} has a new internal owner: {new}.")],
             "deliver": ["counterparty", "expiry", "owner"], "deliver_q": "I'm sending the NDA status to the deal team.",
             "sum_q": None},
            {"name": "matters", "file": "matter_tracker", "sheet": "Matters", "idcol": "matter", "n": (6, 20),
             "id": lambda r: f"M-{r.randint(2027000, 2027999)}", "intro": "Outside-counsel matter tracker",
             "fields": [("firm", g_pick(["Halloran & Petrov LLP", "Moreau Kowalczyk", "Ekström Partners", "Valdivia Ruiz LLP"]), "text", "Which firm handles matter {id}?", None),
                        ("budget", g_money(10000, 600000, 1000), "money", "What is the approved budget for matter {id}?", "The budget for matter {id} was raised to {new} (was {old})."),
                        ("status", g_pick(["Active", "Settlement talks", "Discovery", "Closed", "On hold"]), "text", "What is the status of matter {id}?", "Matter {id} status: {new}.")],
             "deliver": ["firm", "budget", "status"], "deliver_q": "Finance asked for the legal spend outlook.",
             "sum_q": "What is the combined approved {col} of matters {a} and {b}, with any changes since?"},
        ],
        "docs": [
            {"name": "contract", "file": "contract_summary", "title": "Contract summary: {ent}", "section": "Key terms",
             "entity": lambda r, c: r.choice(ACCOUNTS), "opening": "Summary of the master agreement between {company} and {ent}.",
             "intro": "Contract summary for {ent}:", "ack": "Filed the {ent} contract summary.",
             "key_sentence": "Liability cap: {cap}. Governing law: {law}. Termination for convenience: {notice} days' notice.", "money": ("cap",),
             "fields": [("cap", g_money(250000, 10000000, 50000), "money", "What is the liability cap in the {id} contract?", "Redline accepted: the {id} liability cap is now {new} (was {old})."),
                        ("law", g_pick(LAWS), "text", "Which law governs the {id} contract?", "Amendment: the {id} contract is now governed by the law of {new}."),
                        ("notice", g_int(30, 120), "int", "How many days' notice does termination for convenience need in the {id} contract?", "Amendment: termination for convenience under the {id} contract now needs {new} days' notice.")],
             "filler": GENERIC_FILLER + ["Neither party may assign the agreement without consent.", "Notices must be in writing to the addresses on file."],
             "summary_q": "Write the clause summary for the {ent} contract for the CRM: liability cap, governing law and termination notice, with the current terms."},
        ],
        "chat": [("Explain the difference between a mutual and a one-way NDA.", "A mutual NDA protects information both sides share; a one-way NDA protects only one side's disclosures. Use mutual when both will share confidential material."),
                 ("What's a reasonable first response to a vendor's limitation-of-liability clause?", "Ask for a mutual cap tied to fees paid in the last 12 months, with carve-outs for confidentiality breaches, IP infringement and data protection."),
                 ("Summarise 'indemnification' in plain English.", "One party promises to cover the other's losses from specific claims, for example if its product infringes someone's patent."),
                 ("How do I explain why legal needs two weeks?", "Most of the time goes to the other side's turnaround and internal approvals; we can go faster if the business owner joins the negotiation calls."),
                 ("What should a contract intake form ask?", "Counterparty, contract type, value, term, data involved, deadline, business owner, and whether it uses our paper or theirs."),
                 ("When does a contract need a privacy review?", "Whenever personal data is shared or processed, especially sensitive data or transfers across borders.")],
    }


class Success(Spec):
    DEPT = "Customer Success"
    SPEC = {
        "dept": "Customer Success", "titles": ["VP Customer Success", "CS Director", "Customer Success Manager", "Support Engineer"],
        "flow": ("escalation", ["Ticket triaged", "Support engineer assigned", "CSM notified", "Engineering engaged", "Fix verified",
                                "Customer confirmation", "Post-incident review"], ["Executive sponsor update", "Status page update", "Credit assessment"]),
        "tables": [
            {"name": "health", "file": "account_health", "sheet": "Accounts", "idcol": "account", "n": (8, 30),
             "id": lambda r: r.choice(ACCOUNTS), "intro": "Account health export",
             "fields": [("arr", g_money(12000, 1800000, 500), "money", "What is {id}'s ARR, according to the latest export?", "{id} expanded: ARR is now {new} (was {old})."),
                        ("csm", g_person, "name", "Who is the CSM for {id}?", "{id} is now covered by {new} as CSM."),
                        ("renewal", g_date(), "date", "When does {id} renew?", "{id}'s renewal date moved to {new}."),
                        ("health", g_int(20, 98), "int", "What is {id}'s health score, according to the latest export?", "{id}'s health score dropped to {new} after the outage.")],
             "deliver": ["arr", "csm", "renewal"], "deliver_q": "I'm building the renewal forecast.",
             "sum_q": "What is the combined {col} of {a} and {b}, with any changes since?"},
        ],
        "docs": [
            {"name": "esc", "file": "escalation_report", "title": "Escalation report: {ent}", "section": "Summary",
             "entity": lambda r, c: f"ESC-{r.randint(10000, 99999)}", "opening": "Escalation report prepared by {company} Customer Success for {ent}.",
             "intro": "Escalation report {ent}:", "ack": "Filed {ent}.",
             "key_sentence": "Severity: {sev}. Owner: {owner}. Root cause: {cause}. Target resolution: {target}.",
             "fields": [("sev", g_pick(["Sev 1", "Sev 2", "Sev 3"]), "text", "What severity is {id}?", "{id} was re-classified as {new}."),
                        ("owner", g_person, "name", "Who owns {id}?", "{id} now owned by {new}."),
                        ("cause", g_pick(["expired certificate", "database failover", "misconfigured SSO", "rate limiting", "storage latency", "bad deploy"]), "text", "What was the root cause of {id}?", "Post-incident review revised the root cause of {id}: {new}."),
                        ("target", g_date(), "date", "What is the target resolution date for {id}?", "{id}: target resolution moved to {new}.")],
             "filler": GENERIC_FILLER + ["The customer was updated every four hours.", "A credit request is under review."],
             "summary_q": "Write the status line for {ent} for the exec email: severity, owner, root cause and target resolution date, with the current values."},
        ],
        "chat": [("Draft a calm update to a customer during an outage.", "We're aware of the issue affecting your dashboards and our engineers are working on it now. Next update within the hour; your data is safe."),
                 ("What signals predict churn?", "Falling usage, a champion leaving, unresolved escalations, missed QBRs, and budget-cut news in the account."),
                 ("How do I structure a renewal conversation?", "Recap outcomes against their goals, show usage, address open issues, present the renewal with options, agree on next steps."),
                 ("Rewrite: 'that's not our problem, it's your config'.", "\"It looks like the configuration on your side is causing this; let's walk through it together and get it fixed.\""),
                 ("What goes in a success plan?", "The customer's goals, measurable outcomes, milestones with dates and owners, risks, and a review cadence."),
                 ("How often should a CSM meet a mid-size account?", "Monthly working check-ins and a quarterly business review, plus touchpoints around launches and renewals.")],
    }

VERTICALS = {"sales": Sales, "marketing": Marketing, "finance": Finance, "hr": HR, "legal": Legal, "success": Success}
SYSTEM = ("You are the {dept} assistant at {company}. You keep track of everything shared in this conversation (files, "
          "diagrams, changes, decisions) and answer precisely, using the latest version of any information.")

maxc = parse_len(a.max)
verts = list(VERTICALS) if a.vertical == "all" else a.vertical.split(",")
with open(a.out, "w") as fo:
    for vi, vname in enumerate(verts):
        cls = VERTICALS[vname]
        for seed in range(a.first_seed, a.first_seed + a.seeds):
            cid = f"workbench-{vname}-{seed}"
            c = cls(7000 + 100 * vi + seed, os.path.join(a.files_dir, cid) if a.files_dir else "")
            steps, done = [], 0
            for name, toks in STEPS:
                if toks > maxc:
                    break
                c.grow_to(int(toks * 0.96) - 900)
                new = c.turns[done:]
                done = len(c.turns)
                steps.append({"step": name, "target_tokens": toks, "chars": c.chars, "turns": new, "tasks": c.tasks(name, a.tasks_per_step)})
            fo.write(json.dumps({"cid": cid, "vertical": vname, "seed": 7000 + 100 * vi + seed,
                                 "system": SYSTEM.format(dept=cls.DEPT, company=a.company), "steps": steps}) + "\n")
            forms = {}
            for s in steps:
                for t in s["tasks"]:
                    forms[t["format"]] = forms.get(t["format"], 0) + 1
            print(f"{cid}: {len(steps)} steps, {len(c.turns)} messages, {c.chars / 1e3:.0f}K tokens, {c.nfile} files, task formats {forms}, "
                  f"{sum(1 for f in c.facts.values() if f['stale'])} updated facts")
