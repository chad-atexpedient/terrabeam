#!/usr/bin/env python3
"""staircase_gen.py -- the Staircase benchmark: one business conversation that grows, by back-and-forths, up to the model's
maximum context, with tasks at every step of the staircase.

The user is an operations manager working with an assistant over a long engagement: they upload files (vendor contracts,
inventory CSVs, budgets, meeting notes, project plans), ask for adjustments ("move the Hartwell renewal to March 31", a
revised inventory.csv), and keep working. At each step (8K, 16K, ... 3M tokens) the run pauses and asks tasks whose answers
are somewhere in the history: a contract term, a table cell, a value that was changed later (the latest one counts; the old
one is recorded as stale), a calculation across files with the latest values, a decision from a meeting. The tasks are side
questions: the history itself never contains them, so every step extends the previous one (a server keeps its prompt cache).

Output (one JSON line per conversation):
  {"cid", "seed", "system", "steps": [{"step": "8k", "target_tokens": N, "turns": [...new messages...],
                                       "tasks": [{"id", "type", "question", "gold": [..], "stale": [..], "depth": ..}]}]}
Token counts come from the model's tokenizer (--tokenizer tokenizer.json; +6 per message for the chat template); the runner
records the real prompt sizes. CSV text is ~1.6 characters per token against ~4.5 for prose, so sizes are measured, not guessed.

  python3 staircase_gen.py --out staircase.jsonl --tokenizer tokenizer.json --seeds 1 --max 3M
"""
import argparse
import json
import random

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--max", default="3M")
ap.add_argument("--first-seed", type=int, default=0)
ap.add_argument("--tasks-per-step", type=int, default=10)
ap.add_argument("--tokenizer", help="tokenizer.json of the model")
ap.add_argument("--tokenize-url", help="or a running llama.cpp server (its /tokenize): the served model's own token counts")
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
         ("1M", 1048576), ("2M", 2097152), ("3M", 3145728)]


def parse_len(s):
    s = s.strip().lower()
    return int(float(s[:-1]) * (1048576 if s.endswith("m") else 1024)) if s[-1] in "km" else int(s)


FIRST = ["Elif", "Tomasz", "Priya", "Mateo", "Saoirse", "Kwame", "Ingrid", "Rafael", "Yuki", "Amara", "Bastian", "Leila",
         "Nikolai", "Chioma", "Dmitri", "Marisol", "Henrik", "Aaliyah", "Corentin", "Wanjiru", "Olusegun", "Freya", "Tariq", "Linnea"]
LAST = ["Brennan", "Moreau", "Okafor", "Lindqvist", "Haddad", "Novak", "Castellanos", "Achterberg", "Mbeki", "Kowalczyk",
        "Fitzgerald", "Takahashi", "Valdivia", "Oyelaran", "Petrov", "Sandoval", "Ruiz", "Halloran", "Nakamura", "Ekström"]
_V1 = ["Hartwell", "Brightline", "Cobalt", "Meridian", "Northwind", "Quartz", "Ridgeway", "Solano", "Tidewater", "Vantage",
       "Alderbrook", "Kestrel", "Larkspur", "Oakmont", "Pinecrest", "Sable", "Granite", "Harbor", "Juniper", "Lumen", "Marlow",
       "Nimbus", "Orchard", "Pioneer", "Redwood", "Summit", "Thistle", "Upland", "Westgate", "Yarrow"]
_V2 = ["Logistics", "Software", "Facilities", "Freight", "Packaging", "Analytics", "Security", "Catering", "Energy", "Print",
       "Staffing", "Telecom", "Cleaning", "Insurance", "Legal", "Cloud", "Fleet", "Labs"]
VENDORS = [f"{x} {y}" for x in _V1 for y in _V2]
CITIES = ["Denver", "Rotterdam", "Austin", "Nairobi", "Lisbon", "Osaka", "Toronto", "Monterrey", "Gdansk", "Brisbane"]
ITEMS = ["pallet wrap", "label roll", "barcode scanner", "safety vest", "packing tape", "corrugated box (L)", "corrugated box (M)",
         "forklift battery", "hand truck", "shrink film", "void fill", "thermal printer", "zip ties", "box cutter", "work gloves",
         "dock bumper", "load bar", "stretch hood", "edge protector", "desiccant pack"]
DEPTS = ["Marketing", "Travel", "Facilities", "Engineering", "Support", "Sales", "Legal", "Training"]
PROJECTS = [f"{c} {p}" for c in ["Denver", "Rotterdam", "Austin", "Nairobi", "Lisbon", "Osaka", "Toronto", "Monterrey"]
            for p in ["warehouse migration", "ERP rollout", "carrier consolidation", "returns portal", "dock scheduling",
                      "cold-chain pilot", "label redesign", "inventory audit", "safety program", "yard automation"]]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]

# work talk between uploads: requests and the assistant's replies, long enough to read like a real working session
CHAT = [
    ("Can you draft a short email to the warehouse leads about the new dock schedule? Keep it friendly and under 150 words.",
     "Here's a draft:\n\nSubject: New dock schedule starting Monday\n\nHi all,\n\nStarting Monday we're moving to staggered dock "
     "windows so inbound and outbound loads stop competing for the same doors. Inbound trucks get doors 1-4 from 6:00 to 11:00, "
     "outbound gets doors 5-8 all day, and doors 1-4 switch to outbound after 11:00. Please brief your shift teams and flag any "
     "carrier that can't make its window by Friday so we can rebook them early.\n\nThanks for the flexibility,\nOperations"),
    ("What are good practices for running a cycle count without stopping picking?",
     "A few that work well:\n1. Count by zone on a rolling calendar, so each zone is frozen for under an hour.\n2. Count "
     "high-velocity SKUs more often (ABC classes: A weekly, B monthly, C quarterly).\n3. Block replenishment into a location "
     "while it is being counted, not picking from it; record picks during the count and reconcile after.\n4. Use blind counts "
     "(counters don't see the system quantity) and recount only variances above a threshold.\n5. Investigate root causes for "
     "repeated variances instead of just adjusting stock."),
    ("Summarize the pros and cons of moving our slotting to velocity-based in two short lists.",
     "Pros: shorter pick paths for fast movers; fewer touches per order; easier to staff peaks; better ergonomics when fast "
     "movers sit at waist height.\nCons: re-slotting labor every season; temporary confusion for pickers; needs reliable "
     "velocity data; slow movers can get buried in hard-to-reach locations."),
    ("Rewrite this sentence to sound more professional: 'the truck was late again and nobody told us'.",
     "\"The carrier missed its scheduled arrival again, and we did not receive advance notice of the delay.\""),
    ("Give me three agenda items for next week's vendor review.",
     "1. Service levels against contract (on-time %, damage rate, claims turnaround).\n2. Open invoices and disputed charges.\n"
     "3. Upcoming changes: peak-season capacity, rate adjustments, and renewal timelines."),
    ("How should I phrase a request for a rate freeze without sounding confrontational?",
     "Try: \"Given our volume commitment for the coming year, we'd like to discuss keeping current rates in place through the "
     "renewal period. Could we review options together next week?\" It anchors on the value you bring and invites a "
     "conversation instead of making a demand."),
    ("Explain the difference between FIFO and FEFO for the new hires, in plain words.",
     "FIFO (first in, first out) ships the stock that arrived first. FEFO (first expired, first out) ships the stock that "
     "expires first, even if it arrived later. For anything with a shelf life, FEFO protects you from writing off expired "
     "goods; for everything else FIFO is simpler."),
    ("Turn these notes into a polite reminder: invoices due Friday, missing PO numbers block payment.",
     "Friendly reminder: invoices for this cycle are due by Friday. Please make sure each invoice includes its PO number; "
     "invoices without one can't be matched and will be held until the PO is added. Thank you!"),
]

FILLER = [
    "The team reviewed the open items in order and agreed to keep the existing process where it works.",
    "Several participants noted that the current reporting cadence is adequate for day-to-day decisions.",
    "Questions about tooling were deferred until the vendor shares its updated roadmap.",
    "It was noted that the handoff between shifts remains the main source of avoidable errors.",
    "Feedback from the floor suggests the new labels are easier to scan in low light.",
    "Discussion of the training backlog was brief; the plan from last month still stands.",
    "No objections were raised to the proposed changes to the escalation path.",
    "The group asked for clearer ownership of exceptions that span two departments.",
    "Attendance at the safety refresher was good, with make-up sessions scheduled for absentees.",
    "A short demo of the new dashboard was well received, with minor requests for filters.",
]


def money(x):
    return f"${x:,.0f}"


def date_str(rng, year=2027):
    return f"{rng.choice(MONTHS)} {rng.randint(1, 28)}, {year}"


class Conv:
    """The growing conversation, its facts (latest value + earlier values) and task makers."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.turns = []          # all messages so far
        self.chars = 0           # position, in tokens (named chars for history)
        self.target = 0          # the current step's size
        self.facts = {}          # key -> {"value", "stale": [...], "pos": chars when introduced, "q": question template}
        self.contracts = {}      # vendor -> fields
        self.inventory = {}      # (sku, city) -> qty   (latest version)
        self.inv_versions = 0
        self.budgets = {}        # (dept, quarter) -> amount
        self.decisions = []      # (project, owner, deadline, date)
        self.used_tasks = set()
        self.chat_i = 0

    def say(self, user, assistant):
        for role, text in (("user", user), ("assistant", assistant)):
            self.turns.append({"role": role, "content": text})
            self.chars += ntok(text)

    def room(self):
        """tokens left in the current step"""
        return max(0, self.target - self.chars)

    def person(self):
        return f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}"

    def fact(self, key, value, question, kind, ev):
        """ev: the statement that holds this value (the oracle arm hands exactly this to the model)"""
        f = self.facts.get(key)
        if f:
            if str(f["value"]) != str(value):
                f["stale"].append(f["value"])
            f["value"] = value
            f["ev"] = ev
            f["updated_pos"] = self.chars
        else:
            self.facts[key] = {"value": value, "stale": [], "pos": self.chars, "q": question, "kind": kind, "ev": ev}

    # ------------------------------------------------------------------ uploads
    def upload_contract(self):
        free = [v for v in VENDORS if v not in self.contracts]
        if not free:
            return self.upload_meeting()
        v = self.rng.choice(free)
        r = self.rng
        c = {"rep": self.person(), "fee": r.randrange(4000, 40000, 50), "renewal": date_str(r), "notice": r.choice([30, 45, 60, 90]),
             "sla": r.choice(["99.5%", "99.7%", "99.9%", "99.95%"]), "penalty": f"{r.choice([2, 3, 4, 5, 6, 8])}%",
             "law": r.choice(["Colorado", "Delaware", "New York", "Ontario", "the Netherlands", "Texas"])}
        self.contracts[v] = c
        clauses = []
        n = max(4, min(r.randint(18, 40), self.room() // 160))
        for i in range(1, n + 1):
            clauses.append(f"{i}. " + " ".join(r.choice(FILLER) for _ in range(r.randint(2, 5))))
        key_clauses = [
            f"Account representative. {v} assigns {c['rep']} as the dedicated account representative for the Customer.",
            f"Fees. The Customer shall pay a monthly service fee of {money(c['fee'])}, invoiced on the first business day of each month.",
            f"Term and renewal. This Agreement renews on {c['renewal']} unless either party gives written notice at least {c['notice']} days before that date.",
            f"Service levels. {v} commits to {c['sla']} monthly availability of the contracted services.",
            f"Service credits. For each full percentage point below the committed availability, the Customer receives a credit of {c['penalty']} of that month's fee.",
            f"Governing law. This Agreement is governed by the laws of {c['law']}.",
        ]
        for kc in key_clauses:
            clauses.insert(r.randint(0, len(clauses)), kc)
        doc = f"MASTER SERVICES AGREEMENT\nBetween {v} (\"Provider\") and Arcwell Distribution (\"Customer\")\n\n" + "\n\n".join(clauses)
        self.say(f"Uploading the {v} contract so you have it on file:\n\n{doc}\n\nPlease keep track of the key terms.",
                 f"Got it, I've read the {v} agreement. Key terms: monthly fee {money(c['fee'])}, renewal on {c['renewal']} "
                 f"({c['notice']} days' notice), {c['sla']} availability with {c['penalty']} credits per point, account rep "
                 f"{c['rep']}, governed by the laws of {c['law']}.")
        self.fact(("fee", v), c["fee"], f"What is the monthly fee in the {v} contract?", "doc_fact", f"{v} contract: {key_clauses[1]}")
        self.fact(("renewal", v), c["renewal"], f"On what date does the {v} contract renew?", "doc_fact", f"{v} contract: {key_clauses[2]}")
        self.fact(("rep", v), c["rep"], f"Who is our account representative at {v}?", "doc_fact", f"{v} contract: {key_clauses[0]}")
        self.fact(("penalty", v), c["penalty"], f"What service credit does the {v} contract give per percentage point below its availability commitment?", "doc_fact", f"{v} contract: {key_clauses[4]}")

    def upload_inventory(self):
        r = self.rng
        first = not self.inventory
        if not first and r.random() < 0.7:
            return self.inventory_corrections()
        if first:
            # ~25 tokens a row: at most a third of the room left, 40-120 SKUs
            n_sku = max(20, min(r.randint(40, 120), self.room() // 25 // 3 // 3))
            skus = [f"SKU-{r.randint(1000, 9999)}" for _ in range(n_sku)]
            for s in skus:
                for city in r.sample(CITIES, r.randint(2, 5)):
                    self.inventory[(s, city)] = r.randint(0, 2500)
        else:
            for k in r.sample(list(self.inventory), max(3, len(self.inventory) // 25)):
                self.inventory[k] = r.randint(0, 2500)
        self.inv_versions += 1
        items = {}
        rowtext = {}
        rows = ["sku,item,warehouse,qty_on_hand,unit_cost,reorder_point"]
        for (s, city), q in sorted(self.inventory.items()):
            items.setdefault(s, r.choice(ITEMS))
            row = f"{s},{items[s]},{city},{q},{r.randint(1, 400)}.{r.randint(0, 99):02d},{r.randint(50, 600)}"
            rows.append(row)
            rowtext[(s, city)] = row
        name = "inventory.csv" if first else f"inventory_rev{self.inv_versions}.csv"
        msg = (f"Here is {name} from the WMS export:\n\n" + "\n".join(rows) +
               ("\n\nThis is the current stock picture." if first else "\n\nThis revision replaces the earlier inventory file; use these numbers from now on."))
        self.say(msg, f"Thanks, {name} is loaded ({len(rows) - 1} rows across {len(set(c for _, c in self.inventory))} warehouses)."
                      + ("" if first else " I'll treat this revision as the current stock."))
        for (s, city), q in self.inventory.items():
            self.fact(("inv", s, city), q, f"How many units of {s} are on hand in the {city} warehouse, according to the latest inventory?", "table_lookup",
                      f"{name} (sku,item,warehouse,qty_on_hand,unit_cost,reorder_point): {rowtext[(s, city)]}")

    def inventory_corrections(self):
        r = self.rng
        keys = r.sample(list(self.inventory), min(len(self.inventory), r.randint(3, 10)))
        lines = []
        for k in keys:
            old, new = self.inventory[k], r.randint(0, 2500)
            self.inventory[k] = new
            lines.append(f"- {k[0]} in {k[1]}: {new} on hand (the file said {old})")
            self.fact(("inv",) + k, new, None, "updated", f"Inventory correction from the cycle count: {k[0]} in {k[1]}: {new} on hand (the file said {old})")
        self.say("The cycle count found corrections to the inventory, please apply them:\n" + "\n".join(lines),
                 f"Applied {len(lines)} inventory corrections; those quantities replace the ones in the file.")

    def upload_budget(self):
        r = self.rng
        q = f"Q{r.randint(1, 4)} {r.choice([2026, 2027, 2028])}"
        lines = []
        for d in DEPTS:
            amt = r.randrange(5000, 250000, 500)
            self.budgets[(d, q)] = amt
            lines.append(f"| {d} | {q} | {money(amt)} | " + r.choice(["approved", "pending review", "approved with conditions"]) + " |")
            self.fact(("budget", d, q), amt, f"What is the {q} budget for {d}?", "table_lookup", f"Budget sheet for {q} (Department | Quarter | Amount | Status): {lines[-1]}")
        notes = "\n".join("- " + r.choice(FILLER) for _ in range(max(2, min(r.randint(6, 20), self.room() // 25))))
        self.say(f"Budget sheet for {q}:\n\n| Department | Quarter | Amount | Status |\n|---|---|---|---|\n" + "\n".join(lines) +
                 f"\n\nNotes from finance:\n{notes}", f"Noted the {q} budget across {len(DEPTS)} departments.")

    def upload_meeting(self):
        r = self.rng
        when = date_str(r, 2026)
        attendees = ", ".join(self.person() for _ in range(r.randint(4, 9)))
        proj = r.choice([p for p in PROJECTS if ("owner", p) not in self.facts] or PROJECTS)
        owner, deadline = self.person(), date_str(r)
        self.decisions.append((proj, owner, deadline, when))
        body = "\n".join(r.choice(FILLER) for _ in range(max(4, min(r.randint(15, 60), self.room() // 20))))
        decision = f"DECISION: {owner} owns the {proj}; target completion {deadline}."
        lines = body.split("\n")
        lines.insert(r.randint(0, len(lines)), decision)
        self.say(f"Meeting notes, {when} (attendees: {attendees}):\n\n" + "\n".join(lines),
                 f"Thanks. Recorded: {owner} owns the {proj}, target {deadline}.")
        self.fact(("owner", proj), owner, f"Who owns the {proj}?", "decision", f"Meeting notes, {when}: {decision}")
        self.fact(("deadline", proj), deadline, f"What is the target completion date for the {proj}?", "decision", f"Meeting notes, {when}: {decision}")

    def upload_po(self):
        r = self.rng
        v = r.choice(list(self.contracts) or VENDORS)
        po = f"PO-{r.randint(10000, 99999)}"
        lines, total = [], 0
        for _ in range(r.randint(3, 12)):
            qty, price = r.randint(5, 900), r.randint(3, 900)
            total += qty * price
            lines.append(f"| {r.choice(ITEMS)} | {qty} | {money(price)} | {money(qty * price)} |")
        due = date_str(r)
        self.say(f"Attaching purchase order {po} to {v}:\n\n| Item | Qty | Unit price | Line total |\n|---|---|---|---|\n" +
                 "\n".join(lines) + f"\n\nOrder total: {money(total)}. Requested delivery: {due}. Ship to: {r.choice(CITIES)} warehouse.",
                 f"Filed {po} to {v}: {money(total)}, delivery requested for {due}.")
        ack = f"Filed {po} to {v}: {money(total)}, delivery requested for {due}."
        self.fact(("po_total", po), total, f"What is the order total of purchase order {po}?", "doc_fact", ack)
        self.fact(("po_due", po), due, f"What delivery date was requested on purchase order {po}?", "doc_fact", ack)

    # ------------------------------------------------------------------ adjustments
    def adjust(self):
        r = self.rng
        opts = []
        if self.contracts:
            opts += ["fee", "renewal", "rep"]
        if self.budgets:
            opts.append("budget")
        if self.decisions:
            opts.append("owner")
        if self.inventory:
            opts.append("inventory")
        if not opts:
            return self.upload_contract()
        k = r.choice(opts)
        if k == "fee":
            v = r.choice(list(self.contracts))
            new = self.contracts[v]["fee"] + r.choice([-1, 1]) * r.randrange(250, 4000, 50)
            self.contracts[v]["fee"] = new
            self.say(f"Update on {v}: we renegotiated, the monthly fee is now {money(new)} starting next invoice.",
                     f"Updated: {v} monthly fee is now {money(new)}.")
            self.fact(("fee", v), new, None, "updated", self.turns[-2]["content"])
        elif k == "renewal":
            v = r.choice(list(self.contracts))
            new = date_str(r)
            self.contracts[v]["renewal"] = new
            self.say(f"Please change the renewal date in the {v} contract to {new}; legal signed the amendment.",
                     f"Done, the {v} renewal date is now {new}.")
            self.fact(("renewal", v), new, None, "updated", self.turns[-2]["content"])
        elif k == "rep":
            v = r.choice(list(self.contracts))
            new = self.person()
            self.contracts[v]["rep"] = new
            self.say(f"Heads up: {v} replaced our account rep. The new rep is {new}.", f"Noted, {new} is our new rep at {v}.")
            self.fact(("rep", v), new, None, "updated", self.turns[-2]["content"])
        elif k == "budget":
            d, q = r.choice(list(self.budgets))
            new = self.budgets[(d, q)] + r.choice([-1, 1]) * r.randrange(1000, 30000, 500)
            self.budgets[(d, q)] = new
            self.say(f"Finance adjusted the {q} {d} budget to {money(new)}. Please use that figure.",
                     f"Updated the {q} {d} budget to {money(new)}.")
            self.fact(("budget", d, q), new, None, "updated", self.turns[-2]["content"])
        elif k == "owner":
            proj, _, deadline, when = r.choice(self.decisions)
            new = self.person()
            self.say(f"Change of plan on the {proj}: {new} takes over ownership.", f"Got it, {new} now owns the {proj}.")
            self.fact(("owner", proj), new, None, "updated", self.turns[-2]["content"])
        else:
            self.upload_inventory()

    def chat(self):
        u, t = CHAT[self.chat_i % len(CHAT)]
        self.chat_i += 1
        self.say(u, t)

    def grow_to(self, tokens):
        r = self.rng
        self.target = tokens
        while self.chars < tokens:
            x = r.random()
            if self.room() < 400:
                self.chat()
            elif x < 0.18:
                self.upload_contract()
            elif x < 0.26 and self.chars > 4000 and (self.inventory or self.room() > 3000):
                self.upload_inventory()
            elif x < 0.32:
                self.upload_budget()
            elif x < 0.42:
                self.upload_po()
            elif x < 0.58:
                self.upload_meeting()
            elif x < 0.72 and self.chars > 4000:
                self.adjust()
            else:
                self.chat()

    # ------------------------------------------------------------------ tasks
    def tasks(self, step, n):
        """n tasks for this step: spread over the history (early / middle / recent), updated facts included, plus
        calculations across files with the latest values."""
        r = self.rng
        out = []
        pool = [(k, f) for k, f in self.facts.items() if f["q"] or f["stale"]]
        def pick(cond, how_many, kind):
            cands = [(k, f) for k, f in pool if cond(f) and (step, k) not in self.used_tasks]
            r.shuffle(cands)
            for k, f in cands[:how_many]:
                q = f["q"] or self.question_for(k)
                if not q:
                    continue
                depth = f["pos"] / max(1, self.chars)
                out.append({"id": f"{step}-{len(out)}", "type": "updated" if f["stale"] else f["kind"], "question": q,
                            "gold": [self.fmt(f["value"])], "stale": [self.fmt(s) for s in f["stale"]], "depth": round(depth, 3),
                            "evidence": [f["ev"]]})
                self.used_tasks.add((step, k))
        third = self.chars / 3
        pick(lambda f: f["stale"], 2, "updated")
        pick(lambda f: not f["stale"] and f["kind"] != "decision" and f["pos"] < third, 2, "early")
        pick(lambda f: not f["stale"] and f["kind"] != "decision" and third <= f["pos"] < 2 * third, 1, "middle")
        pick(lambda f: not f["stale"] and f["kind"] != "decision" and f["pos"] >= 2 * third, 1, "recent")
        pick(lambda f: not f["stale"] and f["kind"] == "decision", 1, "decision")
        pick(lambda f: not f["stale"] and f["kind"] == "table_lookup", 1, "table")
        # calculations across two contracts with the latest values (each pair once per conversation)
        vs = list(self.contracts)
        tries = 0
        while len(out) < n and len(vs) >= 2 and tries < 50:
            tries += 1
            v1, v2 = sorted(r.sample(vs, 2))
            if ("pair", v1, v2) in self.used_tasks:
                continue
            self.used_tasks.add(("pair", v1, v2))
            total = self.contracts[v1]["fee"] + self.contracts[v2]["fee"]
            stale = []
            for v in (v1, v2):
                for st in self.facts[("fee", v)]["stale"]:
                    other = v2 if v == v1 else v1
                    stale.append(self.fmt(st + self.contracts[other]["fee"]))
            out.append({"id": f"{step}-{len(out)}", "type": "calculation",
                        "question": f"What is the combined monthly fee of the {v1} and {v2} contracts, with any changes we made since?",
                        "gold": [self.fmt(total)], "stale": stale, "depth": round(min(self.facts[("fee", v1)]["pos"], self.facts[("fee", v2)]["pos"]) / self.chars, 3),
                        "evidence": [self.facts[("fee", v1)]["ev"], self.facts[("fee", v2)]["ev"]]})
        # fill: more facts from anywhere
        pick(lambda f: True, n - len(out), "any")
        return out[:n]

    def question_for(self, k):
        if k[0] == "fee":
            return f"What is the monthly fee in the {k[1]} contract?"
        if k[0] == "renewal":
            return f"On what date does the {k[1]} contract renew?"
        if k[0] == "rep":
            return f"Who is our account representative at {k[1]}?"
        if k[0] == "budget":
            return f"What is the {k[2]} budget for {k[1]}?"
        if k[0] == "owner":
            return f"Who owns the {k[1]}?"
        return None

    @staticmethod
    def fmt(v):
        return f"{v:,}" if isinstance(v, int) else str(v)


SYSTEM = ("You are the operations assistant for Arcwell Distribution. You keep track of everything shared in this "
          "conversation (files, changes, decisions) and answer precisely, using the latest version of any information.")

maxc = parse_len(a.max)
with open(a.out, "w") as fo:
    for seed in range(a.first_seed, a.first_seed + a.seeds):
        c = Conv(1000 + seed)
        steps = []
        done = 0
        for name, toks in STEPS:
            if toks > maxc:
                break
            c.grow_to(int(toks * 0.96) - 600)      # room for the system prompt, the task, the injected excerpts and the answer
            new = c.turns[done:]
            done = len(c.turns)
            steps.append({"step": name, "target_tokens": toks, "chars": c.chars, "turns": new, "tasks": c.tasks(name, a.tasks_per_step)})
        fo.write(json.dumps({"cid": f"staircase-{seed}", "seed": 1000 + seed, "system": SYSTEM, "steps": steps}) + "\n")
        print(f"staircase-{seed}: {len(steps)} steps, {len(c.turns)} messages, {c.chars / 1e6:.2f}M tokens, "
              f"{sum(len(s['tasks']) for s in steps)} tasks, {sum(1 for f in c.facts.values() if f['stale'])} updated facts")
