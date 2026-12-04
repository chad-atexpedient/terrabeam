#!/usr/bin/env python3
"""staircase_msp_gen.py -- Staircase-MSP: the Staircase benchmark themed on a managed-service / IaaS provider.

Same machinery as staircase_gen.py (one conversation that grows by back-and-forths to the model's maximum context, ten side
tasks per step, the evidence for every task, sizes measured with the model's tokenizer), same output format and task types,
so staircase_client.py runs and scores it unchanged. The user is a technical account manager / service-desk engineer at a
provider working with an assistant over a long engagement across several customer tenants: they paste managed-service
agreements, VM inventory exports and their revisions, firewall policy exports, CAB (change advisory board) notes, incident
tickets with log excerpts, and resize / reschedule / reassign updates, and keep asking for help.

  task type      MSP content
  doc_fact       agreement terms (monthly recurring charge, P1 response, RPO, TAM, renewal), incident facts (owner, KB, VM)
  table_lookup   VM inventory cells (vCPU, RAM, cluster, IP), firewall rule ports
  updated        resized VMs, renegotiated charges, new TAMs, changed rules, rescheduled changes, reassigned incidents
  decision       CAB decisions (implementer, change window)
  calculation    combined monthly charge of two tenants' agreements; combined vCPUs of two VMs, each with later changes

All names, companies, addresses and identifiers are fictional (the provider is named with --provider, default
"Northgate Cloud"); the log lines are synthetic, in the formats of real ESXi / AHV / firewall logs.

  python3 staircase_msp_gen.py --out staircase_msp.jsonl --tokenizer tokenizer.json --seeds 1 --max 1M
"""
import argparse
import json
import random

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--max", default="1M")
ap.add_argument("--first-seed", type=int, default=0)
ap.add_argument("--tasks-per-step", type=int, default=10)
ap.add_argument("--provider", default="Northgate Cloud", help="the (fictional) provider's name")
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

P = a.provider
STEPS = [("8k", 8192), ("16k", 16384), ("32k", 32768), ("64k", 65536), ("128k", 131072), ("256k", 262144), ("512k", 524288),
         ("1M", 1048576), ("2M", 2097152), ("3M", 3145728)]


def parse_len(s):
    s = s.strip().lower()
    return int(float(s[:-1]) * (1048576 if s.endswith("m") else 1024)) if s[-1] in "km" else int(s)


FIRST = ["Elif", "Tomasz", "Priya", "Mateo", "Saoirse", "Kwame", "Ingrid", "Rafael", "Yuki", "Amara", "Bastian", "Leila",
         "Nikolai", "Chioma", "Dmitri", "Marisol", "Henrik", "Aaliyah", "Corentin", "Wanjiru", "Olusegun", "Freya", "Tariq", "Linnea"]
LAST = ["Brennan", "Moreau", "Okafor", "Lindqvist", "Haddad", "Novak", "Castellanos", "Achterberg", "Mbeki", "Kowalczyk",
        "Fitzgerald", "Takahashi", "Valdivia", "Oyelaran", "Petrov", "Sandoval", "Ruiz", "Halloran", "Nakamura", "Ekström"]
_C1 = ["Hartwell", "Brightline", "Cobalt", "Meridian", "Northwind", "Quartz", "Ridgeway", "Solano", "Tidewater", "Vantage",
       "Alderbrook", "Kestrel", "Larkspur", "Oakmont", "Pinecrest", "Sable", "Granite", "Harbor", "Juniper", "Lumen", "Marlow"]
_C2 = ["Health", "Logistics", "Credit Union", "Manufacturing", "Law Group", "Foods", "Insurance", "Schools", "Retail",
       "Engineering", "Media", "Energy", "Biotech", "Hotels", "Transit"]
CUSTOMERS = [f"{x} {y}" for x in _C1 for y in _C2]
SITES = ["DEN1", "CHI2", "CLE1", "PHX1", "BOS2", "ATL1", "SEA1", "DAL3"]
OSES = ["Windows Server 2022", "Windows Server 2019", "Ubuntu 24.04", "RHEL 9.4", "Rocky Linux 9", "Debian 12"]
ROLES = ["sql", "app", "web", "dc", "file", "rds", "api", "etl", "erp", "mq", "bi", "ftp", "vdi", "log", "jump"]
POLICIES = ["Gold", "Silver", "Bronze"]
SERVICES = [("HTTPS", 443), ("HTTPS-alt", 8443), ("SSH", 22), ("RDP", 3389), ("SQL", 1433), ("PostgreSQL", 5432),
            ("SMTP", 587), ("LDAPS", 636), ("SFTP", 2222), ("app", 8080), ("metrics", 9100), ("syslog", 6514)]
CHANGE_KINDS = ["patch the ESXi hosts in {cl}", "upgrade AOS on {cl}", "replace the failed NIC on {host}",
                "expand the datastore on {cl}", "rotate certificates on the {cust} edge firewall",
                "migrate {vm} to {cl}", "enable MFA on the {cust} jump host", "update the {cust} backup policy to {pol}",
                "upgrade VMware Tools on the {cust} web tier", "add a VLAN for the {cust} DMZ"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]

# work talk between uploads: requests and the assistant's replies (general, accurate practice; no fact the tasks ask about)
CHAT = [
    ("How do I check whether an ESXi host has lost paths to a datastore?",
     "Start on the host itself:\n1. `esxcli storage core path list` shows every path and its state; look for paths marked dead.\n"
     "2. `esxcli storage core device list` shows each device's status.\n3. In /var/log/vmkernel.log, look for messages about "
     "All Paths Down (APD) or Permanent Device Loss (PDL) and the timestamps when they started.\n4. Check the storage adapters "
     "and rescan once the fabric or array side is confirmed healthy.\nIf several hosts lost the same device at the same time, "
     "the cause is usually on the array or the fabric, so bring in the storage team early."),
    ("Explain in two sentences what EVC does for vMotion.",
     "Enhanced vMotion Compatibility masks the CPU features every host in a cluster exposes down to a common baseline, so "
     "VMs can move between hosts with different CPU generations. Set it to the oldest generation in the cluster; after you "
     "raise it, a VM only sees the new features once it is powered off and on again."),
    ("On a Nutanix cluster, how do I check the services from a CVM?",
     "From any CVM: `cluster status` lists every CVM and the state of its services, so a service that is down stands out; "
     "`ncli cluster info` shows the cluster's basic details; and `ncc health_checks run_all` runs the full NCC health check "
     "suite and summarises failures and warnings with their KB references."),
    ("Draft a short customer update for a P2 incident: storage latency, mitigated, root cause still under investigation.",
     "Subject: [P2] Storage latency – mitigated, investigation ongoing\n\nHello,\n\nThe elevated storage latency affecting "
     "some of your virtual machines has been mitigated and response times are back within normal range. We are continuing "
     "to investigate the root cause with our storage team and will share our findings and any follow-up actions in the "
     "post-incident review. Please contact the service desk if you notice any further impact.\n\nKind regards,\nService Desk"),
    ("What should a change request for host patching include?",
     "Scope (hosts, clusters, versions), the change window and expected impact, pre-checks (recent backups, cluster capacity "
     "to evacuate one host, no pinned or passthrough VMs), the step-by-step plan with maintenance mode and validation after "
     "each host, a rollback plan, who implements and who approves, and the communication plan for affected customers."),
    ("Explain RPO and RTO to a customer in plain words.",
     "RPO (recovery point objective) is how much recent data you could lose: with a 15-minute RPO, a restore brings back "
     "everything up to at most 15 minutes before the failure. RTO (recovery time objective) is how long it takes to be "
     "running again after a failure is declared. Lower numbers for both cost more, so they are set per system."),
    ("Give me a checklist before putting a host into maintenance mode.",
     "1. Confirm DRS can evacuate the host (or plan manual vMotions).\n2. Check the cluster has capacity for the evacuated VMs "
     "within HA admission control.\n3. Look for VMs that cannot move: local storage, passthrough devices, affinity rules.\n"
     "4. For vSAN, choose the data migration option deliberately.\n5. Make sure no backup jobs are running against VMs on "
     "the host.\n6. Note the start time in the change record."),
    ("Rewrite this to sound professional: 'your VM went down because you filled the disk'.",
     "\"The virtual machine became unavailable after its system disk reached full capacity. We recommend monitoring disk "
     "usage and expanding the volume before it reaches 85%, and we can set up an alert for this if helpful.\""),
    ("What makes a good first response on a P1 ticket?",
     "Acknowledge within the response time, restate the impact in the customer's words, say who owns the ticket and what is "
     "being checked right now, give the time of the next update (and keep it), and ask only for the one or two details you "
     "actually need to continue."),
    ("How would you explain to a customer why old VM snapshots are a risk?",
     "A snapshot is not a backup: it keeps a delta disk that grows with every write, slows the VM down, consumes datastore "
     "space and makes consolidation longer the older it gets. VMware's guidance is to keep snapshots for no more than about "
     "72 hours and to keep chains short, so we remove them once the change they protected is confirmed."),
]

LEGAL = [
    "The Provider shall perform the Services in a professional manner consistent with generally accepted industry practice.",
    "Each party shall protect the other party's Confidential Information with at least reasonable care.",
    "Planned maintenance is announced at least five business days in advance through the customer portal.",
    "The Customer is responsible for the content of its virtual machines and for licensing software it installs.",
    "Neither party is liable for delays caused by events beyond its reasonable control.",
    "Changes to the Services are requested through the change management process described in the Service Guide.",
    "The Provider maintains physical and logical access controls for its data centers and management networks.",
    "Invoices are payable within thirty days of the invoice date.",
    "The Customer shall designate at least two authorised contacts who may open and approve change requests.",
    "Reports on availability and ticket response times are made available monthly in the customer portal.",
]
CAB_FILLER = [
    "The board reviewed last week's implemented changes; no rollbacks were required.",
    "Two standard changes were noted for information only.",
    "Monitoring coverage for the new tenant networks was confirmed by the NOC.",
    "The freeze calendar for the end of the quarter was circulated for comments.",
    "Emergency changes from the weekend were reviewed retrospectively and accepted.",
    "Backup verification results for the month were within target.",
    "The board asked for clearer rollback steps on firmware changes.",
    "Capacity reports show headroom on all clusters except where noted in the planning tracker.",
    "Customer notifications for scheduled work were confirmed as sent.",
    "No conflicts were found between the proposed windows.",
]


def money(x):
    return f"${x:,.0f}"


def date_str(rng, year=2027):
    return f"{rng.choice(MONTHS)} {rng.randint(1, 28)}, {year}"


def ip(rng):
    return f"10.{rng.randint(16, 63)}.{rng.randint(0, 255)}.{rng.randint(2, 254)}"


class Conv:
    """The growing conversation, its facts (latest value + earlier values) and task makers."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.turns = []
        self.chars = 0           # position, in tokens
        self.target = 0
        self.facts = {}
        self.agreements = {}     # customer -> fields
        self.vms = {}            # vm -> fields (latest)
        self.inv_versions = 0
        self.rules = {}          # rule id -> fields
        self.changes = []        # change ids
        self.incidents = []
        self.used_tasks = set()
        self.chat_i = 0
        self.clusters = [f"CL-{s}-{n:02d}" for s in SITES for n in (1, 2, 3)]

    def say(self, user, assistant):
        for role, text in (("user", user), ("assistant", assistant)):
            self.turns.append({"role": role, "content": text})
            self.chars += ntok(text)

    def room(self):
        return max(0, self.target - self.chars)

    def person(self):
        return f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}"

    def fact(self, key, value, question, kind, ev):
        f = self.facts.get(key)
        if f:
            if str(f["value"]) != str(value):
                f["stale"].append(f["value"])
            f["value"] = value
            f["ev"] = ev
            f["updated_pos"] = self.chars
        else:
            self.facts[key] = {"value": value, "stale": [], "pos": self.chars, "q": question, "kind": kind, "ev": ev}

    def customer(self):
        return self.rng.choice(list(self.agreements)) if self.agreements else self.upload_agreement()

    # ------------------------------------------------------------------ uploads
    def upload_agreement(self):
        free = [c for c in CUSTOMERS if c not in self.agreements]
        if not free:
            return self.rng.choice(list(self.agreements))
        cust, r = self.rng.choice(free), self.rng
        g = {"tam": self.person(), "mrc": r.randrange(6000, 90000, 50), "renewal": date_str(r),
             "p1": r.choice([15, 30, 60]), "sla": r.choice(["99.9%", "99.95%", "99.99%"]), "rpo": r.choice([5, 15, 30, 60, 240]),
             "rto": r.choice([60, 120, 240, 480]), "credit": f"{r.choice([2, 3, 5, 10])}%", "site": r.choice(SITES)}
        self.agreements[cust] = g
        clauses = [f"{i}. " + " ".join(r.choice(LEGAL) for _ in range(r.randint(2, 4)))
                   for i in range(1, max(4, min(r.randint(14, 32), self.room() // 160)) + 1)]
        key = [
            f"Technical account manager. The Provider assigns {g['tam']} as the Customer's technical account manager.",
            f"Charges. The Customer shall pay a monthly recurring charge of {money(g['mrc'])} for the managed infrastructure "
            f"services in Schedule A, invoiced monthly in advance.",
            f"Term. This Agreement renews on {g['renewal']} unless either party gives 90 days' written notice.",
            f"Incident response. Priority 1 incidents receive a response within {g['p1']} minutes, 24x7.",
            f"Disaster recovery. Protected workloads have a recovery point objective of {g['rpo']} minutes and a recovery time "
            f"objective of {g['rto']} minutes, with failover to the secondary site.",
            f"Availability. The Provider commits to {g['sla']} monthly availability of the hosted environment in the "
            f"{g['site']} data center; each full 0.1% below the commitment earns a credit of {g['credit']} of the monthly charge.",
        ]
        for kc in key:
            clauses.insert(r.randint(0, len(clauses)), kc)
        doc = (f"MANAGED SERVICES AGREEMENT\nBetween {P} (\"Provider\") and {cust} (\"Customer\")\n\n" + "\n\n".join(clauses))
        self.say(f"Here's the signed managed services agreement for {cust}, please keep it on file:\n\n{doc}",
                 f"Filed the {cust} agreement. Key terms: {money(g['mrc'])} monthly recurring charge, renews {g['renewal']}, "
                 f"P1 response {g['p1']} minutes, RPO {g['rpo']} / RTO {g['rto']} minutes, {g['sla']} availability in "
                 f"{g['site']}, TAM {g['tam']}.")
        self.fact(("mrc", cust), g["mrc"], f"What is the monthly recurring charge in the {cust} managed services agreement?",
                  "doc_fact", f"{cust} agreement: {key[1]}")
        self.fact(("renewal", cust), g["renewal"], f"On what date does the {cust} agreement renew?", "doc_fact",
                  f"{cust} agreement: {key[2]}")
        self.fact(("tam", cust), g["tam"], f"Who is the technical account manager for {cust}?", "doc_fact",
                  f"{cust} agreement: {key[0]}")
        self.fact(("p1", cust), g["p1"], f"Within how many minutes must we respond to a Priority 1 incident for {cust}?",
                  "doc_fact", f"{cust} agreement: {key[3]}")
        self.fact(("rpo", cust), g["rpo"], f"What is the recovery point objective, in minutes, in the {cust} agreement?",
                  "doc_fact", f"{cust} agreement: {key[4]}")
        return cust

    def upload_inventory(self):
        r = self.rng
        first = not self.vms
        if not first and r.random() < 0.65:
            return self.resizes()
        if first or r.random() < 0.5:
            # new VMs for a tenant (~30 tokens a row; a third of the room at most)
            cust = self.customer()
            short = "".join(w[0] for w in cust.split()).lower() + str(r.randint(1, 9))
            n = max(8, min(r.randint(20, 80), self.room() // 30 // 3))
            for i in range(n):
                vm = f"{short}-{r.choice(ROLES)}{r.randint(1, 99):02d}"
                if vm in self.vms:
                    continue
                vcpu = r.choice([2, 4, 4, 8, 8, 12, 16, 24])
                self.vms[vm] = {"cust": cust, "cluster": r.choice(self.clusters), "vcpu": vcpu,
                                "ram": r.choice([m for m in [4, 8, 16, 16, 32, 64, 128] if m >= 2 * vcpu]), "disk": r.choice([80, 120, 250, 500, 1000, 2000]),
                                "os": r.choice(OSES), "ip": ip(r), "policy": r.choice(POLICIES)}
        else:
            for vm in r.sample(list(self.vms), max(2, len(self.vms) // 20)):
                self.vms[vm]["cluster"] = r.choice(self.clusters)
        self.inv_versions += 1
        name = "vm_inventory.csv" if first else f"vm_inventory_rev{self.inv_versions}.csv"
        head = "vm,customer,cluster,vcpu,ram_gb,disk_gb,os,ip,backup_policy"
        rowtext = {vm: f"{vm},{v['cust']},{v['cluster']},{v['vcpu']},{v['ram']},{v['disk']},{v['os']},{v['ip']},{v['policy']}"
                   for vm, v in sorted(self.vms.items())}
        self.say(f"Here is {name}, exported from vCenter and Prism:\n\n{head}\n" + "\n".join(rowtext.values()) +
                 ("" if first else "\n\nThis export replaces the earlier inventory; use it from now on."),
                 f"Loaded {name}: {len(rowtext)} VMs across {len(set(v['cluster'] for v in self.vms.values()))} clusters."
                 + ("" if first else " I'll treat it as the current inventory."))
        for vm, v in self.vms.items():
            ev = f"{name} ({head}): {rowtext[vm]}"
            self.fact(("vcpu", vm), v["vcpu"], f"How many vCPUs does {vm} have, according to the latest inventory?", "table_lookup", ev)
            self.fact(("ram", vm), v["ram"], f"How much RAM, in GB, does {vm} have, according to the latest inventory?", "table_lookup", ev)
            self.fact(("cluster", vm), v["cluster"], f"Which cluster does {vm} run on, according to the latest inventory?", "table_lookup", ev)
            self.fact(("ip", vm), v["ip"], f"What is the IP address of {vm}?", "table_lookup", ev)

    def resizes(self):
        r = self.rng
        lines = []
        for vm in r.sample(list(self.vms), min(len(self.vms), r.randint(2, 6))):
            v = self.vms[vm]
            old_c, old_m = v["vcpu"], v["ram"]
            v["vcpu"] = r.choice([x for x in [2, 4, 8, 12, 16, 24, 32] if x != old_c])
            v["ram"] = r.choice([x for x in [8, 16, 32, 64, 96, 128, 192] if x != old_m and x >= 2 * v["vcpu"]])
            line = f"- {vm}: now {v['vcpu']} vCPU / {v['ram']} GB RAM (was {old_c} vCPU / {old_m} GB)"
            lines.append(line)
            ev = f"Resize changes completed: {line[2:]}"
            self.fact(("vcpu", vm), v["vcpu"], None, "updated", ev)
            self.fact(("ram", vm), v["ram"], None, "updated", ev)
        chg = f"CHG-{r.randint(40000, 99999)}"
        self.say(f"{chg} is done, these VMs were resized tonight:\n" + "\n".join(lines),
                 f"Thanks, I've applied the {len(lines)} resizes from {chg}; those sizes replace the inventory values.")

    def upload_firewall(self):
        r = self.rng
        cust = self.customer()
        rows, keys = [], []
        for _ in range(max(6, min(r.randint(12, 40), self.room() // 40 // 2))):
            rid = f"FW-{r.randint(1000, 9999)}"
            if rid in self.rules:
                continue
            svc, port = r.choice(SERVICES)
            src = r.choice(["any", "203.0.113.0/24", "198.51.100.0/24", "10.0.0.0/8", f"{ip(r)}/32", "VPN-users"])
            dst = ip(r)
            act = r.choice(["allow", "allow", "allow", "deny"])
            self.rules[rid] = {"cust": cust, "port": port, "dst": dst}
            row = f"| {rid} | {src} | {dst} | {port}/tcp | {act} | {svc} for {cust} |"
            rows.append(row)
            keys.append((rid, row))
        self.say(f"Edge firewall policy export for {cust} (fw-{cust.split()[0].lower()}-edge):\n\n"
                 "| Rule | Source | Destination | Port | Action | Comment |\n|---|---|---|---|---|---|\n" + "\n".join(rows),
                 f"Got the {cust} firewall policy ({len(rows)} rules). I'll use it when we look at connectivity issues.")
        for rid, row in keys:
            self.fact(("fw_port", rid), str(self.rules[rid]["port"]), f"Which destination port does firewall rule {rid} use?",
                      "table_lookup", f"{cust} edge firewall policy (Rule | Source | Destination | Port | Action | Comment): {row}")

    def upload_cab(self):
        r = self.rng
        when = date_str(r, 2026)
        attendees = ", ".join(self.person() for _ in range(r.randint(4, 8)))
        chg = f"CHG-{r.randint(40000, 99999)}"
        cust = self.customer()
        vm = r.choice(list(self.vms)) if self.vms else f"{cust.split()[0].lower()}-app01"
        what = r.choice(CHANGE_KINDS).format(cl=r.choice(self.clusters), host=f"esx-{r.choice(SITES).lower()}-{r.randint(1, 24):02d}",
                                             cust=cust, vm=vm, pol=r.choice(POLICIES))
        impl, window = self.person(), date_str(r)
        self.changes.append(chg)
        body = [r.choice(CAB_FILLER) for _ in range(max(4, min(r.randint(12, 40), self.room() // 22)))]
        decision = f"DECISION: {chg} ({what}) approved; implementer {impl}; change window {window}, 02:00-05:00."
        body.insert(r.randint(0, len(body)), decision)
        self.say(f"CAB notes, {when} (attendees: {attendees}):\n\n" + "\n".join(body),
                 f"Recorded: {chg} to {what} is approved, implemented by {impl} in the {window} window.")
        self.fact(("chg_impl", chg), impl, f"Who implements change {chg}?", "decision", f"CAB notes, {when}: {decision}")
        self.fact(("chg_window", chg), window, f"On what date is the change window for {chg}?", "decision",
                  f"CAB notes, {when}: {decision}")

    def log_lines(self, n, vm):
        r = self.rng
        dev = "naa.6000" + "".join(r.choice("0123456789abcdef") for _ in range(24))
        t = f"2027-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}T{r.randint(0, 23):02d}"
        pat = [
            lambda: f'{t}:{r.randint(0, 59):02d}:{r.randint(0, 59):02d}.{r.randint(0, 999):03d}Z cpu{r.randint(0, 63)}:{r.randint(2097000, 2109999)})WARNING: NMP: nmp_DeviceRequestFastDeviceProbe:237: NMP device "{dev}" state in doubt; requested fast path state update...',
            lambda: f'{t}:{r.randint(0, 59):02d}:{r.randint(0, 59):02d}.{r.randint(0, 999):03d}Z cpu{r.randint(0, 63)}:{r.randint(2097000, 2109999)})ScsiDeviceIO: 4325: Cmd(0x45d8{r.randint(1000, 9999)}) 0x2a, CmdSN 0x{r.randint(100, 999):x} from world {r.randint(2097000, 2109999)} to dev "{dev}" failed H:0x0 D:0x2 P:0x0 Valid sense data: 0x6 0x29 0x0.',
            lambda: f"{t}:{r.randint(0, 59):02d}:{r.randint(0, 59):02d}Z hostd[{r.randint(2000000, 2200000)}]: info hostd[{r.randint(2000000, 2200000)}] [Originator@6876 sub=Vimsvc.TaskManager] Task Completed : haTask-{r.randint(1, 99)}-vim.VirtualMachine.reconfigure-{r.randint(10000, 99999)} Status success",
            lambda: f"{t}:{r.randint(0, 59):02d}:{r.randint(0, 59):02d}Z vmkwarning: cpu{r.randint(0, 63)}:{r.randint(2097000, 2109999)})WARNING: HBX: 3061: 'ds-{vm.split('-')[0]}-{r.randint(1, 9):02d}': HB at offset {r.randint(3000000, 4000000)} - Waiting for timed out HB",
            lambda: f"{t}:{r.randint(0, 59):02d}:{r.randint(0, 59):02d}Z guest {vm}: disk latency {r.randint(40, 900)} ms (read) {r.randint(40, 900)} ms (write), queue depth {r.randint(16, 128)}",
        ]
        return [r.choice(pat)() for _ in range(n)]

    def upload_incident(self):
        r = self.rng
        if not self.vms:
            return self.upload_inventory()
        vm = r.choice(list(self.vms))
        cust = self.vms[vm]["cust"]
        inc, kb, owner = f"INC-{r.randint(100000, 999999)}", f"KB-{r.randint(1000, 9999)}", self.person()
        pri = r.choice(["P1", "P2", "P2", "P3"])
        symptom = r.choice(["high storage latency and application timeouts", "the VM is unreachable on the network",
                            "the nightly backup job failed twice in a row", "the guest reports a full system disk",
                            "users cannot log in through the RDS gateway"])
        logs = self.log_lines(max(6, min(r.randint(20, 80), self.room() // 60)), vm)
        self.incidents.append(inc)
        self.say(f"New ticket {inc} ({pri}) from {cust}: {symptom} on {vm}. Logs from the host and the guest:\n\n```\n"
                 + "\n".join(logs) + "\n```\n\nCan you help me read this?",
                 "The pattern points at the storage path rather than the guest: the probe warnings and the failed writes to the "
                 "same device start together, and the guest's latency rises with them. I'd check the path states on the host "
                 "and the array side before touching the VM.")
        upd = f"Update on {inc}: {owner} took the ticket and resolved it following {kb}. The customer confirmed service is back."
        self.say(upd, f"Noted: {inc} on {vm} resolved by {owner} using {kb}.")
        ev = f"Ticket {inc} ({vm}, {cust}): {upd}"
        self.fact(("inc_owner", inc), owner, f"Who resolved incident {inc}?", "doc_fact", ev)
        self.fact(("inc_kb", inc), kb, f"Which knowledge-base article was followed to resolve {inc}?", "doc_fact", ev)
        self.fact(("inc_vm", inc), vm, f"Which VM was affected by incident {inc}?", "doc_fact",
                  f"New ticket {inc} ({pri}) from {cust}: {symptom} on {vm}.")

    # ------------------------------------------------------------------ adjustments
    def adjust(self):
        r = self.rng
        opts = []
        if self.agreements:
            opts += ["mrc", "tam", "renewal"]
        if self.rules:
            opts.append("rule")
        if self.changes:
            opts += ["reschedule", "reassign"]
        if self.vms:
            opts.append("resize")
        if not opts:
            return self.upload_agreement()
        k = r.choice(opts)
        if k == "mrc":
            c = r.choice(list(self.agreements))
            new = self.agreements[c]["mrc"] + r.choice([-1, 1]) * r.randrange(500, 8000, 50)
            self.agreements[c]["mrc"] = new
            self.say(f"{c} signed an amendment adding DR capacity; their monthly recurring charge is now {money(new)}.",
                     f"Updated: {c} monthly recurring charge is now {money(new)}.")
            self.fact(("mrc", c), new, None, "updated", self.turns[-2]["content"])
        elif k == "tam":
            c = r.choice(list(self.agreements))
            new = self.person()
            self.agreements[c]["tam"] = new
            self.say(f"Account change: {new} is now the technical account manager for {c}.", f"Noted, {new} is {c}'s TAM.")
            self.fact(("tam", c), new, None, "updated", self.turns[-2]["content"])
        elif k == "renewal":
            c = r.choice(list(self.agreements))
            new = date_str(r)
            self.agreements[c]["renewal"] = new
            self.say(f"Legal confirmed {c}'s renewal date moves to {new}.", f"Done, the {c} agreement now renews on {new}.")
            self.fact(("renewal", c), new, None, "updated", self.turns[-2]["content"])
        elif k == "rule":
            rid = r.choice(list(self.rules))
            old = self.rules[rid]["port"]
            new = r.choice([p for _, p in SERVICES if p != old])
            self.rules[rid]["port"] = new
            self.say(f"Change implemented on the {self.rules[rid]['cust']} firewall: rule {rid} now uses destination port {new} "
                     f"instead of {old}.", f"Recorded: {rid} now uses port {new}.")
            self.fact(("fw_port", rid), str(new), None, "updated", self.turns[-2]["content"])
        elif k == "reschedule":
            chg = r.choice(self.changes)
            new = date_str(r)
            self.say(f"{chg} was rescheduled at the customer's request; the new change window is {new}.",
                     f"Updated {chg}: window moved to {new}.")
            self.fact(("chg_window", chg), new, None, "updated", self.turns[-2]["content"])
        elif k == "reassign":
            chg = r.choice(self.changes)
            new = self.person()
            self.say(f"Swap on {chg}: {new} will implement it instead.", f"Got it, {new} now implements {chg}.")
            self.fact(("chg_impl", chg), new, None, "updated", self.turns[-2]["content"])
        else:
            self.resizes()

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
            elif x < 0.14:
                self.upload_agreement()
            elif x < 0.24 and (self.vms or self.room() > 3000):
                self.upload_inventory()
            elif x < 0.31:
                self.upload_firewall()
            elif x < 0.43:
                self.upload_incident()
            elif x < 0.56:
                self.upload_cab()
            elif x < 0.72 and self.chars > 4000:
                self.adjust()
            else:
                self.chat()

    # ------------------------------------------------------------------ tasks
    def tasks(self, step, n):
        r = self.rng
        out = []
        pool = [(k, f) for k, f in self.facts.items() if f["q"] or f["stale"]]

        def pick(cond, how_many):
            cands = [(k, f) for k, f in pool if cond(f) and (step, k) not in self.used_tasks]
            r.shuffle(cands)
            for k, f in cands[:how_many]:
                q = f["q"] or self.question_for(k)
                if not q:
                    continue
                stale = sorted({self.fmt(s) for s in f["stale"]} - {self.fmt(f["value"])})
                out.append({"id": f"{step}-{len(out)}", "type": "updated" if stale else f["kind"], "question": q,
                            "gold": [self.fmt(f["value"])], "stale": stale,
                            "depth": round(f["pos"] / max(1, self.chars), 3), "evidence": [f["ev"]]})
                self.used_tasks.add((step, k))
        third = self.chars / 3
        pick(lambda f: f["stale"], 2)
        pick(lambda f: not f["stale"] and f["kind"] != "decision" and f["pos"] < third, 2)
        pick(lambda f: not f["stale"] and f["kind"] != "decision" and third <= f["pos"] < 2 * third, 1)
        pick(lambda f: not f["stale"] and f["kind"] != "decision" and f["pos"] >= 2 * third, 1)
        pick(lambda f: not f["stale"] and f["kind"] == "decision", 1)
        pick(lambda f: not f["stale"] and f["kind"] == "table_lookup", 1)
        # calculations: two tenants' monthly charges, or two VMs' vCPUs, each with the latest values
        tries = 0
        while len(out) < n and tries < 60:
            tries += 1
            kind = "mrc" if (len(out) % 2 == 0 and len(self.agreements) >= 2) or len(self.vms) < 2 else "vcpu"
            src = list(self.agreements) if kind == "mrc" else list(self.vms)
            if len(src) < 2:
                break
            x1, x2 = sorted(r.sample(src, 2))
            if (kind, x1, x2) in self.used_tasks:
                continue
            self.used_tasks.add((kind, x1, x2))
            val = (lambda x: self.agreements[x]["mrc"]) if kind == "mrc" else (lambda x: self.vms[x]["vcpu"])
            total = val(x1) + val(x2)
            stale = sorted({self.fmt(s + val(x2 if x == x1 else x1)) for x in (x1, x2) for s in self.facts[(kind, x)]["stale"]}
                           - {self.fmt(total)})
            q = (f"What is the combined monthly recurring charge of the {x1} and {x2} agreements, with any changes since?"
                 if kind == "mrc" else f"How many vCPUs do {x1} and {x2} have in total, after any resizes?")
            out.append({"id": f"{step}-{len(out)}", "type": "calculation", "question": q, "gold": [self.fmt(total)],
                        "stale": stale, "depth": round(min(self.facts[(kind, x1)]["pos"], self.facts[(kind, x2)]["pos"]) / self.chars, 3),
                        "evidence": [self.facts[(kind, x1)]["ev"], self.facts[(kind, x2)]["ev"]]})
        pick(lambda f: True, n - len(out))
        return out[:n]

    def question_for(self, k):
        return {"mrc": f"What is the monthly recurring charge in the {k[1]} managed services agreement?",
                "renewal": f"On what date does the {k[1]} agreement renew?",
                "tam": f"Who is the technical account manager for {k[1]}?",
                "vcpu": f"How many vCPUs does {k[1]} have now?",
                "ram": f"How much RAM, in GB, does {k[1]} have now?",
                "fw_port": f"Which destination port does firewall rule {k[1]} use now?",
                "chg_window": f"On what date is the change window for {k[1]}?",
                "chg_impl": f"Who implements change {k[1]}?"}.get(k[0])

    @staticmethod
    def fmt(v):
        return f"{v:,}" if isinstance(v, int) else str(v)


SYSTEM = (f"You are the service desk assistant for {P}, a managed cloud and infrastructure provider. You keep track of "
          "everything shared in this conversation (customer agreements, VM inventories, firewall policies, changes, incidents) "
          "and answer precisely, using the latest version of any information.")

maxc = parse_len(a.max)
with open(a.out, "w") as fo:
    for seed in range(a.first_seed, a.first_seed + a.seeds):
        c = Conv(5000 + seed)          # a separate seed space from the original Staircase
        steps, done = [], 0
        for name, toks in STEPS:
            if toks > maxc:
                break
            c.grow_to(int(toks * 0.96) - 600)
            new = c.turns[done:]
            done = len(c.turns)
            steps.append({"step": name, "target_tokens": toks, "chars": c.chars, "turns": new, "tasks": c.tasks(name, a.tasks_per_step)})
        fo.write(json.dumps({"cid": f"staircase-msp-{seed}", "seed": 5000 + seed, "system": SYSTEM, "steps": steps}) + "\n")
        print(f"staircase-msp-{seed}: {len(steps)} steps, {len(c.turns)} messages, {c.chars / 1e6:.2f}M tokens, "
              f"{sum(len(s['tasks']) for s in steps)} tasks, {sum(1 for f in c.facts.values() if f['stale'])} updated facts")
