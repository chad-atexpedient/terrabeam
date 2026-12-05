//! Evidence ledger (terrabeam 0.5): the current state of the records a conversation holds.
//!
//! Long business conversations carry records: uploaded tables (often re-uploaded later as a newer report), documents with
//! "Key: value" terms (a proposal's discount, a policy's hotel cap), diagrams (an org chart, a process) and one-line changes
//! ("Scope change on OPP-1 (Acme): the amount is now $470,500 (was $466,000)."). Retrieved passages fail on them in three ways
//! (measured on the workbench benchmark): the passage with the old value outranks the change and the model takes it; a question
//! about two records gets only one record's latest value; a question about a whole table ("our three largest open deals")
//! cannot be answered from a few passages at all.
//!
//! This module keeps, per record (a table row's key such as `INV-153463` or `Northwind Media`, a document's subject such as
//! `APAC region`, a diagram node), every value of every attribute in conversation order, and answers a question with:
//!   - the latest row of each table the record appears in, with later changes applied and marked,
//!   - the current value of each attribute the question asks about, with its earlier values,
//!   - for what no attribute covers: the latest document version's matching sentences and the matching changes, newest marked,
//!   - sums, differences and averages over the current values, and table rankings, computed here rather than by the model.
//!
//! It is rule-based (no model call), incremental like the ledger (a conversation that diverges at turn i drops what came from
//! turn i on and is re-read from there) and holds only what the request being answered sent.

use crate::ledger::codes;
use std::collections::{HashMap, HashSet};

/// Words and phrases that make a sentence a change to a record.
const CHANGE_CUES: &[&str] = &[
    " now ", "is now", "are now", "raised to", "lowered to", "reduced to", "increased to", "changed to", "moved to", "extended",
    "correction", "corrected", "revised", "(was ", "instead", "replaced", "reallocated", "reassigned", "updated", "no longer",
    "rescheduled", "amended", "amendment", "followed by", "added", "inserted", "removed", "moves to", "changes from", "changes to",
    "taking over", "takes over", "will take over", "classified",
];
/// Where the new value starts in a change sentence, most specific first.
const VALUE_MARKERS: &[&str] = &[
    "is now ", "are now ", "raised to ", "lowered to ", "reduced to ", "increased to ", "changed to ", "moved to ", "moves to ",
    "changes to ", "extended to ", "updated to ", "revised to ", "reassigned to ", "classified as ", "now ", " is ", " are ",
];
/// Extra words that name an attribute (diagram edges get these names).
const ALIASES: &[(&str, &[&str])] = &[
    ("reports to", &["report", "reports", "manager", "boss", "reporting", "under"]),
    ("next step", &["after", "next", "follows", "followed", "following"]),
    ("previous step", &["before", "precedes", "preceded", "previous", "prior"]),
];
const SUM_CUES: &[&str] = &["combined", "total", "sum", "together", "altogether", "in all"];
const DIFF_CUES: &[&str] = &["difference", "how much more", "how much less", "gap between"];
const AVG_CUES: &[&str] = &["average", "mean"];
const HIGH_CUES: &[&str] = &["largest", "biggest", "highest", "top ", "most expensive", "greatest"];
const LOW_CUES: &[&str] = &["smallest", "lowest", "least", "cheapest"];
const STOP: &[&str] = &["what", "which", "when", "where", "does", "with", "from", "that", "this", "have", "there", "their", "about",
    "current", "currently", "latest", "according", "right", "give", "please", "answer", "letter", "brief", "briefly", "only"];
/// Records named per question, rows per ranking, characters of evidence in all.
const MAX_ENTITIES: usize = 8;
const MAX_RANK: usize = 8;
const MAX_CHARS: usize = 3000;

#[derive(Clone, Debug)]
struct Table {
    header: Vec<String>,
    key: usize,
}

#[derive(Clone, Debug)]
enum Event {
    /// a value of an attribute: a table cell, a document's "Key: value", a diagram edge
    Value { turn: u32, attr: String, value: String },
    /// a whole table row (for the record line and rankings)
    Row { table: usize, turn: u32, source: String, cells: Vec<String> },
    /// a change sentence; attr/value when they could be read
    Change { turn: u32, text: String, attr: Option<String>, value: Option<String> },
    /// a version of a document about this record (for what no attribute covers)
    Doc { turn: u32, source: String, sentences: Vec<String> },
}

/// One conversation's records.
#[derive(Default)]
pub struct Evidence {
    turn_hash: Vec<u64>,
    tables: Vec<Table>,
    sig: HashMap<String, usize>,
    /// record key (lowercase) -> (turn position, event), in conversation order
    events: HashMap<String, Vec<(usize, Event)>>,
    /// record key -> how it is written
    names: HashMap<String, String>,
    /// record keys per table, in first-seen order
    members: Vec<Vec<String>>,
    /// values seen per attribute (lowercase), to tell which attribute a change sets
    domain: HashMap<String, HashSet<String>>,
    /// rows keyed by two columns (campaign + channel): first part (lowercase) -> (second part, record key)
    parts: HashMap<String, Vec<(String, String)>>,
    /// longest record name in words (for the n-gram lookup)
    max_words: usize,
}

impl Evidence {
    /// Approximate memory held (for the ledger's session budget).
    pub fn bytes(&self) -> usize {
        let ev: usize = self
            .events
            .values()
            .flat_map(|v| v.iter())
            .map(|(_, e)| match e {
                Event::Value { attr, value, .. } => attr.len() + value.len() + 48,
                Event::Row { source, cells, .. } => source.len() + cells.iter().map(|c| c.len() + 24).sum::<usize>() + 64,
                Event::Change { text, .. } => text.len() + 96,
                Event::Doc { source, sentences, .. } => source.len() + sentences.iter().map(|x| x.len() + 24).sum::<usize>() + 64,
            })
            .sum();
        ev + self.names.iter().map(|(k, v)| k.len() + v.len() + 48).sum::<usize>() + self.turn_hash.len() * 8
    }
}

fn hash(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

fn cells(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').unwrap_or(t);
    t.split('|').map(|c| c.trim().to_string()).collect()
}

fn is_separator(line: &str) -> bool {
    let c = cells(line);
    !c.is_empty() && c.iter().all(|x| !x.is_empty() && x.chars().all(|ch| ch == '-' || ch == ':' || ch == ' '))
}

fn words(t: &str) -> Vec<String> {
    t.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect()
}

fn aliases(h: &str) -> &'static [&'static str] {
    let l = h.to_lowercase();
    ALIASES.iter().find(|(a, _)| *a == l).map(|(_, w)| *w).unwrap_or(&[])
}

fn stem(w: &str) -> &str {
    for suf in ["ing", "ed", "er", "es", "s"] {
        if let Some(x) = w.strip_suffix(suf) {
            if x.len() >= 3 {
                return x;
            }
        }
    }
    w
}

fn word_match(a: &str, b: &str) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    a == b
        || (short.len() >= 4 && long.starts_with(short))
        || (short.len() == 3 && long.len() >= 6 && long.starts_with(short) && short.chars().all(|c| c.is_ascii_alphabetic()))
        || (a.len() >= 5 && b.len() >= 5 && stem(a) == stem(b))
}

/// How well `text_words` name attribute `h`: the share of its words found (1.0 when one of its alias words is there).
fn attr_score(h: &str, text_words: &[String]) -> f32 {
    let aw = words(&h.replace('_', " "));
    if aw.is_empty() {
        return 0.0;
    }
    if aliases(h).iter().any(|a| text_words.iter().any(|w| w == a)) {
        return 1.0;
    }
    let mut hit: Vec<bool> = aw.iter().map(|a| text_words.iter().any(|w| word_match(a, w))).collect();
    // an acronym in the text covers the words it abbreviates ("PTO" = paid time off)
    for w in text_words.iter().filter(|w| (2..=5).contains(&w.len()) && w.chars().all(|c| c.is_ascii_alphabetic())) {
        for i in 0..aw.len() {
            if i + w.len() <= aw.len() && aw[i..i + w.len()].iter().map(|x| x.chars().next().unwrap_or(' ')).collect::<String>() == *w {
                hit[i..i + w.len()].iter_mut().for_each(|h| *h = true);
            }
        }
    }
    hit.iter().filter(|h| **h).count() as f32 / aw.len() as f32
}

/// A number in a cell or value ("$1,436,580", "8%", "98,000") -> its value; None for anything else.
fn number(v: &str) -> Option<f64> {
    let t = v.trim().trim_end_matches('.');
    let t = t.split_whitespace().next()?;
    let t = t.trim_start_matches('$').trim_end_matches('%').replace(',', "");
    if t.is_empty() || !t.chars().next()?.is_ascii_digit() {
        return None;
    }
    t.parse::<f64>().ok()
}

fn fmt_number(x: f64, like: &str) -> String {
    let neg = x < 0.0;
    let x = x.abs();
    let whole = x.trunc() as u64;
    let frac = x - whole as f64;
    let mut s = whole.to_string();
    let mut i = s.len() as isize - 3;
    while i > 0 {
        s.insert(i as usize, ',');
        i -= 3;
    }
    if frac > 0.004 {
        s.push_str(&format!("{:.2}", frac)[1..]);
    }
    let pre = if like.trim_start().starts_with('$') { "$" } else { "" };
    let post = if like.trim_end().ends_with('%') { "%" } else { "" };
    format!("{}{pre}{s}{post}", if neg { "-" } else { "" })
}

/// (where the value starts, the new value) in a change sentence: the text after the first value marker, up to "(was",
/// ", not" or the end; a quoted name inside it is the value.
fn value_of(s: &str) -> Option<(usize, String)> {
    let l = s.to_ascii_lowercase();
    // "changes from A to B": B
    if let Some(f) = l.find(" from ") {
        if let Some(t) = l[f + 6..].find(" to ").map(|t| f + 6 + t) {
            let rest = &s[t + 4..];
            let end = rest.find([',', ';']).unwrap_or(rest.len());
            let v = rest[..end].trim().trim_end_matches('.').trim();
            if !v.is_empty() && v.len() <= 80 && (l[..f].contains("change") || l[..f].contains("move")) {
                return Some((f, v.to_string()));
            }
        }
    }
    // "Mateo Sandoval is taking over Q2 Push as campaign owner": the newcomer, named first
    for m in [" is taking over ", " takes over ", " will take over "] {
        if let Some(i) = l.find(m) {
            let who = crate::ledger::phrases(&s[..i]);
            let head = s[..i].rsplit([':', ',']).next().unwrap_or(&s[..i]).trim();
            if !who.is_empty() && head.split_whitespace().count() <= 4 {
                return Some((usize::MAX - 1, head.to_string()));
            }
        }
    }
    let Some((i, m)) = VALUE_MARKERS.iter().enumerate().filter_map(|(p, m)| l.find(m).map(|i| (p, i, *m))).min().map(|(_, i, m)| (i, m)) else {
        // "revised the root cause of ESC-1: storage latency": the text after the last colon
        let i = s.rfind(": ")?;
        let v = s[i + 2..].trim().trim_end_matches('.').trim();
        return (!v.is_empty() && v.len() <= 80 && i > 0).then(|| (i, v.to_string()));
    };
    let rest = &s[i + m.len()..];
    let lr = rest.to_ascii_lowercase();
    let end = [" (was", ", not ", "; ", " instead", " from now", ", please", " please", " starting", " effective", " beginning", " as of ", " until "]
        .iter()
        .filter_map(|e| lr.find(e))
        .min()
        .unwrap_or(rest.len());
    let mut v = rest[..end].trim().trim_end_matches(['.', ',', ';', ')']).trim().to_string();
    let q: Vec<&str> = v.split('"').collect();
    if q.len() >= 3 && !q[1].trim().is_empty() {
        v = q[1].trim().to_string();
    }
    (!v.is_empty() && v.len() <= 80).then_some((i, v))
}

/// The attribute a prose change names just before its value: "..., the monthly fee is now" -> "monthly fee" (up to four
/// words after "the" / "their" / "its" / "our", lowercase, at least one of them a content word).
fn noun_before(head: &str) -> Option<String> {
    let ws: Vec<&str> = head.split_whitespace().collect();
    let mut out: Vec<String> = vec![];
    for w in ws.iter().rev() {
        let lw = w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
        if ["the", "their", "its", "our", "his", "her", "a", "an"].contains(&lw.as_str()) {
            break;
        }
        if lw.is_empty() || w.ends_with([',', ':', ';']) || out.len() >= 4 || lw.chars().any(|c| c.is_ascii_digit()) {
            return None;
        }
        if !["is", "are", "was", "were", "has", "have", "been", "now"].contains(&lw.as_str()) {
            out.push(lw);
        }
    }
    out.reverse();
    (!out.is_empty() && out.iter().any(|w| w.len() >= 4)).then(|| out.join(" "))
}

/// The quoted names in a sentence, in order.
fn quoted(s: &str) -> Vec<String> {
    s.split('"').skip(1).step_by(2).map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()
}

/// Sentences of a text outside tables and fenced blocks (bullets "- " stripped).
fn sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut fence = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            fence = !fence;
            continue;
        }
        if fence || t.starts_with('|') || t.is_empty() || t.starts_with("[Attached:") {
            continue;
        }
        let t = t.strip_prefix("- ").unwrap_or(t);
        let mut start = 0;
        let b = t.as_bytes();
        for i in 0..b.len() {
            // a sentence ends at ". " / "! " / "? " followed by an uppercase letter (not "$1.5" or "e.g. this")
            if (b[i] == b'.' || b[i] == b'!' || b[i] == b'?') && i + 2 < b.len() && b[i + 1] == b' ' && (b[i + 2] as char).is_ascii_uppercase() {
                out.push(t[start..=i].trim().to_string());
                start = i + 2;
            }
        }
        if start < t.len() {
            out.push(t[start..].trim().to_string());
        }
    }
    out
}

/// "Key: value" in a document sentence or bullet ("Hotel cap: $290 per night", "- Primary: #E66033").
fn key_value(s: &str) -> Option<(String, String)> {
    let i = s.find(": ")?;
    let (k, v) = (s[..i].trim(), s[i + 2..].trim().trim_end_matches('.').trim());
    let ok = (2..=40).contains(&k.len())
        && k.chars().next().is_some_and(|c| c.is_uppercase())
        && !k.chars().any(|c| c.is_ascii_digit())
        && k.split_whitespace().count() <= 5
        && !v.is_empty()
        && v.len() <= 120;
    ok.then(|| (k.to_string(), v.to_string()))
}

fn has_change_cue(s: &str) -> bool {
    let l = format!(" {} ", s.to_ascii_lowercase());
    CHANGE_CUES.iter().any(|c| l.contains(c))
}

fn any_cue(q: &str, cues: &[&str]) -> bool {
    let l = format!(" {} ", q.to_ascii_lowercase());
    cues.iter().any(|c| l.contains(c))
}

/// Content words of a question (for matching document sentences and changes).
fn content(t: &str) -> Vec<String> {
    words(t).into_iter().filter(|w| w.len() >= 4 && !STOP.contains(&w.as_str())).collect()
}

fn overlap(a: &[String], text: &str) -> usize {
    let tw = words(text);
    a.iter().filter(|w| tw.iter().any(|x| word_match(w, x))).count()
}

impl Evidence {
    /// Bring the records in line with `turns` (position-ordered (message index, text) of the user's turns and pasted
    /// documents); returns the number of turns read.
    pub fn sync(&mut self, turns: &[(u32, &str)]) -> usize {
        let hashes: Vec<u64> = turns.iter().map(|(m, t)| hash(t) ^ (*m as u64).rotate_left(32)).collect();
        let mut i = 0;
        while i < self.turn_hash.len() && i < hashes.len() && self.turn_hash[i] == hashes[i] {
            i += 1;
        }
        if i < self.turn_hash.len() {
            for v in self.events.values_mut() {
                v.retain(|(p, _)| *p < i);
            }
            self.events.retain(|_, v| !v.is_empty());
            self.turn_hash.truncate(i);
        }
        for (p, (msg, text)) in turns.iter().enumerate().skip(i) {
            self.turn_hash.push(hashes[p]);
            self.read(p, *msg, text);
        }
        turns.len() - i
    }

    fn table_id(&mut self, name: &str, header: &[String]) -> usize {
        let sig = format!("{}|{}", name.to_lowercase(), header.join("|").to_lowercase());
        if let Some(&t) = self.sig.get(&sig) {
            return t;
        }
        self.tables.push(Table { header: header.to_vec(), key: 0 });
        self.members.push(vec![]);
        let t = self.tables.len() - 1;
        self.sig.insert(sig, t);
        t
    }

    fn add(&mut self, key: &str, pos: usize, e: Event) {
        let k = key.trim().to_lowercase();
        if k.len() < 2 {
            return;
        }
        if let Event::Value { attr, value, .. } = &e {
            let d = self.domain.entry(attr.to_lowercase()).or_default();
            if d.len() < 5000 {
                d.insert(value.to_lowercase());
            }
        }
        self.max_words = self.max_words.max(k.split_whitespace().count().min(6));
        self.names.entry(k.clone()).or_insert_with(|| key.trim().to_string());
        self.events.entry(k).or_default().push((pos, e));
    }

    fn read(&mut self, pos: usize, msg: u32, text: &str) {
        let lines: Vec<&str> = text.lines().collect();
        self.read_tables(pos, msg, &lines);
        self.read_attachments(pos, msg, &lines);
        self.read_changes(pos, msg, text);
    }

    fn read_tables(&mut self, pos: usize, msg: u32, lines: &[&str]) {
        let mut i = 0;
        while i + 1 < lines.len() {
            if !(lines[i].trim_start().starts_with('|') && is_separator(lines[i + 1])) {
                i += 1;
                continue;
            }
            let header = cells(lines[i]);
            // what the table is: "Sheet "X":" / "[Attached: file]" / "## Heading" just above it (the nearest wins)
            let (mut sheet, mut file) = (String::new(), String::new());
            for l in lines[..i].iter().rev().filter(|l| !l.trim().is_empty()).take(4) {
                let t = l.trim();
                if let Some(s) = t.strip_prefix("Sheet \"").and_then(|s| s.split('"').next()) {
                    if sheet.is_empty() {
                        sheet = s.to_string();
                    }
                } else if let Some(f) = t.strip_prefix("[Attached: ").and_then(|f| f.strip_suffix(']')) {
                    if file.is_empty() {
                        file = f.to_string();
                    }
                } else if let Some(h) = t.strip_prefix('#') {
                    if sheet.is_empty() {
                        sheet = h.trim_start_matches('#').trim().to_string();
                    }
                }
            }
            let source = match (file.is_empty(), sheet.is_empty()) {
                (false, false) => format!("{file}, sheet {sheet}"),
                (false, true) => file.clone(),
                (true, false) => sheet.clone(),
                (true, true) => "a table".to_string(),
            };
            let mut j = i + 2;
            let mut rows: Vec<Vec<String>> = vec![];
            while j < lines.len() && lines[j].trim_start().starts_with('|') {
                let c = cells(lines[j]);
                if c.len() == header.len() {
                    rows.push(c);
                }
                j += 1;
            }
            if !rows.is_empty() && header.len() >= 2 {
                // the key column: the first one whose cells are mostly identifiers, else the first column when its cells are
                // distinct names rather than numbers
                let ident = |c: &str| c.len() <= 40 && !codes(c).is_empty() && number(c).is_none();
                let distinct_in = |k: usize| rows.iter().map(|r| r[k].to_lowercase()).collect::<HashSet<_>>().len() * 10 >= rows.len() * 9;
                let key = (0..header.len()).find(|&k| rows.iter().filter(|r| ident(&r[k])).count() * 10 >= rows.len() * 6 && distinct_in(k)).or_else(|| {
                    let distinct: HashSet<&str> = rows.iter().map(|r| r[0].as_str()).collect();
                    (distinct.len() == rows.len() && rows.iter().all(|r| number(&r[0]).is_none() && !r[0].is_empty())).then_some(0)
                });
                let pair = key.is_none() && header.len() >= 3 && {
                    let distinct: HashSet<(&str, &str)> = rows.iter().map(|r| (r[0].as_str(), r[1].as_str())).collect();
                    distinct.len() == rows.len() && rows.iter().all(|r| number(&r[0]).is_none() && number(&r[1]).is_none())
                };
                if let Some(key) = key.or(pair.then_some(0)) {
                    let name = if sheet.is_empty() { file.split(['_', '.']).next().unwrap_or("").to_string() } else { sheet.clone() };
                    let t = self.table_id(&name, &header);
                    self.tables[t].key = key;
                    for r in rows {
                        let k = if pair { format!("{} · {}", r[0], r[1]) } else { r[key].clone() };
                        if pair {
                            let v = self.parts.entry(r[0].to_lowercase()).or_default();
                            if !v.iter().any(|x| x.1 == k.to_lowercase()) {
                                v.push((r[1].to_lowercase(), k.to_lowercase()));
                            }
                            self.max_words = self.max_words.max(r[0].split_whitespace().count().min(6));
                        }
                        if !self.members[t].iter().any(|m| m.eq_ignore_ascii_case(&k)) {
                            self.members[t].push(k.to_lowercase());
                        }
                        for (c, h) in header.iter().enumerate() {
                            if c != key && !(pair && c == 1) && !r[c].is_empty() {
                                self.add(&k, pos, Event::Value { turn: msg, attr: h.clone(), value: r[c].clone() });
                            }
                        }
                        self.add(&k, pos, Event::Row { table: t, turn: msg, source: source.clone(), cells: r });
                    }
                }
            }
            i = j;
        }
    }

    /// Attached documents ("# Kind: Subject" / "Slide 1: Title", then "Key: value" terms) and Mermaid diagrams.
    fn read_attachments(&mut self, pos: usize, msg: u32, lines: &[&str]) {
        let starts: Vec<usize> = (0..lines.len()).filter(|&i| lines[i].trim().starts_with("[Attached: ")).collect();
        for (n, &s) in starts.iter().enumerate() {
            let file = lines[s].trim().trim_start_matches("[Attached: ").trim_end_matches(']').to_string();
            let end = starts.get(n + 1).copied().unwrap_or(lines.len());
            let body = &lines[s + 1..end];
            if body.iter().any(|l| l.trim().starts_with("```mermaid")) {
                self.read_diagram(pos, msg, &file, body);
                continue;
            }
            let lower = file.to_lowercase();
            if !(lower.ends_with(".docx") || lower.ends_with(".pptx") || lower.ends_with(".pdf") || lower.ends_with(".md") || lower.ends_with(".txt")) {
                continue;
            }
            let title = body.iter().map(|l| l.trim()).find_map(|l| {
                l.strip_prefix("# ").or_else(|| l.strip_prefix("Slide 1: ")).map(|t| t.trim().to_string())
            });
            let Some(title) = title else { continue };
            let subject = title.split_once(": ").map(|x| x.1.trim().to_string()).unwrap_or(title.clone());
            let text = body.join("\n");
            let mut sents: Vec<String> = vec![];
            for st in sentences(&text) {
                if st.starts_with('#') || st.starts_with("Slide ") || sents.contains(&st) {
                    continue;
                }
                if let Some((k, v)) = key_value(&st) {
                    if !v.eq_ignore_ascii_case(&subject) {
                        self.add(&subject, pos, Event::Value { turn: msg, attr: k, value: v });
                    }
                }
                if sents.len() < 40 {
                    sents.push(st);
                }
            }
            self.add(&subject, pos, Event::Doc { turn: msg, source: file.clone(), sentences: sents });
        }
    }

    fn read_diagram(&mut self, pos: usize, msg: u32, file: &str, body: &[&str]) {
        let mut label: HashMap<String, String> = HashMap::new();
        let mut edges: Vec<(String, String)> = vec![];
        let node = |part: &str, label: &mut HashMap<String, String>| -> Option<String> {
            let p = part.trim();
            let id: String = p.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            if id.is_empty() {
                return None;
            }
            if let Some(l) = p.split('"').nth(1) {
                label.insert(id.clone(), l.trim().to_string());
            }
            Some(id)
        };
        for l in body.iter().map(|l| l.trim()) {
            if l.starts_with("```") || l.starts_with("graph") || l.starts_with("flowchart") {
                continue;
            }
            if let Some((a, b)) = l.split_once("-->") {
                let b = b.trim_start();
                let b = match b.strip_prefix('|') { Some(x) => x.split_once('|').map(|y| y.1).unwrap_or(b), None => b };
                if let (Some(x), Some(y)) = (node(a, &mut label), node(b, &mut label)) {
                    edges.push((x, y));
                }
            } else {
                node(l, &mut label);
            }
        }
        let org = label.values().filter(|l| l.contains(" · ")).count() * 2 > label.len();
        let name = |id: &str| label.get(id).map(|l| l.split(" · ").next().unwrap_or(l).trim().to_string()).unwrap_or(id.to_string());
        if org {
            for (id, l) in &label {
                if let Some((_, title)) = l.split_once(" · ") {
                    self.add(&name(id), pos, Event::Value { turn: msg, attr: "title".into(), value: title.trim().to_string() });
                }
            }
        }
        for (a, b) in edges {
            let (na, nb) = (name(&a), name(&b));
            if org {
                self.add(&nb, pos, Event::Value { turn: msg, attr: "reports to".into(), value: na });
            } else {
                self.add(&na, pos, Event::Value { turn: msg, attr: "next step".into(), value: nb.clone() });
                self.add(&nb, pos, Event::Value { turn: msg, attr: "previous step".into(), value: na });
            }
        }
        let _ = file;
    }

    /// Change sentences: a change cue and a known record (or an identifier) before the new value.
    fn read_changes(&mut self, pos: usize, msg: u32, text: &str) {
        for s in sentences(text) {
            if !has_change_cue(&s) {
                continue;
            }
            if self.sequence_edit(pos, msg, &s) {
                continue;
            }
            let mut found = self.records_in(&s, true);
            if found.is_empty() {
                let sw = words(&s);
                let sc = content(&s);
                let mut docs: Vec<(String, String)> = self
                    .events
                    .iter()
                    .filter(|(_, v)| v.iter().any(|e| matches!(e.1, Event::Doc { .. })))
                    .filter(|(k, _)| overlap(&sc, k) > 0)
                    .filter_map(|(k, _)| self.attrs_of(k).into_iter().find(|a| attr_score(a, &sw) >= 1.0).map(|a| (k.clone(), a)))
                    .collect();
                docs.sort();
                if docs.len() == 1 {
                    found = vec![(0, docs[0].0.clone())];
                } else if let Some((at, _)) = value_of(&s) {
                    // prose: "Update on Tidewater Catering: we renegotiated, the monthly fee is now $8,200" -> a new record named
                    // before the value, with the noun phrase just before it as the attribute
                    let head = &s[..at.min(s.len())];
                    let names = crate::ledger::phrases(head);
                    let first = names.iter().filter_map(|n| head.to_lowercase().find(n.as_str()).map(|p| (p, n.clone()))).min();
                    let attr = noun_before(head);
                    let (Some((p, n)), Some(a)) = (first, attr) else { continue };
                    // the name as written (the lowercase copy can differ in length for some letters: then skip)
                    let Some(disp) = s.get(p..p + n.len()).filter(|d| d.to_lowercase() == n).map(str::to_string) else { continue };
                    let v = value_of(&s).map(|v| v.1);
                    if !words(&a).iter().any(|w| words(&disp).contains(w)) {
                        self.add(&disp, pos, Event::Change { turn: msg, text: s.clone(), attr: Some(a), value: v });
                    }
                    continue;
                } else {
                    continue;
                }
            }
            let val = value_of(&s);
            let at = val.as_ref().map(|v| v.0).unwrap_or(usize::MAX);
            // the records the sentence is about: those named before the new value ("Priya now reports to Rafael": Priya)
            let subjects: Vec<String> = found.iter().filter(|(p, _)| *p < at).map(|x| x.1.clone()).collect();
            let subjects = if subjects.is_empty() { found.iter().take(1).map(|x| x.1.clone()).collect() } else { subjects };
            let sw = words(&s);
            for k in &subjects {
                let (attr, value) = self.attr_of(k, &sw, val.as_ref().map(|v| v.1.as_str()));
                // "X is now followed by "A", then "B"": A's next step is B as well
                let q = quoted(&s);
                if attr.as_deref() == Some("next step") && q.len() >= 3 && q[0].eq_ignore_ascii_case(&self.names.get(k).cloned().unwrap_or_default()) {
                    let (a, b) = (q[1].clone(), q[2].clone());
                    self.add(&a, pos, Event::Change { turn: msg, text: s.clone(), attr: Some("next step".into()), value: Some(b) });
                }
                self.add(k, pos, Event::Change { turn: msg, text: s.clone(), attr, value });
            }
        }
    }

    /// A step added to or removed from a sequence ("we added "X" right after "Y"", "inserted "X" before "Y"",
    /// "removed "X""): the neighbours' next / previous steps change with it. Returns whether the sentence was one.
    fn sequence_edit(&mut self, pos: usize, msg: u32, s: &str) -> bool {
        let l = s.to_ascii_lowercase();
        let q = quoted(s);
        let cur = |e: &Self, k: &str, a: &str| e.history(&k.to_lowercase(), a).last().map(|x| x.1.clone());
        let ch = |e: &mut Self, k: &str, a: &str, v: Option<String>| {
            e.add(k, pos, Event::Change { turn: msg, text: s.to_string(), attr: Some(a.to_string()), value: v });
        };
        if (l.contains("added") || l.contains("inserted")) && q.len() >= 2 {
            let (new, other) = (q[0].clone(), q[1].clone());
            let known = |e: &Self, k: &str| e.history(&k.to_lowercase(), "next step").len() + e.history(&k.to_lowercase(), "previous step").len() > 0;
            if !known(self, &other) {
                return false;
            }
            if l.contains(" after ") {
                let old_next = cur(self, &other, "next step");
                ch(self, &other, "next step", Some(new.clone()));
                ch(self, &new, "previous step", Some(other.clone()));
                if let Some(nx) = old_next {
                    ch(self, &new, "next step", Some(nx.clone()));
                    ch(self, &nx, "previous step", Some(new.clone()));
                }
                return true;
            }
            if l.contains(" before ") {
                let old_prev = cur(self, &other, "previous step");
                ch(self, &other, "previous step", Some(new.clone()));
                ch(self, &new, "next step", Some(other.clone()));
                if let Some(pv) = old_prev {
                    ch(self, &new, "previous step", Some(pv.clone()));
                    ch(self, &pv, "next step", Some(new.clone()));
                }
                return true;
            }
        }
        if l.contains("removed") && !q.is_empty() {
            let gone = q[0].clone();
            let (pv, nx) = (cur(self, &gone, "previous step"), cur(self, &gone, "next step"));
            if pv.is_none() && nx.is_none() {
                return false;
            }
            if let Some(p) = &pv {
                ch(self, p, "next step", nx.clone());
            }
            if let Some(n) = &nx {
                ch(self, n, "previous step", pv.clone());
            }
            return true;
        }
        false
    }

    /// Which attribute of record `k` a change sentence sets (its words, else the attribute whose known values hold the new
    /// value), and the value with the attribute's own words stripped ("reports to Rafael Okafor" -> "Rafael Okafor").
    fn attr_of(&self, k: &str, sw: &[String], value: Option<&str>) -> (Option<String>, Option<String>) {
        let attrs = self.attrs_of(k);
        let mut best: Option<(f32, String)> = None;
        for a in &attrs {
            let sc = attr_score(a, sw);
            if sc > 0.0 && best.as_ref().is_none_or(|b| sc > b.0) {
                best = Some((sc, a.clone()));
            }
        }
        if best.is_none() {
            if let Some(v) = value {
                let lv = v.to_lowercase();
                best = attrs.iter().find(|a| self.domain.get(&a.to_lowercase()).is_some_and(|d| d.contains(&lv))).map(|a| (1.0, a.clone()));
            }
        }
        let Some((_, a)) = best else { return (None, value.map(String::from)) };
        let v = value.map(|v| {
            let strip: HashSet<String> = words(&a).into_iter().chain(aliases(&a).iter().map(|x| x.to_string())).chain(["to", "by", "on", "at", "of"].map(String::from)).collect();
            let mut rest = v;
            loop {
                let w = rest.split_whitespace().next().unwrap_or("");
                let lw = w.to_lowercase();
                if !w.is_empty() && (strip.contains(&lw) || strip.iter().any(|x| x.len() >= 5 && lw.len() >= 5 && stem(x) == stem(&lw))) && rest.len() > w.len() {
                    rest = rest[w.len()..].trim_start();
                } else {
                    break;
                }
            }
            rest.to_string()
        });
        (Some(a), v)
    }

    /// The attribute names record `k` has values for, first seen first.
    fn attrs_of(&self, k: &str) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        for (_, e) in self.events.get(k).map(|v| v.as_slice()).unwrap_or(&[]) {
            let attr = match e {
                Event::Value { attr, .. } => attr,
                Event::Change { attr: Some(a), .. } => a,
                _ => continue,
            };
            if !out.iter().any(|a| a.eq_ignore_ascii_case(attr)) {
                out.push(attr.clone());
            }
        }
        out
    }

    /// Known records named in `t` as (byte position, lowercase key), in order: identifiers (also unknown ones when
    /// `new_codes`), and record names (word n-grams, written as the record is: "status" is not the record "Status").
    fn records_in(&self, t: &str, new_codes: bool) -> Vec<(usize, String)> {
        let mut out: Vec<(usize, String)> = vec![];
        let lt = t.to_lowercase();
        for c in codes(t) {
            let known = self.events.contains_key(&c);
            if (known || (new_codes && c.contains('-') && c.len() >= 5)) && !out.iter().any(|x| x.1 == c) {
                out.push((lt.find(&c).unwrap_or(usize::MAX), c));
            }
        }
        let ws: Vec<&str> = t.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '-' || c == '&' || c == '.')).filter(|w| !w.is_empty()).collect();
        for n in (1..=self.max_words.max(1)).rev() {
            for w in ws.windows(n) {
                let cand = w.join(" ").trim_end_matches('.').trim_end_matches("'s").to_string();
                let k = cand.to_lowercase();
                if k.len() < 4 || out.iter().any(|x| x.1 == k || x.1.contains(&k)) {
                    continue;
                }
                if let Some(v) = self.parts.get(&k) {
                    for (p1, key) in v {
                        if lt.contains(p1.as_str()) && !out.iter().any(|x| &x.1 == key) {
                            out.push((lt.find(&k).unwrap_or(usize::MAX), key.clone()));
                        }
                    }
                }
                if let Some(disp) = self.names.get(&k) {
                    if let Some(p) = t.find(disp.as_str()) {
                        if disp.chars().next().is_some_and(|c| c.is_uppercase() || c.is_ascii_digit()) {
                            out.push((p, k));
                        }
                    }
                }
            }
        }
        out.sort();
        out
    }

    /// The latest row of record `k` in each table, oldest table first.
    fn latest_rows(&self, k: &str) -> Vec<(usize, u32, String, Vec<String>)> {
        let mut by: Vec<(usize, u32, String, Vec<String>)> = vec![];
        for (_, e) in self.events.get(k).map(|v| v.as_slice()).unwrap_or(&[]) {
            if let Event::Row { table, turn, source, cells } = e {
                match by.iter_mut().find(|x| x.0 == *table) {
                    Some(x) => *x = (*table, *turn, source.clone(), cells.clone()),
                    None => by.push((*table, *turn, source.clone(), cells.clone())),
                }
            }
        }
        by
    }

    /// Value history of attribute `a` for record `k`: (turn, value); a repeated value keeps its latest turn.
    fn history(&self, k: &str, a: &str) -> Vec<(u32, String)> {
        let mut h: Vec<(u32, String)> = vec![];
        for (_, e) in self.events.get(k).map(|v| v.as_slice()).unwrap_or(&[]) {
            let v = match e {
                Event::Value { turn, attr, value } if attr.eq_ignore_ascii_case(a) => Some((*turn, value.clone())),
                Event::Change { turn, attr: Some(at), value: Some(v), .. } if at.eq_ignore_ascii_case(a) => Some((*turn, v.clone())),
                _ => None,
            };
            if let Some((turn, v)) = v {
                match h.last_mut() {
                    Some(l) if l.1 == v => l.0 = turn,
                    _ => h.push((turn, v)),
                }
            }
        }
        h
    }

    /// Evidence lines for `question` (empty when it names no record this conversation holds and asks for no ranking).
    /// `messages` = the conversation's message count, for "turn i of n" labels.
    pub fn answer(&self, question: &str, messages: u32) -> Vec<String> {
        let n = messages;
        let qw = words(question);
        let qc = content(question);
        let mut ents: Vec<String> = self.records_in(question, false).into_iter().map(|x| x.1).collect();
        // a question that names no record ("our primary brand colour"): the documents whose subject it shares words with
        if ents.is_empty() {
            let mut docs: Vec<(usize, String)> = self
                .events
                .iter()
                .filter(|(_, v)| v.iter().any(|e| matches!(e.1, Event::Doc { .. })))
                .map(|(k, _)| (overlap(&qc, k), k.clone()))
                .filter(|(o, k)| *o > 0 && self.attrs_of(k).iter().any(|a| attr_score(a, &qw) >= 0.5))
                .collect();
            docs.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            ents = docs.into_iter().take(2).map(|x| x.1).collect();
        }
        ents.truncate(MAX_ENTITIES);
        let mut out: Vec<String> = vec![];
        let mut current: Vec<(String, String, String)> = vec![]; // (record, attribute, value) for the aggregates
        for k in &ents {
            let name = self.names.get(k).cloned().unwrap_or(k.clone());
            let rows = self.latest_rows(k);
            for (t, turn, source, cells) in &rows {
                let tb = &self.tables[*t];
                let shown: Vec<String> = tb
                    .header
                    .iter()
                    .enumerate()
                    .map(|(c, h)| match self.history(k, h).last() {
                        Some((tt, v)) if c != tb.key && *tt > *turn && v != &cells[c] => format!("{h}: {v} (changed at turn {}; was {})", tt + 1, cells[c]),
                        _ => format!("{h}: {}", cells[c]),
                    })
                    .collect();
                out.push(format!("Current record {name} ({source}, turn {} of {n}): {}", turn + 1, shown.join(" | ")));
            }
            // the asked attributes: current value with its history
            let attrs = self.attrs_of(k);
            let scored: Vec<(f32, &String)> = attrs.iter().map(|a| (attr_score(a, &qw), a)).filter(|x| x.0 >= 0.5).collect();
            // a weaker match that shares a word with a full one is its sibling ("previous step" next to "next step"): left out
            let share = |a: &str, b: &str| words(a).iter().any(|w| words(b).contains(w));
            let asked: Vec<&String> =
                scored.iter().filter(|x| x.0 >= 1.0 || !scored.iter().any(|y| y.0 >= 1.0 && y.1 != x.1 && share(x.1, y.1))).map(|x| x.1).collect();
            for a in &asked {
                let hist = self.history(k, a);
                if let Some((tt, v)) = hist.last() {
                    let earlier: Vec<String> = hist[..hist.len() - 1].iter().rev().take(3).map(|(t2, v2)| format!("{v2} (turn {}, replaced)", t2 + 1)).collect();
                    let e = if earlier.is_empty() { String::new() } else { format!("; earlier: {}", earlier.join(", ")) };
                    out.push(format!("Current {a} of {name}: {v} (as of turn {} of {n}){e}", tt + 1));
                    current.push((name.clone(), a.to_string(), v.clone()));
                }
            }
            // what no attribute covers: the latest document version's matching sentences and the matching changes; the newest
            // of them is marked
            let covered: Vec<String> = asked.iter().flat_map(|a| words(a)).collect();
            let rest: Vec<String> = qc.iter().filter(|w| !covered.iter().any(|c| word_match(c, w)) && !words(&name).contains(w)).cloned().collect();
            if asked.is_empty() || rest.len() >= 2 {
                let qc = if asked.is_empty() { qc.clone() } else { rest };
                let mut cands: Vec<(u32, String)> = vec![];
                let ev = self.events.get(k).map(|v| v.as_slice()).unwrap_or(&[]);
                if let Some(Event::Doc { turn, source, sentences }) = ev.iter().rev().map(|x| &x.1).find(|e| matches!(e, Event::Doc { .. })) {
                    let mut best: Vec<(usize, &String)> = sentences.iter().map(|s| (overlap(&qc, s), s)).filter(|x| x.0 > 0).collect();
                    best.sort_by_key(|x| std::cmp::Reverse(x.0));
                    let pick: Vec<&str> = best.iter().take(2).map(|x| x.1.as_str()).collect();
                    if !pick.is_empty() {
                        cands.push((*turn, format!("From the latest version of {source} about {name} (turn {} of {n}): {}", turn + 1, pick.join(" "))));
                    }
                }
                let mut ch: Vec<(usize, u32, &String)> = ev
                    .iter()
                    .filter_map(|x| match &x.1 {
                        Event::Change { turn, text, attr: None, .. } => Some((overlap(&qc, text), *turn, text)),
                        _ => None,
                    })
                    .collect();
                let has_overlap = ch.iter().any(|c| c.0 > 1);
                ch.retain(|c| !has_overlap || c.0 > 1);
                ch.sort_by_key(|x| std::cmp::Reverse(x.1));
                for (_, turn, text) in ch.into_iter().take(2) {
                    cands.push((turn, format!("Change about {name} (turn {} of {n}): {text}", turn + 1)));
                }
                cands.sort_by_key(|c| c.0);
                let newest = cands.len().saturating_sub(1);
                for (i, (_, l)) in cands.into_iter().enumerate() {
                    out.push(if i == newest { format!("{l} [latest]") } else { l });
                }
            }
        }
        // aggregates over the current values of one attribute
        if current.len() >= 2 {
            let attr = current[0].1.clone();
            let vals: Vec<(&String, &String, f64)> = current.iter().filter(|c| c.1 == attr).filter_map(|c| number(&c.2).map(|x| (&c.0, &c.2, x))).collect();
            if vals.len() >= 2 {
                let like = vals[0].1.clone();
                let terms: Vec<String> = vals.iter().map(|(nm, v, _)| format!("{nm} {v}")).collect();
                if any_cue(question, SUM_CUES) {
                    let s: f64 = vals.iter().map(|x| x.2).sum();
                    out.push(format!("Computed by terrabeam from the current values: {} = {}", terms.join(" + "), fmt_number(s, &like)));
                } else if any_cue(question, DIFF_CUES) && vals.len() == 2 {
                    let d = (vals[0].2 - vals[1].2).abs();
                    out.push(format!("Computed by terrabeam from the current values: difference between {} and {} = {}", terms[0], terms[1], fmt_number(d, &like)));
                } else if any_cue(question, AVG_CUES) {
                    let s: f64 = vals.iter().map(|x| x.2).sum::<f64>() / vals.len() as f64;
                    out.push(format!("Computed by terrabeam from the current values: average of {} = {}", terms.join(", "), fmt_number(s, &like)));
                }
            }
        }
        // rankings over a whole table ("our three largest open opportunities by current amount")
        let high = any_cue(question, HIGH_CUES);
        if ents.len() < 2 && (high || any_cue(question, LOW_CUES)) {
            if let Some(line) = self.ranking(&qw, high, n) {
                out.push(line);
            }
        }
        let mut used = 0;
        out.retain(|l| {
            used += l.len() + 1;
            used <= MAX_CHARS
        });
        out
    }

    /// The best-matching numeric column of any table, every record's current value of it (changes applied), sorted.
    fn ranking(&self, qw: &[String], high: bool, n: u32) -> Option<String> {
        // the word after "by" names the ranked column ("largest open opportunities by current amount")
        let by: Vec<&String> = qw.iter().skip_while(|w| *w != "by").skip(1).take(2).collect();
        let mut best: Option<(f32, usize, usize)> = None;
        for (t, tb) in self.tables.iter().enumerate() {
            if self.members[t].len() < 3 {
                continue;
            }
            for (c, h) in tb.header.iter().enumerate() {
                // a ranking is over a numeric value column, never the record's own key
                if c == tb.key {
                    continue;
                }
                let numeric = self.members[t].iter().filter(|k| self.history(k, h).last().is_some_and(|v| number(&v.1).is_some())).count();
                if numeric * 10 < self.members[t].len() * 6 {
                    continue;
                }
                let sc = attr_score(h, qw) + if words(h).iter().any(|w| by.iter().any(|b| word_match(w, b))) { 0.5 } else { 0.0 };
                if sc >= 0.5 && best.is_none_or(|b| sc > b.0) {
                    best = Some((sc, t, c));
                }
            }
        }
        let (_, t, c) = best?;
        let tb = &self.tables[t];
        let mut rows: Vec<(f64, String)> = vec![];
        let mut last_turn = 0;
        for k in &self.members[t] {
            let Some((_, turn, _, cells)) = self.latest_rows(k).into_iter().find(|r| r.0 == t) else { continue };
            last_turn = last_turn.max(turn);
            let cur: Vec<String> = (0..tb.header.len())
                .map(|j| if j == tb.key { cells[j].clone() } else { self.history(k, &tb.header[j]).last().map(|x| x.1.clone()).unwrap_or(cells[j].clone()) })
                .collect();
            if let Some(x) = number(&cur[c]) {
                rows.push((x, cur.join(" | ")));
            }
        }
        if rows.len() < 3 {
            return None;
        }
        rows.sort_by(|a, b| if high { b.0.total_cmp(&a.0) } else { a.0.total_cmp(&b.0) });
        let list: Vec<String> = rows.iter().take(MAX_RANK).map(|r| format!("[{}]", r.1)).collect();
        Some(format!(
            "Every record of the table with columns {} at its current value (all later changes applied, as of turn {} of {n}), by {} {}: {}",
            tb.header.join(" | "),
            last_turn + 1,
            tb.header[c],
            if high { "highest first" } else { "lowest first" },
            list.join(" ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AP1: &str = "Accounts payable aging:\n\n[Attached: ap_aging_003.xlsx]\nSheet \"AP aging\":\n| invoice | vendor | amount | due | status |\n|---|---|---|---|---|\n| INV-120934 | Helixa Staffing | 232,150 | May 16, 2027 | Approved |\n| INV-130635 | Corvane Cloud | 158,800 | March 10, 2027 | Scheduled |\n| INV-145344 | Datastitch Labs | 222,550 | January 7, 2027 | On hold |";
    const AP2: &str = "Latest AP aging:\n\n[Attached: ap_aging_015.xlsx]\nSheet \"AP aging\":\n| invoice | vendor | amount | due | status |\n|---|---|---|---|---|\n| INV-120934 | Helixa Staffing | 232,150 | May 16, 2027 | Paid |\n| INV-130635 | Corvane Cloud | 161,000 | March 10, 2027 | Scheduled |\n| INV-145344 | Datastitch Labs | 222,550 | January 7, 2027 | On hold |";

    fn ev(turns: &[&str]) -> Evidence {
        let mut e = Evidence::default();
        let t: Vec<(u32, &str)> = turns.iter().enumerate().map(|(i, s)| (i as u32 * 2, *s)).collect();
        e.sync(&t);
        e
    }

    #[test]
    fn the_latest_upload_and_later_corrections_win() {
        let e = ev(&[AP1, "Thanks.", AP2, "Correction: invoice INV-130635 amount is $163,500, not $161,000."]);
        let all = e.answer("What is the amount of invoice INV-130635?", 9).join("\n");
        assert!(all.contains("Current amount of INV-130635: $163,500 (as of turn 7 of 9); earlier: 161,000 (turn 5, replaced), 158,800 (turn 1, replaced)"), "{all}");
        assert!(all.contains("ap_aging_015.xlsx, sheet AP aging, turn 5 of 9"), "{all}");
        assert!(all.contains("amount: $163,500 (changed at turn 7; was 161,000)"), "{all}");
    }

    #[test]
    fn sums_use_current_values() {
        let e = ev(&[AP1, AP2]);
        let a = e.answer("What is the combined amount of invoices INV-130635 and INV-145344, with any corrections since?", 5);
        assert!(a.iter().any(|l| l == "Computed by terrabeam from the current values: INV-130635 161,000 + INV-145344 222,550 = 383,550"), "{a:#?}");
    }

    #[test]
    fn named_records_and_changes_without_the_column_name() {
        let cs = "Customer health export:\n\n[Attached: health_004.xlsx]\nSheet \"Health\":\n| account | csm | health | renewal |\n|---|---|---|---|\n| Northwind Media | Elif Oyelaran | 75 | December 2, 2027 |\n| Harbor Manufacturing | Linnea Valdivia | 61 | March 3, 2028 |\n| Orchard Credit Union | Tomas Reyes | 88 | December 2, 2027 |";
        let e = ev(&[cs, "Account change: the CSM for Northwind Media is now Dmitri Halloran.", "Orchard Credit Union renewal moved to April 2, 2027 (was December 2, 2027)."]);
        let a = e.answer("Who is the CSM for Northwind Media?", 7).join("\n");
        assert!(a.contains("Current csm of Northwind Media: Dmitri Halloran (as of turn 3 of 7); earlier: Elif Oyelaran (turn 1, replaced)"), "{a}");
        let b = e.answer("When does Orchard Credit Union renew?", 7).join("\n");
        assert!(b.contains("Current renewal of Orchard Credit Union: April 2, 2027 (as of turn 5 of 7)"), "{b}");
        let p = "[Attached: pipe_001.xlsx]\nSheet \"Opportunities\":\n| opp_id | account | stage |\n|---|---|---|\n| OPP-1 | Acme | Discovery |\n| OPP-2 | Beta | Proposal |";
        let e = ev(&[p, "Update: OPP-1 (Acme) moved to Proposal."]);
        let c = e.answer("What stage is opportunity OPP-1 in now?", 5).join("\n");
        assert!(c.contains("Current stage of OPP-1: Proposal (as of turn 3 of 5)"), "{c}");
    }

    #[test]
    fn documents_and_diagrams() {
        let pol = "Here's the policy:\n\n[Attached: expense_policy_004.docx]\n\n# Travel and expense policy: APAC region\n\n## Limits\n\nHotel cap: $290 per night. Daily meal allowance: $55. Expenses above $8,000 need VP approval.";
        let e = ev(&[pol, "Policy change for the APAC region: the hotel cap is now $405 per night (was $290).", "Policy change for the APAC region: VP approval is now needed above $9,000."]);
        let a = e.answer("What is the hotel cap per night for the APAC region?", 7).join("\n");
        assert!(a.contains("Current Hotel cap of APAC region: $405 per night (as of turn 3 of 7)"), "{a}");
        let b = e.answer("Above what amount do expenses need VP approval in the APAC region?", 7).join("\n");
        assert!(b.contains("Change about APAC region (turn 5 of 7): Policy change for the APAC region: VP approval is now needed above $9,000. [latest]"), "{b}");
        let org = "Org chart:\n\n[Attached: sales_org_001.mmd]\n```mermaid\ngraph TD\n  P0[\"Nikolai Nakamura · VP Sales\"]\n  P1[\"Tariq Moreau · Regional Director\"]\n  P2[\"Priya Kowalczyk · Regional Director\"]\n  P0 --> P1\n  P0 --> P2\n```";
        let flow = "Process:\n\n[Attached: deal_desk_002.mmd]\n```mermaid\nflowchart LR\n  S0[\"Rep drafts quote\"] --> S1[\"Sales manager review\"]\n  S1[\"Sales manager review\"] --> S2[\"Finance approval\"]\n```";
        let e = ev(&[org, flow, "Org change effective Monday: Priya Kowalczyk now reports to Tariq Moreau.",
            "Updated: in Deal desk, \"Sales manager review\" is now followed by \"Procurement portal upload\", then \"Finance approval\"."]);
        let c = e.answer("According to the current org chart, who does Priya Kowalczyk report to?", 9).join("\n");
        assert!(c.contains("Current reports to of Priya Kowalczyk: Tariq Moreau (as of turn 5 of 9); earlier: Nikolai Nakamura"), "{c}");
        let d = e.answer("In the current deal desk process, which step comes right after \"Sales manager review\"?", 9).join("\n");
        assert!(d.contains("Current next step of Sales manager review: Procurement portal upload"), "{d}");
        let f = e.answer("In the current deal desk process, which step comes right after \"Procurement portal upload\"?", 9).join("\n");
        assert!(f.contains("Current next step of Procurement portal upload: Finance approval"), "{f}");
    }

    #[test]
    fn inserted_steps_and_two_column_keys() {
        let flow = "[Attached: review_002.mmd]\n```mermaid\nflowchart LR\n  S0[\"Draft\"] --> S1[\"Legal review\"]\n  S1[\"Legal review\"] --> S2[\"Stakeholder sign-off\"]\n```";
        let e = ev(&[flow, "Process change for Content review: we added \"Product marketing check\" right after \"Legal review\"; everything else stays in the same order."]);
        let a = e.answer("Which step comes right after \"Legal review\"?", 5).join("\n");
        assert!(a.contains("Current next step of Legal review: Product marketing check"), "{a}");
        let b = e.answer("Which step comes right after \"Product marketing check\"?", 5).join("\n");
        assert!(b.contains("Current next step of Product marketing check: Stakeholder sign-off"), "{b}");
        let perf = "[Attached: performance_report_003.xlsx]\nSheet \"Performance\":\n| campaign | channel | spend | leads |\n|---|---|---|---|\n| Autumn Brand Lift 2028 | Paid social | 12,000 | 340 |\n| Autumn Brand Lift 2028 | Content syndication | 8,000 | 120 |\n| Winter Blitz 2027 | Paid social | 9,000 | 410 |";
        let e = ev(&[perf]);
        let c = e.answer("How many leads did Content syndication produce for Autumn Brand Lift 2028, according to the latest performance report?", 3).join("\n");
        assert!(c.contains("Current leads of Autumn Brand Lift 2028 · Content syndication: 120"), "{c}");
    }

    #[test]
    fn more_change_phrasings() {
        let deck = "[Attached: brand_guidelines_014.pptx]\nSlide 1: Brand guidelines\n- Larkspur Systems\n\nSlide 2: Colour\n- Primary: #E66033\n- Accent: #4AFA57";
        let brief = "[Attached: campaign_brief_003.docx]\n\n# Campaign brief: Q2 Partner Blitz 2027\n\nCampaign: Q2 Partner Blitz 2027. Budget: $640,000. Launch date: March 23, 2027. Owner: Leila Novak.";
        let e = ev(&[deck, brief, "Brand refresh: the primary colour changes from #E66033 to #656FF1, effective immediately.",
            "The Q2 Partner Blitz 2027 launch moves to July 2, 2027.", "Corentin Haddad is taking over Q2 Partner Blitz 2027 as campaign owner."]);
        let a = e.answer("What is our primary brand colour now (hex)?", 11).join("\n");
        assert!(a.contains("Current Primary of Brand guidelines: #656FF1"), "{a}");
        let b = e.answer("When does Q2 Partner Blitz 2027 launch, and who is its owner?", 11).join("\n");
        assert!(b.contains("Current Launch date of Q2 Partner Blitz 2027: July 2, 2027") && b.contains("Current Owner of Q2 Partner Blitz 2027: Corentin Haddad"), "{b}");
        assert!(!b.contains("Current Campaign of"), "{b}");
    }

    #[test]
    fn acronyms_stems_and_colon_values() {
        let pol = "[Attached: leave_policy_007.docx]\n\n# Leave policy: Canada\n\nAnnual paid time off: 16 days. Parental leave: 12 weeks.";
        let esc = "[Attached: escalation_report_004.docx]\n\n# Escalation report: ESC-52219\n\nSeverity: Sev 2. Owner: Henrik Halloran. Root cause: misconfigured SSO. Target resolution: March 12, 2027.";
        let e = ev(&[pol, esc, "Policy update for Canada: annual PTO is now 19 days (was 16).",
            "Post-incident review revised the root cause of ESC-52219: storage latency.", "ESC-52219 now owned by Rafael Ruiz.", "ESC-52219 was re-classified as Sev 1."]);
        let a = e.answer("How many days of annual PTO do employees in Canada get?", 13).join("\n");
        assert!(a.contains("Current Annual paid time off of Canada: 19 days"), "{a}");
        let b = e.answer("Write the status line for ESC-52219: severity, owner, root cause and target resolution date, with the current values.", 13).join("\n");
        assert!(b.contains("Current Root cause of ESC-52219: storage latency") && b.contains("Current Owner of ESC-52219: Rafael Ruiz") && b.contains("Current Severity of ESC-52219: Sev 1"), "{b}");
    }

    #[test]
    fn prose_changes_make_records() {
        let e = ev(&["Update on Tidewater Catering: we renegotiated, the monthly fee is now $8,200 starting next invoice.",
            "Harbor Manufacturing signed an amendment adding DR capacity; their monthly recurring charge is now $13,300."]);
        let a = e.answer("What is the monthly fee in the Tidewater Catering contract?", 5).join("\n");
        assert!(a.contains("Current monthly fee of Tidewater Catering: $8,200 (as of turn 1 of 5)"), "{a}");
        let b = e.answer("What is the monthly recurring charge in the Harbor Manufacturing managed services agreement?", 5).join("\n");
        assert!(b.contains("Current monthly recurring charge of Harbor Manufacturing: $13,300"), "{b}");
    }

    #[test]
    fn rankings_cover_the_whole_table_with_changes_applied() {
        let e = ev(&[AP1, "Scope change: invoice INV-130635 amount is now $240,000 (was $158,800)."]);
        let a = e.answer("Which three invoices have the largest amount right now?", 5);
        let r = a.iter().find(|l| l.starts_with("Every record")).expect("ranking");
        let i1 = r.find("INV-130635").unwrap();
        let i2 = r.find("INV-120934").unwrap();
        assert!(i1 < i2 && r.contains("$240,000"), "{r}");
    }

    #[test]
    fn a_diverging_conversation_drops_later_records() {
        let mut e = ev(&[AP1, "Correction: invoice INV-130635 amount is $99,000."]);
        e.sync(&[(0, AP1), (2, "Never mind.")]);
        let a = e.answer("What is the amount of invoice INV-130635?", 3).join("\n");
        assert!(a.contains("Current amount of INV-130635: 158,800") && !a.contains("99,000"), "{a}");
    }

    #[test]
    fn values_and_numbers() {
        assert_eq!(value_of("The budget for matter M-2027215 was raised to $416,000 (was $114,000).").map(|v| v.1), Some("$416,000".into()));
        assert_eq!(value_of("Correction: invoice INV-1 amount is $5,100, not $4,100.").map(|v| v.1), Some("$5,100".into()));
        assert_eq!(value_of("Org change effective Monday: Priya Kowalczyk now reports to Rafael Okafor.").map(|v| v.1), Some("reports to Rafael Okafor".into()));
        assert_eq!(key_value("Hotel cap: $290 per night."), Some(("Hotel cap".into(), "$290 per night".into())));
        assert_eq!(key_value("Slide 3: Top deals"), None);
        assert_eq!(number("$1,436,580"), Some(1436580.0));
        assert_eq!(fmt_number(352050.0, "154,000"), "352,050");
        assert_eq!(fmt_number(1234.5, "$10"), "$1,234.50");
    }
    /// Offline check on workbench conversations (dev seeds): does the evidence block hold the current answer?
    /// `TB_WB=/mnt/optane/moonbeam3/data/wb_dev.jsonl cargo test -p terrabeam eval_workbench_evidence -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn eval_workbench_evidence() {
        use serde_json::Value;
        let path = std::env::var("TB_WB").unwrap();
        let norm = |t: &str| t.to_lowercase().replace([',', '$'], "");
        // (type/format) -> (tasks, evidence non-empty, answer in current lines, stale value shown as current)
        let mut by: std::collections::BTreeMap<String, (u32, u32, u32, u32)> = Default::default();
        let mut misses: Vec<String> = vec![];
        for line in std::io::BufRead::lines(std::io::BufReader::new(std::fs::File::open(&path).unwrap())) {
            let conv: Value = serde_json::from_str(&line.unwrap()).unwrap();
            let mut e = Evidence::default();
            let mut msgs: Vec<Value> = vec![serde_json::json!({"role": "system", "content": conv["system"]})];
            for st in conv["steps"].as_array().unwrap() {
                msgs.extend(st["turns"].as_array().unwrap().iter().cloned());
                let texts: Vec<(u32, String)> = msgs.iter().enumerate().filter(|(_, m)| m["role"] == "user").map(|(i, m)| (i as u32, m["content"].as_str().unwrap_or("").to_string())).collect();
                let tr: Vec<(u32, &str)> = texts.iter().map(|(i, t)| (*i, t.as_str())).collect();
                e.sync(&tr);
                for t in st["tasks"].as_array().unwrap() {
                    let q = t["question"].as_str().unwrap();
                    let a = e.answer(q, msgs.len() as u32 + 1);
                    let cur: Vec<String> = a.iter().filter(|l| l.ends_with("[latest]") || !(l.starts_with("Change") || l.starts_with("From the latest"))).map(|l| {
                        // the current part of a line: before "; earlier" and without "(... was X)" notes
                        let l = l.split("; earlier").next().unwrap();
                        let l = &l.split(" (as of turn").next().unwrap().split(" (turn").map(|x| x.split_once(" of ").map(|y| y.1.split_once("):").map(|z| z.1).unwrap_or(x)).unwrap_or(x)).collect::<Vec<_>>().join(" ");
                        let mut o = String::new();
                        for seg in l.split(" | ") { o.push_str(seg.split(" (changed at").next().unwrap()); o.push_str(" | "); }
                        norm(&o)
                    }).collect();
                    let ty = format!("{}/{}", t["type"].as_str().unwrap(), t["format"].as_str().unwrap_or("short"));
                    let mut golds: Vec<String> = t["gold"].as_array().unwrap().iter().map(|g| norm(g.as_str().unwrap())).collect();
                    if t["format"] == "mc" {
                        let opts: Vec<String> = t["options"].as_array().unwrap().iter().map(|o| norm(o.as_str().unwrap())).collect();
                        golds = golds.iter().filter_map(|g| g.chars().next().map(|c| (c as u8).wrapping_sub(b'a') as usize)).filter_map(|i| opts.get(i).cloned()).collect();
                    }
                    let d = &t["deliverable"];
                    let found = if d["kind"] == "csv" {
                        d["rows"].as_object().unwrap().iter().all(|(k, row)| row.as_object().unwrap().values().all(|v| cur.iter().any(|l| l.contains(&norm(k)) && l.contains(&norm(v.as_str().unwrap())))))
                    } else if d["kind"] == "required" {
                        d["required"].as_array().unwrap().iter().all(|v| cur.iter().any(|l| l.contains(&norm(v.as_str().unwrap()))))
                    } else if t["type"] == "calculation" {
                        golds.iter().all(|g| cur.iter().any(|l| l.starts_with("computed") && l.ends_with(&format!("= {g} | "))))
                    } else {
                        !golds.is_empty() && golds.iter().all(|g| cur.iter().any(|l| l.contains(g.as_str())))
                    };
                    let stale = t["stale"].as_array().map(|v| v.iter().any(|s| { let s = norm(s.as_str().unwrap()); let tok = |l: &String| l.split(|c: char| !(c.is_alphanumeric() || c == '.' || c == '#' || c == ' ')).any(|x| x.trim() == s) || l.split(" | ").any(|x| x.trim().ends_with(&format!(": {s}")) || x.trim() == s); cur.iter().filter(|l| tok(l)).any(|l| ((l.starts_with("current ") && !l.starts_with("current record")) || l.contains("[latest]")) && l.contains(&s) && !golds.iter().any(|g| l.contains(g.as_str()))) })).unwrap_or(false);
                    let x = by.entry(ty.clone()).or_default();
                    x.0 += 1; x.1 += (!a.is_empty()) as u32; x.2 += found as u32; x.3 += stale as u32;
                    if (if std::env::var("TB_STALE").is_ok() { stale } else { !found }) && misses.len() < 60 && std::env::var("TB_MISSES").is_ok() {
                        misses.push(format!("{ty} {} | Q: {q} | gold {:?} stale {} | ev: {}", st["step"], golds, t["stale"], a.join(" // ").chars().take(700).collect::<String>()));
                    }
                }
            }
        }
        let (mut n, mut f, mut s) = (0, 0, 0);
        for (ty, (a, b, c, d)) in &by {
            n += a; f += c; s += d;
            println!("EVIDENCE {ty:28} tasks {a:4} | evidence {b:4} | answer in current lines {c:4} ({:5.1}%) | stale shown as current {d}", 100.0 * *c as f64 / *a as f64);
        }
        println!("EVIDENCE TOTAL answer in current lines {f}/{n} = {:.1}% ; stale shown as current {s}", 100.0 * f as f64 / n.max(1) as f64);
        for m in misses { println!("MISS {m}"); }
    }

    #[test]
    #[ignore]
    fn debug_question() {
        use serde_json::Value;
        let (path, cid, q) = (std::env::var("TB_WB").unwrap(), std::env::var("TB_CID").unwrap(), std::env::var("TB_Q").unwrap());
        for line in std::io::BufRead::lines(std::io::BufReader::new(std::fs::File::open(&path).unwrap())) {
            let conv: Value = serde_json::from_str(&line.unwrap()).unwrap();
            if conv["cid"] != cid.as_str() { continue; }
            let st = &conv["steps"][0];
            let texts: Vec<(u32, String)> = st["turns"].as_array().unwrap().iter().enumerate().filter(|(_, m)| m["role"] == "user").map(|(i, m)| (i as u32 + 1, m["content"].as_str().unwrap_or("").to_string())).collect();
            let mut e = Evidence::default();
            e.sync(&texts.iter().map(|(i, t)| (*i, t.as_str())).collect::<Vec<_>>());
            println!("records_in: {:?}", e.records_in(&q, false));
            for (t, tb) in e.tables.iter().enumerate() { println!("table {t}: {:?} key {} members {}", tb.header, tb.key, e.members[t].len()); }
            println!("answer: {:#?}", e.answer(&q, 99));
        }
    }
}
