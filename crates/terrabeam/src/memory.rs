//! Persistent memory (port of Rig's session memory): model-free, extractive, reviewable.
//! Every user question and assistant answer that passes through the proxy is stored, redacted, as a short note
//! (`<TERRABEAM_HOME>/memory/<user>.jsonl`); before a request, notes that share words with the new question are added to the
//! last user turn as reference passages (never to the system prompt: that would change the prompt prefix). Modes: `session` (notes from this conversation only, for clients that trim
//! history) and `long_term` (notes from every conversation of this user). Retrieved engram passages are never memorised.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Off,
    Session,
    LongTerm,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Note {
    pub id: String,
    pub user: String,
    pub session: String,
    pub role: String,
    pub text: String,
    pub ts: u64,
    #[serde(default)]
    pub deleted: bool,
    /// "turn" (a whole user turn or answer) or "fact" (one first-person statement taken out of a longer user turn)
    #[serde(default = "turn_kind", skip_serializing_if = "is_turn")]
    pub kind: String,
    /// a fact note: [`norm_hash`] of the turn note it was taken from (it is in a request when that turn is)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub src: Option<u64>,
    /// a later note restates this one with a change ("my sister now lives in Oslo"); the id of that note
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// the id of the earlier note this one updates
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaces: Option<String>,
}

fn turn_kind() -> String {
    "turn".into()
}

fn is_turn(k: &str) -> bool {
    k == "turn"
}

pub struct Memory {
    pub mode: Mode,
    dir: PathBuf,
    notes: Mutex<Vec<Note>>,
    /// cross-encoder for re-ranking the lexical candidates (the ledger's, when it is loaded)
    ce: std::sync::OnceLock<std::sync::Arc<engram::rerank::CrossEncoder>>,
}

/// A recalled note with its cross-encoder score (None without a reranker).
pub struct Recalled {
    pub note: Note,
    pub ce: Option<f32>,
}

/// Whole turns up to this many chars (was 600: a turn with the fact in its second half lost it).
const NOTE_CHARS: usize = 4000;
/// Notes were cut at this length before; their hashes are still recognised in requests.
const OLD_NOTE_CHARS: usize = 600;
/// Lexical candidates the reranker sees.
const CAND: usize = 16;
/// At most this many fact notes from one turn.
const MAX_FACTS: usize = 8;

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Words that say nothing about which note is meant (question words, pronouns, auxiliaries, common verbs).
const STOP: &[&str] = &[
    "the", "and", "for", "are", "was", "were", "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "that", "this",
    "these", "those", "with", "from", "into", "about", "your", "you", "yours", "our", "ours", "mine", "his", "her", "hers", "its",
    "their", "they", "them", "she", "him", "has", "have", "had", "does", "did", "doing", "not", "but", "can", "could", "would",
    "should", "will", "shall", "may", "might", "must", "there", "here", "then", "than", "some", "any", "all", "one", "out", "get",
    "got", "just", "also", "very", "really", "like", "know", "tell", "please", "kind", "thing", "things", "remember", "note",
    "later", "again", "now", "today", "is", "my", "me", "it",
];

fn words(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() > 2)
        .map(|w| w.to_lowercase())
        .filter(|w| !STOP.contains(&w.as_str()))
        .map(|w| singular(&w))
        .collect()
}

/// "lives" -> "live", "cities" -> "city" (both sides of a match get the same treatment).
fn singular(w: &str) -> String {
    if w.len() > 4 && w.ends_with("ies") {
        format!("{}y", &w[..w.len() - 3])
    } else if w.len() > 4 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
        w[..w.len() - 1].to_string()
    } else {
        w.to_string()
    }
}

/// Rig's redaction: credentials never reach the memory file.
pub fn redact(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for tok in text.split_inclusive(char::is_whitespace) {
        let t = tok.trim_end();
        let low = t.to_lowercase();
        let secret_kv = ["api_key", "api-key", "apikey", "access_token", "access-token", "password", "secret", "authorization"]
            .iter()
            .any(|k| low.starts_with(k) && (low[k.len()..].starts_with('=') || low[k.len()..].starts_with(':')) && low.len() > k.len() + 1);
        let key_like = ["sk-", "rk-", "pk-", "hf_", "ghp_", "gho_"].iter().any(|p| t.starts_with(p) && t.len() >= 19);
        if secret_kv || key_like {
            out.push_str("[REDACTED]");
            out.push_str(&tok[t.len()..]);
        } else {
            out.push_str(tok);
        }
    }
    // "Bearer <token>"
    let mut s = out;
    while let Some(i) = s.find("Bearer ") {
        let end = s[i + 7..].find(char::is_whitespace).map(|e| i + 7 + e).unwrap_or(s.len());
        if end == i + 7 {
            break;
        }
        s.replace_range(i..end, "[REDACTED]");
    }
    s
}

/// The user's own words: drop an engram block this proxy (or Rig Chat) put in front of the question (short turns), or appended
/// after a long turn's body (then the body + the question are kept).
pub fn strip_engram(text: &str) -> String {
    if let Some(i) = text.rfind("\n\nQuestion: ") {
        if text.starts_with(crate::inject::V1_HEAD) {
            return text[i + "\n\nQuestion: ".len()..].to_string();
        }
        if crate::inject::is_injected(text) {
            if let Some(b) = text[..i].rfind(&format!("\n\n{}", crate::inject::V1_HEAD)) {
                return format!("{}{}", &text[..b + 2], &text[i + "\n\nQuestion: ".len()..]);
            }
        }
    }
    if text.starts_with("Sources retrieved from Rig's knowledge tables") {
        if let Some(i) = text.rfind("</source>\n\n") {
            return text[i + "</source>\n\n".len()..].to_string();
        }
    }
    text.to_string()
}

/// The question of a long turn (a pasted document + a question), with or without a block this proxy appended.
fn long_question(text: &str) -> &str {
    if crate::inject::is_injected(text) {
        if let Some(i) = text.rfind("\n\nQuestion: ") {
            return &text[i + "\n\nQuestion: ".len()..];
        }
        if let Some(i) = text.rfind("</source>\n\n") {
            return &text[i + "</source>\n\n".len()..];
        }
    }
    crate::inject::question_of(text).1
}

/// The note a turn's text becomes (also used to recognise notes that are already in a request): engram block dropped,
/// credentials redacted, the first `NOTE_CHARS` chars. A long turn (a pasted document) becomes its question only: the
/// document is the conversation's (the ledger), not a note.
pub fn note_text(text: &str) -> Option<String> {
    let src = if text.len() > crate::inject::LONG { long_question(text).to_string() } else { strip_engram(text) };
    let clean = redact(src.trim());
    if clean.trim().is_empty() {
        return None;
    }
    Some(clean.chars().take(NOTE_CHARS).collect())
}

fn is_question(t: &str) -> bool {
    let t = t.trim();
    let first = t.split_whitespace().next().unwrap_or("").to_lowercase();
    t.ends_with('?')
        || ["what", "what's", "whats", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are", "do", "does", "did", "can", "could"]
            .contains(&first.trim_matches(|c: char| !c.is_alphanumeric() && c != '\''))
}

/// First-person statements in a user turn that carry a name or a number ("My locker code is 7208.", "Our landlord is
/// Mr Okafor."): kept as their own notes, so a fact deep in a long turn is found and quoted on its own. A turn of one
/// sentence is its own fact (none returned).
pub fn facts(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut sents = vec![];
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?' | '\n') {
            if !cur.trim().is_empty() {
                sents.push(std::mem::take(&mut cur));
            }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        sents.push(cur);
    }
    if sents.len() < 2 {
        return out;
    }
    for s in sents {
        let s = s.trim();
        if s.len() < 12 || s.len() > 400 || is_question(s) {
            continue;
        }
        let ws: Vec<&str> = s.split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty()).collect();
        let first_person = ws.iter().any(|w| matches!(w.to_lowercase().as_str(), "my" | "i" | "i'm" | "i've" | "our" | "we" | "me" | "mine"));
        let named = ws.iter().skip(1).any(|w| w.chars().next().is_some_and(|c| c.is_uppercase()) && *w != "I" && !w.starts_with("I'"));
        let number = s.chars().any(|c| c.is_ascii_digit());
        if first_person && (named || number) {
            out.push(s.to_string());
            if out.len() == MAX_FACTS {
                break;
            }
        }
    }
    out
}

/// Whitespace-insensitive hash of a text.
pub fn norm_hash(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for w in s.split_whitespace() {
        w.hash(&mut h);
    }
    h.finish()
}

/// Hashes of the notes the request's user/assistant turns would become (for a long turn also its question), so recall can skip
/// notes that are already in the request in O(request + notes).
pub fn ctx_hashes(msgs: &[serde_json::Value]) -> HashSet<u64> {
    let mut out = HashSet::new();
    for m in msgs {
        if !matches!(m.get("role").and_then(|r| r.as_str()), Some("user" | "assistant")) {
            continue;
        }
        let t = crate::history::text_of(m);
        if let Some(n) = note_text(&t) {
            out.insert(norm_hash(&n));
            if n.chars().count() > OLD_NOTE_CHARS {
                out.insert(norm_hash(&n.chars().take(OLD_NOTE_CHARS).collect::<String>()));
            }
        }
    }
    out
}

impl Memory {
    pub fn open(home: &std::path::Path, mode: Mode) -> Self {
        let dir = home.join("memory");
        let mut notes = vec![];
        if mode != Mode::Off {
            std::fs::create_dir_all(&dir).ok();
            if let Ok(rd) = std::fs::read_dir(&dir) {
                for e in rd.flatten() {
                    if let Ok(s) = std::fs::read_to_string(e.path()) {
                        notes.extend(s.lines().filter_map(|l| serde_json::from_str::<Note>(l).ok()));
                    }
                }
            }
            // a later line with the same id replaces an earlier one (an update mark); deleted=true tombstones it
            let mut last: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
            for (i, n) in notes.iter().enumerate() {
                last.insert(n.id.clone(), i);
            }
            let dead: HashSet<String> = notes.iter().filter(|n| n.deleted).map(|n| n.id.clone()).collect();
            let mut i = 0;
            notes.retain(|n| {
                let keep = last.get(&n.id) == Some(&i) && !n.deleted && !dead.contains(&n.id);
                i += 1;
                keep
            });
        }
        Memory { mode, dir, notes: Mutex::new(notes), ce: std::sync::OnceLock::new() }
    }

    /// Re-rank recall candidates with this cross-encoder.
    pub fn set_reranker(&self, ce: std::sync::Arc<engram::rerank::CrossEncoder>) {
        let _ = self.ce.set(ce);
    }


    fn file(&self, user: &str) -> PathBuf {
        let safe: String = user.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).take(64).collect();
        self.dir.join(format!("{}.jsonl", if safe.is_empty() { "default".into() } else { safe }))
    }

    fn append(&self, n: &Note) {
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(self.file(&n.user)) {
            let _ = writeln!(f, "{}", serde_json::to_string(n).unwrap_or_default());
        }
    }

    pub fn add(&self, user: &str, session: &str, role: &str, text: &str) {
        if self.mode == Mode::Off {
            return;
        }
        let long = text.len() > crate::inject::LONG;
        let Some(text) = note_text(text) else { return };
        let mut g = self.notes.lock().unwrap();
        // the same note twice in a row (a client re-sending a turn) is stored once
        if g.iter().rev().take(8).any(|n| n.user == user && n.session == session && n.text == text) {
            return;
        }
        let new_id = || {
            let mut b = [0u8; 6];
            getrandom::fill(&mut b).ok();
            hex::encode(b)
        };
        let turn_hash = norm_hash(&text);
        let fs = if role == "user" && !long { facts(&text) } else { vec![] };
        let mut add = vec![Note {
            id: new_id(), user: user.into(), session: session.into(), role: role.into(), text: text.clone(), ts: now(), deleted: false,
            kind: turn_kind(), src: None, superseded_by: None, replaces: None,
        }];
        for f in fs {
            add.push(Note {
                id: new_id(), user: user.into(), session: session.into(), role: role.into(), text: f, ts: now(), deleted: false,
                kind: "fact".into(), src: Some(turn_hash), superseded_by: None, replaces: None,
            });
        }
        // updates: a user statement (not a question) that restates an earlier one of this user's with a change replaces it
        if role == "user" {
            let mut a = engram::memindex::analyzer();
            for n in add.iter_mut() {
                if is_question(&n.text) || (n.kind == "turn" && n.text.len() > OLD_NOTE_CHARS) {
                    continue;
                }
                let later = crate::ledger::content_set(&mut a, &n.text);
                let scope_ok = |o: &Note| o.user == user && (self.mode == Mode::LongTerm || o.session == session);
                let hit = g.iter().rev().take(400).position(|o| {
                    scope_ok(o) && o.role == "user" && o.superseded_by.is_none() && !is_question(&o.text) && o.text.len() <= OLD_NOTE_CHARS
                        && o.text != n.text && crate::ledger::restates(&crate::ledger::content_set(&mut a, &o.text), &later, &o.text, &n.text)
                });
                if let Some(pos) = hit {
                    let j = g.len() - 1 - pos;
                    g[j].superseded_by = Some(n.id.clone());
                    n.replaces = Some(g[j].id.clone());
                    let upd = g[j].clone();
                    self.append(&upd);
                }
            }
        }
        for n in add {
            self.append(&n);
            g.push(n);
        }
    }

    /// Notes for this question, best first; nothing already in the request (`in_context` = [`ctx_hashes`] of its messages). A
    /// shared word counts 1 / (number of this user's notes that contain it), common words not at all, and a note needs a score
    /// of 1: one word only it has (a name, a place, "neighbour"), or two words it shares with one other note. (Was: two shared
    /// words of 3+ letters, "what" included, which missed "What kind of animal is Bartek?" against "I have a greyhound called
    /// Bartek".)
    pub fn recall(&self, user: &str, session: &str, query: &str, in_context: &HashSet<u64>, limit: usize) -> Vec<Note> {
        self.recall_scored(user, session, query, in_context, limit).into_iter().map(|r| r.note).collect()
    }

    /// [`Memory::recall`] with the reranker's scores. Candidates pass the lexical gate; then the user's own statements rank
    /// before the assistant's answers (a wrong past answer must not come back as evidence) and before notes a later statement
    /// updated; with a reranker the cross-encoder orders them. A fact note and the turn it came from are not both returned.
    pub fn recall_scored(&self, user: &str, session: &str, query: &str, in_context: &HashSet<u64>, limit: usize) -> Vec<Recalled> {
        if self.mode == Mode::Off || query.trim().is_empty() || limit == 0 {
            return vec![];
        }
        let q = words(query);
        let g = self.notes.lock().unwrap();
        let pool: Vec<(&Note, HashSet<String>)> = g
            .iter()
            .filter(|n| n.user == user && (self.mode == Mode::LongTerm || n.session == session))
            .map(|n| (n, words(&n.text)))
            .collect();
        // how common a word is, among the user's own statements: the assistant repeating "Bartek" in its reply must not make the
        // user's "I have a greyhound called Bartek" look less specific
        let mut df: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for (n, ws) in &pool {
            if n.role == "assistant" || n.kind == "fact" {
                continue;
            }
            for w in ws.iter().filter(|w| q.contains(*w)) {
                *df.entry(w.as_str()).or_default() += 1;
            }
        }
        // an earlier question of the user's is not evidence; nor is an answer of the assistant's, nor an updated statement
        let weight = |n: &Note| {
            (if n.role == "assistant" { 0.5 } else if is_question(&n.text) { 0.3 } else { 1.0 }) * (if n.superseded_by.is_some() { 0.4 } else { 1.0 })
        };
        // a note passes with one word only it has (or two it shares with one other note), or with every content word of the
        // question (several notes about the same thing: "my sister lives in Bergen" and the later "... now lives in Oslo")
        let mut ranked: Vec<(f32, &Note)> = pool
            .iter()
            .filter(|(n, _)| !in_context.contains(&norm_hash(&n.text)) && !n.src.is_some_and(|h| in_context.contains(&h)))
            .map(|(n, ws)| (ws.intersection(&q).map(|w| 1.0 / *df.get(w.as_str()).unwrap_or(&1) as f32).sum::<f32>(), ws, *n))
            .filter(|(s, ws, _)| *s >= 0.999 || (!q.is_empty() && q.is_subset(ws)))
            .map(|(s, _, n)| (s * weight(n), n))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.ts.cmp(&a.1.ts)));
        ranked.truncate(CAND);
        let mut scored: Vec<(f32, Option<f32>, &Note)> = ranked.iter().map(|(s, n)| (*s, None, *n)).collect();
        if let Some(ce) = self.ce.get() {
            let texts: Vec<&str> = ranked.iter().map(|(_, n)| n.text.as_str()).collect();
            if let Ok(sc) = ce.score(query, &texts) {
                scored = ranked
                    .iter()
                    .zip(sc)
                    .map(|((_, n), c)| {
                        let pen = (if n.role == "assistant" { 2.0 } else if is_question(&n.text) { 3.0 } else { 0.0 })
                            + (if n.superseded_by.is_some() { 3.0 } else { 0.0 });
                        (c - pen, Some(c), *n)
                    })
                    .collect();
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.2.ts.cmp(&a.2.ts)));
            }
        }
        let mut out: Vec<Recalled> = vec![];
        for (_, ce, n) in scored {
            // a fact and its own turn say the same thing: keep the better-ranked one
            let th = norm_hash(&n.text);
            if out.iter().any(|r| r.note.src == Some(th) || n.src.is_some_and(|h| h == norm_hash(&r.note.text))) {
                continue;
            }
            out.push(Recalled { note: n.clone(), ce });
            if out.len() == limit {
                break;
            }
        }
        out
    }

    pub fn list(&self, user: &str) -> Vec<Note> {
        self.notes.lock().unwrap().iter().filter(|n| n.user == user).cloned().collect()
    }

    pub fn delete(&self, user: &str, id: Option<&str>) -> usize {
        let mut g = self.notes.lock().unwrap();
        let gone: Vec<Note> = g.iter().filter(|n| n.user == user && id.is_none_or(|i| n.id == i)).cloned().collect();
        for n in &gone {
            self.append(&Note { deleted: true, ..n.clone() });
        }
        g.retain(|n| !(n.user == user && id.is_none_or(|i| n.id == i)));
        gone.len()
    }
}

/// Notes as reference passages, for models that read the Tablinum block: the user's own earlier words go in front of the
/// library passages, where a trained model looks for the answer (in the system prompt a library passage about some other
/// landlord won over "my landlord lives in Tallinn").
pub fn as_passages(notes: &[Note]) -> Vec<String> {
    notes
        .iter()
        .map(|n| {
            let who = if n.role == "assistant" { "Your assistant answered earlier" } else { "You said earlier" };
            let when = if n.superseded_by.is_some() {
                " (memory, not a library source; you updated this later)"
            } else if n.replaces.is_some() {
                " (memory, not a library source; latest, updates what you said before)"
            } else {
                " (memory, not a library source)"
            };
            format!("{who}{when}: {}", n.text.replace('\n', " "))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_credentials() {
        let r = redact("my key is sk-abcdefghijklmnopqrstu and password=hunter2 Bearer abc.def ok");
        assert!(!r.contains("sk-abc") && !r.contains("hunter2") && !r.contains("abc.def"), "{r}");
        assert!(r.contains("ok"));
    }

    #[test]
    fn strips_engram_blocks_from_questions() {
        let q = format!("{}[1] passage\n\nUse a passage only if...\n\nQuestion: Who wrote it?", crate::inject::V1_HEAD);
        assert_eq!(strip_engram(&q), "Who wrote it?");
    }

    #[test]
    fn session_and_long_term_recall() {
        let home = std::env::temp_dir().join(format!("tb-mem-{}", std::process::id()));
        let m = Memory::open(&home, Mode::LongTerm);
        m.add("u", "s1", "user", "My rig has an RTX A2000 and two Xeon sockets");
        m.add("u", "s2", "user", "Favourite test number is 137");
        let hit = m.recall("u", "s3", "Which GPU does my rig have, the A2000?", &HashSet::new(), 5);
        assert_eq!(hit.len(), 1);
        let s = Memory { mode: Mode::Session, dir: home.join("memory"), notes: Mutex::new(m.list("u")), ce: Default::default() };
        assert!(s.recall("u", "s3", "Which GPU does my rig have, the A2000?", &HashSet::new(), 5).is_empty(), "session mode stays in its session");
        // one distinctive word is enough; question words are not
        m.add("u", "s4", "user", "I have a greyhound called Bartek.");
        m.add("u", "s5", "user", "What's a good stretch for lower back pain?");
        m.add("u", "s6", "user", "Note for later: my neighbour Bruno moved to Porto last spring.");
        let b = m.recall("u", "s9", "What kind of animal is Bartek?", &HashSet::new(), 5);
        assert_eq!(b.len(), 1, "{b:?}");
        assert!(b[0].text.contains("greyhound"));
        let n = m.recall("u", "s9", "What is my neighbour's name?", &HashSet::new(), 5);
        assert!(n.len() == 1 && n[0].text.contains("Bruno"), "{n:?}");
        assert!(m.recall("u", "s9", "What is the capital of France?", &HashSet::new(), 5).is_empty(), "no shared content word, no note");
        assert_eq!(m.delete("u", None), 5);
        assert!(Memory::open(&home, Mode::LongTerm).list("u").is_empty(), "deletes survive a restart");
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn long_turns_keep_their_facts_and_updates_replace() {
        let home = std::env::temp_dir().join(format!("tb-mem2-{}", std::process::id()));
        let m = Memory::open(&home, Mode::LongTerm);
        let filler = "We talked about the garden, the weather and the plans for the summer holidays at length. ".repeat(12);
        m.add("u", "s1", "user", &format!("{filler}By the way, my gym locker combination is 7208. {filler}"));
        let r = m.recall("u", "s2", "What's my gym locker combination?", &HashSet::new(), 3);
        assert_eq!(r.len(), 1, "the fact or its turn, not both: {r:?}");
        assert!(r[0].text.contains("7208"));
        // an update replaces the earlier statement; questions never do
        m.add("u", "s3", "user", "My sister lives in Bergen.");
        m.add("u", "s4", "user", "Where does my sister live?");
        m.add("u", "s5", "user", "Update: my sister now lives in Oslo.");
        let r = m.recall("u", "s6", "Where does my sister live?", &HashSet::new(), 3);
        assert!(r[0].text.contains("Oslo"), "{r:?}");
        assert!(r[0].replaces.is_some());
        let old = r.iter().find(|n| n.text.contains("Bergen")).expect("the old note is still there, marked");
        assert!(old.superseded_by.is_some());
        assert!(as_passages(&r)[0].contains("latest"));
        // the mark survives a restart
        let m2 = Memory::open(&home, Mode::LongTerm);
        assert!(m2.list("u").iter().any(|n| n.text.contains("Bergen") && n.superseded_by.is_some()));
        // in context: a fact of a turn that is in the request is not recalled
        let turn = format!("{filler}By the way, my gym locker combination is 7208. {filler}");
        let ctx = ctx_hashes(&[serde_json::json!({"role": "user", "content": turn})]);
        assert!(m.recall("u", "s7", "What's my gym locker combination?", &ctx, 3).is_empty());
        // a long pasted document is not a note; its question is
        let doc = format!("{}\n\nWhat does the report conclude?", "The quarterly report shows growth. ".repeat(800));
        m.add("u", "s8", "user", &doc);
        assert!(m.list("u").iter().any(|n| n.text == "What does the report conclude?"));
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn the_assistant_repeating_a_name_does_not_hide_the_users_note() {
        let home = std::env::temp_dir().join(format!("tb-mem3-{}", std::process::id()));
        let m = Memory::open(&home, Mode::LongTerm);
        m.add("u", "s1", "user", "I have a greyhound called Bartek.");
        m.add("u", "s1", "assistant", "Bartek sounds like a lovely companion!");
        let r = m.recall("u", "s2", "What kind of animal is Bartek?", &HashSet::new(), 3);
        assert!(r.first().is_some_and(|n| n.text.contains("greyhound")), "{r:?}");
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn facts_are_first_person_with_a_name_or_number() {
        let f = facts("Thanks for the help! My landlord is called Mr Okafor. The weather is nice. I paid 450 euros. What now?");
        assert_eq!(f, vec!["My landlord is called Mr Okafor.", "I paid 450 euros."]);
        assert!(facts("My locker code is 7208.").is_empty(), "one sentence: the turn is the fact");
    }
}
