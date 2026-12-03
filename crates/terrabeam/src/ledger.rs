//! Session ledger: a working memory for very long conversations (Moon-Beam 2's 3M-token window).
//!
//! Long-context models see every earlier turn but often fail to *use* a fact stated hundreds of thousands of tokens back, and
//! pick the old value of a fact that was later updated. The ledger indexes every turn of the conversation it is sent (once:
//! later requests only add the new turns; a conversation that diverges at turn i is cut back to i and re-indexed from
//! there), retrieves the excerpts that answer the new question (BM25 + static embeddings, re-ranked by the cross-encoder,
//! with a small recency bias) and the proxy writes them into the last user turn, where a Tablinum-trained model looks for
//! the answer. Updates: a later user turn that restates an earlier one with an update cue ("Update: ... instead") is shown as
//! the latest value and the earlier one is marked as replaced.
//!
//! Invariants: excerpts only ever come from the request being answered (the index holds nothing else for that conversation),
//! the question itself is never indexed, and nothing is written to disk.

use crate::history;
use engram::embed::StaticEmbed;
use engram::memindex::{self, MemIndex};
use engram::rerank::CrossEncoder;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// no ledger
    #[default]
    Off,
    /// excerpts are added to the last user turn automatically
    Auto,
    /// only the recall_conversation tool (with the tool loop on)
    Tool,
    /// both
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Supersede {
    /// show both, the earlier one marked as replaced and the later one as the latest value
    #[default]
    Mark,
    /// drop the replaced excerpt
    Drop,
    Off,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Cfg {
    pub mode: Mode,
    /// excerpts per question (conversation)
    pub k: usize,
    /// excerpts per question when the context is one long document
    pub k_doc: usize,
    /// the ledger only acts on requests with at least this many characters of text
    pub min_chars: usize,
    /// cross-encoder logit an excerpt needs
    pub min_score: f32,
    pub supersede: Supersede,
    /// retrieval hops for documents (2: facts about the entities found in the first hop)
    pub hops: usize,
    /// total characters of excerpts
    pub max_chars: usize,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg { mode: Mode::Off, k: 6, k_doc: 12, min_chars: 32_768, min_score: 0.0, supersede: Supersede::Mark, hops: 2, max_chars: 4000 }
    }
}

/// A turn up to this many bytes is one chunk (a planted "Quick note for later: ..." stays whole).
const WHOLE: usize = 600;
/// Longer turns are cut into sentence windows of about this many bytes.
const CHUNK: usize = 300;
/// Candidates per sub-question and retriever.
const CAND: usize = 32;
const MAX_SESS: usize = 6;
const MAX_BYTES: usize = 1 << 30;
/// Words that mark a later statement as replacing an earlier one.
const UPDATE_CUES: &[&str] = &["update", "updated", "instead", "actually", "correction", "changed", "change", "no longer", "now", "moved", "rescheduled", "replaced"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    /// the body of the long last user message (a pasted document)
    Doc,
}

struct Chunk {
    /// message index in the request
    turn: u32,
    role: Role,
    /// sentence ordinal of the chunk's first sentence (global, in conversation order)
    ord: u32,
    off: usize,
    len: u32,
}

#[derive(Default)]
struct Sess {
    turn_hash: Vec<u64>,
    turn_msg: Vec<u32>,
    turn_first_chunk: Vec<u32>,
    turn_first_sent: Vec<u32>,
    chunks: Vec<Chunk>,
    arena: String,
    ix: MemIndex,
    next_sent: u32,
}

impl Sess {
    fn text(&self, c: &Chunk) -> &str {
        &self.arena[c.off..c.off + c.len as usize]
    }
    fn bytes(&self) -> usize {
        self.arena.len() + self.chunks.len() * 32 + self.ix.bytes()
    }
}

#[derive(Clone, Debug)]
pub struct Excerpt {
    pub turn: u32,
    pub role: Role,
    pub ord: u32,
    pub text: String,
    pub score: f32,
    /// this excerpt was restated later (message index of the newer one)
    pub replaced_by: Option<u32>,
    /// this excerpt restates an earlier one (message index of the older one)
    pub replaces: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Recall {
    pub hits: Vec<Excerpt>,
    pub chunks: usize,
    pub turns: usize,
    pub new_turns: usize,
    pub ingest_ms: u64,
    pub recall_ms: u64,
    /// total sentences indexed (for "sentence i of n" labels)
    pub sentences: u32,
    /// message count of the conversation (for "turn i of n" labels)
    pub messages: u32,
}

impl Recall {
    pub fn header(&self) -> String {
        let turns: Vec<String> = self.hits.iter().map(|h| (h.turn + 1).to_string()).collect();
        format!(
            "chunks={};turns={};new_turns={};hits={};hit_turns={};ingest_ms={};recall_ms={}",
            self.chunks, self.turns, self.new_turns, self.hits.len(), turns.join(","), self.ingest_ms, self.recall_ms
        )
    }
}

pub struct Ledger {
    pub cfg: Cfg,
    embed: Option<Arc<StaticEmbed>>,
    ce: Option<Arc<CrossEncoder>>,
    /// sessions, least recently used first
    sessions: Mutex<Vec<(String, Arc<Mutex<Sess>>)>>,
}

/// The turns of a request the ledger indexes: user and assistant messages before the last user message (the question),
/// as (role, message index, text). System and tool messages are left out.
pub fn turns_of(msgs: &[Value], last_user: usize) -> Vec<(Role, u32, String)> {
    msgs[..last_user.min(msgs.len())]
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let role = match m.get("role").and_then(|r| r.as_str()) {
                Some("user") => Role::User,
                Some("assistant") => Role::Assistant,
                _ => return None,
            };
            let t = history::text_of(m);
            (!t.trim().is_empty()).then_some((role, i as u32, t))
        })
        .collect()
}

fn hash(role: Role, s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (role as u8).hash(&mut h);
    s.hash(&mut h);
    h.finish()
}

/// Byte ranges of sentences: a sentence ends after `.`, `!` or `?` followed by whitespace, or at a newline.
fn sentences(t: &str) -> Vec<(usize, usize)> {
    let b = t.as_bytes();
    let mut out = vec![];
    let mut s = 0;
    let mut i = 0;
    while i < b.len() {
        let end = if b[i] == b'\n' {
            Some(i + 1)
        } else if matches!(b[i], b'.' | b'!' | b'?') && (i + 1 == b.len() || b[i + 1].is_ascii_whitespace()) {
            Some(i + 1)
        } else {
            None
        };
        if let Some(e) = end {
            if t[s..e].trim().len() > 1 {
                out.push((s, e));
            }
            s = e;
        }
        i += 1;
    }
    if t[s..].trim().len() > 1 {
        out.push((s, t.len()));
    }
    out
}

/// Chunks of one turn: (byte start, byte end, sentences in the chunk). Short turns are one chunk; longer ones sentence windows
/// of about CHUNK bytes; a very long sentence is cut at whitespace.
pub(crate) fn chunk_turn(t: &str) -> Vec<(usize, usize, u32)> {
    if t.len() <= WHOLE {
        return vec![(0, t.len(), 1)];
    }
    let mut out: Vec<(usize, usize, u32)> = vec![];
    let mut cur: Option<(usize, usize, u32)> = None;
    for (s, e) in sentences(t) {
        let mut parts = vec![];
        if e - s > 2 * CHUNK {
            let mut a = s;
            while a < e {
                let mut z = (a + CHUNK).min(e);
                while z < e && !t.is_char_boundary(z) {
                    z += 1;
                }
                if z < e {
                    if let Some(w) = t[a..z].rfind(char::is_whitespace).filter(|&w| w > CHUNK / 2) {
                        z = a + w + 1;
                    }
                }
                parts.push((a, z));
                a = z;
            }
        } else {
            parts.push((s, e));
        }
        for (ps, pe) in parts {
            match cur {
                Some((cs, ce, n)) if pe - cs <= CHUNK || ce == cs => cur = Some((cs, pe, n + 1)),
                Some(c) => {
                    out.push(c);
                    cur = Some((ps, pe, 1));
                }
                None => cur = Some((ps, pe, 1)),
            }
        }
    }
    if let Some(c) = cur {
        out.push(c);
    }
    out
}

/// Sub-questions: the sentences that end in "?" (at most 4); the whole question when there are none.
pub(crate) fn sub_questions(q: &str) -> Vec<String> {
    let qs: Vec<String> = sentences(q).into_iter().map(|(s, e)| q[s..e].trim().to_string()).filter(|s| s.ends_with('?')).take(4).collect();
    if qs.is_empty() {
        vec![q.trim().to_string()]
    } else {
        qs
    }
}

fn content_set(a: &mut memindex::TextAnalyzer, t: &str) -> HashSet<String> {
    memindex::terms(a, t).into_iter().filter(|w| !w.chars().any(|c| c.is_ascii_digit())).collect()
}

fn has_cue(t: &str) -> bool {
    let l = t.to_lowercase();
    let words: HashSet<&str> = l.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    UPDATE_CUES.iter().any(|c| if c.contains(' ') { l.contains(c) } else { words.contains(c) })
}

/// `later` restates `earlier`: most of the earlier statement's content words come back, with an update cue (or nearly all of
/// them without one).
fn restates(earlier: &HashSet<String>, later: &HashSet<String>, later_text: &str) -> bool {
    if earlier.len() < 2 {
        return false;
    }
    let c = earlier.intersection(later).count() as f32 / earlier.len() as f32;
    (c >= 0.5 && has_cue(later_text)) || c >= 0.8
}

impl Ledger {
    pub fn new(cfg: Cfg, embed: Option<Arc<StaticEmbed>>, ce: Option<Arc<CrossEncoder>>) -> Self {
        Ledger { cfg, embed, ce, sessions: Mutex::new(vec![]) }
    }

    pub fn retrievers(&self) -> &'static str {
        match (&self.embed, &self.ce) {
            (Some(_), Some(_)) => "bm25+static+cross-encoder",
            (Some(_), None) => "bm25+static",
            (None, Some(_)) => "bm25+cross-encoder",
            (None, None) => "bm25",
        }
    }

    pub fn stats(&self) -> Value {
        let g = self.sessions.lock().unwrap();
        let (mut chunks, mut bytes) = (0usize, 0usize);
        for (_, s) in g.iter() {
            if let Ok(s) = s.try_lock() {
                chunks += s.chunks.len();
                bytes += s.bytes();
            }
        }
        serde_json::json!({"mode": self.cfg.mode, "sessions": g.len(), "chunks": chunks, "mib": bytes >> 20, "retrievers": self.retrievers()})
    }

    fn session(&self, key: &str) -> Arc<Mutex<Sess>> {
        let mut g = self.sessions.lock().unwrap();
        let s = match g.iter().position(|(k, _)| k == key) {
            Some(p) => g.remove(p).1,
            None => Arc::new(Mutex::new(Sess { ix: MemIndex::new(self.embed.as_ref().map(|e| e.dim()).unwrap_or(0)), ..Default::default() })),
        };
        g.push((key.to_string(), s.clone()));
        while g.len() > MAX_SESS || (g.len() > 1 && g.iter().map(|(_, s)| s.try_lock().map(|s| s.bytes()).unwrap_or(0)).sum::<usize>() > MAX_BYTES) {
            g.remove(0);
        }
        s
    }

    /// Bring the session's index in line with `turns` (role, message index, text); returns the number of turns (re)indexed.
    fn sync(&self, s: &mut Sess, turns: &[(Role, u32, &str)]) -> usize {
        let hashes: Vec<u64> = turns.iter().map(|(r, _, t)| hash(*r, t)).collect();
        let mut i = 0;
        while i < s.turn_hash.len() && i < turns.len() && s.turn_hash[i] == hashes[i] && s.turn_msg[i] == turns[i].1 {
            i += 1;
        }
        if i < s.turn_hash.len() {
            // the conversation diverges at turn i: cut back
            let c = s.turn_first_chunk[i] as usize;
            let off = s.chunks.get(c).map(|x| x.off).unwrap_or(s.arena.len());
            s.chunks.truncate(c);
            s.arena.truncate(off);
            s.ix.truncate(c);
            s.next_sent = s.turn_first_sent[i];
            s.turn_hash.truncate(i);
            s.turn_msg.truncate(i);
            s.turn_first_chunk.truncate(i);
            s.turn_first_sent.truncate(i);
        }
        let mut pending: Vec<(u32, Role, u32, String)> = vec![]; // (turn msg, role, ord, text)
        for (k, (role, msg, t)) in turns.iter().enumerate().skip(i) {
            s.turn_hash.push(hashes[k]);
            s.turn_msg.push(*msg);
            s.turn_first_chunk.push((s.chunks.len() + pending.len()) as u32);
            s.turn_first_sent.push(s.next_sent);
            for (a, b, n) in chunk_turn(t) {
                pending.push((*msg, *role, s.next_sent, t[a..b].trim().to_string()));
                s.next_sent += n;
            }
        }
        if pending.is_empty() {
            return 0;
        }
        let texts: Vec<&str> = pending.iter().map(|p| p.3.as_str()).collect();
        let an = memindex::analyze_many(&texts, self.embed.as_deref());
        // chunks without content words ("Noted.") are not indexed; turn_first_chunk must then point at the next real chunk
        let mut kept_before: Vec<u32> = Vec::with_capacity(pending.len() + 1);
        let base = s.chunks.len() as u32;
        let mut kept = 0u32;
        for ((msg, role, ord, text), (terms, vec)) in pending.into_iter().zip(an) {
            kept_before.push(base + kept);
            if terms.is_empty() {
                continue;
            }
            let off = s.arena.len();
            s.arena.push_str(&text);
            s.ix.push(&terms, vec.as_deref());
            s.chunks.push(Chunk { turn: msg, role, ord, off, len: text.len() as u32 });
            kept += 1;
        }
        kept_before.push(base + kept);
        // remap the first-chunk index of the turns added in this call (they were counted over `pending`)
        for f in s.turn_first_chunk.iter_mut().skip(i) {
            let rel = (*f - base) as usize;
            *f = kept_before[rel.min(kept_before.len() - 1)];
        }
        turns.len() - i
    }

    /// Index the conversation (incrementally) and return the excerpts that answer `question`. `turns` = [`turns_of`].
    pub fn recall(&self, key: &str, turns: &[(Role, u32, &str)], messages: u32, question: &str, k: usize) -> Recall {
        let sess = self.session(key);
        let mut s = sess.lock().unwrap();
        let t0 = Instant::now();
        let new_turns = self.sync(&mut s, turns);
        let ingest_ms = t0.elapsed().as_millis() as u64;
        let t1 = Instant::now();
        let mut out = Recall { chunks: s.chunks.len(), turns: turns.len(), new_turns, ingest_ms, sentences: s.next_sent, messages, ..Default::default() };
        if s.chunks.is_empty() || question.trim().is_empty() {
            out.recall_ms = t1.elapsed().as_millis() as u64;
            return out;
        }
        out.hits = self.search(&s, question, k);
        out.recall_ms = t1.elapsed().as_millis() as u64;
        out
    }

    fn search(&self, s: &Sess, question: &str, k: usize) -> Vec<Excerpt> {
        let mut a = memindex::analyzer();
        let subs = sub_questions(question);
        let per = (k / subs.len()).max(2);
        let max_ord = s.next_sent.max(1) as f32;
        let mut best: HashMap<u32, f32> = HashMap::new();
        for sq in &subs {
            let qt = memindex::terms(&mut a, sq);
            let lex = s.ix.bm25(&qt, CAND, |_| true);
            let mut cand: Vec<u32> = lex.iter().map(|x| x.1).collect();
            let bm: HashMap<u32, f32> = lex.into_iter().map(|(sc, d)| (d, sc)).collect();
            if let Some(e) = &self.embed {
                if let Ok(qv) = e.embed(sq) {
                    for (_, d) in s.ix.dense(&qv, CAND, |_| true) {
                        if !cand.contains(&d) {
                            cand.push(d);
                        }
                    }
                }
            }
            if cand.is_empty() {
                continue;
            }
            let scored: Vec<(f32, u32)> = match &self.ce {
                Some(ce) => {
                    let texts: Vec<&str> = cand.iter().map(|&d| s.text(&s.chunks[d as usize])).collect();
                    match ce.score(sq, &texts) {
                        Ok(sc) => cand.iter().zip(sc).filter(|(_, x)| *x >= self.cfg.min_score).map(|(&d, x)| (x, d)).collect(),
                        Err(_) => cand.iter().filter_map(|d| bm.get(d).map(|x| (*x, *d))).collect(),
                    }
                }
                // BM25 only: a passage needs real overlap with the question
                None => cand.iter().filter_map(|d| bm.get(d).filter(|x| **x > 0.5).map(|x| (*x, *d))).collect(),
            };
            let mut ranked: Vec<(f32, u32)> = scored.into_iter().map(|(x, d)| (x + 0.5 * s.chunks[d as usize].ord as f32 / max_ord, d)).collect();
            ranked.sort_by(|x, y| y.0.total_cmp(&x.0));
            for (x, d) in ranked.into_iter().take(per) {
                let e = best.entry(d).or_insert(f32::MIN);
                *e = e.max(x);
            }
        }
        let mut sel: Vec<(f32, u32)> = best.into_iter().map(|(d, x)| (x, d)).collect();
        sel.sort_by(|x, y| y.0.total_cmp(&x.0));
        sel.truncate(k.max(1));
        // updates: for each selected user statement, a later restatement of it (BM25 over its words, later chunks only)
        let mut extra: Vec<(f32, u32)> = vec![];
        if self.cfg.supersede != Supersede::Off {
            for &(x, d) in &sel {
                let c = &s.chunks[d as usize];
                if c.role != Role::User {
                    continue;
                }
                let et = content_set(&mut a, s.text(c));
                let q: Vec<String> = et.iter().cloned().collect();
                for (_, l) in s.ix.bm25(&q, 8, |o| s.chunks[o as usize].ord > c.ord && s.chunks[o as usize].role == Role::User) {
                    let lt = s.text(&s.chunks[l as usize]);
                    if restates(&et, &content_set(&mut a, lt), lt) && !sel.iter().any(|y| y.1 == l) && !extra.iter().any(|y| y.1 == l) {
                        extra.push((x, l));
                    }
                }
            }
        }
        sel.extend(extra);
        let mut hits: Vec<Excerpt> = sel
            .iter()
            .map(|&(x, d)| {
                let c = &s.chunks[d as usize];
                Excerpt { turn: c.turn, role: c.role, ord: c.ord, text: s.text(c).to_string(), score: x, replaced_by: None, replaces: None }
            })
            .collect();
        hits.sort_by_key(|h| h.ord);
        // mark restatements among the selection (older -> newer)
        if self.cfg.supersede != Supersede::Off {
            let sets: Vec<HashSet<String>> = hits.iter().map(|h| content_set(&mut a, &h.text)).collect();
            for j in 0..hits.len() {
                for i in 0..j {
                    if hits[i].role == Role::User && hits[j].role == Role::User && hits[i].replaced_by.is_none() && restates(&sets[i], &sets[j], &hits[j].text) {
                        hits[i].replaced_by = Some(hits[j].turn);
                        hits[j].replaces = Some(hits[i].turn);
                    }
                }
            }
            if self.cfg.supersede == Supersede::Drop {
                hits.retain(|h| h.replaced_by.is_none());
            }
        }
        // budget: drop the lowest-scoring excerpts until they fit
        while hits.iter().map(|h| h.text.len()).sum::<usize>() > self.cfg.max_chars && hits.len() > 1 {
            let (w, _) = hits.iter().enumerate().min_by(|x, y| x.1.score.total_cmp(&y.1.score)).unwrap();
            hits.remove(w);
        }
        hits
    }
}

/// Excerpts as reference passages (oldest first), labelled with where they come from.
pub fn as_passages(r: &Recall) -> Vec<String> {
    let n = r.messages;
    r.hits
        .iter()
        .map(|h| {
            let t = h.text.replace('\n', " ");
            match (h.role, h.replaced_by, h.replaces) {
                (Role::Doc, _, _) => format!("From the text above (sentence {} of {}): {t}", h.ord + 1, r.sentences),
                (Role::Assistant, _, _) => format!("Your assistant answered earlier in this conversation (turn {} of {n}): {t}", h.turn + 1),
                (Role::User, Some(by), _) => format!("You said earlier in this conversation (turn {} of {n}; replaced at turn {}): {t}", h.turn + 1, by + 1),
                (Role::User, None, Some(old)) => format!("You said later in this conversation (turn {} of {n}; latest, replaces turn {}): {t}", h.turn + 1, old + 1),
                (Role::User, None, None) => format!("You said earlier in this conversation (turn {} of {n}): {t}", h.turn + 1),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn conv(n_filler: usize, facts: &[(usize, &str)]) -> Vec<Value> {
        let mut m = vec![json!({"role": "system", "content": "detailed thinking off"})];
        for i in 0..n_filler {
            for (at, f) in facts {
                if *at == i {
                    m.push(json!({"role": "user", "content": f}));
                    m.push(json!({"role": "assistant", "content": "Noted."}));
                }
            }
            m.push(json!({"role": "user", "content": format!("Can you give me tip number {i} for growing tomatoes on a balcony?")}));
            m.push(json!({"role": "assistant", "content": format!("Tip {i}: water deeply in the morning and keep the pots in full sun.")}));
        }
        m
    }

    fn ask(l: &Ledger, key: &str, msgs: &[Value], q: &str) -> Recall {
        let t = turns_of(msgs, msgs.len());
        let tr: Vec<(Role, u32, &str)> = t.iter().map(|(r, i, s)| (*r, *i, s.as_str())).collect();
        l.recall(key, &tr, msgs.len() as u32, q, 6)
    }

    #[test]
    fn chunks_cover_long_turns_in_sentence_windows() {
        let t = "One short sentence. ".repeat(100);
        let ch = chunk_turn(&t);
        assert!(ch.len() > 3);
        assert!(ch.iter().all(|&(a, b, _)| b - a <= CHUNK + 30));
        assert_eq!(ch.first().unwrap().0, 0);
        assert!(ch.windows(2).all(|w| w[0].1 == w[1].0), "contiguous");
        assert_eq!(chunk_turn("Quick note for later: the Wi-Fi password is fjord-2163.").len(), 1);
    }

    #[test]
    fn finds_planted_facts_and_marks_updates() {
        let l = Ledger::new(Cfg { mode: Mode::Auto, ..Cfg::default() }, None, None);
        let m = conv(300, &[
            (20, "Quick note for later: We booked the Marigold conference room for the quarterly review."),
            (120, "Quick note for later: The guest Wi-Fi password at the branch office is heron-4417."),
            (250, "Update: We booked the Quartz conference room for the quarterly review. Please use this instead of what I told you before."),
        ]);
        let r = ask(&l, "u|s", &m, "Which conference room is booked for the quarterly review? Answer briefly using the details I gave you earlier in this conversation.");
        let texts: Vec<&str> = r.hits.iter().map(|h| h.text.as_str()).collect();
        assert!(texts.iter().any(|t| t.contains("Quartz")), "{texts:?}");
        let old = r.hits.iter().find(|h| h.text.contains("Marigold")).expect("the earlier statement is shown");
        let new = r.hits.iter().find(|h| h.text.contains("Quartz")).unwrap();
        assert_eq!(old.replaced_by, Some(new.turn));
        assert!(as_passages(&r).iter().any(|p| p.contains("latest, replaces turn")));
        // two questions in one: both facts
        let r2 = ask(&l, "u|s", &m, "What is the guest Wi-Fi password at the branch office? Which conference room is booked for the quarterly review?");
        let all: String = r2.hits.iter().map(|h| h.text.clone()).collect();
        assert!(all.contains("heron-4417") && all.contains("Quartz"), "{all}");
        assert_eq!(r2.new_turns, 0, "the same conversation is indexed once");
    }

    #[test]
    fn indexes_incrementally_and_rebuilds_on_divergence() {
        let l = Ledger::new(Cfg::default(), None, None);
        let m = conv(50, &[]);
        let r = ask(&l, "k", &m, "tomatoes?");
        assert_eq!(r.new_turns, 100);
        let mut m2 = m.clone();
        m2.push(json!({"role": "user", "content": "Quick note for later: my parking level is 7."}));
        m2.push(json!({"role": "assistant", "content": "Noted."}));
        let r2 = ask(&l, "k", &m2, "Which level did I park on?");
        assert_eq!(r2.new_turns, 2, "only the new turns are indexed");
        assert!(r2.hits.iter().any(|h| h.text.contains("parking level is 7")));
        // a different conversation under the same key: rebuilt from the first differing turn, never leaks the old one
        let mut m3 = m.clone();
        m3[3] = json!({"role": "user", "content": "Something else entirely about bicycles and gears."});
        let r3 = ask(&l, "k", &m3, "Which level did I park on?");
        let req_text: String = m3.iter().map(|x| history::text_of(x)).collect::<Vec<_>>().join("\n");
        assert!(r3.hits.iter().all(|h| req_text.contains(&h.text)), "every excerpt comes from the current request");
        assert!(!r3.hits.iter().any(|h| h.text.contains("parking")));
    }

    #[test]
    fn the_question_is_never_returned() {
        let l = Ledger::new(Cfg::default(), None, None);
        let mut m = conv(20, &[]);
        m.push(json!({"role": "user", "content": "What is the secret xylophone code?"}));
        let t = turns_of(&m, m.len() - 1);
        let tr: Vec<(Role, u32, &str)> = t.iter().map(|(r, i, s)| (*r, *i, s.as_str())).collect();
        let r = l.recall("q", &tr, m.len() as u32, "What is the secret xylophone code?", 6);
        assert!(r.hits.iter().all(|h| !h.text.contains("xylophone")));
    }

    #[test]
    fn sub_questions_split_on_question_marks() {
        assert_eq!(sub_questions("Who is it? Where is it? Answer briefly."), vec!["Who is it?", "Where is it?"]);
        assert_eq!(sub_questions("Tell me the code"), vec!["Tell me the code"]);
    }
}
