//! In-RAM hybrid index over one conversation or document (terrabeam's session ledger): BM25 postings that can grow and be cut
//! back between requests (a conversation is re-sent with one more turn, or diverges at some turn), plus brute-force dense
//! search over static-embedding vectors. No tantivy writer/commit/reader cycle: appending ~50K chunks for a 3M-token history
//! and truncating to a turn are both cheap.

use crate::embed::StaticEmbed;
use rayon::prelude::*;
use std::collections::HashMap;
pub use tantivy::tokenizer::TextAnalyzer;
use tantivy::tokenizer::{Language, LowerCaser, RemoveLongFilter, SimpleTokenizer, Stemmer, StopWordFilter};

/// The library's lexical analysis (en_stem) plus English stop words.
pub fn analyzer() -> TextAnalyzer {
    let b = TextAnalyzer::builder(SimpleTokenizer::default()).filter(RemoveLongFilter::limit(40)).filter(LowerCaser);
    match StopWordFilter::new(Language::English) {
        Some(sw) => b.filter(sw).filter(Stemmer::new(Language::English)).build(),
        None => TextAnalyzer::builder(SimpleTokenizer::default()).filter(RemoveLongFilter::limit(40)).filter(LowerCaser).filter(Stemmer::new(Language::English)).build(),
    }
}

/// Content terms of `text` (stemmed, lowercased, no stop words), in order, repeats kept.
pub fn terms(a: &mut TextAnalyzer, text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut ts = a.token_stream(text);
    while ts.advance() {
        out.push(ts.token().text.clone());
    }
    out
}

/// Terms (and the embedding, when there is an embedder) of many texts, in parallel.
pub fn analyze_many(texts: &[&str], embed: Option<&StaticEmbed>) -> Vec<(Vec<String>, Option<Vec<f32>>)> {
    texts
        .par_iter()
        .map_init(analyzer, |a, t| (terms(a, t), embed.and_then(|e| e.embed(t).ok())))
        .collect()
}

#[derive(Default)]
pub struct MemIndex {
    dim: usize,
    vecs: Vec<f32>,
    has_vec: Vec<bool>,
    doc_len: Vec<u32>,
    /// term -> (doc, term frequency), docs ascending (they are appended in order)
    postings: HashMap<String, Vec<(u32, u16)>>,
    total_len: u64,
}

impl MemIndex {
    pub fn new(dim: usize) -> Self {
        MemIndex { dim, ..Default::default() }
    }

    pub fn len(&self) -> usize {
        self.doc_len.len()
    }

    pub fn is_empty(&self) -> bool {
        self.doc_len.is_empty()
    }

    /// Approximate heap bytes.
    pub fn bytes(&self) -> usize {
        self.vecs.len() * 4 + self.doc_len.len() * 5 + self.postings.iter().map(|(k, v)| k.len() + 48 + v.len() * 8).sum::<usize>()
    }

    /// Append a document; returns its id.
    pub fn push(&mut self, terms: &[String], vec: Option<&[f32]>) -> u32 {
        let id = self.doc_len.len() as u32;
        let mut tf: HashMap<&str, u16> = HashMap::new();
        for t in terms {
            let e = tf.entry(t.as_str()).or_default();
            *e = e.saturating_add(1);
        }
        for (t, n) in tf {
            self.postings.entry(t.to_string()).or_default().push((id, n));
        }
        self.doc_len.push(terms.len() as u32);
        self.total_len += terms.len() as u64;
        match vec.filter(|v| v.len() == self.dim && self.dim > 0) {
            Some(v) => {
                self.vecs.extend_from_slice(v);
                self.has_vec.push(true);
            }
            None => {
                self.vecs.extend(std::iter::repeat_n(0.0, self.dim));
                self.has_vec.push(false);
            }
        }
        id
    }

    /// Keep documents `0..n`.
    pub fn truncate(&mut self, n: usize) {
        if n >= self.len() {
            return;
        }
        self.postings.retain(|_, p| {
            while p.last().is_some_and(|&(d, _)| d as usize >= n) {
                p.pop();
            }
            !p.is_empty()
        });
        self.total_len = self.doc_len[..n].iter().map(|&l| l as u64).sum();
        self.doc_len.truncate(n);
        self.has_vec.truncate(n);
        self.vecs.truncate(n * self.dim);
    }

    /// BM25 (k1 1.2, b 0.75) top `n` over the allowed documents, best first.
    pub fn bm25(&self, q_terms: &[String], n: usize, allow: impl Fn(u32) -> bool) -> Vec<(f32, u32)> {
        let nd = self.len() as f32;
        if nd == 0.0 {
            return vec![];
        }
        let avg = (self.total_len as f32 / nd).max(1.0);
        let mut uniq: Vec<&String> = q_terms.iter().collect();
        uniq.sort();
        uniq.dedup();
        let mut acc: HashMap<u32, f32> = HashMap::new();
        for t in uniq {
            let Some(p) = self.postings.get(t) else { continue };
            let idf = ((nd - p.len() as f32 + 0.5) / (p.len() as f32 + 0.5) + 1.0).ln();
            for &(d, tf) in p {
                if !allow(d) {
                    continue;
                }
                let tf = tf as f32;
                let dl = self.doc_len[d as usize] as f32;
                *acc.entry(d).or_default() += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / avg));
            }
        }
        top(acc.into_iter().map(|(d, s)| (s, d)).collect(), n)
    }

    /// Cosine top `n` (vectors are L2-normalised) over the allowed documents that have a vector, best first.
    pub fn dense(&self, qv: &[f32], n: usize, allow: impl Fn(u32) -> bool) -> Vec<(f32, u32)> {
        if self.dim == 0 || qv.len() != self.dim {
            return vec![];
        }
        let s: Vec<(f32, u32)> = (0..self.len())
            .filter(|&d| self.has_vec[d] && allow(d as u32))
            .map(|d| (dot(&self.vecs[d * self.dim..(d + 1) * self.dim], qv), d as u32))
            .collect();
        top(s, n)
    }

    pub fn vec(&self, d: u32) -> Option<&[f32]> {
        let d = d as usize;
        (d < self.len() && self.has_vec[d]).then(|| &self.vecs[d * self.dim..(d + 1) * self.dim])
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn top(mut s: Vec<(f32, u32)>, n: usize) -> Vec<(f32, u32)> {
    if s.len() > n {
        s.select_nth_unstable_by(n, |a, b| b.0.total_cmp(&a.0));
        s.truncate(n);
    }
    s.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(s: &str) -> Vec<String> {
        terms(&mut analyzer(), s)
    }

    #[test]
    fn analyzes_like_the_library() {
        assert_eq!(t("The booked conference rooms"), vec!["book", "confer", "room"]);
    }

    #[test]
    fn bm25_ranks_and_truncates() {
        let mut ix = MemIndex::new(0);
        ix.push(&t("We booked the Marigold conference room for the quarterly review."), None);
        ix.push(&t("My flight to Lisbon is Delta 1234."), None);
        ix.push(&t("How do I bake sourdough bread at home?"), None);
        ix.push(&t("Update: we booked the Quartz conference room for the quarterly review instead."), None);
        let q = t("Which conference room is booked for the quarterly review?");
        let r = ix.bm25(&q, 10, |_| true);
        assert_eq!(r.len(), 2);
        assert!(r.iter().all(|&(_, d)| d == 0 || d == 3));
        assert_eq!(ix.bm25(&q, 10, |d| d != 3).len(), 1, "allow filter");
        ix.truncate(2);
        assert_eq!(ix.len(), 2);
        let r = ix.bm25(&q, 10, |_| true);
        assert_eq!(r.iter().map(|x| x.1).collect::<Vec<_>>(), vec![0], "postings of removed docs are gone");
        ix.push(&t("A new third document about bread."), None);
        assert_eq!(ix.bm25(&t("bread"), 5, |_| true)[0].1, 2);
    }

    #[test]
    fn dense_top_n() {
        let mut ix = MemIndex::new(3);
        ix.push(&[], Some(&[1.0, 0.0, 0.0]));
        ix.push(&[], Some(&[0.0, 1.0, 0.0]));
        ix.push(&[], None);
        ix.push(&[], Some(&[0.0, 0.0, 1.0]));
        let r = ix.dense(&[0.1, 0.9, 0.0], 2, |_| true);
        assert_eq!(r[0].1, 1);
        assert_eq!(r.len(), 2);
        assert!(ix.vec(2).is_none() && ix.vec(3).is_some());
        ix.truncate(1);
        assert_eq!(ix.dense(&[0.0, 1.0, 0.0], 5, |_| true).len(), 1);
    }
}
