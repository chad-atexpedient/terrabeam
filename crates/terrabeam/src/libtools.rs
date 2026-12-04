//! Tools the model can call itself, run by terrabeam: `search_library` (the library), `remember` / `recall` (memory),
//! `recall_conversation` (the session ledger: this conversation and any long document in it).
//! One definition and one executor shared by the MCP server and the proxy's tool loop, so a model trained on either sees the
//! same tool names, schemas and result layout.

use crate::{ledger, memory};
use serde_json::{json, Value};
use std::sync::Arc;

pub const SEARCH: &str = "search_library";
pub const REMEMBER: &str = "remember";
pub const RECALL: &str = "recall";
pub const RECALL_CONV: &str = "recall_conversation";

/// Which of terrabeam's tools a server offers (fixed per server: the list is rendered near the start of the prompt).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolSet {
    pub library: bool,
    pub memory: bool,
    pub conversation: bool,
}

impl ToolSet {
    pub fn is_empty(&self) -> bool {
        !self.library && !self.memory && !self.conversation
    }

    /// The harness id's `tool=` field: "library" (memory tools ride along with it, as before), "library+conversation", "none".
    pub fn id(&self) -> String {
        let mut v = vec![];
        if self.library {
            v.push("library");
        } else if self.memory {
            v.push("memory");
        }
        if self.conversation {
            v.push("conversation");
        }
        if v.is_empty() {
            "none".into()
        } else {
            v.join("+")
        }
    }

    /// From a `--tools` list ("library,memory,conversation").
    pub fn parse(list: &[String]) -> anyhow::Result<Self> {
        let mut t = ToolSet::default();
        for x in list.iter().map(|s| s.trim().to_ascii_lowercase()) {
            match x.as_str() {
                "library" => t.library = true,
                "memory" => t.memory = true,
                "conversation" => t.conversation = true,
                "none" | "" => {}
                o => anyhow::bail!("unknown tool set {o:?} (library, memory, conversation)"),
            }
        }
        Ok(t)
    }
}

pub const CONV_DESC: &str = "Search this conversation (and any long document pasted into it) for what answers a question: earlier statements, later updates, and sentences of the document. Returns excerpts with their turn or sentence numbers, oldest first. Use it when the answer depends on something said or written much earlier.";

pub const SEARCH_DESC: &str = "Search the Tablinum knowledge library (Wikipedia-style reference, law, software docs, research papers, Stack Exchange, open textbooks) and return the best passages for a question. Use a passage only if it states the answer.";

/// (name, description, JSON schema) of each tool in the set.
pub fn specs(ts: ToolSet) -> Vec<(&'static str, &'static str, Value)> {
    let mut t = vec![];
    if ts.library {
        t.push((
            SEARCH,
            SEARCH_DESC,
            json!({"type": "object", "properties": {"query": {"type": "string", "description": "the question, in plain words"}, "k": {"type": "integer", "minimum": 1, "maximum": 8, "description": "passages to return (default 3)"}}, "required": ["query"]}),
        ));
    }
    if ts.conversation {
        t.push((
            RECALL_CONV,
            CONV_DESC,
            json!({"type": "object", "properties": {"query": {"type": "string", "description": "what to look for, in plain words"}, "k": {"type": "integer", "minimum": 1, "maximum": 12, "description": "excerpts to return (default 6)"}}, "required": ["query"]}),
        ));
    }
    if ts.memory {
        t.push((REMEMBER, "Save a short note to the user's persistent memory (credentials are redacted).", json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})));
        t.push((RECALL, "Find notes in the user's persistent memory that relate to a question.", json!({"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})));
    }
    t
}

/// OpenAI `tools` entries.
pub fn openai_tools(ts: ToolSet) -> Vec<Value> {
    specs(ts).into_iter().map(|(n, d, s)| json!({"type": "function", "function": {"name": n, "description": d, "parameters": s}})).collect()
}

pub fn is_ours(name: &str, ts: ToolSet) -> bool {
    (ts.library && name == SEARCH) || (ts.memory && (name == REMEMBER || name == RECALL)) || (ts.conversation && name == RECALL_CONV)
}

/// Passages as a tool result: `[1] (table: title) text`, blank line between.
pub fn format_hits(hits: &[engram::Hit]) -> String {
    hits.iter()
        .enumerate()
        .map(|(i, h)| format!("[{}] ({}{}) {}", i + 1, h.table, if h.passage.title.is_empty() { String::new() } else { format!(": {}", h.passage.title) }, h.passage.text))
        .collect::<Vec<_>>()
        .join("\n\n")
}

pub struct Ctx<'a> {
    pub eg: Option<Arc<engram::Engram>>,
    pub tables: &'a [String],
    pub mem: &'a memory::Memory,
    pub user: &'a str,
    pub session: &'a str,
    pub k: usize,
    /// memory is on for this request (the remember / recall tools stay listed either way, so the prompt prefix is stable)
    pub mem_on: bool,
    /// the session ledger, this conversation's scope ("user|session") and its messages (for recall_conversation)
    pub ledger: Option<&'a ledger::Ledger>,
    pub scope: &'a str,
    pub msgs: &'a [Value],
}

/// Run one tool call. Returns (result text, is_error, sources used as "table:pid").
pub async fn exec(name: &str, args: &Value, c: &Ctx<'_>) -> (String, bool, Vec<String>) {
    match name {
        SEARCH => {
            let q = args["query"].as_str().unwrap_or("").trim().to_string();
            if q.is_empty() {
                return ("query is required".into(), true, vec![]);
            }
            let Some(eg) = c.eg.clone() else { return ("the library is off".into(), true, vec![]) };
            let k = args["k"].as_u64().map(|k| k.clamp(1, 8) as usize).unwrap_or(c.k);
            let tables = c.tables.to_vec();
            let r = tokio::task::spawn_blocking(move || eg.retrieve(&q, k, &tables.iter().map(|s| s.as_str()).collect::<Vec<_>>())).await;
            match r {
                Ok(Ok(hits)) if !hits.is_empty() => (format_hits(&hits), false, hits.iter().map(|h| format!("{}:{}", h.table, h.pid)).collect()),
                Ok(Ok(_)) => ("no passages found".into(), false, vec![]),
                Ok(Err(e)) => (format!("search failed: {e:#}"), true, vec![]),
                Err(e) => (format!("search failed: {e}"), true, vec![]),
            }
        }
        REMEMBER | RECALL if !c.mem_on => ("memory is off for this request".into(), false, vec![]),
        REMEMBER => {
            let t = args["text"].as_str().unwrap_or("");
            if t.trim().is_empty() {
                return ("text is required".into(), true, vec![]);
            }
            c.mem.add(c.user, c.session, "user", t);
            ("saved".into(), false, vec![])
        }
        RECALL => {
            let notes = c.mem.recall(c.user, c.session, args["query"].as_str().unwrap_or(""), &Default::default(), 8);
            (if notes.is_empty() { "no related notes".into() } else { notes.iter().map(|n| format!("- {}", n.text)).collect::<Vec<_>>().join("\n") }, false, vec![])
        }
        RECALL_CONV => {
            let q = args["query"].as_str().unwrap_or("").trim().to_string();
            if q.is_empty() {
                return ("query is required".into(), true, vec![]);
            }
            let Some(lg) = c.ledger else { return ("the conversation ledger is off".into(), true, vec![]) };
            let k = args["k"].as_u64().map(|k| k.clamp(1, 12) as usize).unwrap_or(lg.cfg.k);
            let r = tokio::task::block_in_place(|| {
                let (t, n) = ledger::conversation_of(c.msgs);
                let tr: Vec<(ledger::Role, u32, &str)> = t.iter().map(|(r, j, s)| (*r, *j, s.as_str())).collect();
                lg.recall(c.scope, &tr, n, &q, k)
            });
            let p = ledger::as_passages(&r);
            if p.is_empty() {
                ("nothing in this conversation matches".into(), false, vec![])
            } else {
                (p.iter().enumerate().map(|(i, t)| format!("[{}] {t}", i + 1)).collect::<Vec<_>>().join("\n"), false, vec![])
            }
        }
        other => (format!("unknown tool: {other}"), true, vec![]),
    }
}

/// Tool-call arguments arrive as a JSON string (OpenAI) or, from some servers, as an object.
pub fn args_of(tc: &Value) -> Value {
    match &tc["function"]["arguments"] {
        Value::String(s) => serde_json::from_str(s).unwrap_or(json!({})),
        v @ Value::Object(_) => v.clone(),
        _ => json!({}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_sets_list_and_name_their_tools() {
        let lib = ToolSet { library: true, memory: true, conversation: false };
        assert_eq!(lib.id(), "library", "the library tool with memory keeps its old harness id");
        assert_eq!(specs(lib).iter().map(|t| t.0).collect::<Vec<_>>(), vec![SEARCH, REMEMBER, RECALL]);
        let conv = ToolSet::parse(&["conversation".into()]).unwrap();
        assert_eq!(conv.id(), "conversation");
        assert!(is_ours(RECALL_CONV, conv) && !is_ours(SEARCH, conv));
        assert_eq!(ToolSet::parse(&["library".into(), "conversation".into()]).unwrap().id(), "library+conversation");
        assert!(ToolSet::parse(&["web".into()]).is_err());
        assert_eq!(ToolSet::default().id(), "none");
    }
}
