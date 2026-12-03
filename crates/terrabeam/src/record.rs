//! `--record DIR`: every chat exchange written as one JSON line, exactly as the model saw and produced it, for building
//! training data in the same harness the model is served in. Opt-in, local files only; terrabeam never uploads them.
//! Exchanges whose passages come from a health table are not written. User and conversation ids are stored as hashes.
//! Long conversations: the messages before the last user turn, when over 1 MB of JSON, are written once to
//! `blobs/<sha256>.json.gz` and the row refers to them (`trajectory_prefix_blob`), so each turn of a multi-million-token
//! conversation does not write the whole history again.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

/// Tables whose content must never leave the machine in any derived form (Tablinum policy).
pub const HEALTH_TABLES: &[&str] = &["health", "healthp", "psych", "fdalabel", "cdcj"];

pub struct Recorder {
    dir: PathBuf,
    lock: Mutex<()>,
}

pub struct Exchange<'a> {
    pub harness: &'a str,
    pub model: &'a str,
    pub user: &'a str,
    pub session: &'a str,
    /// the request body as the client sent it
    pub request: &'a Value,
    /// every message the model saw in its last step, plus what it produced (hidden tool steps included)
    pub trajectory: Vec<Value>,
    pub tools: Option<&'a Value>,
    /// the assistant message the client received
    pub response: Value,
    pub sources: Vec<String>,
    pub finish: Option<String>,
    pub usage: Option<Value>,
    pub steps: usize,
    pub ms: u64,
}

/// Prefixes larger than this go to a blob file.
const BLOB_MIN: usize = 1 << 20;

fn hash(s: &str) -> String {
    hex::encode(&Sha256::digest(s.as_bytes())[..8])
}

pub fn is_health(source: &str) -> bool {
    let t = source.split(':').next().unwrap_or("");
    HEALTH_TABLES.contains(&t)
}

impl Recorder {
    pub fn open(dir: PathBuf) -> anyhow::Result<Self> {
        std::fs::create_dir_all(&dir)?;
        Ok(Recorder { dir, lock: Mutex::new(()) })
    }

    /// Returns false when the exchange was skipped (health passages) or could not be written.
    pub fn write(&self, x: Exchange) -> bool {
        if x.sources.iter().any(|s| is_health(s)) {
            return false;
        }
        let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let day = ts / 86400;
        let _g = self.lock.lock().unwrap();
        // split a long history off into a blob: everything before the last user turn
        let cut = x.trajectory.iter().rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("user")).unwrap_or(0);
        let prefix = serde_json::to_vec(&x.trajectory[..cut]).unwrap_or_default();
        let blob = (prefix.len() > BLOB_MIN).then(|| self.blob(&prefix)).flatten();
        let (traj, request) = match &blob {
            Some(_) => {
                let mut req = serde_json::Map::new();
                for (k, v) in x.request.as_object().into_iter().flatten() {
                    if k != "messages" {
                        req.insert(k.clone(), v.clone());
                    }
                }
                req.insert("messages_omitted".into(), json!(true));
                (json!(&x.trajectory[cut..]), Value::Object(req))
            }
            None => (json!(x.trajectory), x.request.clone()),
        };
        let row = json!({
            "ts": ts, "harness": x.harness, "model": x.model, "user": hash(x.user), "session": hash(&format!("{}|{}", x.user, x.session)),
            "request": request, "trajectory": traj, "trajectory_prefix_blob": blob, "trajectory_prefix_messages": blob.as_ref().map(|_| cut),
            "tools": x.tools, "response": x.response, "sources": x.sources, "finish": x.finish, "usage": x.usage, "steps": x.steps, "ms": x.ms,
        });
        let path = self.dir.join(format!("exchanges-{day}.jsonl"));
        let r = std::fs::OpenOptions::new().create(true).append(true).open(&path).and_then(|mut f| writeln!(f, "{row}"));
        if let Err(e) = &r {
            eprintln!("terrabeam: record {}: {e}", path.display());
        }
        r.is_ok()
    }

    /// Write `data` once as `blobs/<sha256>.json.gz`; returns the hash.
    fn blob(&self, data: &[u8]) -> Option<String> {
        let h = hex::encode(Sha256::digest(data));
        let dir = self.dir.join("blobs");
        let path = dir.join(format!("{h}.json.gz"));
        if !path.exists() {
            std::fs::create_dir_all(&dir).ok()?;
            let tmp = dir.join(format!("{h}.tmp"));
            let f = std::fs::File::create(&tmp).ok()?;
            let mut gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            gz.write_all(data).ok()?;
            gz.finish().ok()?;
            std::fs::rename(&tmp, &path).ok()?;
        }
        Some(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_health_and_hashes_ids() {
        let d = std::env::temp_dir().join(format!("tb-rec-{}", std::process::id()));
        let r = Recorder::open(d.clone()).unwrap();
        let req = json!({"messages": []});
        let ex = |src: Vec<String>| Exchange {
            harness: "h", model: "m", user: "alice", session: "s1", request: &req, trajectory: vec![], tools: None,
            response: json!({}), sources: src, finish: None, usage: None, steps: 1, ms: 1,
        };
        assert!(!r.write(ex(vec!["healthp:12".into()])));
        assert!(r.write(ex(vec!["wiki:1".into()])));
        let body: String = std::fs::read_dir(&d).unwrap().map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap()).collect();
        assert_eq!(body.lines().count(), 1);
        assert!(!body.contains("alice"));
        std::fs::remove_dir_all(d).ok();
    }

    #[test]
    fn long_prefixes_go_to_one_blob() {
        let d = std::env::temp_dir().join(format!("tb-rec-blob-{}", std::process::id()));
        let r = Recorder::open(d.clone()).unwrap();
        let big = "x".repeat(BLOB_MIN + 10);
        let hist = vec![json!({"role": "user", "content": big}), json!({"role": "assistant", "content": "ok"})];
        let req = json!({"messages": hist, "temperature": 1.0});
        for q in ["first?", "second?"] {
            let mut traj = hist.clone();
            traj.push(json!({"role": "user", "content": q}));
            traj.push(json!({"role": "assistant", "content": "a"}));
            let ex = Exchange { harness: "h", model: "m", user: "u", session: "s", request: &req, trajectory: traj, tools: None,
                response: json!({}), sources: vec![], finish: None, usage: None, steps: 1, ms: 1 };
            assert!(r.write(ex));
        }
        let blobs: Vec<_> = std::fs::read_dir(d.join("blobs")).unwrap().collect();
        assert_eq!(blobs.len(), 1, "the shared prefix is stored once");
        let rows: Vec<Value> = std::fs::read_dir(&d).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "jsonl"))
            .flat_map(|e| std::fs::read_to_string(e.path()).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect::<Vec<Value>>()).collect();
        assert_eq!(rows.len(), 2);
        for row in &rows {
            assert!(row["trajectory_prefix_blob"].is_string());
            assert_eq!(row["trajectory_prefix_messages"], 2);
            assert!(row.to_string().len() < 10_000, "rows stay small");
            assert_eq!(row["request"]["messages_omitted"], true);
        }
        std::fs::remove_dir_all(d).ok();
    }
}
