//! Other inference runtimes behind terrabeam (0.7.1): a preset (`--engine mlx`, `koboldcpp`, `llamafile`, `mistralrs`,
//! `trtllm`, `ollama`) or any command line (`--engine-cmd`). terrabeam starts the runtime on an internal port, waits until it
//! answers, and serves the engram, memory and ledger in front of it, as it does for llama.cpp. A runtime that is already
//! running is fronted with `terrabeam proxy --upstream URL` instead.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// A runtime terrabeam knows how to start. Command lines use the placeholders of [`Vars`].
pub struct Runtime {
    pub name: &'static str,
    /// the program looked for on PATH (and in `<home>/engines/<name>/bin`)
    pub bin: &'static str,
    pub cmd: &'static str,
    /// environment for the runtime
    pub env: &'static [(&'static str, &'static str)],
    /// a command run once the runtime answers (e.g. importing the model), with the same placeholders
    pub after: Option<&'static str>,
    /// the model name requests must carry, when the runtime checks it (each request's `model` is rewritten to it)
    pub served: Option<&'static str>,
    pub about: &'static str,
}

pub const RUNTIMES: &[Runtime] = &[
    Runtime {
        name: "mlx",
        bin: "mlx_lm.server",
        cmd: "mlx_lm.server --model {hf} --host 127.0.0.1 --port {port}",
        env: &[],
        after: None,
        // mlx_lm.server loads whatever `model` names: keep it on the one it started with
        served: Some("{hf}"),
        about: "Apple MLX (mlx-lm) on Apple Silicon; MLX weights from the manifest's engines.mlx, else --hf-repo",
    },
    Runtime {
        name: "koboldcpp",
        bin: "koboldcpp",
        cmd: "koboldcpp --model {model} --host 127.0.0.1 --port {port} --contextsize {ctx} --gpulayers -1 --quiet",
        env: &[],
        after: None,
        served: None,
        about: "KoboldCpp, the GGUF",
    },
    Runtime {
        name: "llamafile",
        bin: "llamafile",
        // 0.10 (llama-server options; 0.9 and older also took --nobrowser, no longer accepted)
        cmd: "llamafile --server -m {model} --host 127.0.0.1 --port {port} -c {ctx}",
        env: &[],
        after: None,
        served: None,
        about: "Mozilla llamafile, the GGUF",
    },
    Runtime {
        name: "mistralrs",
        bin: "mistralrs-server",
        cmd: "mistralrs-server --port {port} gguf -m {model_dir} -f {model_file}",
        env: &[],
        after: None,
        served: None,
        about: "mistral.rs, the GGUF",
    },
    Runtime {
        name: "trtllm",
        bin: "trtllm-serve",
        cmd: "trtllm-serve {hf} --host 127.0.0.1 --port {port} --max_seq_len {ctx}",
        env: &[],
        after: None,
        served: Some("{hf}"),
        about: "NVIDIA TensorRT-LLM (trtllm-serve), Hugging Face weights",
    },
    Runtime {
        name: "ollama",
        bin: "ollama",
        cmd: "ollama serve",
        env: &[("OLLAMA_HOST", "127.0.0.1:{port}"), ("OLLAMA_CONTEXT_LENGTH", "{ctx}")],
        // Ollama serves only models in its own store: import the GGUF (a copy in ~/.ollama) with the context set
        after: Some("ollama create {served} -f {modelfile}"),
        served: Some("tb-{slug}"),
        about: "Ollama: its own server on terrabeam's port, the GGUF imported into its store (a copy)",
    },
];

pub fn preset(name: &str) -> Option<&'static Runtime> {
    let n = name.to_ascii_lowercase();
    let n = match n.as_str() {
        "mlx-lm" | "mlx_lm" => "mlx",
        "kobold" => "koboldcpp",
        "mistral.rs" | "mistral-rs" => "mistralrs",
        "tensorrt-llm" | "tensorrt" | "trt-llm" | "trtllm-serve" => "trtllm",
        x => x,
    };
    RUNTIMES.iter().find(|r| r.name == n)
}

/// What terrabeam fills in a runtime's command line.
#[derive(Clone, Debug, Default)]
pub struct Vars {
    /// the GGUF file
    pub model: Option<PathBuf>,
    /// Hugging Face repo id or local folder
    pub hf: Option<String>,
    pub port: u16,
    pub ctx: u64,
    /// the model's name (manifest)
    pub name: String,
    /// a Modelfile-style file terrabeam wrote (Ollama)
    pub modelfile: Option<PathBuf>,
}

/// The weights a command line asks for: (GGUF file, Hugging Face weights).
pub fn needs(cmd: &str) -> (bool, bool) {
    (["{model}", "{model_dir}", "{model_file}"].iter().any(|p| cmd.contains(p)), cmd.contains("{hf}"))
}

fn slug(name: &str) -> String {
    let s: String = name.to_ascii_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '-' }).collect();
    s.trim_matches('-').to_string()
}

/// `s` with every placeholder filled in: {model} {model_dir} {model_file} {hf} {port} {ctx} {name} {slug} {served}
/// {modelfile}. A placeholder whose value is missing is an error.
pub fn fill(s: &str, v: &Vars, served: Option<&str>) -> Result<String, String> {
    let path = |p: &Option<PathBuf>| p.as_ref().map(|x| x.to_string_lossy().to_string());
    let mut vals: BTreeMap<&str, Option<String>> = BTreeMap::new();
    vals.insert("model", path(&v.model));
    vals.insert("model_dir", v.model.as_ref().and_then(|p| p.parent()).map(|p| p.to_string_lossy().to_string()));
    vals.insert("model_file", v.model.as_ref().and_then(|p| p.file_name()).map(|p| p.to_string_lossy().to_string()));
    vals.insert("hf", v.hf.clone());
    vals.insert("port", Some(v.port.to_string()));
    vals.insert("ctx", Some(v.ctx.to_string()));
    vals.insert("name", Some(v.name.clone()));
    vals.insert("slug", Some(slug(&v.name)));
    vals.insert("served", served.map(String::from));
    vals.insert("modelfile", path(&v.modelfile));
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        match tail.find('}').map(|j| (&tail[..j], j)) {
            Some((key, j)) if vals.contains_key(key) => {
                out.push_str(vals[key].as_deref().ok_or_else(|| format!("no value for {{{key}}}"))?);
                rest = &tail[j + 1..];
            }
            _ => {
                out.push('{');
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    Ok(out)
}

/// The words of a command line as a shell splits them (single and double quotes group, a backslash escapes outside single
/// quotes; nothing is expanded), each with its placeholders filled in afterwards, so a path with spaces stays one argument.
pub fn words(cmd: &str, v: &Vars, served: Option<&str>) -> Result<Vec<String>, String> {
    let mut out = vec![];
    let mut cur = String::new();
    let (mut any, mut q) = (false, None::<char>);
    let mut it = cmd.chars();
    while let Some(ch) = it.next() {
        match (q, ch) {
            (None, c) if c.is_whitespace() => {
                if any {
                    out.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            (None, '\'' | '"') => {
                q = Some(ch);
                any = true;
            }
            (Some(o), c) if c == o => q = None,
            (Some('\''), c) => cur.push(c),
            (_, '\\') => {
                cur.push(it.next().ok_or("a trailing backslash")?);
                any = true;
            }
            (_, c) => {
                cur.push(c);
                any = true;
            }
        }
    }
    if q.is_some() {
        return Err("an unclosed quote".into());
    }
    if any {
        out.push(cur);
    }
    if out.is_empty() {
        return Err("an empty command".into());
    }
    out.iter().map(|w| fill(w, v, served)).collect()
}

/// Environment settings for a runtime, in order
pub type Env = Vec<(String, String)>;

/// Leading `NAME=value` words, as in a shell (`CUDA_VISIBLE_DEVICES=1 koboldcpp ...`): (the runtime's environment, the
/// command). Fails when only assignments are left.
pub fn split_env(w: Vec<String>) -> Result<(Env, Vec<String>), String> {
    let is_env = |x: &str| x.split_once('=').is_some_and(|(k, _)| {
        let mut c = k.chars();
        c.next().is_some_and(|f| f.is_ascii_alphabetic() || f == '_') && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
    });
    let n = w.iter().take_while(|x| is_env(x)).count();
    if n == w.len() {
        return Err("no program after the NAME=value settings".into());
    }
    let env = w[..n].iter().filter_map(|x| x.split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
    Ok((env, w[n..].to_vec()))
}

/// A program on PATH or in terrabeam's own install of it (`<home>/engines/<name>/bin`).
pub fn which(home: &Path, name: &str, bin: &str) -> Option<PathBuf> {
    let exe = |d: &Path| -> Option<PathBuf> {
        [bin.to_string(), format!("{bin}.exe")].iter().map(|b| d.join(b)).find(|p| p.is_file())
    };
    let own = home.join("engines").join(name);
    exe(&own.join("bin")).or_else(|| exe(&own.join("Scripts"))).or_else(|| std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).find_map(|d| exe(&d))))
}

/// The runtime answers: GET /health, else GET /v1/models, with a 2xx.
pub async fn ready(c: &reqwest::Client, upstream: &str) -> bool {
    for p in ["/health", "/v1/models"] {
        if c.get(format!("{upstream}{p}")).timeout(std::time::Duration::from_secs(2)).send().await.map(|r| r.status().is_success()).unwrap_or(false) {
            return true;
        }
    }
    false
}

/// One line per preset for `terrabeam engines`: found or not, and what it runs.
pub fn describe(home: &Path) -> Vec<String> {
    RUNTIMES
        .iter()
        .map(|r| match which(home, r.name, r.bin) {
            Some(p) => format!("{:<10} found ({}): {}", r.name, p.display(), r.about),
            None => format!("{:<10} not installed ({}): {}", r.name, r.bin, r.about),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v() -> Vars {
        Vars { model: Some(PathBuf::from("/m/My Models/CTRL-35B-A3B-LB-IQ1_S.gguf")), hf: Some("tablinum/CTRL-35B-A3B".into()), port: 18080,
            ctx: 1_048_576, name: "CTRL-35B-A3B".into(), modelfile: None }
    }

    #[test]
    fn presets_fill_in_and_keep_paths_whole() {
        let k = preset("KoboldCpp").unwrap();
        assert_eq!(words(k.cmd, &v(), None).unwrap(), ["koboldcpp", "--model", "/m/My Models/CTRL-35B-A3B-LB-IQ1_S.gguf", "--host", "127.0.0.1",
            "--port", "18080", "--contextsize", "1048576", "--gpulayers", "-1", "--quiet"]);
        let m = preset("mistral.rs").unwrap();
        let w = words(m.cmd, &v(), None).unwrap();
        assert_eq!(&w[w.len() - 4..], ["-m", "/m/My Models", "-f", "CTRL-35B-A3B-LB-IQ1_S.gguf"]);
        assert_eq!(needs(m.cmd), (true, false));
        assert_eq!(needs(preset("mlx").unwrap().cmd), (false, true));
        let o = preset("ollama").unwrap();
        let served = fill(o.served.unwrap(), &v(), None).unwrap();
        assert_eq!(served, "tb-ctrl-35b-a3b");
        let mf = Vars { modelfile: Some(PathBuf::from("/h/ollama.Modelfile")), ..v() };
        assert_eq!(words(o.after.unwrap(), &mf, Some(&served)).unwrap(), ["ollama", "create", "tb-ctrl-35b-a3b", "-f", "/h/ollama.Modelfile"]);
        assert_eq!(fill(o.env[0].1, &v(), None).unwrap(), "127.0.0.1:18080");
    }

    #[test]
    fn a_users_command_line_splits_like_a_shell() {
        let w = words(r#"/opt/ik llama/llama-server -m "{model}" --port {port} -c {ctx} --chat-template-kwargs '{"enable_thinking":false}' a\ b"#, &v(), None).unwrap();
        assert_eq!(w, ["/opt/ik", "llama/llama-server", "-m", "/m/My Models/CTRL-35B-A3B-LB-IQ1_S.gguf", "--port", "18080", "-c", "1048576",
            "--chat-template-kwargs", r#"{"enable_thinking":false}"#, "a b"]);
        // braces that are not placeholders stay; a placeholder without a value is an error
        assert_eq!(fill("{x} {port}", &v(), None).unwrap(), "{x} 18080");
        assert!(words("srv {hf}", &Vars { hf: None, ..v() }, None).is_err());
        assert!(words("srv 'open", &v(), None).is_err());
        assert!(words("   ", &v(), None).is_err());
        let (env, cmd) = split_env(words("CUDA_VISIBLE_DEVICES=1 GGML_VK_VISIBLE_DEVICES= koboldcpp --model={model}", &v(), None).unwrap()).unwrap();
        assert_eq!(env, [("CUDA_VISIBLE_DEVICES".to_string(), "1".to_string()), ("GGML_VK_VISIBLE_DEVICES".to_string(), String::new())]);
        assert_eq!(cmd, ["koboldcpp", "--model=/m/My Models/CTRL-35B-A3B-LB-IQ1_S.gguf"]);
        assert!(split_env(vec!["A=1".into()]).is_err());
    }
}
