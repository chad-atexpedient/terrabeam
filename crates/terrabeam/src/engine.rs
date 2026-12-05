//! Inference engines (terrabeam 0.6): llama.cpp (this machine's native build: CUDA, Metal or CPU), llama.cpp on Vulkan, vLLM
//! and SGLang, and which of them serves a model fastest here.
//!
//! terrabeam's proxy sits in front of whichever engine runs, on an internal port, so the harness (ledger and evidence, memory,
//! library, tools, recording) is the same on all of them; each one keeps the ledger cache-safe with its own prefix cache
//! (llama.cpp's prompt cache, vLLM's automatic prefix caching, SGLang's radix cache).
//!
//! Selection: the engines that are installed (or, for llama.cpp, downloadable), run on this hardware, have weights for the model
//! (GGUF quants for llama.cpp; Hugging Face weights from the manifest's `engines` entry or `--hf-repo` for vLLM / SGLang) and fit
//! at the requested context. They are ranked by speed measured on this machine (`terrabeam bench`, saved in engines.json) when
//! there is a measurement, else by a rule of thumb. One user's decoding is bound by the bytes read per token, so the rule weighs
//! weight size first: vLLM / SGLang lead (SGLang, then vLLM, on GPUs from compute capability 8.0) when their weights are about
//! as small as the GGUF llama.cpp would load (FP8, AWQ), and llama.cpp leads against BF16 weights twice its file's size
//! (measured: Qwen3-8B on an L40S, Q8_0 on llama.cpp 955 turn tok/s vs BF16 on SGLang 643; Qwen3-0.6B on an RTX A2000, Q8_0 on
//! llama.cpp 2,109 vs BF16 on vLLM 1,917). Vulkan on NVIDIA ranks below CUDA.

use crate::hw::{Accel, Hw};
use crate::manifest::{EngineSpec, Manifest};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum Engine {
    /// llama.cpp, the machine's native build (CUDA / Metal / CPU; on AMD and Intel GPUs this is the Vulkan build)
    #[serde(rename = "llama.cpp")]
    LlamaCpp,
    /// llama.cpp's Vulkan build on a machine whose native build is another one (NVIDIA)
    #[serde(rename = "vulkan")]
    Vulkan,
    #[serde(rename = "vllm")]
    Vllm,
    #[serde(rename = "sglang")]
    Sglang,
}

pub const ALL: [Engine; 4] = [Engine::Sglang, Engine::Vllm, Engine::LlamaCpp, Engine::Vulkan];

impl Engine {
    pub fn name(&self) -> &'static str {
        match self {
            Engine::LlamaCpp => "llama.cpp",
            Engine::Vulkan => "vulkan",
            Engine::Vllm => "vllm",
            Engine::Sglang => "sglang",
        }
    }
    pub fn parse(s: &str) -> Option<Engine> {
        match s.to_ascii_lowercase().as_str() {
            "llama.cpp" | "llamacpp" | "llama" | "cuda" | "metal" | "cpu" => Some(Engine::LlamaCpp),
            "vulkan" | "llama.cpp-vulkan" => Some(Engine::Vulkan),
            "vllm" => Some(Engine::Vllm),
            "sglang" => Some(Engine::Sglang),
            _ => None,
        }
    }
    /// engines that serve Hugging Face weights from a Python install
    pub fn is_python(&self) -> bool {
        matches!(self, Engine::Vllm | Engine::Sglang)
    }
    fn package(&self) -> &'static str {
        match self {
            Engine::Vllm => "vllm",
            Engine::Sglang => "sglang",
            _ => "",
        }
    }
}

/// Start `cmd` in its own process group (Unix), so it and every worker it spawns can be stopped together ([`stop_group`]).
pub fn own_group(cmd: &mut tokio::process::Command) {
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(not(unix))]
    let _ = cmd;
}

/// Stop a child started with [`own_group`] and everything under it: SIGTERM to its process group, SIGKILL after 20 s (Unix);
/// `taskkill /T` on its process tree (Windows). A plain kill of the parent would leave its server running and holding the GPU.
pub async fn stop_group(child: &mut tokio::process::Child) {
    if let Some(pid) = child.id() {
        #[cfg(unix)]
        {
            let sig = |s: &str| {
                let _ = Command::new("kill").args([s, "--", &format!("-{pid}")]).stderr(std::process::Stdio::null()).status();
            };
            sig("-TERM");
            for _ in 0..40 {
                if child.try_wait().ok().flatten().is_some() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
            sig("-KILL");
        }
        #[cfg(windows)]
        {
            let _ = Command::new("taskkill").args(["/T", "/F", "/PID", &pid.to_string()]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
        }
    }
    child.kill().await.ok();
}

/// `--engine` values: auto or one engine.
pub fn check_engine(s: &str) -> Result<String, String> {
    if s.eq_ignore_ascii_case("auto") || Engine::parse(s).is_some() {
        Ok(s.to_ascii_lowercase())
    } else {
        Err("auto, llama.cpp, vulkan, vllm or sglang".into())
    }
}

/// A Python engine found on this machine: its interpreter and the package version.
#[derive(Clone, Debug)]
pub struct Installed {
    pub engine: Engine,
    pub python: PathBuf,
    pub version: String,
}

/// vLLM / SGLang installs: `TERRABEAM_VLLM` / `TERRABEAM_SGLANG` (a Python interpreter), terrabeam's own venvs
/// (`<home>/engines/<name>/bin/python`), then the `python3` on PATH. The version comes from the package metadata (fast: the
/// package itself is not imported).
pub fn installed(home: &Path) -> Vec<Installed> {
    let mut out = vec![];
    for e in [Engine::Vllm, Engine::Sglang] {
        let mut pys: Vec<PathBuf> = vec![];
        if let Ok(p) = std::env::var(format!("TERRABEAM_{}", e.package().to_uppercase())) {
            pys.push(PathBuf::from(p));
        }
        pys.push(home.join("engines").join(e.package()).join("bin").join("python"));
        pys.push(PathBuf::from("python3"));
        for py in pys {
            let o = Command::new(&py)
                .args(["-c", &format!("import importlib.metadata as m; print(m.version('{}'))", e.package())])
                .output();
            if let Some(o) = o.ok().filter(|o| o.status.success()) {
                let v = String::from_utf8_lossy(&o.stdout).trim().to_string();
                if !v.is_empty() {
                    out.push(Installed { engine: e, python: py, version: v });
                    break;
                }
            }
        }
    }
    out
}

/// `terrabeam engines install vllm|sglang [version]`: a private venv at `<home>/engines/<name>` (where [`installed`] looks first),
/// made with `uv` when it is on PATH (fast), else `python3 -m venv` + pip. The package brings its own CUDA build of PyTorch.
pub fn install(home: &Path, e: Engine, version: Option<&str>) -> anyhow::Result<()> {
    anyhow::ensure!(e.is_python(), "{} needs no install: terrabeam downloads llama.cpp builds itself", e.name());
    let venv = home.join("engines").join(e.package());
    let py = venv.join("bin").join("python");
    let spec = match (e, version) {
        (_, Some(v)) => format!("{}=={v}", e.package()),
        (Engine::Sglang, None) => "sglang[all]".to_string(),
        _ => e.package().to_string(),
    };
    let run = |prog: &str, args: &[&str]| -> anyhow::Result<()> {
        eprintln!("terrabeam: {prog} {}", args.join(" "));
        let st = Command::new(prog).args(args).status().map_err(|err| anyhow::anyhow!("{prog}: {err}"))?;
        anyhow::ensure!(st.success(), "{prog} failed ({st})");
        Ok(())
    };
    std::fs::create_dir_all(venv.parent().unwrap_or(home))?;
    let uv = Command::new("uv").arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    let v = venv.to_string_lossy().to_string();
    let p = py.to_string_lossy().to_string();
    if uv {
        if !py.exists() {
            run("uv", &["venv", "--python", "3.12", &v])?;
        }
        run("uv", &["pip", "install", "--python", &p, &spec])?;
    } else {
        if !py.exists() {
            run("python3", &["-m", "venv", &v])?;
        }
        run(&p, &["-m", "pip", "install", "--upgrade", "pip"])?;
        run(&p, &["-m", "pip", "install", &spec])?;
    }
    let got = Command::new(&py).args(["-c", &format!("import importlib.metadata as m; print(m.version('{}'))", e.package())]).output()?;
    eprintln!("terrabeam: {} {} installed in {} (terrabeam engines <model> now ranks it)", e.name(), String::from_utf8_lossy(&got.stdout).trim(), v);
    Ok(())
}

/// A Vulkan loader with a real (non-software) GPU.
pub fn vulkan_present() -> bool {
    Command::new("vulkaninfo")
        .arg("--summary")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().any(|l| l.trim_start().starts_with("deviceName") && !l.to_lowercase().contains("llvmpipe")))
        .unwrap_or(false)
}

/// Compute capability of each visible NVIDIA GPU, e.g. (8, 6); empty without NVIDIA.
pub fn nvidia_sm() -> Vec<(u32, u32)> {
    let Some(o) = Command::new("nvidia-smi").args(["--query-gpu=compute_cap", "--format=csv,noheader"]).output().ok().filter(|o| o.status.success()) else {
        return vec![];
    };
    let all: Vec<(u32, u32)> = String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| {
            let (a, b) = l.trim().split_once('.')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect();
    match crate::hw::visible_gpus() {
        Some(ix) => all.into_iter().enumerate().filter(|(i, _)| ix.contains(i)).map(|(_, s)| s).collect(),
        None => all,
    }
}

/// What the ranking knows about the machine (detected once; tests build it by hand).
#[derive(Clone, Debug, Default)]
pub struct Env {
    pub installed: Vec<Installed>,
    pub vulkan: bool,
    pub sm: Vec<(u32, u32)>,
}

impl Env {
    pub fn detect(home: &Path) -> Env {
        Env { installed: installed(home), vulkan: vulkan_present(), sm: nvidia_sm() }
    }
    fn has(&self, e: Engine) -> Option<&Installed> {
        self.installed.iter().find(|i| i.engine == e)
    }
}

/// One engine's standing for a model on this machine.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub engine: Engine,
    pub ok: bool,
    /// higher = faster (measured tokens per second when `measured`, else a rule-of-thumb weight)
    pub score: f64,
    pub measured: bool,
    pub why: String,
    /// tensor-parallel size for vLLM / SGLang
    pub tp: usize,
}

/// Hugging Face weights a Python engine would serve: the manifest's entry for the engine (or its "hf" entry), or `--hf-repo`.
pub fn hf_spec(m: &Manifest, e: Engine, hf_repo: Option<&str>) -> Option<EngineSpec> {
    if let Some(r) = hf_repo {
        return Some(EngineSpec { repo: r.to_string(), ..Default::default() });
    }
    m.engines.get(e.name()).or_else(|| m.engines.get("hf")).cloned()
}

/// Bytes of the Hugging Face weights: the manifest's figure, else the BF16 / F16 GGUF's size (the same tensors), else unknown.
fn hf_bytes(m: &Manifest, s: &EngineSpec) -> Option<u64> {
    s.bytes.or_else(|| m.quants.iter().find(|q| matches!(q.name.to_ascii_uppercase().as_str(), "BF16" | "F16")).map(|q| q.bytes))
}

/// Tensor-parallel size: the largest power of two up to the number of visible GPUs (attention heads split evenly).
fn tp_size(n: usize) -> usize {
    let mut t = 1;
    while t * 2 <= n {
        t *= 2;
    }
    t
}

/// Rank every engine for `m` at `ctx` tokens. `gguf`: bytes of the GGUF llama.cpp would load on the GPU (None without GGUF
/// files); `measured`: tokens per second from `terrabeam bench` on this machine, by engine.
pub fn rank(h: &Hw, env: &Env, m: &Manifest, ctx: u64, gguf: Option<u64>, hf_repo: Option<&str>, measured: &BTreeMap<Engine, f64>) -> Vec<Candidate> {
    let gguf_fits = gguf.is_some();
    let nvidia = matches!(h.accel, Accel::Cuda { .. });
    let min_sm = env.sm.iter().min().copied();
    let mut out = vec![];
    for e in ALL {
        let mut c = Candidate { engine: e, ok: false, score: 0.0, measured: false, why: String::new(), tp: 1 };
        match e {
            Engine::LlamaCpp => {
                let kind = match h.accel {
                    Accel::Cuda { .. } => "CUDA",
                    Accel::Metal => "Metal",
                    Accel::Vulkan => "Vulkan",
                    Accel::Cpu => "CPU",
                };
                if m.quants.is_empty() {
                    c.why = "no GGUF quants".into();
                } else if !gguf_fits {
                    c.why = format!("{kind} build; no quant fits at {ctx} tokens");
                } else {
                    c.ok = true;
                    c.score = if h.accel == Accel::Cpu { 0.3 } else { 1.0 };
                    c.why = format!("{kind} build, GGUF");
                }
            }
            Engine::Vulkan => {
                if !nvidia {
                    c.why = if h.accel == Accel::Vulkan { "this machine's native build is already Vulkan (llama.cpp)".into() } else { "no Vulkan GPU".into() };
                } else if !env.vulkan {
                    c.why = "no Vulkan loader (vulkaninfo)".into();
                } else if m.loop_cfg.is_some() {
                    c.why = "the looped model needs the CUDA fork build".into();
                } else if m.quants.is_empty() || !gguf_fits {
                    c.why = "no GGUF quant fits".into();
                } else {
                    c.ok = true;
                    c.score = 0.8;
                    c.why = "llama.cpp Vulkan build on NVIDIA (usually slower than CUDA)".into();
                }
            }
            Engine::Vllm | Engine::Sglang => {
                let spec = hf_spec(m, e, hf_repo);
                let inst = env.has(e);
                if m.loop_cfg.is_some() {
                    c.why = "the looped model runs on the llama.cpp loop runtime only".into();
                } else if !nvidia {
                    c.why = "NVIDIA GPUs only here (ROCm and Apple not set up)".into();
                } else if min_sm.is_some_and(|s| s < (7, 0)) {
                    c.why = format!("compute capability {}.{} is below 7.0", min_sm.unwrap().0, min_sm.unwrap().1);
                } else if spec.is_none() {
                    c.why = "no Hugging Face weights for it (manifest `engines` entry or --hf-repo)".into();
                } else if let (Some(spec), Some(inst)) = (spec, inst) {
                    let n = h.gpus.len().max(1);
                    let tp = tp_size(n);
                    c.tp = tp;
                    // the weights and the KV cache must sit in VRAM: per GPU, the smallest free memory of the ones used
                    let per_gpu = if h.gpu_free_mib.len() == h.gpus.len() && !h.gpus.is_empty() {
                        h.gpu_free_mib.iter().take(tp).copied().min().unwrap_or(0)
                    } else {
                        h.gpus.iter().take(tp).map(|g| g.1).min().unwrap_or(0)
                    } as f64
                        * 1048576.0;
                    let budget = per_gpu * tp as f64 * if e == Engine::Vllm { 0.90 } else { 0.85 };
                    let kvb = m.ctx_bytes_per_token.get("f16").copied().unwrap_or(0) as f64 * ctx as f64;
                    let need = hf_bytes(m, &spec).map(|b| b as f64 + kvb + 1.5e9 * tp as f64);
                    match need {
                        None => c.why = format!("{} {} installed; weight size unknown (set bytes in the manifest)", e.name(), inst.version),
                        Some(need) if need > budget => {
                            c.why = format!("{:.1} GB of weights + context needed, {:.1} GB of VRAM on {tp} GPU(s)", need / 1e9, budget / 1e9);
                        }
                        Some(need) => {
                            c.ok = true;
                            let modern = min_sm.is_none_or(|s| s >= (8, 0));
                            let base = match (e, modern) {
                                (Engine::Sglang, true) => 1.4,
                                (Engine::Vllm, true) => 1.3,
                                (Engine::Vllm, false) => 1.1,
                                _ => 1.0,
                            };
                            // decoding reads every weight once per token: larger weights than the GGUF decode slower
                            let ratio = match (gguf, hf_bytes(m, &spec)) {
                                (Some(g), Some(w)) if w > 0 && g > 0 => (g as f64 / w as f64).min(1.0),
                                _ => 1.0,
                            };
                            c.score = base * ratio;
                            c.why = format!("{} {}, {} on {tp} GPU(s), {:.1} of {:.1} GB", e.name(), inst.version, spec.repo, need / 1e9, budget / 1e9);
                        }
                    }
                } else {
                    c.why = format!("not installed (terrabeam engines install {0}, or TERRABEAM_{1}=<python>)", e.package(), e.package().to_uppercase());
                }
            }
        }
        if let (true, Some(tps)) = (c.ok, measured.get(&e)) {
            c.score = *tps;
            c.measured = true;
        }
        out.push(c);
    }
    // measured engines first (by speed), then the rule of thumb; engines that cannot run last
    out.sort_by(|a, b| b.ok.cmp(&a.ok).then(b.measured.cmp(&a.measured)).then(b.score.total_cmp(&a.score)));
    out
}

/// The engine to run: the forced one (when it can run) or the best-ranked.
pub fn choose(cands: &[Candidate], forced: Option<Engine>) -> Result<Engine, String> {
    match forced {
        Some(f) => match cands.iter().find(|c| c.engine == f) {
            Some(c) if c.ok => Ok(f),
            Some(c) => Err(format!("{} cannot run this model here: {}", f.name(), c.why)),
            None => Err(format!("unknown engine {}", f.name())),
        },
        None => cands.iter().find(|c| c.ok).map(|c| c.engine).ok_or_else(|| "no engine can run this model here".into()),
    }
}

#[allow(clippy::too_many_arguments)]
/// Command line of a Python engine's OpenAI-compatible server (program, args). `kv`: "q8_0" asks for an FP8 KV cache.
pub fn python_server(e: Engine, py: &Path, spec: &EngineSpec, name: &str, port: u16, ctx: u64, tp: usize, kv: Option<&str>, gpu_names: &[String], extra: &[String]) -> (PathBuf, Vec<String>) {
    let mut a: Vec<String> = vec![];
    match e {
        Engine::Vllm => {
            a.extend(["-m", "vllm.entrypoints.openai.api_server", "--model", &spec.repo].map(String::from));
            if let Some(r) = &spec.revision {
                a.extend(["--revision".into(), r.clone()]);
            }
            a.extend([
                "--host".into(), "127.0.0.1".into(), "--port".into(), port.to_string(), "--served-model-name".into(), name.into(),
                "--max-model-len".into(), ctx.to_string(), "--tensor-parallel-size".into(), tp.to_string(), "--gpu-memory-utilization".into(),
                "0.90".into(), "--enable-prefix-caching".into(),
            ]);
            if kv == Some("q8_0") {
                a.extend(["--kv-cache-dtype".into(), "fp8".into()]);
            }
        }
        Engine::Sglang => {
            a.extend(["-m", "sglang.launch_server", "--model-path", &spec.repo].map(String::from));
            if let Some(r) = &spec.revision {
                a.extend(["--revision".into(), r.clone()]);
            }
            a.extend([
                "--host".into(), "127.0.0.1".into(), "--port".into(), port.to_string(), "--served-model-name".into(), name.into(),
                "--context-length".into(), ctx.to_string(), "--tp".into(), tp.to_string(), "--mem-fraction-static".into(), "0.85".into(),
            ]);
            if kv == Some("q8_0") {
                a.extend(["--kv-cache-dtype".into(), "fp8_e5m2".into()]);
            }
            // custom all-reduce needs NVLink / peer access; PCIe cards (L40S, RTX) hang or fail without this
            let nvlink = gpu_names.iter().any(|g| ["H100", "H200", "A100", "B200", "GB200"].iter().any(|x| g.contains(x)));
            if tp > 1 && !nvlink {
                a.push("--disable-custom-all-reduce".into());
            }
        }
        _ => {}
    }
    a.extend(spec.args.iter().cloned());
    a.extend(extra.iter().cloned());
    (py.to_path_buf(), a)
}

/// Speeds measured by `terrabeam bench` (tokens per second of a standard turn), by model key and machine.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct Measurements {
    #[serde(default)]
    pub runs: BTreeMap<String, BTreeMap<String, Measured>>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Measured {
    /// tokens per second over the standard turn (prompt + generated tokens / wall time)
    pub turn_tps: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    /// a follow-up on the cached conversation: seconds to the first token
    pub cached_ttft_s: f64,
    pub version: String,
    pub when: String,
}

/// The key a measurement is filed under: the model, the weights an engine would use, and the machine's GPUs.
pub fn machine_key(model: &str, weights: &str, h: &Hw) -> String {
    let g: Vec<String> = h.gpus.iter().map(|x| x.0.clone()).collect();
    format!("{model} | {weights} | {}-{} {}", h.os, h.arch, if g.is_empty() { "cpu".into() } else { g.join(" + ") })
}

pub fn load_measurements(home: &Path) -> Measurements {
    std::fs::read_to_string(home.join("engines.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

pub fn save_measurement(home: &Path, key: &str, e: Engine, m: Measured) -> std::io::Result<()> {
    let mut all = load_measurements(home);
    all.runs.entry(key.to_string()).or_default().insert(e.name().to_string(), m);
    std::fs::write(home.join("engines.json"), serde_json::to_string_pretty(&all).unwrap_or_default())
}

/// Measured speeds for this model / weights / machine, by engine.
pub fn measured_for(home: &Path, keys: &[(Engine, String)]) -> BTreeMap<Engine, f64> {
    let all = load_measurements(home);
    keys.iter().filter_map(|(e, k)| all.runs.get(k).and_then(|r| r.get(e.name())).map(|m| (*e, m.turn_tps))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Quant;

    fn manifest(hf: bool) -> Manifest {
        let mut m: Manifest = serde_json::from_value(serde_json::json!({
            "schema": 1, "name": "m", "llama_cpp": "b13002", "context": 262144,
            "quants": [{"name": "Q4_K_M", "file": "m-Q4_K_M.gguf", "bytes": 5_000_000_000u64, "auto": true}],
            "ctx_bytes_per_token": {"f16": 30720}
        }))
        .unwrap();
        if hf {
            m.engines.insert("hf".into(), EngineSpec { repo: "org/m".into(), bytes: Some(8_500_000_000), ..Default::default() });
        }
        m.quants.push(Quant { name: "BF16".into(), file: "m-BF16.gguf".into(), bytes: 16_000_000_000, sha256: None, auto: false, host_bytes: 0 });
        m
    }
    fn hw(accel: Accel, gpus: &[(&str, u64)]) -> Hw {
        Hw { os: "linux", arch: "x86_64", accel, gpus: gpus.iter().map(|(n, v)| (n.to_string(), *v)).collect(), ram_mib: 131072, gpu_free_mib: vec![], ram_avail_mib: 0 }
    }
    fn inst(e: Engine) -> Installed {
        Installed { engine: e, python: "python3".into(), version: "1.0".into() }
    }
    fn order(c: &[Candidate]) -> Vec<(&'static str, bool)> {
        c.iter().map(|x| (x.engine.name(), x.ok)).collect()
    }

    #[test]
    fn big_nvidia_gpu_with_hf_weights_prefers_sglang_then_vllm() {
        let h = hw(Accel::Cuda { cuda: (13, 0) }, &[("NVIDIA L40S", 46068)]);
        let env = Env { installed: vec![inst(Engine::Vllm), inst(Engine::Sglang)], vulkan: true, sm: vec![(8, 9)] };
        // FP8-sized weights next to a Q8_0-sized GGUF: the Python engines lead
        let c = rank(&h, &env, &manifest(true), 65536, Some(9_000_000_000), None, &BTreeMap::new());
        assert_eq!(order(&c), vec![("sglang", true), ("vllm", true), ("llama.cpp", true), ("vulkan", true)]);
        assert_eq!(choose(&c, None), Ok(Engine::Sglang));
        // BF16 weights twice the GGUF's size decode slower for one user: llama.cpp leads (as measured on an L40S)
        let mut bf = manifest(true);
        bf.engines.get_mut("hf").unwrap().bytes = Some(16_000_000_000);
        let c = rank(&h, &env, &bf, 65536, Some(8_000_000_000), None, &BTreeMap::new());
        assert_eq!(choose(&c, None), Ok(Engine::LlamaCpp), "{c:#?}");
    }

    #[test]
    fn small_gpu_or_no_hf_weights_falls_back_to_llama_cpp() {
        let env = Env { installed: vec![inst(Engine::Vllm), inst(Engine::Sglang)], vulkan: true, sm: vec![(8, 6)] };
        let small = hw(Accel::Cuda { cuda: (13, 0) }, &[("NVIDIA RTX A2000 12GB", 12282)]);
        let c = rank(&small, &env, &manifest(true), 65536, Some(5_000_000_000), None, &BTreeMap::new());
        assert_eq!(choose(&c, None), Ok(Engine::LlamaCpp));
        assert!(c.iter().find(|x| x.engine == Engine::Vllm).unwrap().why.contains("GB of VRAM"), "{c:#?}");
        let big = hw(Accel::Cuda { cuda: (13, 0) }, &[("NVIDIA L40S", 46068)]);
        let c = rank(&big, &env, &manifest(false), 65536, Some(5_000_000_000), None, &BTreeMap::new());
        assert_eq!(choose(&c, None), Ok(Engine::LlamaCpp));
        // --hf-repo makes the weights known; their size comes from the BF16 GGUF
        let c = rank(&big, &env, &manifest(false), 65536, Some(16_000_000_000), Some("org/m"), &BTreeMap::new());
        assert_eq!(choose(&c, None), Ok(Engine::Sglang));
    }

    #[test]
    fn amd_and_apple_use_their_llama_cpp_build_and_measurements_win() {
        let env = Env { installed: vec![], vulkan: true, sm: vec![] };
        let amd = hw(Accel::Vulkan, &[("AMD Radeon RX 7900 XTX", 0)]);
        let c = rank(&amd, &env, &manifest(true), 65536, Some(5_000_000_000), None, &BTreeMap::new());
        assert_eq!(choose(&c, None), Ok(Engine::LlamaCpp));
        assert!(!c.iter().find(|x| x.engine == Engine::Vulkan).unwrap().ok);
        let nv = hw(Accel::Cuda { cuda: (13, 0) }, &[("NVIDIA RTX 2060", 6144)]);
        let env = Env { installed: vec![], vulkan: true, sm: vec![(7, 5)] };
        let measured: BTreeMap<Engine, f64> = [(Engine::Vulkan, 95.0), (Engine::LlamaCpp, 80.0)].into();
        let c = rank(&nv, &env, &manifest(false), 8192, Some(5_000_000_000), None, &measured);
        assert_eq!(choose(&c, None), Ok(Engine::Vulkan), "measured speed beats the rule of thumb");
        assert!(choose(&c, Some(Engine::Vllm)).unwrap_err().contains("cannot run"));
    }

    #[test]
    fn server_command_lines() {
        let spec = EngineSpec { repo: "org/m".into(), revision: Some("abc".into()), ..Default::default() };
        let (_, a) = python_server(Engine::Sglang, Path::new("py"), &spec, "m", 9000, 131072, 2, Some("q8_0"), &["NVIDIA L40S".into(), "NVIDIA L40S".into()], &[]);
        let s = a.join(" ");
        assert!(s.starts_with("-m sglang.launch_server --model-path org/m --revision abc"), "{s}");
        assert!(s.contains("--context-length 131072 --tp 2") && s.contains("--kv-cache-dtype fp8_e5m2") && s.ends_with("--disable-custom-all-reduce"), "{s}");
        let (_, a) = python_server(Engine::Vllm, Path::new("py"), &spec, "m", 9000, 32768, 1, None, &["NVIDIA H100".into()], &["--enforce-eager".into()]);
        let s = a.join(" ");
        assert!(s.contains("--max-model-len 32768 --tensor-parallel-size 1") && s.contains("--enable-prefix-caching") && s.ends_with("--enforce-eager"), "{s}");
        assert_eq!(tp_size(3), 2);
        assert_eq!(tp_size(4), 4);
    }
}
