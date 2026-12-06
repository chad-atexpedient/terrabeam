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
use crate::manifest::{EngineSpec, Manifest, Stretch};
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
    /// xe-serve (github.com/SergiioB/xe-serve): a native Level Zero engine for Intel Arc Xe2 GPUs that serves XeBit
    /// checkpoints (terrabeam 0.7)
    #[serde(rename = "xe-serve")]
    XeServe,
    /// another runtime started from a command line: a preset or `--engine-cmd` (see [`crate::runtime`]); never chosen by auto
    #[serde(rename = "custom")]
    Custom,
}

pub const ALL: [Engine; 5] = [Engine::XeServe, Engine::Sglang, Engine::Vllm, Engine::LlamaCpp, Engine::Vulkan];

impl Engine {
    pub fn name(&self) -> &'static str {
        match self {
            Engine::LlamaCpp => "llama.cpp",
            Engine::Vulkan => "vulkan",
            Engine::Vllm => "vllm",
            Engine::Sglang => "sglang",
            Engine::XeServe => "xe-serve",
            Engine::Custom => "custom",
        }
    }
    pub fn parse(s: &str) -> Option<Engine> {
        match s.to_ascii_lowercase().as_str() {
            "llama.cpp" | "llamacpp" | "llama" | "cuda" | "metal" | "cpu" => Some(Engine::LlamaCpp),
            "vulkan" | "llama.cpp-vulkan" => Some(Engine::Vulkan),
            "vllm" => Some(Engine::Vllm),
            "sglang" => Some(Engine::Sglang),
            "xe-serve" | "xeserve" | "xe" | "arc" => Some(Engine::XeServe),
            x if x == "custom" || crate::runtime::preset(x).is_some() => Some(Engine::Custom),
            _ => None,
        }
    }
    /// engines that serve Hugging Face weights from a Python install
    pub fn is_python(&self) -> bool {
        matches!(self, Engine::Vllm | Engine::Sglang)
    }
    /// engines that serve Hugging Face weights rather than a GGUF file
    pub fn is_hf(&self) -> bool {
        matches!(self, Engine::Vllm | Engine::Sglang | Engine::XeServe)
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
        Err(format!("auto, llama.cpp, vulkan, vllm, sglang, xe-serve, custom (with --engine-cmd) or a runtime: {}",
            crate::runtime::RUNTIMES.iter().map(|r| r.name).collect::<Vec<_>>().join(", ")))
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
    if e == Engine::XeServe {
        return install_xe(home, version);
    }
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

/// xe-serve's repository; `terrabeam engines install xe-serve [tag]` builds it from here
pub const XE_REPO: &str = "https://github.com/SergiioB/xe-serve";
/// the release terrabeam 0.7 was written against (its CLI: serve --model --host --port --served-model-name --max-seq --tp)
pub const XE_TAG: &str = "v0.4.2";

/// An xe-serve build: its binary and version.
#[derive(Clone, Debug)]
pub struct XeInstall {
    pub bin: PathBuf,
    pub version: String,
}

/// An Intel Arc Xe2 GPU: its name and VRAM in GiB (None when only the PCI ID is known, i.e. without xe-serve).
#[derive(Clone, Debug, PartialEq)]
pub struct ArcGpu {
    pub name: String,
    pub vram_gib: Option<f64>,
}

/// xe-serve: `TERRABEAM_XE_SERVE` (the binary), terrabeam's own build (`<home>/engines/xe-serve/build/xe-serve`), then
/// `xe-serve` on PATH.
pub fn xe_installed(home: &Path) -> Option<XeInstall> {
    let mut bins: Vec<PathBuf> = vec![];
    if let Ok(p) = std::env::var("TERRABEAM_XE_SERVE") {
        bins.push(PathBuf::from(p));
    }
    bins.push(home.join("engines").join("xe-serve").join("build").join("xe-serve"));
    bins.push(PathBuf::from("xe-serve"));
    bins.into_iter().find_map(|b| {
        let o = Command::new(&b).arg("--version").output().ok().filter(|o| o.status.success())?;
        let v = String::from_utf8_lossy(&o.stdout).split_whitespace().nth(1).unwrap_or("").to_string();
        Some(XeInstall { bin: b, version: v })
    })
}

/// `xe-serve --list-devices` lines: `  [0] Intel(R) Arc(TM) Pro B70 Graphics | pci=0xe2xx | ip=20.1.0 | arch=bmg_g31 | VRAM=31.83 GiB`
pub fn parse_xe_devices(out: &str) -> Vec<ArcGpu> {
    out.lines()
        .filter_map(|l| {
            let l = l.trim();
            let rest = l.strip_prefix('[')?.split_once(']')?.1;
            let mut parts = rest.split('|').map(str::trim);
            let name = parts.next()?.to_string();
            let vram = parts.find_map(|p| p.strip_prefix("VRAM=")).and_then(|v| v.trim_end_matches("GiB").trim().parse::<f64>().ok());
            Some(ArcGpu { name, vram_gib: vram })
        })
        .collect()
}

/// Intel Arc Xe2 (Battlemage, PCI device IDs 0xE2xx) GPUs: from xe-serve when it is built, else from sysfs (Linux).
pub fn arc_gpus(xe: Option<&XeInstall>) -> Vec<ArcGpu> {
    if let Some(x) = xe {
        if let Some(o) = Command::new(&x.bin).arg("--list-devices").output().ok().filter(|o| o.status.success()) {
            let d = parse_xe_devices(&String::from_utf8_lossy(&o.stdout));
            if !d.is_empty() {
                return d;
            }
        }
    }
    let mut out = vec![];
    if let Ok(rd) = std::fs::read_dir("/sys/class/drm") {
        let mut cards: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("card") && !n.contains('-'))
        }).collect();
        cards.sort();
        for c in cards {
            let rd = |f: &str| std::fs::read_to_string(c.join("device").join(f)).map(|s| s.trim().to_ascii_lowercase()).unwrap_or_default();
            let dev = rd("device");
            if rd("vendor") == "0x8086" && is_xe2_pci(&dev) {
                out.push(ArcGpu { name: format!("Intel Arc Xe2 GPU (PCI {dev})"), vram_gib: None });
            }
        }
    }
    out
}

/// Battlemage (Xe2 discrete: Arc B570 / B580 / Pro B50 / B60 / B65 / B70) PCI device IDs
pub fn is_xe2_pci(dev: &str) -> bool {
    dev.to_ascii_lowercase().strip_prefix("0x").is_some_and(|d| d.len() == 4 && d.starts_with("e2"))
}

/// `terrabeam engines install xe-serve [tag]`: clone xe-serve at the tag into `<home>/engines/xe-serve` and run its
/// install.sh (CMake build + its Xe2 kernels; it names the Level Zero packages to install when they are missing).
fn install_xe(home: &Path, version: Option<&str>) -> anyhow::Result<()> {
    let dir = home.join("engines").join("xe-serve");
    let tag = version.unwrap_or(XE_TAG);
    let run = |prog: &str, args: &[&str], cwd: Option<&Path>| -> anyhow::Result<()> {
        eprintln!("terrabeam: {prog} {}", args.join(" "));
        let mut c = Command::new(prog);
        c.args(args);
        if let Some(d) = cwd {
            c.current_dir(d);
        }
        let st = c.status().map_err(|err| anyhow::anyhow!("{prog}: {err}"))?;
        anyhow::ensure!(st.success(), "{prog} failed ({st})");
        Ok(())
    };
    std::fs::create_dir_all(dir.parent().unwrap_or(home))?;
    let d = dir.to_string_lossy().to_string();
    if dir.join(".git").exists() {
        run("git", &["-C", &d, "fetch", "--depth", "1", "origin", "tag", tag], None)?;
        run("git", &["-C", &d, "checkout", "-q", tag], None)?;
    } else {
        run("git", &["clone", "--depth", "1", "--branch", tag, XE_REPO, &d], None)?;
    }
    run("bash", &["install.sh"], Some(&dir))?;
    let x = xe_installed(home).filter(|x| x.bin.starts_with(&dir)).ok_or_else(|| anyhow::anyhow!("install.sh finished but {}/build/xe-serve does not run", d))?;
    let gpus = arc_gpus(Some(&x));
    eprintln!("terrabeam: xe-serve {} built in {} ({}; terrabeam engines <model> now ranks it)", x.version, d,
        if gpus.is_empty() { "no Intel Arc Xe2 GPU found".to_string() } else { gpus.iter().map(|g| g.name.clone()).collect::<Vec<_>>().join(", ") });
    Ok(())
}

/// What the ranking knows about the machine (detected once; tests build it by hand).
#[derive(Clone, Debug, Default)]
pub struct Env {
    pub installed: Vec<Installed>,
    pub vulkan: bool,
    pub sm: Vec<(u32, u32)>,
    /// xe-serve, when built
    pub xe: Option<XeInstall>,
    /// Intel Arc Xe2 GPUs
    pub arc: Vec<ArcGpu>,
}

impl Env {
    pub fn detect(home: &Path) -> Env {
        let xe = xe_installed(home);
        let arc = arc_gpus(xe.as_ref());
        Env { installed: installed(home), vulkan: vulkan_present(), sm: nvidia_sm(), xe, arc }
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
    if e == Engine::XeServe {
        // XeBit checkpoints are their own weights: never the vLLM / SGLang ones
        return m.engines.get(e.name()).cloned();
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
                    Accel::Adreno => "Adreno OpenCL",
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
            // started only when asked for (a preset or --engine-cmd), never ranked
            Engine::Custom => {}
            Engine::XeServe => {
                let spec = hf_spec(m, e, hf_repo);
                if m.loop_cfg.is_some() {
                    c.why = "the looped model runs on the llama.cpp loop runtime only".into();
                } else if env.arc.is_empty() {
                    c.why = "no Intel Arc Xe2 GPU".into();
                } else if spec.is_none() {
                    c.why = "no XeBit weights for it (manifest `engines` entry \"xe-serve\", or --hf-repo)".into();
                } else if let Some(s) = m.stretch_at(ctx) {
                    c.why = format!("no context stretch on xe-serve ({ctx} tokens asked, native {})", s.native);
                } else if let (Some(spec), Some(x)) = (spec, env.xe.as_ref()) {
                    let tp = if env.arc.len() >= 2 { 2 } else { 1 };
                    c.tp = tp;
                    let kvb = m.ctx_bytes_per_token.get("f16").copied().unwrap_or(0) as f64 * ctx as f64;
                    // xe-serve checks alloc + 1 GiB <= VRAM before loading
                    let need = spec.bytes.map(|b| b as f64 + kvb + 1.074e9 * tp as f64);
                    let vram: Option<f64> = env.arc.iter().take(tp).map(|g| g.vram_gib).collect::<Option<Vec<f64>>>()
                        .map(|v| v.iter().copied().fold(f64::MAX, f64::min) * tp as f64 * 1.073_741_824e9);
                    match (need, vram) {
                        (None, _) => {
                            // a repo from --hf-repo: xe-serve checks the weights against VRAM itself before loading
                            c.ok = true;
                            c.score = 1.5;
                            c.why = format!("xe-serve {}, {} on {tp} Arc GPU(s), size not known (xe-serve checks it when loading)", x.version, spec.repo);
                        }
                        (Some(need), Some(v)) if need > v => {
                            c.why = format!("{:.1} GB of weights + context needed, {:.1} GB of VRAM on {tp} Arc GPU(s)", need / 1e9, v / 1e9);
                        }
                        (Some(need), v) => {
                            c.ok = true;
                            // a native Xe2 engine; llama.cpp runs Arc through Vulkan
                            c.score = 1.5;
                            c.why = format!("xe-serve {}, {} on {tp} Arc GPU(s), {:.1}{} GB", x.version, spec.repo, need / 1e9,
                                v.map(|v| format!(" of {:.1}", v / 1e9)).unwrap_or_default());
                        }
                    }
                } else {
                    c.why = "not installed (terrabeam engines install xe-serve, or TERRABEAM_XE_SERVE=<binary>)".into();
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
/// `overrides`: config entries to change, e.g. [`stretch_overrides`] for a context past the native window.
pub fn python_server(e: Engine, py: &Path, spec: &EngineSpec, name: &str, port: u16, ctx: u64, tp: usize, kv: Option<&str>, gpu_names: &[String], overrides: Option<&serde_json::Value>, extra: &[String]) -> (PathBuf, Vec<String>) {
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
            if let Some(o) = overrides {
                a.extend(["--hf-overrides".into(), o.to_string()]);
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
            if let Some(o) = overrides {
                a.extend(["--json-model-override-args".into(), o.to_string()]);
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

/// The config.json entries that turn on `s` in a Hugging Face model: the model's own RoPE entry (`rope_parameters` /
/// `rope_scaling`, with `rope_theta`) and YaRN's type, factor and original window, under `text_config` when the model keeps
/// them there. The whole entry is sent because engines replace a top-level dict rather than merging it (vLLM 0.34 with
/// transformers 5 would otherwise lose `rope_theta`). Per-layer-type entries (`{"full_attention": {..}, ..}`) get YaRN on
/// the full-attention layers (all of them when there is no such type). `max_position_embeddings` becomes the stretched
/// window, as in configs that ship with YaRN: vLLM 0.34 and SGLang take the longest context from it as it is when
/// `original_max_position_embeddings` is set (transformers derives the factor from the two).
pub fn stretch_overrides(config: &serde_json::Value, s: &Stretch) -> serde_json::Value {
    use serde_json::{json, Map, Value};
    let has_rope = |c: &Value| c.get("rope_parameters").is_some() || c.get("rope_scaling").is_some() || c.get("rope_theta").is_some();
    let nested = config.get("text_config").filter(|t| t.is_object() && has_rope(t)).is_some() && !has_rope(config);
    let cfg = if nested { &config["text_config"] } else { config };
    let existing: Map<String, Value> = cfg.get("rope_parameters").or_else(|| cfg.get("rope_scaling"))
        .and_then(|v| v.as_object()).cloned().unwrap_or_default();
    let yarn = |base: &Map<String, Value>| -> Value {
        let mut m = base.clone();
        if !m.contains_key("rope_theta") {
            if let Some(t) = cfg.get("rope_theta") {
                m.insert("rope_theta".into(), t.clone());
            }
        }
        m.remove("type");
        m.insert("rope_type".into(), json!(s.method));
        m.insert("factor".into(), json!(s.factor));
        m.insert("original_max_position_embeddings".into(), json!(s.native));
        Value::Object(m)
    };
    let by_layer = !existing.is_empty() && existing.values().all(|v| v.is_object());
    let (key, entry) = if by_layer {
        let full = existing.contains_key("full_attention");
        let m: Map<String, Value> = existing.iter().map(|(k, v)| {
            let v = if !full || k == "full_attention" { yarn(v.as_object().unwrap()) } else { v.clone() };
            (k.clone(), v)
        }).collect();
        ("rope_parameters", Value::Object(m))
    } else {
        // rope_scaling: transformers 4's name, and an alias of rope_parameters in transformers 5
        ("rope_scaling", yarn(&existing))
    };
    let mpe = cfg.get("max_position_embeddings").and_then(|v| v.as_u64()).unwrap_or(0).max(s.reach() as u64);
    let inner = json!({key: entry, "max_position_embeddings": mpe});
    if nested { json!({"text_config": inner}) } else { inner }
}

/// Command line of xe-serve's OpenAI-compatible server for an XeBit checkpoint in `dir`.
#[allow(clippy::too_many_arguments)]
pub fn xe_server(x: &XeInstall, dir: &Path, spec: &EngineSpec, name: &str, port: u16, ctx: u64, tp: usize, extra: &[String]) -> (PathBuf, Vec<String>) {
    let mut a: Vec<String> = vec![
        "serve".into(), "--model".into(), dir.to_string_lossy().into(), "--host".into(), "127.0.0.1".into(), "--port".into(), port.to_string(),
        "--served-model-name".into(), name.into(), "--max-seq".into(), ctx.to_string(), "--no-update-check".into(),
    ];
    if tp > 1 {
        a.extend(["--tp".into(), tp.to_string()]);
    }
    a.extend(spec.args.iter().cloned());
    a.extend(extra.iter().cloned());
    (x.bin.clone(), a)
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
        let env = Env { installed: vec![inst(Engine::Vllm), inst(Engine::Sglang)], vulkan: true, sm: vec![(8, 9)], ..Default::default() };
        // FP8-sized weights next to a Q8_0-sized GGUF: the Python engines lead
        let c = rank(&h, &env, &manifest(true), 65536, Some(9_000_000_000), None, &BTreeMap::new());
        assert_eq!(order(&c), vec![("sglang", true), ("vllm", true), ("llama.cpp", true), ("vulkan", true), ("xe-serve", false)]);
        assert_eq!(choose(&c, None), Ok(Engine::Sglang));
        // BF16 weights twice the GGUF's size decode slower for one user: llama.cpp leads (as measured on an L40S)
        let mut bf = manifest(true);
        bf.engines.get_mut("hf").unwrap().bytes = Some(16_000_000_000);
        let c = rank(&h, &env, &bf, 65536, Some(8_000_000_000), None, &BTreeMap::new());
        assert_eq!(choose(&c, None), Ok(Engine::LlamaCpp), "{c:#?}");
    }

    #[test]
    fn small_gpu_or_no_hf_weights_falls_back_to_llama_cpp() {
        let env = Env { installed: vec![inst(Engine::Vllm), inst(Engine::Sglang)], vulkan: true, sm: vec![(8, 6)], ..Default::default() };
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
        let env = Env { installed: vec![], vulkan: true, sm: vec![], ..Default::default() };
        let amd = hw(Accel::Vulkan, &[("AMD Radeon RX 7900 XTX", 0)]);
        let c = rank(&amd, &env, &manifest(true), 65536, Some(5_000_000_000), None, &BTreeMap::new());
        assert_eq!(choose(&c, None), Ok(Engine::LlamaCpp));
        assert!(!c.iter().find(|x| x.engine == Engine::Vulkan).unwrap().ok);
        let nv = hw(Accel::Cuda { cuda: (13, 0) }, &[("NVIDIA RTX 2060", 6144)]);
        let env = Env { installed: vec![], vulkan: true, sm: vec![(7, 5)], ..Default::default() };
        let measured: BTreeMap<Engine, f64> = [(Engine::Vulkan, 95.0), (Engine::LlamaCpp, 80.0)].into();
        let c = rank(&nv, &env, &manifest(false), 8192, Some(5_000_000_000), None, &measured);
        assert_eq!(choose(&c, None), Ok(Engine::Vulkan), "measured speed beats the rule of thumb");
        assert!(choose(&c, Some(Engine::Vllm)).unwrap_err().contains("cannot run"));
    }

    #[test]
    fn server_command_lines() {
        let spec = EngineSpec { repo: "org/m".into(), revision: Some("abc".into()), ..Default::default() };
        let (_, a) = python_server(Engine::Sglang, Path::new("py"), &spec, "m", 9000, 131072, 2, Some("q8_0"), &["NVIDIA L40S".into(), "NVIDIA L40S".into()], None, &[]);
        let s = a.join(" ");
        assert!(s.starts_with("-m sglang.launch_server --model-path org/m --revision abc"), "{s}");
        assert!(s.contains("--context-length 131072 --tp 2") && s.contains("--kv-cache-dtype fp8_e5m2") && s.ends_with("--disable-custom-all-reduce"), "{s}");
        let (_, a) = python_server(Engine::Vllm, Path::new("py"), &spec, "m", 9000, 32768, 1, None, &["NVIDIA H100".into()], None, &["--enforce-eager".into()]);
        let s = a.join(" ");
        assert!(s.contains("--max-model-len 32768 --tensor-parallel-size 1") && s.contains("--enable-prefix-caching") && s.ends_with("--enforce-eager"), "{s}");
        assert_eq!(tp_size(3), 2);
        assert_eq!(tp_size(4), 4);
    }

    #[test]
    fn stretch_overrides_keep_the_models_rope_entry() {
        let s = Stretch { method: "yarn".into(), factor: 3.0, native: 1_048_576 };
        // transformers-5 style top level: rope_theta inside rope_parameters is kept, YaRN added, sent as rope_scaling
        let cfg = serde_json::json!({"max_position_embeddings": 1048576, "rope_parameters": {"rope_theta": 10000000, "rope_type": "default", "partial_rotary_factor": 0.25}});
        let o = stretch_overrides(&cfg, &s);
        assert_eq!(o, serde_json::json!({"rope_scaling": {"rope_theta": 10000000, "rope_type": "yarn", "partial_rotary_factor": 0.25,
            "factor": 3.0, "original_max_position_embeddings": 1048576}, "max_position_embeddings": 3145728}));
        // transformers-4 style: rope_theta at the top level is carried in; a legacy "type" key is dropped
        let o = stretch_overrides(&serde_json::json!({"rope_theta": 1000000.0, "rope_scaling": {"type": "linear", "factor": 2.0}}), &s);
        assert_eq!(o["rope_scaling"]["rope_theta"], 1000000.0);
        assert_eq!(o["rope_scaling"]["rope_type"], "yarn");
        assert!(o["rope_scaling"].get("type").is_none());
        // multimodal models keep it under text_config
        let o = stretch_overrides(&serde_json::json!({"text_config": {"rope_parameters": {"rope_theta": 5, "mrope_section": [11, 11, 10]}}}), &s);
        assert_eq!(o["text_config"]["rope_scaling"]["mrope_section"], serde_json::json!([11, 11, 10]));
        assert_eq!(o["text_config"]["rope_scaling"]["factor"], 3.0);
        assert_eq!(o["text_config"]["max_position_embeddings"], 3145728);
        // per layer type: only the full-attention layers are stretched
        let o = stretch_overrides(&serde_json::json!({"rope_parameters": {"full_attention": {"rope_theta": 1e6}, "sliding_attention": {"rope_theta": 1e4}}}), &s);
        assert_eq!(o["rope_parameters"]["full_attention"]["rope_type"], "yarn");
        assert_eq!(o["rope_parameters"]["sliding_attention"], serde_json::json!({"rope_theta": 1e4}));
    }

    #[test]
    fn python_engines_take_the_stretch_as_config_overrides() {
        let spec = EngineSpec { repo: "org/m".into(), ..Default::default() };
        let o = serde_json::json!({"rope_scaling": {"factor": 3.0}});
        let (_, a) = python_server(Engine::Vllm, Path::new("py"), &spec, "m", 9000, 3_145_728, 4, None, &[], Some(&o), &[]);
        let i = a.iter().position(|x| x == "--hf-overrides").unwrap();
        assert_eq!(a[i + 1], o.to_string());
        let (_, a) = python_server(Engine::Sglang, Path::new("py"), &spec, "m", 9000, 3_145_728, 4, None, &[], Some(&o), &[]);
        assert!(a.iter().any(|x| x == "--json-model-override-args"));
    }

    #[test]
    fn xe_serve_devices_and_ranking() {
        let out = "Level Zero devices:\n  [0] Intel(R) Arc(TM) Pro B70 Graphics | pci=0xe223 | ip=20.1.0 | arch=bmg_g31 | VRAM=31.83 GiB\n  [1] Intel(R) Arc(TM) Pro B70 Graphics | pci=0xe223 | ip=20.1.0 | arch=bmg_g31 | VRAM=31.83 GiB\n";
        let d = parse_xe_devices(out);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].name, "Intel(R) Arc(TM) Pro B70 Graphics");
        assert_eq!(d[0].vram_gib, Some(31.83));
        assert!(is_xe2_pci("0xE20B") && is_xe2_pci("0xe223") && !is_xe2_pci("0x64a0") && !is_xe2_pci("0x56a0"));
        // an Arc machine: llama.cpp is the Vulkan build; xe-serve with XeBit weights leads
        let h = hw(Accel::Vulkan, &[("Intel(R) Arc(TM) Pro B70 Graphics", 0)]);
        let xe = XeInstall { bin: "xe-serve".into(), version: "0.4.2".into() };
        let mut m = manifest(false);
        m.engines.insert("xe-serve".into(), EngineSpec { repo: "expedient-ai/CTRL-35B-A3B-XeBit4".into(), bytes: Some(21_560_000_000), ..Default::default() });
        let env = Env { vulkan: true, xe: Some(xe.clone()), arc: d.clone(), ..Default::default() };
        let c = rank(&h, &env, &m, 131_072, Some(9_000_000_000), None, &BTreeMap::new());
        assert_eq!(choose(&c, None), Ok(Engine::XeServe));
        assert_eq!(c[0].tp, 2);
        // the vLLM / SGLang "hf" weights are not XeBit weights
        let mut only_hf = manifest(true);
        only_hf.engines.remove("xe-serve");
        let c = rank(&h, &env, &only_hf, 131_072, Some(9_000_000_000), None, &BTreeMap::new());
        assert!(c.iter().any(|x| x.engine == Engine::XeServe && !x.ok && x.why.contains("XeBit")));
        // --hf-repo names the XeBit checkpoint: its size is unknown, xe-serve checks it when loading
        let c = rank(&h, &env, &only_hf, 131_072, Some(9_000_000_000), Some("org/m-XeBit4"), &BTreeMap::new());
        assert_eq!(choose(&c, None), Ok(Engine::XeServe));
        // not built: says how
        let env2 = Env { vulkan: true, arc: d.clone(), ..Default::default() };
        let c = rank(&h, &env2, &m, 131_072, Some(9_000_000_000), None, &BTreeMap::new());
        assert!(c.iter().any(|x| x.engine == Engine::XeServe && x.why.contains("engines install xe-serve")));
        // no stretch on xe-serve
        m.stretch = Some(Stretch { method: "yarn".into(), factor: 3.0, native: 131_072 });
        let c = rank(&h, &env, &m, 262_144, Some(9_000_000_000), None, &BTreeMap::new());
        assert!(c.iter().any(|x| x.engine == Engine::XeServe && !x.ok && x.why.contains("stretch")));
        let (bin, a) = xe_server(&xe, Path::new("/m"), &m.engines["xe-serve"], "ctrl", 9100, 131_072, 2, &[]);
        assert_eq!(bin, PathBuf::from("xe-serve"));
        assert_eq!(a[..3], ["serve".to_string(), "--model".into(), "/m".into()]);
        assert!(a.windows(2).any(|w| w[0] == "--tp" && w[1] == "2") && a.windows(2).any(|w| w[0] == "--max-seq" && w[1] == "131072"));
    }
}
